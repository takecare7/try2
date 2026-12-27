import os
import datetime
import numpy as np
import pandas as pd
import yfinance as yf
from notifier import run_notification

# 嘗試匯入您的資料抓取模組，若獨立執行則啟用內建全市場清單備援
try:
    import quant_data
except ImportError:
    quant_data = None

class QuantEngine:
    def __init__(self, initial_capital=100000):
        self.initial_capital = initial_capital
        # 台股核心熱門高波動權值股、主流AI族群與正向/反向ETF選股池
        self.default_universe = [
            {"code": "2330", "name": "台積電"}, {"code": "2317", "name": "鴻海"},
            {"code": "2454", "name": "聯發科"}, {"code": "2382", "name": "廣達"},
            {"code": "3231", "name": "緯創"}, {"code": "3017", "name": "奇鋐"},
            {"code": "3324", "name": "雙鴻"}, {"code": "1519", "name": "華城"},
            {"code": "1513", "name": "中興電"}, {"code": "2303", "name": "聯電"},
            {"code": "2603", "name": "長榮"}, {"code": "2609", "name": "陽明"},
            {"code": "2615", "name": "萬海"}, {"code": "2881", "name": "富邦金"},
            {"code": "2882", "name": "國泰金"}, {"code": "3008", "name": "大立光"},
            {"code": "3443", "name": "創意"}, {"code": "3661", "name": "世芯-KY"},
            {"code": "2409", "name": "友達"}, {"code": "3481", "name": "群創"},
            {"code": "0050", "name": "元大台灣50"}, {"code": "00632R", "name": "元大台灣50反1"},
            {"code": "00919", "name": "群益台灣精選高息"}, {"code": "00929", "name": "復華台灣科技優息"}
        ]

    def get_universe(self):
        """優先從 quant_data 取得全市場動態篩選池，若無則使用預設高波動池"""
        if quant_data and hasattr(quant_data, "get_top_active_stocks"):
            try:
                dynamic_list = quant_data.get_top_active_stocks()
                if dynamic_list and len(dynamic_list) > 0:
                    return dynamic_list
            except Exception:
                pass
        return self.default_universe

    def calculate_kalman_filter(self, prices, process_variance=1e-4, measurement_variance=1e-2):
        """BigBeluga Kalman Trend 趨勢濾波演算法"""
        n = len(prices)
        if n == 0:
            return np.array([])
        xhat = np.zeros(n)
        P = np.zeros(n)
        xhat[0] = prices[0]
        P[0] = 1.0
        for k in range(1, n):
            xhatminus = xhat[k - 1]
            Pminus = P[k - 1] + process_variance
            K = Pminus / (Pminus + measurement_variance)
            xhat[k] = xhatminus + K * (prices[k] - xhatminus)
            P[k] = (1 - K) * Pminus
        return xhat

    def analyze_ticker(self, code, name):
        """計算單一標的之 Z-Score、Pivot、Order Block、MSB 與開盤黃金一小時動能"""
        try:
            ticker_str = f"{code}.TW"
            df = yf.download(ticker_str, period="3mo", interval="1d", progress=False)
            if df.empty or len(df) < 25:
                # 嘗試上櫃 .TWO
                df = yf.download(f"{code}.TWO", period="3mo", interval="1d", progress=False)
                if df.empty or len(df) < 25:
                    return None

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            close = df['Close'].values.astype(float)
            high = df['High'].values.astype(float)
            low = df['Low'].values.astype(float)
            open_p = df['Open'].values.astype(float)
            volume = df['Volume'].values.astype(float)

            curr_close = close[-1]
            prev_close = close[-2]
            curr_vol = volume[-1]
            avg_vol_5 = np.mean(volume[-6:-1]) if len(volume) >= 6 else curr_vol

            # 1. Z-Score 價格偏離度 (20日)
            mean_20 = np.mean(close[-20:])
            std_20 = np.std(close[-20:])
            z_score = (curr_close - mean_20) / std_20 if std_20 > 0 else 0

            # 2. Kalman Trend 趨勢判定
            kalman = self.calculate_kalman_filter(close)
            kalman_trend = 1 if curr_close > kalman[-1] and kalman[-1] > kalman[-2] else -1

            # 3. LuxAlgo MSB (市場結構突破：比較近5日高低點與前10日結構)
            swing_high = np.max(high[-15:-3])
            swing_low = np.min(low[-15:-3])
            msb_bull = curr_close > swing_high
            msb_bear = curr_close < swing_low

            # 4. Order Block (機構訂單塊：前一日長紅/長黑實體區間)
            prev_body = close[-2] - open_p[-2]
            ob_bull_zone = (open_p[-2], close[-2]) if prev_body > 0 else (close[-2], open_p[-2])

            # 5. 開盤黃金一小時即時動能補強 (若在盤中 09:00-10:30 執行則抓取 5 分 K)
            intraday_boost = 0
            tz_tw = datetime.timezone(datetime.timedelta(hours=8))
            now_tw = datetime.datetime.now(tz_tw)
            if 9 <= now_tw.hour <= 13:
                try:
                    df_5m = yf.download(ticker_str, period="1d", interval="5m", progress=False)
                    if not df_5m.empty and len(df_5m) >= 3:
                        if isinstance(df_5m.columns, pd.MultiIndex):
                            df_5m.columns = df_5m.columns.get_level_values(0)
                        typical_p = (df_5m['High'] + df_5m['Low'] + df_5m['Close']) / 3
                        vwap = (typical_p * df_5m['Volume']).sum() / df_5m['Volume'].sum()
                        latest_5m_close = float(df_5m['Close'].iloc[-1])
                        # 股價站上 VWAP 均價線加分，跌破扣分
                        intraday_boost = 2.0 if latest_5m_close > vwap else -2.0
                except Exception:
                    pass

            # 6. 綜合多空動能評分 (Score)
            vol_ratio = curr_vol / avg_vol_5 if avg_vol_5 > 0 else 1.0
            score = 0.0
            score += (2.5 if kalman_trend == 1 else -2.5)
            score += (3.0 if msb_bull else (-3.0 if msb_bear else 0.0))
            score += np.clip(z_score * 1.5, -3.0, 3.0)
            score += (1.5 if (curr_close > prev_close and vol_ratio > 1.2) else (-1.5 if (curr_close < prev_close and vol_ratio > 1.2) else 0.0))
            score += intraday_boost

            signal = "BULL" if score >= 1.5 else ("BEAR" if score <= -1.5 else "NEUTRAL")

            return {
                "code": code,
                "name": name,
                "price": round(curr_close, 2),
                "z_score": round(z_score, 2),
                "kalman": round(kalman[-1], 2),
                "vol_ratio": round(vol_ratio, 2),
                "score": round(score, 2),
                "signal": signal
            }
        except Exception:
            return None

    def run_full_market_scan(self):
        """執行全市場選股池掃描並產出多空評分表"""
        universe = self.get_universe()
        results = []
        for item in universe:
            res = self.analyze_ticker(item["code"], item["name"])
            if res:
                results.append(res)
        
        if not results:
            return pd.DataFrame()
        return pd.DataFrame(results)

    def get_alert_candidates(self):
        """匯出給 notifier.py 使用的紅燈(做多)與綠燈(做空)候選名單"""
        df = self.run_full_market_scan()
        if df.empty:
            return [], []

        bull_df = df[df["signal"] == "BULL"].sort_values(by="score", ascending=False).head(8)
        bear_df = df[df["signal"] == "BEAR"].sort_values(by="score", ascending=True).head(8)

        # 若盤勢極端導致某一方不足 5 檔，依分數高低自動補齊最接近之標的
        if len(bull_df) < 5:
            bull_df = df.sort_values(by="score", ascending=False).head(6)
        if len(bear_df) < 5:
            bear_df = df.sort_values(by="score", ascending=True).head(6)

        bull_list = [{"code": str(r["code"]), "name": str(r["name"])} for _, r in bull_df.iterrows()]
        bear_list = [{"code": str(r["code"]), "name": str(r["name"])} for _, r in bear_df.iterrows()]
        return bull_list, bear_list


# =====================================================================
# 自動排程進入點：GitHub Actions 執行 `python quant_engine.py` 時自動啟動
# =====================================================================
if __name__ == "__main__":
    print("啟動 QuantEngine 全市場多空掃描與黃金一小時動能分析...")
    session_label = os.environ.get("SESSION_LABEL", "盤前/盤中智能快報")
    
    engine = QuantEngine(initial_capital=100000)
    bull_candidates, bear_candidates = engine.get_alert_candidates()
    
    print(f"篩選完成：偏多候選 {len(bull_candidates)} 檔 / 偏空候選 {len(bear_candidates)} 檔，準備發送推播...")
    run_notification(bull_candidates, bear_candidates, session_label=session_label)
