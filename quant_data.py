import requests
import urllib3
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DEFAULT_TICKERS = {
    "2330 台積電": "2330.TW", "2317 鴻海": "2317.TW", "2454 聯發科": "2454.TW",
    "2382 廣達": "2382.TW", "3231 緯創": "3231.TW", "2603 長榮": "2603.TW",
    "2881 富邦金": "2881.TW", "2882 國泰金": "2882.TW", "3017 奇鋐": "3017.TW",
    "0050 元大台灣50": "0050.TW", "0056 元大高股息": "0056.TW",
    "00878 國泰永續高股息": "00878.TW", "00919 群益台灣精選高息": "00919.TW",
    "00929 復華台灣科技優息": "00929.TW", "00713 元大台灣高息低波": "00713.TW",
    "006208 富邦台50": "006208.TW", "00940 元大台灣價值高息": "00940.TW",
    "8069 元太": "8069.TWO", "3293 鈊象": "3293.TWO"
}

@st.cache_data(ttl=86400)
def get_all_tw_tickers():
    """動態抓取台股全市場(上市/上櫃一般股票 + 全部ETF)代號與名稱清單"""
    urls = {
        "TW": "https://twse.com.tw",
        "TWO": "https://twse.com.tw"
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    ticker_dict = {}

    for suffix, url in urls.items():
        try:
            res = requests.get(url, headers=headers, timeout=12, verify=False)
            res.encoding = 'big5'
            dfs = pd.read_html(res.text)
            if not dfs:
                continue
            df = dfs[0]
            df.columns = df.iloc[0]
            df = df.iloc[2:]
            col_name = df.columns[0]
            for item in df[col_name].dropna():
                parts = str(item).replace('\u3000', ' ').split()
                if len(parts) >= 2:
                    code = parts[0].strip()
                    name = "".join(parts[1:]).strip()
                    if (len(code) == 4 and code.isdigit()) or (code.startswith('00') and 4 <= len(code) <= 6):
                        ticker_dict[f"{code} {name}"] = f"{code}.{suffix}"
        except Exception:
            continue

    return ticker_dict if len(ticker_dict) >= 100 else DEFAULT_TICKERS

def compute_kalman_filter(series, gain=0.15):
    """BigBeluga Kalman Trend Levels 趨勢平滑演算法"""
    vals = series.values
    est = np.zeros_like(vals, dtype=float)
    est[0] = vals[0]
    for i in range(1, len(vals)):
        est[i] = est[i - 1] + gain * (vals[i] - est[i - 1])
    return pd.Series(est, index=series.index)

def fetch_advanced_kline(yf_symbol, period="6mo", interval="1d"):
    """下載K線並計算完整分析模型：Pivot、Order Block、Z-Score、LuxAlgo MSB、Kalman 趨勢線"""
    try:
        df = yf.download(yf_symbol, period=period, interval=interval, progress=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
        if len(df) < 15:
            return None

        # 1. Pivot Point 樞紐壓力支撐 (R1/R2 停利目標、S1/S2 停損防守)
        prev_h = df['High'].shift(1)
        prev_l = df['Low'].shift(1)
        prev_c = df['Close'].shift(1)
        df['Pivot'] = (prev_h + prev_l + prev_c) / 3
        df['R1'] = (2 * df['Pivot']) - prev_l
        df['S1'] = (2 * df['Pivot']) - prev_h
        df['R2'] = df['Pivot'] + (prev_h - prev_l)
        df['S2'] = df['Pivot'] - (prev_h - prev_l)

        # 2. BigBeluga Kalman Trend Levels & 通道
        df['Kalman'] = compute_kalman_filter(df['Close'], gain=0.18)
        atr = (df['High'] - df['Low']).rolling(14).mean().bfill()
        df['ATR'] = atr
        df['Kalman_Upper'] = df['Kalman'] + 1.5 * atr
        df['Kalman_Lower'] = df['Kalman'] - 1.5 * atr

        # 3. Z-Score 乖離率 (20日基準)
        ma20 = df['Close'].rolling(20).mean()
        std20 = df['Close'].rolling(20).std().replace(0, np.nan)
        df['Z_Score'] = ((df['Close'] - ma20) / std20).fillna(0)

        # 4. LuxAlgo MSB (Market Structure Break 市場結構突破訊號)
        swing_high = df['High'].rolling(10).max().shift(1)
        swing_low = df['Low'].rolling(10).min().shift(1)
        df['MSB_Bull'] = (df['Close'] > swing_high) & (df['Close'].shift(1) <= swing_high.shift(1))
        df['MSB_Bear'] = (df['Close'] < swing_low) & (df['Close'].shift(1) >= swing_low.shift(1))

        # 5. Order Block (機構訂單塊識別：實體大於1.3倍ATR之關鍵K棒)
        body = (df['Close'] - df['Open']).abs()
        df['Bull_OB'] = (df['Close'] > df['Open']) & (body > 1.3 * atr)
        df['Bear_OB'] = (df['Close'] < df['Open']) & (body > 1.3 * atr)

        # 6. 量能與短中期均線
        df['MA5'] = df['Close'].rolling(5).mean().bfill()
        df['MA20'] = ma20.bfill()
        df['Vol_MA5'] = df['Volume'].rolling(5).mean().bfill()
        return df
    except Exception:
        return None

def analyze_kline_signal(df):
    """K線多維度技術模型綜合診斷（產出多空評分、進場價、停利點、停損點與操作建議）"""
    last = df.iloc[-1]
    prev = df.iloc[-2]
    close = float(last['Close'])
    kalman = float(last['Kalman'])
    z_score = float(last['Z_Score'])
    r1 = float(last['R1'])
    s1 = float(last['S1'])
    vol_ratio = float(last['Volume']) / max(float(last['Vol_MA5']), 1)

    score = 50
    reasons = []

    # Kalman 趨勢判斷
    if close > kalman:
        score += 18
        reasons.append("收盤站上 Kalman 趨勢線（多頭結構）")
    else:
        score -= 18
        reasons.append("收盤跌破 Kalman 趨勢線（空頭結構）")

    # LuxAlgo MSB 結構突破
    if df['MSB_Bull'].tail(3).any():
        score += 15
        reasons.append("近3日觸發 LuxAlgo 多頭結構突破 (MSB↑)")
    if df['MSB_Bear'].tail(3).any():
        score -= 15
        reasons.append("近3日觸發 LuxAlgo 空頭結構跌破 (MSB↓)")

    # Z-Score 乖離率評估
    if z_score > 2.0:
        score -= 10
        reasons.append(f"Z-Score 達 {z_score:.2f}（短線正乖離過熱，防回檔）")
    elif z_score < -2.0:
        score += 10
        reasons.append(f"Z-Score 達 {z_score:.2f}（短線超賣負乖離，醞釀反彈）")
    else:
        reasons.append(f"Z-Score 為 {z_score:.2f}（乖離率處於健康區間）")

    # 量能配合
    if vol_ratio >= 1.3:
        score += 7 if close >= float(prev['Close']) else -7
        reasons.append(f"成交量放大至 5 日均量 {vol_ratio:.1f} 倍")

    score = max(0, min(100, score))

    if score >= 60:
        direction = "🔴 偏多操作 (做多觀察)"
        entry_price = round(close, 2)
        take_profit = round(max(r1, close * 1.04), 2)
        stop_loss = round(min(s1, close * 0.97), 2)
    elif score <= 40:
        direction = "🟢 偏空操作 (反彈空/避開)"
        entry_price = round(close, 2)
        take_profit = round(min(s1, close * 0.96), 2)
        stop_loss = round(max(r1, close * 1.03), 2)
    else:
        direction = "🟡 區間震盪 (高出低進)"
        entry_price = round(float(last['Pivot']), 2)
        take_profit = round(r1, 2)
        stop_loss = round(s1, 2)

    return {
        "score": score,
        "direction": direction,
        "entry_price": entry_price,
        "take_profit": take_profit,
        "stop_loss": stop_loss,
        "reasons": reasons
    }

@st.cache_data(ttl=1800)
def fetch_institutional_data():
    """抓取證交所最新三大法人買賣超明細 (每日 15:30 後更新最完整)"""
    headers = {"User-Agent": "Mozilla/5.0"}
    for days_back in range(0, 6):
        target_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y%m%d")
        url = f"https://twse.com.tw{target_date}&selectType=ALLBUT0999&response=json"
        try:
            res = requests.get(url, headers=headers, timeout=10, verify=False).json()
            if res.get("stat") == "OK" and "data" in res and len(res["data"]) > 0:
                df = pd.DataFrame(res["data"], columns=res["fields"])
                df['證券代號'] = df['證券代號'].str.strip()
                df['證券名稱'] = df['證券名稱'].str.strip()
                foreign_col = [c for c in df.columns if '外陸資買賣超股數' in c][0]
                trust_col = [c for c in df.columns if '投信買賣超股數' in c][0]
                df['外資張數'] = (pd.to_numeric(df[foreign_col].str.replace(',', ''), errors='coerce').fillna(0) / 1000).round(0)
                df['投信張數'] = (pd.to_numeric(df[trust_col].str.replace(',', ''), errors='coerce').fillna(0) / 1000).round(0)
                df['法人合計張數'] = (df['外資張數'] + df['投信張數']).round(0)
                df['資料日期'] = target_date
                return df[['證券代號', '證券名稱', '外資張數', '投信張數', '法人合計張數', '資料日期']]
        except Exception:
            continue
    return pd.DataFrame()
