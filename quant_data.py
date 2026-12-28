import requests
import urllib3
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

FALLBACK_TICKERS = {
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
    """動態抓取台股全市場(上市/上櫃全部個股 + 全部ETF)代號與中文名稱"""
    urls = {
        "TW": "https://twse.com.tw",
        "TWO": "https://twse.com.tw"
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    ticker_dict = {}

    for suffix, url in urls.items():
        try:
            res = requests.get(url, headers=headers, timeout=15, verify=False)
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

    return ticker_dict if len(ticker_dict) >= 100 else FALLBACK_TICKERS

def resolve_custom_ticker(raw_input, ticker_dict):
    """無限制解析器：支援中文名稱模糊搜尋（如 '台積'、'高股息'）與任何代號"""
    query = raw_input.strip()
    if not query:
        return "2330 台積電", "2330.TW"
    if query in ticker_dict:
        return query, ticker_dict[query]

    # 1. 優先進行全市場中文名稱與代號模糊比對
    matches = [k for k in ticker_dict.keys() if query.upper() in k.upper()]
    if matches:
        # 優先回傳代號完全開頭相符或名稱最短最精準者
        matches.sort(key=lambda x: (not x.startswith(query), len(x)))
        best_match = matches[0]
        return best_match, ticker_dict[best_match]

    # 2. 若不在清單內，自動嘗試上市(.TW)與上櫃(.TWO)
    code = query.split()[0].upper()
    if code.endswith(".TW") or code.endswith(".TWO"):
        return code, code
    for suffix in ["TW", "TWO"]:
        sym = f"{code}.{suffix}"
        test_df = yf.download(sym, period="5d", progress=False)
        if test_df is not None and not test_df.empty:
            return f"{code} (自訂查詢)", sym
    return f"{code}.TW", f"{code}.TW"

def calc_epanechnikov_kernel(series, bandwidth=14):
    bw = max(2, int(bandwidth))
    weights = np.array([max(0.0, 0.75 * (1.0 - ((i ** 2) / (bw ** 2)) ** 2)) for i in range(bw)])
    sumw = weights.sum() if weights.sum() > 0 else 1.0
    vals = series.values
    n = len(vals)
    res = np.zeros(n)
    for idx in range(n):
        s = 0.0
        for i in range(bw):
            v = vals[idx - i] if idx - i >= 0 else vals[0]
            s += v * weights[i]
        res[idx] = s / sumw
    out = pd.Series(res, index=series.index)
    return out, (out > out.shift(1))

def calc_supertrend_multi(df, periods=10, multiplier=3.0):
    hl2 = (df['High'] + df['Low']) / 2.0
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift(1)).abs(),
        (df['Low'] - df['Close'].shift(1)).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / periods, adjust=False).mean()

    up = (hl2 - multiplier * atr).values.copy()
    dn = (hl2 + multiplier * atr).values.copy()
    close = df['Close'].values
    n = len(df)
    trend = np.ones(n, dtype=int)

    for i in range(1, n):
        up[i] = max(up[i], up[i - 1]) if close[i - 1] > up[i - 1] else up[i]
        dn[i] = min(dn[i], dn[i - 1]) if close[i - 1] < dn[i - 1] else dn[i]
        if trend[i - 1] == -1 and close[i] > dn[i - 1]:
            trend[i] = 1
        elif trend[i - 1] == 1 and close[i] < up[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]

    return np.where(trend == 1, up, np.nan), np.where(trend == -1, dn, np.nan), trend

def calc_sqzmom_lb(df, length=20, lengthKC=20, multKC=1.5):
    src = df['Close']
    basis = src.rolling(length).mean()
    dev = multKC * src.rolling(length).std(ddof=0)
    upperBB, lowerBB = basis + dev, basis - dev

    ma = src.rolling(lengthKC).mean()
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift(1)).abs(),
        (df['Low'] - df['Close'].shift(1)).abs()
    ], axis=1).max(axis=1)
    rangema = tr.rolling(lengthKC).mean()
    upperKC, lowerKC = ma + rangema * multKC, ma - rangema * multKC

    sqzOn = (lowerBB > lowerKC) & (upperBB < upperKC)
    sqzOff = (lowerBB < lowerKC) & (upperBB > upperKC)

    mid = ((df['High'].rolling(lengthKC).max() + df['Low'].rolling(lengthKC).min()) / 2.0 + ma) / 2.0
    delta = (src - mid).values
    val = np.zeros(len(df))
    x = np.arange(lengthKC)
    for i in range(lengthKC - 1, len(df)):
        y = delta[i - lengthKC + 1 : i + 1]
        if not np.isnan(y).any():
            m, b = np.polyfit(x, y, 1)
            val[i] = m * (lengthKC - 1) + b

    val_s = pd.Series(val, index=df.index)
    prev_val = val_s.shift(1).fillna(0)
    colors = ['#22c55e' if (v > 0 and v > pv) else ('#15803d' if v > 0 else ('#ef4444' if v < pv else '#991b1b')) for v, pv in zip(val_s, prev_val)]
    dot_colors = ['#0f172a' if on else ('#94a3b8' if off else '#3b82f6') for on, off in zip(sqzOn, sqzOff)]
    return val_s, colors, dot_colors, sqzOn

def calc_luxalgo_msb_ob(df, pivot_len=7, msb_z=0.5, max_obs=8):
    chg = df['Close'].diff()
    mom_z = ((chg - chg.rolling(50, min_periods=5).mean()) / chg.rolling(50, min_periods=5).std(ddof=0).replace(0, np.nan)).fillna(0).values
    vol_pct = df['Volume'].rolling(100, min_periods=1).rank(pct=True).values * 100.0
    highs, lows, opens, closes = df['High'].values, df['Low'].values, df['Open'].values, df['Close'].values
    n = len(df)
    last_ph, last_pl = np.nan, np.nan
    last_ph_idx, last_pl_idx = -1, -1
    msbs, obs = [], []

    for i in range(n):
        if i >= 2 * pivot_len:
            c_idx = i - pivot_len
            if highs[c_idx] == np.max(highs[c_idx - pivot_len : c_idx + pivot_len + 1]):
                last_ph, last_ph_idx = highs[c_idx], c_idx
            if lows[c_idx] == np.min(lows[c_idx - pivot_len : c_idx + pivot_len + 1]):
                last_pl, last_pl_idx = lows[c_idx], c_idx

        is_bull = (not np.isnan(last_ph)) and (closes[i] > last_ph) and (closes[i - 1] <= last_ph) and (mom_z[i] > msb_z)
        is_bear = (not np.isnan(last_pl)) and (closes[i] < last_pl) and (closes[i - 1] >= last_pl) and (mom_z[i] < -msb_z)

        if is_bull or is_bear:
            msbs.append({"idx": i, "start_idx": max(0, last_ph_idx if is_bull else last_pl_idx), "is_bull": is_bull, "level": last_ph if is_bull else last_pl})
            ob_idx = i
            for k in range(1, min(11, i + 1)):
                if (is_bull and closes[i - k] < opens[i - k]) or (is_bear and closes[i - k] > opens[i - k]):
                    ob_idx = i - k
                    break
            top, bot = highs[ob_idx], lows[ob_idx]
            score = min(100.0, abs(mom_z[i]) * 20.0 + vol_pct[i] * 0.5)
            obs.append({"start": ob_idx, "end": n - 1, "top": top, "bot": bot, "poc": (top + bot) / 2.0, "is_bull": is_bull, "score": score, "hpz": score > 80.0, "mit": False})
            if is_bull:
                last_ph = np.nan
            else:
                last_pl = np.nan

        for ob in obs:
            if not ob["mit"] and ((ob["is_bull"] and lows[i] < ob["bot"]) or ((not ob["is_bull"]) and highs[i] > ob["top"])):
                ob["mit"] = True
                ob["end"] = i

    return msbs, obs[-max_obs:]

def fetch_popco1_model(yf_symbol, period="6mo", interval="1d"):
    """自創【POPCO 1號】全模型解析 + 紅綠菱形 1~5 級強弱指標 + 全模型明細清單"""
    try:
        df = yf.download(yf_symbol, period=period, interval=interval, progress=False)
        if df is None or df.empty:
            return None, None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
        if len(df) < 25:
            return None, None

        # 1. Epanechnikov 核回歸
        df['Kernel_MA'], df['Kernel_Bull'] = calc_epanechnikov_kernel(df['Close'], bandwidth=14)

        # 2. 三段式 Supertrend (ATR 10 / 50 / 100)
        df['ST10_Up'], df['ST10_Dn'], df['ST10_Trend'] = calc_supertrend_multi(df, 10, 3.0)
        df['ST50_Up'], df['ST50_Dn'], df['ST50_Trend'] = calc_supertrend_multi(df, 50, 3.0)
        df['ST100_Up'], df['ST100_Dn'], df['ST100_Trend'] = calc_supertrend_multi(df, 100, 3.0)

        # 3. LazyBear 擠壓動能
        df['SQZ_Val'], df['SQZ_Color'], df['SQZ_DotColor'], df['SQZ_On'] = calc_sqzmom_lb(df)

        # 4. LuxAlgo MSB & 機構訂單塊 (OB)
        msbs, obs = calc_luxalgo_msb_ob(df)

        last = df.iloc[-1]
        close = float(last['Close'])
        st10, st50, st100 = int(last['ST10_Trend']), int(last['ST50_Trend']), int(last['ST100_Trend'])
        kr_val = float(last['Kernel_MA'])
        kr_bull = bool(last['Kernel_Bull'])
        sqz_val = float(last['SQZ_Val'])
        sqz_prev = float(df['SQZ_Val'].iloc[-2])
        sqz_on = bool(last['SQZ_On'])

        # 計算 5 大核心模型多空得分 (每項 +1 / -1)
        votes = [
            1 if st10 == 1 else -1,                        # 1. ST10 短線趨勢
            1 if (st50 == 1 and st100 == 1) else (-1 if (st50 == -1 and st100 == -1) else 0),  # 2. ST50/100 中長趨勢
            1 if (kr_bull and close >= kr_val) else (-1 if (not kr_bull and close < kr_val) else 0), # 3. Epanechnikov 核回歸
            1 if (msbs and msbs[-1]['is_bull']) else (-1 if msbs else 0),  # 4. LuxAlgo MSB 結構
            1 if (sqz_val > 0 and sqz_val >= sqz_prev) else (-1 if (sqz_val < 0 and sqz_val <= sqz_prev) else 0) # 5. LazyBear SQZ 動能
        ]
        net_vote = sum(votes)  # 範圍 -5 到 +5

        # 轉換為【紅/綠菱形 + 1~5級】視覺強弱系統
        if net_vote >= 0:
            level = max(1, min(5, net_vote if net_vote > 0 else 1))
            diamonds = "♦️" * level + "▫️" * (5 - level)
            strength_side = "BULL"
            strength_title = f"{diamonds} 偏多強勢 Lv.{level}" + ("【最高級・可積極入場】" if level == 5 else ("【次高級・順勢偏多】" if level == 4 else "【觀察區・等待共振】"))
        else:
            level = max(1, min(5, abs(net_vote)))
            diamonds = "❇️" * level + "▫️" * (5 - level)
            strength_side = "BEAR"
            strength_title = f"{diamonds} 偏空弱勢 Lv.{level}" + ("【最高級・可反彈放空】" if level == 5 else ("【次高級・順勢偏空】" if level == 4 else "【偏弱整理・保守觀望】"))

        # 建立全模型詳細分析清單（除 ST 外涵蓋所有模型）
        active_bull_obs = [o for o in obs if o['is_bull'] and not o['mit']]
        active_bear_obs = [o for o in obs if not o['is_bull'] and not o['mit']]
        ob_desc = "無未回補訂單塊"
        if active_bull_obs:
            top_ob = active_bull_obs[-1]
            ob_desc = f"多方支撐 OB：{top_ob['bot']:.2f}~{top_ob['top']:.2f} (品質 {top_ob['score']:.0f}%{'・HPZ高機率' if top_ob['hpz'] else ''})"
        elif active_bear_obs:
            top_ob = active_bear_obs[-1]
            ob_desc = f"空方壓力 OB：{top_ob['bot']:.2f}~{top_ob['top']:.2f} (品質 {top_ob['score']:.0f}%{'・HPZ高機率' if top_ob['hpz'] else ''})"

        model_list = [
            {"分析模型": "1. Supertrend 短線 (ATR 10)", "多空判定": "🔴 多頭支撐" if st10 == 1 else "🟢 空頭壓制", "關鍵數據與解讀": f"防守線：{last['ST10_Up']:.2f}" if st10 == 1 else f"壓力線：{last['ST10_Dn']:.2f}"},
            {"分析模型": "2. Supertrend 中長線 (ATR 50/100)", "多空判定": f"ST50 {'多' if st50==1 else '空'} / ST100 {'多' if st100==1 else '空'}", "關鍵數據與解讀": "中長線雙多頭排列" if (st50==1 and st100==1) else ("中長線雙空頭排列" if (st50==-1 and st100==-1) else "中長線多空轉換期")},
            {"分析模型": "3. Epanechnikov 最優核回歸", "多空判定": "🔴 核線向上且站穩" if (kr_bull and close >= kr_val) else "🟢 核線向下或跌破", "關鍵數據與解讀": f"核回歸均價：{kr_val:.2f}（收盤乖離 {((close-kr_val)/kr_val)*100:+.2f}%）"},
            {"分析模型": "4. LuxAlgo 市場結構突破 (MSB)", "多空判定": "🔴 多頭結構突破" if (msbs and msbs[-1]['is_bull']) else ("🟢 空頭結構跌破" if msbs else "🟡 尚未突破"), "關鍵數據與解讀": f"最近結構突破價位：{msbs[-1]['level']:.2f}" if msbs else "區間盤整中"},
            {"分析模型": "5. LuxAlgo 機構訂單塊 (OB/HPZ)", "多空判定": "🔴 機構買盤支撐" if active_bull_obs else ("🟢 機構賣壓壓制" if active_bear_obs else "🟡 籌碼中性"), "關鍵數據與解讀": ob_desc},
            {"分析模型": "6. LazyBear 擠壓動能 (SQZMOM)", "多空判定": "🔴 多方動能增強" if (sqz_val > 0 and sqz_val >= sqz_prev) else ("🟢 空方動能增強" if (sqz_val < 0 and sqz_val <= sqz_prev) else "🟡 動能收斂"), "關鍵數據與解讀": f"動能值：{sqz_val:.2f}｜狀態：{'⚫ 擠壓蓄力中(即將變盤)' if sqz_on else '⚪ 動能釋放中'}"}
        ]

        atr_14 = float((df['High'] - df['Low']).rolling(14).mean().iloc[-1])
        if strength_side == "BULL":
            entry_zone = f"{round(close - 0.3 * atr_14, 2)} ~ {round(close, 2)}"
            tp_price = round(close + 2.2 * atr_14, 2)
            sl_price = round(float(last['ST10_Up']) if not np.isnan(last['ST10_Up']) else close - 1.2 * atr_14, 2)
        else:
            entry_zone = f"{round(close, 2)} ~ {round(close + 0.3 * atr_14, 2)}"
            tp_price = round(close - 2.2 * atr_14, 2)
            sl_price = round(float(last['ST10_Dn']) if not np.isnan(last['ST10_Dn']) else close + 1.2 * atr_14, 2)

        return df, {
            "msbs": msbs,
            "obs": obs,
            "model_list": model_list,
            "popco": {
                "level": level,
                "side": strength_side,
                "strength_title": strength_title,
                "entry": entry_zone,
                "tp": tp_price,
                "sl": sl_price
            }
        }
    except Exception:
        return None, None

@st.cache_data(ttl=1800)
def fetch_institutional_data():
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
