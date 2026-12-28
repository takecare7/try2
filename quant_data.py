import requests
import urllib3
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

@st.cache_data(ttl=86400)
def get_all_tw_tickers():
    """動態抓取台股全市場(上市/上櫃全部個股 + 全部ETF)代號清單"""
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
    return ticker_dict

def resolve_custom_ticker(raw_input, ticker_dict):
    """無限制解析器：支援從清單選取，或直接輸入任何代號自動判斷上市(.TW)/上櫃(.TWO)"""
    if raw_input in ticker_dict:
        return raw_input, ticker_dict[raw_input]
    code = raw_input.strip().split()[0].upper()
    if code.endswith(".TW") or code.endswith(".TWO"):
        return code, code
    # 先測試上市 .TW，無資料則自動切換上櫃 .TWO
    for suffix in ["TW", "TWO"]:
        sym = f"{code}.{suffix}"
        test_df = yf.download(sym, period="5d", progress=False)
        if test_df is not None and not test_df.empty:
            return f"{code} (自訂查詢)", sym
    return f"{code}.TW", f"{code}.TW"

def calc_epanechnikov_kernel(series, bandwidth=14):
    """理論最優均方誤差 Epanechnikov 核回歸 (無重繪 NRP 版)"""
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
    """計算指定 ATR 週期之 Supertrend"""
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

    up_line = np.where(trend == 1, up, np.nan)
    dn_line = np.where(trend == -1, dn, np.nan)
    buy_sig = (trend == 1) & (np.roll(trend, 1) == -1)
    sell_sig = (trend == -1) & (np.roll(trend, 1) == 1)
    buy_sig[0], sell_sig[0] = False, False
    return up_line, dn_line, trend, buy_sig, sell_sig

def calc_sqzmom_lb(df, length=20, lengthKC=20, multKC=1.5):
    """LazyBear Squeeze Momentum 擠壓動能指標"""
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
    """LuxAlgo 機構訂單塊 (OB) 與市場結構突破 (MSB)"""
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
    """自創最強【POPCO 1號】多維度共振分析模型"""
    try:
        df = yf.download(yf_symbol, period=period, interval=interval, progress=False)
        if df is None or df.empty:
            return None, None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
        if len(df) < 25:
            return None, None

        # 1. 最優 Epanechnikov 核回歸
        df['Kernel_MA'], df['Kernel_Bull'] = calc_epanechnikov_kernel(df['Close'], bandwidth=14)

        # 2. 三段式 Supertrend (ATR 10 / 50 / 100)
        df['ST10_Up'], df['ST10_Dn'], df['ST10_Trend'], df['ST10_Buy'], df['ST10_Sell'] = calc_supertrend_multi(df, 10, 3.0)
        df['ST50_Up'], df['ST50_Dn'], df['ST50_Trend'], _, _ = calc_supertrend_multi(df, 50, 3.0)
        df['ST100_Up'], df['ST100_Dn'], df['ST100_Trend'], _, _ = calc_supertrend_multi(df, 100, 3.0)

        # 3. LazyBear 擠壓動能
        df['SQZ_Val'], df['SQZ_Color'], df['SQZ_DotColor'], df['SQZ_On'] = calc_sqzmom_lb(df)

        # 4. LuxAlgo 機構訂單塊與 MSB
        msbs, obs = calc_luxalgo_msb_ob(df)

        # === POPCO 1號 專屬演算法：三週期趨勢權重 + 核回歸斜率 + 機構OB支撐 + 擠壓動能 ===
        last = df.iloc[-1]
        close = float(last['Close'])
        st10, st50, st100 = int(last['ST10_Trend']), int(last['ST50_Trend']), int(last['ST100_Trend'])
        kr_bull = bool(last['Kernel_Bull'])
        sqz_val = float(last['SQZ_Val'])
        sqz_prev = float(df['SQZ_Val'].iloc[-2])

        # 滿分 100 分結構計算
        popco_score = 50
        popco_score += 15 if st10 == 1 else -15    # 短線動能
        popco_score += 12 if st50 == 1 else -12    # 中波段方向
        popco_score += 8 if st100 == 1 else -8     # 長線牛熊基底
        popco_score += 10 if kr_bull else -10      # Epanechnikov 核回歸斜率
        popco_score += 5 if sqz_val > sqz_prev else -5  # 動能加速度
        popco_score = max(0, min(100, popco_score))

        # 計算 POPCO 1號動態進場、停利、移動停損點
        atr_14 = float((df['High'] - df['Low']).rolling(14).mean().iloc[-1])
        if popco_score >= 65:
            signal_label = "🔥 POPCO 1號【強力多頭共振】"
            entry_zone = f"{round(close - 0.3 * atr_14, 2)} ~ {round(close, 2)}"
            tp_price = round(close + 2.2 * atr_14, 2)
            sl_price = round(float(last['ST10_Up']) if not np.isnan(last['ST10_Up']) else close - 1.2 * atr_14, 2)
        elif popco_score <= 35:
            signal_label = "❄️ POPCO 1號【強力空頭共振】"
            entry_zone = f"{round(close, 2)} ~ {round(close + 0.3 * atr_14, 2)}"
            tp_price = round(close - 2.2 * atr_14, 2)
            sl_price = round(float(last['ST10_Dn']) if not np.isnan(last['ST10_Dn']) else close + 1.2 * atr_14, 2)
        else:
            signal_label = "⚖️ POPCO 1號【多空震盪洗盤】"
            entry_zone = f"{round(float(last['Kernel_MA']), 2)} (貼近核回歸線低接)"
            tp_price = round(close + 1.5 * atr_14, 2)
            sl_price = round(close - 1.2 * atr_14, 2)

        tags = [
            f"ST三線({'多' if st10==1 else '空'}/{'多' if st50==1 else '空'}/{'多' if st100==1 else '空'})",
            f"Epanechnikov{'向上' if kr_bull else '向下'}",
            f"SQZ動能{'增強' if sqz_val > sqz_prev else '減弱'}"
        ]

        return df, {
            "msbs": msbs,
            "obs": obs,
            "popco": {
                "score": popco_score,
                "label": signal_label,
                "entry": entry_zone,
                "tp": tp_price,
                "sl": sl_price,
                "tags": tags
            }
        }
    except Exception:
        return None, None

@st.cache_data(ttl=1800)
def fetch_institutional_data():
    """抓取證交所最新三大法人買賣超明細"""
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
