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
    """動態抓取台股全市場(上市/上櫃一般股票 + 全部ETF)代號清單"""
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

def _kernel_weight(j, kernel_name="Laplace"):
    if kernel_name == "Gaussian":
        return np.exp(-(j ** 2) / 2.0) / np.sqrt(2.0 * np.pi)
    elif kernel_name == "Epanechnikov":
        return 0.75 * (1.0 - j ** 2) if abs(j) <= 1.0 else 0.0
    elif kernel_name == "Logistic":
        return 1.0 / (np.exp(j) + 2.0 + np.exp(-j))
    elif kernel_name == "Cosine":
        return (np.pi / 4.0) * np.cos((np.pi / 2.0) * j) if abs(j) <= 1.0 else 0.0
    elif kernel_name == "Cauchy":
        return 1.0 / (np.pi * (1.0 + j ** 2))
    else:  # 預設 Laplace (與您腳本一致)
        return 0.5 * np.exp(-abs(j))

def calc_multi_kernel_nrp(series, bandwidth=14, kernel_name="Laplace"):
    """1. ChartPrime Multi Kernel Regression (無重繪 NRP 精準版)"""
    bw = max(2, int(bandwidth))
    weights = np.array([_kernel_weight((i ** 2) / (bw ** 2), kernel_name) for i in range(bw)])
    sumw = weights.sum() if weights.sum() != 0 else 1.0
    vals = series.values
    n = len(vals)
    nrp_sum = np.full(n, np.nan)
    for idx in range(n):
        s = 0.0
        for i in range(bw):
            v = vals[idx - i] if idx - i >= 0 else vals[0]
            s += v * weights[i]
        nrp_sum[idx] = s / sumw
    res = pd.Series(nrp_sum, index=series.index)
    direction = (res - res.shift(1)) > 0
    return res, direction

def calc_supertrend(df, periods=10, multiplier=3.0):
    """2. Supertrend 超級趨勢線與 Buy/Sell 轉折訊號"""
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
    buy_sig[0] = False
    sell_sig[0] = False
    return up_line, dn_line, trend, buy_sig, sell_sig

def calc_sqzmom_lb(df, length=20, lengthKC=20, multKC=1.5):
    """3. LazyBear Squeeze Momentum Indicator (SQZMOM_LB)"""
    src = df['Close']
    basis = src.rolling(length).mean()
    dev = multKC * src.rolling(length).std(ddof=0)
    upperBB = basis + dev
    lowerBB = basis - dev

    ma = src.rolling(lengthKC).mean()
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift(1)).abs(),
        (df['Low'] - df['Close'].shift(1)).abs()
    ], axis=1).max(axis=1)
    rangema = tr.rolling(lengthKC).mean()
    upperKC = ma + rangema * multKC
    lowerKC = ma - rangema * multKC

    sqzOn = (lowerBB > lowerKC) & (upperBB < upperKC)
    sqzOff = (lowerBB < lowerKC) & (upperBB > upperKC)

    mid = ((df['High'].rolling(lengthKC).max() + df['Low'].rolling(lengthKC).min()) / 2.0 + ma) / 2.0
    delta = (src - mid).values
    val = np.full(len(df), np.nan)
    x = np.arange(lengthKC)
    for i in range(lengthKC - 1, len(df)):
        y = delta[i - lengthKC + 1 : i + 1]
        if not np.isnan(y).any():
            m, b = np.polyfit(x, y, 1)
            val[i] = m * (lengthKC - 1) + b

    val_s = pd.Series(val, index=df.index).fillna(0)
    prev_val = val_s.shift(1).fillna(0)
    colors = []
    for v, pv in zip(val_s, prev_val):
        if v > 0:
            colors.append('#22c55e' if v > pv else '#15803d')  # lime / green
        else:
            colors.append('#ef4444' if v < pv else '#991b1b')  # red / maroon
    sqz_colors = ['#0f172a' if on else ('#94a3b8' if off else '#3b82f6') for on, off in zip(sqzOn, sqzOff)]
    return val_s, colors, sqz_colors, sqzOn, sqzOff

def calc_luxalgo_msb_ob(df, pivot_len=7, msb_z=0.5, max_obs=10):
    """4. LuxAlgo Market Structure Break & OB Probability Toolkit"""
    chg = df['Close'].diff()
    avg_chg = chg.rolling(50).mean()
    std_chg = chg.rolling(50).std(ddof=0).replace(0, np.nan)
    mom_z = ((chg - avg_chg) / std_chg).fillna(0).values
    vol_pct = df['Volume'].rolling(100, min_periods=1).rank(pct=True).values * 100.0

    highs = df['High'].values
    lows = df['Low'].values
    opens = df['Open'].values
    closes = df['Close'].values
    n = len(df)

    last_ph, last_pl = np.nan, np.nan
    last_ph_idx, last_pl_idx = -1, -1
    msbs = []
    obs = []
    total_obs, total_mit = 0, 0

    for i in range(n):
        if i >= 2 * pivot_len:
            c_idx = i - pivot_len
            win_h = highs[c_idx - pivot_len : c_idx + pivot_len + 1]
            if highs[c_idx] == np.max(win_h):
                last_ph, last_ph_idx = highs[c_idx], c_idx
            win_l = lows[c_idx - pivot_len : c_idx + pivot_len + 1]
            if lows[c_idx] == np.min(win_l):
                last_pl, last_pl_idx = lows[c_idx], c_idx

        is_bull = (not np.isnan(last_ph)) and (closes[i] > last_ph) and (closes[i - 1] <= last_ph) and (mom_z[i] > msb_z)
        is_bear = (not np.isnan(last_pl)) and (closes[i] < last_pl) and (closes[i - 1] >= last_pl) and (mom_z[i] < -msb_z)

        if is_bull or is_bear:
            total_obs += 1
            lvl = last_ph if is_bull else last_pl
            start_idx = last_ph_idx if is_bull else last_pl_idx
            msbs.append({"idx": i, "start_idx": max(0, start_idx), "is_bull": is_bull, "level": lvl})

            ob_idx = i
            for k in range(1, min(11, i + 1)):
                if (is_bull and closes[i - k] < opens[i - k]) or (is_bear and closes[i - k] > opens[i - k]):
                    ob_idx = i - k
                    break

            top, bot = highs[ob_idx], lows[ob_idx]
            score = min(100.0, abs(mom_z[i]) * 20.0 + vol_pct[i] * 0.5)
            obs.append({
                "start": ob_idx, "end": n - 1, "top": top, "bot": bot,
                "poc": (top + bot) / 2.0, "is_bull": is_bull,
                "score": score, "hpz": score > 80.0, "mit": False
            })
            if is_bull:
                last_ph = np.nan
            else:
                last_pl = np.nan

        for ob in obs:
            if not ob["mit"]:
                if (ob["is_bull"] and lows[i] < ob["bot"]) or ((not ob["is_bull"]) and highs[i] > ob["top"]):
                    ob["mit"] = True
                    ob["end"] = i
                    total_mit += 1

    reliability = round((total_mit / total_obs) * 100.0, 1) if total_obs > 0 else 0.0
    active_hpz = sum(1 for o in obs[-max_obs:] if o["hpz"] and not o["mit"])
    return msbs, obs[-max_obs:], {"reliability": reliability, "hpz_count": active_hpz, "total_obs": total_obs}

def fetch_full_model_data(yf_symbol, period="6mo", interval="1d", kernel_type="Laplace"):
    """整合下載K線與四大指標運算"""
    try:
        df = yf.download(yf_symbol, period=period, interval=interval, progress=False)
        if df is None or df.empty:
            return None, None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
        if len(df) < 25:
            return None, None

        # Pivot 停利停損基準
        prev_h, prev_l, prev_c = df['High'].shift(1), df['Low'].shift(1), df['Close'].shift(1)
        df['Pivot'] = (prev_h + prev_l + prev_c) / 3.0
        df['R1'] = (2.0 * df['Pivot']) - prev_l
        df['S1'] = (2.0 * df['Pivot']) - prev_h

        # 1. Multi Kernel Regression
        df['Kernel_MA'], df['Kernel_Bull'] = calc_multi_kernel_nrp(df['Close'], bandwidth=14, kernel_name=kernel_type)

        # 2. Supertrend
        df['ST_Up'], df['ST_Dn'], df['ST_Trend'], df['ST_Buy'], df['ST_Sell'] = calc_supertrend(df, periods=10, multiplier=3.0)

        # 3. Squeeze Momentum
        df['SQZ_Val'], df['SQZ_Color'], df['SQZ_DotColor'], df['SQZ_On'], df['SQZ_Off'] = calc_sqzmom_lb(df)

        # 4. LuxAlgo MSB & OB
        msbs, obs, lux_stats = calc_luxalgo_msb_ob(df, pivot_len=7, msb_z=0.5, max_obs=10)

        # 四大指標多空共振診斷
        last = df.iloc[-1]
        close = float(last['Close'])
        st_bull = int(last['ST_Trend']) == 1
        kr_bull = bool(last['Kernel_Bull'])
        sqz_val = float(last['SQZ_Val'])
        sqz_on = bool(last['SQZ_On'])

        score = 50 + (20 if st_bull else -20) + (15 if kr_bull else -15) + (15 if sqz_val > 0 else -15)
        score = max(0, min(100, score))

        reasons = [
            f"Supertrend {'多頭防護' if st_bull else '空頭壓制'}",
            f"Kernel({kernel_type}) {'向上' if kr_bull else '向下'}",
            f"SQZ動能 {'偏多' if sqz_val > 0 else '偏空'} ({'擠壓蓄力中⚫' if sqz_on else '動能釋放⚪'})"
        ]
        if msbs:
            last_msb = msbs[-1]
            reasons.append(f"最近結構：{'多頭 MSB↑' if last_msb['is_bull'] else '空頭 MSB↓'}")

        if score >= 60:
            direction = "🔴 四大指標共振偏多（做多觀察）"
            tp = round(max(float(last['R1']), close * 1.04), 2)
            sl = round(float(last['ST_Up']) if not np.isnan(last['ST_Up']) else close * 0.97, 2)
        elif score <= 40:
            direction = "🟢 四大指標共振偏空（反彈空/觀望）"
            tp = round(min(float(last['S1']), close * 0.96), 2)
            sl = round(float(last['ST_Dn']) if not np.isnan(last['ST_Dn']) else close * 1.03, 2)
        else:
            direction = "🟡 多空指標分歧（區間震盪）"
            tp = round(float(last['R1']), 2)
            sl = round(float(last['S1']), 2)

        meta = {
            "msbs": msbs,
            "obs": obs,
            "lux_stats": lux_stats,
            "diag": {
                "score": score,
                "direction": direction,
                "entry": round(close, 2),
                "tp": tp,
                "sl": sl,
                "reasons": reasons
            }
        }
        return df, meta
    except Exception:
        return None, None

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
