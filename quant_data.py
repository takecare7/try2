import requests
import urllib3
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

US_CN_ALIAS = {
    "輝達": "NVDA", "英偉達": "NVDA", "蘋果": "AAPL", "特斯拉": "TSLA",
    "微軟": "MSFT", "谷歌": "GOOGL", "亞馬遜": "AMZN", "臉書": "META",
    "超微": "AMD", "博通": "AVGO", "台積電ADR": "TSM", "美光": "MU",
    "英特爾": "INTC", "網飛": "NFLX", "好市多": "COST", "標普500": "SPY",
    "納斯達克": "QQQ", "費半": "SOXX"
}

@st.cache_data(ttl=43200, show_spinner=False)
def _load_tw_market_directory():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    directory = {}

    isin_base = "https://" + "isin." + "twse.com.tw/isin/C_public.jsp?strMode="
    for suffix, mode in [("TW", "2"), ("TWO", "4")]:
        try:
            res = requests.get(isin_base + mode, headers=headers, timeout=12, verify=False)
            res.encoding = "big5"
            dfs = pd.read_html(res.text)
            if dfs:
                df = dfs[0]
                df.columns = df.iloc[0]
                for item in df.iloc[2:, 0].dropna():
                    parts = str(item).replace("\u3000", " ").split()
                    if len(parts) >= 2:
                        code, name = parts[0].strip(), "".join(parts[1:]).strip()
                        if (len(code) == 4 and code.isdigit()) or (code.startswith("00") and 4 <= len(code) <= 6):
                            directory[f"{code} {name}"] = f"{code}.{suffix}"
        except Exception:
            continue

    if len(directory) < 500:
        try:
            tw_api = "https://" + "openapi." + "twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
            r_tw = requests.get(tw_api, headers=headers, timeout=10, verify=False).json()
            for row in r_tw:
                c, n = str(row.get("Code", "")).strip(), str(row.get("Name", "")).strip()
                if c and n:
                    directory[f"{c} {n}"] = f"{c}.TW"
        except Exception:
            pass
        try:
            two_api = "https://" + "www." + "tpex.org.tw/openapi/v1/tpex_mainboard_quotes"
            r_two = requests.get(two_api, headers=headers, timeout=10, verify=False).json()
            for row in r_two:
                c, n = str(row.get("SecuritiesCompanyCode", "")).strip(), str(row.get("CompanyName", "")).strip()
                if c and n:
                    directory[f"{c} {n}"] = f"{c}.TWO"
        except Exception:
            pass

    return directory

def _search_yahoo_global(query):
    try:
        url = "https://" + "query2.finance." + "yahoo.com"
        params = {"q": query, "quotesCount": 12, "newsCount": 0}
        headers = {"User-Agent": "Mozilla/5.0"}
        res = requests.get(url, params=params, headers=headers, timeout=8).json()
        quotes = res.get("quotes", [])
        for q in quotes:
            sym = q.get("symbol", "")
            if sym.endswith(".TW") or sym.endswith(".TWO"):
                name = q.get("shortname") or q.get("longname") or sym
                return f"{sym.split('.')[0]} {name}", sym
        for q in quotes:
            if q.get("quoteType") in ["EQUITY", "ETF", "INDEX"]:
                sym = q.get("symbol", "")
                name = q.get("shortname") or q.get("longname") or sym
                return f"{sym} ({name})", sym
    except Exception:
        pass
    return None, None

def resolve_free_query(user_input):
    query = str(user_input).strip()
    if not query:
        return "3037 欣興", "3037.TW"

    if query in US_CN_ALIAS:
        sym = US_CN_ALIAS[query]
        return f"{sym} {query}", sym

    directory = _load_tw_market_directory()
    if query in directory:
        return query, directory[query]

    matches = [k for k in directory.keys() if query.upper() in k.upper()]
    if matches:
        exact_name = [m for m in matches if m.split(" ", 1)[-1] == query]
        if exact_name:
            return exact_name[0], directory[exact_name[0]]
        exact_code = [m for m in matches if m.split(" ", 1)[0] == query.upper()]
        if exact_code:
            return exact_code[0], directory[exact_code[0]]
        matches.sort(key=lambda x: (not x.startswith(query), len(x)))
        return matches[0], directory[matches[0]]

    token = query.split()[0].upper()
    if token.isalpha() and 1 <= len(token) <= 6:
        test_us = yf.download(token, period="5d", progress=False)
        if test_us is not None and not test_us.empty:
            return f"{token} (美股)", token

    yf_label, yf_sym = _search_yahoo_global(query)
    if yf_sym:
        return yf_label, yf_sym

    if token.endswith(".TW") or token.endswith(".TWO"):
        return token, token
    for suffix in ["TW", "TWO"]:
        sym = f"{token}.{suffix}"
        test_df = yf.download(sym, period="5d", progress=False)
        if test_df is not None and not test_df.empty:
            return f"{token} ({suffix})", sym

    return query, token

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
    basis = src.rolling(length, min_periods=5).mean()
    dev = multKC * src.rolling(length, min_periods=5).std(ddof=0)
    upperBB, lowerBB = basis + dev, basis - dev

    ma = src.rolling(lengthKC, min_periods=5).mean()
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift(1)).abs(),
        (df['Low'] - df['Close'].shift(1)).abs()
    ], axis=1).max(axis=1)
    rangema = tr.rolling(lengthKC, min_periods=5).mean()
    upperKC, lowerKC = ma + rangema * multKC, ma - rangema * multKC

    sqzOn = (lowerBB > lowerKC) & (upperBB < upperKC)
    sqzOff = (lowerBB < lowerKC) & (upperBB > upperKC)

    mid = ((df['High'].rolling(lengthKC, min_periods=5).max() + df['Low'].rolling(lengthKC, min_periods=5).min()) / 2.0 + ma) / 2.0
    delta = (src - mid).fillna(0).values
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
    msb_bull_arr = np.zeros(n, dtype=bool)
    msb_bear_arr = np.zeros(n, dtype=bool)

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
            if is_bull:
                msb_bull_arr[i] = True
            else:
                msb_bear_arr[i] = True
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

    return msbs, obs[-max_obs:], msb_bull_arr, msb_bear_arr

def fetch_popco_v1_model(yf_symbol, period="6mo", interval="1d"):
    try:
        if interval == "5m":
            valid_period = "5d" if period in ["5d", "1mo", "3mo"] else "1mo"
        elif interval in ["15m", "30m", "60m"]:
            valid_period = "1mo"
        else:
            valid_period = period

        df = yf.download(yf_symbol, period=valid_period, interval=interval, progress=False)
        if df is None or df.empty:
            return None, None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
        if len(df) < 15:
            return None, None

        if df.index.tz is not None:
            df.index = df.index.tz_convert('Asia/Taipei')
        if interval in ["5m", "15m", "30m", "60m"]:
            df['Bar_Label'] = df.index.strftime("%m/%d %H:%M")
        else:
            df['Bar_Label'] = df.index.strftime("%Y-%m-%d")

        df['Kernel_MA'], df['Kernel_Bull'] = calc_epanechnikov_kernel(df['Close'], bandwidth=14)
        df['ST10_Up'], df['ST10_Dn'], df['ST10_Trend'] = calc_supertrend_multi(df, 10, 3.0)
        df['ST50_Up'], df['ST50_Dn'], df['ST50_Trend'] = calc_supertrend_multi(df, 50, 3.0)
        df['ST100_Up'], df['ST100_Dn'], df['ST100_Trend'] = calc_supertrend_multi(df, 100, 3.0)
        df['SQZ_Val'], df['SQZ_Color'], df['SQZ_DotColor'], df['SQZ_On'] = calc_sqzmom_lb(df)
        msbs, obs, msb_bull_arr, msb_bear_arr = calc_luxalgo_msb_ob(df)

        n = len(df)
        diamond_lvl = np.zeros(n, dtype=int)
        vol_ma5 = df['Volume'].rolling(5, min_periods=1).mean().bfill()

        for i in range(n):
            v1 = 1 if df['ST10_Trend'].iloc[i] == 1 else -1
            v2 = 1 if (df['ST50_Trend'].iloc[i] == 1 and df['ST100_Trend'].iloc[i] == 1) else (-1 if (df['ST50_Trend'].iloc[i] == -1 and df['ST100_Trend'].iloc[i] == -1) else 0)
            v3 = 1 if (df['Kernel_Bull'].iloc[i] and df['Close'].iloc[i] >= df['Kernel_MA'].iloc[i]) else (-1 if (not df['Kernel_Bull'].iloc[i] and df['Close'].iloc[i] < df['Kernel_MA'].iloc[i]) else 0)
            v4 = 1 if msb_bull_arr[i] else (-1 if msb_bear_arr[i] else (1 if df['Close'].iloc[i] > df['Kernel_MA'].iloc[i] else -1))
            sqz_now = df['SQZ_Val'].iloc[i]
            sqz_pre = df['SQZ_Val'].iloc[i - 1] if i > 0 else 0
            v5 = 1 if (sqz_now > 0 and sqz_now >= sqz_pre) else (-1 if (sqz_now < 0 and sqz_now <= sqz_pre) else 0)
            net = v1 + v2 + v3 + v4 + v5
            diamond_lvl[i] = max(1, min(5, net)) if net >= 0 else -max(1, min(5, abs(net)))

        df['Diamond_Lvl'] = diamond_lvl

        show_plot_diamond = np.zeros(n, dtype=int)
        for i in range(1, n):
            curr_v, prev_v = diamond_lvl[i], diamond_lvl[i - 1]
            flipped = (curr_v > 0 and prev_v < 0) or (curr_v < 0 and prev_v > 0)
            reached_peak = (abs(curr_v) == 5 and abs(prev_v) < 5)
            if flipped or reached_peak or i == n - 1:
                show_plot_diamond[i] = curr_v
        df['Plot_Diamond'] = show_plot_diamond

        last = df.iloc[-1]
        close = float(last['Close'])
        st10, st50, st100 = int(last['ST10_Trend']), int(last['ST50_Trend']), int(last['ST100_Trend'])
        kr_val = float(last['Kernel_MA'])
        kr_bull = bool(last['Kernel_Bull'])
        sqz_val = float(last['SQZ_Val'])
        sqz_prev = float(df['SQZ_Val'].iloc[-2])
        sqz_on = bool(last['SQZ_On'])
        cur_dlvl = int(last['Diamond_Lvl'])
        vol_ratio = float(last['Volume']) / max(float(vol_ma5.iloc[-1]), 1.0)

        st_bull_cnt = sum([1 for x in [st10, st50, st100] if x == 1])
        st_summary_text = f"{st_bull_cnt}多{3 - st_bull_cnt}空 ({'多' if st10==1 else '空'}/{'多' if st50==1 else '空'}/{'多' if st100==1 else '空'})"
        kr_summary_text = f"{'多頭向上' if kr_bull else '空頭向下'} ({kr_val:.2f})"
        active_bull_obs = [o for o in obs if o['is_bull'] and not o['mit']]
        active_bear_obs = [o for o in obs if not o['is_bull'] and not o['mit']]
        if active_bull_obs:
            ob_summary_text = f"多方支撐 {active_bull_obs[-1]['bot']:.1f}~{active_bull_obs[-1]['top']:.1f}"
        elif active_bear_obs:
            ob_summary_text = f"空方壓力 {active_bear_obs[-1]['bot']:.1f}~{active_bear_obs[-1]['top']:.1f}"
        else:
            ob_summary_text = "無未回補 OB"
        sqz_summary_text = f"{'蓄力擠壓⚫' if sqz_on else '動能釋放⚪'} ({sqz_val:+.2f})"

        abs_lvl = abs(cur_dlvl)
        if cur_dlvl > 0:
            diamonds = "♦️" * abs_lvl + "▫️" * (5 - abs_lvl)
            strength_side = "BULL"
            strength_title = f"POPCO V1 ｜ {diamonds} 偏多強勢 Lv.{abs_lvl}" + ("【最高 5 級・可積極入場】" if abs_lvl == 5 else ("【4 級・順勢偏多】" if abs_lvl == 4 else "【觀望・等待 5 級共振】"))
        else:
            diamonds = "❇️" * abs_lvl + "▫️" * (5 - abs_lvl)
            strength_side = "BEAR"
            strength_title = f"POPCO V1 ｜ {diamonds} 偏空弱勢 Lv.{abs_lvl}" + ("【最高 5 級・可反彈放空】" if abs_lvl == 5 else ("【4 級・順勢偏空】" if abs_lvl == 4 else "【偏弱整理・保守觀望】"))

        model_list = [
            {"分析模型": "1. Supertrend 三週期共振 (10/50/100)", "多空判定": st_summary_text, "關鍵數據與解讀": f"短線防護：{last['ST10_Up']:.2f}" if st10 == 1 else f"短線壓力：{last['ST10_Dn']:.2f}"},
            {"分析模型": "2. Epanechnikov 最優核回歸", "多空判定": "🔴 核線向上且站穩" if (kr_bull and close >= kr_val) else "🟢 核線向下或跌破", "關鍵數據與解讀": f"核回歸均價：{kr_val:.2f}（收盤乖離 {((close-kr_val)/kr_val)*100:+.2f}%）"},
            {"分析模型": "3. LuxAlgo 市場結構突破 (MSB)", "多空判定": "🔴 多頭結構突破" if (msbs and msbs[-1]['is_bull']) else ("🟢 空頭結構跌破" if msbs else "🟡 尚未突破"), "關鍵數據與解讀": f"最近突破價位：{msbs[-1]['level']:.2f}" if msbs else "區間盤整中"},
            {"分析模型": "4. LuxAlgo 機構訂單塊 (OB/HPZ)", "多空判定": "🔴 機構買盤支撐" if active_bull_obs else ("🟢 機構賣壓壓制" if active_bear_obs else "🟡 籌碼中性"), "關鍵數據與解讀": ob_summary_text},
            {"分析模型": "5. LazyBear 擠壓動能 (SQZMOM)", "多空判定": "🔴 多方動能增強" if (sqz_val > 0 and sqz_val >= sqz_prev) else ("🟢 空方動能增強" if (sqz_val < 0 and sqz_val <= sqz_prev) else "🟡 動能收斂"), "關鍵數據與解讀": f"{sqz_summary_text}｜量比 {vol_ratio:.2f}x"}
        ]

        atr_14 = float((df['High'] - df['Low']).rolling(14, min_periods=1).mean().iloc[-1])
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
            "summary_cards": {
                "st": st_summary_text,
                "kernel": kr_summary_text,
                "ob": ob_summary_text,
                "sqz": sqz_summary_text
            },
            "popco": {
                "level": abs_lvl,
                "raw_lvl": cur_dlvl,
                "side": strength_side,
                "strength_title": strength_title,
                "entry": entry_zone,
                "tp": tp_price,
                "sl": sl_price
            }
        }
    except Exception:
        return None, None

@st.cache_data(ttl=900, show_spinner=False)
def fetch_institutional_data():
    """抓取證交所最新交易日三大法人買賣超明細（自動往回搜尋至最新有效交易日）"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    base_t86 = "https://" + "www." + "twse.com.tw/rwd/zh/fund/T86"
    tw_now = datetime.utcnow() + timedelta(hours=8)

    for days_back in range(0, 10):
        target_date = (tw_now - timedelta(days=days_back)).strftime("%Y%m%d")
        url = f"{base_t86}?date={target_date}&selectType=ALLBUT0999&response=json"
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
                df['資料日期'] = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:]}"
                return df[['證券代號', '證券名稱', '外資張數', '投信張數', '法人合計張數', '資料日期']]
        except Exception:
            continue
    return pd.DataFrame()
