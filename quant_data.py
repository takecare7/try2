import requests
import urllib3
import time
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
    isin_base = "https://twse.com.tw"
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
    return directory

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
    if token.endswith(".TW") or token.endswith(".TWO"):
        return token, token
    for suffix in ["TW", "TWO"]:
        sym = f"{token}.{suffix}"
        test_df = yf.download(sym, period="5d", progress=False)
        if test_df is not None and not test_df.empty:
            return f"{token} ({suffix})", sym
    return query, token

def fetch_twse_realtime_tick(yf_symbol):
    """✅ 解決 Yahoo 延遲 20 分鐘問題：直連證交所 MIS 抓取 0 延遲即時成交價與開高低收"""
    if not (yf_symbol.endswith(".TW") or yf_symbol.endswith(".TWO")):
        return None
    code = yf_symbol.split(".")[0]
    prefix = "tse" if yf_symbol.endswith(".TW") else "otc"
    ex_ch = f"{prefix}_{code}.tw"
    url = f"https://twse.com.tw{ex_ch}&json=1&delay=0&_={int(time.time()*1000)}"
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=4, verify=False).json()
        msg_list = res.get("msgArray", [])
        if not msg_list:
            return None
        info = msg_list[0]
        z = info.get("z", "-")  # 最新成交價
        if z == "-" or not z:
            # 漲停/跌停鎖死時成交價可能顯示 "-"，改抓委買一檔(b)或委賣一檔(a)
            b_list = str(info.get("b", "")).split("_")
            a_list = str(info.get("a", "")).split("_")
            z = b_list[0] if (b_list and b_list[0] and b_list[0] != "-") else (a_list[0] if a_list else "-")
        if z == "-" or not z:
            return None

        price = float(z)
        o_p = float(info["o"]) if info.get("o") not in ["-", None, ""] else price
        h_p = float(info["h"]) if info.get("h") not in ["-", None, ""] else price
        l_p = float(info["l"]) if info.get("l") not in ["-", None, ""] else price
        y_p = float(info["y"]) if info.get("y") not in ["-", None, ""] else price
        u_p = float(info["u"]) if info.get("u") not in ["-", None, ""] else round(y_p * 1.10, 2)  # 漲停價
        w_p = float(info["w"]) if info.get("w") not in ["-", None, ""] else round(y_p * 0.90, 2)  # 跌停價
        vol = float(info["v"]) * 1000 if info.get("v") not in ["-", None, ""] else 0.0
        date_str = info.get("d", "")  # YYYYMMDD
        time_str = info.get("t", "13:30:00")
        return {
            "open": o_p, "high": max(h_p, price), "low": min(l_p, price), "close": price,
            "prev_close": y_p, "limit_up": u_p, "limit_down": w_p, "volume": vol,
            "date": date_str, "time": time_str, "name": info.get("n", code)
        }
    except Exception:
        return None

def calc_epanechnikov_kernel(series, bandwidth=14):
    bw = max(2, int(bandwidth))
    weights = np.array([max(0.0, 0.75 * (1.0 - ((i ** 2) / (bw ** 2)) ** 2)) for i in range(bw)])
    sumw = weights.sum() if weights.sum() > 0 else 1.0
    vals = series.values
    n = len(vals)
    res = np.zeros(n)
    for idx in range(n):
        s = sum((vals[idx - i] if idx - i >= 0 else vals[0]) * weights[i] for i in range(bw))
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
    tr = pd.concat([df['High'] - df['Low'], (df['High'] - df['Close'].shift(1)).abs(), (df['Low'] - df['Close'].shift(1)).abs()], axis=1).max(axis=1)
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
    colors = ['#ef4444' if (v > 0 and v > pv) else ('#fca5a5' if v > 0 else ('#16a34a' if v < pv else '#86efac')) for v, pv in zip(val_s, prev_val)]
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
            if is_bull: msb_bull_arr[i] = True
            else: msb_bear_arr[i] = True
            msbs.append({"idx": i, "start_idx": max(0, last_ph_idx if is_bull else last_pl_idx), "is_bull": is_bull, "level": last_ph if is_bull else last_pl})
            ob_idx = i
            for k in range(1, min(11, i + 1)):
                if (is_bull and closes[i - k] < opens[i - k]) or (is_bear and closes[i - k] > opens[i - k]):
                    ob_idx = i - k
                    break
            top, bot = highs[ob_idx], lows[ob_idx]
            score = min(100.0, abs(mom_z[i]) * 20.0 + vol_pct[i] * 0.5)
            obs.append({"start": ob_idx, "end": n - 1, "top": top, "bot": bot, "poc": (top + bot) / 2.0, "is_bull": is_bull, "score": score, "hpz": score > 80.0, "mit": False})
            if is_bull: last_ph = np.nan
            else: last_pl = np.nan
        for ob in obs:
            if not ob["mit"] and ((ob["is_bull"] and lows[i] < ob["bot"]) or ((not ob["is_bull"]) and highs[i] > ob["top"])):
                ob["mit"] = True
                ob["end"] = i
    return msbs, obs[-max_obs:], msb_bull_arr, msb_bear_arr

def detect_false_breakout_reversal(df):
    """✅ 整合 Muse 截圖2/截圖6：破底翻 / 跌破後站回 / 破頂翻 偵測"""
    if len(df) < 12:
        return "無", 0, 0.0
    c = df['Close'].values
    l = df['Low'].values
    h = df['High'].values
    prev_10_low = float(np.min(l[-11:-2]))
    prev_10_high = float(np.max(h[-11:-2]))
    recent_low = float(np.min(l[-3:]))
    recent_high = float(np.max(h[-3:]))
    curr_c = float(c[-1])

    # 前 3 日內跌破前 10 日低點，今日收盤重新站回前低之上 -> 破底翻（強多反轉訊號）
    if recent_low < prev_10_low and curr_c > prev_10_low:
        return f"破底翻 {prev_10_low:.2f}", 2, prev_10_low
    # 前 3 日內突破前 10 日高點，今日跌破前高 -> 破頂翻（假突破轉空）
    if recent_high > prev_10_high and curr_c < prev_10_high:
        return f"破頂翻 {prev_10_high:.2f}", -2, prev_10_high
    # 帶量突破前 10 日高點
    if curr_c > prev_10_high and c[-2] <= prev_10_high:
        return f"突破 {prev_10_high:.2f}", 2, prev_10_high
    return "區間內", 0, 0.0

def compute_muse_7d_radar(yf_symbol, df, vol_ratio, chg_pct, net_inst):
    """✅ 整合 Muse 截圖1、截圖5(10分鐘檢查清單)、截圖7(7角雷達圖)"""
    close = float(df['Close'].iloc[-1])
    ma5 = float(df['Close'].rolling(5, min_periods=1).mean().iloc[-1])
    ma20 = float(df['Close'].rolling(20, min_periods=1).mean().iloc[-1])
    ma60 = float(df['Close'].rolling(60, min_periods=1).mean().iloc[-1])

    # 1. 趨勢分 (站上短均加分，不再被季線一刀切死鎖)
    trend_sc = 50 + (20 if close > ma5 else -15) + (15 if close > ma20 else -10) + (15 if close > ma60 else -5)
    # 2. 動能分 (漲跌幅 + SQZ動能 + 破底翻)
    mom_sc = min(100, max(10, int(55 + chg_pct * 4.5)))
    # 3. 籌碼分 (三大法人買賣超)
    chip_sc = min(100, max(15, int(60 + (net_inst / 500.0) * 10)))
    # 4. 量能分 (均量比)
    vol_sc = min(100, max(20, int(45 + vol_ratio * 25)))
    # 5. 穩定度 (ATR 波動率反比)
    atr_pct = float(((df['High'] - df['Low']) / df['Close']).rolling(14, min_periods=1).mean().iloc[-1]) * 100
    stab_sc = min(100, max(25, int(85 - atr_pct * 6)))

    # 6 & 7. 基本面與估值 (抓 Yahoo Finance P/E, PEG, 獲利成長率)
    pe, peg, eg, pe_status = None, None, None, "資料不足"
    fund_sc, val_sc = 65, 65
    try:
        info = yf.Ticker(yf_symbol).info
        pe = info.get("forwardPE") or info.get("trailingPE")
        peg = info.get("pegRatio")
        eg = info.get("earningsGrowth")
        if eg is not None:
            fund_sc = min(100, max(20, int(60 + eg * 80)))
        if pe is not None and pe > 0:
            has_growth = (eg is not None and eg > 0.10) or (peg is not None and 0 < peg < 1.5)
            if pe < 18 and has_growth:
                val_sc, pe_status = 92, "低本益比+有成長 (可能便宜)"
            elif pe >= 18 and has_growth:
                val_sc, pe_status = 75, "高本益比+有成長 (可能合理)"
            elif pe < 18 and not has_growth:
                val_sc, pe_status = 42, "低本益比+停滯衰退 (可能是陷阱)"
            else:
                val_sc, pe_status = 30, "高本益比+停滯衰退 (昂貴)"
    except Exception:
        pass

    scores = {
        "趨勢": int(np.clip(trend_sc, 0, 100)),
        "動能": int(np.clip(mom_sc, 0, 100)),
        "籌碼": int(np.clip(chip_sc, 0, 100)),
        "基本面": int(np.clip(fund_sc, 0, 100)),
        "估值": int(np.clip(val_sc, 0, 100)),
        "量能": int(np.clip(vol_sc, 0, 100)),
        "穩定度": int(np.clip(stab_sc, 0, 100))
    }
    total_sc = round(sum(scores.values()) / 7.0, 1)
    return {
        "scores": scores,
        "total_score": total_sc,
        "passed": total_sc >= 65.0,
        "pe": round(pe, 1) if pe else "N/A",
        "peg": round(peg, 2) if peg else "N/A",
        "eg": f"{eg*100:.1f}%" if eg is not None else "N/A",
        "pe_status": pe_status
    }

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

        # ✅ 關鍵修復：將證交所 MIS 0 延遲即時報價直接注入最新一根 K 棒！
        rt_tick = fetch_twse_realtime_tick(yf_symbol)
        is_realtime_patched = False
        if rt_tick and len(rt_tick["date"]) == 8:
            rt_dt = pd.Timestamp(f"{rt_tick['date'][:4]}-{rt_tick['date'][4:6]}-{rt_tick['date'][6:]} {rt_tick['time']}", tz="Asia/Taipei")
            last_idx = df.index[-1]
            if interval == "1d":
                if last_idx.strftime("%Y%m%d") == rt_tick["date"]:
                    df.iloc[-1, df.columns.get_loc('Open')] = rt_tick["open"]
                    df.iloc[-1, df.columns.get_loc('High')] = max(float(df['High'].iloc[-1]), rt_tick["high"])
                    df.iloc[-1, df.columns.get_loc('Low')] = min(float(df['Low'].iloc[-1]), rt_tick["low"])
                    df.iloc[-1, df.columns.get_loc('Close')] = rt_tick["close"]
                    if rt_tick["volume"] > 0:
                        df.iloc[-1, df.columns.get_loc('Volume')] = rt_tick["volume"]
                    is_realtime_patched = True
                elif rt_tick["date"] > last_idx.strftime("%Y%m%d"):
                    # Yahoo 尚未產生今日日K棒時，自動新增今日即時日K棒！
                    new_row = pd.DataFrame({
                        'Open': [rt_tick["open"]], 'High': [rt_tick["high"]],
                        'Low': [rt_tick["low"]], 'Close': [rt_tick["close"]],
                        'Volume': [rt_tick["volume"]]
                    }, index=[rt_dt.normalize()])
                    df = pd.concat([df, new_row])
                    is_realtime_patched = True
            else:
                # 分鐘K：更新最新一根分K價格，消除 20 分鐘延遲
                df.iloc[-1, df.columns.get_loc('High')] = max(float(df['High'].iloc[-1]), rt_tick["close"])
                df.iloc[-1, df.columns.get_loc('Low')] = min(float(df['Low'].iloc[-1]), rt_tick["close"])
                df.iloc[-1, df.columns.get_loc('Close')] = rt_tick["close"]
                is_realtime_patched = True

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
        rev_tag, rev_bias, rev_price = detect_false_breakout_reversal(df)

        n = len(df)
        diamond_lvl = np.zeros(n, dtype=int)
        vol_ma5 = df['Volume'].rolling(5, min_periods=1).mean().bfill()
        ma5_arr = df['Close'].rolling(5, min_periods=1).mean().values

        for i in range(n):
            v1 = 1 if df['ST10_Trend'].iloc[i] == 1 else -1
            v2 = 1 if (df['ST50_Trend'].iloc[i] == 1 and df['ST100_Trend'].iloc[i] == 1) else (-1 if (df['ST50_Trend'].iloc[i] == -1 and df['ST100_Trend'].iloc[i] == -1) else 0)
            v3 = 1 if (df['Kernel_Bull'].iloc[i] and df['Close'].iloc[i] >= df['Kernel_MA'].iloc[i]) else (-1 if (not df['Kernel_Bull'].iloc[i] and df['Close'].iloc[i] < df['Kernel_MA'].iloc[i]) else 0)
            v4 = 1 if msb_bull_arr[i] else (-1 if msb_bear_arr[i] else (1 if df['Close'].iloc[i] > ma5_arr[i] else -1))
            sqz_now = df['SQZ_Val'].iloc[i]
            sqz_pre = df['SQZ_Val'].iloc[i - 1] if i > 0 else 0
            v5 = 1 if (sqz_now > sqz_pre) else (-1 if (sqz_now < sqz_pre) else 0)

            net = v1 + v2 + v3 + v4 + v5
            # ✅ 若最後一根出現「破底翻 / 突破」或「漲停/強勢站上5MA」，修正反轉加權避免綠燈誤判
            if i == n - 1:
                net += rev_bias
                if df['Close'].iloc[i] > ma5_arr[i] and df['Close'].iloc[i] > df['Open'].iloc[i]:
                    net = max(net, 2)
            diamond_lvl[i] = max(1, min(5, net)) if net >= 0 else -max(1, min(5, abs(net)))

        df['Diamond_Lvl'] = diamond_lvl
        show_plot_diamond = np.zeros(n, dtype=int)
        for i in range(1, n):
            curr_v, prev_v = diamond_lvl[i], diamond_lvl[i - 1]
            if (curr_v > 0 and prev_v < 0) or (curr_v < 0 and prev_v > 0) or (abs(curr_v) == 5 and abs(prev_v) < 5) or i == n - 1:
                show_plot_diamond[i] = curr_v
        df['Plot_Diamond'] = show_plot_diamond

        last = df.iloc[-1]
        prev_c = float(df['Close'].iloc[-2])
        close = float(last['Close'])
        chg_pct = ((close - prev_c) / prev_c) * 100
        st10, st50, st100 = int(last['ST10_Trend']), int(last['ST50_Trend']), int(last['ST100_Trend'])
        kr_val = float(last['Kernel_MA'])
        kr_bull = bool(last['Kernel_Bull'])
        sqz_val = float(last['SQZ_Val'])
        sqz_prev = float(df['SQZ_Val'].iloc[-2])
        sqz_on = bool(last['SQZ_On'])
        cur_dlvl = int(last['Diamond_Lvl'])
        vol_ratio = float(last['Volume']) / max(float(vol_ma5.iloc[-1]), 1.0)

        # 抓取法人數據計算 Muse 7 維度雷達
        inst_df = fetch_institutional_data()
        code = yf_symbol.split(".")[0]
        net_inst = 0
        if not inst_df.empty and code in inst_df['證券代號'].values:
            net_inst = int(inst_df.loc[inst_df['證券代號'] == code, '法人合計張數'].iloc[0])
        muse_7d = compute_muse_7d_radar(yf_symbol, df, vol_ratio, chg_pct, net_inst)

        st_bull_cnt = sum([1 for x in [st10, st50, st100] if x == 1])
        st_summary_text = f"{st_bull_cnt}多{3 - st_bull_cnt}空 ({'多' if st10==1 else '空'}/{'多' if st50==1 else '空'}/{'多' if st100==1 else '空'})"
        kr_summary_text = f"{'多頭向上' if kr_bull else '空頭向下'} ({kr_val:.2f})"
        active_bull_obs = [o for o in obs if o['is_bull'] and not o['mit']]
        active_bear_obs = [o for o in obs if not o['is_bull'] and not o['mit']]
        ob_summary_text = f"多方支撐 {active_bull_obs[-1]['bot']:.1f}~{active_bull_obs[-1]['top']:.1f}" if active_bull_obs else (f"空方壓力 {active_bear_obs[-1]['bot']:.1f}~{active_bear_obs[-1]['top']:.1f}" if active_bear_obs else "無未回補 OB")
        sqz_summary_text = f"{'蓄力擠壓⚫' if sqz_on else '動能釋放⚪'} ({sqz_val:+.2f})"

        abs_lvl = abs(cur_dlvl)
        if cur_dlvl > 0:
            diamonds = "♦️" * abs_lvl + "▫️" * (5 - abs_lvl)
            strength_side = "BULL"
            strength_title = f"POPCO V1 ｜ {diamonds} 偏多強勢 Lv.{abs_lvl}" + ("【最高 5 級・可積極入場】" if abs_lvl == 5 else ("【4 級・順勢偏多】" if abs_lvl == 4 else "【轉強觀察・短線偏多】"))
        else:
            diamonds = "❇️" * abs_lvl + "▫️" * (5 - abs_lvl)
            strength_side = "BEAR"
            strength_title = f"POPCO V1 ｜ {diamonds} 偏空弱勢 Lv.{abs_lvl}" + ("【最高 5 級・可反彈放空】" if abs_lvl == 5 else ("【4 級・順勢偏空】" if abs_lvl == 4 else "【偏弱整理・保守觀望】"))

        # ✅ 整合 Muse 截圖6：漲停/追高防呆熔斷機制
        limit_up = rt_tick["limit_up"] if rt_tick else round(prev_c * 1.10, 2)
        atr_14 = float((df['High'] - df['Low']).rolling(14, min_periods=1).mean().iloc[-1])
        safety_warnings = []
        if strength_side == "BULL":
            entry_zone = f"{round(close - 0.3 * atr_14, 2)} ~ {round(close, 2)}"
            tp_price = round(close + 2.2 * atr_14, 2)
            sl_price = round(float(last['ST10_Up']) if not np.isnan(last['ST10_Up']) else close - 1.2 * atr_14, 2)
            if tp_price >= limit_up or close >= limit_up * 0.99:
                safety_warnings.append(f"🔴 做多不建議下單：停利價 {tp_price} 超過漲停價 {limit_up}，賺賠比失衡、追高風險大")
        else:
            entry_zone = f"{round(close, 2)} ~ {round(close + 0.3 * atr_14, 2)}"
            tp_price = round(close - 2.2 * atr_14, 2)
            sl_price = round(float(last['ST10_Dn']) if not np.isnan(last['ST10_Dn']) else close + 1.2 * atr_14, 2)
            if close > float(last['Open']) and chg_pct > 2.0:
                safety_warnings.append(f"🔴 做空不建議下單：現價已越過開盤價 {last['Open']:.2f} 且強勢上漲，與做空反向")

        model_list = [
            {"分析模型": "1. Supertrend 三週期共振 (10/50/100)", "多空判定": st_summary_text, "關鍵數據與解讀": f"短線防護：{last['ST10_Up']:.2f}" if st10 == 1 else f"短線壓力：{last['ST10_Dn']:.2f}"},
            {"分析模型": "2. Epanechnikov 最優核回歸", "多空判定": "🔴 核線向上且站穩" if (kr_bull and close >= kr_val) else "🟢 核線向下或壓制", "關鍵數據與解讀": f"核回歸均價：{kr_val:.2f}（收盤乖離 {((close-kr_val)/kr_val)*100:+.2f}%）"},
            {"分析模型": "3. LuxAlgo 市場結構 & 破底翻偵測", "多空判定": f"🔴 {rev_tag}" if rev_bias > 0 else (f"🟢 {rev_tag}" if rev_bias < 0 else ("🔴 多頭突破" if (msbs and msbs[-1]['is_bull']) else "🟡 區間整理")), "關鍵數據與解讀": f"型態訊號：{rev_tag}｜均量比 {vol_ratio:.2f}x"},
            {"分析模型": "4. LuxAlgo 機構訂單塊 (OB/HPZ)", "多空判定": "🔴 機構買盤支撐" if active_bull_obs else ("🟢 機構賣壓壓制" if active_bear_obs else "🟡 籌碼中性"), "關鍵數據與解讀": ob_summary_text},
            {"分析模型": "5. LazyBear 擠壓動能 & Muse 估值", "多空判定": "🔴 動能轉強" if sqz_val >= sqz_prev else "🟢 動能減弱", "關鍵數據與解讀": f"{sqz_summary_text}｜Muse總分 {muse_7d['total_score']}分 ({muse_7d['pe_status']})"}
        ]

        return df, {
            "msbs": msbs,
            "obs": obs,
            "model_list": model_list,
            "is_realtime": is_realtime_patched,
            "rev_tag": rev_tag,
            "vol_ratio": round(vol_ratio, 2),
            "safety_warnings": safety_warnings,
            "muse_7d": muse_7d,
            "summary_cards": {"st": st_summary_text, "kernel": kr_summary_text, "ob": ob_summary_text, "sqz": sqz_summary_text},
            "popco": {"level": abs_lvl, "raw_lvl": cur_dlvl, "side": strength_side, "strength_title": strength_title, "entry": entry_zone, "tp": tp_price, "sl": sl_price}
        }
    except Exception:
        return None, None

@st.cache_data(ttl=900, show_spinner=False)
def fetch_institutional_data():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    base_t86 = "https://twse.com.tw"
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
