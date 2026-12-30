import time
import warnings
import urllib3
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta, timezone

warnings.filterwarnings("ignore")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

TW_TZ = timezone(timedelta(hours=8))

US_CN_ALIAS = {
    "輝達": "NVDA", "英偉達": "NVDA", "蘋果": "AAPL", "特斯拉": "TSLA",
    "微軟": "MSFT", "谷歌": "GOOGL", "亞馬遜": "AMZN", "臉書": "META",
    "超微": "AMD", "博通": "AVGO", "台積電ADR": "TSM", "美光": "MU",
    "英特爾": "INTC", "網飛": "NFLX", "好市多": "COST", "標普500": "SPY",
    "納斯達克": "QQQ", "費半": "SOXX"
}

SECTOR_CODE_MAP = {
    "01": "水泥工業", "02": "食品工業", "03": "塑膠工業", "04": "紡織纖維",
    "05": "電機機械", "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙工業",
    "10": "鋼鐵工業", "11": "橡膠工業", "12": "汽車工業", "13": "電子工業",
    "14": "建材營造", "15": "航運業", "16": "觀光餐旅", "17": "金融保險",
    "18": "貿易百貨", "20": "其他業", "21": "化學工業", "22": "生技醫療",
    "23": "油電燃氣", "24": "半導體業", "25": "電腦及週邊設備", "26": "光電業",
    "27": "通信網路業", "28": "電子零組件", "29": "電子通路業", "30": "資訊服務業",
    "31": "其他電子業", "35": "綠能環保", "36": "數位雲端", "37": "運動休閒", "38": "居家生活"
}


def get_recent_trade_dates(n=10):
    """取得近 N 個台股交易日字串清單 (YYYY-MM-DD)"""
    dates = []
    cur = datetime.now(TW_TZ)
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur -= timedelta(days=1)
    return dates


def format_sym_name(tk):
    """將代號格式化為 '代號 名稱'"""
    cid = str(tk).replace(".TW", "").replace(".TWO", "").strip()
    directory = _load_tw_market_directory()
    for label, sym in directory.items():
        if sym == tk or label.startswith(f"{cid} "):
            return label
    return cid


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

    if len(directory) < 500:
        try:
            tw_api = "https://twse.com.tw"
            r_tw = requests.get(tw_api, headers=headers, timeout=10, verify=False).json()
            for row in r_tw:
                c, n = str(row.get("Code", "")).strip(), str(row.get("Name", "")).strip()
                if c and n:
                    directory[f"{c} {n}"] = f"{c}.TW"
        except Exception:
            pass
        try:
            two_api = "https://tpex.org.tw"
            r_two = requests.get(two_api, headers=headers, timeout=10, verify=False).json()
            for row in r_two:
                c, n = str(row.get("SecuritiesCompanyCode", "")).strip(), str(row.get("CompanyName", "")).strip()
                if c and n:
                    directory[f"{c} {n}"] = f"{c}.TWO"
        except Exception:
            pass

    if not directory:
        fallback = {
            "2330 台積電": "2330.TW", "2317 鴻海": "2317.TW", "2454 聯發科": "2454.TW",
            "3037 欣興": "3037.TW", "3231 緯創": "3231.TW", "2382 廣達": "2382.TW",
            "2308 台達電": "2308.TW", "2327 國巨": "2327.TW", "2603 長榮": "2603.TW",
            "0050 元大台灣50": "0050.TW", "0056 元大高股息": "0056.TW",
            "00878 國泰永續高股息": "00878.TW", "00919 群益台灣精選高息": "00919.TW"
        }
        directory.update(fallback)

    return directory


def _search_yahoo_global(query):
    try:
        url = "https://yahoo.com"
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
        try:
            test_us = yf.download(token, period="5d", progress=False)
            if test_us is not None and not test_us.empty:
                return f"{token} (美股)", token
        except Exception:
            pass

    yf_label, yf_sym = _search_yahoo_global(query)
    if yf_sym:
        return yf_label, yf_sym

    if token.endswith(".TW") or token.endswith(".TWO"):
        return token, token
    for suffix in ["TW", "TWO"]:
        sym = f"{token}.{suffix}"
        try:
            test_df = yf.download(sym, period="5d", progress=False)
            if test_df is not None and not test_df.empty:
                return f"{token} ({suffix})", sym
        except Exception:
            pass

    return query, token


def _fetch_twse_stock_day_fallback(cid, months=4):
    """當 yfinance 暫時限流時，向證交所抓取近 N 個月日線備援"""
    rows = []
    now = datetime.now(TW_TZ)
    headers = {"User-Agent": "Mozilla/5.0"}
    for m in range(months):
        ym = (now - timedelta(days=30 * m)).strftime("%Y%m01")
        url = f"https://twse.com.tw{ym}&stockNo={cid}&response=json"
        try:
            r = requests.get(url, headers=headers, timeout=6, verify=False).json()
            if r.get("stat") == "OK" and "data" in r:
                for d in r["data"]:
                    parts = str(d[0]).strip().split("/")
                    if len(parts) != 3:
                        continue
                    dt_str = f"{int(parts[0]) + 1911}-{parts[1].zfill(2)}-{parts[2].zfill(2)}"
                    o_s, h_s, l_s, c_s = [str(d[idx]).replace(",", "").strip() for idx in (3, 4, 5, 6)]
                    if "--" in (o_s, h_s, l_s, c_s):
                        continue
                    o, h, l, c = float(o_s), float(h_s), float(l_s), float(c_s)
                    vol = float(str(d[1]).replace(",", "") or 0)
                    if c > 0:
                        rows.append({"dt": pd.to_datetime(dt_str), "Open": o, "High": h, "Low": l, "Close": c, "Volume": vol})
            time.sleep(0.25)
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("dt").sort_values("dt").set_index("dt")


def fetch_history_raw(symbol, interval="1d", start_d=None, end_d=None, period="6mo"):
    """通用歷史資料抓取（內建防限流重試 + 證交所日線備援，解決日線 K 棒不足問題）"""
    _, resolved_tk = resolve_free_query(symbol)
    tk = resolved_tk if resolved_tk else str(symbol).strip().upper()
    is_tw = tk.endswith((".TW", ".TWO")) or tk.isdigit()
    cid = tk.replace(".TW", "").replace(".TWO", "")
    candidates = [tk] if (tk.endswith((".TW", ".TWO")) or not is_tw) else [f"{cid}.TW", f"{cid}.TWO"]

    for cand in candidates:
        for _ in range(2):
            try:
                if start_d and end_d:
                    s_dt = pd.to_datetime(start_d) - timedelta(days=30 if interval == "1d" else 3)
                    e_dt = pd.to_datetime(end_d) + timedelta(days=1)
                    df = yf.download(cand, start=s_dt.strftime("%Y-%m-%d"), end=e_dt.strftime("%Y-%m-%d"), interval=interval, progress=False)
                else:
                    eff_p = "6mo" if (interval == "1d" and period in ["5d", "1mo"]) else period
                    df = yf.download(cand, period=eff_p, interval=interval, progress=False)
                if df is not None and not df.empty and len(df) >= 3:
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
                    if df.index.tz is not None:
                        df.index = df.index.tz_convert("Asia/Taipei").tz_localize(None)
                    df = df.reset_index()
                    dt_col = df.columns[0]
                    df["dt"] = pd.to_datetime(df[dt_col])
                    fmt = "%Y-%m-%d" if interval in ["1d", "1wk"] else "%Y-%m-%d %H:%M"
                    df["date"] = df["dt"].dt.strftime(fmt)
                    for col in ["Open", "High", "Low", "Close", "Volume"]:
                        df[col.lower()] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                    return df[["dt", "date", "open", "high", "low", "close", "volume", "Open", "High", "Low", "Close", "Volume"]], ("TW" if is_tw else "US"), cand
            except Exception:
                pass
            time.sleep(0.35)

    if is_tw and interval == "1d":
        fb = _fetch_twse_stock_day_fallback(cid, months=4)
        if not fb.empty and len(fb) >= 3:
            fb = fb.reset_index()
            fb["date"] = fb["dt"].dt.strftime("%Y-%m-%d")
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                fb[col.lower()] = fb[col]
            return fb[["dt", "date", "open", "high", "low", "close", "volume", "Open", "High", "Low", "Close", "Volume"]], "TW", f"{cid}.TW"

    return pd.DataFrame(), ("TW" if is_tw else "US"), tk


def fetch_twse_all_liquid(max_price=9999.0, top_n=80):
    """取得全市場高流動性台股代號清單"""
    headers = {"User-Agent": "Mozilla/5.0"}
    picks = []
    try:
        r = requests.get("https://twse.com.tw", headers=headers, timeout=6, verify=False).json()
        if isinstance(r, list):
            rows = []
            for item in r:
                c = str(item.get("Code", "")).strip()
                if not c or len(c) > 6:
                    continue
                try:
                    px = float(str(item.get("ClosingPrice", "0")).replace(",", ""))
                    vol = float(str(item.get("TradeVolume", "0")).replace(",", ""))
                except Exception:
                    continue
                if 5.0 <= px <= max_price and vol > 500000:
                    rows.append((vol, f"{c}.TW"))
            rows.sort(key=lambda x: x[0], reverse=True)
            picks = [x[1] for x in rows[:top_n]]
    except Exception:
        pass
    if not picks:
        picks = ["2330.TW", "2317.TW", "2454.TW", "3231.TW", "3037.TW", "2382.TW", "2603.TW", "0050.TW", "00919.TW"]
    return picks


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

    up = np.array(hl2 - multiplier * atr, dtype=float, copy=True)
    dn = np.array(hl2 + multiplier * atr, dtype=float, copy=True)
    close = np.array(df['Close'], dtype=float, copy=True)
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


def fetch_popco_v2_model(yf_symbol, period="6mo", interval="1d"):
    """POPCO V2 雙態量化核心模型：包含三週期 ST、核回歸、LuxAlgo MSB/OB、SQZ、六維度雷達評分、估值與結構標籤"""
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
        if len(df) < 12:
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
        vol_ratio = round(float(last['Volume']) / max(float(vol_ma5.iloc[-1]), 1.0), 2)

        # 轉折型態標籤（破底翻 / 破頂翻 / 突破 / 跌破）
        rec_low = float(df['Low'].tail(15).iloc[:-1].min()) if len(df) > 2 else float(last['Low'])
        rec_high = float(df['High'].tail(15).iloc[:-1].max()) if len(df) > 2 else float(last['High'])
        if float(last['Low']) < rec_low and close > rec_low:
            rev_tag = f"破底翻 {rec_low:.1f}"
        elif float(last['High']) > rec_high and close < rec_high:
            rev_tag = f"破頂翻 {rec_high:.1f}"
        elif close > rec_high:
            rev_tag = f"突破 {rec_high:.1f}"
        elif close < rec_low:
            rev_tag = f"跌破 {rec_low:.1f}"
        else:
            rev_tag = "區間蓄力"

        # 估值與基本面資訊
        pe_status = "估值中性"
        pe_score = 62
        fund_score = 65
        try:
            tk_info = yf.Ticker(yf_symbol).info or {}
            pe = tk_info.get("trailingPE") or tk_info.get("forwardPE")
            rg = tk_info.get("revenueGrowth")
            if pe and float(pe) > 0:
                pe_f = float(pe)
                if pe_f <= 16:
                    pe_status = f"PE {pe_f:.1f}倍 (低估值區間)"
                    pe_score = 86
                elif pe_f <= 25:
                    pe_status = f"PE {pe_f:.1f}倍 (合理成長估值)"
                    pe_score = 72
                else:
                    pe_status = f"PE {pe_f:.1f}倍 (高本益比)"
                    pe_score = 48
            if rg is not None:
                fund_score = int(np.clip(65 + float(rg) * 100 * 0.6, 30, 96))
        except Exception:
            pass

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
            strength_title = f"POPCO V2 ｜ {diamonds} 偏多強勢 Lv.{abs_lvl}" + ("【最高 5 級・可積極入場】" if abs_lvl == 5 else ("【4 級・順勢偏多】" if abs_lvl == 4 else "【觀望・等待 5 級共振】"))
        else:
            diamonds = "❇️" * abs_lvl + "▫️" * (5 - abs_lvl)
            strength_side = "BEAR"
            strength_title = f"POPCO V2 ｜ {diamonds} 偏空弱勢 Lv.{abs_lvl}" + ("【最高 5 級・可反彈放空】" if abs_lvl == 5 else ("【4 級・順勢偏空】" if abs_lvl == 4 else "【偏弱整理・保守觀望】"))

        # 六維度統一雷達評分
        s_trend = int(np.clip(35 + st_bull_cnt * 18 + (12 if kr_bull else -8), 15, 98))
        s_mom = int(np.clip(55 + (20 if sqz_val > 0 else -15) + (10 if sqz_val > sqz_prev else -5), 15, 98))
        s_chip = int(np.clip(75 if active_bull_obs else (38 if active_bear_obs else 58), 20, 96))
        s_vol = int(np.clip(45 + vol_ratio * 24, 20, 98))
        unified_scores = {
            "趨勢共振": s_trend,
            "擠壓動能": s_mom,
            "機構籌碼": s_chip,
            "基本成長": fund_score,
            "估值安全": pe_score,
            "量能熱度": s_vol,
        }
        unified_total = round(sum(unified_scores.values()) / len(unified_scores), 1)

        model_list = [
            {"分析模型": "1. Supertrend 三週期共振 (10/50/100)", "多空判定": st_summary_text, "關鍵數據與解讀": f"短線防護：{last['ST10_Up']:.2f}" if st10 == 1 else f"短線壓力：{last['ST10_Dn']:.2f}"},
            {"分析模型": "2. Epanechnikov 最優核回歸", "多空判定": "🔴 核線向上且站穩" if (kr_bull and close >= kr_val) else "🟢 核線向下或跌破", "關鍵數據與解讀": f"核回歸均價：{kr_val:.2f}（收盤乖離 {((close-kr_val)/kr_val)*100:+.2f}%）"},
            {"分析模型": "3. LuxAlgo 市場結構突破 (MSB)", "多空判定": "🔴 多頭結構突破" if (msbs and msbs[-1]['is_bull']) else ("🟢 空頭結構跌破" if msbs else "🟡 尚未突破"), "關鍵數據與解讀": f"最近突破價位：{msbs[-1]['level']:.2f}" if msbs else "區間盤整中"},
            {"分析模型": "4. LuxAlgo 機構訂單塊 (OB/HPZ)", "多空判定": "🔴 機構買盤支撐" if active_bull_obs else ("🟢 機構賣壓壓制" if active_bear_obs else "🟡 籌碼中性"), "關鍵數據與解讀": ob_summary_text},
            {"分析模型": "5. LazyBear 擠壓動能 (SQZMOM)", "多空判定": "🔴 多方動能增強" if (sqz_val > 0 and sqz_val >= sqz_prev) else ("🟢 空方動能增強" if (sqz_val < 0 and sqz_val <= sqz_prev) else "🟡 動能收斂"), "關鍵數據與解讀": f"{sqz_summary_text}｜量比 {vol_ratio:.2f}x"},
            {"分析模型": "6. 基本面估值與結構轉折", "多空判定": f"🏷️ {rev_tag}", "關鍵數據與解讀": f"{pe_status}｜綜合評分 {unified_total} 分"},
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

        safety_warnings = []
        if yf_symbol.endswith((".TW", ".TWO")) and len(df) >= 2:
            prev_close = float(df['Close'].iloc[-2])
            limit_up = prev_close * 1.10
            if strength_side == "BULL" and tp_price > limit_up:
                safety_warnings.append(f"⚠️ 風控提醒：動態停利目標 {tp_price} 超過明日漲停價 {limit_up:.2f}，留意追高乖離風險。")

        return df, {
            "is_realtime": True,
            "sync_source": "Yahoo Finance & TWSE",
            "latest_date": str(df['Bar_Label'].iloc[-1]),
            "safety_warnings": safety_warnings,
            "pe_status": pe_status,
            "rev_tag": rev_tag,
            "vol_ratio": vol_ratio,
            "unified_scores": unified_scores,
            "unified_total": unified_total,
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


@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_breadth_and_sectors(date_str):
    """取得全市場上市+上櫃漲跌停家數與上漲/下跌產業別排行"""
    headers = {"User-Agent": "Mozilla/5.0"}
    up_cnt, dn_cnt, flat_cnt, lu_cnt, ld_cnt = 0, 0, 0, 0, 0
    sec_stats = {}

    # 取得產業代號對照
    code_to_sec = {}
    try:
        r_info = requests.get("https://twse.com.tw", headers=headers, timeout=6, verify=False).json()
        if isinstance(r_info, list):
            for item in r_info:
                c = str(item.get("公司代號", "")).strip()
                sc = str(item.get("產業別", "")).strip().zfill(2)
                if c:
                    code_to_sec[c] = SECTOR_CODE_MAP.get(sc, "其他電子/傳產")
    except Exception:
        pass

    try:
        r_all = requests.get("https://twse.com.tw", headers=headers, timeout=6, verify=False).json()
        if isinstance(r_all, list):
            for item in r_all:
                c = str(item.get("Code", "")).strip()
                if not c or len(c) != 4 or not c.isdigit():
                    continue
                try:
                    close = float(str(item.get("ClosingPrice", "0")).replace(",", ""))
                    chg = float(str(item.get("Change", "0")).replace(",", ""))
                except Exception:
                    continue
                if close <= 0:
                    continue
                prev = close - chg
                pct = (chg / prev * 100.0) if prev > 0 else 0.0
                sec_name = code_to_sec.get(c, "一般上市")
                sec_stats.setdefault(sec_name, {"up": 0, "dn": 0, "pcts": []})
                sec_stats[sec_name]["pcts"].append(pct)

                if chg > 0:
                    up_cnt += 1
                    sec_stats[sec_name]["up"] += 1
                    if pct >= 9.5:
                        lu_cnt += 1
                elif chg < 0:
                    dn_cnt += 1
                    sec_stats[sec_name]["dn"] += 1
                    if pct <= -9.5:
                        ld_cnt += 1
                else:
                    flat_cnt += 1
    except Exception:
        pass

    up_sec_rows, dn_sec_rows = [], []
    for sname, st_v in sec_stats.items():
        if len(st_v["pcts"]) < 2:
            continue
        avg_p = round(float(np.mean(st_v["pcts"])), 2)
        row_obj = {"產業別": sname, "平均漲跌(%)": avg_p, "上漲家數": st_v["up"], "下跌家數": st_v["dn"]}
        if avg_p >= 0:
            up_sec_rows.append(row_obj)
        else:
            dn_sec_rows.append(row_obj)

    up_df = pd.DataFrame(up_sec_rows).sort_values("平均漲跌(%)", ascending=False).head(10) if up_sec_rows else pd.DataFrame()
    dn_df = pd.DataFrame(dn_sec_rows).sort_values("平均漲跌(%)", ascending=True).head(10) if dn_sec_rows else pd.DataFrame()

    return {
        "data_date": date_str,
        "up_cnt": up_cnt,
        "dn_cnt": dn_cnt,
        "flat_cnt": flat_cnt,
        "limit_up_cnt": lu_cnt,
        "limit_dn_cnt": ld_cnt,
        "up_sectors": up_df,
        "dn_sectors": dn_df,
    }


@st.cache_data(ttl=900, show_spinner=False)
def fetch_institutional_data():
    """抓取證交所最新交易日三大法人買賣超明細"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    base_t86 = "https://twse.com.tw"
    tw_now = datetime.now(TW_TZ)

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
