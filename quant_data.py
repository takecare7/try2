import time, warnings, urllib3, requests
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta, timezone

warnings.filterwarnings("ignore")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
TW_TZ = timezone(timedelta(hours=8))

US_CN_ALIAS = {
    "輝達": "NVDA", "英偉達": "NVDA", "蘋果": "AAPL", "特斯拉": "TSLA", "微軟": "MSFT",
    "谷歌": "GOOGL", "亞馬遜": "AMZN", "臉書": "META", "超微": "AMD", "博通": "AVGO",
    "台積電ADR": "TSM", "美光": "MU", "英特爾": "INTC", "網飛": "NFLX", "好市多": "COST",
    "標普500": "SPY", "納斯達克": "QQQ", "費半": "SOXX", "安謀": "ARM", "美超微": "SMCI"
}

SECTOR_CODE_MAP = {
    "01": "水泥", "02": "食品", "03": "塑膠", "04": "紡織", "05": "電機", "06": "電器電纜",
    "08": "玻璃陶瓷", "09": "造紙", "10": "鋼鐵", "11": "橡膠", "12": "汽車", "13": "電子",
    "14": "建材營造", "15": "航運", "16": "觀光餐旅", "17": "金融保險", "18": "貿易百貨",
    "20": "其他", "21": "化學", "22": "生技醫療", "23": "油電燃氣", "24": "半導體",
    "25": "電腦週邊", "26": "光電", "27": "通信網路", "28": "電子零組件", "29": "電子通路",
    "30": "資訊服務", "31": "其他電子", "35": "綠能環保", "36": "數位雲端", "37": "運動休閒", "38": "居家生活"
}

TW_HOLIDAYS = {
    "01-01", "02-28", "04-04", "04-05", "05-01", "10-10",
    "2025-01-23", "2025-01-24", "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
    "2025-04-03", "2025-05-30", "2025-10-06", "2026-02-12", "2026-02-13", "2026-02-16", "2026-02-17",
    "2026-02-18", "2026-02-19", "2026-02-20", "2026-04-03", "2026-04-06", "2026-06-19", "2026-09-25", "2026-10-09"
}


def is_tw_trading_day(dt_obj):
    return dt_obj.weekday() < 5 and dt_obj.strftime("%m-%d") not in TW_HOLIDAYS and dt_obj.strftime("%Y-%m-%d") not in TW_HOLIDAYS


def get_recent_trade_dates(n=10):
    try:
        ref = yf.download("0050.TW", period="2mo", interval="1d", progress=False)
        if ref is not None and not ref.empty:
            if ref.index.tz is not None:
                ref.index = ref.index.tz_convert("Asia/Taipei").tz_localize(None)
            dates = [d.strftime("%Y-%m-%d") for d in sorted(ref.index.unique(), reverse=True) if is_tw_trading_day(d)][:n]
            if len(dates) >= n:
                return dates
    except Exception:
        pass
    cur = datetime.now(TW_TZ) - timedelta(days=1 if datetime.now(TW_TZ).hour < 9 else 0)
    dates = []
    while len(dates) < n:
        if is_tw_trading_day(cur):
            dates.append(cur.strftime("%Y-%m-%d"))
        cur -= timedelta(days=1)
    return dates


def clear_all_market_caches():
    try:
        st.cache_data.clear()
    except Exception:
        pass
    for k in [k for k in st.session_state.keys() if k.startswith(("cache_df_", "cache_model_", "cache_inst_"))]:
        del st.session_state[k]


def format_sym_name(tk):
    cid = str(tk).replace(".TW", "").replace(".TWO", "").strip()
    for label, sym in _load_tw_market_directory().items():
        if sym == tk or label.startswith(f"{cid} "):
            return label
    for cn, us_tk in US_CN_ALIAS.items():
        if us_tk == tk.upper():
            return f"{us_tk} {cn}"
    return cid


@st.cache_data(ttl=43200, show_spinner=False)
def _load_tw_market_directory():
    headers = {"User-Agent": "Mozilla/5.0"}
    directory = {}
    for suffix, mode in [("TW", "2"), ("TWO", "4")]:
        try:
            res = requests.get(f"https://twse.com.tw{mode}", headers=headers, timeout=10, verify=False)
            res.encoding = "big5"
            for item in pd.read_html(res.text)[0].iloc[2:, 0].dropna():
                parts = str(item).replace("\u3000", " ").split()
                if len(parts) >= 2:
                    c, n = parts[0].strip(), "".join(parts[1:]).strip()
                    if (len(c) == 4 and c.isdigit()) or (c.startswith("00") and 4 <= len(c) <= 6):
                        directory[f"{c} {n}"] = f"{c}.{suffix}"
        except Exception:
            continue
    if len(directory) < 500:
        for url, suf, ck, nk in [
            ("https://twse.com.tw", "TW", "Code", "Name"),
            ("https://tpex.org.tw", "TWO", "SecuritiesCompanyCode", "CompanyName")
        ]:
            try:
                for r in requests.get(url, headers=headers, timeout=8, verify=False).json():
                    c, n = str(r.get(ck, "")).strip(), str(r.get(nk, "")).strip()
                    if c and n:
                        directory[f"{c} {n}"] = f"{c}.{suf}"
            except Exception:
                pass
    if not directory:
        directory.update({
            "2330 台積電": "2330.TW", "2317 鴻海": "2317.TW", "2454 聯發科": "2454.TW", "3037 欣興": "3037.TW",
            "3231 緯創": "3231.TW", "2382 廣達": "2382.TW", "2308 台達電": "2308.TW", "0050 元大台灣50": "0050.TW"
        })
    return directory


def _search_yahoo_global(query):
    try:
        res = requests.get("https://yahoo.com", params={"q": query, "quotesCount": 10}, headers={"User-Agent": "Mozilla/5.0"}, timeout=6).json()
        for q in res.get("quotes", []):
            sym = q.get("symbol", "")
            if sym.endswith((".TW", ".TWO")) or q.get("quoteType") in ["EQUITY", "ETF", "INDEX"]:
                name = q.get("shortname") or q.get("longname") or sym
                return (f"{sym.split('.')[0]} {name}" if sym.endswith((".TW", ".TWO")) else f"{sym} ({name})"), sym
    except Exception:
        pass
    return None, None


def resolve_free_query(user_input):
    query = str(user_input).strip()
    if not query:
        return "3037 欣興", "3037.TW"
    if query in US_CN_ALIAS:
        return f"{US_CN_ALIAS[query]} {query}", US_CN_ALIAS[query]
    directory = _load_tw_market_directory()
    if query in directory:
        return query, directory[query]
    matches = [k for k in directory if query.upper() in k.upper()]
    if matches:
        exact = [m for m in matches if m.split(" ", 1)[-1] == query or m.split(" ", 1)[0] == query.upper()]
        pick = exact[0] if exact else sorted(matches, key=lambda x: (not x.startswith(query), len(x)))[0]
        return pick, directory[pick]
    token = query.split()[0].upper()
    if token.replace("-", "").isalpha() and 1 <= len(token) <= 6:
        try:
            if not yf.download(token, period="5d", progress=False).empty:
                return f"{token} (美股/ETF)", token
        except Exception:
            pass
    yf_label, yf_sym = _search_yahoo_global(query)
    if yf_sym:
        return yf_label, yf_sym
    for suffix in ["TW", "TWO"]:
        sym = f"{token}.{suffix}" if not token.endswith((".TW", ".TWO")) else token
        try:
            if not yf.download(sym, period="5d", progress=False).empty:
                return f"{token} ({suffix})", sym
        except Exception:
            pass
    return query, token


def _fetch_tw_official_daily(cid, is_otc=False, months=3):
    rows, now, headers = [], datetime.now(TW_TZ), {"User-Agent": "Mozilla/5.0"}
    for m in range(months):
        dt = now.replace(day=1) - timedelta(days=28 * m)
        url = (f"https://tpex.org.tw{dt.year-1911}/{dt.strftime('%m')}&stkno={cid}&response=json"
               if is_otc else f"https://twse.com.tw{dt.strftime('%Y%m01')}&stockNo={cid}&response=json")
        try:
            r = requests.get(url, headers=headers, timeout=8, verify=False).json()
            data = (r.get("aaData") or r.get("tables", [{}])[0].get("data", [])) if is_otc else (r.get("data", []) if r.get("stat") == "OK" else [])
            for d in data:
                parts = str(d[0]).strip().replace("＊", "").split("/")
                if len(parts) != 3:
                    continue
                vals = [str(d[i]).replace(",", "").strip() for i in (3, 4, 5, 6)]
                if "--" in vals:
                    continue
                o, h, l, c = map(float, vals)
                vol = float(str(d[1]).replace(",", "") or 0) * (1000.0 if is_otc else 1.0)
                if c > 0:
                    rows.append({"dt": pd.to_datetime(f"{int(parts[0])+1911}-{parts[1].zfill(2)}-{parts[2].zfill(2)}"), "Open": o, "High": h, "Low": l, "Close": c, "Volume": vol})
            time.sleep(0.15)
        except Exception:
            continue
    return pd.DataFrame(rows).drop_duplicates("dt").sort_values("dt").set_index("dt") if rows else pd.DataFrame()


def _merge_tw_daily(yf_df, cid, is_otc=False):
    off = _fetch_tw_official_daily(cid, is_otc=is_otc, months=2)
    if off.empty:
        return yf_df, "Yahoo Finance"
    if yf_df is None or yf_df.empty:
        return off, ("TPEx 櫃買" if is_otc else "TWSE 證交所")
    yf_c = yf_df.copy()
    yf_c.index = pd.to_datetime(yf_c.index.strftime("%Y-%m-%d"))
    comb = yf_c.combine_first(off)
    for idx in off.index:
        if idx >= yf_c.index.max():
            comb.loc[idx] = off.loc[idx]
    return comb.sort_index(), ("Yahoo + TPEx 補齊" if is_otc else "Yahoo + TWSE 補齊")


def evaluate_trading_date_status(df, is_tw=True, interval="1d"):
    now_tw = datetime.now(TW_TZ)
    last_dt = pd.to_datetime(df.index[-1])
    latest_d = last_dt.strftime("%Y-%m-%d")
    is_intra = False
    if interval == "1d" and latest_d == now_tw.strftime("%Y-%m-%d"):
        if (is_tw and (9 <= now_tw.hour < 13 or (now_tw.hour == 13 and now_tw.minute < 35))) or (not is_tw and (now_tw.hour >= 21 or now_tw.hour < 5)):
            is_intra = True
    complete_d = pd.to_datetime(df.index[-2]).strftime("%Y-%m-%d") if (is_intra and len(df) >= 2) else latest_d
    return {
        "latest_quote_date": last_dt.strftime("%Y-%m-%d %H:%M") if interval != "1d" else latest_d,
        "last_complete_close_date": complete_d,
        "intraday_date": latest_d if is_intra else "無（完整收盤）",
        "is_intraday_unclosed": is_intra
    }


@st.cache_data(ttl=180, show_spinner=False)
def _cached_download_ohlcv(cand, period, interval, start_d=None, end_d=None):
    df = yf.download(cand, start=start_d, end=end_d, interval=interval, progress=False) if (start_d and end_d) else yf.download(cand, period=period, interval=interval, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Taipei").tz_localize(None)
    return df


def fetch_history_raw(symbol, interval="1d", start_d=None, end_d=None, period="6mo"):
    _, resolved_tk = resolve_free_query(symbol)
    tk = resolved_tk or str(symbol).strip().upper()
    is_tw = tk.endswith((".TW", ".TWO")) or tk.isdigit()
    cid = tk.replace(".TW", "").replace(".TWO", "")
    cands = [tk] if (tk.endswith((".TW", ".TWO")) or not is_tw) else [f"{cid}.TW", f"{cid}.TWO"]

    for cand in cands:
        try:
            if start_d and end_d:
                s = (pd.to_datetime(start_d) - timedelta(days=30 if interval == "1d" else 3)).strftime("%Y-%m-%d")
                e = (pd.to_datetime(end_d) + timedelta(days=1)).strftime("%Y-%m-%d")
                df = _cached_download_ohlcv(cand, period, interval, s, e)
            else:
                df = _cached_download_ohlcv(cand, "6mo" if (interval == "1d" and period in ["5d", "1mo"]) else period, interval)
            if is_tw and interval == "1d":
                df, _ = _merge_tw_daily(df, cid, is_otc=cand.endswith(".TWO"))
            if df is not None and not df.empty and len(df) >= 3:
                df = df.reset_index()
                df["dt"] = pd.to_datetime(df[df.columns[0]])
                df["date"] = df["dt"].dt.strftime("%Y-%m-%d" if interval in ["1d", "1wk"] else "%Y-%m-%d %H:%M")
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    df[col.lower()] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                return df[["dt", "date", "open", "high", "low", "close", "volume", "Open", "High", "Low", "Close", "Volume"]], ("TW" if is_tw else "US"), cand
        except Exception:
            pass
    if is_tw and interval == "1d":
        fb = _fetch_tw_official_daily(cid, False, 4)
        if fb.empty:
            fb = _fetch_tw_official_daily(cid, True, 4)
        if not fb.empty and len(fb) >= 3:
            fb = fb.reset_index()
            fb["date"] = fb["dt"].dt.strftime("%Y-%m-%d")
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                fb[col.lower()] = fb[col]
            return fb[["dt", "date", "open", "high", "low", "close", "volume", "Open", "High", "Low", "Close", "Volume"]], "TW", f"{cid}.TW"
    return pd.DataFrame(), ("TW" if is_tw else "US"), tk


def fetch_twse_all_liquid(max_price=9999.0, top_n=80):
    headers, rows = {"User-Agent": "Mozilla/5.0"}, []
    for url, suf, ck, pk, vk, min_v in [
        ("https://twse.com.tw", "TW", "Code", "ClosingPrice", "TradeVolume", 500000),
        ("https://tpex.org.tw", "TWO", "SecuritiesCompanyCode", "Close", "TradingShares", 300000)
    ]:
        try:
            for item in requests.get(url, headers=headers, timeout=8, verify=False).json():
                c = str(item.get(ck, "")).strip()
                if c and len(c) <= 6:
                    px = float(str(item.get(pk, "0")).replace(",", ""))
                    vol = float(str(item.get(vk, "0")).replace(",", ""))
                    if 5.0 <= px <= max_price and vol > min_v:
                        rows.append((vol, f"{c}.{suf}"))
        except Exception:
            pass
    rows.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in rows[:top_n]] or ["2330.TW", "2317.TW", "2454.TW", "3231.TW", "3037.TW", "2382.TW", "0050.TW"]


def calc_epanechnikov_kernel(series, bandwidth=14):
    bw = max(2, int(bandwidth))
    w = np.array([max(0.0, 0.75 * (1.0 - ((i ** 2) / (bw ** 2)) ** 2)) for i in range(bw)])
    w /= w.sum() if w.sum() > 0 else 1.0
    vals, n = series.values, len(series)
    res = np.array([sum((vals[idx - i] if idx - i >= 0 else vals[0]) * w[i] for i in range(bw)) for idx in range(n)])
    out = pd.Series(res, index=series.index)
    return out, (out > out.shift(1))


def calc_supertrend_multi(df, periods=10, multiplier=3.0):
    hl2 = (df['High'] + df['Low']) / 2.0
    tr = pd.concat([df['High'] - df['Low'], (df['High'] - df['Close'].shift(1)).abs(), (df['Low'] - df['Close'].shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / periods, adjust=False).mean()
    up, dn, close = np.array(hl2 - multiplier * atr, float), np.array(hl2 + multiplier * atr, float), np.array(df['Close'], float)
    trend = np.ones(len(df), dtype=int)
    for i in range(1, len(df)):
        up[i] = max(up[i], up[i - 1]) if close[i - 1] > up[i - 1] else up[i]
        dn[i] = min(dn[i], dn[i - 1]) if close[i - 1] < dn[i - 1] else dn[i]
        trend[i] = 1 if (trend[i - 1] == -1 and close[i] > dn[i - 1]) else (-1 if (trend[i - 1] == 1 and close[i] < up[i - 1]) else trend[i - 1])
    return np.where(trend == 1, up, np.nan), np.where(trend == -1, dn, np.nan), trend


def calc_rsi_macd_obv(df):
    delta = df['Close'].diff()
    rs = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean() / (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    rsi = (100 - (100 / (1 + rs))).fillna(50.0)
    macd = df['Close'].ewm(span=12, adjust=False).mean() - df['Close'].ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    obv = (np.sign(delta).fillna(0) * df['Volume']).cumsum()
    return rsi, macd, sig, macd - sig, obv, obv.rolling(10, min_periods=1).mean()


def calc_sqzmom_lb(df, length=20, lengthKC=20, multKC=1.5):
    src = df['Close']
    basis, dev = src.rolling(length, min_periods=5).mean(), multKC * src.rolling(length, min_periods=5).std(ddof=0)
    ma = src.rolling(lengthKC, min_periods=5).mean()
    tr = pd.concat([df['High'] - df['Low'], (df['High'] - df['Close'].shift(1)).abs(), (df['Low'] - df['Close'].shift(1)).abs()], axis=1).max(axis=1)
    rangema = tr.rolling(lengthKC, min_periods=5).mean()
    sqzOn = ((basis - dev) > (ma - rangema * multKC)) & ((basis + dev) < (ma + rangema * multKC))
    sqzOff = ((basis - dev) < (ma - rangema * multKC)) & ((basis + dev) > (ma + rangema * multKC))
    mid = ((df['High'].rolling(lengthKC, min_periods=5).max() + df['Low'].rolling(lengthKC, min_periods=5).min()) / 2.0 + ma) / 2.0
    delta, val, x = (src - mid).fillna(0).values, np.zeros(len(df)), np.arange(lengthKC)
    for i in range(lengthKC - 1, len(df)):
        y = delta[i - lengthKC + 1 : i + 1]
        if not np.isnan(y).any():
            m, b = np.polyfit(x, y, 1)
            val[i] = m * (lengthKC - 1) + b
    val_s = pd.Series(val, index=df.index)
    pv_s = val_s.shift(1).fillna(0)
    colors = ['#22c55e' if (v > 0 and v > pv) else ('#15803d' if v > 0 else ('#ef4444' if v < pv else '#991b1b')) for v, pv in zip(val_s, pv_s)]
    dots = ['#0f172a' if on else ('#94a3b8' if off else '#3b82f6') for on, off in zip(sqzOn, sqzOff)]
    return val_s, colors, dots, sqzOn


def calc_luxalgo_msb_ob(df, pivot_len=7, msb_z=0.5, max_obs=8):
    chg = df['Close'].diff()
    mom_z = ((chg - chg.rolling(50, min_periods=5).mean()) / chg.rolling(50, min_periods=5).std(ddof=0).replace(0, np.nan)).fillna(0).values
    vol_pct = df['Volume'].rolling(100, min_periods=1).rank(pct=True).values * 100.0
    highs, lows, opens, closes = df['High'].values, df['Low'].values, df['Open'].values, df['Close'].values
    n, last_ph, last_pl, last_ph_idx, last_pl_idx = len(df), np.nan, np.nan, -1, -1
    msbs, obs, msb_bull, msb_bear = [], [], np.zeros(n, bool), np.zeros(n, bool)
    for i in range(n):
        if i >= 2 * pivot_len:
            c = i - pivot_len
            if highs[c] == np.max(highs[c - pivot_len : c + pivot_len + 1]):
                last_ph, last_ph_idx = highs[c], c
            if lows[c] == np.min(lows[c - pivot_len : c + pivot_len + 1]):
                last_pl, last_pl_idx = lows[c], c
        is_b = (not np.isnan(last_ph)) and (closes[i] > last_ph) and (closes[i - 1] <= last_ph) and (mom_z[i] > msb_z)
        is_s = (not np.isnan(last_pl)) and (closes[i] < last_pl) and (closes[i - 1] >= last_pl) and (mom_z[i] < -msb_z)
        if is_b or is_s:
            if is_b: msb_bull[i] = True
            else: msb_bear[i] = True
            msbs.append({"idx": i, "start_idx": max(0, last_ph_idx if is_b else last_pl_idx), "is_bull": is_b, "level": last_ph if is_b else last_pl})
            ob_i = next((i - k for k in range(1, min(11, i + 1)) if (is_b and closes[i - k] < opens[i - k]) or (is_s and closes[i - k] > opens[i - k])), i)
            top, bot = highs[ob_i], lows[ob_i]
            score = min(100.0, abs(mom_z[i]) * 20.0 + vol_pct[i] * 0.5)
            obs.append({"start": ob_i, "end": n - 1, "top": top, "bot": bot, "poc": (top + bot) / 2.0, "is_bull": is_b, "score": score, "hpz": score > 80.0, "mit": False})
            if is_b: last_ph = np.nan
            else: last_pl = np.nan
        for ob in obs:
            if not ob["mit"] and ((ob["is_bull"] and lows[i] < ob["bot"]) or ((not ob["is_bull"]) and highs[i] > ob["top"])):
                ob["mit"], ob["end"] = True, i
    return msbs, obs[-max_obs:], msb_bull, msb_bear


@st.cache_data(ttl=900, show_spinner=False)
def fetch_institutional_data():
    """上市(TWSE) + 上櫃(TPEx) 完整三大法人（外資、投信、自營商及5/20日累計）"""
    headers, tw_now, frames, d_back = {"User-Agent": "Mozilla/5.0"}, datetime.now(TW_TZ), [], 0
    while len(frames) < 20 and d_back < 40:
        dt = tw_now - timedelta(days=d_back)
        d_back += 1
        if not is_tw_trading_day(dt):
            continue
        ymd, roc = dt.strftime("%Y%m%d"), f"{dt.year-1911}/{dt.strftime('%m/%d')}"
        day_list = []
        try:
            r = requests.get(f"https://twse.com.tw{ymd}&selectType=ALLBUT0999&response=json", headers=headers, timeout=8, verify=False).json()
            if r.get("stat") == "OK" and r.get("data"):
                df = pd.DataFrame(r["data"], columns=r["fields"])
                def _lot(kws):
                    cols = [c for c in df.columns if all(k in c for k in kws)]
                    return (pd.to_numeric(df[cols[0]].astype(str).str.replace(",", ""), errors="coerce").fillna(0) / 1000).round(1) if cols else pd.Series(0.0, index=df.index)
                f_n, t_n, d_n = _lot(["外陸資買賣超股數"]), _lot(["投信買賣超股數"]), _lot(["自營商買賣超股數"])
                day_list.append(pd.DataFrame({
                    "證券代號": df["證券代號"].str.strip(), "證券名稱": df["證券名稱"].str.strip(), "市場別": "上市",
                    "外資張數": f_n, "投信張數": t_n, "自營商張數": d_n, "法人合計張數": (f_n + t_n + d_n).round(1),
                    "資料日期": dt.strftime("%Y-%m-%d")
                }))
        except Exception:
            pass
        try:
            r2 = requests.get(f"https://tpex.org.tw{roc}", headers=headers, timeout=8, verify=False).json()
            rows2 = []
            for row in (r2.get("aaData") or r2.get("tables", [{}])[0].get("data", [])):
                if len(row) >= 16 and len(str(row[0]).strip()) <= 6:
                    to_l = lambda idx: round(float(str(row[idx]).replace(",", "")) / 1000.0, 1) if len(row) > idx else 0.0
                    fn = to_l(10) if len(row) >= 24 else to_l(4)
                    tn = to_l(13) if len(row) >= 24 else to_l(10)
                    dn = to_l(20) if len(row) >= 24 else round(to_l(11) + to_l(14), 1)
                    rows2.append({"證券代號": str(row[0]).strip(), "證券名稱": str(row[1]).strip(), "市場別": "上櫃", "外資張數": fn, "投信張數": tn, "自營商張數": dn, "法人合計張數": round(fn + tn + dn, 1), "資料日期": dt.strftime("%Y-%m-%d")})
            if rows2:
                day_list.append(pd.DataFrame(rows2))
        except Exception:
            pass
        if day_list:
            frames.append(pd.concat(day_list, ignore_index=True))
            time.sleep(0.1)
    if not frames:
        return pd.DataFrame()
    latest, hist = frames[0].copy(), pd.concat(frames, ignore_index=True)
    ud = sorted(hist["資料日期"].unique(), reverse=True)
    s5 = hist[hist["資料日期"].isin(ud[:5])].groupby("證券代號")["法人合計張數"].sum().round(1).rename("近5日法人合計")
    s20 = hist[hist["資料日期"].isin(ud[:20])].groupby("證券代號")["法人合計張數"].sum().round(1).rename("近20日法人合計")
    latest = latest.merge(s5, on="證券代號", how="left").merge(s20, on="證券代號", how="left")
    latest["三大同步買超"] = (latest["外資張數"] > 0) & (latest["投信張數"] > 0) & (latest["自營商張數"] > 0)
    latest["三大同步賣超"] = (latest["外資張數"] < 0) & (latest["投信張數"] < 0) & (latest["自營商張數"] < 0)
    return latest


def get_stock_institutional_summary(yf_symbol):
    if not str(yf_symbol).endswith((".TW", ".TWO")):
        return None
    cid = str(yf_symbol).replace(".TW", "").replace(".TWO", "").strip()
    df = fetch_institutional_data()
    sub = df[df["證券代號"] == cid] if not df.empty else pd.DataFrame()
    if sub.empty:
        return None
    r = sub.iloc[0]
    return {
        "date": r["資料日期"], "market": r["市場別"], "foreign_net": float(r["外資張數"]),
        "trust_net": float(r["投信張數"]), "dealer_net": float(r["自營商張數"]),
        "total_net": float(r["法人合計張數"]), "sum_5d": float(r["近5日法人合計"]),
        "sum_20d": float(r["近20日法人合計"]), "all_buy": bool(r["三大同步買超"]), "all_sell": bool(r["三大同步賣超"])
    }


def fetch_popco_v2_model(yf_symbol, period="6mo", interval="1d"):
    """POPCO V2 七大訊號模組 + 真實法人籌碼 + 漲跌停偵測 + 中性機制"""
    cache_key = f"cache_model_{yf_symbol}_{period}_{interval}"
    warnings_list = []
    try:
        vp = ("5d" if period in ["5d", "1mo", "3mo"] else "1mo") if interval == "5m" else ("1mo" if interval in ["15m", "30m", "60m"] else period)
        is_tw = str(yf_symbol).endswith((".TW", ".TWO"))
        cid = str(yf_symbol).replace(".TW", "").replace(".TWO", "")
        df = _cached_download_ohlcv(yf_symbol, vp, interval)
        sync_src = "Yahoo Finance"
        if is_tw and interval == "1d":
            df, sync_src = _merge_tw_daily(df, cid, is_otc=str(yf_symbol).endswith(".TWO"))

        if df is None or df.empty or len(df) < 12:
            if cache_key in st.session_state:
                old_df, old_meta = st.session_state[cache_key]
                old_meta["safety_warnings"] = ["⚠️ 行情更新異常，已保留先前快取資料。"] + old_meta.get("safety_warnings", [])
                return old_df, old_meta
            return None, {"error": f"無法取得 {yf_symbol} 有效行情"}

        d_stat = evaluate_trading_date_status(df, is_tw=is_tw, interval=interval)
        if d_stat["is_intraday_unclosed"]:
            warnings_list.append(f"🕒 盤中即時K線（{d_stat['intraday_date']}）尚未收盤，正式收盤日為 {d_stat['last_complete_close_date']}。")

        df['Bar_Label'] = df.index.strftime("%m/%d %H:%M" if interval in ["5m", "15m", "30m", "60m"] else "%Y-%m-%d")
        df['Kernel_MA'], df['Kernel_Bull'] = calc_epanechnikov_kernel(df['Close'], 14)
        df['ST10_Up'], df['ST10_Dn'], df['ST10_Trend'] = calc_supertrend_multi(df, 10, 3.0)
        df['ST20_Up'], df['ST20_Dn'], df['ST20_Trend'] = calc_supertrend_multi(df, 20, 3.0)
        df['ST50_Up'], df['ST50_Dn'], df['ST50_Trend'] = calc_supertrend_multi(df, 50, 3.0)
        df['ST100_Up'], df['ST100_Dn'], df['ST100_Trend'] = calc_supertrend_multi(df, 100, 3.0)
        df['RSI'], df['MACD'], df['MACD_Sig'], df['MACD_Hist'], df['OBV'], df['OBV_MA10'] = calc_rsi_macd_obv(df)
        df['SQZ_Val'], df['SQZ_Color'], df['SQZ_DotColor'], df['SQZ_On'] = calc_sqzmom_lb(df)
        msbs, obs, msb_bull, msb_bear = calc_luxalgo_msb_ob(df)
        inst_info = get_stock_institutional_summary(yf_symbol) if is_tw else None

        n = len(df)
        diamond_lvl = np.zeros(n, dtype=int)
        vol_ma5 = df['Volume'].rolling(5, min_periods=1).mean().bfill()
        pct_s = ((df['Close'] - df['Close'].shift(1).bfill()) / df['Close'].shift(1).bfill().replace(0, np.nan) * 100.0).fillna(0.0)

        for i in range(n):
            c_i, o_i, h_i, l_i, pct_i = float(df['Close'].iloc[i]), float(df['Open'].iloc[i]), float(df['High'].iloc[i]), float(df['Low'].iloc[i]), float(pct_s.iloc[i])
            vr_i = float(df['Volume'].iloc[i]) / max(float(vol_ma5.iloc[i]), 1.0)
            m1 = (0.6 if df['ST10_Trend'].iloc[i] == 1 else -0.6) + (0.4 if df['ST20_Trend'].iloc[i] == 1 else -0.4)
            m2 = (0.5 if (df['ST50_Trend'].iloc[i] == 1 and df['ST100_Trend'].iloc[i] == 1) else (-0.5 if (df['ST50_Trend'].iloc[i] == -1 and df['ST100_Trend'].iloc[i] == -1) else 0.0)) + (0.5 if (df['Kernel_Bull'].iloc[i] and c_i >= df['Kernel_MA'].iloc[i]) else -0.5)
            sqz_n, sqz_p = float(df['SQZ_Val'].iloc[i]), float(df['SQZ_Val'].iloc[i - 1]) if i > 0 else 0.0
            m3 = (0.4 if (sqz_n > 0 and sqz_n >= sqz_p) else (-0.4 if (sqz_n < 0 and sqz_n <= sqz_p) else 0.0)) + (0.3 if df['MACD_Hist'].iloc[i] > 0 else -0.3) + (0.3 if df['RSI'].iloc[i] >= 55 else (-0.3 if df['RSI'].iloc[i] <= 45 else 0.0))
            m4 = 1.0 if msb_bull[i] else (-1.0 if msb_bear[i] else (0.3 if c_i > df['Kernel_MA'].iloc[i] else -0.3))
            obv_b = df['OBV'].iloc[i] >= df['OBV_MA10'].iloc[i]
            m5 = 1.0 if (pct_i > 0 and vr_i >= 1.2 and obv_b) else (-1.0 if (pct_i < 0 and vr_i >= 1.2 and not obv_b) else (0.3 if obv_b else -0.3))
            m6 = (1.2 if (inst_info["all_buy"] or inst_info["total_net"] > 500) else (0.6 if inst_info["total_net"] > 0 else (-1.2 if (inst_info["all_sell"] or inst_info["total_net"] < -500) else -0.6))) if (i == n - 1 and inst_info) else 0.0
            u_wick = (h_i - max(c_i, o_i)) / max(h_i - l_i, 1e-6)
            if is_tw and pct_i >= 9.4 and c_i >= h_i * 0.995:
                m7 = 1.8 if vr_i >= 1.1 else 1.4
            elif is_tw and pct_i <= -9.4 and c_i <= l_i * 1.005:
                m7 = -1.8 if vr_i >= 1.1 else -1.4
            elif pct_i >= 4.5 and vr_i >= 1.4:
                m7 = 1.2
            elif pct_i <= -4.5 and vr_i >= 1.4:
                m7 = -1.2
            elif vr_i >= 1.8 and u_wick > 0.55 and pct_i < 2.0:
                m7 = -0.8
            else:
                m7 = 0.0
            net = m1 + m2 + m3 + m4 + m5 + m6 + m7
            diamond_lvl[i] = 0 if abs(net) < 0.45 else (int(np.clip(round(net / 1.3), 1, 5)) if net > 0 else -int(np.clip(round(abs(net) / 1.3), 1, 5)))

        df['Diamond_Lvl'] = diamond_lvl
        show_d = np.zeros(n, dtype=int)
        for i in range(1, n):
            cv, pv = diamond_lvl[i], diamond_lvl[i - 1]
            if (cv != 0 and (((cv > 0 and pv <= 0) or (cv < 0 and pv >= 0)) or (abs(cv) == 5 and abs(pv) < 5))) or i == n - 1:
                show_d[i] = cv
        df['Plot_Diamond'] = show_d

        last, prev_c = df.iloc[-1], float(df['Close'].iloc[-2])
        close = float(last['Close'])
        last_pct = ((close - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
        st10, st50, st100 = int(last['ST10_Trend']), int(last['ST50_Trend']), int(last['ST100_Trend'])
        kr_val, kr_bull = float(last['Kernel_MA']), bool(last['Kernel_Bull'])
        sqz_val, sqz_prev, sqz_on = float(last['SQZ_Val']), float(df['SQZ_Val'].iloc[-2]), bool(last['SQZ_On'])
        cur_dlvl = int(last['Diamond_Lvl'])
        vol_ratio = round(float(last['Volume']) / max(float(vol_ma5.iloc[-1]), 1.0), 2)
        is_lu = is_tw and last_pct >= 9.4 and close >= float(last['High']) * 0.995
        is_ld = is_tw and last_pct <= -9.4 and close <= float(last['Low']) * 1.005

        rec_low, rec_high = float(df['Low'].tail(15).iloc[:-1].min()), float(df['High'].tail(15).iloc[:-1].max())
        rev_tag = (f"🔥 強勢漲停 ({last_pct:+.2f}%)" if is_lu else (f"❄️ 弱勢跌停 ({last_pct:+.2f}%)" if is_ld else
                   (f"破底翻 {rec_low:.1f}" if (float(last['Low']) < rec_low and close > rec_low) else
                   (f"破頂翻 {rec_high:.1f}" if (float(last['High']) > rec_high and close < rec_high) else
                   (f"突破 {rec_high:.1f}" if close > rec_high else (f"跌破 {rec_low:.1f}" if close < rec_low else "區間蓄力"))))))

        pe_status, pe_score, fund_score = "依價格與動能動態校準", 60, 60
        try:
            info = yf.Ticker(yf_symbol).info or {}
            pe, rg = info.get("trailingPE") or info.get("forwardPE"), info.get("revenueGrowth")
            if pe and float(pe) > 0:
                pe_f = float(pe)
                pe_status = f"PE {pe_f:.1f}倍 ({'低估值' if pe_f<=16 else ('合理' if pe_f<=25 else '高本益比')})"
                pe_score = 86 if pe_f <= 16 else (72 if pe_f <= 25 else 45)
            if rg is not None:
                fund_score = int(np.clip(62 + float(rg) * 65, 30, 96))
        except Exception:
            pass

        if inst_info:
            s_chip = int(np.clip(round(55 + np.tanh(inst_info["total_net"] / 1500.0) * 22 + np.tanh(inst_info["sum_5d"] / 4000.0) * 18), 18, 98))
            chip_label, chip_txt = "法人籌碼", f"[{inst_info['market']} {inst_info['date']}] 外資 {inst_info['foreign_net']:+.0f} / 投信 {inst_info['trust_net']:+.0f} / 自營 {inst_info['dealer_net']:+.0f}張"
        else:
            obv_up = float(last['OBV']) >= float(last['OBV_MA10'])
            s_chip = 72 if obv_up else 42
            chip_label, chip_txt = "量價結構籌碼", f"美股採 OBV 能量潮 ({'多方累積' if obv_up else '空方流出'}) 評估"

        st_bull_cnt = sum(1 for x in [st10, st50, st100] if x == 1)
        st_txt = f"{st_bull_cnt}多{3 - st_bull_cnt}空 ({'多' if st10==1 else '空'}/{'多' if st50==1 else '空'}/{'多' if st100==1 else '空'})"
        kr_txt = f"{'多頭向上' if kr_bull else '空頭向下'} ({kr_val:.2f})"
        ab_obs = [o for o in obs if o['is_bull'] and not o['mit']]
        as_obs = [o for o in obs if not o['is_bull'] and not o['mit']]
        ob_txt = f"多方支撐 {ab_obs[-1]['bot']:.1f}~{ab_obs[-1]['top']:.1f}" if ab_obs else (f"空方壓力 {as_obs[-1]['bot']:.1f}~{as_obs[-1]['top']:.1f}" if as_obs else "無未回補 OB")
        sqz_txt = f"{'蓄力擠壓⚫' if sqz_on else '動能釋放⚪'} ({sqz_val:+.2f})"

        conflict = "｜⚡ 短線轉強但中長線仍在修復" if ((st10 == 1 or is_lu) and st50 == -1 and st100 == -1) else ""
        abs_lvl = abs(cur_dlvl)
        if cur_dlvl > 0:
            side, title = "BULL", f"POPCO V2 ｜ {'♦️'*abs_lvl + '▫️'*(5-abs_lvl)} 偏多強勢 Lv.{abs_lvl}{conflict}"
        elif cur_dlvl < 0:
            side, title = "BEAR", f"POPCO V2 ｜ {'❇️'*abs_lvl + '▫️'*(5-abs_lvl)} 偏空弱勢 Lv.{abs_lvl}{conflict}"
        else:
            side, title = "NEUTRAL", f"POPCO V2 ｜ {'▫️'*5} 中性觀望 Lv.0【多空均衡・等待突破】{conflict}"

        scores = {
            "趨勢共振": int(np.clip(32 + st_bull_cnt * 18 + (12 if kr_bull else -8) + (10 if is_lu else 0), 15, 98)),
            "擠壓動能": int(np.clip(52 + (18 if sqz_val > 0 else -14) + (10 if sqz_val > sqz_prev else -5) + (12 if is_lu else 0), 15, 98)),
            chip_label: s_chip, "基本成長": fund_score, "估值安全": pe_score,
            "量能熱度": int(np.clip(45 + vol_ratio * 22, 20, 98)),
        }
        total_sc = round(sum(scores.values()) / len(scores), 1)
        atr = float((df['High'] - df['Low']).rolling(14, min_periods=1).mean().iloc[-1])

        if side == "BULL":
            entry_z, tp_p, sl_p = f"{round(close - 0.3 * atr, 2)} ~ {round(close, 2)}", round(close + 2.2 * atr, 2), round(float(last['ST10_Up']) if not np.isnan(last['ST10_Up']) else close - 1.2 * atr, 2)
        elif side == "BEAR":
            entry_z, tp_p, sl_p = f"{round(close, 2)} ~ {round(close + 0.3 * atr, 2)}", round(close - 2.2 * atr, 2), round(float(last['ST10_Dn']) if not np.isnan(last['ST10_Dn']) else close + 1.2 * atr, 2)
        else:
            entry_z, tp_p, sl_p = f"觀望 {round(close - 0.5 * atr, 2)} ~ {round(close + 0.5 * atr, 2)}", round(close + 1.5 * atr, 2), round(close - 1.5 * atr, 2)

        if is_lu:
            warnings_list.append("🔥 漲停強勢警示：短線買盤強勁，隔日留意開盤獲利了結震盪，勿盲目追高。")
        if is_tw and side == "BULL" and tp_p > close * 1.10:
            warnings_list.append(f"⚠️ 停利目標 {tp_p} 超過明日漲停價 {close*1.10:.2f}，建議分批停利。")

        meta = {
            "is_realtime": True, "sync_source": sync_src, "latest_date": d_stat["latest_quote_date"],
            "last_complete_close_date": d_stat["last_complete_close_date"], "intraday_date": d_stat["intraday_date"],
            "is_intraday_unclosed": d_stat["is_intraday_unclosed"], "safety_warnings": warnings_list,
            "pe_status": pe_status, "rev_tag": rev_tag, "vol_ratio": vol_ratio, "inst_info": inst_info,
            "unified_scores": scores, "unified_total": total_sc, "msbs": msbs, "obs": obs,
            "model_list": [
                {"分析模型": "1. Supertrend 共振 (10/20/50/100)", "多空判定": st_txt, "關鍵數據與解讀": f"短線防護：{last['ST10_Up']:.2f}" if st10 == 1 else f"短線壓力：{last['ST10_Dn']:.2f}"},
                {"分析模型": "2. Epanechnikov 最優核回歸", "多空判定": "🔴 核線向上站穩" if (kr_bull and close >= kr_val) else "🟢 核線向下或跌破", "關鍵數據與解讀": f"核均價：{kr_val:.2f}（乖離 {((close-kr_val)/kr_val)*100:+.2f}%）"},
                {"分析模型": "3. 複合動能 (SQZMOM + RSI + MACD)", "多空判定": "🔴 多方動能擴張" if sqz_val >= sqz_prev else "🟢 動能收斂轉弱", "關鍵數據與解讀": f"{sqz_txt}｜RSI {last['RSI']:.0f}｜MACD柱 {last['MACD_Hist']:+.2f}"},
                {"分析模型": "4. LuxAlgo 結構與訂單塊 (MSB/OB)", "多空判定": "🔴 多頭突破" if (msbs and msbs[-1]['is_bull']) else ("🟢 空頭跌破" if msbs else "🟡 區間整理"), "關鍵數據與解讀": ob_txt},
                {"分析模型": "5. 真實三大法人與 OBV 籌碼", "多空判定": "🔴 法人買盤進駐" if (inst_info and inst_info["total_net"] > 0) else ("🟢 法人賣超調節" if (inst_info and inst_info["total_net"] < 0) else "🟡 籌碼中性"), "關鍵數據與解讀": chip_txt},
                {"分析模型": "6. 漲跌停爆發與基本面估值", "多空判定": f"🏷️ {rev_tag}", "關鍵數據與解讀": f"{pe_status}｜量比 {vol_ratio:.2f}x｜綜合 {total_sc} 分"},
            ],
            "summary_cards": {"st": st_txt, "kernel": kr_txt, "ob": ob_txt, "sqz": sqz_txt},
            "popco": {"level": abs_lvl, "raw_lvl": cur_dlvl, "side": side, "strength_title": title, "entry": entry_z, "tp": tp_p, "sl": sl_p}
        }
        st.session_state[cache_key] = (df, meta)
        return df, meta
    except Exception as e:
        if cache_key in st.session_state:
            old_df, old_meta = st.session_state[cache_key]
            old_meta["safety_warnings"] = [f"⚠️ 模型異常（{e}），已保留先前快取。"]
            return old_df, old_meta
        return None, {"error": str(e)}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_breadth_and_sectors(date_str):
    headers = {"User-Agent": "Mozilla/5.0"}
    up_cnt = dn_cnt = flat_cnt = lu_cnt = ld_cnt = 0
    sec_stats, code_to_sec = {}, {}
    try:
        for item in requests.get("https://twse.com.tw", headers=headers, timeout=8, verify=False).json():
            c = str(item.get("公司代號", "")).strip()
            if c:
                code_to_sec[c] = SECTOR_CODE_MAP.get(str(item.get("產業別", "")).strip().zfill(2), "其他電子/傳產")
    except Exception:
        pass

    for url, is_otc in [("https://twse.com.tw", False), ("https://tpex.org.tw", True)]:
        try:
            for item in requests.get(url, headers=headers, timeout=8, verify=False).json():
                c = str(item.get("SecuritiesCompanyCode" if is_otc else "Code", "")).strip()
                if len(c) != 4 or not c.isdigit():
                    continue
                close = float(str(item.get("Close" if is_otc else "ClosingPrice", "0")).replace(",", ""))
                chg = float(str(item.get("Change", "0")).replace(",", ""))
                if close <= 0:
                    continue
                pct = (chg / (close - chg) * 100.0) if (close - chg) > 0 else 0.0
                sec = "上櫃族群" if is_otc else code_to_sec.get(c, "一般上市")
                sec_stats.setdefault(sec, {"up": 0, "dn": 0, "pcts": []})["pcts"].append(pct)
                if chg > 0:
                    up_cnt += 1; sec_stats[sec]["up"] += 1
                    if pct >= 9.5: lu_cnt += 1
                elif chg < 0:
                    dn_cnt += 1; sec_stats[sec]["dn"] += 1
                    if pct <= -9.5: ld_cnt += 1
                else:
                    flat_cnt += 1
        except Exception:
            pass

    up_r, dn_r = [], []
    for k, v in sec_stats.items():
        if len(v["pcts"]) >= 2:
            avg_p = round(float(np.mean(v["pcts"])), 2)
            row = {"產業別": k, "平均漲跌(%)": avg_p, "上漲家數": v["up"], "下跌家數": v["dn"]}
            (up_r if avg_p >= 0 else dn_r).append(row)
    return {
        "data_date": date_str, "up_cnt": up_cnt, "dn_cnt": dn_cnt, "flat_cnt": flat_cnt,
        "limit_up_cnt": lu_cnt, "limit_dn_cnt": ld_cnt,
        "up_sectors": pd.DataFrame(up_r).sort_values("平均漲跌(%)", ascending=False).head(10) if up_r else pd.DataFrame(),
        "dn_sectors": pd.DataFrame(dn_r).sort_values("平均漲跌(%)", ascending=True).head(10) if dn_r else pd.DataFrame(),
    }
