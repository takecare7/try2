import pandas as pd, numpy as np, yfinance as yf, requests, urllib3
from datetime import datetime, timedelta, timezone

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
TW_TZ = timezone(timedelta(hours=8))
_NAME_CACHE = {}

def get_now_tw_str(): return datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")

def _get_json(url, timeout=8):
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout, verify=False)
    r.encoding = "utf-8"
    return r.json()

def get_tw_name_map():
    global _NAME_CACHE
    if _NAME_CACHE: return _NAME_CACHE
    try:
        for r in _get_json("https://twse.com.tw"):
            c, n = str(r.get("Code", "")).strip(), str(r.get("Name", "")).strip()
            if c and n: _NAME_CACHE[c] = n
    except Exception:
        _NAME_CACHE.update({"2330":"台積電","2317":"鴻海","2454":"聯發科","2303":"聯電","2603":"長榮","3231":"緯創","2881":"富邦金","0050":"元大台灣50","00878":"國泰永續高股息","00919":"群益台灣精選高息"})
    return _NAME_CACHE

def format_sym_name(sym):
    cid = str(sym).replace(".TW", "").replace(".TWO", "").strip()
    nm = get_tw_name_map().get(cid, "")
    return f"{cid} {nm}".strip() if nm else str(sym)

def fetch_weekly_hot_stocks(top_n=25):
    try:
        df = pd.DataFrame(_get_json("https://twse.com.tw"))
        df["Code"] = df["Code"].str.strip()
        df = df[df["Code"].str.len().isin([4, 5, 6]) & ~df["Code"].str.startswith("91")].copy()
        for c in ["TradeVolume", "ClosingPrice"]: df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        top = df[(df["ClosingPrice"] > 10) & (df["TradeVolume"] > 1000000)].sort_values("TradeVolume", ascending=False).head(top_n)
        res = [f"{r['Code'].strip()} {r['Name'].strip()}" for _, r in top.iterrows()]
        if res: return res
    except Exception: pass
    return ["2317 鴻海", "2603 長榮", "3231 緯創", "2303 聯電", "00919 群益台灣精選高息", "00878 國泰永續高股息", "0050 元大台灣50", "2330 台積電"]

def fetch_twse_all_liquid(max_price=95.0, top_n=35):
    try:
        df = pd.DataFrame(_get_json("https://twse.com.tw"))
        df["Code"] = df["Code"].str.strip()
        df = df[df["Code"].str.len().isin([4, 5, 6]) & ~df["Code"].str.startswith("91")].copy()
        for c in ["TradeVolume", "ClosingPrice"]: df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        return df[(df["ClosingPrice"] >= 10) & (df["ClosingPrice"] <= max_price) & (df["TradeVolume"] >= 1500000)].sort_values("TradeVolume", ascending=False).head(top_n)["Code"].tolist()
    except Exception: return ["2603", "3231", "2317", "2303", "2881", "0050", "00919", "00929", "00878"]

def fetch_history_raw(symbol, tf_code="5m", start_dt=None, end_dt=None, period="5d"):
    sym = symbol.strip().upper().split()[0]
    is_tw = sym.isdigit() or sym.endswith((".TW", ".TWO")) or (len(sym) >= 5 and sym[:4].isdigit())
    iv = "1m" if tf_code == "3m" else tf_code
    dl = lambda tk: yf.download(tk, start=start_dt, end=end_dt, interval=iv, progress=False, auto_adjust=False) if (start_dt and end_dt) else yf.download(tk, period=period, interval=iv, progress=False, auto_adjust=False)
    for tk in ([f"{sym.replace('.TW','').replace('.TWO','')}{s}" for s in [".TW", ".TWO"]] if is_tw else [sym]):
        try:
            df = dl(tk)
            if not df.empty and len(df) > 2:
                if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
                df = df.reset_index(); df["dt"] = pd.to_datetime(df["Datetime" if "Datetime" in df.columns else "Date"])
                if df["dt"].dt.tz is not None: df["dt"] = df["dt"].dt.tz_convert(TW_TZ).dt.tz_localize(None)
                df = df.sort_values("dt").drop_duplicates("dt").set_index("dt")
                if tf_code == "3m": df = df.resample("3min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
                df = df.reset_index(); df["date"] = df["dt"].dt.strftime("%Y-%m-%d %H:%M" if tf_code != "1d" else "%Y-%m-%d")
                for c in ["Open", "High", "Low", "Close", "Volume"]: df[c.lower()] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
                return df[df["close"] > 0][["dt", "date", "open", "high", "low", "close", "volume"]].reset_index(drop=True), ("TW" if is_tw else "US"), tk
        except Exception: continue
    return pd.DataFrame(), ("TW" if is_tw else "US"), sym
