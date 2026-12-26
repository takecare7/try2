import pandas as pd, numpy as np, yfinance as yf, requests, urllib3
from datetime import datetime, timedelta, timezone

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
TW_TZ = timezone(timedelta(hours=8))
_NAME_CACHE = {}

def get_now_tw_str(): return datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")

def _get_json(url):
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10, verify=False)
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
        _NAME_CACHE.update({"2330":"台積電","2317":"鴻海","2454":"聯發科","2303":"聯電","2603":"長榮","3231":"緯創","2881":"富邦金","0050":"元大台灣50","0056":"元大高股息","00878":"國泰永續高股息","00919":"群益台灣精選高息","00929":"復華台灣科技優息"})
    return _NAME_CACHE

def format_sym_name(sym):
    cid = str(sym).replace(".TW", "").replace(".TWO", "").strip()
    nm = get_tw_name_map().get(cid, "")
    return f"{cid} {nm}".strip() if nm else str(sym)

def fetch_weekly_hot_stocks(top_n=25):
    """取得近一週台股成交量與活躍度前 25 檔熱門股清單（供下拉選單使用）"""
    try:
        df = pd.DataFrame(_get_json("https://twse.com.tw"))
        df["Code"] = df["Code"].str.strip()
        df = df[df["Code"].str.len().isin([4, 5, 6]) & ~df["Code"].str.startswith("91")].copy()
        for c in ["TradeVolume", "ClosingPrice", "Change"]: df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df = df[(df["ClosingPrice"] > 10) & (df["TradeVolume"] > 1000000)]
        top = df.sort_values("TradeVolume", ascending=False).head(top_n)
        res = [f"{r['Code'].strip()} {r['Name'].strip()}" for _, r in top.iterrows()]
        if res: return res
    except Exception:
        pass
    return ["2317 鴻海", "2603 長榮", "3231 緯創", "2303 聯電", "00919 群益台灣精選高息", "00878 國泰永續高股息", "0050 元大台灣50", "2330 台積電", "2454 聯發科", "2881 富邦金"]

def fetch_twse_all_liquid(max_price=95.0, top_n=35):
    try:
        df = pd.DataFrame(_get_json("https://twse.com.tw"))
        df["Code"] = df["Code"].str.strip()
        df = df[df["Code"].str.len().isin([4, 5, 6]) & ~df["Code"].str.startswith("91")].copy()
        for c in ["TradeVolume", "ClosingPrice", "Change"]: df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df = df[(df["ClosingPrice"] >= 10) & (df["ClosingPrice"] <= max_price) & (df["TradeVolume"] >= 1500000)]
        return df.sort_values("TradeVolume", ascending=False).head(top_n)["Code"].tolist()
    except Exception:
        return ["2603", "3231", "2317", "2303", "2881", "0050", "00632R", "00919", "00929", "00878"]

def fetch_twse_top25_raw(mode="volume"):
    now = get_now_tw_str()
    try:
        df = pd.DataFrame(_get_json("https://twse.com.tw"))
        df = df[df["Code"].str.strip().str.len().isin([4, 5, 6])].copy()
        for c in ["TradeVolume", "ClosingPrice", "Change"]: df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df = df[(df["ClosingPrice"] > 10) & (df["TradeVolume"] > 500000)].copy()
        pc = df["ClosingPrice"] - df["Change"]
        df["漲跌幅(%)"] = np.where(pc > 0, (df["Change"] / pc) * 100, 0.0).round(2)
        df["成交張數"] = (df["TradeVolume"] / 1000.0).round(0).astype(int)
        df["成交金額(億)"] = ((df["ClosingPrice"] * df["TradeVolume"]) / 1e8).round(2)
        df["標的名稱"] = df["Code"].str.strip() + " " + df["Name"].str.strip()
        top = df.sort_values("TradeVolume" if mode == "volume" else "漲跌幅(%)", ascending=False).head(25)
        out = top[["Code", "標的名稱", "ClosingPrice", "漲跌幅(%)", "成交張數", "成交金額(億)"]].copy()
        out.columns = ["代號", "標的名稱", "現價", "漲跌幅(%)", "成交張數", "成交金額(億)"]
        return out.reset_index(drop=True), True, now
    except Exception:
        return pd.DataFrame([{"代號": "2317", "標的名稱": "2317 鴻海", "現價": 180.0, "漲跌幅(%)": 1.5, "成交張數": 45000, "成交金額(億)": 81.0}]), False, now

def fetch_prev_day_trading_top(top_n=25):
    try:
        df = pd.DataFrame(_get_json("https://twse.com.tw"))
        if df.empty: return pd.DataFrame(), "無當沖資料"
        roc_d = str(df.iloc[0]["Date"]).strip()
        ad_d = f"{int(roc_d[:3])+1911}{roc_d[3:5]}{roc_d[5:7]}"
        to_n = lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce").fillna(0)
        df["當沖張數"] = (to_n(df["DayTradingVolume"]) / 1000.0).round(0).astype(int)
        df["當沖毛損益(萬)"] = ((to_n(df["DayTradingSellAmount"]) - to_n(df["DayTradingBuyAmount"])) / 10000.0).round(1)
        df["代號"] = df["Code"].str.strip()
        df["標的名稱"] = df["代號"] + " " + df["Name"].str.strip()
        df["類型"] = np.where(df["代號"].str.startswith("00"), "ETF", "個股")
        top = df[df["當沖張數"] > 0].sort_values("當沖張數", ascending=False).head(top_n).copy()
        flow_map = {}
        j_inst = _get_json(f"https://twse.com.tw{ad_d}&selectType=ALLBUT0999&response=json")
        if j_inst.get("stat") == "OK" and "data" in j_inst:
            for r in j_inst["data"]:
                c = str(r[0]).strip()
                if c in top["代號"].values:
                    vals = [int(round(float(str(r[idx]).replace(",", "")) / 1000)) for idx in [4, 10, 11]]
                    tags = [f"{nm}{'進' if v>0 else '出'}{abs(v)}張" for nm, v in zip(["外資", "投信", "自營"], vals) if v != 0]
                    flow_map[c] = " / ".join(tags) if tags else "法人觀望"
        top["誰進場/誰出場"] = top["代號"].map(flow_map).fillna("無法人明細")
        return top[["代號", "標的名稱", "類型", "當沖張數", "當沖毛損益(萬)", "誰進場/誰出場"]].reset_index(drop=True), f"基準日：{ad_d[:4]}-{ad_d[4:6]}-{ad_d[6:]}"
    except Exception: return pd.DataFrame(), "連線逾時"

def fetch_swing_institutional_chips():
    try:
        for i in range(6):
            d_str = (datetime.now(TW_TZ) - timedelta(days=i)).strftime("%Y%m%d")
            j = _get_json(f"https://twse.com.tw{d_str}&selectType=ALLBUT0999&response=json")
            if j.get("stat") == "OK" and "data" in j:
                df = pd.DataFrame(j["data"], columns=j["fields"])
                df = df[df["證券代號"].str.strip().str.len().isin([4, 5, 6])].copy()
                to_l = lambda s: (pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce").fillna(0) / 1000.0).round(0).astype(int)
                df["外資(張)"], df["投信(張)"] = to_l(df.iloc[:, 4]), to_l(df.iloc[:, 10])
                df["主力合計(張)"] = df["外資(張)"] + df["投信(張)"]
                df["代號"] = df["證券代號"].str.strip()
                df["標的名稱"] = df["代號"] + " " + df["證券名稱"].str.strip()
                cols = ["代號", "標的名稱", "投信(張)", "外資(張)", "主力合計(張)"]
                buy = df[(df["投信(張)"] > 100) | (df["主力合計(張)"] > 1500)].sort_values(["投信(張)", "主力合計(張)"], ascending=False).head(20)[cols].reset_index(drop=True)
                sell = df[(df["投信(張)"] < -100) | (df["主力合計(張)"] < -1500)].sort_values(["投信(張)", "主力合計(張)"], ascending=True).head(20)[cols].reset_index(drop=True)
                return buy, sell, f"基準日：{j.get('date', d_str)}"
        return pd.DataFrame(), pd.DataFrame(), "無資料"
    except Exception: return pd.DataFrame(), pd.DataFrame(), "連線逾時"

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
                df = df.reset_index()
                df["dt"] = pd.to_datetime(df["Datetime" if "Datetime" in df.columns else "Date"])
                if df["dt"].dt.tz is not None: df["dt"] = df["dt"].dt.tz_convert(TW_TZ).dt.tz_localize(None)
                df = df.sort_values("dt").drop_duplicates("dt").set_index("dt")
                if tf_code == "3m": df = df.resample("3min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
                df = df.reset_index()
                df["date"] = df["dt"].dt.strftime("%Y-%m-%d %H:%M" if tf_code != "1d" else "%Y-%m-%d")
                for c in ["Open", "High", "Low", "Close", "Volume"]: df[c.lower()] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
                return df[df["close"] > 0][["dt", "date", "open", "high", "low", "close", "volume"]].reset_index(drop=True), ("TW" if is_tw else "US"), tk
        except Exception: continue
    return pd.DataFrame(), ("TW" if is_tw else "US"), sym
