import pandas as pd, numpy as np, yfinance as yf, requests, urllib3, math
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
TW_TZ = timezone(timedelta(hours=8))

def get_now_tw_str():
    return datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")

def _get_json_utf8(url):
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8, verify=False)
    r.encoding = "utf-8"
    return r.json()

def fetch_twse_top25_raw(mode="volume"):
    now = get_now_tw_str()
    try:
        df = pd.DataFrame(_get_json_utf8("https://twse.com.tw"))
        df = df[df["Code"].str.strip().str.len() == 4].copy()
        for c in ["TradeVolume", "ClosingPrice", "Change"]:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df = df[(df["ClosingPrice"] > 10) & (df["TradeVolume"] > 500000)].copy()
        pc = df["ClosingPrice"] - df["Change"]
        df["漲跌幅(%)"] = np.where(pc > 0, (df["Change"] / pc) * 100, 0.0).round(2)
        df["成交張數"] = (df["TradeVolume"] / 1000.0).round(0).astype(int)
        df["成交金額(億)"] = ((df["ClosingPrice"] * df["TradeVolume"]) / 1e8).round(2)
        top = df.sort_values("TradeVolume" if mode == "volume" else "漲跌幅(%)", ascending=False).head(25)
        out = top[["Code", "Name", "ClosingPrice", "漲跌幅(%)", "成交張數", "成交金額(億)"]].copy()
        out.columns = ["代號", "名稱", "現價", "漲跌幅(%)", "成交張數", "成交金額(億)"]
        return out.reset_index(drop=True), True, now
    except Exception:
        fb = [
            {"代號": "2330", "名稱": "台積電", "現價": 1480.0, "漲跌幅(%)": 1.72, "成交張數": 34200, "成交金額(億)": 506.16},
            {"代號": "2317", "名稱": "鴻海", "現價": 215.0, "漲跌幅(%)": 2.38, "成交張數": 58900, "成交金額(億)": 126.64},
            {"代號": "2454", "名稱": "聯發科", "現價": 1420.0, "漲跌幅(%)": 1.43, "成交張數": 9800, "成交金額(億)": 139.16},
            {"代號": "2382", "名稱": "廣達", "現價": 318.0, "漲跌幅(%)": 2.91, "成交張數": 41200, "成交金額(億)": 131.02}
        ]
        return pd.DataFrame(fb), False, now

def fetch_swing_institutional_chips():
    try:
        for i in range(6):
            d_str = (datetime.now(TW_TZ) - timedelta(days=i)).strftime("%Y%m%d")
            j = _get_json_utf8(f"https://twse.com.tw{d_str}&selectType=ALLBUT0999&response=json")
            if j.get("stat") == "OK" and "data" in j:
                df = pd.DataFrame(j["data"], columns=j["fields"])
                df = df[df["證券代號"].str.strip().str.len() == 4].copy()
                to_l = lambda s: (pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce").fillna(0) / 1000.0).round(0).astype(int)
                df["外資(張)"], df["投信(張)"] = to_l(df.iloc[:, 4]), to_l(df.iloc[:, 10])
                df["主力合計(張)"] = df["外資(張)"] + df["投信(張)"]
                df["代號"], df["名稱"] = df["證券代號"].str.strip(), df["證券名稱"].str.strip()
                cols = ["代號", "名稱", "投信(張)", "外資(張)", "主力合計(張)"]
                buy = df[(df["投信(張)"] > 100) | (df["主力合計(張)"] > 1500)].sort_values(["投信(張)", "主力合計(張)"], ascending=False).head(15)[cols].reset_index(drop=True)
                sell = df[(df["投信(張)"] < -100) | (df["主力合計(張)"] < -1500)].sort_values(["投信(張)", "主力合計(張)"], ascending=True).head(15)[cols].reset_index(drop=True)
                return buy, sell, f"證交所籌碼基準日：{j.get('date', d_str)}"
        return pd.DataFrame(), pd.DataFrame(), "近期無法人統計資料"
    except Exception:
        return pd.DataFrame(), pd.DataFrame(), "證交所資料庫連線逾時"

def analyze_news_sentiment(text):
    bw = {"降息": 22, "cut": 20, "ai": 18, "輝達": 20, "nvidia": 20, "台積電": 18, "tsmc": 18, "創高": 18, "新高": 18, "rally": 16, "surge": 18, "beat": 18, "優於預期": 22, "大買": 16, "買超": 15, "成長": 14, "利多": 20, "反彈": 12, "獲利": 15, "調升": 18, "upgrade": 16, "大漲": 18, "走高": 14, "看旺": 16, "受惠": 15}
    sw = {"升息": -22, "hike": -20, "通膨": -16, "inflation": -16, "關稅": -20, "tariff": -20, "制裁": -18, "禁令": -18, "ban": -18, "重挫": -20, "暴跌": -22, "plunge": -22, "crash": -24, "miss": -18, "不如預期": -20, "下修": -18, "賣超": -15, "衰退": -20, "recession": -22, "戰爭": -22, "利空": -20, "裁員": -14, "大跌": -18, "走低": -14, "提款": -16}
    lt = text.lower()
    sc = max(-95, min(95, sum(w for k, w in bw.items() if k in lt) + sum(w for k, w in sw.items() if k in lt)))
    if sc >= 35: return sc, f"🟢 強力利多 (+{sc}%)", "偏多激勵，有利電子權值與成長股"
    if sc >= 10: return sc, f"🟡 溫和偏多 (+{sc}%)", "正面偏多解讀，大盤具下檔支撐"
    if sc <= -35: return sc, f"🔴 重大利空 ({sc}%)", "避險情緒升溫，提防外資調節風險"
    if sc <= -10: return sc, f"🟠 溫和偏空 ({sc}%)", "短線承壓震盪，建議嚴控停損"
    return 0, "⚪ 中性消息 (0%)", "多空抵銷，回歸技術面與籌碼主導"

def fetch_financial_news():
    feeds = [("🇹🇼 台股即時", "https://google.com"),
             ("🌐 國際財經", "https://google.com"),
             ("🇺🇸 US Market", "https://yahoo.com^GSPC,NVDA,AAPL&region=US&lang=en-US")]
    rows, seen = [], set()
    for cat, url in feeds:
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=7, verify=False)
            r.encoding = "utf-8"
            root = ET.fromstring(r.text)
            for it in root.findall(".//item")[:7]:
                t = (it.findtext("title") or "").strip()
                if t and t not in seen:
                    seen.add(t)
                    sc, bg, nt = analyze_news_sentiment(t)
                    rows.append({"分類": cat, "好壞影響(%)": bg, "影響分數": sc, "新聞標題": t, "市場解讀": nt, "時間": (it.findtext("pubDate") or "")[:16]})
        except Exception: continue
    return pd.DataFrame(rows)

def fetch_history_raw(symbol, tf_code="5m", start_dt=None, end_dt=None, period="5d"):
    sym = symbol.strip().upper()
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

def _calc_kernel_nrp(close_s, bw=14, ktype="Laplace", dev=2.0):
    i = np.arange(bw, dtype=float)
    j = (i ** 2) / (bw ** 2)
    if ktype == "Gaussian": w = np.exp(-(j ** 2) / 2.0)
    elif ktype == "Epanechnikov": w = np.where(j <= 1.0, 0.75 * (1.0 - j ** 2), 0.0)
    elif ktype == "Logistic": w = 1.0 / (np.exp(j) + 2.0 + np.exp(-j))
    elif ktype == "Cauchy": w = 1.0 / (np.pi * (1.0 + j ** 2))
    else: w = 0.5 * np.exp(-np.abs(j)) # Laplace
    w = w / np.sum(w)
    arr = close_s.to_numpy(dtype=float)
    n = len(arr)
    kr = np.full(n, np.nan)
    for t in range(bw - 1, n):
        kr[t] = np.dot(arr[t - bw + 1:t + 1][::-1], w)
    kr_s = pd.Series(kr, index=close_s.index).bfill()
    std = (close_s - kr_s).rolling(bw, min_periods=2).std().fillna(0.0) * dev
    return kr_s, kr_s + std, kr_s - std

def compute_indicators(df, market, tf_code="5m", vol_mult=1.3, rsi_sell=80, rsi_buy=25, bb_std=2.0, min_lvl=1, st_p=10, st_m=3.0, k_type="Laplace", k_bw=14, k_dev=2.0):
    df = df.copy()
    df["vol_display"] = df["volume"] / 1000.0 if market == "TW" else df["volume"]
    for n in [5, 10, 20]: df[f"MA{n}"] = df["close"].rolling(n).mean()
    for n in [20, 50, 200]: df[f"EMA{n}"] = df["close"].ewm(span=n, adjust=False).mean()
    df["VOL_MA5"] = df["vol_display"].rolling(5).mean()
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14, min_periods=1).mean()
    hl2, c_arr = ((df["high"] + df["low"]) / 2.0).to_numpy(), df["close"].to_numpy()
    atr_st = tr.ewm(alpha=1/st_p, adjust=False).mean().to_numpy()
    ub, lb = hl2 + st_m * atr_st, hl2 - st_m * atr_st
    st_l, st_d = np.full(len(df), np.nan), np.ones(len(df), dtype=int)
    for i in range(1, len(df)):
        if ub[i] >= ub[i-1] and c_arr[i-1] <= ub[i-1]: ub[i] = ub[i-1]
        if lb[i] <= lb[i-1] and c_arr[i-1] >= lb[i-1]: lb[i] = lb[i-1]
        st_d[i] = (-1 if c_arr[i] < lb[i] else 1) if st_d[i-1] == 1 else (1 if c_arr[i] > ub[i] else -1)
        st_l[i] = lb[i] if st_d[i] == 1 else ub[i]
    df["ST_DIR"], df["ST_UP"], df["ST_DN"] = st_d, np.where(st_d == 1, st_l, np.nan), np.where(st_d == -1, st_l, np.nan)
    df["KR"], df["KR_UP"], df["KR_DN"] = _calc_kernel_nrp(df["close"], int(k_bw), k_type, float(k_dev))
    df["KR_SLOPE"] = df["KR"].diff().fillna(0.0)
    df["KR_BULL"] = np.where(df["KR_SLOPE"] >= 0, df["KR"], np.nan)
    df["KR_BEAR"] = np.where(df["KR_SLOPE"] < 0, df["KR"], np.nan)

    up, dn = df["high"].diff(), -df["low"].diff()
    atr_s = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    p_di = 100 * (pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr_s)
    m_di = 100 * (pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr_s)
    df["ADX"] = (100 * ((p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan))).ewm(alpha=1/14, adjust=False).mean().fillna(20.0)
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    s_day = ((df["dt"] - timedelta(hours=12)).dt.date if market == "US" else df["dt"].dt.date) if tf_code != "1d" else df.index // 20
    df["VWAP"] = ((tp * df["volume"]).groupby(s_day).cumsum() / df["volume"].groupby(s_day).cumsum().replace(0, np.nan)).fillna(tp)
    df["BB_UPPER"], df["BB_LOWER"] = df["MA20"] + bb_std * df["close"].rolling(20).std(), df["MA20"] - bb_std * df["close"].rolling(20).std()
    df["MACD_DIF"] = df["close"].ewm(span=12, adjust=False).mean() - df["close"].ewm(span=26, adjust=False).mean()
    df["MACD_DEA"] = df["MACD_DIF"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = (df["MACD_DIF"] - df["MACD_DEA"]) * 2
    df["MACD_GOLD"] = (df["MACD_DIF"] > df["MACD_DEA"]) & (df["MACD_DIF"].shift(1) <= df["MACD_DEA"].shift(1))
    df["MACD_DEAD"] = (df["MACD_DIF"] < df["MACD_DEA"]) & (df["MACD_DIF"].shift(1) >= df["MACD_DEA"].shift(1))
    d = df["close"].diff()
    df["RSI"] = (100 - (100 / (1 + (d.clip(lower=0).rolling(14).mean() / (-d.clip(upper=0)).rolling(14).mean().replace(0, np.nan))))).fillna(50.0)
    rsv = ((df["close"] - df["low"].rolling(9).min()) / (df["high"].rolling(9).max() - df["low"].rolling(9).min()).replace(0, np.nan)) * 100
    df["K"], df["D"] = rsv.ewm(com=2, adjust=False).mean().fillna(50.0), rsv.ewm(com=2, adjust=False).mean().ewm(com=2, adjust=False).mean().fillna(50.0)
    sub = df.tail(120)
    lo, hi = float(sub["low"].min()), float(sub["high"].max())
    edges = np.linspace(lo, hi, 25) if hi > lo else np.linspace(lo - 1, hi + 1, 25)
    idx = np.clip(np.digitize(((sub["high"] + sub["low"] + sub["close"]) / 3.0).to_numpy(), edges) - 1, 0, 23)
    best = int(np.argmax(np.bincount(idx, weights=sub["volume"].to_numpy(), minlength=24)))
    poc = round(float((edges[best] + edges[best + 1]) / 2.0), 2)
    df["POC"] = poc

    vp = np.where(df["vol_display"] > df["VOL_MA5"] * 1.3, 12.0, np.where(df["vol_display"] > df["VOL_MA5"], 6.0, 0.0))
    ap = np.where(df["ADX"] >= 25, 12.0, np.where(df["ADX"] >= 20, 7.0, 0.0))
    df["LONG_SCORE"] = (np.where(df["close"] > df["VWAP"], 14, 0) + np.where(df["ST_DIR"] == 1, 14, 0) + np.where((df["close"] > df["EMA20"]) & (df["EMA20"] > df["EMA50"]), 14, np.where(df["close"] > df["EMA20"], 7, 0)) + np.where((df["MACD_DIF"] > df["MACD_DEA"]) & (df["MACD_HIST"] > 0), 12, np.where(df["MACD_DIF"] > df["MACD_DEA"], 6, 0)) + vp + ap + np.where((df["RSI"] >= 50) & (df["RSI"] < rsi_sell), 8, 0) + np.where(df["K"] > df["D"], 4, 0) + np.where((df["close"] > df["KR"]) & (df["KR_SLOPE"] > 0), 6, 0) + np.where(df["close"] >= poc, 4, 0)).astype(int)
    df["SHORT_SCORE"] = (np.where(df["close"] < df["VWAP"], 14, 0) + np.where(df["ST_DIR"] == -1, 14, 0) + np.where((df["close"] < df["EMA20"]) & (df["EMA20"] < df["EMA50"]), 14, np.where(df["close"] < df["EMA20"], 7, 0)) + np.where((df["MACD_DIF"] < df["MACD_DEA"]) & (df["MACD_HIST"] < 0), 12, np.where(df["MACD_DIF"] < df["MACD_DEA"], 6, 0)) + vp + ap + np.where((df["RSI"] <= 50) & (df["RSI"] > rsi_buy), 8, 0) + np.where(df["K"] < df["D"], 4, 0) + np.where((df["close"] < df["KR"]) & (df["KR_SLOPE"] < 0), 6, 0) + np.where(df["close"] <= poc, 4, 0)).astype(int)
    to_l = lambda s: np.select([s >= 80, s >= 66, s >= 52, s >= 38], [5, 4, 3, 2], default=1)
    df["BUY_LVL"], df["SELL_LVL"] = to_l(df["LONG_SCORE"]), to_l(df["SHORT_SCORE"])
    rb = (df["BUY_LVL"] >= min_lvl) & (df["close"] > df["open"]) & (df["LONG_SCORE"] > df["SHORT_SCORE"])
    rs = (df["SELL_LVL"] >= min_lvl) & (df["close"] < df["open"]) & (df["SHORT_SCORE"] > df["LONG_SCORE"])
    sb, ss, li, lt = np.zeros(len(df), dtype=bool), np.zeros(len(df), dtype=bool), -99, ""
    for i in range(len(df)):
        if i - li < 4: continue
        if rb.iloc[i] and lt != "B": sb[i], li, lt = True, i, "B"
        elif rs.iloc[i] and lt != "S": ss[i], li, lt = True, i, "S"
    df["STAR_BUY"], df["STAR_SELL"] = sb, ss
    return df

def detect_zones(pdf, side="做多", rr=2.5):
    lat = pdf.iloc[-1]
    c, atr, poc, vwap = lat["close"], (lat["ATR14"] if pd.notna(lat["ATR14"]) and lat["ATR14"] > 0 else lat["close"]*0.012), float(lat.get("POC", lat["close"])), lat["VWAP"]
    rt, sb = float(pdf.tail(50)["high"].max()), float(pdf.tail(25)["low"].min())
    if "做多" in side:
        ent = round(float(pdf.tail(5)["high"].max()) + atr*0.15, 2) if c >= vwap else round(max(vwap, poc), 2)
        stp = round(max(ent - atr*1.8, sb*0.992), 2)
        tgt = round(max(ent + max(ent - stp, atr)*rr, rt), 2)
    else:
        ent = round(float(pdf.tail(5)["low"].min()) - atr*0.15, 2) if c <= vwap else round(min(vwap, poc), 2)
        stp = round(min(ent + atr*1.8, rt*1.008), 2)
        tgt = round(min(ent - max(stp - ent, atr)*rr, sb), 2)
    return {"res_top": round(rt, 2), "res_bottom": round(max(rt - atr*0.8, c*1.002), 2), "sup_top": round(min(sb + atr*0.8, c*0.998), 2), "sup_bottom": round(sb, 2), "pred_entry": ent, "pred_stop": stp, "pred_target": tgt, "poc": round(poc, 2)}

def scan_realtime_swing_signals(syms, tf="15m", min_lvl=3):
    rows = []
    for s in syms:
        raw, mkt, tk = fetch_history_raw(s, tf, period="5d")
        if len(raw) < 20: continue
        df = compute_indicators(raw, mkt, tf, min_lvl=min_lvl)
        lat = df.iloc[-1]
        bl, sl = int(lat["BUY_LVL"]), int(lat["SELL_LVL"])
        if bl >= min_lvl and lat["LONG_SCORE"] > lat["SHORT_SCORE"]:
            act, sc, z = f"🟡 買進 {bl}級", int(lat["LONG_SCORE"]), detect_zones(df.tail(60), "做多")
        elif sl >= min_lvl and lat["SHORT_SCORE"] > lat["LONG_SCORE"]:
            act, sc, z = f"⚪ 賣空 {sl}級", int(lat["SHORT_SCORE"]), detect_zones(df.tail(60), "賣空")
        else: continue
        rows.append({"訊號": act, "代號": tk, "市場": "🇹🇼台股" if mkt=="TW" else "🇺🇸美股", "報價": round(float(lat["close"]), 2), "ST趨勢": "多頭" if lat["ST_DIR"]==1 else "空頭", "POC成本": z["poc"], "總分": f"{sc}分", "操作價": z["pred_entry"], "停利": z["pred_target"], "停損": z["pred_stop"], "時間": lat["date"]})
    return pd.DataFrame(rows)

def run_backtest_single(sym, d_str, side, strat, lots, us_usd, disc, m_fee, min_sc, min_adx, be_pct, tp_pct, atr_tr, d_filt, g_hr, max_t):
    is_l, is_pb = ("做多" in side), ("回踩" in strat)
    stag = "🟡做多" if is_l else "⚪賣空"
    tdt = datetime.strptime(d_str, "%Y-%m-%d")
    df_all, mkt, tk = fetch_history_raw(sym, "5m", (tdt - timedelta(days=7)).strftime("%Y-%m-%d"), (tdt + timedelta(days=3)).strftime("%Y-%m-%d"))
    mlbl = "🇹🇼台" if mkt == "TW" else "🇺🇸美"
    if df_all.empty: return {"代號": tk, "市場": mlbl, "方向": stag, "資金": "-", "級數": "-", "交易次數": 0, "淨損益金額": 0, "報酬(%)": 0.0, "出場原因": "❌無資料", "進出明細": "-"}
    df_all = compute_indicators(df_all, mkt, "5m")
    if mkt == "TW":
        prv, day = df_all[df_all["date"] < d_str], df_all[df_all["date"].str.startswith(d_str)].reset_index(drop=True)
    else:
        st_t, ed_t = tdt + timedelta(hours=20), tdt + timedelta(days=1, hours=6)
        prv, day = df_all[df_all["dt"] < st_t], df_all[(df_all["dt"] >= st_t) & (df_all["dt"] <= ed_t)].reset_index(drop=True)
    if len(day) < 6: return {"代號": tk, "市場": mlbl, "方向": stag, "資金": "-", "級數": "-", "交易次數": 0, "淨損益金額": 0, "報酬(%)": 0.0, "出場原因": "💤休市", "進出明細": "-"}
    if d_filt and len(prv) >= 20:
        dc, dma = float(prv["close"].iloc[-1]), float(prv["close"].tail(250).mean())
        if (is_l and dc < dma*0.992) or (not is_l and dc > dma*1.008):
            return {"代號": tk, "市場": mlbl, "方向": stag, "資金": "-", "級數": "-", "交易次數": 0, "淨損益金額": 0, "報酬(%)": 0.0, "出場原因": "🛡️日線逆勢擋下", "進出明細": "-"}
    dop = float(day.iloc[0]["open"])
    lt = max(1, int(lots)) if mkt == "TW" else max(1, int(us_usd // dop))
    sh = lt * 1000 if mkt == "TW" else lt
    tp = (day["high"] + day["low"] + day["close"]) / 3.0
    day["ivwap"] = ((tp * day["volume"]).cumsum() / day["volume"].cumsum().replace(0, np.nan)).ffill()
    day["vma3"] = day["volume"].rolling(3).mean().shift(1)
    oh, ol = float(day.iloc[:3]["high"].max()), float(day.iloc[:3]["low"].min())
    inp, ep, et, einf, sp, extp, bea, trds = False, 0.0, "", "", 0.0, 0.0, False, []
    for i in range(3, len(day)):
        r = day.iloc[i]
        ts, p, op, hp, lp, v = r["date"][-5:], float(r["close"]), float(r["open"]), float(r["high"]), float(r["low"]), float(r["volume"])
        vm3 = float(r["vma3"]) if pd.notna(r["vma3"]) else v
        vwap, atr = float(r["ivwap"]), (float(r["ATR14"]) if pd.notna(r["ATR14"]) and r["ATR14"] > 0 else p*0.01)
        in_w = (("09:15" <= ts <= "11:30") if g_hr else ("09:15" <= ts <= "13:15")) if mkt == "TW" else ((3 <= i <= 26) if g_hr else (3 <= i < len(day)-3))
        eod = (i >= len(day)-2) or (mkt == "TW" and ts >= "13:25")
        if not inp and in_w and len(trds) < max_t:
            if is_l and r["ST_DIR"] == 1 and r["EMA20"] >= r["EMA50"] and p > vwap and p > op and int(r["LONG_SCORE"]) >= min_sc and r["ADX"] >= min_adx:
                if (lp <= max(vwap, r["EMA20"])*1.003 and p > max(vwap, r["EMA20"])) if is_pb else (p > oh and v >= vm3*1.3):
                    inp, ep, et, einf, extp, bea, sp = True, p, ts, f"{int(r['BUY_LVL'])}級({int(r['LONG_SCORE'])})", p, False, round(max(min(vwap, r["EMA20"])*0.994, p - atr*1.5, p*0.986), 2)
            elif not is_l and r["ST_DIR"] == -1 and r["EMA20"] <= r["EMA50"] and p < vwap and p < op and int(r["SHORT_SCORE"]) >= min_sc and r["ADX"] >= min_adx:
                if (hp >= min(vwap, r["EMA20"])*0.997 and p < min(vwap, r["EMA20"])) if is_pb else (p < ol and v >= vm3*1.3):
                    inp, ep, et, einf, extp, bea, sp = True, p, ts, f"{int(r['SELL_LVL'])}級({int(r['SHORT_SCORE'])})", p, False, round(min(max(vwap, r["EMA20"])*1.006, p + atr*1.5, p*1.014), 2)
        elif inp:
            exp, exr = None, ""
            if is_l:
                tgt = round(ep * (1 + tp_pct/100.0), 2)
                if lp <= sp: exp, exr = sp, ("🛡️鎖利保本" if bea else "🛑停損")
                elif hp >= tgt: exp, exr = tgt, f"🎯停利+{tp_pct}%"
                elif eod: exp, exr = p, "⏰尾盤平倉"
                else:
                    extp = max(extp, hp); g = (extp - ep)/ep*100
                    if not bea and g >= be_pct: bea, sp = True, max(sp, round(ep*1.0035, 2))
                    if atr_tr and g >= 1.5: sp = max(sp, round(extp - atr, 2))
            else:
                tgt = round(ep * (1 - tp_pct/100.0), 2)
                if hp >= sp: exp, exr = sp, ("🛡️空單保本" if bea else "🛑空單停損")
                elif lp <= tgt: exp, exr = tgt, f"🎯空停利+{tp_pct}%"
                elif eod: exp, exr = p, "⏰尾盤回補"
                else:
                    extp = min(extp, lp); g = (ep - extp)/ep*100
                    if not bea and g >= be_pct: bea, sp = True, min(sp, round(ep*0.9965, 2))
                    if atr_tr and g >= 1.5: sp = min(sp, round(extp + atr, 2))
            if exp is not None:
                if mkt == "TW":
                    ba, sa = (ep if is_l else exp)*sh, (exp if is_l else ep)*sh
                    pnl = (sa - ba) - max(math.floor(ba*0.001425*disc), m_fee) - max(math.floor(sa*0.001425*disc), m_fee) - math.floor(sa*0.0015)
                    cost = ep*sh
                else:
                    pnl = ((exp - ep) if is_l else (ep - exp))*sh*32.5; cost = ep*sh*32.5
                trds.append({"in": f"{et}@{round(ep,2)}", "out": f"{ts}@{round(exp,2)}", "r": exr, "pnl": int(round(pnl)), "pct": round(pnl/cost*100, 2)})
                inp = False
    return {"代號": tk, "市場": mlbl, "方向": stag, "資金": f"{int(round(dop*1000)):,}" if mkt=="TW" else f"{int(round(dop*32.5)):,}", "級數": einf if trds else "-", "交易次數": len(trds), "淨損益金額": int(round(sum(t["pnl"] for t in trds))), "報酬(%)": round(sum(t["pct"] for t in trds), 2), "出場原因": trds[-1]["r"] if trds else f"⚪未觸發(評分<{min_sc})", "進出明細": " ｜ ".join([f"{t['in']}->{t['out']}" for t in trds]) if trds else "-"}
