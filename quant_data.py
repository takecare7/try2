import re, requests, urllib3, time, pandas as pd, numpy as np, yfinance as yf, streamlit as st
from datetime import datetime, timedelta

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

TWSE_HOST = "https://www" + ".twse.com.tw"
TWSE_OPEN = "https://openapi" + ".twse.com.tw"
TWSE_MIS = "https://mis" + ".twse.com.tw"
TPEX_HOST = "https://www" + ".tpex.org.tw"

TW_CN_FALLBACK = {
    "台積電": "2330.TW", "鴻海": "2317.TW", "聯發科": "2454.TW", "廣達": "2382.TW",
    "欣興": "3037.TW", "景碩": "3189.TW", "南電": "8046.TW", "緯創": "3231.TW",
    "長榮": "2603.TW", "陽明": "2609.TW", "萬海": "2615.TW", "富邦金": "2881.TW",
    "國泰金": "2882.TW", "中信金": "2891.TW", "奇鋐": "3017.TW", "雙鴻": "3324.TW",
    "聯電": "2303.TW", "日月光投控": "3711.TW", "技嘉": "2376.TW", "微星": "2377.TW",
    "華碩": "2357.TW", "仁寶": "2324.TW", "英業達": "2356.TW", "緯穎": "6669.TW",
    "世芯-KY": "3661.TW", "創意": "3443.TW", "智原": "3035.TW", "聯詠": "3034.TW",
    "瑞昱": "2379.TW", "群創": "3481.TW", "友達": "2409.TW", "中鋼": "2002.TW",
    "華城": "1519.TW", "中興電": "1513.TW", "士電": "1503.TW", "東元": "1504.TW",
    "創見": "2451.TW", "文曄": "3036.TW", "神基": "3005.TW", "群光": "2385.TW",
    "元太": "8069.TWO", "世界": "5347.TWO", "環球晶": "6488.TWO", "群聯": "8299.TWO",
    "元大台灣50": "0050.TW", "元大高股息": "0056.TW", "國泰永續高息": "00878.TW",
    "群益台灣精選高息": "00919.TW", "復華台灣科技優息": "00929.TW"
}

US_CN_ALIAS = {
    "輝達": "NVDA", "英偉達": "NVDA", "蘋果": "AAPL", "特斯拉": "TSLA",
    "微軟": "MSFT", "谷歌": "GOOGL", "亞馬遜": "AMZN", "臉書": "META",
    "超微": "AMD", "博通": "AVGO", "台積電ADR": "TSM", "美光": "MU", "費半": "SOXX"
}

TWSE_INDUSTRY_MAP = {
    "01": "水泥工業", "02": "食品工業", "03": "塑膠工業", "04": "紡織纖維", "05": "電機機械",
    "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙工業", "10": "鋼鐵工業", "11": "橡膠工業",
    "12": "汽車工業", "13": "電子工業", "14": "建材營造", "15": "航運業", "16": "觀光餐旅",
    "17": "金融保險", "18": "貿易百貨", "20": "其他業", "21": "化學工業", "22": "生技醫療業",
    "23": "油電燃氣業", "24": "半導體業", "25": "電腦及週邊設備業", "26": "光電業",
    "27": "通信網路業", "28": "電子零組件業", "29": "電子通路業", "30": "資訊服務業",
    "31": "其他電子業", "35": "綠能環保", "36": "數位雲端", "37": "運動休閒", "38": "居家生活"
}

@st.cache_data(ttl=21600, show_spinner=False)
def _load_tw_market_directory():
    headers = {"User-Agent": "Mozilla/5.0"}
    directory = {f"{s.split('.')[0]} {n}": s for n, s in TW_CN_FALLBACK.items()}
    try:
        for row in requests.get(TWSE_OPEN + "/v1/exchangeReport/STOCK_DAY_ALL", headers=headers, timeout=8, verify=False).json():
            c, n = str(row.get("Code", "")).strip(), str(row.get("Name", "")).strip()
            if c and n: directory[f"{c} {n}"] = f"{c}.TW"
    except Exception: pass
    try:
        for row in requests.get(TPEX_HOST + "/openapi/v1/tpex_mainboard_daily_close_quotes", headers=headers, timeout=8, verify=False).json():
            c, n = str(row.get("SecuritiesCompanyCode", "")).strip(), str(row.get("CompanyName", "")).strip()
            if c and n: directory[f"{c} {n}"] = f"{c}.TWO"
    except Exception: pass
    return directory

@st.cache_data(ttl=43200, show_spinner=False)
def _get_twse_industry_lookup():
    lookup = {}
    for ep in ["/v1/opendata/t187ap03_L", "/v1/opendata/t187ap03_O"]:
        try:
            for row in requests.get(TWSE_OPEN + ep, headers={"User-Agent": "Mozilla/5.0"}, timeout=10, verify=False).json():
                c, ic = str(row.get("公司代號", "")).strip(), str(row.get("產業別", "")).strip().zfill(2)
                if c and ic in TWSE_INDUSTRY_MAP: lookup[c] = TWSE_INDUSTRY_MAP[ic]
        except Exception: pass
    return lookup

def resolve_free_query(user_input):
    q = str(user_input).strip()
    if not q: return "3037 欣興", "3037.TW"
    if q in TW_CN_FALLBACK: return f"{TW_CN_FALLBACK[q].split('.')[0]} {q}", TW_CN_FALLBACK[q]
    if q in US_CN_ALIAS: return f"{US_CN_ALIAS[q]} {q}", US_CN_ALIAS[q]
    directory = _load_tw_market_directory()
    if q in directory: return q, directory[q]
    matches = [k for k in directory if q.upper() in k.upper()]
    if matches:
        matches.sort(key=lambda x: (x.split(" ", 1)[-1] != q, x.split(" ", 1)[0] != q.upper(), len(x)))
        return matches[0], directory[matches[0]]
    tok = q.split()[0].upper()
    if tok.endswith(".TW") or tok.endswith(".TWO"): return tok, tok
    if tok.isdigit() and (len(tok) == 4 or (tok.startswith("00") and 4 <= len(tok) <= 6)): return f"{tok} 台股", f"{tok}.TW"
    if tok.isalpha() and 1 <= len(tok) <= 6: return f"{tok} (美股)", tok
    return q, tok

def get_recent_trade_dates(days=10):
    d, res = datetime.utcnow() + timedelta(hours=8), []
    while len(res) < days:
        if d.weekday() < 5: res.append(d.strftime("%Y-%m-%d"))
        d -= timedelta(days=1)
    return res

@st.cache_data(ttl=600, show_spinner=False)
def _fetch_twse_mi_index_day(ymd):
    res = requests.get(TWSE_HOST + "/rwd/zh/afterTrading/MI_INDEX?date=" + ymd + "&type=ALLBUT0999&response=json", headers={"User-Agent": "Mozilla/5.0"}, timeout=10, verify=False).json()
    if res.get("stat") == "OK" and "tables" in res:
        for tbl in res["tables"]:
            if "證券代號" in tbl.get("fields", []) and "收盤價" in tbl.get("fields", []) and len(tbl.get("data", [])) > 100:
                return tbl["fields"], tbl["data"]
    return None, None

@st.cache_data(ttl=600, show_spinner=False)
def fetch_market_breadth_and_sectors(target_date_str=None):
    tw_now = datetime.utcnow() + timedelta(hours=8)
    target_date_str = target_date_str or tw_now.strftime("%Y-%m-%d")
    up_cnt = limit_up_cnt = dn_cnt = limit_dn_cnt = flat_cnt = 0
    stock_chg_map, actual_date = {}, target_date_str
    base_dt = datetime.strptime(target_date_str, "%Y-%m-%d")
    for offset in range(6):
        chk = base_dt - timedelta(days=offset)
        if chk.weekday() >= 5: continue
        try:
            f_idx, rows = _fetch_twse_mi_index_day(chk.strftime("%Y%m%d"))
            if f_idx and rows:
                actual_date = chk.strftime("%Y-%m-%d")
                ic, ip, idir, idf = f_idx.index("證券代號"), f_idx.index("收盤價"), f_idx.index("漲跌(+/-)"), f_idx.index("漲跌價差")
                for r in rows:
                    code = str(r[ic]).strip()
                    if not (len(code) == 4 and code.isdigit()): continue
                    try:
                        cp, dv = float(str(r[ip]).replace(",", "")), float(str(r[idf]).replace(",", ""))
                        clean_dir = re.sub(r"<[^>]+>", "", str(r[idir])).strip()
                        chg = -dv if "-" in clean_dir else (dv if "+" in clean_dir else 0.0)
                        if cp - chg <= 0 or cp <= 0: continue
                        pct = chg / (cp - chg) * 100.0
                        stock_chg_map[code] = pct
                        if chg > 0: up_cnt += 1; limit_up_cnt += int(pct >= 9.8)
                        elif chg < 0: dn_cnt += 1; limit_dn_cnt += int(pct <= -9.8)
                        else: flat_cnt += 1
                    except Exception: continue
                break
        except Exception: continue
    if up_cnt + dn_cnt > 0:
        adt = datetime.strptime(actual_date, "%Y-%m-%d")
        roc = f"{adt.year - 1911}/{adt.strftime('%m/%d')}"
        try:
            res2 = requests.get(TPEX_HOST + "/web/stock/aftertrading/otc_quotes_no1430/stk_wn1430_result.php?l=zh-tw&d=" + roc + "&se=EW&o=json", headers={"User-Agent": "Mozilla/5.0"}, timeout=10, verify=False).json()
            otc_rows = res2.get("aaData") or (res2["tables"][0].get("data", []) if res2.get("tables") else [])
            for r in otc_rows:
                code = str(r[0]).strip()
                if not (len(code) == 4 and code.isdigit()): continue
                try:
                    cp = float(str(r[2]).replace(",", ""))
                    cs = str(r[3]).replace(",", "").replace("+", "").strip()
                    chg = float(cs) if cs not in ["", "---", "除權", "除息", "除權息"] else 0.0
                    if cp - chg <= 0 or cp <= 0: continue
                    pct = chg / (cp - chg) * 100.0
                    stock_chg_map[code] = pct
                    if chg > 0: up_cnt += 1; limit_up_cnt += int(pct >= 9.8)
                    elif chg < 0: dn_cnt += 1; limit_dn_cnt += int(pct <= -9.8)
                    else: flat_cnt += 1
                except Exception: continue
        except Exception: pass
    ind_map, sec_stats = _get_twse_industry_lookup(), {}
    for code, pct in stock_chg_map.items():
        if code in ind_map: sec_stats.setdefault(ind_map[code], []).append(pct)
    up_s, dn_s = [], []
    for sn, pcts in sec_stats.items():
        if len(pcts) < 2: continue
        avg = round(float(np.mean(pcts)), 2)
        item = {"產業別": sn, "平均漲跌幅%": avg, "上漲/下跌家數": f"{sum(x>0 for x in pcts)}漲 / {sum(x<0 for x in pcts)}跌", "成分股數": len(pcts)}
        (up_s if avg >= 0 else dn_s).append(item)
    up_s.sort(key=lambda x: x["平均漲跌幅%"], reverse=True); dn_s.sort(key=lambda x: x["平均漲跌幅%"])
    return {"data_date": actual_date, "up_cnt": up_cnt, "limit_up_cnt": limit_up_cnt, "dn_cnt": dn_cnt, "limit_dn_cnt": limit_dn_cnt, "flat_cnt": flat_cnt, "up_sectors": pd.DataFrame(up_s), "dn_sectors": pd.DataFrame(dn_s)}

@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_twse_history_fallback(yf_symbol, months=6):
    if not yf_symbol.endswith(".TW"): return pd.DataFrame()
    code, tw_now, rows = yf_symbol.split(".")[0], datetime.utcnow() + timedelta(hours=8), []
    for off in range(months - 1, -1, -1):
        y, m = tw_now.year, tw_now.month - off
        while m <= 0: m += 12; y -= 1
        try:
            res = requests.get(TWSE_HOST + f"/rwd/zh/afterTrading/STOCK_DAY?date={y}{str(m).zfill(2)}01&stockNo={code}&response=json", headers={"User-Agent": "Mozilla/5.0"}, timeout=8, verify=False).json()
            for r in res.get("data", []):
                rp = str(r[0]).split("/")
                if len(rp) == 3 and float(str(r[6]).replace(",", "")) > 0:
                    rows.append({"Date": pd.Timestamp(f"{int(rp[0])+1911}-{rp[1].zfill(2)}-{rp[2].zfill(2)}", tz="Asia/Taipei"), "Open": float(str(r[3]).replace(",", "")), "High": float(str(r[4]).replace(",", "")), "Low": float(str(r[5]).replace(",", "")), "Close": float(str(r[6]).replace(",", "")), "Volume": float(str(r[1]).replace(",", ""))})
        except Exception: continue
    return pd.DataFrame(rows).drop_duplicates("Date").set_index("Date").sort_index() if rows else pd.DataFrame()

def fetch_twse_latest_bar_fallback(yf_symbol):
    if not (yf_symbol.endswith(".TW") or yf_symbol.endswith(".TWO")): return None
    code, tw_now = yf_symbol.split(".")[0], datetime.utcnow() + timedelta(hours=8)
    if 8 <= tw_now.hour <= 14 and tw_now.weekday() < 5:
        try:
            ex = f"{'tse' if yf_symbol.endswith('.TW') else 'otc'}_{code}.tw"
            res = requests.get(TWSE_MIS + f"/stock/api/getStockInfo.jsp?ex_ch={ex}&json=1&delay=0&_={int(time.time()*1000)}", headers={"User-Agent": "Mozilla/5.0"}, timeout=4, verify=False).json()
            info = res.get("msgArray", [{}])[0]
            z = info.get("z", "-")
            if z in ["-", ""] and info.get("b"): z = str(info["b"]).split("_")[0]
            if z not in ["-", ""] and len(info.get("d", "")) == 8:
                p, yp = float(z), float(info.get("y") or z)
                return {"open": float(info.get("o") or p), "high": max(float(info.get("h") or p), p), "low": min(float(info.get("l") or p), p), "close": p, "prev_close": yp, "limit_up": float(info.get("u") or round(yp*1.1, 2)), "volume": float(info.get("v") or 0)*1000, "date": info["d"], "time": info.get("t", "13:30:00"), "source": "MIS即時"}
        except Exception: pass
    if yf_symbol.endswith(".TW"):
        for off in range(6):
            chk = tw_now - timedelta(days=off)
            if chk.weekday() >= 5: continue
            try:
                f_idx, rows = _fetch_twse_mi_index_day(chk.strftime("%Y%m%d"))
                if f_idx and rows:
                    ic, iv, io, ih, il, icl, idir, idf = f_idx.index("證券代號"), f_idx.index("成交股數"), f_idx.index("開盤價"), f_idx.index("最高價"), f_idx.index("最低價"), f_idx.index("收盤價"), f_idx.index("漲跌(+/-)"), f_idx.index("漲跌價差")
                    for r in rows:
                        if str(r[ic]).strip() == code:
                            cp, dv = float(str(r[icl]).replace(",", "")), float(str(r[idf]).replace(",", ""))
                            c_dir = re.sub(r"<[^>]+>", "", str(r[idir])).strip()
                            chg = -dv if "-" in c_dir else (dv if "+" in c_dir else 0.0)
                            if cp > 0:
                                return {"open": float(str(r[io]).replace(",", "")), "high": float(str(r[ih]).replace(",", "")), "low": float(str(r[il]).replace(",", "")), "close": cp, "prev_close": cp-chg, "limit_up": round((cp-chg)*1.1, 2), "volume": float(str(r[iv]).replace(",", "")), "date": chk.strftime("%Y%m%d"), "time": "13:30:00", "source": "TWSE官方收盤"}
            except Exception: continue
    return None

@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_twse_pe_yield(code):
    try:
        for r in requests.get(TWSE_OPEN + "/v1/exchangeReport/BWIBBU_ALL", headers={"User-Agent": "Mozilla/5.0"}, timeout=6, verify=False).json():
            if str(r.get("Code", "")).strip() == code:
                pe, pb = str(r.get("PEratio", "")).strip(), str(r.get("PBratio", "")).strip()
                return (float(pe) if pe not in ["", "-", "N/A"] else None), (float(pb) if pb not in ["", "-", "N/A"] else None)
    except Exception: pass
    return None, None

def calc_epanechnikov_kernel(series, bandwidth=14):
    bw = max(2, int(bandwidth))
    w = np.array([max(0.0, 0.75 * (1.0 - ((i**2)/(bw**2))**2)) for i in range(bw)])
    vals, n = series.values, len(series)
    res = np.array([sum((vals[idx-i] if idx-i >= 0 else vals[0]) * w[i] for i in range(bw)) / max(w.sum(), 1.0) for idx in range(n)])
    out = pd.Series(res, index=series.index)
    return out, (out > out.shift(1))

def calc_supertrend_multi(df, periods=10, multiplier=3.0):
    hl2 = (df['High'] + df['Low']) / 2.0
    tr = pd.concat([df['High']-df['Low'], (df['High']-df['Close'].shift(1)).abs(), (df['Low']-df['Close'].shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0/periods, adjust=False).mean()
    up, dn, close, n = (hl2 - multiplier*atr).values.copy(), (hl2 + multiplier*atr).values.copy(), df['Close'].values, len(df)
    trend = np.ones(n, dtype=int)
    for i in range(1, n):
        up[i] = max(up[i], up[i-1]) if close[i-1] > up[i-1] else up[i]
        dn[i] = min(dn[i], dn[i-1]) if close[i-1] < dn[i-1] else dn[i]
        trend[i] = 1 if (trend[i-1] == -1 and close[i] > dn[i-1]) else (-1 if (trend[i-1] == 1 and close[i] < up[i-1]) else trend[i-1])
    return np.where(trend == 1, up, np.nan), np.where(trend == -1, dn, np.nan), trend

def calc_sqzmom_lb(df, length=20, lengthKC=20, multKC=1.5):
    src = df['Close']
    basis, dev = src.rolling(length, min_periods=5).mean(), multKC * src.rolling(length, min_periods=5).std(ddof=0)
    ma = src.rolling(lengthKC, min_periods=5).mean()
    tr = pd.concat([df['High']-df['Low'], (df['High']-df['Close'].shift(1)).abs(), (df['Low']-df['Close'].shift(1)).abs()], axis=1).max(axis=1)
    rma = tr.rolling(lengthKC, min_periods=5).mean()
    sqzOn = ((basis - dev) > (ma - rma*multKC)) & ((basis + dev) < (ma + rma*multKC))
    sqzOff = ((basis - dev) < (ma - rma*multKC)) & ((basis + dev) > (ma + rma*multKC))
    delta = (src - ((df['High'].rolling(lengthKC, min_periods=5).max() + df['Low'].rolling(lengthKC, min_periods=5).min())/2.0 + ma)/2.0).fillna(0).values
    val, x = np.zeros(len(df)), np.arange(lengthKC)
    for i in range(lengthKC - 1, len(df)):
        y = delta[i-lengthKC+1:i+1]
        if not np.isnan(y).any():
            m, b = np.polyfit(x, y, 1); val[i] = m*(lengthKC-1) + b
    vs = pd.Series(val, index=df.index); pv = vs.shift(1).fillna(0)
    cols = ['#ef4444' if (v>0 and v>p) else ('#fca5a5' if v>0 else ('#16a34a' if v<p else '#86efac')) for v, p in zip(vs, pv)]
    dots = ['#0f172a' if on else ('#94a3b8' if off else '#3b82f6') for on, off in zip(sqzOn, sqzOff)]
    return vs, cols, dots, sqzOn

def calc_luxalgo_msb_ob(df, pivot_len=7, msb_z=0.5, max_obs=8):
    chg = df['Close'].diff()
    mz = ((chg - chg.rolling(50, min_periods=5).mean()) / chg.rolling(50, min_periods=5).std(ddof=0).replace(0, np.nan)).fillna(0).values
    vp = df['Volume'].rolling(100, min_periods=1).rank(pct=True).values * 100.0
    H, L, O, C, n = df['High'].values, df['Low'].values, df['Open'].values, df['Close'].values, len(df)
    lph = lpl = np.nan; lphi = lpli = -1; msbs, obs = [], []
    mb, ms = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for i in range(n):
        if i >= 2*pivot_len:
            ci = i - pivot_len
            if H[ci] == np.max(H[ci-pivot_len:ci+pivot_len+1]): lph, lphi = H[ci], ci
            if L[ci] == np.min(L[ci-pivot_len:ci+pivot_len+1]): lpl, lpli = L[ci], ci
        ib = (not np.isnan(lph)) and (C[i] > lph) and (C[i-1] <= lph) and (mz[i] > msb_z)
        is_ = (not np.isnan(lpl)) and (C[i] < lpl) and (C[i-1] >= lpl) and (mz[i] < -msb_z)
        if ib or is_:
            if ib: mb[i] = True
            else: ms[i] = True
            msbs.append({"idx": i, "start_idx": max(0, lphi if ib else lpli), "is_bull": ib, "level": lph if ib else lpl})
            oi = next((i-k for k in range(1, min(11, i+1)) if (ib and C[i-k]<O[i-k]) or (is_ and C[i-k]>O[i-k])), i)
            obs.append({"start": oi, "end": n-1, "top": H[oi], "bot": L[oi], "poc": (H[oi]+L[oi])/2.0, "is_bull": ib, "score": min(100.0, abs(mz[i])*20+vp[i]*0.5), "mit": False})
            if ib: lph = np.nan
            else: lpl = np.nan
        for ob in obs:
            if not ob["mit"] and ((ob["is_bull"] and L[i] < ob["bot"]) or ((not ob["is_bull"]) and H[i] > ob["top"])):
                ob["mit"], ob["end"] = True, i
    return msbs, obs[-max_obs:], mb, ms

def detect_false_breakout_reversal(df):
    if len(df) < 12: return "區間內", 0, 0.0
    c, l, h = df['Close'].values, df['Low'].values, df['High'].values
    p10l, p10h = float(np.min(l[-11:-2])), float(np.max(h[-11:-2]))
    if float(np.min(l[-3:])) < p10l and float(c[-1]) > p10l: return f"破底翻 {p10l:.2f}", 2, p10l
    if float(np.max(h[-3:])) > p10h and float(c[-1]) < p10h: return f"破頂翻 {p10h:.2f}", -2, p10h
    if float(c[-1]) > p10h and c[-2] <= p10h: return f"突破 {p10h:.2f}", 2, p10h
    return "區間內", 0, 0.0

def fetch_popco_v2_model(yf_symbol, period="6mo", interval="1d"):
    try:
        vp = "5d" if interval == "5m" else ("1mo" if interval in ["15m", "30m", "60m"] else period)
        df = pd.DataFrame()
        try: df = yf.Ticker(yf_symbol).history(period=vp, interval=interval)
        except Exception: pass
        if df is None or df.empty:
            try: df = yf.download(yf_symbol, period=vp, interval=interval, progress=False)
            except Exception: pass
        if df is not None and not df.empty:
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=['Open', 'High', 'Low', 'Close']).copy()
            if 'Volume' not in df.columns: df['Volume'] = 0.0
        if (df is None or len(df) < 15) and yf_symbol.endswith(".TW"):
            df = _fetch_twse_history_fallback(yf_symbol, months=6)
        if df is None or len(df) < 10: return None, None
        if df.index.tz is not None: df.index = df.index.tz_convert('Asia/Taipei')

        rt = fetch_twse_latest_bar_fallback(yf_symbol)
        is_rt, src_lbl = False, ""
        if rt and len(rt["date"]) == 8:
            rt_dt = pd.Timestamp(f"{rt['date'][:4]}-{rt['date'][4:6]}-{rt['date'][6:]} {rt['time']}", tz="Asia/Taipei")
            src_lbl = rt.get("source", "官方同步")
            if interval in ["1d", "1wk"]:
                if df.index[-1].strftime("%Y%m%d") == rt["date"]:
                    df.iloc[-1, [df.columns.get_loc(c) for c in ['Open','High','Low','Close']]] = [rt["open"], max(float(df['High'].iloc[-1]), rt["high"]), min(float(df['Low'].iloc[-1]), rt["low"]), rt["close"]]
                    if rt["volume"] > 0: df.iloc[-1, df.columns.get_loc('Volume')] = rt["volume"]
                    is_rt = True
                elif rt["date"] > df.index[-1].strftime("%Y%m%d"):
                    df = pd.concat([df, pd.DataFrame({'Open':[rt["open"]],'High':[rt["high"]],'Low':[rt["low"]],'Close':[rt["close"]],'Volume':[rt["volume"]]}, index=[rt_dt.normalize()])])
                    is_rt = True

        df['Bar_Label'] = df.index.strftime("%m/%d %H:%M") if interval in ["5m", "15m", "30m", "60m"] else df.index.strftime("%Y-%m-%d")
        df['Kernel_MA'], df['Kernel_Bull'] = calc_epanechnikov_kernel(df['Close'])
        df['ST10_Up'], df['ST10_Dn'], df['ST10_Trend'] = calc_supertrend_multi(df, 10)
        df['ST50_Up'], df['ST50_Dn'], df['ST50_Trend'] = calc_supertrend_multi(df, 50)
        df['ST100_Up'], df['ST100_Dn'], df['ST100_Trend'] = calc_supertrend_multi(df, 100)
        df['SQZ_Val'], df['SQZ_Color'], df['SQZ_DotColor'], df['SQZ_On'] = calc_sqzmom_lb(df)
        msbs, obs, mb, ms = calc_luxalgo_msb_ob(df)
        rev_tag, rev_bias, _ = detect_false_breakout_reversal(df)

        n, dlvl, ma5, vma5 = len(df), np.zeros(len(df), dtype=int), df['Close'].rolling(5, min_periods=1).mean().values, df['Volume'].rolling(5, min_periods=1).mean().bfill()
        regime = "趨勢延伸期"
        for i in range(n):
            v1 = 1 if df['ST10_Trend'].iloc[i] == 1 else -1
            v2 = 1 if (df['ST50_Trend'].iloc[i]==1 and df['ST100_Trend'].iloc[i]==1) else (-1 if (df['ST50_Trend'].iloc[i]==-1 and df['ST100_Trend'].iloc[i]==-1) else 0)
            v3 = 1 if (df['Kernel_Bull'].iloc[i] and df['Close'].iloc[i]>=df['Kernel_MA'].iloc[i]) else (-1 if (not df['Kernel_Bull'].iloc[i] and df['Close'].iloc[i]<df['Kernel_MA'].iloc[i]) else 0)
            v4 = 1 if mb[i] else (-1 if ms[i] else (1 if df['Close'].iloc[i] > ma5[i] else -1))
            v5 = 1 if (df['SQZ_Val'].iloc[i] > (df['SQZ_Val'].iloc[i-1] if i>0 else 0)) else -1
            net = v1 + v2 + v3 + v4 + v5 + (rev_bias if i == n-1 else 0)
            if i == n-1 and v2 == -1 and df['Close'].iloc[i] > ma5[i] and df['Close'].iloc[i] > df['Open'].iloc[i]:
                regime, net = "結構反轉期 (低基期轉強)", max(net, 3)
            dlvl[i] = max(1, min(5, net)) if net >= 0 else -max(1, min(5, abs(net)))
        df['Diamond_Lvl'] = dlvl
        df['Plot_Diamond'] = [dlvl[i] if (i>0 and ((dlvl[i]>0)!=(dlvl[i-1]>0) or abs(dlvl[i])==5 or i==n-1)) else 0 for i in range(n)]

        last, prev_c = df.iloc[-1], float(df['Close'].iloc[-2])
        close, chg_pct = float(last['Close']), ((float(last['Close']) - prev_c)/prev_c)*100
        cur_dlvl, vol_ratio = int(last['Diamond_Lvl']), float(last['Volume'])/max(float(vma5.iloc[-1]), 1.0)
        abs_lvl, side = abs(cur_dlvl), ("BULL" if cur_dlvl > 0 else "BEAR")

        inst_df, code = fetch_institutional_data(), yf_symbol.split(".")[0]
        net_inst = int(inst_df.loc[inst_df['證券代號']==code, '法人合計張數'].iloc[0]) if (not inst_df.empty and code in inst_df['證券代號'].values) else 0
        pe, pb = _fetch_twse_pe_yield(code) if (yf_symbol.endswith(".TW") or yf_symbol.endswith(".TWO")) else (None, None)
        pe_status = f"P/E {pe:.1f} ({'估值合理' if pe < 22 else '成長估值'})" if (pe and pe > 0) else f"轉機估值 (P/B {pb or '合理'})"

        scores = {"趨勢結構": int(np.clip(78+abs_lvl*4 if side=="BULL" else 42-abs_lvl*4, 15, 98)), "短線動能": int(np.clip(70+chg_pct*3.5 if side=="BULL" else 45+chg_pct*3.5, 15, 98)), "量能熱度": int(np.clip(55+vol_ratio*20, 25, 98)), "法人籌碼": int(np.clip(62+(net_inst/800.0)*10, 25, 96)), "基本估值": 78 if (pe and pe < 22) else (68 if side=="BULL" else 48), "波動穩定": 75}
        u_tot = round(sum(scores.values())/6.0, 1)
        st_cnt = sum(1 for x in [last['ST10_Trend'], last['ST50_Trend'], last['ST100_Trend']] if x == 1)
        st_txt, kr_txt = f"{st_cnt}多{3-st_cnt}空", f"{'向上' if last['Kernel_Bull'] else '向下'} ({last['Kernel_MA']:.2f})"
        b_obs, s_obs = [o for o in obs if o['is_bull'] and not o['mit']], [o for o in obs if not o['is_bull'] and not o['mit']]
        ob_txt = f"支撐 {b_obs[-1]['bot']:.1f}~{b_obs[-1]['top']:.1f}" if b_obs else (f"壓力 {s_obs[-1]['bot']:.1f}~{s_obs[-1]['top']:.1f}" if s_obs else "無未回補OB")
        sqz_txt = f"{'擠壓⚫' if last['SQZ_On'] else '釋放⚪'} ({last['SQZ_Val']:+.2f})"
        title = f"POPCO V2 綜合判定 ｜ {('♦️' if side=='BULL' else '❇️')*abs_lvl}{'▫️'*(5-abs_lvl)} {'偏多強勢' if side=='BULL' else '偏空弱勢'} Lv.{abs_lvl}（綜合 {u_tot} 分｜{regime}）"

        atr = float((df['High']-df['Low']).rolling(14, min_periods=1).mean().iloc[-1])
        lup = rt["limit_up"] if rt else round(prev_c*1.1, 2)
        warns = []
        if side == "BULL":
            ez, tp, sl = f"{round(close-0.3*atr,2)} ~ {round(close,2)}", round(close+2.2*atr,2), round(float(last['ST10_Up']) if not np.isnan(last['ST10_Up']) else close-1.2*atr,2)
            if tp >= lup or close >= lup*0.99: warns.append(f"🔴 風控熔斷：停利價 {tp} 接近漲停 {lup}，不建議追高")
        else:
            ez, tp, sl = f"{round(close,2)} ~ {round(close+0.3*atr,2)}", round(close-2.2*atr,2), round(float(last['ST10_Dn']) if not np.isnan(last['ST10_Dn']) else close+1.2*atr,2)
            if close > float(last['Open']) and chg_pct > 2.0: warns.append(f"🔴 風控熔斷：現價已越過開盤 {last['Open']:.2f} 且強勢上漲，切勿逆勢放空")

        mlist = [
            {"評估維度": "1. 雙態結構 & 轉折型態", "多空訊號": f"🔴 {rev_tag}" if rev_bias>0 else ("🔴 站上5MA" if close>ma5[-1] else "🟡 整理"), "關鍵數據與解讀": f"{regime}｜均量 {vol_ratio:.2f}x"},
            {"評估維度": "2. Supertrend 三週期", "多空訊號": st_txt, "關鍵數據與解讀": f"短線參考：{last['ST10_Up'] if last['ST10_Trend']==1 else last['ST10_Dn']:.2f}"},
            {"評估維度": "3. Epanechnikov 核回歸", "多空訊號": "🔴 站穩核線" if (last['Kernel_Bull'] and close>=last['Kernel_MA']) else "🟢 核線壓制", "關鍵數據與解讀": f"核均價：{last['Kernel_MA']:.2f}"},
            {"評估維度": "4. LuxAlgo 機構訂單塊", "多空訊號": "🔴 買盤支撐" if b_obs else ("🟢 賣壓壓制" if s_obs else "🟡 中性"), "關鍵數據與解讀": ob_txt},
            {"評估維度": "5. LazyBear 擠壓動能", "多空訊號": "🔴 動能增強" if last['SQZ_Val']>=df['SQZ_Val'].iloc[-2] else "🟢 動能減弱", "關鍵數據與解讀": sqz_txt},
            {"評估維度": "6. 法人籌碼 & 估值", "多空訊號": "🔴 籌碼/估值偏多" if (net_inst>0 or side=="BULL") else "🟢 偏空", "關鍵數據與解讀": f"法人 {net_inst:+d}張｜{pe_status}"}
        ]
        return df, {"msbs":msbs, "obs":obs, "model_list":mlist, "is_realtime":is_rt, "sync_source":src_lbl, "latest_date":df['Bar_Label'].iloc[-1], "rev_tag":rev_tag, "vol_ratio":round(vol_ratio,2), "safety_warnings":warns, "unified_scores":scores, "unified_total":u_tot, "pe_status":pe_status, "summary_cards":{"st":st_txt,"kernel":kr_txt,"ob":ob_txt,"sqz":sqz_txt}, "popco":{"level":abs_lvl,"raw_lvl":cur_dlvl,"side":side,"strength_title":title,"entry":ez,"tp":tp,"sl":sl}}
    except Exception: return None, None

fetch_popco_v1_model = fetch_popco_v2_model

@st.cache_data(ttl=900, show_spinner=False)
def fetch_institutional_data():
    tw_now = datetime.utcnow() + timedelta(hours=8)
    for d in range(10):
        td = (tw_now - timedelta(days=d)).strftime("%Y%m%d")
        try:
            res = requests.get(TWSE_HOST + f"/rwd/zh/fund/T86?date={td}&selectType=ALLBUT0999&response=json", headers={"User-Agent": "Mozilla/5.0"}, timeout=10, verify=False).json()
            if res.get("stat") == "OK" and res.get("data"):
                df = pd.DataFrame(res["data"], columns=res["fields"])
                df['證券代號'], df['證券名稱'] = df['證券代號'].str.strip(), df['證券名稱'].str.strip()
                fc = [c for c in df.columns if '外陸資買賣超股數' in c][0]
                tc = [c for c in df.columns if '投信買賣超股數' in c][0]
                df['外資張數'] = (pd.to_numeric(df[fc].str.replace(',', ''), errors='coerce').fillna(0)/1000).round(0)
                df['投信張數'] = (pd.to_numeric(df[tc].str.replace(',', ''), errors='coerce').fillna(0)/1000).round(0)
                df['法人合計張數'] = (df['外資張數'] + df['投信張數']).round(0)
                df['資料日期'] = f"{td[:4]}-{td[4:6]}-{td[6:]}"
                return df[['證券代號', '證券名稱', '外資張數', '投信張數', '法人合計張數', '資料日期']]
        except Exception: continue
    return pd.DataFrame()
