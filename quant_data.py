import warnings, urllib3, requests
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta, timezone

warnings.filterwarnings("ignore")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

TW_TZ = timezone(timedelta(hours=8))
H_TWSE = "https://twse.com.tw"
H_OPEN = "https://twse.com.tw"
H_TPEX = "https://tpex.org.tw"
REQ_TIMEOUT = 5.0

US_CN_ALIAS = {
    "輝達": "NVDA", "蘋果": "AAPL", "特斯拉": "TSLA", "微軟": "MSFT",
    "谷歌": "GOOGL", "亞馬遜": "AMZN", "臉書": "META", "超微": "AMD",
    "博通": "AVGO", "台積電ADR": "TSM", "美光": "MU", "標普500": "SPY",
    "納斯達克": "QQQ", "費半": "SOXX", "禮來": "LLY"
}

SECTOR_MAP = {
    "01": "水泥工業", "02": "食品工業", "03": "塑膠工業", "04": "紡織纖維",
    "05": "電機機械", "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙工業",
    "10": "鋼鐵工業", "11": "橡膠工業", "12": "汽車工業", "13": "電子工業",
    "14": "建材營造", "15": "航運業", "16": "觀光餐旅", "17": "金融保險",
    "18": "貿易百貨", "20": "其他業", "21": "化學工業", "22": "生技醫療",
    "23": "油電燃氣", "24": "半導體業", "25": "電腦及週邊", "26": "光電業",
    "27": "通信網路", "28": "電子零組件", "29": "電子通路", "30": "資訊服務",
    "31": "其他電子", "32": "文化創意", "33": "農業科技", "34": "電子商務",
    "35": "綠能環保", "36": "數位雲端", "37": "運動休閒", "38": "居家生活"
}

TW_HOLIDAYS = {
    "01-01", "02-28", "04-04", "04-05", "05-01", "10-10",
    "2026-02-12", "2026-02-13", "2026-02-16", "2026-02-17", "2026-02-18",
    "2026-02-19", "2026-02-20", "2026-04-03", "2026-04-06", "2026-06-19",
    "2026-09-25", "2026-10-09", "2027-01-01"
}

def is_tw_trading_day(dt_obj):
    if dt_obj.weekday() >= 5:
        return False
    return dt_obj.strftime("%m-%d") not in TW_HOLIDAYS and dt_obj.strftime("%Y-%m-%d") not in TW_HOLIDAYS

def get_recent_trade_dates(n=10):
    now = datetime.now(TW_TZ)
    cur = now - timedelta(days=1 if now.hour < 9 else 0)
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
    for lbl, sym in _load_tw_market_directory().items():
        if sym == tk or lbl.startswith(f"{cid} "):
            return lbl
    return next((f"{v} {k}" for k, v in US_CN_ALIAS.items() if v == tk.upper()), cid)

@st.cache_data(ttl=86400, show_spinner=False)
def _load_tw_market_directory():
    h = {"User-Agent": "Mozilla/5.0"}
    d = {
        "2330 台積電": "2330.TW", "2317 鴻海": "2317.TW", "2454 聯發科": "2454.TW",
        "3037 欣興": "3037.TW", "3008 大立光": "3008.TW", "3231 緯創": "3231.TW",
        "2471 資通": "2471.TW", "6690 安碁資訊": "6690.TWO", "1795 美時": "1795.TW",
        "6446 藥華藥": "6446.TW", "2308 台達電": "2308.TW", "2881 富邦金": "2881.TW",
        "2603 長榮": "2603.TW", "0050 元大台灣50": "0050.TW"
    }
    def _fetch(url, suf, ck, nk):
        m = {}
        try:
            for r in requests.get(url, headers=h, timeout=REQ_TIMEOUT, verify=False).json():
                c, n = str(r.get(ck, "")).strip(), str(r.get(nk, "")).strip()
                if c and n:
                    m[f"{c} {n}"] = f"{c}.{suf}"
        except Exception:
            pass
        return m

    with ThreadPoolExecutor(max_workers=2) as ex:
        d.update(ex.submit(_fetch, f"{H_OPEN}/exchangeReport/STOCK_DAY_ALL", "TW", "Code", "Name").result())
        d.update(ex.submit(_fetch, f"{H_TPEX}/openapi/v1/tpex_mainboard_quotes", "TWO", "SecuritiesCompanyCode", "CompanyName").result())
    return d

@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_tw_sector_map():
    code_sec, h = {}, {"User-Agent": "Mozilla/5.0"}
    def _get(url, ck, sk, dft):
        m = {}
        try:
            for it in requests.get(url, headers=h, timeout=REQ_TIMEOUT, verify=False).json():
                c = str(it.get(ck) or it.get("公司代號", "")).strip()
                sc = str(it.get(sk) or it.get("產業別", "")).strip().zfill(2)
                if c:
                    m[c] = SECTOR_MAP.get(sc, dft)
        except Exception:
            pass
        return m

    with ThreadPoolExecutor(max_workers=2) as ex:
        code_sec.update(ex.submit(_get, f"{H_OPEN}/opendata/t187ap03_L", "公司代號", "產業別", "其他電子/傳產").result())
        code_sec.update(ex.submit(_get, f"{H_TPEX}/openapi/v1/mopsfin_t187ap03_O", "SecuritiesCompanyCode", "SecuritiesIndustryCode", "上櫃電子/生技").result())
    if code_sec:
        st.session_state["backup_sector_map"] = code_sec
    return code_sec or st.session_state.get("backup_sector_map", {})

def resolve_free_query(user_input, force_market=None):
    q = str(user_input).strip()
    if not q:
        return ("NVDA 輝達", "NVDA") if force_market == "US" else ("2330 台積電", "2330.TW")
    if q in US_CN_ALIAS:
        return f"{US_CN_ALIAS[q]} {q}", US_CN_ALIAS[q]
    if force_market != "US":
        d = _load_tw_market_directory()
        if q in d:
            return q, d[q]
        m = [k for k in d if q.upper() in k.upper()]
        if m:
            ex = [x for x in m if x.split(" ", 1)[-1] == q or x.split(" ", 1)[0] == q.upper()]
            pk = ex[0] if ex else sorted(m, key=lambda x: (not x.startswith(q), len(x)))[0]
            return pk, d[pk]
    tok = q.split()[0].upper()
    if tok.isdigit() and 4 <= len(tok) <= 6:
        return f"{tok} 台股", f"{tok}.TW"
    if tok.replace("-", "").isalpha() and 1 <= len(tok) <= 6:
        return f"{tok} (美股/ETF)", tok
    return q, tok

def _parse_float(val):
    s = str(val).replace(",", "").replace("+", "").replace("X", "").replace("＊", "").strip()
    try:
        return 0.0 if s in ("", "--", "---", "None", "nan", "NaN") else float(s)
    except Exception:
        return 0.0

def _sanitize_ohlcv_df(df):
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c not in df.columns:
            return pd.DataFrame()
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df = df[df["Close"] > 0]
    df["Volume"] = df["Volume"].fillna(0.0)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Taipei").tz_localize(None)
    return df[~df.index.duplicated(keep="last")].sort_index()

@st.cache_data(ttl=1800, show_spinner=False)
def _cached_download_history_daily(cand, period="6mo", start_d=None, end_d=None):
    if start_d and end_d:
        raw = yf.download(cand, start=start_d, end=end_d, interval="1d", progress=False)
    else:
        raw = yf.download(cand, period=period, interval="1d", progress=False)
    return _sanitize_ohlcv_df(raw)

@st.cache_data(ttl=30, show_spinner=False)
def _cached_download_intraday(cand, period="5d", interval="15m"):
    return _sanitize_ohlcv_df(yf.download(cand, period=period, interval=interval, progress=False))

def _patch_latest_day_from_intraday(daily_df, cand):
    try:
        intra = _cached_download_intraday(cand, "5d", "15m")
        if intra is None or intra.empty:
            return daily_df, False
        intra = intra.copy()
        intra["day_dt"] = pd.to_datetime(intra.index.strftime("%Y-%m-%d"))
        agg = intra.groupby("day_dt").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        if agg.empty:
            return daily_df, False
        comb = daily_df.copy() if (daily_df is not None and not daily_df.empty) else pd.DataFrame()
        if not comb.empty:
            comb.index = pd.to_datetime(comb.index.strftime("%Y-%m-%d"))
        patched = False
        for d_idx, row in agg.iterrows():
            if row["Close"] > 0 and (comb.empty or d_idx >= comb.index.max()):
                comb.loc[d_idx, ["Open", "High", "Low", "Close", "Volume"]] = [
                    float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"]), float(row["Volume"])
                ]
                patched = True
        return _sanitize_ohlcv_df(comb), patched
    except Exception:
        return daily_df, False

@st.cache_data(ttl=180, show_spinner=False)
def _fetch_tw_latest_snapshot(target_date_str=""):
    h = {"User-Agent": "Mozilla/5.0"}
    snap = {}
    use_dt = target_date_str or get_recent_trade_dates(1)[0]

    def _get_twse():
        m = {}
        try:
            for it in requests.get(f"{H_OPEN}/exchangeReport/STOCK_DAY_ALL", headers=h, timeout=REQ_TIMEOUT, verify=False).json():
                c = str(it.get("Code", "")).strip()
                rd = str(it.get("Date", "")).strip()
                cl = _parse_float(it.get("ClosingPrice"))
                dt_s = f"{int(rd[:3])+1911}-{rd[3:5]}-{rd[5:7]}" if (len(rd) == 7 and rd.isdigit()) else use_dt
                if c and cl > 0:
                    m[c] = {
                        "dt": dt_s, "Name": str(it.get("Name", "")).strip(),
                        "Open": _parse_float(it.get("OpeningPrice")) or cl,
                        "High": _parse_float(it.get("HighestPrice")) or cl,
                        "Low": _parse_float(it.get("LowestPrice")) or cl,
                        "Close": cl, "Volume": _parse_float(it.get("TradeVolume")),
                        "is_otc": False, "chg": _parse_float(it.get("Change"))
                    }
        except Exception:
            pass
        return m

    def _get_tpex():
        m = {}
        try:
            for it in requests.get(f"{H_TPEX}/openapi/v1/tpex_mainboard_quotes", headers=h, timeout=REQ_TIMEOUT, verify=False).json():
                c = str(it.get("SecuritiesCompanyCode", "")).strip()
                rd = str(it.get("Date", "")).strip()
                cl = _parse_float(it.get("Close"))
                dt_s = f"{int(rd[:3])+1911}-{rd[3:5]}-{rd[5:7]}" if (len(rd) == 7 and rd.isdigit()) else use_dt
                if c and cl > 0:
                    m[c] = {
                        "dt": dt_s, "Name": str(it.get("CompanyName", "")).strip(),
                        "Open": _parse_float(it.get("Open")) or cl,
                        "High": _parse_float(it.get("High")) or cl,
                        "Low": _parse_float(it.get("Low")) or cl,
                        "Close": cl, "Volume": _parse_float(it.get("TradingShares")),
                        "is_otc": True, "chg": _parse_float(it.get("Change"))
                    }
        except Exception:
            pass
        return m

    with ThreadPoolExecutor(max_workers=2) as ex:
        snap.update(ex.submit(_get_twse).result())
        snap.update(ex.submit(_get_tpex).result())
    if snap:
        st.session_state["backup_tw_snap"] = snap
    return snap or st.session_state.get("backup_tw_snap", {})

def _merge_tw_daily(yf_df, cid, cand, is_otc=False):
    src = ["Yahoo Finance"]
    comb, patched = _patch_latest_day_from_intraday(yf_df, cand)
    if patched:
        src.append("盤中即時聚合")
    snap = _fetch_tw_latest_snapshot().get(cid)
    if snap and snap.get("Close", 0) > 0:
        sdt = pd.to_datetime(snap["dt"])
        if comb.empty or sdt >= comb.index.max():
            comb.loc[sdt, ["Open", "High", "Low", "Close", "Volume"]] = [
                float(snap["Open"]), float(snap["High"]), float(snap["Low"]), float(snap["Close"]), float(snap["Volume"])
            ]
            src.append("官方快照補齊")
    return _sanitize_ohlcv_df(comb), " + ".join(dict.fromkeys(src))

def fetch_history_raw(symbol, interval="1d", start_d=None, end_d=None, period="6mo"):
    _, rtk = resolve_free_query(symbol)
    tk = rtk or str(symbol).strip().upper()
    is_tw = tk.endswith((".TW", ".TWO")) or tk.isdigit()
    cid = tk.replace(".TW", "").replace(".TWO", "")
    cands = [tk] if (tk.endswith((".TW", ".TWO")) or not is_tw) else [f"{cid}.TW", f"{cid}.TWO"]

    for cand in cands:
        try:
            if interval == "1d":
                s_use = (pd.to_datetime(start_d) - timedelta(days=30)).strftime("%Y-%m-%d") if start_d else None
                e_use = (pd.to_datetime(end_d) + timedelta(days=1)).strftime("%Y-%m-%d") if end_d else None
                df = _cached_download_history_daily(cand, "6mo" if period in ["5d", "1mo"] else period, s_use, e_use)
                if is_tw:
                    df, _ = _merge_tw_daily(df, cid, cand, cand.endswith(".TWO"))
                else:
                    df, _ = _patch_latest_day_from_intraday(df, cand)
            else:
                df = _cached_download_intraday(cand, period, interval)
            if df is not None and len(df) >= 3:
                df = df.reset_index()
                df["dt"] = pd.to_datetime(df[df.columns[0]])
                df["date"] = df["dt"].dt.strftime("%Y-%m-%d" if interval in ["1d", "1wk"] else "%Y-%m-%d %H:%M")
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    df[col.lower()] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                cols = ["dt", "date", "open", "high", "low", "close", "volume", "Open", "High", "Low", "Close", "Volume"]
                return df[cols], ("TW" if is_tw else "US"), cand
        except Exception:
            pass
    return pd.DataFrame(), ("TW" if is_tw else "US"), tk

def fetch_twse_all_liquid(max_price=9999.0, top_n=80):
    snap = _fetch_tw_latest_snapshot()
    d = _load_tw_market_directory()
    rows = []
    for c, v in snap.items():
        if len(c) <= 6 and 5.0 <= v["Close"] <= max_price and v["Volume"] > 500000:
            sym = d.get(next((k for k in d if k.startswith(f"{c} ")), ""), f"{c}.TW")
            rows.append((v["Volume"], sym))
    rows.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in rows[:top_n]] or ["2330.TW", "2317.TW", "2454.TW", "3231.TW", "3037.TW", "3008.TW", "0050.TW"]
@st.cache_data(ttl=7200, show_spinner=False)
def _fetch_tw_valuation_table():
    h = {"User-Agent": "Mozilla/5.0"}
    val_map = {}

    def _get(url, ck, pk, dk, pbk):
        m = {}
        try:
            for it in requests.get(url, headers=h, timeout=REQ_TIMEOUT, verify=False).json():
                c = str(it.get(ck, "")).strip()
                if c:
                    m[c] = {"pe": _parse_float(it.get(pk)), "dy": _parse_float(it.get(dk)), "pb": _parse_float(it.get(pbk))}
        except Exception:
            pass
        return m

    with ThreadPoolExecutor(max_workers=2) as ex:
        val_map.update(ex.submit(_get, f"{H_OPEN}/exchangeReport/BWIBBU_ALL", "Code", "PEratio", "DividendYield", "PBratio").result())
        val_map.update(ex.submit(_get, f"{H_TPEX}/openapi/v1/tpex_mainboard_peratio_analysis", "SecuritiesCompanyCode", "PriceEarningRatio", "YieldRatio", "PriceBookRatio").result())
    if val_map:
        st.session_state["backup_val_tbl"] = val_map
    return val_map or st.session_state.get("backup_val_tbl", {})

@st.cache_data(ttl=7200, show_spinner=False)
def fetch_fundamental_davis_metrics(cid, is_tw=True, close_price=0.0, yf_ticker=""):
    info = {
        "pe": 0.0, "dy": 0.0, "pb": 0.0, "eps_ttm": 0.0,
        "rev_yoy": 0.0, "earn_growth": 0.0, "fair_price": 0.0,
        "fair_gap_pct": 0.0, "fair_tag": "估值校準中",
        "davis_score": 60, "davis_tag": "估值中性"
    }
    if is_tw:
        v = _fetch_tw_valuation_table().get(cid)
        if v:
            info.update({"pe": v["pe"], "dy": v["dy"], "pb": v["pb"]})
            if v["pe"] > 0 and close_price > 0:
                info["eps_ttm"] = round(close_price / v["pe"], 2)

    fwd_eps, target_mean = 0.0, 0.0
    tk_q = yf_ticker if yf_ticker else (f"{cid}.TW" if is_tw else cid)
    try:
        full_i = yf.Ticker(tk_q).info
        if (not full_i or not full_i.get("regularMarketPrice")) and is_tw and tk_q.endswith(".TW"):
            full_i = yf.Ticker(f"{cid}.TWO").info
        if full_i:
            cur_ok = (not is_tw) or (str(full_i.get("financialCurrency") or full_i.get("currency") or "TWD").upper() == "TWD")
            if info["pe"] <= 0:
                info["pe"] = float(full_i.get("trailingPE") or full_i.get("forwardPE") or 0.0)
            if info["eps_ttm"] <= 0 and cur_ok:
                raw_eps = float(full_i.get("trailingEps") or 0.0)
                if not is_tw or close_price <= 0 or (raw_eps * 80 >= close_price):
                    info["eps_ttm"] = raw_eps
            if cur_ok:
                raw_fwd = float(full_i.get("forwardEps") or 0.0)
                if raw_fwd > 0 and (not is_tw or info["eps_ttm"] <= 0 or raw_fwd >= info["eps_ttm"] * 0.7):
                    fwd_eps = raw_fwd
            raw_tm = float(full_i.get("targetMeanPrice") or 0.0)
            if raw_tm > 0 and (not is_tw or close_price <= 0 or raw_tm >= close_price * 0.45):
                target_mean = raw_tm
            if info["pb"] <= 0:
                info["pb"] = float(full_i.get("priceToBook") or 0.0)
            if info["dy"] <= 0 and full_i.get("dividendYield"):
                raw_dy = float(full_i["dividendYield"])
                info["dy"] = round(raw_dy * 100.0 if raw_dy < 1 else raw_dy, 2)
            info["rev_yoy"] = round(float(full_i.get("revenueGrowth") or 0.0) * 100.0, 1)
            info["earn_growth"] = round(float(full_i.get("earningsGrowth") or 0.0) * 100.0, 1)
    except Exception:
        pass

    if info["eps_ttm"] <= 0 and info["pe"] > 0 and close_price > 0:
        info["eps_ttm"] = round(close_price / info["pe"], 2)

    growth_rate = max(info["rev_yoy"], info["earn_growth"], 0.0) / 100.0
    eff_growth = max(growth_rate, 0.22 if info["pe"] >= 20.0 else 0.0)
    est_eps = fwd_eps if fwd_eps > info["eps_ttm"] else (info["eps_ttm"] * (1.0 + min(eff_growth, 0.45)))

    if eff_growth >= 0.22 or info["pe"] >= 20.0:
        target_pe = 25.0 if is_tw else 28.0
    elif eff_growth >= 0.12:
        target_pe = 20.0 if is_tw else 22.0
    else:
        target_pe = 15.0 if is_tw else 18.0

    pe_fair = (est_eps * target_pe) if est_eps > 0 else ((close_price / info["pb"] * 1.5) if (info["pb"] > 0 and close_price > 0) else 0.0)
    fair_p = (pe_fair * 0.65 + target_mean * 0.35) if (pe_fair > 0 and target_mean > 0) else (pe_fair if pe_fair > 0 else target_mean)

    if fair_p > 0 and close_price > 0:
        info["fair_price"] = round(fair_p, 2)
        gap = round((fair_p - close_price) / close_price * 100.0, 1)
        info["fair_gap_pct"] = gap
        if gap >= 8.0:
            info["fair_tag"] = f"低估 +{gap:.1f}%"
        elif gap >= -10.0:
            info["fair_tag"] = f"合理 ({gap:+.1f}%)"
        else:
            info["fair_tag"] = f"溢價 {abs(gap):.1f}%"

    score, tags, pe = 55, [], info["pe"]
    if 6.0 <= pe <= 18.0:
        score += 18
        tags.append(f"低PE({pe:.1f}x)")
    elif 18.0 < pe <= 28.0:
        score += 10
        tags.append(f"合理PE({pe:.1f}x)")
    elif pe > 45.0:
        score -= 10
        tags.append(f"高估值({pe:.1f}x)")

    if info["rev_yoy"] > 10.0 or info["earn_growth"] > 15.0:
        score += 15
        tags.append("獲利成長")
    elif info["rev_yoy"] > 0:
        score += 7

    if info["dy"] >= 4.0:
        score += 8
        tags.append(f"高殖息({info['dy']:.1f}%)")

    info["davis_score"] = int(np.clip(score, 25, 98))
    info["davis_tag"] = ("🔥 戴維斯雙擊 (" + "/".join(tags[:2]) + ")") if score >= 80 else ("｜".join(tags[:2]) if tags else "估值中性")
    return info

@st.cache_data(ttl=900, show_spinner=False)
def get_daily_high_prob_picks(is_tw=True, top_n=40):
    if not is_tw:
        return [
            {"code": "NVDA", "name": "輝達", "query": "NVDA 輝達", "sector": "AI晶片", "reason": "AI算力領頭羊｜動能強勢"},
            {"code": "AVGO", "name": "博通", "query": "AVGO 博通", "sector": "AI晶片", "reason": "客製化AI晶片｜均線多頭"},
            {"code": "LLY", "name": "禮來", "query": "LLY 禮來", "sector": "生技醫療", "reason": "生技防禦成長｜低波動走升"},
            {"code": "TSM", "name": "台積電ADR", "query": "TSM 台積電ADR", "sector": "半導體", "reason": "先進製程護城河｜基本面強"},
            {"code": "MSFT", "name": "微軟", "query": "MSFT 微軟", "sector": "雲端軟體", "reason": "雲端AI剛性需求｜機構長抱"}
        ][:top_n]

    snap = _fetch_tw_latest_snapshot()
    val_tbl = _fetch_tw_valuation_table()
    inst_df = fetch_institutional_data()
    code_sec = _fetch_tw_sector_map()
    inst_map = {str(r["證券代號"]).strip(): float(r.get("法人合計張數", 0.0)) for _, r in inst_df.iterrows()} if (inst_df is not None and not inst_df.empty) else {}

    cands = []
    for c, v in snap.items():
        if len(c) != 4 or not c.isdigit() or c.startswith("00"):
            continue
        cl, chg, vol = v["Close"], v.get("chg", 0.0), v.get("Volume", 0.0)
        if cl < 12.0 or vol < 1500000:
            continue
        prev = cl - chg
        pct = (chg / prev * 100.0) if prev > 0 else 0.0
        if not (1.5 <= pct <= 9.8):
            continue
        pe = val_tbl.get(c, {}).get("pe", 0.0)
        dy = val_tbl.get(c, {}).get("dy", 0.0)
        inst_net = inst_map.get(c, 0.0)
        sec = code_sec.get(c, "上櫃其他" if v.get("is_otc") else "上市其他")
        sc = pct * 4.5 + min(vol / 1000000.0, 15.0)
        reasons = [f"漲{pct:+.1f}%"]
        if inst_net > 300:
            sc += min(inst_net / 200.0, 20.0)
            reasons.append(f"法人+{int(inst_net)}張")
        if 6.0 <= pe <= 18.0:
            sc += 12.0
            reasons.append(f"低PE {pe:.1f}x")
        elif dy >= 4.0:
            sc += 8.0
            reasons.append(f"高息{dy:.1f}%")
        nm = v.get("Name") or c
        cands.append((sc, {"code": c, "name": nm, "query": f"{c} {nm}", "sector": sec, "reason": "｜".join(reasons[:2])}))

    cands.sort(key=lambda x: x[0], reverse=True)
    res = [x[1] for x in cands[:top_n]]
    if res:
        st.session_state["backup_tw_picks"] = res
        return res
    if st.session_state.get("backup_tw_picks"):
        return st.session_state["backup_tw_picks"][:top_n]

    return [
        {"code": "2330", "name": "台積電", "query": "2330 台積電", "sector": "半導體業", "reason": "權值核心｜多頭趨勢"},
        {"code": "2308", "name": "台達電", "query": "2308 台達電", "sector": "電子零組件", "reason": "AI電源｜低PE成長"},
        {"code": "1795", "name": "美時", "query": "1795 美時", "sector": "生技醫療", "reason": "生技防禦｜低PE護體"},
        {"code": "2881", "name": "富邦金", "query": "2881 富邦金", "sector": "金融保險", "reason": "金融龍頭｜PE約10.1x"},
        {"code": "3037", "name": "欣興", "query": "3037 欣興", "sector": "電子零組件", "reason": "載板轉強｜動能翻多"}
    ][:top_n]

@st.cache_data(ttl=300, show_spinner=False)
def _get_twii_daily_pct():
    try:
        idx_df = _cached_download_intraday("^TWII", "5d", "1d")
        if idx_df is not None and len(idx_df) >= 2:
            c0, c1 = float(idx_df["Close"].iloc[-2]), float(idx_df["Close"].iloc[-1])
            if c0 > 0:
                return (c1 - c0) / c0 * 100.0
    except Exception:
        pass
    return 0.0

def calc_epanechnikov_kernel(series, bandwidth=14):
    bw = max(2, int(bandwidth))
    w = np.array([max(0.0, 0.75 * (1.0 - ((i ** 2) / (bw ** 2)) ** 2)) for i in range(bw)])
    w /= w.sum() or 1.0
    vals = series.values
    out = pd.Series(
        [sum((vals[idx - i] if idx - i >= 0 else vals[0]) * w[i] for i in range(bw)) for idx in range(len(vals))],
        index=series.index
    )
    return out, (out > out.shift(1))

def calc_supertrend_multi(df, periods=10, multiplier=3.0):
    hl2 = (df["High"] + df["Low"]) / 2.0
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / periods, adjust=False).mean()
    up = np.array(hl2 - multiplier * atr, float)
    dn = np.array(hl2 + multiplier * atr, float)
    close = np.array(df["Close"], float)
    trend = np.ones(len(df), int)
    for i in range(1, len(df)):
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
    src = df["Close"]
    ma = src.rolling(lengthKC, min_periods=5).mean()
    basis = src.rolling(length, min_periods=5).mean()
    dev = multKC * src.rolling(length, min_periods=5).std(ddof=0)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    rangema = tr.rolling(lengthKC, min_periods=5).mean()
    sqzOn = ((basis - dev) > (ma - rangema * multKC)) & ((basis + dev) < (ma + rangema * multKC))
    sqzOff = ((basis - dev) < (ma - rangema * multKC)) & ((basis + dev) > (ma + rangema * multKC))
    mid = ((df["High"].rolling(lengthKC, min_periods=5).max() + df["Low"].rolling(lengthKC, min_periods=5).min()) / 2.0 + ma) / 2.0
    delta = (src - mid).fillna(0).values
    val = np.zeros(len(df))
    x = np.arange(lengthKC)
    for i in range(lengthKC - 1, len(df)):
        y = delta[i - lengthKC + 1 : i + 1]
        if not np.isnan(y).any():
            m, b = np.polyfit(x, y, 1)
            val[i] = m * (lengthKC - 1) + b
    vs = pd.Series(val, index=df.index)
    pvs = vs.shift(1).fillna(0)
    colors = [
        "#ef4444" if (v > 0 and v > pv) else ("#991b1b" if v > 0 else ("#22c55e" if v < pv else "#15803d"))
        for v, pv in zip(vs, pvs)
    ]
    dots = ["#0f172a" if on else ("#94a3b8" if off else "#3b82f6") for on, off in zip(sqzOn, sqzOff)]
    return vs, colors, dots, sqzOn
