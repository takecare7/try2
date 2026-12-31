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

H_TWSE = "".join(["https://www.", "twse", ".com.tw"])
H_OPEN = "".join(["https://openapi.", "twse", ".com.tw/v1"])
H_TPEX = "".join(["https://www.", "tpex", ".org.tw"])

US_CN_ALIAS = {
    "輝達": "NVDA", "蘋果": "AAPL", "特斯拉": "TSLA", "微軟": "MSFT", "谷歌": "GOOGL",
    "亞馬遜": "AMZN", "臉書": "META", "超微": "AMD", "博通": "AVGO", "台積電ADR": "TSM",
    "美光": "MU", "標普500": "SPY", "納斯達克": "QQQ", "費半": "SOXX"
}
SECTOR_MAP = {
    "01": "水泥工業", "02": "食品工業", "03": "塑膠工業", "04": "紡織纖維", "05": "電機機械", "06": "電器電纜",
    "08": "玻璃陶瓷", "09": "造紙工業", "10": "鋼鐵工業", "11": "橡膠工業", "12": "汽車工業", "13": "電子工業",
    "14": "建材營造", "15": "航運業", "16": "觀光餐旅", "17": "金融保險", "18": "貿易百貨", "20": "其他業",
    "21": "化學工業", "22": "生技醫療", "23": "油電燃氣", "24": "半導體業", "25": "電腦及週邊", "26": "光電業",
    "27": "通信網路", "28": "電子零組件", "29": "電子通路", "30": "資訊服務", "31": "其他電子", "32": "文化創意",
    "33": "農業科技", "34": "電子商務", "35": "綠能環保", "36": "數位雲端", "37": "運動休閒", "38": "居家生活"
}
TW_HOLIDAYS = {
    "01-01", "02-28", "04-04", "04-05", "05-01", "10-10",
    "2026-02-12", "2026-02-13", "2026-02-16", "2026-02-17", "2026-02-18",
    "2026-02-19", "2026-02-20", "2026-04-03", "2026-04-06", "2026-06-19",
    "2026-09-25", "2026-10-09", "2027-01-01"
}

def is_tw_trading_day(dt_obj):
    return dt_obj.weekday() < 5 and dt_obj.strftime("%m-%d") not in TW_HOLIDAYS and dt_obj.strftime("%Y-%m-%d") not in TW_HOLIDAYS

def get_recent_trade_dates(n=10):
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

def parse_float(val):
    s = str(val).replace(",", "").replace("+", "").replace("X", "").replace("＊", "").strip()
    if s in ("", "--", "---", "None", "nan", "NaN"):
        return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0

@st.cache_data(ttl=43200, show_spinner=False)
def load_tw_market_directory():
    h, d = {"User-Agent": "Mozilla/5.0"}, {}
    def _fetch_dir(url, suf, ck, nk):
        local_d = {}
        try:
            res = requests.get(url, headers=h, timeout=8, verify=False).json()
            if isinstance(res, list):
                for r in res:
                    c, n = str(r.get(ck, "")).strip(), str(r.get(nk, "")).strip()
                    if c and n:
                        local_d[f"{c} {n}"] = f"{c}.{suf}"
        except Exception:
            pass
        return local_d

    with ThreadPoolExecutor(max_workers=2) as ex:
        d.update(ex.submit(_fetch_dir, f"{H_OPEN}/exchangeReport/STOCK_DAY_ALL", "TW", "Code", "Name").result())
        d.update(ex.submit(_fetch_dir, f"{H_TPEX}/openapi/v1/tpex_mainboard_quotes", "TWO", "SecuritiesCompanyCode", "CompanyName").result())

    if not d:
        d.update({
            "2330 台積電": "2330.TW", "2317 鴻海": "2317.TW", "2454 聯發科": "2454.TW",
            "3037 欣興": "3037.TW", "3008 大立光": "3008.TW", "3231 緯創": "3231.TW",
            "2471 資通": "2471.TW", "6690 安碁資訊": "6690.TWO", "7765 中華資安": "7765.TW",
            "1795 美時": "1795.TW", "6446 藥華藥": "6446.TW", "0050 元大台灣50": "0050.TW"
        })
    return d

def format_sym_name(tk):
    cid = str(tk).replace(".TW", "").replace(".TWO", "").strip()
    for lbl, sym in load_tw_market_directory().items():
        if sym == tk or lbl.startswith(f"{cid} "):
            return lbl
    return next((f"{v} {k}" for k, v in US_CN_ALIAS.items() if v == tk.upper()), cid)

def resolve_free_query(user_input):
    q = str(user_input).strip()
    if not q:
        return "2471 資通", "2471.TW"
    if q in US_CN_ALIAS:
        return f"{US_CN_ALIAS[q]} {q}", US_CN_ALIAS[q]
    d = load_tw_market_directory()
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

def sanitize_ohlcv_df(df):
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
def cached_download_history_daily(cand, period="6mo", start_d=None, end_d=None):
    df = yf.download(cand, start=start_d, end=end_d, interval="1d", progress=False) if (start_d and end_d) else yf.download(cand, period=period, interval="1d", progress=False)
    return sanitize_ohlcv_df(df)

@st.cache_data(ttl=15, show_spinner=False)
def cached_download_intraday(cand, period="5d", interval="15m"):
    df = yf.download(cand, period=period, interval=interval, progress=False)
    return sanitize_ohlcv_df(df)

def patch_latest_day_from_intraday(daily_df, cand):
    try:
        intra = cached_download_intraday(cand, "5d", "5m")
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
                comb.loc[d_idx, ["Open", "High", "Low", "Close", "Volume"]] = [float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"]), float(row["Volume"])]
                patched = True
        return sanitize_ohlcv_df(comb), patched
    except Exception:
        return daily_df, False

@st.cache_data(ttl=30, show_spinner=False)
def fetch_tw_latest_snapshot(target_date_str=""):
    h, snap = {"User-Agent": "Mozilla/5.0"}, {}
    use_dt = target_date_str or get_recent_trade_dates(1)[0]
    ymd = use_dt.replace("-", "")

    def _get_twse_open():
        res_map = {}
        try:
            res = requests.get(f"{H_OPEN}/exchangeReport/STOCK_DAY_ALL", headers=h, timeout=8, verify=False).json()
            if isinstance(res, list):
                for it in res:
                    c = str(it.get("Code", "")).strip()
                    rd = str(it.get("Date", "")).strip()
                    dt_s = f"{int(rd[:3])+1911}-{rd[3:5]}-{rd[5:7]}" if (len(rd) == 7 and rd.isdigit()) else use_dt
                    cl = parse_float(it.get("ClosingPrice"))
                    if c and cl > 0:
                        res_map[c] = {"dt": dt_s, "Open": parse_float(it.get("OpeningPrice")) or cl, "High": parse_float(it.get("HighestPrice")) or cl, "Low": parse_float(it.get("LowestPrice")) or cl, "Close": cl, "Volume": parse_float(it.get("TradeVolume")), "is_otc": False, "chg": parse_float(it.get("Change"))}
        except Exception:
            pass
        return res_map

    def _get_tpex_open():
        res_map = {}
        try:
            res2 = requests.get(f"{H_TPEX}/openapi/v1/tpex_mainboard_quotes", headers=h, timeout=8, verify=False).json()
            if isinstance(res2, list):
                for it in res2:
                    c = str(it.get("SecuritiesCompanyCode", "")).strip()
                    rd = str(it.get("Date", "")).strip()
                    dt_s = f"{int(rd[:3])+1911}-{rd[3:5]}-{rd[5:7]}" if (len(rd) == 7 and rd.isdigit()) else use_dt
                    cl = parse_float(it.get("Close"))
                    if c and cl > 0:
                        res_map[c] = {"dt": dt_s, "Open": parse_float(it.get("Open")) or cl, "High": parse_float(it.get("High")) or cl, "Low": parse_float(it.get("Low")) or cl, "Close": cl, "Volume": parse_float(it.get("TradingShares")), "is_otc": True, "chg": parse_float(it.get("Change"))}
        except Exception:
            pass
        return res_map

    with ThreadPoolExecutor(max_workers=2) as ex:
        tw_res = ex.submit(_get_twse_open).result()
        otc_res = ex.submit(_get_tpex_open).result()
        snap.update(tw_res)
        snap.update(otc_res)

    if len(tw_res) < 900:
        try:
            r_mi = requests.get(f"{H_TWSE}/rwd/zh/afterTrading/MI_INDEX?date={ymd}&type=ALLBUT0999&response=json", headers=h, timeout=8, verify=False).json()
            for tbl in r_mi.get("tables", []):
                fields = tbl.get("fields", [])
                if "證券代號" in fields and "收盤價" in fields:
                    i_c, i_v, i_o, i_h, i_l, i_cl, i_dir, i_diff = fields.index("證券代號"), fields.index("成交股數"), fields.index("開盤價"), fields.index("最高價"), fields.index("最低價"), fields.index("收盤價"), fields.index("漲跌(+/-)"), fields.index("漲跌價差")
                    for row in tbl.get("data", []):
                        c = str(row[i_c]).strip()
                        cl = parse_float(row[i_cl])
                        if c and cl > 0 and c not in snap:
                            sign = -1.0 if "-" in str(row[i_dir]) else 1.0
                            snap[c] = {"dt": use_dt, "Open": parse_float(row[i_o]) or cl, "High": parse_float(row[i_h]) or cl, "Low": parse_float(row[i_l]) or cl, "Close": cl, "Volume": parse_float(row[i_v]), "is_otc": False, "chg": sign * parse_float(row[i_diff])}
        except Exception:
            pass

    if len(otc_res) < 700:
        try:
            dt_obj = pd.to_datetime(use_dt)
            roc_d = f"{dt_obj.year-1911}/{dt_obj.strftime('%m/%d')}"
            r_otc2 = requests.get(f"{H_TPEX}/web/stock/aftertrading/otc_quotes_no1430/stk_wn1430_result.php?l=zh-tw&o=json&d={roc_d}&se=EW", headers=h, timeout=8, verify=False).json()
            for row in (r_otc2.get("aaData") or r_otc2.get("tables", [{}])[0].get("data", [])):
                if len(row) >= 8:
                    c = str(row[0]).strip()
                    cl = parse_float(row[2])
                    if c and cl > 0 and c not in snap:
                        snap[c] = {"dt": use_dt, "Open": parse_float(row[4]) or cl, "High": parse_float(row[5]) or cl, "Low": parse_float(row[6]) or cl, "Close": cl, "Volume": parse_float(row[7]), "is_otc": True, "chg": parse_float(row[3])}
        except Exception:
            pass
    return snap

@st.cache_data(ttl=600, show_spinner=False)
def fetch_tw_official_daily(cid, is_otc=False, months=2):
    rows, now, h = [], datetime.now(TW_TZ), {"User-Agent": "Mozilla/5.0"}
    def _get_month(m):
        dt = now.replace(day=1) - timedelta(days=28 * m)
        url = f"{H_TPEX}/web/stock/aftertrading/daily_trading_info/st43_result.php?l=zh-tw&d={dt.year-1911}/{dt.strftime('%m')}&stkno={cid}&response=json" if is_otc else f"{H_TWSE}/rwd/zh/afterTrading/STOCK_DAY?date={dt.strftime('%Y%m01')}&stockNo={cid}&response=json"
        local_rows = []
        try:
            r = requests.get(url, headers=h, timeout=7, verify=False).json()
            data = (r.get("aaData") or r.get("tables", [{}])[0].get("data", [])) if is_otc else (r.get("data", []) if r.get("stat") == "OK" else [])
            for d in data:
                pts = str(d[0]).strip().replace("＊", "").split("/")
                vals = [str(d[i]).replace(",", "").strip() for i in (3, 4, 5, 6)]
                if len(pts) == 3 and "--" not in vals:
                    o, hi, lo, cl = map(float, vals)
                    if cl > 0:
                        local_rows.append({"dt": pd.to_datetime(f"{int(pts[0])+1911}-{pts[1].zfill(2)}-{pts[2].zfill(2)}"), "Open": o, "High": hi, "Low": lo, "Close": cl, "Volume": parse_float(d[1]) * (1000.0 if is_otc else 1.0)})
        except Exception:
            pass
        return local_rows

    with ThreadPoolExecutor(max_workers=months) as ex:
        for res_list in ex.map(_get_month, range(months)):
            rows.extend(res_list)
    return pd.DataFrame(rows).drop_duplicates("dt").sort_values("dt").set_index("dt") if rows else pd.DataFrame()

def merge_tw_daily(yf_df, cid, cand, is_otc=False):
    src = ["Yahoo Finance"]
    comb, patched = patch_latest_day_from_intraday(yf_df, cand)
    if patched:
        src.append("盤中即時聚合")
    need_off = comb.empty or (datetime.now(TW_TZ).date() - comb.index.max().date()).days >= 2
    if need_off:
        off = fetch_tw_official_daily(cid, is_otc, 2)
        if off.empty:
            off = fetch_tw_official_daily(cid, not is_otc, 2)
        if not off.empty:
            src.append("官方日線")
            comb = off.copy() if comb.empty else comb.combine_first(off)
            for idx in off.index:
                if idx >= comb.index.max():
                    comb.loc[idx] = off.loc[idx]
    snap = fetch_tw_latest_snapshot().get(cid)
    if snap and snap.get("Close", 0) > 0:
        sdt = pd.to_datetime(snap["dt"])
        if comb.empty or sdt >= comb.index.max():
            comb.loc[sdt, ["Open", "High", "Low", "Close", "Volume"]] = [float(snap["Open"]), float(snap["High"]), float(snap["Low"]), float(snap["Close"]), float(snap["Volume"])]
            src.append("官方快照補齊")
    return sanitize_ohlcv_df(comb), " + ".join(dict.fromkeys(src))

def fetch_history_raw(symbol, interval="1d", start_d=None, end_d=None, period="6mo"):
    _, rtk = resolve_free_query(symbol)
    tk = rtk or str(symbol).strip().upper()
    is_tw, cid = tk.endswith((".TW", ".TWO")) or tk.isdigit(), tk.replace(".TW", "").replace(".TWO", "")
    for cand in ([tk] if (tk.endswith((".TW", ".TWO")) or not is_tw) else [f"{cid}.TW", f"{cid}.TWO"]):
        try:
            if interval == "1d":
                df = cached_download_history_daily(cand, "6mo" if period in ["5d", "1mo"] else period, (pd.to_datetime(start_d) - timedelta(days=30)).strftime("%Y-%m-%d") if start_d else None, (pd.to_datetime(end_d) + timedelta(days=1)).strftime("%Y-%m-%d") if end_d else None)
                if is_tw:
                    df, _ = merge_tw_daily(df, cid, cand, cand.endswith(".TWO"))
                else:
                    df, _ = patch_latest_day_from_intraday(df, cand)
            else:
                df = cached_download_intraday(cand, period, interval)
            if df is not None and len(df) >= 3:
                df = df.reset_index()
                df["dt"] = pd.to_datetime(df[df.columns[0]])
                df["date"] = df["dt"].dt.strftime("%Y-%m-%d" if interval in ["1d", "1wk"] else "%Y-%m-%d %H:%M")
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    df[col.lower()] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                return df[["dt", "date", "open", "high", "low", "close", "volume", "Open", "High", "Low", "Close", "Volume"]], ("TW" if is_tw else "US"), cand
        except Exception:
            pass
    return pd.DataFrame(), ("TW" if is_tw else "US"), tk

def fetch_twse_all_liquid(max_price=9999.0, top_n=80):
    snap, d = fetch_tw_latest_snapshot(), load_tw_market_directory()
    rows = [(v["Volume"], d.get(next((k for k in d if k.startswith(f"{c} ")), ""), f"{c}.TW")) for c, v in snap.items() if len(c) <= 6 and 5.0 <= v["Close"] <= max_price and v["Volume"] > 500000]
    rows.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in rows[:top_n]] or ["2330.TW", "2317.TW", "2454.TW", "3231.TW", "3037.TW", "3008.TW", "0050.TW"]

@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_breadth_and_sectors(date_str):
    snap = fetch_tw_latest_snapshot(date_str)
    up_cnt = dn_cnt = flat_cnt = lu_cnt = ld_cnt = 0
    sec_stats, code_sec, actual_d = {}, {}, date_str
    h = {"User-Agent": "Mozilla/5.0"}

    def _get_twse_sec():
        m = {}
        try:
            res = requests.get(f"{H_OPEN}/opendata/t187ap03_L", headers=h, timeout=8, verify=False).json()
            if isinstance(res, list):
                for it in res:
                    c = str(it.get("公司代號", "")).strip()
                    sc = str(it.get("產業別", "")).strip().zfill(2)
                    if c:
                        m[c] = SECTOR_MAP.get(sc, "其他電子/傳產")
        except Exception:
            pass
        return m

    def _get_tpex_sec():
        m = {}
        try:
            res_otc = requests.get(f"{H_TPEX}/openapi/v1/mopsfin_t187ap03_O", headers=h, timeout=8, verify=False).json()
            if isinstance(res_otc, list):
                for it in res_otc:
                    c = str(it.get("SecuritiesCompanyCode") or it.get("公司代號", "")).strip()
                    sc = str(it.get("SecuritiesIndustryCode") or it.get("產業別", "")).strip().zfill(2)
                    if c:
                        m[c] = SECTOR_MAP.get(sc, "上櫃電子/生技")
        except Exception:
            pass
        return m

    with ThreadPoolExecutor(max_workers=2) as ex:
        code_sec.update(ex.submit(_get_twse_sec).result())
        code_sec.update(ex.submit(_get_tpex_sec).result())

    for c, v in snap.items():
        if len(c) != 4 or not c.isdigit() or c.startswith("00"):
            continue
        actual_d = v.get("dt", actual_d)
        cl = v["Close"]
        chg = v.get("chg", 0.0)
        prev = cl - chg
        pct = (chg / prev * 100.0) if prev > 0 else 0.0
        sec = code_sec.get(c, "上櫃其他" if v.get("is_otc") else "上市其他")
        sec_stats.setdefault(sec, {"up": 0, "dn": 0, "flat": 0, "pcts": []})["pcts"].append(pct)
        if chg > 0:
            up_cnt += 1
            sec_stats[sec]["up"] += 1
            if pct >= 8.95:
                lu_cnt += 1
        elif chg < 0:
            dn_cnt += 1
            sec_stats[sec]["dn"] += 1
            if pct <= -8.95:
                ld_cnt += 1
        else:
            flat_cnt += 1
            sec_stats[sec]["flat"] += 1

    up_r, dn_r = [], []
    for k, v in sec_stats.items():
        if len(v["pcts"]) >= 1:
            ap = round(float(np.mean(v["pcts"])), 2)
            row = {"產業別": k, "家數": len(v["pcts"]), "平均漲跌(%)": ap, "上漲家數": v["up"], "下跌家數": v["dn"], "平盤": v["flat"]}
            (up_r if ap >= 0 else dn_r).append(row)

    up_df = pd.DataFrame(up_r).sort_values("平均漲跌(%)", ascending=False).reset_index(drop=True) if up_r else pd.DataFrame()
    dn_df = pd.DataFrame(dn_r).sort_values("平均漲跌(%)", ascending=True).reset_index(drop=True) if dn_r else pd.DataFrame()
    return {"data_date": actual_d, "total_cnt": up_cnt + dn_cnt + flat_cnt, "up_cnt": up_cnt, "dn_cnt": dn_cnt, "flat_cnt": flat_cnt, "limit_up_cnt": lu_cnt, "limit_dn_cnt": ld_cnt, "up_sectors": up_df, "dn_sectors": dn_df}
