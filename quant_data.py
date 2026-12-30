import requests
import urllib3
import time
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

TWSE_HOST = "https://twse.com.tw"
TWSE_OPEN = "https://twse.com.tw"
TWSE_MIS = "https://twse.com.tw"
TPEX_HOST = "https://tpex.org.tw"
YF_SEARCH = "https://yahoo.com"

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
    "中磊": "5388.TW", "立端": "6245.TW", "啟碁": "6285.TW", "兆赫": "2485.TW",
    "穩懋": "3105.TWO", "新唐": "4919.TW", "全新": "2455.TW", "敬鵬": "2355.TW",
    "上銀": "2049.TW", "廣宇": "2328.TW", "同欣電": "6271.TW", "聯茂": "6213.TW",
    "中環": "2323.TW", "元太": "8069.TWO", "世界": "5347.TWO", "環球晶": "6488.TWO",
    "群聯": "8299.TWO", "元大台灣50": "0050.TW", "元大高股息": "0056.TW",
    "國泰永續高息": "00878.TW", "群益台灣精選高息": "00919.TW", "復華台灣科技優息": "00929.TW",
    "元大台灣50反1": "00632R.TW", "元大美債20正2": "00680L.TW"
}

US_CN_ALIAS = {
    "輝達": "NVDA", "英偉達": "NVDA", "蘋果": "AAPL", "特斯拉": "TSLA",
    "微軟": "MSFT", "谷歌": "GOOGL", "亞馬遜": "AMZN", "臉書": "META",
    "超微": "AMD", "博通": "AVGO", "台積電ADR": "TSM", "美光": "MU",
    "英特爾": "INTC", "網飛": "NFLX", "好市多": "COST", "標普500": "SPY",
    "納斯達克": "QQQ", "費半": "SOXX"
}

TWSE_INDUSTRY_MAP = {
    "01": "水泥工業", "02": "食品工業", "03": "塑膠工業", "04": "紡織纖維",
    "05": "電機機械", "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙工業",
    "10": "鋼鐵工業", "11": "橡膠工業", "12": "汽車工業", "13": "電子工業",
    "14": "建材營造", "15": "航運業", "16": "觀光餐旅", "17": "金融保險",
    "18": "貿易百貨", "20": "其他業", "21": "化學工業", "22": "生技醫療業",
    "23": "油電燃氣業", "24": "半導體業", "25": "電腦及週邊設備業", "26": "光電業",
    "27": "通信網路業", "28": "電子零組件業", "29": "電子通路業", "30": "資訊服務業",
    "31": "其他電子業", "35": "綠能環保", "36": "數位雲端", "37": "運動休閒", "38": "居家生活"
}


@st.cache_data(ttl=21600, show_spinner=False)
def _load_tw_market_directory():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    directory = {}
    for name, sym in TW_CN_FALLBACK.items():
        code = sym.split(".")[0]
        directory[f"{code} {name}"] = sym

    try:
        url_tw = TWSE_OPEN + "/v1/exchangeReport/STOCK_DAY_ALL"
        r_tw = requests.get(url_tw, headers=headers, timeout=8, verify=False).json()
        for row in r_tw:
            c, n = str(row.get("Code", "")).strip(), str(row.get("Name", "")).strip()
            if c and n:
                directory[f"{c} {n}"] = f"{c}.TW"
    except Exception:
        pass

    try:
        url_two = TPEX_HOST + "/openapi/v1/tpex_mainboard_daily_close_quotes"
        r_two = requests.get(url_two, headers=headers, timeout=8, verify=False).json()
        for row in r_two:
            c, n = str(row.get("SecuritiesCompanyCode", "")).strip(), str(row.get("CompanyName", "")).strip()
            if c and n:
                directory[f"{c} {n}"] = f"{c}.TWO"
    except Exception:
        pass

    return directory


@st.cache_data(ttl=43200, show_spinner=False)
def _get_twse_industry_lookup():
    headers = {"User-Agent": "Mozilla/5.0"}
    lookup = {}
    try:
        url_ind = TWSE_OPEN + "/v1/opendata/t187ap03_L"
        r_ind = requests.get(url_ind, headers=headers, timeout=10, verify=False).json()
        for row in r_ind:
            code = str(row.get("公司代號", "")).strip()
            ind_code = str(row.get("產業別", "")).strip().zfill(2)
            ind_name = TWSE_INDUSTRY_MAP.get(ind_code)
            if code and ind_name:
                lookup[code] = ind_name
    except Exception:
        pass
    return lookup


def _search_yahoo_global(query):
    try:
        url = YF_SEARCH + "/v1/finance/search"
        params = {"q": query, "quotesCount": 10, "newsCount": 0}
        res = requests.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=6).json()
        for q in res.get("quotes", []):
            sym = q.get("symbol", "")
            if sym.endswith(".TW") or sym.endswith(".TWO"):
                name = q.get("shortname") or q.get("longname") or sym
                return f"{sym.split('.')[0]} {name}", sym
        for q in res.get("quotes", []):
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

    if query in TW_CN_FALLBACK:
        sym = TW_CN_FALLBACK[query]
        return f"{sym.split('.')[0]} {query}", sym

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


def get_recent_trade_dates(days=10):
    tw_now = datetime.utcnow() + timedelta(hours=8)
    dates = []
    d = tw_now
    while len(dates) < days:
        if d.weekday() < 5:
            dates.append(d.strftime("%Y-%m-%d"))
        d -= timedelta(days=1)
    return dates


@st.cache_data(ttl=600, show_spinner=False)
def fetch_market_breadth_and_sectors(target_date_str=None):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    tw_now = datetime.utcnow() + timedelta(hours=8)
    if not target_date_str:
        target_date_str = tw_now.strftime("%Y-%m-%d")

    up_cnt, limit_up_cnt, dn_cnt, limit_dn_cnt, flat_cnt = 0, 0, 0, 0, 0
    stock_chg_map = {}
    actual_date = target_date_str

    base_dt = datetime.strptime(target_date_str, "%Y-%m-%d")
    for offset in range(0, 6):
        check_dt = base_dt - timedelta(days=offset)
        if check_dt.weekday() >= 5:
            continue
        ymd = check_dt.strftime("%Y%m%d")

        try:
            url_tw = TWSE_HOST + "/rwd/zh/afterTrading/MI_INDEX?date=" + ymd + "&type=ALLBUT0999&response=json"
            res = requests.get(url_tw, headers=headers, timeout=10, verify=False).json()
            if res.get("stat") == "OK" and "tables" in res:
                target_tbl = None
                for tbl in res["tables"]:
                    fields = tbl.get("fields", [])
                    if "證券代號" in fields and "收盤價" in fields:
                        target_tbl = tbl
                        break
                if target_tbl and len(target_tbl.get("data", [])) > 100:
                    actual_date = check_dt.strftime("%Y-%m-%d")
                    f_idx = target_tbl["fields"]
                    i_code = f_idx.index("證券代號")
                    i_close = f_idx.index("收盤價")
                    i_dir = f_idx.index("漲跌(+/-)")
                    i_diff = f_idx.index("漲跌價差")

                    for row in target_tbl["data"]:
                        code = str(row[i_code]).strip()
                        if not (len(code) == 4 and code.isdigit()):
                            continue
                        try:
                            c_p = float(str(row[i_close]).replace(",", ""))
                            diff_v = float(str(row[i_diff]).replace(",", ""))
                            dir_s = str(row[i_dir])
                            chg = -diff_v if "-" in dir_s else (diff_v if "+" in dir_s else 0.0)
                            prev_p = c_p - chg
                            if prev_p <= 0 or c_p <= 0:
                                continue
                            pct = (chg / prev_p) * 100.0
                            stock_chg_map[code] = pct
                            if chg > 0:
                                up_cnt += 1
                                if pct >= 9.5:
                                    limit_up_cnt += 1
                            elif chg < 0:
                                dn_cnt += 1
                                if pct <= -9.5:
                                    limit_dn_cnt += 1
                            else:
                                flat_cnt += 1
                        except Exception:
                            continue
                    break
        except Exception:
            continue

    if actual_date and (up_cnt + dn_cnt > 0):
        adt = datetime.strptime(actual_date, "%Y-%m-%d")
        roc_ymd = f"{adt.year - 1911}/{adt.strftime('%m/%d')}"
        try:
            url_two = TPEX_HOST + "/web/stock/aftertrading/otc_quotes_no1430/stk_wn1430_result.php?l=zh-tw&d=" + roc_ymd + "&se=EW&o=json"
            res_two = requests.get(url_two, headers=headers, timeout=10, verify=False).json()
            rows_two = res_two.get("aaData") or (res_two.get("tables", [{}])[0].get("data", []) if res_two.get("tables") else [])
            for row in rows_two:
                code = str(row[0]).strip()
                if not (len(code) == 4 and code.isdigit()):
                    continue
                try:
                    c_p = float(str(row[2]).replace(",", ""))
                    chg_str = str(row[3]).replace(",", "").replace("+", "").strip()
                    chg = float(chg_str) if chg_str not in ["", "---", "除權", "除息", "除權息"] else 0.0
                    prev_p = c_p - chg
                    if prev_p <= 0 or c_p <= 0:
                        continue
                    pct = (chg / prev_p) * 100.0
                    if chg > 0:
                        up_cnt += 1
                        if pct >= 9.5:
                            limit_up_cnt += 1
                    elif chg < 0:
                        dn_cnt += 1
                        if pct <= -9.5:
                            limit_dn_cnt += 1
                    else:
                        flat_cnt += 1
                except Exception:
                    continue
        except Exception:
            pass

    ind_lookup = _get_twse_industry_lookup()
    sector_stats = {}
    for code, pct in stock_chg_map.items():
        ind_name = ind_lookup.get(code)
        if ind_name:
            sector_stats.setdefault(ind_name, []).append(pct)

    up_sectors, dn_sectors = [], []
    for sec_name, pcts in sector_stats.items():
        if len(pcts) < 2:
            continue
        avg_pct = round(float(np.mean(pcts)), 2)
        u_num = sum(1 for x in pcts if x > 0)
        d_num = sum(1 for x in pcts if x < 0)
        item = {
            "產業別": sec_name,
            "平均漲跌幅%": avg_pct,
            "上漲/下跌家數": f"{u_num}漲 / {d_num}跌",
            "成分股數": len(pcts)
        }
        if avg_pct >= 0:
            up_sectors.append(item)
        else:
            dn_sectors.append(item)

    up_sectors.sort(key=lambda x: x["平均漲跌幅%"], reverse=True)
    dn_sectors.sort(key=lambda x: x["平均漲跌幅%"])

    return {
        "data_date": actual_date,
        "up_cnt": up_cnt,
        "limit_up_cnt": limit_up_cnt,
        "dn_cnt": dn_cnt,
        "limit_dn_cnt": limit_dn_cnt,
        "flat_cnt": flat_cnt,
        "up_sectors": pd.DataFrame(up_sectors),
        "dn_sectors": pd.DataFrame(dn_sectors)
    }


def fetch_twse_latest_bar_fallback(yf_symbol):
    if not (yf_symbol.endswith(".TW") or yf_symbol.endswith(".TWO")):
        return None
    code = yf_symbol.split(".")[0]
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    tw_now = datetime.utcnow() + timedelta(hours=8)

    # 來源 1：盤中 MIS 即時報價
    if 8 <= tw_now.hour <= 14 and tw_now.weekday() < 5:
        prefix = "tse" if yf_symbol.endswith(".TW") else "otc"
        ex_ch = f"{prefix}_{code}.tw"
        try:
            mis_url = TWSE_MIS + "/stock/api/getStockInfo.jsp?ex_ch=" + ex_ch + "&json=1&delay=0&_=" + str(int(time.time() * 1000))
            res = requests.get(mis_url, headers=headers, timeout=4, verify=False).json()
            msg_list = res.get("msgArray", [])
            if msg_list:
                info = msg_list[0]
                z = info.get("z", "-")
                if z == "-" or not z:
                    b_list = str(info.get("b", "")).split("_")
                    a_list = str(info.get("a", "")).split("_")
                    z = b_list[0] if (b_list and b_list[0] and b_list[0] != "-") else (a_list[0] if a_list else "-")
                if z != "-" and z and len(info.get("d", "")) == 8:
                    price = float(z)
                    o_p = float(info["o"]) if info.get("o") not in ["-", None, ""] else price
                    h_p = float(info["h"]) if info.get("h") not in ["-", None, ""] else price
                    l_p = float(info["l"]) if info.get("l") not in ["-", None, ""] else price
                    y_p = float(info["y"]) if info.get("y") not in ["-", None, ""] else price
                    u_p = float(info["u"]) if info.get("u") not in ["-", None, ""] else round(y_p * 1.10, 2)
                    vol = float(info["v"]) * 1000 if info.get("v") not in ["-", None, ""] else 0.0
                    return {
                        "open": o_p, "high": max(h_p, price), "low": min(l_p, price), "close": price,
                        "prev_close": y_p, "limit_up": u_p, "volume": vol,
                        "date": info.get("d", ""), "time": info.get("t", "13:30:00"), "source": "MIS即時"
                    }
        except Exception:
            pass

    # 來源 2：證交所單股當月每日成交資訊 API (STOCK_DAY)
    if yf_symbol.endswith(".TW"):
        try:
            ym_str = tw_now.strftime("%Y%m01")
            sday_url = TWSE_HOST + "/rwd/zh/afterTrading/STOCK_DAY?date=" + ym_str + "&stockNo=" + code + "&response=json"
            res_sd = requests.get(sday_url, headers=headers, timeout=6, verify=False).json()
            if res_sd.get("stat") == "OK" and res_sd.get("data"):
                last_row = res_sd["data"][-1]
                roc_parts = str(last_row[0]).strip().split("/")
                if len(roc_parts) == 3:
                    ymd = f"{int(roc_parts[0]) + 1911}{roc_parts[1].zfill(2)}{roc_parts[2].zfill(2)}"
                    vol = float(str(last_row[1]).replace(",", ""))
                    o_p = float(str(last_row[3]).replace(",", ""))
                    h_p = float(str(last_row[4]).replace(",", ""))
                    l_p = float(str(last_row[5]).replace(",", ""))
                    c_p = float(str(last_row[6]).replace(",", ""))
                    chg_s = str(last_row[7]).replace(",", "").replace("+", "").replace("X", "").strip()
                    chg = float(chg_s) if chg_s not in ["", "-"] else 0.0
                    prev_c = c_p - chg
                    if c_p > 0:
                        return {
                            "open": o_p, "high": h_p, "low": l_p, "close": c_p,
                            "prev_close": prev_c, "limit_up": round(prev_c * 1.10, 2),
                            "volume": vol, "date": ymd, "time": "13:30:00", "source": "TWSE每日成交同步"
                        }
        except Exception:
            pass

    # 來源 3：證交所/櫃買 OpenAPI 每日收盤總表
    try:
        if yf_symbol.endswith(".TW"):
            url_all = TWSE_OPEN + "/v1/exchangeReport/STOCK_DAY_ALL"
            r_tw = requests.get(url_all, headers=headers, timeout=6, verify=False).json()
            for row in r_tw:
                if str(row.get("Code", "")).strip() == code:
                    c_p = float(str(row.get("ClosingPrice", "0")).replace(",", ""))
                    o_p = float(str(row.get("OpeningPrice", str(c_p))).replace(",", ""))
                    h_p = float(str(row.get("HighestPrice", str(c_p))).replace(",", ""))
                    l_p = float(str(row.get("LowestPrice", str(c_p))).replace(",", ""))
                    chg = float(str(row.get("Change", "0")).replace(",", ""))
                    vol = float(str(row.get("TradeVolume", "0")).replace(",", ""))
                    raw_d = str(row.get("Date", "")).strip()
                    ymd = f"{int(raw_d[:3]) + 1911}{raw_d[3:]}" if (len(raw_d) == 7 and raw_d.isdigit()) else tw_now.strftime("%Y%m%d")
                    if c_p > 0:
                        prev_c = c_p - chg
                        return {
                            "open": o_p, "high": h_p, "low": l_p, "close": c_p,
                            "prev_close": prev_c, "limit_up": round(prev_c * 1.10, 2),
                            "volume": vol, "date": ymd, "time": "13:30:00", "source": "TWSE收盤總表"
                        }
        else:
            url_two_all = TPEX_HOST + "/openapi/v1/tpex_mainboard_daily_close_quotes"
            r_two = requests.get(url_two_all, headers=headers, timeout=6, verify=False).json()
            for row in r_two:
                if str(row.get("SecuritiesCompanyCode", "")).strip() == code:
                    c_p = float(str(row.get("Close", "0")).replace(",", ""))
                    o_p = float(str(row.get("Open", str(c_p))).replace(",", ""))
                    h_p = float(str(row.get("High", str(c_p))).replace(",", ""))
                    l_p = float(str(row.get("Low", str(c_p))).replace(",", ""))
                    chg = float(str(row.get("Change", "0")).replace(",", ""))
                    vol = float(str(row.get("TradingShares", "0")).replace(",", ""))
                    raw_d = str(row.get("Date", "")).strip()
                    ymd = f"{int(raw_d[:3]) + 1911}{raw_d[3:]}" if (len(raw_d) == 7 and raw_d.isdigit()) else tw_now.strftime("%Y%m%d")
                    if c_p > 0:
                        prev_c = c_p - chg
                        return {
                            "open": o_p, "high": h_p, "low": l_p, "close": c_p,
                            "prev_close": prev_c, "limit_up": round(prev_c * 1.10, 2),
                            "volume": vol, "date": ymd, "time": "13:30:00", "source": "TPEx收盤總表"
                        }
    except Exception:
        pass

    return None


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_twse_pe_yield(code):
    try:
        url_pe = TWSE_OPEN + "/v1/exchangeReport/BWIBBU_ALL"
        r = requests.get(url_pe, headers={"User-Agent": "Mozilla/5.0"}, timeout=6, verify=False).json()
        for row in r:
            if str(row.get("Code", "")).strip() == code:
                pe_str = str(row.get("PEratio", "")).strip()
                pb_str = str(row.get("PBratio", "")).strip()
                pe_val = float(pe_str) if pe_str not in ["", "-", "N/A"] else None
                pb_val = float(pb_str) if pb_str not in ["", "-", "N/A"] else None
                return pe_val, pb_val
    except Exception:
        pass
    return None, None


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
    if len(df) < 12:
        return "區間內", 0, 0.0
    c, l, h = df['Close'].values, df['Low'].values, df['High'].values
    prev_10_low = float(np.min(l[-11:-2]))
    prev_10_high = float(np.max(h[-11:-2]))
    recent_low = float(np.min(l[-3:]))
    recent_high = float(np.max(h[-3:]))
    curr_c = float(c[-1])

    if recent_low < prev_10_low and curr_c > prev_10_low:
        return f"破底翻 {prev_10_low:.2f}", 2, prev_10_low
    if recent_high > prev_10_high and curr_c < prev_10_high:
        return f"破頂翻 {prev_10_high:.2f}", -2, prev_10_high
    if curr_c > prev_10_high and c[-2] <= prev_10_high:
        return f"突破 {prev_10_high:.2f}", 2, prev_10_high
    return "區間內", 0, 0.0


def compute_muse_7d_radar(yf_symbol, df, vol_ratio, chg_pct, net_inst, popco_side, is_reversal_bull):
    close = float(df['Close'].iloc[-1])
    ma5 = float(df['Close'].rolling(5, min_periods=1).mean().iloc[-1])
    ma20 = float(df['Close'].rolling(20, min_periods=1).mean().iloc[-1])
    ma60 = float(df['Close'].rolling(60, min_periods=1).mean().iloc[-1])

    if popco_side == "BULL":
        base_trend = 76 if is_reversal_bull else 82
        trend_sc = base_trend + (8 if close > ma5 else 0) + (6 if close > ma20 else 0) + (6 if close > ma60 else 0)
        mom_sc = min(98, max(68, int(72 + chg_pct * 3.5)))
    else:
        trend_sc = 38 - (10 if close < ma5 else 0) - (8 if close < ma20 else 0)
        mom_sc = max(15, min(48, int(42 + chg_pct * 3.5)))

    chip_sc = min(96, max(30, int(62 + (net_inst / 800.0) * 10)))
    vol_sc = min(98, max(35, int(52 + vol_ratio * 22)))
    atr_pct = float(((df['High'] - df['Low']) / df['Close']).rolling(14, min_periods=1).mean().iloc[-1]) * 100
    stab_sc = min(95, max(35, int(85 - atr_pct * 5)))

    code = yf_symbol.split(".")[0]
    pe, pb, peg, eg = None, None, None, None
    if yf_symbol.endswith(".TW") or yf_symbol.endswith(".TWO"):
        pe, pb = _fetch_twse_pe_yield(code)

    try:
        info = yf.Ticker(yf_symbol).info
        if pe is None:
            pe = info.get("forwardPE") or info.get("trailingPE")
        peg = info.get("pegRatio")
        eg = info.get("earningsGrowth")
    except Exception:
        pass

    ret_20d = ((close - float(df['Close'].iloc[-min(20, len(df))])) / float(df['Close'].iloc[-min(20, len(df))]))
    est_growth = eg if eg is not None else max(0.05, ret_20d) if popco_side == "BULL" else ret_20d

    if peg is None and pe is not None and pe > 0:
        g_pct = max(5.0, abs(est_growth) * 100.0)
        peg = round(pe / g_pct, 2)

    fund_sc = min(95, max(35, int(65 + est_growth * 60)))
    if pe is not None and pe > 0:
        has_growth = est_growth > 0.08 or (peg is not None and 0 < peg < 1.6)
        if pe < 20 and has_growth:
            val_sc, pe_status = 90, "低本益比+有成長 (可能便宜)"
        elif pe >= 20 and has_growth:
            val_sc, pe_status = 76, "高本益比+有成長 (動能合理)"
        elif pe < 20 and not has_growth:
            val_sc, pe_status = 48, "低本益比+整理期 (觀察轉折)"
        else:
            val_sc, pe_status = 36, "高本益比+成長趨緩 (留意風險)"
    else:
        val_sc = 72 if popco_side == "BULL" else 48
        pe_status = f"轉機/循環估值 (P/B: {pb if pb else '淨值合理'})"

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
        "pe": round(pe, 1) if pe else (f"P/B {pb}" if pb else "轉機無PE"),
        "peg": round(peg, 2) if peg else "N/A",
        "eg": f"{est_growth*100:+.1f}%",
        "pe_status": pe_status
    }


def fetch_popco_v2_model(yf_symbol, period="6mo", interval="1d"):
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

        rt_tick = fetch_twse_latest_bar_fallback(yf_symbol)
        is_realtime_patched = False
        sync_source = ""
        if rt_tick and len(rt_tick["date"]) == 8:
            rt_dt = pd.Timestamp(f"{rt_tick['date'][:4]}-{rt_tick['date'][4:6]}-{rt_tick['date'][6:]} {rt_tick['time']}", tz="Asia/Taipei")
            last_idx = df.index[-1]
            sync_source = rt_tick.get("source", "官方同步")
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
                    new_row = pd.DataFrame({
                        'Open': [rt_tick["open"]], 'High': [rt_tick["high"]],
                        'Low': [rt_tick["low"]], 'Close': [rt_tick["close"]],
                        'Volume': [rt_tick["volume"]]
                    }, index=[rt_dt.normalize()])
                    df = pd.concat([df, new_row])
                    is_realtime_patched = True
            else:
                df.iloc[-1, df.columns.get_loc('High')] = max(float(df['High'].iloc[-1]), rt_tick["close"])
                df.iloc[-1, df.columns.get_loc('Low')] = min(float(df['Low'].iloc[-1]), rt_tick["close"])
                df.iloc[-1, df.columns.get_loc('Close')] = rt_tick["close"]
                is_realtime_patched = True

        df['Bar_Label'] = df.index.strftime("%m/%d %H:%M") if interval in ["5m", "15m", "30m", "60m"] else df.index.strftime("%Y-%m-%d")

        df['Kernel_MA'], df['Kernel_Bull'] = calc_epanechnikov_kernel(df['Close'], bandwidth=14)
        df['ST10_Up'], df['ST10_Dn'], df['ST10_Trend'] = calc_supertrend_multi(df, 10, 3.0)
        df['ST50_Up'], df['ST50_Dn'], df['ST50_Trend'] = calc_supertrend_multi(df, 50, 3.0)
        df['ST100_Up'], df['ST100_Dn'], df['ST100_Trend'] = calc_supertrend_multi(df, 100, 3.0)
        df['SQZ_Val'], df['SQZ_Color'], df['SQZ_DotColor'], df['SQZ_On'] = calc_sqzmom_lb(df)
        msbs, obs, msb_bull_arr, msb_bear_arr = calc_luxalgo_msb_ob(df)
        rev_tag, rev_bias, _ = detect_false_breakout_reversal(df)

        n = len(df)
        diamond_lvl = np.zeros(n, dtype=int)
        vol_ma5 = df['Volume'].rolling(5, min_periods=1).mean().bfill()
        ma5_arr = df['Close'].rolling(5, min_periods=1).mean().values

        regime_mode = "趨勢延伸期"
        is_reversal_bull = False
        for i in range(n):
            v1 = 1 if df['ST10_Trend'].iloc[i] == 1 else -1
            v2 = 1 if (df['ST50_Trend'].iloc[i] == 1 and df['ST100_Trend'].iloc[i] == 1) else (-1 if (df['ST50_Trend'].iloc[i] == -1 and df['ST100_Trend'].iloc[i] == -1) else 0)
            v3 = 1 if (df['Kernel_Bull'].iloc[i] and df['Close'].iloc[i] >= df['Kernel_MA'].iloc[i]) else (-1 if (not df['Kernel_Bull'].iloc[i] and df['Close'].iloc[i] < df['Kernel_MA'].iloc[i]) else 0)
            v4 = 1 if msb_bull_arr[i] else (-1 if msb_bear_arr[i] else (1 if df['Close'].iloc[i] > ma5_arr[i] else -1))
            sqz_now = df['SQZ_Val'].iloc[i]
            sqz_pre = df['SQZ_Val'].iloc[i - 1] if i > 0 else 0
            v5 = 1 if (sqz_now > sqz_pre) else (-1 if (sqz_now < sqz_pre) else 0)

            net = v1 + v2 + v3 + v4 + v5
            if i == n - 1:
                net += rev_bias
                if v2 == -1 and df['Close'].iloc[i] > ma5_arr[i] and df['Close'].iloc[i] > df['Open'].iloc[i]:
                    regime_mode = "結構反轉期 (低基期轉強)"
                    is_reversal_bull = True
                    net = max(net, 3)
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

        abs_lvl = abs(cur_dlvl)
        strength_side = "BULL" if cur_dlvl > 0 else "BEAR"

        inst_df = fetch_institutional_data()
        code = yf_symbol.split(".")[0]
        net_inst = int(inst_df.loc[inst_df['證券代號'] == code, '法人合計張數'].iloc[0]) if (not inst_df.empty and code in inst_df['證券代號'].values) else 0

        muse_7d = compute_muse_7d_radar(yf_symbol, df, vol_ratio, chg_pct, net_inst, strength_side, is_reversal_bull)

        st_bull_cnt = sum([1 for x in [st10, st50, st100] if x == 1])
        st_summary_text = f"{st_bull_cnt}多{3 - st_bull_cnt}空 ({'多' if st10==1 else '空'}/{'多' if st50==1 else '空'}/{'多' if st100==1 else '空'})"
        kr_summary_text = f"{'多頭向上' if kr_bull else '空頭向下'} ({kr_val:.2f})"
        active_bull_obs = [o for o in obs if o['is_bull'] and not o['mit']]
        active_bear_obs = [o for o in obs if not o['is_bull'] and not o['mit']]
        ob_summary_text = f"多方支撐 {active_bull_obs[-1]['bot']:.1f}~{active_bull_obs[-1]['top']:.1f}" if active_bull_obs else (f"空方壓力 {active_bear_obs[-1]['bot']:.1f}~{active_bear_obs[-1]['top']:.1f}" if active_bear_obs else "無未回補 OB")
        sqz_summary_text = f"{'蓄力擠壓⚫' if sqz_on else '動能釋放⚪'} ({sqz_val:+.2f})"

        if strength_side == "BULL":
            diamonds = "♦️" * abs_lvl + "▫️" * (5 - abs_lvl)
            strength_title = f"POPCO V2 ｜ {diamonds} 偏多強勢 Lv.{abs_lvl} [{regime_mode}]"
        else:
            diamonds = "❇️" * abs_lvl + "▫️" * (5 - abs_lvl)
            strength_title = f"POPCO V2 ｜ {diamonds} 偏空弱勢 Lv.{abs_lvl} [{regime_mode}]"

        limit_up = rt_tick["limit_up"] if rt_tick else round(prev_c * 1.10, 2)
        atr_14 = float((df['High'] - df['Low']).rolling(14, min_periods=1).mean().iloc[-1])
        safety_warnings = []
        if strength_side == "BULL":
            entry_zone = f"{round(close - 0.3 * atr_14, 2)} ~ {round(close, 2)}"
            tp_price = round(close + 2.2 * atr_14, 2)
            sl_price = round(float(last['ST10_Up']) if not np.isnan(last['ST10_Up']) else close - 1.2 * atr_14, 2)
            if tp_price >= limit_up or close >= limit_up * 0.99:
                safety_warnings.append(f"🔴 做多不建議下單：停利價 {tp_price} 接近或超過漲停價 {limit_up}，追高風險大")
        else:
            entry_zone = f"{round(close, 2)} ~ {round(close + 0.3 * atr_14, 2)}"
            tp_price = round(close - 2.2 * atr_14, 2)
            sl_price = round(float(last['ST10_Dn']) if not np.isnan(last['ST10_Dn']) else close + 1.2 * atr_14, 2)
            if close > float(last['Open']) and chg_pct > 2.0:
                safety_warnings.append(f"🔴 做空不建議下單：現價已越過開盤價 {last['Open']:.2f} 且強勢上漲，切勿逆勢放空")

        model_list = [
            {"分析模型": "1. Supertrend 三週期共振 (10/50/100)", "多空判定": st_summary_text, "關鍵數據與解讀": f"短線防護：{last['ST10_Up']:.2f}" if st10 == 1 else f"短線壓力：{last['ST10_Dn']:.2f}"},
            {"分析模型": "2. Epanechnikov 最優核回歸", "多空判定": "🔴 核線向上且站穩" if (kr_bull and close >= kr_val) else "🟢 核線向下或壓制", "關鍵數據與解讀": f"核回歸均價：{kr_val:.2f}（收盤乖離 {((close-kr_val)/kr_val)*100:+.2f}%）"},
            {"分析模型": "3. POPCO V2 雙態結構 & 破底翻偵測", "多空判定": f"🔴 {rev_tag}" if rev_bias > 0 else (f"🟢 {rev_tag}" if rev_bias < 0 else ("🔴 站上5MA轉強" if close > ma5_arr[-1] else "🟡 區間整理")), "關鍵數據與解讀": f"型態：{rev_tag}｜均量比 {vol_ratio:.2f}x｜狀態：{regime_mode}"},
            {"分析模型": "4. LuxAlgo 機構訂單塊 (OB/HPZ)", "多空判定": "🔴 機構買盤支撐" if active_bull_obs else ("🟢 機構賣壓壓制" if active_bear_obs else "🟡 籌碼中性"), "關鍵數據與解讀": ob_summary_text},
            {"分析模型": "5. LazyBear 擠壓動能 & Muse 估值", "多空判定": "🔴 動能轉強" if sqz_val >= sqz_prev else "🟢 動能減弱", "關鍵數據與解讀": f"{sqz_summary_text}｜Muse總分 {muse_7d['total_score']}分 ({muse_7d['pe_status']})"}
        ]

        return df, {
            "msbs": msbs,
            "obs": obs,
            "model_list": model_list,
            "is_realtime": is_realtime_patched,
            "sync_source": sync_source,
            "latest_date": df['Bar_Label'].iloc[-1],
            "rev_tag": rev_tag,
            "vol_ratio": round(vol_ratio, 2),
            "safety_warnings": safety_warnings,
            "muse_7d": muse_7d,
            "summary_cards": {"st": st_summary_text, "kernel": kr_summary_text, "ob": ob_summary_text, "sqz": sqz_summary_text},
            "popco": {"level": abs_lvl, "raw_lvl": cur_dlvl, "side": strength_side, "strength_title": strength_title, "entry": entry_zone, "tp": tp_price, "sl": sl_price}
        }
    except Exception:
        return None, None


fetch_popco_v1_model = fetch_popco_v2_model


@st.cache_data(ttl=900, show_spinner=False)
def fetch_institutional_data():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    base_t86 = TWSE_HOST + "/rwd/zh/fund/T86"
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
