import time
import warnings
import urllib3
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta, timezone

warnings.filterwarnings("ignore")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

TW_TZ = timezone(timedelta(hours=8))

DEFAULT_TW_NAMES = {
    "2330": "台積電", "2317": "鴻海", "2454": "聯發科", "2308": "台達電", "2382": "廣達",
    "3231": "緯創", "3037": "欣興", "2327": "國巨", "2303": "聯電", "2881": "富邦金",
    "2882": "國泰金", "2891": "中信金", "2603": "長榮", "2609": "陽明", "2615": "萬海",
    "3017": "奇鋐", "3324": "雙鴻", "2356": "英業達", "2376": "技嘉", "6669": "緯穎",
    "3008": "大立光", "3443": "創意", "3661": "世芯-KY", "2379": "瑞昱", "3034": "聯詠",
    "2451": "創見", "3036": "文曄", "3005": "神基", "2385": "群光", "5388": "中磊",
    "6285": "啟碁", "2485": "兆赫", "3105": "穩懋", "4919": "新唐", "2455": "全新",
    "2355": "敬鵬", "3189": "景碩", "2049": "上銀", "2328": "廣宇", "2323": "中環",
    "1513": "中興電", "1519": "華城", "1503": "士電", "1605": "華新", "2002": "中鋼",
    "0050": "元大台灣50", "0056": "元大高股息", "00878": "國泰永續高股息",
    "00919": "群益台灣精選高息", "00929": "復華台灣科技優息", "00940": "元大台灣價值高息",
    "00632R": "元大台灣50反1", "00679B": "元大美債20年", "00687B": "國泰20年美債"
}

TW50_CODES = {
    "2330", "2317", "2454", "2308", "2382", "2881", "2882", "2303", "2891", "3711",
    "1216", "2412", "2886", "2884", "3231", "2357", "3008", "2345", "3034", "2885",
    "2603", "2892", "5880", "2880", "2379", "2301", "2395", "3017", "6669", "3045",
    "2883", "2887", "2890", "5871", "5876", "2207", "2912", "4904", "4938", "1301",
    "1303", "1326", "2002", "1101", "2609", "2615", "3037", "2327", "3661", "1590"
}


def get_tw_name_map():
    """取得全市場上市/上櫃股票與ETF代號名稱對照表"""
    name_map = dict(DEFAULT_TW_NAMES)
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(
            "https://twse.com.tw",
            headers=headers, timeout=5, verify=False
        ).json()
        if isinstance(r, list):
            for item in r:
                c = str(item.get("Code", "")).strip()
                n = str(item.get("Name", "")).strip()
                if c and n:
                    name_map[c] = n
    except Exception:
        pass

    try:
        r2 = requests.get(
            "https://tpex.org.tw",
            headers=headers, timeout=5, verify=False
        ).json()
        if isinstance(r2, list):
            for item in r2:
                c = str(item.get("SecuritiesCompanyCode", "")).strip()
                n = str(item.get("CompanyName", "")).strip()
                if c and n:
                    name_map[c] = n
    except Exception:
        pass
    return name_map


def resolve_symbol_input(raw_input):
    """將使用者輸入（代號、代號+名稱、純中文名稱）解析為標準代號"""
    s = str(raw_input or "").strip().upper()
    if not s:
        return "2330"
    token = s.split()[0]
    if any(ch.isdigit() for ch in token) or token.isascii():
        return token
    nmap = get_tw_name_map()
    for code, name in nmap.items():
        if token == name.upper():
            return code
    for code, name in nmap.items():
        if token in name.upper():
            return code
    return token


def _fetch_twse_daily_fallback(cid, months=5):
    """當 yfinance 限流時，直接向證交所 STOCK_DAY 抓取近 N 個月日線備援"""
    rows = []
    now = datetime.now(TW_TZ)
    headers = {"User-Agent": "Mozilla/5.0"}
    for m in range(months):
        target_dt = now - timedelta(days=30 * m)
        ym = target_dt.strftime("%Y%m01")
        url = f"https://twse.com.tw{ym}&stockNo={cid}&response=json"
        try:
            r = requests.get(url, headers=headers, timeout=6, verify=False).json()
            if r.get("stat") == "OK" and "data" in r:
                for d in r["data"]:
                    parts = str(d[0]).strip().split("/")
                    if len(parts) != 3:
                        continue
                    dt_str = f"{int(parts[0]) + 1911}-{parts[1].zfill(2)}-{parts[2].zfill(2)}"
                    vol = float(str(d[1]).replace(",", "") or 0)
                    o_str = str(d[3]).replace(",", "").strip()
                    h_str = str(d[4]).replace(",", "").strip()
                    l_str = str(d[5]).replace(",", "").strip()
                    c_str = str(d[6]).replace(",", "").strip()
                    if "--" in (o_str, h_str, l_str, c_str):
                        continue
                    o, h, l, c = float(o_str), float(h_str), float(l_str), float(c_str)
                    if c > 0:
                        rows.append({
                            "dt": pd.to_datetime(dt_str),
                            "date": dt_str,
                            "open": o,
                            "high": h,
                            "low": l,
                            "close": c,
                            "volume": vol
                        })
            time.sleep(0.25)
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("date").sort_values("dt").reset_index(drop=True)


def fetch_history_raw(symbol, tf_code="5m", start_dt=None, end_dt=None, period="5d"):
    """抓取台股/美股/ETF歷史 K 線資料，內建防限流重試與證交所日線備援"""
    sym = resolve_symbol_input(symbol)
    if not sym:
        return pd.DataFrame(), "TW", ""

    is_tw = (
        sym.isdigit()
        or sym.endswith((".TW", ".TWO"))
        or (len(sym) >= 5 and sym[:4].isdigit())
    )
    cid = sym.replace(".TW", "").replace(".TWO", "")
    iv = "1m" if tf_code == "3m" else tf_code

    eff_period = period
    if tf_code == "1d" and not (start_dt and end_dt):
        if period in ["1d", "5d", "1mo"]:
            eff_period = "6mo"

    def _download_yf(ticker_str):
        for _ in range(2):
            try:
                if start_dt and end_dt:
                    s_dt = pd.to_datetime(start_dt) - timedelta(days=30 if tf_code == "1d" else 2)
                    e_dt = pd.to_datetime(end_dt) + timedelta(days=1)
                    df = yf.download(
                        ticker_str,
                        start=s_dt.strftime("%Y-%m-%d"),
                        end=e_dt.strftime("%Y-%m-%d"),
                        interval=iv,
                        progress=False,
                        auto_adjust=False
                    )
                else:
                    df = yf.download(
                        ticker_str,
                        period=eff_period,
                        interval=iv,
                        progress=False,
                        auto_adjust=False
                    )
                if df is not None and not df.empty and len(df) >= 2:
                    return df
            except Exception:
                pass
            time.sleep(0.4)
        return pd.DataFrame()

    if sym.endswith((".TW", ".TWO")):
        candidates = [sym]
    elif is_tw:
        candidates = [f"{cid}.TW", f"{cid}.TWO"]
    else:
        candidates = [sym]

    for tk in candidates:
        df = _download_yf(tk)
        if df is not None and not df.empty and len(df) >= 2:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.reset_index()
            dt_col = "Datetime" if "Datetime" in df.columns else ("Date" if "Date" in df.columns else df.columns[0])
            df["dt"] = pd.to_datetime(df[dt_col])
            if df["dt"].dt.tz is not None:
                df["dt"] = df["dt"].dt.tz_convert(TW_TZ).dt.tz_localize(None)
            df = df.sort_values("dt").drop_duplicates("dt").set_index("dt")

            if tf_code == "3m":
                df = df.resample("3min").agg({
                    "Open": "first",
                    "High": "max",
                    "Low": "min",
                    "Close": "last",
                    "Volume": "sum"
                }).dropna()

            df = df.reset_index()
            fmt = "%Y-%m-%d" if tf_code == "1d" else "%Y-%m-%d %H:%M"
            df["date"] = df["dt"].dt.strftime(fmt)
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                df[col.lower()] = pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df.columns else 0.0

            res = df[df["close"] > 0][["dt", "date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
            if len(res) >= 2:
                return res, ("TW" if is_tw else "US"), tk

    if is_tw and tf_code == "1d":
        fb_df = _fetch_twse_daily_fallback(cid, months=5)
        if len(fb_df) >= 2:
            return fb_df, "TW", f"{cid}.TW"

    return pd.DataFrame(), ("TW" if is_tw else "US"), sym


def fetch_fundamental_info(full_ticker):
    """取得基本面與估值指標 (PE, Forward PE, PEG, PB, 殖利率, 營收成長率) 供 8 維度雷達與 10 分鐘估值四象限使用"""
    info_out = {
        "pe": None,
        "forward_pe": None,
        "peg": None,
        "pb": None,
        "div_yield": None,
        "rev_growth": None,
        "roe": None,
        "inst_hold": None,
        "sector": "一般產業",
    }
    try:
        tk = yf.Ticker(full_ticker)
        inf = tk.info or {}
        info_out["pe"] = inf.get("trailingPE") or inf.get("forwardPE")
        info_out["forward_pe"] = inf.get("forwardPE")
        info_out["peg"] = inf.get("pegRatio") or inf.get("trailingPegRatio")
        info_out["pb"] = inf.get("priceToBook")
        dy = inf.get("dividendYield")
        if dy is not None:
            info_out["div_yield"] = round(float(dy) * 100.0, 2) if dy < 1 else round(float(dy), 2)
        rg = inf.get("revenueGrowth")
        if rg is not None:
            info_out["rev_growth"] = round(float(rg) * 100.0, 2)
        roe = inf.get("returnOnEquity")
        if roe is not None:
            info_out["roe"] = round(float(roe) * 100.0, 2)
        ih = inf.get("heldPercentInstitutions")
        if ih is not None:
            info_out["inst_hold"] = round(float(ih) * 100.0, 2)
        if inf.get("sector"):
            info_out["sector"] = str(inf.get("sector"))
    except Exception:
        pass
    return info_out


def fetch_tw_market_snapshot():
    """取得台股大盤、加權指數/0050、全市場上市上櫃排行與 8 訊號所需數據"""
    headers = {"User-Agent": "Mozilla/5.0"}
    all_stocks = []
    market_stats = {
        "up": 0, "down": 0, "flat": 0,
        "limit_up": 0, "limit_down": 0,
        "sync_time": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "data_date": datetime.now(TW_TZ).strftime("%Y/%m/%d"),
    }

    # 1. 上市全市場日行情 + 證交所本益比/殖利率/淨值比 (BWIBBU_ALL)
    pe_map = {}
    try:
        r_pe = requests.get(
            "https://twse.com.tw",
            headers=headers, timeout=5, verify=False
        ).json()
        if isinstance(r_pe, list):
            for item in r_pe:
                c = str(item.get("Code", "")).strip()
                try:
                    pe_v = float(str(item.get("PEratio", "0")).replace(",", ""))
                except Exception:
                    pe_v = 0.0
                try:
                    pb_v = float(str(item.get("PBratio", "0")).replace(",", ""))
                except Exception:
                    pb_v = 0.0
                try:
                    dy_v = float(str(item.get("DividendYield", "0")).replace(",", ""))
                except Exception:
                    dy_v = 0.0
                if c:
                    pe_map[c] = {"pe": pe_v, "pb": pb_v, "dy": dy_v}
    except Exception:
        pass

    try:
        r = requests.get(
            "https://twse.com.tw",
            headers=headers, timeout=6, verify=False
        ).json()
        if isinstance(r, list) and len(r) > 50:
            up_cnt, dn_cnt, fl_cnt, lu_cnt, ld_cnt = 0, 0, 0, 0, 0
            for item in r:
                code = str(item.get("Code", "")).strip()
                name = str(item.get("Name", "")).strip()
                if not code or len(code) > 6:
                    continue
                try:
                    o = float(str(item.get("OpeningPrice", "0")).replace(",", ""))
                    h = float(str(item.get("HighestPrice", "0")).replace(",", ""))
                    l = float(str(item.get("LowestPrice", "0")).replace(",", ""))
                    c = float(str(item.get("ClosingPrice", "0")).replace(",", ""))
                    chg = float(str(item.get("Change", "0")).replace(",", ""))
                    vol = float(str(item.get("TradeVolume", "0")).replace(",", ""))
                except Exception:
                    continue
                if c <= 0:
                    continue
                prev = c - chg
                pct = (chg / prev * 100.0) if prev > 0 else 0.0
                if chg > 0:
                    up_cnt += 1
                    if pct >= 9.5:
                        lu_cnt += 1
                elif chg < 0:
                    dn_cnt += 1
                    if pct <= -9.5:
                        ld_cnt += 1
                else:
                    fl_cnt += 1

                pinfo = pe_map.get(code, {"pe": 0.0, "pb": 0.0, "dy": 0.0})
                all_stocks.append({
                    "code": code,
                    "name": name,
                    "label": f"{code} {name}",
                    "group": "台灣50" if code in TW50_CODES else "中型100/一般",
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "chg": chg,
                    "pct": round(pct, 2),
                    "volume": vol,
                    "pe": pinfo["pe"],
                    "pb": pinfo["pb"],
                    "dy": pinfo["dy"],
                })

            market_stats.update({
                "up": up_cnt, "down": dn_cnt, "flat": fl_cnt,
                "limit_up": lu_cnt, "limit_down": ld_cnt
            })
    except Exception:
        pass

    if not all_stocks:
        for k, v in DEFAULT_TW_NAMES.items():
            all_stocks.append({
                "code": k, "name": v, "label": f"{k} {v}",
                "group": "台灣50" if k in TW50_CODES else "中型100/一般",
                "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0,
                "chg": 1.0, "pct": 1.0, "volume": 1000000, "pe": 18.0, "pb": 2.0, "dy": 3.5
            })

    df_mkt = pd.DataFrame(all_stocks)
    df_mkt = df_mkt.sort_values("volume", ascending=False).reset_index(drop=True)
    hot_list = df_mkt["label"].head(40).tolist()
    return hot_list, market_stats, df_mkt
