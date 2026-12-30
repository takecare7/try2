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
    "1513": "中興電", "1519": "華城", "1503": "士電", "1605": "華新", "2002": "中鋼",
    "0050": "元大台灣50", "0056": "元大高股息", "00878": "國泰永續高股息",
    "00919": "群益台灣精選高息", "00929": "復華台灣科技優息", "00940": "元大台灣價值高息",
    "00632R": "元大台灣50反1", "00679B": "元大美債20年", "00687B": "國泰20年美債"
}


def get_tw_name_map():
    """取得全市場上市/上櫃股票與ETF代號名稱對照表（含離線備援）"""
    name_map = dict(DEFAULT_TW_NAMES)
    headers = {"User-Agent": "Mozilla/5.0"}
    # 上市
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

    # 上櫃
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
    # 若含英數字直接回傳（例如 2330, 0050, NVDA, 2330.TW）
    if any(ch.isdigit() for ch in token) or token.isascii():
        return token
    # 若輸入純中文名稱（例如：緯創、台積電），反查代號
    nmap = get_tw_name_map()
    for code, name in nmap.items():
        if token == name.upper():
            return code
    for code, name in nmap.items():
        if token in name.upper():
            return code
    return token


def _fetch_twse_daily_fallback(cid, months=4):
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
            time.sleep(0.3)
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("dt").reset_index(drop=True)
    return df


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

    # 確保日線抓取有足夠長度供指標暖機與回測
    eff_period = period
    if tf_code == "1d" and not (start_dt and end_dt):
        if period in ["1d", "5d", "1mo"]:
            eff_period = "6mo"

    def _download_yf(ticker_str):
        for attempt in range(2):
            try:
                if start_dt and end_dt:
                    # 往前多抓 20 天確保指標暖機足夠
                    s_dt = pd.to_datetime(start_dt) - timedelta(days=25 if tf_code == "1d" else 2)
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
            time.sleep(0.45)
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
                if col in df.columns:
                    df[col.lower()] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                else:
                    df[col.lower()] = 0.0

            res = df[df["close"] > 0][["dt", "date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
            if len(res) >= 2:
                return res, ("TW" if is_tw else "US"), tk

    # 終極備援：台股日線改向 TWSE 抓取
    if is_tw and tf_code == "1d":
        fb_df = _fetch_twse_daily_fallback(cid, months=5)
        if len(fb_df) >= 2:
            return fb_df, "TW", f"{cid}.TW"

    return pd.DataFrame(), ("TW" if is_tw else "US"), sym


def fetch_tw_market_snapshot():
    """取得台股大盤與即時強弱勢股快照（供看盤快選與市場狀態條使用）"""
    headers = {"User-Agent": "Mozilla/5.0"}
    hot_list = [f"{k} {v}" for k, v in list(DEFAULT_TW_NAMES.items())[:25]]
    market_stats = {
        "up": 0, "down": 0, "flat": 0,
        "limit_up": 0, "limit_down": 0,
        "sync_time": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")
    }
    try:
        r = requests.get(
            "https://twse.com.tw",
            headers=headers, timeout=6, verify=False
        ).json()
        if isinstance(r, list) and len(r) > 50:
            up_cnt, dn_cnt, fl_cnt, lu_cnt, ld_cnt = 0, 0, 0, 0, 0
            vol_rank = []
            for item in r:
                code = str(item.get("Code", "")).strip()
                name = str(item.get("Name", "")).strip()
                if not code or len(code) > 6:
                    continue
                try:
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
                vol_rank.append((vol, f"{code} {name}"))

            market_stats.update({
                "up": up_cnt, "down": dn_cnt, "flat": fl_cnt,
                "limit_up": lu_cnt, "limit_down": ld_cnt
            })
            if vol_rank:
                vol_rank.sort(key=lambda x: x[0], reverse=True)
                top_codes = [x[1] for x in vol_rank[:30]]
                merged = []
                for x in hot_list[:10] + top_codes:
                    if x not in merged:
                        merged.append(x)
                hot_list = merged[:35]
    except Exception:
        pass

    return hot_list, market_stats
