import pandas as pd, numpy as np, time
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from quant_data import TW_TZ, get_now_tw_str, _get_json

def fetch_single_day_t86(d_str):
    url = f"https://twse.com.tw{d_str}&selectType=ALLBUT0999&response=json"
    for attempt in range(3):
        try:
            j = _get_json(url, timeout=10)
            if isinstance(j, dict) and j.get("stat") == "OK" and "data" in j and len(j["data"]) > 0:
                df = pd.DataFrame(j["data"], columns=j["fields"])
                df["代號"] = df["證券代號"].astype(str).str.strip()
                df["名稱"] = df["證券名稱"].astype(str).str.strip()
                df = df[df["代號"].str.len().isin([4, 5, 6])].copy()
                to_l = lambda col: (pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce").fillna(0) / 1000.0).round(0).astype(int)
                fc = next((c for c in df.columns if "外陸資買賣超" in c and "自營" not in c), df.columns[4])
                tc = next((c for c in df.columns if "投信買賣超" in c), df.columns[10])
                dc = next((c for c in df.columns if "自營商買賣超" in c and "避險" not in c and "自行" not in c), df.columns[11])
                df["外資(張)"], df["投信(張)"], df["自營商(張)"] = to_l(fc), to_l(tc), to_l(dc)
                df["法人合計"] = df["外資(張)"] + df["投信(張)"] + df["自營商(張)"]
                return d_str, df[["代號", "名稱", "外資(張)", "投信(張)", "自營商(張)", "法人合計"]]
            elif isinstance(j, dict) and j.get("stat") and ("沒有符合條件" in str(j.get("stat")) or "查詢日期" in str(j.get("stat"))):
                return d_str, pd.DataFrame()
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return d_str, pd.DataFrame()

def fetch_institutional_period_chips(days_count=1, end_date_str=None):
    base_dt = datetime.strptime(end_date_str, "%Y%m%d").replace(tzinfo=TW_TZ) if end_date_str else datetime.now(TW_TZ)
    lookback = 15 if days_count == 1 else (25 if days_count <= 5 else 55)
    cand_dates = [(base_dt - timedelta(days=i)).strftime("%Y%m%d") for i in range(lookback) if (base_dt - timedelta(days=i)).weekday() < 5]
    valid = []
    for batch_start in range(0, len(cand_dates), 3):
        batch = cand_dates[batch_start:batch_start + 3]
        with ThreadPoolExecutor(max_workers=2) as ex:
            for d_str, df in ex.map(fetch_single_day_t86, batch):
                if not df.empty:
                    valid.append((d_str, df))
                    if len(valid) >= days_count:
                        break
        if len(valid) >= days_count:
            break
        time.sleep(0.35)

    if not valid:
        return pd.DataFrame(), pd.DataFrame(), f"查無 {end_date_str or '近期'} 往前 {lookback} 日內之法人資料（請確認日期是否為過去已開市交易日）"
    valid.sort(key=lambda x: x[0], reverse=True)
    valid = valid[:days_count]
    used = [x[0] for x in valid]
    agg = pd.concat([x[1] for x in valid], ignore_index=True).groupby(["代號", "名稱"], as_index=False)[["外資(張)", "投信(張)", "自營商(張)", "法人合計"]].sum()
    agg["標的名稱"] = agg["代號"] + " " + agg["名稱"]
    cols = ["代號", "標的名稱", "投信(張)", "外資(張)", "自營商(張)", "法人合計"]
    b_top = agg.sort_values(["法人合計", "投信(張)"], ascending=False).head(25)[cols].reset_index(drop=True)
    s_top = agg.sort_values(["法人合計", "投信(張)"], ascending=True).head(25)[cols].reset_index(drop=True)
    return b_top, s_top, f"歷史統計區間：{used[-1]} ~ {used[0]}（共成功抓取 {len(used)} 個開市交易日）"

def fetch_twse_top25_raw(mode="volume"):
    now = get_now_tw_str()
    try:
        raw_j = _get_json("https://twse.com.tw", timeout=10)
        df = pd.DataFrame(raw_j)
        df = df[df["Code"].str.strip().str.len().isin([4, 5, 6])].copy()
        for c in ["TradeVolume", "ClosingPrice", "Change"]:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        df = df[(df["ClosingPrice"] > 10) & (df["TradeVolume"] > 500000)].copy()
        pc = df["ClosingPrice"] - df["Change"]
        df["漲跌幅(%)"] = np.where(pc > 0, (df["Change"] / pc) * 100, 0.0).round(2)
        df["成交張數"] = (df["TradeVolume"] / 1000.0).round(0).astype(int)
        df["代號"] = df["Code"].str.strip(); df["標的名稱"] = df["代號"] + " " + df["Name"].str.strip()
        top = df.sort_values("TradeVolume" if mode == "volume" else "漲跌幅(%)", ascending=False).head(25).copy()
        b1, _, st_txt = fetch_institutional_period_chips(1)
        imap = b1.set_index("代號").to_dict("index") if not b1.empty else {}
        for col in ["外資(張)", "投信(張)", "自營商(張)", "法人合計"]:
            top[col] = top["代號"].map(lambda c: imap.get(c, {}).get(col, 0))
        out = top[["代號", "標的名稱", "ClosingPrice", "漲跌幅(%)", "成交張數", "外資(張)", "投信(張)", "自營商(張)", "法人合計"]].copy()
        out.columns = ["代號", "標的名稱", "現價", "漲跌幅(%)", "成交張數", "外資(張)", "投信(張)", "自營商(張)", "法人合計"]
        return out.reset_index(drop=True), f"{now} ｜ {st_txt}"
    except Exception:
        return pd.DataFrame(), now

def fetch_prev_day_trading_top(top_n=25):
    try:
        raw_j = _get_json("https://twse.com.tw", timeout=10)
        df = pd.DataFrame(raw_j)
        if df.empty: return pd.DataFrame(), "無當沖資料"
        roc_d = str(df.iloc[0]["Date"]).strip()
        ad_d = f"{int(roc_d[:3])+1911}{roc_d[3:5]}{roc_d[5:7]}"
        to_n = lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce").fillna(0)
        df["當沖張數"] = (to_n(df["DayTradingVolume"]) / 1000.0).round(0).astype(int)
        df["當沖毛損益(萬)"] = ((to_n(df["DayTradingSellAmount"]) - to_n(df["DayTradingBuyAmount"])) / 10000.0).round(1)
        df["代號"] = df["Code"].str.strip(); df["標的名稱"] = df["代號"] + " " + df["Name"].str.strip()
        top = df[df["當沖張數"] > 0].sort_values("當沖張數", ascending=False).head(top_n).copy()
        _, day_df = fetch_single_day_t86(ad_d)
        imap = day_df.set_index("代號").to_dict("index") if not day_df.empty else {}
        for col in ["外資(張)", "投信(張)", "自營商(張)"]:
            top[col] = top["代號"].map(lambda c: imap.get(c, {}).get(col, 0))
        return top[["代號", "標的名稱", "當沖張數", "當沖毛損益(萬)", "外資(張)", "投信(張)", "自營商(張)"]].reset_index(drop=True), f"基準日：{ad_d[:4]}-{ad_d[4:6]}-{ad_d[6:]}"
    except Exception:
        return pd.DataFrame(), "連線逾時"
