import pandas as pd
import numpy as np
import yfinance as yf
import requests
import urllib3
from datetime import datetime, timedelta, timezone
import math

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
TW_TZ = timezone(timedelta(hours=8))

def get_now_tw_str() -> str:
    return datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")

def fetch_twse_top25_raw(mode: str = "volume") -> tuple[pd.DataFrame, bool, str]:
    url = "https://twse.com.tw"
    now_str = get_now_tw_str()
    try:
        df = pd.DataFrame(requests.get(url, timeout=8, verify=False).json())
        df = df[df["Code"].str.len() == 4].copy()
        for col in ["TradeVolume", "ClosingPrice", "Change"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        df = df[(df["ClosingPrice"] > 10) & (df["TradeVolume"] > 500000)].copy()
        df["PrevClose"] = df["ClosingPrice"] - df["Change"]
        df["PctChange"] = np.where(df["PrevClose"] > 0, (df["Change"] / df["PrevClose"]) * 100, 0.0)
        df["成交張數"] = (df["TradeVolume"] / 1000.0).round(0).astype(int)
        df["成交金額(億)"] = ((df["ClosingPrice"] * df["TradeVolume"]) / 1e8).round(2)
        top = df.sort_values("TradeVolume" if mode == "volume" else "PctChange", ascending=False).head(25)
        out = top[["Code", "Name", "ClosingPrice", "PctChange", "成交張數", "成交金額(億)"]].copy()
        out.columns = ["代號", "名稱", "現價", "漲跌幅(%)", "成交張數", "成交金額(億)"]
        out["漲跌幅(%)"] = out["漲跌幅(%)"].round(2)
        return out.reset_index(drop=True), True, now_str
    except Exception:
        fb = [
            {"代號": "2330", "名稱": "台積電", "現價": 1480.0, "漲跌幅(%)": 1.72, "成交張數": 34200, "成交金額(億)": 506.16},
            {"代號": "2317", "名稱": "鴻海", "現價": 215.0, "漲跌幅(%)": 2.38, "成交張數": 58900, "成交金額(億)": 126.64},
            {"代號": "2454", "名稱": "聯發科", "現價": 1420.0, "漲跌幅(%)": 1.43, "成交張數": 9800, "成交金額(億)": 139.16},
            {"代號": "2382", "名稱": "廣達", "現價": 318.0, "漲跌幅(%)": 2.91, "成交張數": 41200, "成交金額(億)": 131.02},
            {"代號": "3231", "名稱": "緯創", "現價": 128.5, "漲跌幅(%)": 3.21, "成交張數": 62500, "成交金額(億)": 80.31},
        ]
        return pd.DataFrame(fb), False, now_str

def fetch_swing_institutional_chips() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    try:
        for i in range(6):
            d_str = (datetime.now(TW_TZ) - timedelta(days=i)).strftime("%Y%m%d")
            url = f"https://twse.com.tw{d_str}&selectType=ALLBUT0999&response=json"
            j = requests.get(url, timeout=8, verify=False).json()
            if j.get("stat") == "OK" and "data" in j:
                df = pd.DataFrame(j["data"], columns=j["fields"])
                df = df[df["證券代號"].str.strip().str.len() == 4].copy()
                to_lots = lambda s: (pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce").fillna(0) / 1000.0).round(0).astype(int)
                df["外資買賣超(張)"] = to_lots(df["外陸資買賣超股數(不含外資自營商)"])
                df["投信買賣超(張)"] = to_lots(df["投信買賣超股數"])
                df["波段主力合計(張)"] = df["外資買賣超(張)"] + df["投信買賣超(張)"]
                df["代號"], df["名稱"] = df["證券代號"].str.strip(), df["證券名稱"].str.strip()
                cols = ["代號", "名稱", "投信買賣超(張)", "外資買賣超(張)", "波段主力合計(張)"]
                buy = df[(df["投信買賣超(張)"] > 100) | (df["波段主力合計(張)"] > 1500)].sort_values(["投信買賣超(張)", "波段主力合計(張)"], ascending=False).head(15)[cols].reset_index(drop=True)
                sell = df[(df["投信買賣超(張)"] < -100) | (df["波段主力合計(張)"] < -1500)].sort_values(["投信買賣超(張)", "波段主力合計(張)"], ascending=True).head(15)[cols].reset_index(drop=True)
                return buy, sell, f"證交所籌碼基準日：{j.get('date', d_str)}"
        return pd.DataFrame(), pd.DataFrame(), "近期無法人統計資料"
    except Exception:
        return pd.DataFrame(), pd.DataFrame(), "證交所法人資料庫連線逾時"

def fetch_history_raw(symbol: str, tf_code: str = "5m", start_dt: str = None, end_dt: str = None, period: str = "5d") -> tuple[pd.DataFrame, str, str]:
    sym = symbol.strip().upper()
    is_tw = sym.isdigit() or sym.endswith(".TW") or sym.endswith(".TWO") or (len(sym) >= 5 and sym[:4].isdigit())
    yf_iv = "1m" if tf_code == "3m" else tf_code
    def _dl(tk):
        try:
            return yf.download(tk, start=start_dt, end=end_dt, interval=yf_iv, progress=False, auto_adjust=False) if (start_dt and end_dt) else yf.download(tk, period=period, interval=yf_iv, progress=False, auto_adjust=False)
        except Exception:
            return pd.DataFrame()
    if is_tw:
        clean = sym.replace(".TW", "").replace(".TWO", "")
        for sfx in [".TW", ".TWO"]:
            df = _dl(f"{clean}{sfx}")
            if not df.empty and len(df) > 2:
                return _norm(df, tf_code), "TW", f"{clean}{sfx}"
        return pd.DataFrame(), "TW", sym
    df = _dl(sym)
    return (_norm(df, tf_code), "US", sym) if (not df.empty and len(df) > 2) else (pd.DataFrame(), "US", sym)

def _norm(df: pd.DataFrame, tf_code: str) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df["dt"] = pd.to_datetime(df["Datetime" if "Datetime" in df.columns else "Date"])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_convert(TW_TZ).dt.tz_localize(None)
    df = df.sort_values("dt").drop_duplicates("dt").set_index("dt")
    if tf_code == "3m":
        df = df.resample("3min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    df = df.reset_index()
    df["date"] = df["dt"].dt.strftime("%Y-%m-%d %H:%M" if tf_code != "1d" else "%Y-%m-%d")
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c.lower()] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df[df["close"] > 0][["dt", "date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)

def _calc_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    hl2 = ((df["high"] + df["low"]) / 2.0).to_numpy()
    close = df["close"].to_numpy()
    pc = df["close"].shift(1).fillna(df["close"])
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, adjust=False).mean().to_numpy()
    ub, lb = hl2 + mult * atr, hl2 - mult * atr
    n = len(df)
    st_line, st_dir = np.full(n, np.nan), np.ones(n, dtype=int)
    f_ub, f_lb = ub.copy(), lb.copy()
    for i in range(1, n):
        f_ub[i] = ub[i] if (ub[i] < f_ub[i-1] or close[i-1] > f_ub[i-1]) else f_ub[i-1]
        f_lb[i] = lb[i] if (lb[i] > f_lb[i-1] or close[i-1] < f_lb[i-1]) else f_lb[i-1]
        if st_dir[i-1] == 1:
            st_dir[i] = -1 if close[i] < f_lb[i] else 1
        else:
            st_dir[i] = 1 if close[i] > f_ub[i] else -1
        st_line[i] = f_lb[i] if st_dir[i] == 1 else f_ub[i]
    return st_line, st_dir

def calc_vpvr_poc(df: pd.DataFrame, bins: int = 24) -> float:
    sub = df.tail(120)
    lo, hi = float(sub["low"].min()), float(sub["high"].max())
    if hi <= lo: return round(float(sub["close"].iloc[-1]), 2)
    edges = np.linspace(lo, hi, bins + 1)
    tp = ((sub["high"] + sub["low"] + sub["close"]) / 3.0).to_numpy()
    vol = sub["volume"].to_numpy()
    idx = np.clip(np.digitize(tp, edges) - 1, 0, bins - 1)
    v_bins = np.bincount(idx, weights=vol, minlength=bins)
    best = int(np.argmax(v_bins))
    return round(float((edges[best] + edges[best + 1]) / 2.0), 2)

def _score_to_lvl(s: pd.Series) -> pd.Series:
    return np.select([s >= 80, s >= 66, s >= 52, s >= 38], [5, 4, 3, 2], default=1)

def compute_indicators(df: pd.DataFrame, market: str, tf_code: str = "5m", vol_mult: float = 1.3, rsi_sell_thresh: int = 80, rsi_buy_thresh: int = 25, bb_std: float = 2.0, min_lvl: int = 1, st_period: int = 10, st_mult: float = 3.0) -> pd.DataFrame:
    df = df.copy()
    df["vol_display"] = df["volume"] / 1000.0 if market == "TW" else df["volume"]
    df["MA5"], df["MA10"], df["MA20"] = df["close"].rolling(5).mean(), df["close"].rolling(10).mean(), df["close"].rolling(20).mean()
    df["EMA20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["close"].ewm(span=200, adjust=False).mean()
    df["VOL_MA5"] = df["vol_display"].rolling(5).mean()

    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14, min_periods=1).mean()
    df["ST_LINE"], df["ST_DIR"] = _calc_supertrend(df, period=st_period, mult=st_mult)
    df["ST_UP"] = np.where(df["ST_DIR"] == 1, df["ST_LINE"], np.nan)
    df["ST_DN"] = np.where(df["ST_DIR"] == -1, df["ST_LINE"], np.nan)

    up, dn = df["high"].diff(), -df["low"].diff()
    atr_s = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    p_di = 100 * (pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr_s)
    m_di = 100 * (pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr_s)
    df["ADX"] = (100 * ((p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan))).ewm(alpha=1/14, adjust=False).mean().fillna(20.0)

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    if tf_code != "1d":
        s_day = (df["dt"] - timedelta(hours=12)).dt.date if market == "US" else df["dt"].dt.date
        df["VWAP"] = ((tp * df["volume"]).groupby(s_day).cumsum() / df["volume"].groupby(s_day).cumsum().replace(0, np.nan)).fillna(tp)
    else:
        df["VWAP"] = (tp * df["volume"]).rolling(20, min_periods=1).sum() / df["volume"].rolling(20, min_periods=1).sum().replace(0, np.nan)

    df["BB_UPPER"], df["BB_LOWER"] = df["MA20"] + bb_std * df["close"].rolling(20).std(), df["MA20"] - bb_std * df["close"].rolling(20).std()
    df["MACD_DIF"] = df["close"].ewm(span=12, adjust=False).mean() - df["close"].ewm(span=26, adjust=False).mean()
    df["MACD_DEA"] = df["MACD_DIF"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = (df["MACD_DIF"] - df["MACD_DEA"]) * 2
    d = df["close"].diff()
    df["RSI"] = (100 - (100 / (1 + (d.clip(lower=0).rolling(14).mean() / (-d.clip(upper=0)).rolling(14).mean().replace(0, np.nan))))).fillna(50.0)
    rsv = ((df["close"] - df["low"].rolling(9).min()) / (df["high"].rolling(9).max() - df["low"].rolling(9).min()).replace(0, np.nan)) * 100
    df["K"] = rsv.ewm(com=2, adjust=False).mean().fillna(50.0)
    df["D"] = df["K"].ewm(com=2, adjust=False).mean().fillna(50.0)
    poc_val = calc_vpvr_poc(df)
    df["POC"] = poc_val

    vol_pt = np.where(df["vol_display"] > df["VOL_MA5"] * 1.3, 12.0, np.where(df["vol_display"] > df["VOL_MA5"], 6.0, 0.0))
    adx_pt = np.where(df["ADX"] >= 25, 12.0, np.where(df["ADX"] >= 20, 7.0, 0.0))
    bb_mid = (df["BB_UPPER"] + df["BB_LOWER"]) / 2.0

    # 10 大技術因子綜合評分 (滿分 100)
    df["LONG_SCORE"] = (
        np.where(df["close"] > df["VWAP"], 15.0, 0.0)
        + np.where(df["ST_DIR"] == 1, 15.0, 0.0)
        + np.where((df["close"] > df["EMA20"]) & (df["EMA20"] > df["EMA50"]), 14.0, np.where(df["close"] > df["EMA20"], 7.0, 0.0))
        + np.where((df["MACD_DIF"] > df["MACD_DEA"]) & (df["MACD_HIST"] > 0), 12.0, np.where(df["MACD_DIF"] > df["MACD_DEA"], 6.0, 0.0))
        + vol_pt + adx_pt
        + np.where((df["RSI"] >= 50) & (df["RSI"] < rsi_sell_thresh), 8.0, np.where(df["RSI"] >= 45, 4.0, 0.0))
        + np.where(df["K"] > df["D"], 4.0, 0.0)
        + np.where(df["close"] > bb_mid, 4.0, 0.0)
        + np.where(df["close"] >= poc_val, 4.0, 0.0)
    ).round(0).astype(int)

    df["SHORT_SCORE"] = (
        np.where(df["close"] < df["VWAP"], 15.0, 0.0)
        + np.where(df["ST_DIR"] == -1, 15.0, 0.0)
        + np.where((df["close"] < df["EMA20"]) & (df["EMA20"] < df["EMA50"]), 14.0, np.where(df["close"] < df["EMA20"], 7.0, 0.0))
        + np.where((df["MACD_DIF"] < df["MACD_DEA"]) & (df["MACD_HIST"] < 0), 12.0, np.where(df["MACD_DIF"] < df["MACD_DEA"], 6.0, 0.0))
        + vol_pt + adx_pt
        + np.where((df["RSI"] <= 50) & (df["RSI"] > rsi_buy_thresh), 8.0, np.where(df["RSI"] <= 55, 4.0, 0.0))
        + np.where(df["K"] < df["D"], 4.0, 0.0)
        + np.where(df["close"] < bb_mid, 4.0, 0.0)
        + np.where(df["close"] <= poc_val, 4.0, 0.0)
    ).round(0).astype(int)

    df["BUY_LVL"] = _score_to_lvl(df["LONG_SCORE"])
    df["SELL_LVL"] = _score_to_lvl(df["SHORT_SCORE"])

    rb = (df["BUY_LVL"] >= min_lvl) & (df["close"] > df["open"]) & (df["vol_display"] >= df["VOL_MA5"] * 0.95) & (df["LONG_SCORE"] > df["SHORT_SCORE"])
    rs = (df["SELL_LVL"] >= min_lvl) & (df["close"] < df["open"]) & (df["vol_display"] >= df["VOL_MA5"] * 0.95) & (df["SHORT_SCORE"] > df["LONG_SCORE"])
    sb, ss, last_i, last_t = np.zeros(len(df), dtype=bool), np.zeros(len(df), dtype=bool), -99, ""
    for i in range(len(df)):
        if i - last_i < 4: continue
        if rb.iloc[i] and last_t != "B": sb[i], last_i, last_t = True, i, "B"
        elif rs.iloc[i] and last_t != "S": ss[i], last_i, last_t = True, i, "S"
    df["STAR_BUY"], df["STAR_SELL"] = sb, ss
    return df

def detect_zones(plot_df: pd.DataFrame, trade_side: str = "做多 (Long)", rr_ratio: float = 2.0) -> dict:
    lat = plot_df.iloc[-1]
    c = lat["close"]
    atr = lat["ATR14"] if pd.notna(lat["ATR14"]) and lat["ATR14"] > 0 else c * 0.012
    poc = float(lat["POC"]) if "POC" in lat and pd.notna(lat["POC"]) else c
    res_t, sup_b = float(plot_df.tail(50)["high"].max()), float(plot_df.tail(25)["low"].min())
    res_b = max(res_t - atr * 0.8, c * 1.002) if res_t > c else res_t * 1.01
    sup_t = min(sup_b + atr * 0.8, c * 0.998)
    vwap = lat["VWAP"] if pd.notna(lat["VWAP"]) else c
    if "做多" in trade_side:
        ent = round(float(plot_df.tail(5)["high"].max()) + atr * 0.15, 2) if c >= vwap else round(max(vwap, poc), 2)
        stp = round(max(ent - atr * 1.8, sup_b * 0.992), 2)
        tgt = round(max(ent + max(ent - stp, atr) * rr_ratio, res_t), 2)
    else:
        ent = round(float(plot_df.tail(5)["low"].min()) - atr * 0.15, 2) if c <= vwap else round(min(vwap, poc), 2)
        stp = round(min(ent + atr * 1.8, res_t * 1.008), 2)
        tgt = round(min(ent - max(stp - ent, atr) * rr_ratio, sup_b), 2)
    return {"res_top": round(res_t, 2), "res_bottom": round(res_b, 2), "sup_top": round(sup_t, 2), "sup_bottom": round(sup_b, 2), "pred_entry": ent, "pred_stop": stp, "pred_target": tgt, "poc": round(poc, 2)}

def scan_realtime_swing_signals(symbols: list[str], tf_code: str = "15m", min_lvl: int = 3) -> pd.DataFrame:
    rows = []
    for sym in symbols:
        df_raw, mkt, tk = fetch_history_raw(sym, tf_code=tf_code, period="5d")
        if df_raw.empty or len(df_raw) < 20: continue
        df = compute_indicators(df_raw, market=mkt, tf_code=tf_code, min_lvl=min_lvl)
        lat, prv = df.iloc[-1], df.iloc[-2]
        b_lvl, s_lvl = int(lat["BUY_LVL"]), int(lat["SELL_LVL"])
        st_txt = "多頭綠線" if lat["ST_DIR"] == 1 else "空頭紅線"
        if b_lvl >= min_lvl and lat["LONG_SCORE"] > lat["SHORT_SCORE"]:
            act, lvl_txt, sc, z = f"🟡 買進 {b_lvl}級 ({'強烈' if b_lvl>=4 else '偏多'})", f"{b_lvl} / 5 級", int(lat["LONG_SCORE"]), detect_zones(df.tail(60), "做多 (Long)")
        elif s_lvl >= min_lvl and lat["SHORT_SCORE"] > lat["LONG_SCORE"]:
            act, lvl_txt, sc, z = f"⚪ 賣空 {s_lvl}級 ({'強烈' if s_lvl>=4 else '偏空'})", f"{s_lvl} / 5 級", int(lat["SHORT_SCORE"]), detect_zones(df.tail(60), "賣空 (Short)")
        else: continue
        rows.append({"強弱等級訊號": act, "強弱級數": lvl_txt, "代號": tk, "市場": "🇹🇼 台股" if mkt == "TW" else "🇺🇸 美股", "最新報價": round(float(lat["close"]), 2), "Supertrend": st_txt, "POC主力成本": z["poc"], "多空總分": f"{sc} 分", "建議操作價": z["pred_entry"], "目標停利": z["pred_target"], "防守停損": z["pred_stop"], "最新K棒時間": lat["date"]})
    return pd.DataFrame(rows)

def run_backtest_single(symbol: str, target_date_str: str, trade_side: str = "做多 (Long)", default_lots: int = 1, us_notional_usd: float = 10000.0, fee_discount: float = 0.28, min_fee_twd: int = 20, min_quant_score: int = 58, min_adx: float = 18.0, vol_mult_req: float = 1.2, breakeven_trigger_pct: float = 1.0, take_profit_pct: float = 2.5, use_atr_trailing: bool = True, exit_on_vwap_break: bool = False, exit_on_macd_cross: bool = False, max_trades_per_day: int = 1) -> dict:
    is_long = ("做多" in trade_side)
    side_tag = "🟡 做多" if is_long else "⚪ 賣空"
    t_dt = datetime.strptime(target_date_str, "%Y-%m-%d")
    df_all, mkt, tk = fetch_history_raw(symbol, tf_code="5m", start_dt=(t_dt - timedelta(days=5)).strftime("%Y-%m-%d"), end_dt=(t_dt + timedelta(days=3)).strftime("%Y-%m-%d"))
    m_lbl = "🇹🇼 台股" if mkt == "TW" else "🇺🇸 美股"
    if df_all.empty:
        return {"代號": tk, "市場": m_lbl, "方向": side_tag, "1張所需資金": "-", "交易張數": "-", "進場強弱級數": "-", "交易次數": 0, "淨損益金額": 0, "淨報酬率(%)": 0.0, "狀態與出場原因": "❌ 查無資料", "進出場明細": "-"}
    df_all = compute_indicators(df_all, market=mkt, tf_code="5m", vol_mult=vol_mult_req)
    if mkt == "TW":
        day_df = df_all[df_all["date"].str.startswith(target_date_str)].reset_index(drop=True)
    else:
        s_st, s_ed = t_dt + timedelta(hours=20), t_dt + timedelta(days=1, hours=6)
        day_df = df_all[(df_all["dt"] >= s_st) & (df_all["dt"] <= s_ed)].reset_index(drop=True)
    if len(day_df) < 6:
        return {"代號": tk, "市場": m_lbl, "方向": side_tag, "1張所需資金": "-", "交易張數": "-", "進場強弱級數": "-", "交易次數": 0, "淨損益金額": 0, "淨報酬率(%)": 0.0, "狀態與出場原因": "💤 當日休市或無資料", "進出場明細": "-"}
    d_open = float(day_df.iloc[0]["open"])
    lots = max(1, int(default_lots)) if mkt == "TW" else max(1, int(us_notional_usd // d_open))
    shares = lots * 1000 if mkt == "TW" else lots
    tp = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
    day_df["ivwap"] = ((tp * day_df["volume"]).cumsum() / day_df["volume"].cumsum().replace(0, np.nan)).ffill()
    day_df["vma3"] = day_df["volume"].rolling(3).mean().shift(1)
    orb_h, orb_l = float(day_df.iloc[:3]["high"].max()), float(day_df.iloc[:3]["low"].min())
    in_pos, ent_p, ent_t, ent_info, stp_p, ext_p, be_arm, trades = False, 0.0, "", "", 0.0, 0.0, False, []
    for i in range(3, len(day_df)):
        r = day_df.iloc[i]
        ts, p, op, hp, lp, v = r["date"][-5:], float(r["close"]), float(r["open"]), float(r["high"]), float(r["low"]), float(r["volume"])
        vm3 = float(r["vma3"]) if pd.notna(r["vma3"]) else v
        vwap, adx = float(r["ivwap"]), float(r["ADX"])
        atr = float(r["ATR14"]) if pd.notna(r["ATR14"]) and r["ATR14"] > 0 else p * 0.01
        in_win = ("09:15" <= ts <= "13:15") if mkt == "TW" else (3 <= i < len(day_df) - 3)
        is_eod = (i >= len(day_df) - 2) or (mkt == "TW" and ts >= "13:25")
        if not in_pos and in_win and len(trades) < max_trades_per_day:
            if is_long and p > orb_h and p > vwap and p > op and v >= vm3 * vol_mult_req and int(r["LONG_SCORE"]) >= min_quant_score and adx >= min_adx:
                in_pos, ent_p, ent_t, ent_info, ext_p, be_arm = True, p, ts, f"{int(r['BUY_LVL'])}級 ({int(r['LONG_SCORE'])}分)", p, False
                stp_p = round(max(vwap * 0.994, ent_p - atr * 1.8, ent_p * 0.985), 2)
            elif not is_long and p < orb_l and p < vwap and p < op and v >= vm3 * vol_mult_req and int(r["SHORT_SCORE"]) >= min_quant_score and adx >= min_adx:
                in_pos, ent_p, ent_t, ent_info, ext_p, be_arm = True, p, ts, f"{int(r['SELL_LVL'])}級 ({int(r['SHORT_SCORE'])}分)", p, False
                stp_p = round(min(vwap * 1.006, ent_p + atr * 1.8, ent_p * 1.015), 2)
        elif in_pos:
            ex_p, ex_r = None, ""
            if is_long:
                tgt_p = round(ent_p * (1 + take_profit_pct / 100.0), 2)
                if lp <= stp_p: ex_p, ex_r = stp_p, ("🛡️ 移動鎖利/保本" if be_arm else "🛑 停損出場")
                elif hp >= tgt_p: ex_p, ex_r = tgt_p, f"🎯 達標停利(+{take_profit_pct}%)"
                elif exit_on_vwap_break and p < vwap: ex_p, ex_r = p, "📉 破VWAP出場"
                elif exit_on_macd_cross and r["MACD_DIF"] < r["MACD_DEA"]: ex_p, ex_r = p, "📊 MACD死叉出場"
                elif is_eod: ex_p, ex_r = p, "⏰ 尾盤平倉"
                else:
                    ext_p = max(ext_p, hp)
                    g = ((ext_p - ent_p) / ent_p) * 100
                    if not be_arm and g >= breakeven_trigger_pct: be_arm, stp_p = True, max(stp_p, round(ent_p * 1.004, 2))
                    if use_atr_trailing and g >= 1.2: stp_p = max(stp_p, round(ext_p - atr * 1.3, 2))
            else:
                tgt_p = round(ent_p * (1 - take_profit_pct / 100.0), 2)
                if hp >= stp_p: ex_p, ex_r = stp_p, ("🛡️ 空單鎖利/保本" if be_arm else "🛑 空單停損回補")
                elif lp <= tgt_p: ex_p, ex_r = tgt_p, f"🎯 空單停利(+{take_profit_pct}%)"
                elif exit_on_vwap_break and p > vwap: ex_p, ex_r = p, "📈 站回VWAP回補"
                elif exit_on_macd_cross and r["MACD_DIF"] > r["MACD_DEA"]: ex_p, ex_r = p, "📊 MACD金叉回補"
                elif is_eod: ex_p, ex_r = p, "⏰ 尾盤空單回補"
                else:
                    ext_p = min(ext_p, lp)
                    g = ((ent_p - ext_p) / ent_p) * 100
                    if not be_arm and g >= breakeven_trigger_pct: be_arm, stp_p = True, min(stp_p, round(ent_p * 0.996, 2))
                    if use_atr_trailing and g >= 1.2: stp_p = min(stp_p, round(ext_p + atr * 1.3, 2))
            if ex_p is not None:
                if mkt == "TW":
                    ba, sa = (ent_p if is_long else ex_p) * shares, (ex_p if is_long else ent_p) * shares
                    pnl = (sa - ba) - max(math.floor(ba * 0.001425 * fee_discount), min_fee_twd) - max(math.floor(sa * 0.001425 * fee_discount), min_fee_twd) - math.floor(sa * 0.0015)
                    cost = ent_p * shares
                else:
                    pnl = ((ex_p - ent_p) if is_long else (ent_p - ex_p)) * shares * 32.5
                    cost = ent_p * shares * 32.5
                trades.append({"in_t": ent_t, "in_p": round(ent_p, 2), "out_t": ts, "out_p": round(ex_p, 2), "reason": ex_r, "pnl": int(round(pnl)), "pct": round((pnl / cost) * 100, 2)})
                in_pos = False
    tot_pnl = int(round(sum(t["pnl"] for t in trades)))
    return {"代號": tk, "市場": m_lbl, "方向": side_tag, "1張所需資金": f"{int(round(d_open * 1000)):,} 元" if mkt == "TW" else f"{int(round(d_open * 32.5)):,} 元/股", "交易張數": f"{lots} 張" if mkt == "TW" else f"{lots} 股", "進場強弱級數": ent_info if trades else "-", "交易次數": len(trades), "淨損益金額": tot_pnl, "淨報酬率(%)": round(sum(t["pct"] for t in trades), 2), "狀態與出場原因": trades[-1]["reason"] if trades else f"⚪ 未達門檻（評分<{min_quant_score}或ADX<{min_adx:.0f}）", "進出場明細": " ｜ ".join([f"{t['in_t']}@{t['in_p']}->{t['out_t']}@{t['out_p']}" for t in trades]) if trades else "-"}
