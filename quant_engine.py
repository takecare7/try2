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

# ==========================================
# 1. 證交所即時熱門排行 ＋ 波段主力買賣超籌碼 (投信/外資)
# ==========================================
def fetch_twse_top25_raw(mode: str = "volume") -> tuple[pd.DataFrame, bool, str]:
    """抓取證交所最新全市場成交統計，回傳 (DataFrame, 是否即時成功, 更新時間)"""
    url = "https://twse.com.tw"
    now_str = get_now_tw_str()
    try:
        resp = requests.get(url, timeout=10, verify=False)
        resp.raise_for_status()
        df = pd.DataFrame(resp.json())
        df = df[df["Code"].str.match(r"^\d{4}$", na=False)].copy()
        df["TradeVolume"] = pd.to_numeric(df["TradeVolume"], errors="coerce").fillna(0)
        df["ClosingPrice"] = pd.to_numeric(df["ClosingPrice"], errors="coerce").fillna(0)
        df["Change"] = pd.to_numeric(df["Change"], errors="coerce").fillna(0)
        df = df[(df["ClosingPrice"] > 10) & (df["TradeVolume"] > 500000)].copy()

        df["PrevClose"] = df["ClosingPrice"] - df["Change"]
        df["PctChange"] = np.where(df["PrevClose"] > 0, (df["Change"] / df["PrevClose"]) * 100, 0.0)
        df["成交張數"] = (df["TradeVolume"] / 1000.0).round(0).astype(int)
        df["成交金額(億)"] = ((df["ClosingPrice"] * df["TradeVolume"]) / 1e8).round(2)

        top_df = df.sort_values("TradeVolume" if mode == "volume" else "PctChange", ascending=False).head(25)
        out = top_df[["Code", "Name", "ClosingPrice", "PctChange", "成交張數", "成交金額(億)"]].copy()
        out.columns = ["代號", "名稱", "現價", "漲跌幅(%)", "成交張數", "成交金額(億)"]
        out["漲跌幅(%)"] = out["漲跌幅(%)"].round(2)
        return out.reset_index(drop=True), True, now_str
    except Exception:
        fallback = [
            {"代號": "2330", "名稱": "台積電", "現價": 1480.0, "漲跌幅(%)": 1.72, "成交張數": 34200, "成交金額(億)": 506.16},
            {"代號": "2317", "名稱": "鴻海", "現價": 215.0, "漲跌幅(%)": 2.38, "成交張數": 58900, "成交金額(億)": 126.64},
            {"代號": "2454", "名稱": "聯發科", "現價": 1420.0, "漲跌幅(%)": 1.43, "成交張數": 9800, "成交金額(億)": 139.16},
            {"代號": "2382", "名稱": "廣達", "現價": 318.0, "漲跌幅(%)": 2.91, "成交張數": 41200, "成交金額(億)": 131.02},
            {"代號": "3231", "名稱": "緯創", "現價": 128.5, "漲跌幅(%)": 3.21, "成交張數": 62500, "成交金額(億)": 80.31},
            {"代號": "2603", "名稱": "長榮", "現價": 228.0, "漲跌幅(%)": 1.79, "成交張數": 35100, "成交金額(億)": 80.03},
            {"代號": "3017", "名稱": "奇鋐", "現價": 685.0, "漲跌幅(%)": 3.47, "成交張數": 15400, "成交金額(億)": 105.49},
            {"代號": "2303", "名稱": "聯電", "現價": 52.4, "漲跌幅(%)": 1.16, "成交張數": 48900, "成交金額(億)": 25.62},
        ]
        return pd.DataFrame(fallback), False, now_str

def fetch_swing_institutional_chips() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """抓取證交所三大法人買賣超(T86)，篩選常做波段的投信與外資主力買進/賣空名單"""
    url = "https://twse.com.tw"
    try:
        resp = requests.get(url, timeout=10, verify=False)
        j = resp.json()
        if j.get("stat") != "OK" or "data" not in j:
            return pd.DataFrame(), pd.DataFrame(), "休市或盤後統計更新中"

        data_date = j.get("date", "")
        cols = j.get("fields", [])
        df = pd.DataFrame(j["data"], columns=cols)
        df = df[df["證券代號"].str.match(r"^\d{4}$", na=False)].copy()

        def _to_lots(s):
            return (pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce").fillna(0) / 1000.0).round(0).astype(int)

        df["外資買賣超(張)"] = _to_lots(df["外陸資買賣超股數(不含外資自營商)"])
        df["投信買賣超(張)"] = _to_lots(df["投信買賣超股數"])
        df["波段主力合計(張)"] = df["外資買賣超(張)"] + df["投信買賣超(張)"]
        df["代號"] = df["證券代號"].str.strip()
        df["名稱"] = df["證券名稱"].str.strip()

        # 波段買家重心：投信與外資同步買超或合計大買
        buy_df = df[(df["投信買賣超(張)"] > 100) | (df["波段主力合計(張)"] > 1500)].sort_values(
            by=["投信買賣超(張)", "波段主力合計(張)"], ascending=False
        ).head(15)[["代號", "名稱", "投信買賣超(張)", "外資買賣超(張)", "波段主力合計(張)"]].reset_index(drop=True)

        # 波段賣空重心：投信與外資大舉調節賣超
        sell_df = df[(df["投信買賣超(張)"] < -100) | (df["波段主力合計(張)"] < -1500)].sort_values(
            by=["投信買賣超(張)", "波段主力合計(張)"], ascending=True
        ).head(15)[["代號", "名稱", "投信買賣超(張)", "外資買賣超(張)", "波段主力合計(張)"]].reset_index(drop=True)

        return buy_df, sell_df, f"證交所籌碼基準日：{data_date}"
    except Exception:
        return pd.DataFrame(), pd.DataFrame(), "證交所法人資料庫連線逾時"

# ==========================================
# 2. 跨市場最新 K 線資料抓取 (修復異常值並確保最新)
# ==========================================
def fetch_history_raw(
    symbol: str,
    tf_code: str = "5m",
    start_dt: str = None,
    end_dt: str = None,
    period: str = "5d"
) -> tuple[pd.DataFrame, str, str]:
    sym = symbol.strip().upper()
    is_tw = sym.isdigit() or sym.endswith(".TW") or sym.endswith(".TWO") or (len(sym) >= 5 and sym[:4].isdigit())
    yf_interval = "1m" if tf_code == "3m" else tf_code

    def _download(ticker: str) -> pd.DataFrame:
        try:
            if start_dt and end_dt:
                return yf.download(
                    ticker, start=start_dt, end=end_dt, interval=yf_interval,
                    progress=False, auto_adjust=False, prepost=False, repair=True
                )
            return yf.download(
                ticker, period=period, interval=yf_interval,
                progress=False, auto_adjust=False, prepost=False, repair=True
            )
        except Exception:
            return pd.DataFrame()

    if is_tw:
        clean_sym = sym.replace(".TW", "").replace(".TWO", "")
        for suffix in [".TW", ".TWO"]:
            ticker = f"{clean_sym}{suffix}"
            df = _download(ticker)
            if not df.empty and len(df) > 2:
                return _normalize_and_resample(df, tf_code), "TW", ticker
        return pd.DataFrame(), "TW", sym
    else:
        df = _download(sym)
        if not df.empty and len(df) > 2:
            return _normalize_and_resample(df, tf_code), "US", sym
        return pd.DataFrame(), "US", sym

def _normalize_and_resample(df: pd.DataFrame, tf_code: str) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    date_col = "Datetime" if "Datetime" in df.columns else "Date"
    df["dt"] = pd.to_datetime(df[date_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_convert(TW_TZ).dt.tz_localize(None)
    df = df.sort_values("dt").drop_duplicates(subset=["dt"]).set_index("dt")
    if tf_code == "3m":
        df = df.resample("3min").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()
    df = df.reset_index()
    fmt = "%Y-%m-%d %H:%M" if tf_code != "1d" else "%Y-%m-%d"
    df["date"] = df["dt"].dt.strftime(fmt)
    df["open"] = pd.to_numeric(df["Open"], errors="coerce")
    df["high"] = pd.to_numeric(df["High"], errors="coerce")
    df["low"] = pd.to_numeric(df["Low"], errors="coerce")
    df["close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
    df = df[(df["close"] > 0) & (df["high"] >= df["low"])].dropna().reset_index(drop=True)
    return df[["dt", "date", "open", "high", "low", "close", "volume"]]

# ==========================================
# 3. V9.0 量化指標與「黃買 / 灰賣(空)」清爽星星訊號模型
# ==========================================
def compute_indicators(
    df: pd.DataFrame,
    market: str,
    tf_code: str = "5m",
    vol_mult: float = 1.5,
    rsi_sell_thresh: int = 80,
    rsi_buy_thresh: int = 25,
    bb_std: float = 2.0,
    star_score_thresh: int = 70
) -> pd.DataFrame:
    df = df.copy()
    df["vol_display"] = df["volume"] / 1000.0 if market == "TW" else df["volume"]

    # 均線與均量
    df["MA5"] = df["close"].rolling(5).mean()
    df["MA10"] = df["close"].rolling(10).mean()
    df["MA20"] = df["close"].rolling(20).mean()
    df["VOL_MA5"] = df["vol_display"].rolling(5).mean()

    # ATR 與 ADX
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14, min_periods=1).mean()

    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_smooth = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr_smooth)
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr_smooth)
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    df["ADX"] = dx.ewm(alpha=1/14, adjust=False).mean().fillna(20.0)

    # 分日累計 VWAP
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    if tf_code != "1d":
        session_day = (df["dt"] - timedelta(hours=12)).dt.date if market == "US" else df["dt"].dt.date
        pv = tp * df["volume"]
        df["VWAP"] = (pv.groupby(session_day).cumsum() / df["volume"].groupby(session_day).cumsum().replace(0, np.nan)).fillna(tp)
    else:
        df["VWAP"] = (tp * df["volume"]).rolling(20, min_periods=1).sum() / df["volume"].rolling(20, min_periods=1).sum().replace(0, np.nan)

    # 布林通道
    bb_mid = df["close"].rolling(20).mean()
    bb_sigma = df["close"].rolling(20).std()
    df["BB_UPPER"] = bb_mid + bb_std * bb_sigma
    df["BB_LOWER"] = bb_mid - bb_std * bb_sigma

    # MACD (12, 26, 9)
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["MACD_DIF"] = ema12 - ema26
    df["MACD_DEA"] = df["MACD_DIF"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = (df["MACD_DIF"] - df["MACD_DEA"]) * 2

    # RSI (14) 與 KD (9, 3, 3)
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = (100 - (100 / (1 + (gain / loss.replace(0, np.nan))))).fillna(50.0)

    low9 = df["low"].rolling(9).min()
    high9 = df["high"].rolling(9).max()
    rsv = ((df["close"] - low9) / (high9 - low9).replace(0, np.nan)) * 100
    df["K"] = rsv.ewm(com=2, adjust=False).mean().fillna(50.0)
    df["D"] = df["K"].ewm(com=2, adjust=False).mean().fillna(50.0)

    df["vwap_cross_up"] = (df["close"] > df["VWAP"]) & (df["close"].shift(1) <= df["VWAP"].shift(1))
    df["vwap_cross_down"] = (df["close"] < df["VWAP"]) & (df["close"].shift(1) >= df["VWAP"].shift(1))

    # 多頭綜合評分 (0~100)
    l_score = pd.Series(0.0, index=df.index)
    l_score += np.where(df["close"] > df["VWAP"], 20.0, 0.0)
    l_score += np.where((df["MA5"] > df["MA10"]) & (df["MA10"] > df["MA20"]), 20.0, np.where(df["MA5"] > df["MA20"], 10.0, 0.0))
    l_score += np.where((df["MACD_DIF"] > df["MACD_DEA"]) & (df["MACD_HIST"] > 0), 15.0, np.where(df["MACD_DIF"] > df["MACD_DEA"], 8.0, 0.0))
    l_score += np.where(df["vol_display"] > df["VOL_MA5"] * 1.2, 15.0, np.where(df["vol_display"] > df["VOL_MA5"], 8.0, 0.0))
    l_score += np.where(df["ADX"] >= 25, 15.0, np.where(df["ADX"] >= 22, 10.0, 0.0))
    l_score += np.where((df["RSI"] >= 50) & (df["RSI"] < rsi_sell_thresh) & (df["K"] > df["D"]), 15.0, np.where(df["RSI"] >= 48, 7.0, 0.0))
    df["LONG_SCORE"] = l_score.round(0).astype(int)

    # 空頭綜合評分 (0~100)
    s_score = pd.Series(0.0, index=df.index)
    s_score += np.where(df["close"] < df["VWAP"], 20.0, 0.0)
    s_score += np.where((df["MA5"] < df["MA10"]) & (df["MA10"] < df["MA20"]), 20.0, np.where(df["MA5"] < df["MA20"], 10.0, 0.0))
    s_score += np.where((df["MACD_DIF"] < df["MACD_DEA"]) & (df["MACD_HIST"] < 0), 15.0, np.where(df["MACD_DIF"] < df["MACD_DEA"], 8.0, 0.0))
    s_score += np.where(df["vol_display"] > df["VOL_MA5"] * 1.2, 15.0, np.where(df["vol_display"] > df["VOL_MA5"], 8.0, 0.0))
    s_score += np.where(df["ADX"] >= 25, 15.0, np.where(df["ADX"] >= 22, 10.0, 0.0))
    s_score += np.where((df["RSI"] <= 50) & (df["RSI"] > rsi_buy_thresh) & (df["K"] < df["D"]), 15.0, np.where(df["RSI"] <= 52, 7.0, 0.0))
    df["SHORT_SCORE"] = s_score.round(0).astype(int)

    # ⭐ 清爽版交替星星訊號（黃色=建議買入 / 灰色=建議賣出或放空，強制間隔 >= 6 根 K 棒避免雜亂）
    raw_buy = (df["LONG_SCORE"] >= star_score_thresh) & (df["close"] > df["VWAP"]) & (df["close"] > df["open"]) & (df["vol_display"] >= df["VOL_MA5"] * 1.15)
    raw_sell = (df["SHORT_SCORE"] >= star_score_thresh) & (df["close"] < df["VWAP"]) & (df["close"] < df["open"]) & (df["vol_display"] >= df["VOL_MA5"] * 1.15)

    star_buy = np.zeros(len(df), dtype=bool)
    star_sell = np.zeros(len(df), dtype=bool)
    last_signal_idx = -99
    last_signal_type = ""  # "BUY" or "SELL"

    for idx in range(len(df)):
        if idx - last_signal_idx < 6:
            continue
        if raw_buy.iloc[idx] and last_signal_type != "BUY":
            star_buy[idx] = True
            last_signal_idx = idx
            last_signal_type = "BUY"
        elif raw_sell.iloc[idx] and last_signal_type != "SELL":
            star_sell[idx] = True
            last_signal_idx = idx
            last_signal_type = "SELL"

    df["STAR_BUY"] = star_buy
    df["STAR_SELL"] = star_sell
    return df

def detect_zones(plot_df: pd.DataFrame, trade_side: str = "做多 (Long)", rr_ratio: float = 2.0) -> dict:
    recent = plot_df.tail(50)
    latest = plot_df.iloc[-1]
    curr_close = latest["close"]
    atr = latest["ATR14"] if pd.notna(latest["ATR14"]) and latest["ATR14"] > 0 else curr_close * 0.012

    res_top = float(recent["high"].max())
    res_bottom = max(res_top - atr * 0.8, curr_close * 1.002) if res_top > curr_close else res_top * 1.01
    sup_bottom = float(plot_df.tail(25)["low"].min())
    sup_top = min(sup_bottom + atr * 0.8, curr_close * 0.998)

    vwap_val = latest["VWAP"] if pd.notna(latest["VWAP"]) else curr_close
    ma20_val = latest["MA20"] if pd.notna(latest["MA20"]) else curr_close

    if "做多" in trade_side:
        recent_5_high = float(plot_df.tail(5)["high"].max())
        pred_entry = round(recent_5_high + atr * 0.15, 2) if curr_close >= vwap_val else round(max(vwap_val, ma20_val), 2)
        pred_stop = round(max(pred_entry - atr * 1.8, sup_bottom * 0.992), 2)
        risk = max(pred_entry - pred_stop, atr)
        pred_target = round(max(pred_entry + risk * rr_ratio, res_top), 2)
    else:
        recent_5_low = float(plot_df.tail(5)["low"].min())
        pred_entry = round(recent_5_low - atr * 0.15, 2) if curr_close <= vwap_val else round(min(vwap_val, ma20_val), 2)
        pred_stop = round(min(pred_entry + atr * 1.8, res_top * 1.008), 2)
        risk = max(pred_stop - pred_entry, atr)
        pred_target = round(min(pred_entry - risk * rr_ratio, sup_bottom), 2)

    return {
        "res_top": round(res_top, 2), "res_bottom": round(res_bottom, 2),
        "sup_top": round(sup_top, 2), "sup_bottom": round(sup_bottom, 2),
        "pred_entry": pred_entry, "pred_stop": pred_stop, "pred_target": pred_target
    }

# ==========================================
# 4. 即時多空波段訊號雷達掃描 (15分K/60分K)
# ==========================================
def scan_realtime_swing_signals(symbols: list[str], tf_code: str = "15m", min_score: int = 65) -> pd.DataFrame:
    rows = []
    for sym in symbols:
        df_raw, market, std_ticker = fetch_history_raw(sym, tf_code=tf_code, period="5d")
        if df_raw.empty or len(df_raw) < 20:
            continue
        df = compute_indicators(df_raw, market=market, tf_code=tf_code, star_score_thresh=min_score)
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        chg_pct = ((latest["close"] - prev["close"]) / prev["close"]) * 100
        l_sc, s_sc = int(latest["LONG_SCORE"]), int(latest["SHORT_SCORE"])

        if l_sc >= min_score and latest["close"] > latest["VWAP"]:
            action = "🟡 建議買入 (波段多)"
            score_disp = l_sc
            zones = detect_zones(df.tail(60), "做多 (Long)")
        elif s_sc >= min_score and latest["close"] < latest["VWAP"]:
            action = "⚪ 建議賣/空 (波段空)"
            score_disp = s_sc
            zones = detect_zones(df.tail(60), "賣空 (Short)")
        else:
            continue

        rows.append({
            "訊號方向": action,
            "代號": std_ticker,
            "市場": "🇹🇼 台股" if market == "TW" else "🇺🇸 美股",
            "最新報價": round(float(latest["close"]), 2),
            "單根漲跌(%)": round(chg_pct, 2),
            "多空評分": f"{score_disp} 分",
            "ADX趨勢": round(float(latest["ADX"]), 1),
            "建議操作價": zones["pred_entry"],
            "目標停利": zones["pred_target"],
            "防守停損": zones["pred_stop"],
            "最新K棒時間": latest["date"]
        })
    return pd.DataFrame(rows)

# ==========================================
# 5. V9.0 多空雙向當沖策略回測引擎
# ==========================================
def run_backtest_single(
    symbol: str,
    target_date_str: str,
    trade_side: str = "做多 (Long)",
    default_lots: int = 1,
    us_notional_usd: float = 10000.0,
    fee_discount: float = 0.28,
    min_fee_twd: int = 20,
    min_quant_score: int = 70,
    min_adx: float = 22.0,
    vol_mult_req: float = 1.5,
    breakeven_trigger_pct: float = 1.0,
    take_profit_pct: float = 2.5,
    use_atr_trailing: bool = True,
    exit_on_vwap_break: bool = False,
    exit_on_macd_cross: bool = False,
    max_trades_per_day: int = 1
) -> dict:
    is_long = ("做多" in trade_side)
    side_tag = "🟡 做多" if is_long else "⚪ 賣空"

    target_dt = datetime.strptime(target_date_str, "%Y-%m-%d")
    start_str = (target_dt - timedelta(days=5)).strftime("%Y-%m-%d")
    end_str = (target_dt + timedelta(days=3)).strftime("%Y-%m-%d")

    df_all, market, std_ticker = fetch_history_raw(symbol, tf_code="5m", start_dt=start_str, end_dt=end_str)
    market_label = "🇹🇼 台股" if market == "TW" else "🇺🇸 美股"

    if df_all.empty:
        return {
            "代號": std_ticker, "市場": market_label, "方向": side_tag, "1張所需資金": "-", "交易張數": "-",
            "進場評分": "-", "交易次數": 0, "淨損益金額": 0, "淨報酬率(%)": 0.0,
            "狀態與出場原因": "❌ 查無資料（請確認代號或日期）", "進出場明細": "-"
        }

    df_all = compute_indicators(df_all, market=market, tf_code="5m", vol_mult=vol_mult_req, star_score_thresh=min_quant_score)

    if market == "TW":
        prev_days_df = df_all[df_all["date"] < target_date_str]
        prev_close = float(prev_days_df["close"].iloc[-1]) if not prev_days_df.empty else None
        day_df = df_all[df_all["date"].str.startswith(target_date_str)].reset_index(drop=True)
    else:
        session_start = target_dt + timedelta(hours=20)
        session_end = target_dt + timedelta(days=1, hours=6)
        prev_days_df = df_all[df_all["dt"] < session_start]
        prev_close = float(prev_days_df["close"].iloc[-1]) if not prev_days_df.empty else None
        day_df = df_all[(df_all["dt"] >= session_start) & (df_all["dt"] <= session_end)].reset_index(drop=True)

    if len(day_df) < 6:
        return {
            "代號": std_ticker, "市場": market_label, "方向": side_tag, "1張所需資金": "-", "交易張數": "-",
            "進場評分": "-", "交易次數": 0, "淨損益金額": 0, "淨報酬率(%)": 0.0,
            "狀態與出場原因": "💤 當日休市或無分鐘資料", "進出場明細": "-"
        }

    day_open = float(day_df.iloc[0]["open"])
    if prev_close is None:
        prev_close = day_open

    lots_to_trade = max(1, int(default_lots)) if market == "TW" else max(1, int(us_notional_usd // day_open))
    shares_to_trade = lots_to_trade * 1000 if market == "TW" else lots_to_trade

    tp = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
    cum_vol = day_df["volume"].cumsum().replace(0, np.nan)
    day_df["intraday_vwap"] = ((tp * day_df["volume"]).cumsum() / cum_vol).ffill()
    day_df["vol_ma3"] = day_df["volume"].rolling(3).mean().shift(1)

    orb_bars = day_df.iloc[:3]
    orb_high = float(orb_bars["high"].max())
    orb_low = float(orb_bars["low"].min())
    open_gap_pct = ((day_open - prev_close) / prev_close) * 100

    total_bars = len(day_df)
    eod_exit_idx = max(4, total_bars - 2)

    in_pos = False
    entry_price, entry_time, entry_score, stop_price, extreme_price, breakeven_armed = 0.0, "", 0, 0.0, 0.0, False
    trades = []

    for i in range(3, total_bars):
        row = day_df.iloc[i]
        t_str = row["date"][-5:]
        price, open_p, high_p, low_p = float(row["close"]), float(row["open"]), float(row["high"]), float(row["low"])
        vol = float(row["volume"])
        vol_ma3 = float(row["vol_ma3"]) if pd.notna(row["vol_ma3"]) else vol
        vwap = float(row["intraday_vwap"])
        l_score, s_score = int(row["LONG_SCORE"]), int(row["SHORT_SCORE"])
        adx_val = float(row["ADX"])
        atr_val = float(row["ATR14"]) if pd.notna(row["ATR14"]) and row["ATR14"] > 0 else price * 0.01
        macd_dif, macd_dea = float(row["MACD_DIF"]), float(row["MACD_DEA"])

        if market == "TW":
            in_entry_window = ("09:15" <= t_str <= "13:15")
            is_eod_close = (i >= eod_exit_idx) or (t_str >= "13:25")
        else:
            in_entry_window = (3 <= i < total_bars - 3)
            is_eod_close = (i >= eod_exit_idx)

        if not in_pos and in_entry_window and len(trades) < max_trades_per_day:
            if is_long:
                if (price > orb_high and price > vwap and price > prev_close and (-1.5 <= open_gap_pct <= 5.0)
                        and price > open_p and vol >= vol_ma3 * vol_mult_req and l_score >= min_quant_score and adx_val >= min_adx):
                    in_pos, entry_price, entry_time, entry_score, extreme_price, breakeven_armed = True, price, t_str, l_score, price, False
                    stop_price = round(max(vwap * 0.994, entry_price - atr_val * 1.8, entry_price * 0.985), 2)
            else:
                if (price < orb_low and price < vwap and price < prev_close and (-5.0 <= open_gap_pct <= 1.5)
                        and price < open_p and vol >= vol_ma3 * vol_mult_req and s_score >= min_quant_score and adx_val >= min_adx):
                    in_pos, entry_price, entry_time, entry_score, extreme_price, breakeven_armed = True, price, t_str, s_score, price, False
                    stop_price = round(min(vwap * 1.006, entry_price + atr_val * 1.8, entry_price * 1.015), 2)

        elif in_pos:
            exit_price, exit_reason = None, ""
            if is_long:
                target_price = round(entry_price * (1 + take_profit_pct / 100.0), 2)
                if low_p <= stop_price:
                    exit_price, exit_reason = stop_price, ("🛡️ ATR移動鎖利/保本出場" if breakeven_armed else "🛑 嚴控停損出場")
                elif high_p >= target_price:
                    exit_price, exit_reason = target_price, f"🎯 達標停利 (+{take_profit_pct}%)"
                elif exit_on_vwap_break and price < vwap:
                    exit_price, exit_reason = price, "📉 跌破VWAP賣出"
                elif exit_on_macd_cross and (macd_dif < macd_dea):
                    exit_price, exit_reason = price, "📊 MACD死叉轉弱賣出"
                elif is_eod_close:
                    exit_price, exit_reason = price, "⏰ 尾盤強制平倉"
                else:
                    extreme_price = max(extreme_price, high_p)
                    gain_pct = ((extreme_price - entry_price) / entry_price) * 100
                    if not breakeven_armed and gain_pct >= breakeven_trigger_pct:
                        breakeven_armed = True
                        stop_price = max(stop_price, round(entry_price * 1.004, 2))
                    if use_atr_trailing and gain_pct >= 1.2:
                        stop_price = max(stop_price, round(extreme_price - atr_val * 1.3, 2))
            else:
                target_price = round(entry_price * (1 - take_profit_pct / 100.0), 2)
                if high_p >= stop_price:
                    exit_price, exit_reason = stop_price, ("🛡️ ATR空單移動鎖利/保本回補" if breakeven_armed else "🛑 空單觸及停損回補")
                elif low_p <= target_price:
                    exit_price, exit_reason = target_price, f"🎯 空單達標停利 (+{take_profit_pct}%)"
                elif exit_on_vwap_break and price > vwap:
                    exit_price, exit_reason = price, "📈 站回VWAP空單回補"
                elif exit_on_macd_cross and (macd_dif > macd_dea):
                    exit_price, exit_reason = price, "📊 MACD金叉轉強回補"
                elif is_eod_close:
                    exit_price, exit_reason = price, "⏰ 尾盤強制空單回補"
                else:
                    extreme_price = min(extreme_price, low_p)
                    gain_pct = ((entry_price - extreme_price) / entry_price) * 100
                    if not breakeven_armed and gain_pct >= breakeven_trigger_pct:
                        breakeven_armed = True
                        stop_price = min(stop_price, round(entry_price * 0.996, 2))
                    if use_atr_trailing and gain_pct >= 1.2:
                        stop_price = min(stop_price, round(extreme_price + atr_val * 1.3, 2))

            if exit_price is not None:
                if market == "TW":
                    buy_amt = (entry_price if is_long else exit_price) * shares_to_trade
                    sell_amt = (exit_price if is_long else entry_price) * shares_to_trade
                    buy_fee = max(math.floor(buy_amt * 0.001425 * fee_discount), min_fee_twd)
                    sell_fee = max(math.floor(sell_amt * 0.001425 * fee_discount), min_fee_twd)
                    tax = math.floor(sell_amt * 0.0015)
                    net_pnl = (sell_amt - buy_amt) - buy_fee - sell_fee - tax
                    actual_cost = entry_price * shares_to_trade
                else:
                    raw_diff = (exit_price - entry_price) if is_long else (entry_price - exit_price)
                    net_pnl = raw_diff * shares_to_trade * 32.5
                    actual_cost = entry_price * shares_to_trade * 32.5

                trades.append({
                    "進場時間": entry_time, "進場價": round(entry_price, 2),
                    "出場時間": t_str, "出場價": round(exit_price, 2),
                    "出場原因": exit_reason, "淨損益金額": int(round(net_pnl)),
                    "淨報酬率(%)": round((net_pnl / actual_cost) * 100, 2)
                })
                in_pos = False

    total_net_pnl = int(round(sum(t["淨損益金額"] for t in trades)))
    total_net_pct = round(sum(t["淨報酬率(%)"] for t in trades), 2)
    unit_label = f"{lots_to_trade} 張" if market == "TW" else f"{lots_to_trade} 股"
    cost_label = f"{int(round(day_open * 1000)):,} 元" if market == "TW" else f"{int(round(day_open * 32.5)):,} 元/股"
    detail_str = " ｜ ".join([f"{t['進場時間']}@{t['進場價']} -> {t['出場時間']}@{t['出場價']}" for t in trades]) if trades else "-"

    return {
        "代號": std_ticker, "市場": market_label, "方向": side_tag,
        "1張所需資金": cost_label, "交易張數": unit_label,
        "進場評分": f"{entry_score} 分" if trades else "-",
        "交易次數": len(trades), "淨損益金額": total_net_pnl, "淨報酬率(%)": total_net_pct,
        "狀態與出場原因": trades[-1]["出場原因"] if trades else f"⚪ 未達門檻（評分未滿 {min_quant_score} 分或 ADX<{min_adx:.0f}）",
        "進出場明細": detail_str
    }
