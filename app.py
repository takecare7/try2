import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta, timezone, date
import math

st.set_page_config(page_title="全球台美股多週期 K 線與當沖回測系統", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #0b0e14; color: #e0e3eb; }
    div[data-testid="stMetricValue"] { font-size: 1.25rem; color: #26a69a; }
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

TW_TZ = timezone(timedelta(hours=8))

# ==========================================
# 1. 跨市場多週期與指定時間段 K 線資料抓取 (台股 + 美股)
# ==========================================
@st.cache_data(ttl=120)
def fetch_universal_history_range(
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
        if start_dt and end_dt:
            return yf.download(ticker, start=start_dt, end=end_dt, interval=yf_interval, progress=False, auto_adjust=False)
        return yf.download(ticker, period=period, interval=yf_interval, progress=False, auto_adjust=False)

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
    df = df.set_index("dt")

    if tf_code == "3m":
        df = df.resample("3min").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }).dropna()

    df = df.reset_index()
    fmt = "%Y-%m-%d %H:%M" if tf_code != "1d" else "%Y-%m-%d"
    df["date"] = df["dt"].dt.strftime(fmt)
    df["open"] = df["Open"].astype(float)
    df["high"] = df["High"].astype(float)
    df["low"] = df["Low"].astype(float)
    df["close"] = df["Close"].astype(float)
    df["volume"] = df["Volume"].astype(float)
    return df[["dt", "date", "open", "high", "low", "close", "volume"]].dropna().reset_index(drop=True)

# ==========================================
# 2. 技術指標（VWAP 買賣雙向標記 ＋ ORB 突破 ＋ RSI 過熱出場）
# ==========================================
def compute_indicators(df: pd.DataFrame, market: str, vol_mult: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    df["vol_display"] = df["volume"] / 1000.0 if market == "TW" else df["volume"]
    df["MA5"] = df["close"].rolling(5).mean()
    df["MA10"] = df["close"].rolling(10).mean()
    df["MA20"] = df["close"].rolling(20).mean()
    df["MA60"] = df["close"].rolling(60).mean()
    df["VOL_MA5"] = df["vol_display"].rolling(5).mean()

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    df["VWAP"] = (tp * df["vol_display"]).rolling(20, min_periods=1).sum() / df["vol_display"].rolling(20, min_periods=1).sum().replace(0, np.nan)

    # 進場訊號 1：VWAP 帶量向上突破買點
    df["vwap_cross_up"] = (
        (df["close"] > df["VWAP"]) &
        (df["close"].shift(1) <= df["VWAP"].shift(1)) &
        (df["vol_display"] > df["VOL_MA5"] * 1.1)
    )

    # 出場訊號 1：跌破 VWAP 成本線轉弱賣點
    df["vwap_cross_down"] = (
        (df["close"] < df["VWAP"]) &
        (df["close"].shift(1) >= df["VWAP"].shift(1))
    )

    # 進場訊號 2：ORB 箱型壓縮爆量突破
    range_high = df["high"].rolling(8).max().shift(1)
    range_low = df["low"].rolling(8).min().shift(1)
    df["orb_breakout"] = (
        (((range_high - range_low) / range_low) < 0.08) &
        (df["close"] > range_high) &
        (df["close"] > df["open"]) &
        (df["vol_display"] > df["VOL_MA5"] * vol_mult)
    )

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

    # 出場訊號 2：RSI(14) 衝破 80 短線過熱獲利了結提示
    df["rsi_overbought_sell"] = (df["RSI"] >= 80) & (df["RSI"].shift(1) < 80)
    return df

def detect_zones(plot_df: pd.DataFrame, rr_ratio: float = 2.0):
    recent = plot_df.tail(50)
    latest = plot_df.iloc[-1]
    curr_close = latest["close"]
    atr = latest["ATR14"] if pd.notna(latest["ATR14"]) else curr_close * 0.01

    res_top = float(recent["high"].max())
    res_bottom = max(res_top - atr * 0.8, curr_close * 1.002) if res_top > curr_close else res_top * 1.01
    sup_bottom = float(plot_df.tail(25)["low"].min())
    sup_top = min(sup_bottom + atr * 0.8, curr_close * 0.998)

    recent_5_high = float(plot_df.tail(5)["high"].max())
    vwap_val = latest["VWAP"] if pd.notna(latest["VWAP"]) else curr_close
    ma20_val = latest["MA20"] if pd.notna(latest["MA20"]) else curr_close

    pred_entry = round(recent_5_high + atr * 0.15, 2) if curr_close >= vwap_val else round(max(vwap_val, ma20_val), 2)
    pred_stop = round(max(pred_entry - atr * 1.5, sup_bottom * 0.995), 2)
    risk = max(pred_entry - pred_stop, atr)
    pred_target = round(max(pred_entry + risk * rr_ratio, res_top), 2)

    return {
        "res_top": round(res_top, 2), "res_bottom": round(res_bottom, 2),
        "sup_top": round(sup_top, 2), "sup_bottom": round(sup_bottom, 2),
        "pred_entry": pred_entry, "pred_stop": pred_stop, "pred_target": pred_target
    }

# ==========================================
# 3. V4.0 當沖策略真實回測引擎（精算整張損益 ＋ VWAP 雙向出場）
# ==========================================
def backtest_v4_daytrade(
    symbol: str,
    target_date_str: str,
    unlimited_budget: bool = True,
    max_budget_twd: float = 500000.0,
    default_lots: int = 1,
    fee_discount: float = 0.28,
    min_fee_twd: int = 20,
    vol_mult_req: float = 1.5,
    cutoff_time: str = "10:45",
    breakeven_trigger_pct: float = 0.8,
    take_profit_pct: float = 1.8,
    exit_on_vwap_break: bool = True
) -> dict:
    target_dt = datetime.strptime(target_date_str, "%Y-%m-%d")
    start_str = (target_dt - timedelta(days=4)).strftime("%Y-%m-%d")
    end_str = (target_dt + timedelta(days=2)).strftime("%Y-%m-%d")

    df_all, market, std_ticker = fetch_universal_history_range(symbol, tf_code="5m", start_dt=start_str, end_dt=end_str)
    if df_all.empty:
        return {"symbol": symbol, "status": "無數據"}

    prev_days_df = df_all[df_all["date"] < target_date_str]
    prev_close = float(prev_days_df["close"].iloc[-1]) if not prev_days_df.empty else None

    day_df = df_all[df_all["date"].str.startswith(target_date_str)].reset_index(drop=True)
    if len(day_df) < 6:
        return {"symbol": std_ticker, "status": "當日休市或無分鐘資料"}

    day_open = float(day_df.iloc[0]["open"])
    if prev_close is None:
        prev_close = day_open

    if market == "TW":
        one_lot_price = day_open * 1000.0
        if unlimited_budget:
            lots_to_trade = default_lots
        else:
            affordable_lots = int(max_budget_twd // one_lot_price)
            if affordable_lots < 1:
                return {
                    "代號": std_ticker,
                    "市場": "🇹🇼 台股",
                    "1張所需資金": f"{int(round(one_lot_price)):,} 元",
                    "交易張數": "0 張 (超出自訂額度)",
                    "交易次數": 0,
                    "淨損益金額": 0,
                    "淨報酬率(%)": 0.0,
                    "狀態與出場原因": f"🚫 超過自訂額度上限（1張需 {int(round(one_lot_price)):,} 元）",
                    "進出場明細": "-"
                }
            lots_to_trade = affordable_lots
        shares_to_trade = lots_to_trade * 1000
    else:
        if unlimited_budget:
            shares_to_trade = max(1, int(10000 // day_open))
        else:
            usd_budget = max_budget_twd / 32.5
            shares_to_trade = int(usd_budget // day_open)
            if shares_to_trade < 1:
                return {
                    "代號": std_ticker,
                    "市場": "🇺🇸 美股",
                    "1張所需資金": f"{int(round(day_open * 32.5)):,} 元/股",
                    "交易張數": "0 股 (超出自訂額度)",
                    "交易次數": 0,
                    "淨損益金額": 0,
                    "淨報酬率(%)": 0.0,
                    "狀態與出場原因": f"🚫 超過自訂額度上限（1股需 {int(round(day_open * 32.5)):,} 元）",
                    "進出場明細": "-"
                }
        lots_to_trade = shares_to_trade

    tp = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
    cum_vol = day_df["volume"].cumsum().replace(0, np.nan)
    day_df["intraday_vwap"] = ((tp * day_df["volume"]).cumsum() / cum_vol).ffill()
    day_df["vol_ma3"] = day_df["volume"].rolling(3).mean().shift(1)

    orb_bars = day_df.iloc[:3]
    orb_high = float(orb_bars["high"].max())
    open_gap_pct = ((day_open - prev_close) / prev_close) * 100

    in_pos = False
    entry_price = 0.0
    entry_time = ""
    stop_price = 0.0
    peak_price = 0.0
    breakeven_armed = False
    trades = []

    for i in range(3, len(day_df)):
        row = day_df.iloc[i]
        t_str = row["date"][-5:]
        price = float(row["close"])
        open_p = float(row["open"])
        high_p = float(row["high"])
        low_p = float(row["low"])
        vol = float(row["volume"])
        vol_ma3 = float(row["vol_ma3"]) if pd.notna(row["vol_ma3"]) else vol
        vwap = float(row["intraday_vwap"])

        if not in_pos and ("09:15" <= t_str <= cutoff_time):
            if not unlimited_budget and market == "TW" and (price * 1000.0 > max_budget_twd):
                continue

            cond_orb = price > orb_high
            cond_vwap = price > vwap
            cond_trend = price > prev_close and open_gap_pct < 4.5
            cond_vol_candle = (price > open_p) and (vol >= vol_ma3 * vol_mult_req)

            if cond_orb and cond_vwap and cond_trend and cond_vol_candle:
                in_pos = True
                entry_price = price
                entry_time = t_str
                peak_price = price
                breakeven_armed = False
                stop_price = round(max(vwap * 0.994, entry_price * 0.990), 2)

        elif in_pos:
            peak_price = max(peak_price, high_p)
            max_gain_pct = ((peak_price - entry_price) / entry_price) * 100

            if not breakeven_armed and max_gain_pct >= breakeven_trigger_pct:
                breakeven_armed = True
                stop_price = max(stop_price, round(entry_price * 1.0035, 2))

            if max_gain_pct >= 1.2:
                stop_price = max(stop_price, round(peak_price * 0.995, 2))

            target_price = round(entry_price * (1 + take_profit_pct / 100.0), 2)
            exit_price = None
            exit_reason = ""

            if high_p >= target_price:
                exit_price = target_price
                exit_reason = f"🎯 達標停利 (+{take_profit_pct}%)"
            elif exit_on_vwap_break and price < vwap:
                exit_price = price
                exit_reason = "📉 跌破VWAP賣出"
            elif low_p <= stop_price:
                exit_price = stop_price
                exit_reason = "🛡️ 保本/移動鎖利出場" if breakeven_armed else "🛑 嚴控停損出場"
            elif i == len(day_df) - 1 or t_str >= "13:25":
                exit_price = price
                exit_reason = "⏰ 尾盤平倉"

            if exit_price is not None:
                if market == "TW":
                    buy_amt = entry_price * shares_to_trade
                    sell_amt = exit_price * shares_to_trade
                    buy_fee = max(math.floor(buy_amt * 0.001425 * fee_discount), min_fee_twd)
                    sell_fee = max(math.floor(sell_amt * 0.001425 * fee_discount), min_fee_twd)
                    daytrade_tax = math.floor(sell_amt * 0.0015)
                    net_pnl = (sell_amt - buy_amt) - buy_fee - sell_fee - daytrade_tax
                    actual_cost = buy_amt
                else:
                    buy_amt_twd = entry_price * shares_to_trade * 32.5
                    sell_amt_twd = exit_price * shares_to_trade * 32.5
                    net_pnl = (sell_amt_twd - buy_amt_twd)
                    actual_cost = buy_amt_twd

                net_ret_pct = (net_pnl / actual_cost) * 100
                trades.append({
                    "進場時間": entry_time,
                    "進場價": round(entry_price, 2),
                    "出場時間": t_str,
                    "出場價": round(exit_price, 2),
                    "出場原因": exit_reason,
                    "淨損益金額": int(round(net_pnl)),
                    "淨報酬率(%)": round(net_ret_pct, 2)
                })
                in_pos = False

    total_net_pnl = int(round(sum(t["淨損益金額"] for t in trades)))
    total_net_pct = round(sum(t["淨報酬率(%)"] for t in trades), 2)
    unit_label = f"{lots_to_trade} 張" if market == "TW" else f"{lots_to_trade} 股"
    cost_label = f"{int(round(day_open * 1000)):,} 元" if market == "TW" else f"{int(round(day_open * 32.5)):,} 元/股"

    return {
        "代號": std_ticker,
        "市場": "🇹🇼 台股" if market == "TW" else "🇺🇸 美股",
        "1張所需資金": cost_label,
        "交易張數": unit_label,
        "交易次數": len(trades),
        "淨損益金額": total_net_pnl,
        "淨報酬率(%)": total_net_pct,
        "狀態與出場原因": trades[-1]["出場原因"] if trades else "⚪ 盤中無符合突破訊號",
        "進出場明細": f"{trades[0]['進場時間']}@{trades[0]['進場價']} -> {trades[0]['出場時間']}@{trades[0]['出場價']}" if trades else "-"
    }

# ==========================================
# 4. 純淨雙頁側邊欄導航選單（移除推播模組）
# ==========================================
st.sidebar.title("🌐 量化看盤與回測中心")

app_mode = st.sidebar.radio(
    "選擇功能頁面",
    [
        "📈 多週期 K 線看盤（買賣雙向標記）",
        "📊 V4.0 當沖策略回測（精算整張損益）"
    ],
    index=0
)

st.sidebar.markdown("---")

with st.sidebar.expander("📐 K 線圖表買賣標記與色系", expanded=True):
    color_style = st.radio("K 線漲跌配色", ["台股慣例（紅漲綠跌）", "美股慣例（綠漲紅跌）"], index=0)
    show_zones = st.checkbox("顯示壓力區與支撐區（色帶）", value=True)
    show_predictions = st.checkbox("顯示進/出場預測點位線", value=True)
    show_vwap = st.checkbox("顯示 VWAP 成本線與買點 (VWAP買)", value=True)
    show_vwap_sell = st.checkbox("顯示 VWAP 跌破賣點 (VWAP賣)", value=True)
    show_orb = st.checkbox("顯示 ORB 區間突破買點", value=True)
    show_rsi_sell = st.checkbox("顯示 RSI > 80 過熱賣點提示", value=True)
    vol_mult = st.slider("突破成交量倍數", min_value=1.0, max_value=3.0, value=1.5, step=0.1)
    rr_ratio = st.slider("停利風險報酬比 (1:N)", min_value=1.5, max_value=4.0, value=2.0, step=0.5)

with st.sidebar.expander("💰 回測資金與額度模式設定", expanded=True):
    budget_mode = st.radio(
        "資金計算模式",
        [
            "🔓 不限本金（每檔自動以整張計算）",
            "🛡️ 自訂額度上限（防呆過濾超額股）"
        ],
        index=0
    )
    unlimited_flag = (budget_mode == "🔓 不限本金（每檔自動以整張計算）")
    if unlimited_flag:
        default_lots_input = st.number_input("每檔預設模擬張數 (張)", min_value=1, max_value=50, value=1, step=1)
        global_budget = 999999999.0
    else:
        default_lots_input = 1
        global_budget = float(st.number_input("單筆最高交割額度 (新台幣)", min_value=10000, max_value=100000000, value=500000, step=50000))

# ==========================================
# 模式 0：多週期 K 線看盤（買賣雙向標記）
# ==========================================
if app_mode == "📈 多週期 K 線看盤（買賣雙向標記）":
    st.subheader("📈 全球台美股多週期 K 線（進場買點 ＋ 出場賣點雙向標記）")

    col1, col2, col3, col4 = st.columns([1.2, 1.3, 1.3, 1.2])
    with col1:
        user_symbol = st.text_input("🔎 股票代號 (台/美股)", value="2330", help="台股輸入如 2330、0050；美股輸入如 NVDA、TSLA").strip()
    with col2:
        tf_options = {
            "5分K (當沖主力)": "5m",
            "1分K (極短線)": "1m",
            "3分K (轉折常用)": "3m",
            "15分K (盤中波段)": "15m",
            "30分K (半小時線)": "30m",
            "60分K (小時線)": "60m",
            "日K線 (中長線)": "1d"
        }
        selected_tf_label = st.selectbox("⏱️ K 線週期", list(tf_options.keys()), index=0)
        tf_code = tf_options[selected_tf_label]
    with col3:
        range_presets = {
            "近 5 日": "5d",
            "近 1 日 (今日)": "1d",
            "近 2 日": "2d",
            "近 1 個月": "1mo",
            "近 3 個月": "3mo",
            "近 1 年": "1y",
            "📅 自訂日期範圍": "custom"
        }
        selected_range_label = st.selectbox("🗓️ 查看時間段", list(range_presets.keys()), index=0)
        range_mode = range_presets[selected_range_label]
    with col4:
        max_bars = st.selectbox("📊 畫面顯示根數", [80, 120, 200, 300, 500], index=2)

    start_str, end_str, period_param = None, None, range_mode
    if range_mode == "custom":
        d_col1, d_col2, d_col3 = st.columns([1, 1, 2])
        today_d = datetime.now(TW_TZ).date()
        default_start = today_d - timedelta(days=5 if tf_code != "1d" else 90)
        with d_col1:
            start_d = st.date_input("開始日期", value=default_start, max_value=today_d)
        with d_col2:
            end_d = st.date_input("結束日期", value=today_d, min_value=start_d, max_value=today_d)
        start_str = start_d.strftime("%Y-%m-%d")
        end_str = (end_d + timedelta(days=1)).strftime("%Y-%m-%d")
    else:
        if tf_code == "1d" and range_mode in ["1d", "2d", "5d"]:
            period_param = "3mo"
        elif tf_code in ["1m", "3m"] and range_mode in ["1mo", "3mo", "1y"]:
            period_param = "5d"
        elif tf_code in ["5m", "15m", "30m"] and range_mode in ["3mo", "1y"]:
            period_param = "1mo"

    with st.spinner(f"載入 {user_symbol.upper()} 【{selected_tf_label}】 行情中..."):
        df_raw, market, std_ticker = fetch_universal_history_range(
            user_symbol, tf_code=tf_code, start_dt=start_str, end_dt=end_str, period=period_param
        )

    if df_raw.empty or len(df_raw) < 2:
        st.error(f"查無 `{user_symbol}` 在此時間段的資料，請調整條件後重試。")
        st.stop()

    df = compute_indicators(df_raw, market=market, vol_mult=vol_mult)
    plot_df = df.tail(max_bars).reset_index(drop=True)
    levels = detect_zones(plot_df, rr_ratio=rr_ratio)

    latest = plot_df.iloc[-1]
    prev = plot_df.iloc[-2]
    chg = latest["close"] - prev["close"]
    pct = (chg / prev["close"]) * 100
    currency = "TWD" if market == "TW" else "USD"

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(f"最新價 ({std_ticker})", f"{latest['close']:.2f} {currency}", f"{chg:+.2f} ({pct:+.2f}%)")
    m2.metric("VWAP 成本", f"{latest['VWAP']:.2f}", "站上VWAP(偏多)" if latest["close"] >= latest["VWAP"] else "跌破VWAP(偏空)")
    m3.metric("區間壓力帶", f"{levels['res_bottom']} ~ {levels['res_top']}")
    m4.metric("🎯 突破進場", f"{levels['pred_entry']}")
    m5.metric("💰 目標停利", f"{levels['pred_target']}")
    m6.metric("🛡️ 防守停損", f"{levels['pred_stop']}")

    up_color = "#ef5350" if color_style == "台股慣例（紅漲綠跌）" else "#26a69a"
    down_color = "#26a69a" if color_style == "台股慣例（紅漲綠跌）" else "#ef5350"

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.66, 0.17, 0.17],
        subplot_titles=(f"{std_ticker} 【{selected_tf_label}】 ({plot_df['date'].iloc[0]} ~ {plot_df['date'].iloc[-1]})", "成交量", "RSI (14)")
    )

    fig.add_trace(go.Candlestick(
        x=plot_df["date"], open=plot_df["open"], high=plot_df["high"],
        low=plot_df["low"], close=plot_df["close"],
        increasing_line_color=up_color, decreasing_line_color=down_color, name="K線"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA5"], line=dict(color="#ffd54f", width=1), name="MA5"), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA20"], line=dict(color="#4fc3f7", width=1.2), name="MA20"), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA60"], line=dict(color="#ba68c8", width=1.4), name="MA60"), row=1, col=1)

    if show_vwap:
        fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["VWAP"], line=dict(color="#ff9800", width=2), name="VWAP成本線"), row=1, col=1)
        vwap_pts = plot_df[plot_df["vwap_cross_up"]]
        fig.add_trace(go.Scatter(
            x=vwap_pts["date"], y=vwap_pts["low"] * 0.996, mode="markers+text",
            marker=dict(symbol="triangle-up", size=10, color="#ff5252"),
            text=["VWAP買"] * len(vwap_pts), textposition="bottom center",
            textfont=dict(color="#ff8a80", size=10), name="VWAP突破買點"
        ), row=1, col=1)

    if show_vwap_sell:
        vwap_sell_pts = plot_df[plot_df["vwap_cross_down"]]
        fig.add_trace(go.Scatter(
            x=vwap_sell_pts["date"], y=vwap_sell_pts["high"] * 1.004, mode="markers+text",
            marker=dict(symbol="triangle-down", size=10, color="#00e676"),
            text=["VWAP賣"] * len(vwap_sell_pts), textposition="top center",
            textfont=dict(color="#69f0ae", size=10), name="跌破VWAP賣點"
        ), row=1, col=1)

    if show_orb:
        orb_pts = plot_df[plot_df["orb_breakout"]]
        fig.add_trace(go.Scatter(
            x=orb_pts["date"], y=orb_pts["high"] * 1.007, mode="markers+text",
            marker=dict(symbol="star", size=10, color="#00e5ff"),
            text=["ORB突破"] * len(orb_pts), textposition="top center", name="ORB突破買點"
        ), row=1, col=1)

    if show_rsi_sell:
        rsi_pts = plot_df[plot_df["rsi_overbought_sell"]]
        fig.add_trace(go.Scatter(
            x=rsi_pts["date"], y=rsi_pts["high"] * 1.009, mode="markers+text",
            marker=dict(symbol="triangle-down", size=9, color="#e040fb"),
            text=["RSI過熱賣"] * len(rsi_pts), textposition="top center",
            textfont=dict(color="#ea80fc", size=10), name="RSI>80過熱賣點"
        ), row=1, col=1)

    if show_zones:
        fig.add_hrect(y0=levels["res_bottom"], y1=levels["res_top"], fillcolor="rgba(239,83,80,0.16)", line_width=0, annotation_text="壓力區", row=1, col=1)
        fig.add_hrect(y0=levels["sup_bottom"], y1=levels["sup_top"], fillcolor="rgba(38,166,154,0.16)", line_width=0, annotation_text="支撐區", row=1, col=1)

    if show_predictions:
        fig.add_hline(y=levels["pred_target"], line_dash="dash", line_color="#00e676", annotation_text=f"停利 {levels['pred_target']}", row=1, col=1)
        fig.add_hline(y=levels["pred_entry"], line_dash="dot", line_color="#29b6f6", annotation_text=f"進場 {levels['pred_entry']}", row=1, col=1)
        fig.add_hline(y=levels["pred_stop"], line_dash="dash", line_color="#ff5252", annotation_text=f"停損 {levels['pred_stop']}", row=1, col=1)

    vol_colors = [up_color if c >= o else down_color for c, o in zip(plot_df["close"], plot_df["open"])]
    fig.add_trace(go.Bar(x=plot_df["date"], y=plot_df["vol_display"], marker_color=vol_colors, name="成交量"), row=2, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["RSI"], line=dict(color="#ffa726", width=1.3), name="RSI(14)"), row=3, col=1)
    fig.add_hline(y=80, line_dash="dash", line_color="rgba(224,64,251,0.5)", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(38,166,154,0.4)", row=3, col=1)

    fig.update_layout(
        height=760, template="plotly_dark", xaxis_rangeslider_visible=False,
        hovermode="x unified", margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0)
    )
    fig.update_xaxes(type="category", nticks=10)
    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 模式 1：V4.0 當沖策略真實回測
# ==========================================
else:
    st.subheader("📊 V4.0 當沖策略真實回測（含跌破 VWAP 出場 ＋ 整張現金損益精算）")

    b_col1, b_col2, b_col3, b_col4 = st.columns([1.1, 2.1, 0.9, 0.9])
    with b_col1:
        bt_date = st.date_input("選擇回測日期", value=date(2026, 12, 24))
    with b_col2:
        bt_symbols_str = st.text_input(
            "回測股票代號清單（台股或美股皆可，逗號分隔）",
            value="2330, 2317, 2454, 2382, 3231, 2603, 3017, 2303, 2881, 0050"
        )
    with b_col3:
        fee_disc = st.number_input("手續費折數", min_value=0.1, max_value=1.0, value=0.28, step=0.05)
    with b_col4:
        min_fee_val = st.number_input("最低手續費(元)", min_value=1, max_value=20, value=20, step=1)

    p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([1, 1, 1, 1, 1.1])
    with p_col1:
        v2_vol_mult = st.slider("突破爆量倍數門檻", min_value=1.0, max_value=3.0, value=1.5, step=0.1)
    with p_col2:
        v2_cutoff = st.selectbox("最晚進場時間", ["10:15", "10:30", "10:45", "11:30", "13:00"], index=2)
    with p_col3:
        v2_be_pct = st.slider("啟動保本門檻 (%)", min_value=0.4, max_value=1.5, value=0.8, step=0.1)
    with p_col4:
        v2_tp_pct = st.slider("固定停利目標 (%)", min_value=1.0, max_value=4.0, value=1.8, step=0.2)
    with p_col5:
        vwap_exit_flag = st.checkbox("跌破 VWAP 立即出場", value=True)

    if st.button("🚀 開始執行真實整張回測", type="primary"):
        syms = [s.strip() for s in bt_symbols_str.split(",") if s.strip()]
        target_str = bt_date.strftime("%Y-%m-%d")
        bt_results = []
        bar = st.progress(0)

        for idx, sym in enumerate(syms):
            res = backtest_v4_daytrade(
                sym, target_str,
                unlimited_budget=unlimited_flag,
                max_budget_twd=global_budget,
                default_lots=int(default_lots_input),
                fee_discount=fee_disc,
                min_fee_twd=int(min_fee_val),
                vol_mult_req=v2_vol_mult,
                cutoff_time=v2_cutoff,
                breakeven_trigger_pct=v2_be_pct,
                take_profit_pct=v2_tp_pct,
                exit_on_vwap_break=vwap_exit_flag
            )
            if "淨損益金額" in res:
                bt_results.append(res)
            bar.progress((idx + 1) / len(syms))
        bar.empty()

        if bt_results:
            res_df = pd.DataFrame(bt_results)
            triggered_df = res_df[res_df["交易次數"] > 0]
            win_count = len(triggered_df[triggered_df["淨損益金額"] > 0])
            loss_count = len(triggered_df[triggered_df["淨損益金額"] < 0])
            total_trades = len(triggered_df)
            win_rate = (win_count / total_trades * 100) if total_trades > 0 else 0.0

            total_pnl = int(triggered_df["淨損益金額"].sum()) if total_trades > 0 else 0
            gross_profit = int(triggered_df[triggered_df["淨損益金額"] > 0]["淨損益金額"].sum()) if win_count > 0 else 0
            gross_loss = int(triggered_df[triggered_df["淨損益金額"] < 0]["淨損益金額"].sum()) if loss_count > 0 else 0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("💰 當日實拿總淨損益", f"{total_pnl:+,} 元", "已扣稅費與手續費")
            k2.metric("📈 總獲利 / 📉 總虧損", f"+{gross_profit:,} 元", f"{gross_loss:,} 元")
            k3.metric("🎯 實際成交勝率", f"{win_rate:.1f}%", f"{win_count} 勝 / {loss_count} 敗（共 {total_trades} 筆）")
            mode_desc = f"不限本金（每檔 {int(default_lots_input)} 張）" if unlimited_flag else f"上限 {int(global_budget):,} 元"
            k4.metric("⚙️ 資金計算模式", mode_desc, f"回測日：{target_str}")

            display_df = res_df.copy()
            display_df["實際損益金額"] = display_df["淨損益金額"].apply(lambda x: f"{x:+,} 元" if x != 0 else "0 元")
            display_df = display_df[["代號", "市場", "1張所需資金", "交易張數", "實際損益金額", "淨報酬率(%)", "狀態與出場原因", "進出場明細"]]
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        else:
            st.warning(f"查無 {target_str} 的分鐘級交易資料，請確認該日是否為開盤交易日。")
