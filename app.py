import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta, date
from quant_engine import (
    TW_TZ,
    get_now_tw_str,
    fetch_twse_top25_raw,
    fetch_swing_institutional_chips,
    fetch_history_raw,
    compute_indicators,
    detect_zones,
    scan_realtime_swing_signals,
    run_backtest_single
)

st.set_page_config(page_title="全球台美股 V9.0 多空雙向與波段籌碼系統", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #0b0e14; color: #e0e3eb; }
div[data-testid="stMetricValue"] { font-size: 1.2rem; color: #26a69a; }
.block-container { padding-top: 1.2rem; padding-bottom: 1rem; }
.score-banner {
    background: linear-gradient(90deg, #161b26 0%, #1e2536 100%);
    border: 1px solid #2e374d;
    border-radius: 8px;
    padding: 12px 18px;
    margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=15)
def get_top25_cached(mode: str):
    return fetch_twse_top25_raw(mode=mode)

@st.cache_data(ttl=30)
def get_swing_chips_cached():
    return fetch_swing_institutional_chips()

@st.cache_data(ttl=15)
def get_history_cached(symbol: str, tf_code: str, start_dt: str, end_dt: str, period: str):
    return fetch_history_raw(symbol=symbol, tf_code=tf_code, start_dt=start_dt, end_dt=end_dt, period=period)

top_l, top_r = st.columns([3.2, 1.0])
with top_l:
    st.caption(f"🕒 系統目前台灣時間：`{get_now_tw_str()}` ｜ 資料自動每 15 秒同步最新報價")
with top_r:
    if st.button("🔄 強制刷新最新即時數據", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

st.sidebar.title("🌐 V9.0 多空量化中心")
app_mode = st.sidebar.radio(
    "選擇功能頁面",
    [
        "📈 多週期 K 線看盤（黃買/灰賣星星）",
        "📡 即時買入/賣空與波段主力雷達",
        "📊 V9.0 多空雙向當沖策略回測",
        "🔥 盤中即時熱門 25 強掃描器"
    ],
    index=0
)

st.sidebar.markdown("---")
trade_direction = st.sidebar.radio(
    "🧭 操作方向模式（看盤與回測連動）",
    ["📈 做多 (Long / 順勢買進)", "📉 賣空 (Short / 弱勢放空)"],
    index=0
)

with st.sidebar.expander("📐 K 線圖表指標與星星標記開關", expanded=True):
    color_style = st.radio("K 線漲跌配色", ["台股慣例（紅漲綠跌）", "美股慣例（綠漲紅跌）"], index=0)
    show_star_signals = st.checkbox("⭐ 顯示建議買入(黃) / 建議賣空(灰)星星", value=True)
    show_zones = st.checkbox("顯示壓力區與支撐區（色帶）", value=True)
    show_predictions = st.checkbox("顯示進/出場預測點位線", value=True)
    show_bb = st.checkbox("顯示布林通道（Bollinger Bands）", value=True)
    show_vwap = st.checkbox("顯示 VWAP 成本線", value=True)

with st.sidebar.expander("🎛️ 進階量化模型參數微調", expanded=False):
    star_thresh_val = st.slider("⭐ 星星進場綜合評分門檻 (分)", 50, 95, 70, 5)
    vol_mult = st.slider("突破/跌破成交量放大倍數", 1.0, 3.0, 1.5, 0.1)
    rsi_sell_val = st.slider("RSI 過熱警戒門檻", 70, 90, 80, 5)
    rsi_buy_val = st.slider("RSI 超賣警戒門檻", 10, 35, 25, 5)
    bb_std_val = st.slider("布林通道標準差倍數", 1.5, 3.0, 2.0, 0.5)
    rr_ratio = st.slider("停利風險報酬比 (1:N)", 1.5, 4.0, 2.0, 0.5)

with st.sidebar.expander("📦 回測模擬部位設定", expanded=False):
    default_lots_input = st.number_input("台股每檔模擬張數 (張)", 1, 50, 1, 1)
    us_notional_input = st.number_input("美股每檔模擬金額 (USD)", 1000, 100000, 10000, 1000)

if app_mode == "📈 多週期 K 線看盤（黃買/灰賣星星）":
    is_long_mode = ("做多" in trade_direction)
    mode_txt = "📈 做多模式" if is_long_mode else "📉 賣空模式"
    st.subheader(f"📈 全球台美股多週期 K 線（{mode_txt} ＋ 🟡建議買 / ⚪建議賣空）")
    default_sym = st.session_state.get("selected_symbol", "2330")

    col1, col2, col3, col4 = st.columns([1.2, 1.3, 1.3, 1.2])
    with col1:
        user_symbol = st.text_input("🔎 股票代號 (台/美股)", value=default_sym).strip()
    with col2:
        tf_options = {
            "5分K (當沖主力)": "5m", "1分K (極短線)": "1m", "3分K (轉折常用)": "3m",
            "15分K (波段主力)": "15m", "30分K (半小時線)": "30m", "60分K (波段小時線)": "60m", "日K線 (中長線)": "1d"
        }
        selected_tf_label = st.selectbox("⏱️ K 線週期", list(tf_options.keys()), index=0)
        tf_code = tf_options[selected_tf_label]
    with col3:
        range_presets = {
            "近 5 日": "5d", "近 1 日 (今日)": "1d", "近 2 日": "2d",
            "近 1 個月": "1mo", "近 3 個月": "3mo", "近 1 年": "1y", "📅 自訂日期範圍": "custom"
        }
        selected_range_label = st.selectbox("🗓️ 查看時間段", list(range_presets.keys()), index=0)
        range_mode = range_presets[selected_range_label]
    with col4:
        max_bars = st.selectbox("📊 畫面顯示根數", [80, 120, 200, 300, 500], index=2)

    start_str, end_str, period_param = None, None, range_mode
    if range_mode == "custom":
        d_col1, d_col2, _ = st.columns([1, 1, 2])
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

    with st.spinner(f"正在同步 {user_symbol.upper()} 最新報價與指標..."):
        df_raw, market, std_ticker = get_history_cached(user_symbol, tf_code, start_str, end_str, period_param)

    if df_raw.empty or len(df_raw) < 2:
        st.error(f"查無 `{user_symbol}` 在此時間段的資料，請確認代號或點擊上方強制刷新重試。")
        st.stop()

    df = compute_indicators(
        df_raw, market=market, tf_code=tf_code, vol_mult=vol_mult,
        rsi_sell_thresh=rsi_sell_val, rsi_buy_thresh=rsi_buy_val,
        bb_std=bb_std_val, star_score_thresh=star_thresh_val
    )
    plot_df = df.tail(max_bars).reset_index(drop=True)
    levels = detect_zones(plot_df, trade_side=trade_direction, rr_ratio=rr_ratio)

    latest, prev = plot_df.iloc[-1], plot_df.iloc[-2]
    chg = latest["close"] - prev["close"]
    pct = (chg / prev["close"]) * 100
    currency = "TWD" if market == "TW" else "USD"
    active_score = int(latest["LONG_SCORE"]) if is_long_mode else int(latest["SHORT_SCORE"])
    score_title = "多頭動能評分" if is_long_mode else "空頭下殺評分"

    if active_score >= 80:
        verdict = "🔥 極強勢多頭共振（建議順勢做多）" if is_long_mode else "🔥 極強勢空頭下殺共振（建議順勢放空）"
        score_color = "#ffd740" if is_long_mode else "#b0bec5"
    elif active_score >= 60:
        verdict = "📈 偏多格局（站穩均線與成本線之上）" if is_long_mode else "📉 偏空格局（受壓於均線與成本線之下）"
        score_color = "#ff9800"
    elif active_score >= 40:
        verdict = "⏳ 多空震盪整理（建議觀望等待方向）"
        score_color = "#90caf9"
    else:
        verdict = "📉 多方力道疲弱（不建議追多）" if is_long_mode else "📈 空方力道轉弱（慎防軋空反彈）"
        score_color = "#26a69a"

    st.markdown(f"""
    <div class="score-banner">
        <span style="font-size:1.1rem; font-weight:bold;">🤖 V9.0 {score_title}：<span style="color:{score_color}; font-size:1.35rem;">{active_score} / 100 分</span></span>
        &nbsp;&nbsp;｜&nbsp;&nbsp;<span>{verdict}</span>
        &nbsp;&nbsp;｜&nbsp;&nbsp;<span style="color:#80cbc4;">最新 K 棒時間：{latest['date']}</span><br>
        <small style="color:#9aa5b1;">
            因子拆解：VWAP({'站上' if latest['close']>latest['VWAP'] else '跌破'}) ｜
            ADX趨勢：{latest['ADX']:.1f} ｜ KD：K{latest['K']:.0f}/D{latest['D']:.0f} ｜ RSI(14)：{latest['RSI']:.1f}
        </small>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(f"最新價 ({std_ticker})", f"{latest['close']:.2f} {currency}", f"{chg:+.2f} ({pct:+.2f}%)")
    m2.metric("當日累計 VWAP", f"{latest['VWAP']:.2f}")
    m3.metric("RSI(14) 強弱指數", f"{latest['RSI']:.1f}")
    m4.metric("🟡 建議買入價" if is_long_mode else "⚪ 建議放空價", f"{levels['pred_entry']}")
    m5.metric("🎯 目標停利價", f"{levels['pred_target']}")
    m6.metric("🛡️ 防守停損價", f"{levels['pred_stop']}")

    up_color = "#ef5350" if color_style == "台股慣例（紅漲綠跌）" else "#26a69a"
    down_color = "#26a69a" if color_style == "台股慣例（紅漲綠跌）" else "#ef5350"

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025,
        row_heights=[0.54, 0.14, 0.16, 0.16],
        subplot_titles=(
            f"{std_ticker} 【{selected_tf_label}】 K線（🟡黃星=建議買 / ⚪灰星=建議賣空）",
            "成交量", "MACD (12, 26, 9) 動能指標", "RSI (14) 相對強弱指標"
        )
    )

    fig.add_trace(go.Candlestick(
        x=plot_df["date"], open=plot_df["open"], high=plot_df["high"], low=plot_df["low"], close=plot_df["close"],
        increasing_line_color=up_color, decreasing_line_color=down_color, name="K線"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA5"], line=dict(color="#ffd54f", width=1), name="MA5"), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA10"], line=dict(color="#81d4fa", width=1), name="MA10"), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA20"], line=dict(color="#29b6f6", width=1.2), name="MA20"), row=1, col=1)

    if show_bb:
        fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["BB_UPPER"], line=dict(color="rgba(186,104,200,0.6)", width=1, dash="dot"), name="布林上軌"), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["BB_LOWER"], line=dict(color="rgba(186,104,200,0.6)", width=1, dash="dot"), fill="tonexty", fillcolor="rgba(186,104,200,0.06)", name="布林下軌"), row=1, col=1)

    if show_vwap:
        fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["VWAP"], line=dict(color="#ff9800", width=2), name="VWAP成本線"), row=1, col=1)

    if show_star_signals:
        buy_pts = plot_df[plot_df["STAR_BUY"]]
        fig.add_trace(
            go.Scatter(
                x=buy_pts["date"],
                y=buy_pts["low"] * 0.994,
                mode="markers+text",
                marker=dict(symbol="star", size=14, color="#ffd740", line=dict(width=1, color="#ffffff")),
                text=["建議買"] * len(buy_pts),
                textposition="bottom center",
                textfont=dict(color="#ffd740", size=10),
                name="⭐ 建議買入 (黃)"
            ),
            row=1, col=1
        )

        sell_pts = plot_df[plot_df["STAR_SELL"]]
        fig.add_trace(
            go.Scatter(
                x=sell_pts["date"],
                y=sell_pts["high"] * 1.006,
                mode="markers+text",
                marker=dict(symbol="star", size=14, color="#b0bec5", line=dict(width=1, color="#ffffff")),
                text=["建議賣/空"] * len(sell_pts),
                textposition="top center",
                textfont=dict(color="#cfd8dc", size=10),
                name="⭐ 建議賣/空 (灰)"
            ),
            row=1, col=1
        )

    if show_zones:
        fig.add_hrect(y0=levels["res_bottom"], y1=levels["res_top"], fillcolor="rgba(239,83,80,0.14)", line_width=0, annotation_text="壓力區", row=1, col=1)
        fig.add_hrect(y0=levels["sup_bottom"], y1=levels["sup_top"], fillcolor="rgba(38,166,154,0.14)", line_width=0, annotation_text="支撐區", row=1, col=1)

    if show_predictions:
        fig.add_hline(y=levels["pred_target"], line_dash="dash", line_color="#00e676", annotation_text=f"停利 {levels['pred_target']}", row=1, col=1)
        fig.add_hline(y=levels["pred_entry"], line_dash="dot", line_color="#ffd740" if is_long_mode else "#b0bec5", annotation_text=f"{'買進' if is_long_mode else '放空'} {levels['pred_entry']}", row=1, col=1)
        fig.add_hline(y=levels["pred_stop"], line_dash="dash", line_color="#ff5252", annotation_text=f"停損 {levels['pred_stop']}", row=1, col=1)

    vol_colors = [up_color if c >= o else down_color for c, o in zip(plot_df["close"], plot_df["open"])]
    fig.add_trace(go.Bar(x=plot_df["date"], y=plot_df["vol_display"], marker_color=vol_colors, name="成交量"), row=2, col=1)

    macd_colors = [up_color if h >= 0 else down_color for h in plot_df["MACD_HIST"]]
    fig.add_trace(go.Bar(x=plot_df["date"], y=plot_df["MACD_HIST"], marker_color=macd_colors, name="MACD柱"), row=3, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MACD_DIF"], line=dict(color="#ffd54f", width=1.2), name="DIF快線"), row=3, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MACD_DEA"], line=dict(color="#4fc3f7", width=1.2), name="DEA慢線"), row=3, col=1)

    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["RSI"], line=dict(color="#ffa726", width=1.5), name="RSI(14)"), row=4, col=1)
    fig.add_hline(y=rsi_sell_val, line_dash="dash", line_color="rgba(224,64,251,0.5)", row=4, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="rgba(255,255,255,0.25)", row=4, col=1)
    fig.add_hline(y=rsi_buy_val, line_dash="dash", line_color="rgba(38,166,154,0.5)", row=4, col=1)
    fig.update_yaxes(range=[0, 100], row=4, col=1)

    fig.update_layout(
        height=920,
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0)
    )
    fig.update_xaxes(type="category", nticks=10)
    st.plotly_chart(fig, use_container_width=True)

elif app_mode == "📡 即時買入/賣空與波段主力雷達":
    st.subheader("📡 即時多空波段買賣雷達（波段主力籌碼追蹤 ＋ 即時黃/灰星星掃描）")

    st.markdown("### 1️⃣ 波段主力籌碼動向（投信與外資波段買賣超排行）")
    buy_chips, sell_chips, chip_status = get_swing_chips_cached()
    st.caption(f"📊 資料狀態：`{chip_status}`（聚焦最常操作波段的投信與外資主力資金流向）")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### 🟡 波段主力買進重心（投信/外資大買）")
        if not buy_chips.empty:
            st.dataframe(buy_chips, use_container_width=True, hide_index=True)
        else:
            st.info("目前為非盤後統計時段或尚無最新法人籌碼明細。")
    with c_right:
        st.markdown("#### ⚪ 波段主力調節賣空重心（投信/外資大賣）")
        if not sell_chips.empty:
            st.dataframe(sell_chips, use_container_width=True, hide_index=True)
        else:
            st.info("目前為非盤後統計時段或尚無最新法人籌碼明細。")

    st.markdown("---")
    st.markdown("### 2️⃣ 即時波段技術面買入 / 賣空訊號掃描")
    r_col1, r_col2, r_col3 = st.columns([2.2, 1.0, 1.0])
    with r_col1:
        default_radar = "2330, 2317, 2454, 2382, 3231, 2603, 3017, 2303, 2881, 0050, NVDA, TSLA, AAPL, AMD"
        if not buy_chips.empty:
            chip_syms = list(dict.fromkeys(buy_chips["代號"].head(6).tolist() + sell_chips["代號"].head(6).tolist()))
            default_radar = ", ".join(chip_syms) + ", NVDA, TSLA"
        radar_syms_str = st.text_input("波段監控清單（自動帶入上方波段主力標的，可自行增減）", value=default_radar)
    with r_col2:
        radar_tf = st.selectbox("波段分析週期", ["15m", "60m", "5m"], index=0)
    with r_col3:
        radar_score = st.slider("最低觸發評分", 55, 85, 65, 5)

    if st.button("📡 立即掃描最新波段買入 / 賣空訊號", type="primary"):
        syms = [s.strip() for s in radar_syms_str.split(",") if s.strip()]
        with st.spinner("正在即時抓取最新 K 棒並計算多空波段訊號..."):
            radar_df = scan_realtime_swing_signals(
                syms,
                tf_code=radar_tf,
                min_score=radar_score
            )
        if not radar_df.empty:
            now_txt = get_now_tw_str()
            st.success(f"✅ 掃描完成（{now_txt}），共發現 {len(radar_df)} 檔符合波段買入/賣空條件：")
            st.dataframe(radar_df, use_container_width=True, hide_index=True)
        else:
            st.info("目前監控清單中尚無達到波段評分門檻的標的，可略微調降門檻或新增股票代號後重試。")

elif app_mode == "📊 V9.0 多空雙向當沖策略回測":
    st.subheader("📊 V9.0 多空雙向量化當沖回測（支援買多 / 賣空雙模式 ＋ 自動區分台美股時段）")
    default_bt_list = st.session_state.get("bt_symbols_preset", "2330, 2317, 2454, 2382, 3231, 2603, 3017, 2303, 2881, 0050, NVDA, TSLA")

    b_col1, b_col2, b_col3, b_col4, b_col5 = st.columns([1.0, 1.1, 1.9, 0.8, 0.8])
    with b_col1:
        bt_date = st.date_input("選擇回測日期", value=date(2026, 12, 24))
    with b_col2:
        bt_side = st.selectbox("回測交易方向", ["📈 做多 (Long)", "📉 賣空 (Short)"], index=0 if "做多" in trade_direction else 1)
    with b_col3:
        bt_symbols_str = st.text_input("回測股票代號清單（逗號分隔）", value=default_bt_list)
    with b_col4:
        fee_disc = st.number_input("手續費折數", 0.1, 1.0, 0.28, 0.05)
    with b_col5:
        min_fee_val = st.number_input("最低手續費(元)", 1, 20, 20, 1)

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    with p_col1:
        v9_min_score = st.slider("最低進場多空評分 (分)", 40, 95, 70, 5)
    with p_col2:
        v9_min_adx = st.slider("最低 ADX 趨勢強度", 10, 35, 22, 2)
    with p_col3:
        v9_vol_mult = st.slider("突破/跌破爆量倍數", 1.0, 3.0, 1.5, 0.1)
    with p_col4:
        v9_max_trades = st.selectbox("單日單檔最多進場次數", [1, 2, 3], index=0)

    e_col1, e_col2, e_col3, e_col4, e_col5 = st.columns(5)
    with e_col1:
        v9_be_pct = st.slider("啟動保本門檻 (%)", 0.5, 2.0, 1.0, 0.1)
    with e_col2:
        v9_tp_pct = st.slider("固定停利目標 (%)", 1.5, 5.0, 2.5, 0.2)
    with e_col3:
        atr_trail_flag = st.checkbox("啟用 ATR 移動鎖利", value=True)
    with e_col4:
        vwap_exit_flag = st.checkbox("穿破 VWAP 立即出場", value=False)
    with e_col5:
        macd_exit_flag = st.checkbox("MACD 反向交叉出場", value=False)

    if st.button(f"🚀 執行 V9.0 【{bt_side}】真實整張回測", type="primary"):
        syms = [s.strip() for s in bt_symbols_str.split(",") if s.strip()]
        target_str = bt_date.strftime("%Y-%m-%d")
        bt_results = []
        bar = st.progress(0)

        for idx, sym in enumerate(syms):
            res = run_backtest_single(
                symbol=sym, target_date_str=target_str, trade_side=bt_side,
                default_lots=int(default_lots_input), us_notional_usd=float(us_notional_input),
                fee_discount=fee_disc, min_fee_twd=int(min_fee_val), min_quant_score=v9_min_score,
                min_adx=float(v9_min_adx), vol_mult_req=v9_vol_mult, breakeven_trigger_pct=v9_be_pct,
                take_profit_pct=v9_tp_pct, use_atr_trailing=atr_trail_flag,
                exit_on_vwap_break=vwap_exit_flag, exit_on_macd_cross=macd_exit_flag,
                max_trades_per_day=int(v9_max_trades)
            )
            bt_results.append(res)
            bar.progress((idx + 1) / len(syms))
        bar.empty()

        if bt_results:
            res_df = pd.DataFrame(bt_results)
            triggered = res_df[res_df["交易次數"] > 0]
            win_c = len(triggered[triggered["淨損益金額"] > 0])
            loss_c = len(triggered[triggered["淨損益金額"] < 0])
            tot_t = len(triggered)
            win_rate = (win_c / tot_t * 100) if tot_t > 0 else 0.0
            tot_pnl = int(triggered["淨損益金額"].sum()) if tot_t > 0 else 0
            g_prof = int(triggered[triggered["淨損益金額"] > 0]["淨損益金額"].sum()) if win_c > 0 else 0
            g_loss = int(triggered[triggered["淨損益金額"] < 0]["淨損益金額"].sum()) if loss_c > 0 else 0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("💰 當日實拿總淨損益", f"{tot_pnl:+,} 元", f"{bt_side}（已扣稅費）")
            k2.metric("📈 總獲利 / 📉 總虧損", f"+{g_prof:,} 元", f"{g_loss:,} 元")
            k3.metric("🎯 實際成交勝率", f"{win_rate:.1f}%", f"{win_c} 勝 / {loss_c} 敗（共 {tot_t} 檔觸發）")
            k4.metric("⚙️ 評分與趨勢門檻", f"≥ {v9_min_score}分 / ADX≥{v9_min_adx}", f"台股每檔 {int(default_lots_input)} 張")

            disp_df = res_df.copy()
            disp_df["實際損益金額"] = disp_df["淨損益金額"].apply(lambda x: f"{x:+,} 元" if x != 0 else "0 元")
            disp_df = disp_df[["代號", "市場", "方向", "1張所需資金", "交易張數", "進場評分", "實際損益金額", "淨報酬率(%)", "狀態與出場原因", "進出場明細"]]
            st.dataframe(disp_df, use_container_width=True, hide_index=True)

else:
    st.subheader("🔥 證交所盤中即時熱門前 25 強掃描器（爆量股 / 急漲股）")
    s_col1, s_col2 = st.columns([1.2, 2.8])
    with s_col1:
        scan_type = st.radio("排行榜切換", ["🔥 盤中成交量前 25 強（爆量股）", "🚀 盤中漲幅前 25 強（急漲股）"], index=0)
    with s_col2:
        st.info("💡 資料來源：臺灣證券交易所 OpenAPI 每日全市場成交統計，可一鍵送入 K 線看盤或 V9.0 回測。")

    scan_mode = "volume" if "成交量" in scan_type else "gainer"
    top25_df, is_live, fetched_time = get_top25_cached(mode=scan_mode)
    st.caption(f"🕒 資料同步時間：`{fetched_time}`")
    if not is_live:
        st.warning("⚠️ 目前無法連線至證交所 OpenAPI（非交易時段維護或網路限制），以下顯示內建權值股參考清單。")

    top25_df["1張所需資金(元)"] = (top25_df["現價"] * 1000).round(0).astype(int)
    st.dataframe(top25_df, use_container_width=True, hide_index=True)

    if not top25_df.empty:
        c1, c2 = st.columns(2)
        with c1:
            pick_sym = st.selectbox("選擇單檔股票送往 K 線看盤分析", top25_df["代號"].tolist())
            if st.button("📈 帶入 K 線看盤檢視評分"):
                st.session_state["selected_symbol"] = pick_sym
                st.success(f"已設定看盤標的為 {pick_sym}，請點選左側「📈 多週期 K 線看盤」查看！")
        with c2:
            if st.button("📊 將目前清單全部送入 V9.0 回測"):
                st.session_state["bt_symbols_preset"] = ", ".join(top25_df["代號"].tolist())
                st.success("已將清單匯入回測預設欄位，請點選左側「📊 V9.0 多空雙向當沖策略回測」執行！")
