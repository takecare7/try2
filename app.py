import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta, timezone

from quant_data import (
    fetch_history_raw,
    fetch_tw_market_snapshot,
    get_tw_name_map,
    resolve_symbol_input,
)
from quant_engine import (
    compute_indicators,
    analyze_latest_signal,
    run_two_stage_daytrade_backtest,
)

TW_TZ = timezone(timedelta(hours=8))

st.set_page_config(
    page_title="POPCO V1/V2 & Muse AI 量化戰情室",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# === 全域清爽白底與高辨識度卡片樣式 ===
st.markdown(
    """
    <style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    .block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1440px; }
    .status-strip {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 8px 14px; margin-bottom: 10px; font-size: 0.9rem;
        display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
    }
    .metric-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 12px 14px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
    }
    .metric-title { font-size: 0.8rem; color: #64748B; margin-bottom: 2px; }
    .metric-val { font-size: 1.25rem; font-weight: 700; color: #0F172A; }
    .up-red { color: #DC2626 !important; }
    .dn-green { color: #16A34A !important; }
    div[data-testid="stRadio"] > div {
        background: #FFFFFF; padding: 6px; border-radius: 12px;
        border: 1px solid #E2E8F0; gap: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# === 防呆快取：絕不快取空 DataFrame ===
@st.cache_data(ttl=180, show_spinner=False)
def _cached_snapshot():
    return fetch_tw_market_snapshot()


@st.cache_data(ttl=600, show_spinner=False)
def _cached_name_map():
    return get_tw_name_map()


def get_history_safe(symbol, tf_code="5m", start_dt=None, end_dt=None, period="5d"):
    """僅當抓取成功（筆數 >= 2）時才寫入 session_state 快取，避免 Yahoo 限流空值卡死"""
    cache_key = f"hist_{symbol}_{tf_code}_{start_dt}_{end_dt}_{period}"
    if cache_key in st.session_state:
        cached_df, cached_mkt, cached_tk = st.session_state[cache_key]
        if cached_df is not None and len(cached_df) >= 2:
            return cached_df, cached_mkt, cached_tk

    df, mkt, tk = fetch_history_raw(symbol, tf_code=tf_code, start_dt=start_dt, end_dt=end_dt, period=period)
    if df is not None and len(df) >= 2:
        st.session_state[cache_key] = (df, mkt, tk)
    return df, mkt, tk


def plot_kline_chart(df, title_text, bars=100):
    """繪製台股紅漲綠跌 K 線 + Kalman 趨勢帶 + Supertrend + VWAP + OB + 成交量"""
    sub = df.tail(int(bars)).copy().reset_index(drop=True)
    x_labels = sub["date"].astype(str).tolist()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.76, 0.24],
    )

    # 1. K 線本體（台股標準：紅漲 #EF4444、綠跌 #16A34A）
    fig.add_trace(
        go.Candlestick(
            x=x_labels,
            open=sub["open"],
            high=sub["high"],
            low=sub["low"],
            close=sub["close"],
            name="K線",
            increasing_line_color="#EF4444",
            increasing_fillcolor="#EF4444",
            decreasing_line_color="#16A34A",
            decreasing_fillcolor="#16A34A",
        ),
        row=1,
        col=1,
    )

    # 2. BigBeluga Kalman 趨勢線與上下通道
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["kalman"], mode="lines", name="Kalman 趨勢",
            line=dict(color="#2563EB", width=2)
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["kalman_upper"], mode="lines", name="Kalman 上軌",
            line=dict(color="rgba(37,99,235,0.28)", width=1, dash="dot")
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["kalman_lower"], mode="lines", name="Kalman 下軌",
            line=dict(color="rgba(37,99,235,0.28)", width=1, dash="dot"),
            fill="tonexty", fillcolor="rgba(37,99,235,0.06)"
        ),
        row=1, col=1,
    )

    # 3. Supertrend 紅漲綠跌分段線
    st_bull = np.where(sub["st_dir"] == 1, sub["st_line"], np.nan)
    st_bear = np.where(sub["st_dir"] == -1, sub["st_line"], np.nan)
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=st_bull, mode="lines", name="ST 多頭支撐(紅)",
            line=dict(color="#DC2626", width=1.8)
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=st_bear, mode="lines", name="ST 空頭壓力(綠)",
            line=dict(color="#16A34A", width=1.8)
        ),
        row=1, col=1,
    )

    # 4. VWAP 均價線 & OB 壓力支撐
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["vwap"], mode="lines", name="VWAP 均價",
            line=dict(color="#D97706", width=1.4, dash="dash")
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["ob_res"], mode="lines", name="OB 壓力區",
            line=dict(color="rgba(220,38,38,0.45)", width=1, dash="dashdot")
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["ob_sup"], mode="lines", name="OB 支撐區",
            line=dict(color="rgba(22,163,74,0.45)", width=1, dash="dashdot")
        ),
        row=1, col=1,
    )

    # 5. 成交量柱狀圖（紅漲綠跌）
    vol_colors = np.where(sub["close"] >= sub["open"], "#EF4444", "#16A34A")
    fig.add_trace(
        go.Bar(
            x=x_labels, y=sub["volume"], name="成交量",
            marker_color=vol_colors, opacity=0.8
        ),
        row=2, col=1,
    )

    fig.update_layout(
        title=dict(text=title_text, font=dict(size=16, color="#0F172A")),
        height=600,
        margin=dict(l=12, r=12, t=42, b=16),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_xaxes(type="category", nticks=10, showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9")
    return fig


# === 取得市場快照與名稱對照表 ===
hot_list, mkt_stats = _cached_snapshot()
name_map = _cached_name_map()

# === 頂部精簡狀態列 + 刷新按鈕 ===
top_l, top_r = st.columns([6.5, 1.2])
with top_l:
    st.markdown(
        f"""
        <div class="status-strip">
            <span><b>📊 POPCO V1/V2 & Muse AI 量化系統</b></span>
            <span>台股即時家數：<b class="up-red">▲ {mkt_stats['up']}</b> / <b class="dn-green">▼ {mkt_stats['down']}</b> / 平 {mkt_stats['flat']}</span>
            <span>漲跌停：<b class="up-red">漲停 {mkt_stats['limit_up']}</b> ｜ <b class="dn-green">跌停 {mkt_stats['limit_down']}</b></span>
            <span style="color:#64748B;">更新：{mkt_stats['sync_time']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with top_r:
    if st.button("🔄 刷新即時數據", use_container_width=True):
        st.cache_data.clear()
        for k in list(st.session_state.keys()):
            if str(k).startswith("hist_"):
                del st.session_state[k]
        st.rerun()

# === 頂部 4 大核心功能導覽 ===
mode = st.radio(
    "功能導覽",
    [
        "📈 1. K線看盤 & POPCO/Muse 訊號",
        "⚡ 2. 雙階段每日重置當沖回測",
        "🔥 3. 台股強弱勢快選排行",
        "🧭 4. 多週期共振掃描器",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

# ==============================================================================
# 分頁 1：K線看盤 & POPCO/Muse 訊號（自由查詢欄置頂於 K 線圖正上方）
# ==============================================================================
if "1." in mode:
    # >>> 置頂：自由查詢台股 & 美股個股/ETF（名稱或代號） <<<
    q1, q2, q3, q4, q5 = st.columns([2.4, 1.6, 0.85, 0.85, 0.8])
    with q1:
        free_input = st.text_input(
            "🔍 自由查詢台股 & 美股個股/ETF（名稱或代號）",
            value=st.session_state.get("free_query_val", ""),
            placeholder="輸入代號或名稱，如：2330、緯創、0050、00919、NVDA、QQQ",
            key="free_search_box",
        ).strip()
    with q2:
        quick_pick = st.selectbox(
            "📌 熱門標的快選",
            ["（使用左側自由查詢）"] + hot_list,
            index=0 if free_input else 1,
            key="quick_pick_box",
        )
    with q3:
        tf_label = st.selectbox("K線週期", ["5分", "1分", "3分", "15分", "60分", "日K"], index=0)
        tf_code = {"5分": "5m", "1分": "1m", "3分": "3m", "15分": "15m", "60分": "60m", "日K": "1d"}[tf_label]
    with q4:
        pp_label = st.selectbox("資料範圍", ["5日", "1日", "1月", "3月", "6月", "1年"], index=0)
        period_code = {"5日": "5d", "1日": "1d", "1月": "1mo", "3月": "3mo", "6月": "6mo", "1年": "1y"}[pp_label]
    with q5:
        show_bars = st.selectbox("顯示根數", [80, 120, 200], index=0)

    if free_input:
        raw_sym = free_input
        st.session_state["free_query_val"] = free_input
    elif quick_pick != "（使用左側自由查詢）":
        raw_sym = quick_pick.split()[0]
    else:
        raw_sym = "2330"

    resolved_sym = resolve_symbol_input(raw_sym)

    # 自動修正週期與範圍的合法組合，防止 Yahoo Finance 回傳空值
    eff_period = period_code
    if tf_code == "1d" and period_code in ["1d", "5d", "1mo"]:
        eff_period = "6mo"
    elif tf_code in ["1m", "3m"] and period_code in ["1mo", "3mo", "6mo", "1y"]:
        eff_period = "5d"

    with st.spinner(f"正在載入 {resolved_sym}（{tf_label}）即時與歷史K線..."):
        raw_df, mkt, full_tk = get_history_safe(resolved_sym, tf_code=tf_code, period=eff_period)

    if raw_df is None or len(raw_df) < 2:
        st.error(
            f"⚠️ 無法取得「{raw_sym}」（解析代號：{resolved_sym}）的 {tf_label} 資料。"
            f"請確認代號是否正確（台股如 2330、0050；美股如 NVDA、AAPL），或切換「日K」再試。"
        )
        st.stop()

    ind_df = compute_indicators(raw_df, market=mkt)
    sig = analyze_latest_signal(ind_df, symbol=resolved_sym, market=mkt)
    disp_name = name_map.get(resolved_sym.replace(".TW", "").replace(".TWO", ""), "")
    header_title = f"{resolved_sym} {disp_name}（{full_tk}｜{tf_label}）"

    # 頂部即時報價與 POPCO V1/V2 訊號摘要卡片
    c1, c2, c3, c4, c5 = st.columns(5)
    color_cls = "up-red" if sig["chg"] > 0 else ("dn-green" if sig["chg"] < 0 else "")
    with c1:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-title">{header_title}</div>
            <div class="metric-val {color_cls}">{sig['close']:.2f} ({sig['chg']:+.2f} / {sig['pct']:+.2f}%)</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-title">POPCO V2 / Muse 綜合判定</div>
            <div class="metric-val" style="font-size:1.05rem;">{sig['bias']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-title">POPCO V1 / V2 分數</div>
            <div class="metric-val">V1: {sig['popco_v1']:+d} ｜ V2: {sig['popco_v2']:+.2f}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-title">Kalman 趨勢 / VWAP / RSI</div>
            <div class="metric-val" style="font-size:1.05rem;">{sig['kalman']} / {sig['vwap']} / {sig['rsi']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-title">參考進場 / 停損 / 停利</div>
            <div class="metric-val" style="font-size:1.02rem;">進 {sig['entry_long']} ｜ 損 {sig['sl_long']} ｜ 利 {sig['tp_long']}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.plotly_chart(plot_kline_chart(ind_df, header_title, bars=show_bars), use_container_width=True)

# ==============================================================================
# 分頁 2：雙階段每日重置當沖回測（修復日線不足誤判 + 整張制自動匹配本金）
# ==============================================================================
elif "2." in mode:
    st.subheader("⚡ 雙階段每日重置當沖回測引擎（台股嚴格整張制 1,000 股 + 自動資金匹配）")

    b1, b2, b3, b4, b5 = st.columns([1.8, 1.1, 1.1, 1.1, 1.0])
    with b1:
        bt_query = st.text_input(
            "回測標的（台股/美股代號或名稱）",
            value=st.session_state.get("free_query_val", "3231"),
            placeholder="例如：3231、緯創、2330、0050、NVDA",
        ).strip()
    with b2:
        bt_days = st.selectbox("回測交易日區間", [10, 20, 30, 60, 120], index=2)
    with b3:
        bt_cap = st.number_input("初始設定本金 (TWD/USD)", min_value=10000, max_value=50000000, value=100000, step=50000)
    with b4:
        bt_disc = st.selectbox("台股手續費折讓", [0.28, 0.30, 0.50, 0.60, 1.00], index=0)
    with b5:
        bt_max_tr = st.selectbox("每日上限筆數", [5, 10], index=1)

    bt_sym = resolve_symbol_input(bt_query or "3231")
    end_dt = datetime.now(TW_TZ).date()
    start_dt = end_dt - timedelta(days=int(bt_days * 1.6) + 10)

    with st.spinner(f"正在抓取 {bt_sym} 日線資料並執行雙階段回測（每日 100 次尋優 + 最多 {bt_max_tr} 筆實戰）..."):
        daily_raw, bt_mkt, bt_tk = get_history_safe(
            bt_sym,
            tf_code="1d",
            start_dt=start_dt.strftime("%Y-%m-%d"),
            end_dt=end_dt.strftime("%Y-%m-%d"),
            period="6mo",
        )

    if daily_raw is None or len(daily_raw) < 3:
        st.error(f"⚠️ 無法取得「{bt_sym}」足夠的日線 K 棒，請確認代號是否正確或稍後再試。")
        st.stop()

    # 截取使用者指定交易日數（保留額外暖機資料後再切最後 bt_days 天）
    daily_slice = daily_raw.tail(int(bt_days) + 1).reset_index(drop=True)
    trades_df, summary = run_two_stage_daytrade_backtest(
        daily_slice,
        symbol=bt_sym,
        market=bt_mkt,
        initial_capital=bt_cap,
        fee_discount=bt_disc,
        max_daily_trades=bt_max_tr,
        internal_trials=100,
    )

    if "錯誤" in summary:
        st.error(f"⚠️ {summary['錯誤']}")
        st.stop()

    if summary.get("自動調整資金"):
        st.info(
            f"💡 **台股整張自動資金匹配**：因 {bt_sym} 股價較高，設定本金 {summary['原始設定本金']:,.0f} 元不足買入 1 張（1,000 股），"
            f"系統已自動調整匹配本金為 **{summary['實際匹配本金']:,.0f} 元** 進行模擬。"
        )

    m1, m2, m3, m4, m5 = st.columns(5)
    pnl_cls = "up-red" if summary["累計淨損益"] > 0 else ("dn-green" if summary["累計淨損益"] < 0 else "")
    m1.metric("回測交易天數 / 總筆數", f"{summary['交易天數']} 天 / {summary['總實戰筆數']} 筆")
    m2.metric("實戰勝率", f"{summary['勝率(%)']:.2f}%")
    m3.metric("實際匹配本金", f"{summary['實際匹配本金']:,.0f}")
    m4.metric("總稅費成本", f"{summary['總稅費成本']:,.0f}")
    m5.metric("累計淨損益 (報酬率)", f"{summary['累計淨損益']:+,.0f} ({summary['累計報酬率(%)']:+.2f}%)")

    daily_df = summary["daily_df"]
    if not daily_df.empty:
        fig_eq = go.Figure()
        fig_eq.add_trace(
            go.Bar(
                x=daily_df["日期"],
                y=daily_df["當日淨損益"],
                name="當日淨損益",
                marker_color=np.where(daily_df["當日淨損益"] >= 0, "#EF4444", "#16A34A"),
            )
        )
        fig_eq.add_trace(
            go.Scatter(
                x=daily_df["日期"],
                y=daily_df["累計淨損益"],
                name="累計淨損益曲線",
                mode="lines+markers",
                line=dict(color="#2563EB", width=2.5),
            )
        )
        fig_eq.update_layout(
            title=f"{bt_sym} 每日重置當沖損益走勢（台股紅賺綠賠）",
            height=340,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=12, r=12, t=38, b=12),
            hovermode="x unified",
        )
        st.plotly_chart(fig_eq, use_container_width=True)

    tab_t1, tab_t2 = st.tabs(["📋 逐筆當沖交易明細（含稅費與Tick）", "📅 每日結算彙總表"])
    with tab_t1:
        st.dataframe(trades_df, use_container_width=True, height=380)
    with tab_t2:
        st.dataframe(daily_df, use_container_width=True, height=340)

# ==============================================================================
# 分頁 3：台股強弱勢快選排行
# ==============================================================================
elif "3." in mode:
    st.subheader("🔥 台股熱門成交量與波段強弱勢標的快選")
    st.caption("點擊下方代號後，可直接複製至第 1 分頁頂部查詢框查看完整 K 線與 POPCO V2 訊號。")
    cols = st.columns(5)
    for idx, item in enumerate(hot_list[:25]):
        with cols[idx % 5]:
            st.info(f"**{item}**")

# ==============================================================================
# 分頁 4：多週期共振掃描器
# ==============================================================================
elif "4." in mode:
    st.subheader("🧭 熱門標的 POPCO V1/V2 多因子即時掃描")
    scan_targets = [x.split()[0] for x in hot_list[:10]]
    if st.button("🚀 開始掃描前 10 大熱門股即時訊號"):
        rows = []
        prog = st.progress(0)
        for i, code in enumerate(scan_targets):
            df_s, mkt_s, _ = get_history_safe(code, tf_code="15m", period="5d")
            if df_s is not None and len(df_s) >= 2:
                ind_s = compute_indicators(df_s, market=mkt_s)
                sg = analyze_latest_signal(ind_s, symbol=code, market=mkt_s)
                rows.append({
                    "代號": code,
                    "名稱": name_map.get(code, ""),
                    "現價": sg["close"],
                    "漲跌幅(%)": round(sg["pct"], 2),
                    "POPCO V1": sg["popco_v1"],
                    "POPCO V2": sg["popco_v2"],
                    "綜合方向": sg["bias"],
                    "RSI": sg["rsi"],
                    "參考進場": sg["entry_long"],
                    "參考停利": sg["tp_long"],
                })
            prog.progress((i + 1) / len(scan_targets))
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.warning("目前無法取得即時掃描數據，請稍後再試。")
