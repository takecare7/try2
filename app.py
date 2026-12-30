import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta, timezone

from quant_data import (
    fetch_history_raw,
    fetch_tw_market_snapshot,
    fetch_fundamental_info,
    get_tw_name_map,
    resolve_symbol_input,
    TW50_CODES,
)
from quant_engine import (
    compute_indicators,
    analyze_latest_signal,
    detect_muse_pattern_and_risk,
    compute_8dim_scores,
    evaluate_valuation_quadrant,
    compute_market_8_signals,
    run_two_stage_daytrade_backtest,
)

TW_TZ = timezone(timedelta(hours=8))

st.set_page_config(
    page_title="POPCO V2 & Muse AI 8維度量化戰情室",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# === 全域清爽白底與高辨識度卡片樣式 ===
st.markdown(
    """
    <style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    .block-container { padding-top: 1.0rem; padding-bottom: 2rem; max-width: 1520px; }
    .status-strip {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 8px 14px; margin-bottom: 8px; font-size: 0.9rem;
        display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
    }
    .metric-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 11px 14px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
        height: 100%;
    }
    .metric-title { font-size: 0.78rem; color: #64748B; margin-bottom: 3px; }
    .metric-val { font-size: 1.15rem; font-weight: 700; color: #0F172A; }
    .metric-sub { font-size: 0.76rem; color: #475569; margin-top: 3px; }
    .tag-bull {
        display: inline-block; background: #FEE2E2; color: #DC2626;
        border: 1px solid #FCA5A5; border-radius: 6px; padding: 2px 8px;
        font-size: 0.78rem; font-weight: 700; margin-right: 6px;
    }
    .tag-bear {
        display: inline-block; background: #DCFCE7; color: #16A34A;
        border: 1px solid #86EFAC; border-radius: 6px; padding: 2px 8px;
        font-size: 0.78rem; font-weight: 700; margin-right: 6px;
    }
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

US_DEFAULT_LIST = [
    "NVDA 輝達", "AAPL 蘋果", "TSLA 特斯拉", "MSFT 微軟", "AMZN 亞馬遜",
    "META 臉書", "GOOGL 谷歌", "AMD 超微", "AVGO 博通", "TSM 台積電ADR",
    "QQQ 納斯達克100ETF", "SPY 標普500ETF", "SOXX 費城半導體ETF", "TLT 20年美債ETF"
]

TW_ETF_LIST = [
    "0050 元大台灣50", "0056 元大高股息", "00878 國泰永續高股息",
    "00919 群益台灣精選高息", "00929 復華台灣科技優息", "00940 元大台灣價值高息",
    "00632R 元大台灣50反1", "00679B 元大美債20年", "00687B 國泰20年美債",
    "00713 元大台灣高息低波", "00915 凱基優選高股息30", "00881 國泰台灣5G+"
]


@st.cache_data(ttl=180, show_spinner=False)
def _cached_snapshot():
    return fetch_tw_market_snapshot()


@st.cache_data(ttl=600, show_spinner=False)
def _cached_name_map():
    return get_tw_name_map()


@st.cache_data(ttl=600, show_spinner=False)
def _cached_fundamental(full_tk):
    return fetch_fundamental_info(full_tk)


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


def plot_8dim_radar(dims_dict, total_score, title_label):
    """繪製 8 維度滿分 100 雷達圖（完全對應圖1：趨勢/動能/籌碼/基本面/估值/量能/穩定度/指數調整）"""
    categories = ["趨勢", "動能", "籌碼", "基本面", "估值", "量能", "穩定度", "指數調整"]
    values = [dims_dict.get(k, 50) for k in categories]
    labels_with_val = [f"{k}<br><b>{v}</b>" for k, v in zip(categories, values)]

    # 閉合多邊形
    r_vals = values + [values[0]]
    theta_vals = labels_with_val + [labels_with_val[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=r_vals,
            theta=theta_vals,
            fill="toself",
            fillcolor="rgba(220, 38, 38, 0.22)",
            line=dict(color="#DC2626", width=2.5),
            marker=dict(size=6, color="#DC2626"),
            name=title_label,
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="#FFFFFF",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickvals=[25, 50, 75, 100],
                tickfont=dict(size=10, color="#64748B"),
                gridcolor="#E2E8F0",
            ),
            angularaxis=dict(
                tickfont=dict(size=12, color="#0F172A"),
                gridcolor="#E2E8F0",
            ),
        ),
        showlegend=False,
        title=dict(
            text=f"🎯 8維度綜合評分：<b>{total_score}</b> / 100 分",
            font=dict(size=15, color="#0F172A"),
            x=0.5,
            xanchor="center",
        ),
        height=390,
        margin=dict(l=45, r=45, t=50, b=35),
        paper_bgcolor="#FFFFFF",
    )
    return fig


def plot_kline_chart(df, title_text, bars=120):
    """繪製三層連動圖表：主K線(Kalman/ST/VWAP/OB) + 成交量 + MACD/KD"""
    sub = df.tail(int(bars)).copy().reset_index(drop=True)
    x_labels = sub["date"].astype(str).tolist()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.62, 0.18, 0.20],
    )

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
        row=1, col=1,
    )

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

    st_bull = np.where(sub["st_dir"] == 1, sub["st_line"], np.nan)
    st_bear = np.where(sub["st_dir"] == -1, sub["st_line"], np.nan)
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=st_bull, mode="lines", name="ST 多頭(紅)",
            line=dict(color="#DC2626", width=1.8)
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=st_bear, mode="lines", name="ST 空頭(綠)",
            line=dict(color="#16A34A", width=1.8)
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["vwap"], mode="lines", name="VWAP 均價",
            line=dict(color="#D97706", width=1.4, dash="dash")
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["ob_res"], mode="lines", name="OB 壓力",
            line=dict(color="rgba(220,38,38,0.45)", width=1, dash="dashdot")
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["ob_sup"], mode="lines", name="OB 支撐",
            line=dict(color="rgba(22,163,74,0.45)", width=1, dash="dashdot")
        ),
        row=1, col=1,
    )

    vol_colors = np.where(sub["close"] >= sub["open"], "#EF4444", "#16A34A")
    fig.add_trace(
        go.Bar(
            x=x_labels, y=sub["volume"], name="成交量",
            marker_color=vol_colors, opacity=0.8
        ),
        row=2, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["kd_k"], mode="lines", name="K(9)",
            line=dict(color="#DC2626", width=1.4)
        ),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["kd_d"], mode="lines", name="D(3)",
            line=dict(color="#2563EB", width=1.4)
        ),
        row=3, col=1,
    )

    fig.update_layout(
        title=dict(text=title_text, font=dict(size=15, color="#0F172A")),
        height=640,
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
hot_list, mkt_stats, df_mkt_all = _cached_snapshot()
name_map = _cached_name_map()

if "active_symbol" not in st.session_state:
    st.session_state["active_symbol"] = "2330"

# ==============================================================================
# 左側邊欄清單（市場分類 + 標的清單一鍵切換 + 模擬參數）
# ==============================================================================
with st.sidebar:
    st.markdown("### 📂 市場標的清單")
    mkt_filter = st.radio(
        "選擇市場分類",
        ["🔥 台股熱門排行", "🇹🇼 台股 ETF 專區", "🇺🇸 美股 & 美股 ETF"],
        index=0,
    )

    if "台股熱門" in mkt_filter:
        sidebar_pool = hot_list
    elif "台股 ETF" in mkt_filter:
        sidebar_pool = TW_ETF_LIST
    else:
        sidebar_pool = US_DEFAULT_LIST

    sb_filter_kw = st.text_input("篩選清單關鍵字", placeholder="輸入代號或名稱過濾...").strip().upper()
    filtered_pool = [x for x in sidebar_pool if sb_filter_kw in x.upper()] if sb_filter_kw else sidebar_pool
    if not filtered_pool:
        filtered_pool = sidebar_pool

    selected_from_sb = st.selectbox(
        "點擊切換看盤與回測標的",
        filtered_pool,
        index=0,
        key="sidebar_symbol_select",
    )

    if st.button("✅ 套用左側選取標的", use_container_width=True):
        picked_code = selected_from_sb.split()[0]
        st.session_state["active_symbol"] = picked_code
        st.session_state["free_search_box"] = picked_code
        st.rerun()

    st.divider()
    st.markdown("### ⚙️ 模擬與風控預設")
    tick_tp_setting = st.selectbox("停利設定 (Tick)", [3, 5, 8, 10, 15], index=1)
    use_kd_auto_exit = st.toggle("本筆 KD 交叉自動平倉", value=True)
    default_cap = st.number_input("預設回測本金", min_value=10000, max_value=50000000, value=100000, step=50000)
    default_disc = st.selectbox("台股手續費折讓", [0.28, 0.30, 0.50, 0.60, 1.00], index=0)

# === 頂部精簡狀態條 + 大盤方向 8 訊號可展開面板（對應圖3） ===
top_l, top_r = st.columns([6.5, 1.2])
with top_l:
    st.markdown(
        f"""
        <div class="status-strip">
            <span><b>📊 POPCO V2 & Muse AI 8維度量化系統</b></span>
            <span>資料日期 {mkt_stats['data_date']}</span>
            <span>台股家數：<b class="up-red">▲ {mkt_stats['up']}</b> / <b class="dn-green">▼ {mkt_stats['down']}</b> / 平 {mkt_stats['flat']}</span>
            <span>漲跌停：<b class="up-red">漲停 {mkt_stats['limit_up']}</b> ｜ <b class="dn-green">跌停 {mkt_stats['limit_down']}</b></span>
            <span style="color:#64748B;">更新：{mkt_stats['sync_time']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with top_r:
    if st.button("🔄 更新即時數據", use_container_width=True):
        st.cache_data.clear()
        for k in list(st.session_state.keys()):
            if str(k).startswith("hist_"):
                del st.session_state[k]
        st.rerun()

with st.expander("📡 大盤方向 8 訊號快速版（加權指數 & 0050 權值強弱燈號）", expanded=False):
    df_tx, _, _ = get_history_safe("^TWII", tf_code="5m", period="5d")
    df_50, _, _ = get_history_safe("0050", tf_code="5m", period="5d")
    ind_tx = compute_indicators(df_tx, "TW") if len(df_tx) >= 2 else pd.DataFrame()
    ind_50 = compute_indicators(df_50, "TW") if len(df_50) >= 2 else pd.DataFrame()
    sig8_list, sig8_score, sig8_verdict = compute_market_8_signals(ind_tx, ind_50, mkt_stats)

    st.markdown(f"**綜合判定：{sig8_verdict} ｜ 分數：{sig8_score:+d}（8 訊號）｜ 漲/跌家數 {mkt_stats['up']}/{mkt_stats['down']}**")
    s_cols = st.columns(4)
    for i, (s_name, s_ok) in enumerate(sig8_list):
        dot = "🔴" if s_ok else "⚪"
        s_cols[i % 4].markdown(f"{dot} {s_name}")

# === 頂部 4 大核心功能導覽卡片（對應圖1） ===
mode = st.radio(
    "功能導覽",
    [
        "🎯 單檔查詢 & 8維度雷達",
        "🏆 排行榜（150檔評分篩選）",
        "🔥 成交百名 & 盤中結構",
        "⚡ 回測分佈 & 整張模擬",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

# ==============================================================================
# 分頁 1：單檔查詢 & 8維度雷達 + 10分鐘估值四象限 + K線圖（查詢欄置頂正上方）
# ==============================================================================
if "單檔查詢" in mode:
    # >>> 置頂：自由查詢台股 & 美股個股/ETF（名稱或代號） <<<
    q1, q2, q3, q4 = st.columns([2.8, 0.9, 0.9, 0.8])
    with q1:
        free_input = st.text_input(
            "🔍 自由查詢台股 & 美股個股/ETF（名稱或代號，亦可從左側清單點選）",
            value=st.session_state.get("active_symbol", "2330"),
            placeholder="輸入代號或名稱，如：2330、緯創、2323、0050、NVDA、QQQ",
            key="free_search_box",
        ).strip()
    with q2:
        tf_label = st.selectbox("K線週期", ["5分", "1分", "3分", "15分", "60分", "日K"], index=5)
        tf_code = {"5分": "5m", "1分": "1m", "3分": "3m", "15分": "15m", "60分": "60m", "日K": "1d"}[tf_label]
    with q3:
        pp_label = st.selectbox("資料範圍", ["6月", "5日", "1日", "1月", "3月", "1年"], index=0)
        period_code = {"6月": "6mo", "5日": "5d", "1日": "1d", "1月": "1mo", "3月": "3mo", "1年": "1y"}[pp_label]
    with q4:
        show_bars = st.selectbox("顯示根數", [80, 120, 200], index=1)

    raw_sym = free_input if free_input else st.session_state.get("active_symbol", "2330")
    st.session_state["active_symbol"] = raw_sym
    resolved_sym = resolve_symbol_input(raw_sym)

    eff_period = period_code
    if tf_code == "1d" and period_code in ["1d", "5d", "1mo"]:
        eff_period = "6mo"
    elif tf_code in ["1m", "3m"] and period_code in ["1mo", "3mo", "6mo", "1y"]:
        eff_period = "5d"

    with st.spinner(f"正在載入 {resolved_sym}（{tf_label}）8維度雷達、估值與 K 線數據..."):
        raw_df, mkt, full_tk = get_history_safe(resolved_sym, tf_code=tf_code, period=eff_period)

    if raw_df is None or len(raw_df) < 2:
        st.error(
            f"⚠️ 無法取得「{raw_sym}」（解析代號：{resolved_sym}）的 {tf_label} 資料。"
            f"請確認代號是否正確（台股如 2330、0050；美股如 NVDA、AAPL），或切換週期再試。"
        )
        st.stop()

    ind_df = compute_indicators(raw_df, market=mkt)
    sig = analyze_latest_signal(ind_df, symbol=resolved_sym, market=mkt)
    muse_pat = detect_muse_pattern_and_risk(ind_df, market=mkt, tick_tp=tick_tp_setting)

    clean_cid = resolved_sym.replace(".TW", "").replace(".TWO", "")
    disp_name = name_map.get(clean_cid, "")
    is_tw50 = clean_cid in TW50_CODES

    # 整合證交所 BWIBBU 與 Yahoo 基本面
    fund_info = _cached_fundamental(full_tk)
    if mkt == "TW" and not df_mkt_all.empty:
        m_row = df_mkt_all[df_mkt_all["code"] == clean_cid]
        if not m_row.empty:
            if float(m_row.iloc[0]["pe"]) > 0 and not fund_info.get("pe"):
                fund_info["pe"] = float(m_row.iloc[0]["pe"])
            if float(m_row.iloc[0]["pb"]) > 0 and not fund_info.get("pb"):
                fund_info["pb"] = float(m_row.iloc[0]["pb"])
            if float(m_row.iloc[0]["dy"]) > 0 and not fund_info.get("div_yield"):
                fund_info["div_yield"] = float(m_row.iloc[0]["dy"])

    dims_dict, total_8dim_score = compute_8dim_scores(ind_df, fund_info=fund_info, is_tw50=is_tw50)
    val_quad = evaluate_valuation_quadrant(fund_info, close_px=sig["close"])

    # === 頂部標頭列（對應圖1 & 圖2：代號、台灣50標籤、破底翻標籤、現價與漲跌幅） ===
    pct_cls = "up-red" if sig["chg"] > 0 else ("dn-green" if sig["chg"] < 0 else "")
    grp_badge = "台灣50" if is_tw50 else ("台股上市櫃" if mkt == "TW" else "美股/ETF")
    pat_cls = "tag-bull" if muse_pat.get("pattern_type") == "bull" else "tag-bear"

    st.markdown(
        f"""
        <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px; padding:12px 16px; margin-bottom:10px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <span style="font-size:1.45rem; font-weight:800;">{clean_cid} {disp_name}</span>
                    <span style="background:#F1F5F9; color:#334155; padding:2px 8px; border-radius:6px; font-size:0.8rem; margin-left:6px;">{grp_badge}</span>
                    <span class="{pat_cls}" style="margin-left:6px;">{muse_pat.get('pattern_tag', '')}</span>
                    <span style="font-size:1.05rem; margin-left:4px;">{muse_pat.get('heat_icons', '')}</span>
                </div>
                <div style="text-align:right;">
                    <span style="font-size:1.35rem; font-weight:800;" class="{pct_cls}">
                        現價 {sig['close']:.2f} ({sig['chg']:+.2f} / {sig['pct']:+.2f}%)
                    </span>
                    <span style="color:#64748B; font-size:0.82rem; margin-left:10px;">資料時間：{sig['date']}</span>
                </div>
            </div>
            <div style="margin-top:6px; font-size:0.88rem; color:#334155;">
                <b>POPCO V2 綜合判定：{sig['bias']}</b> ｜
                POPCO V1：{sig['popco_v1']:+d} ｜
                均量比 <b>{muse_pat.get('vol_ratio', 1.0):.2f}</b> ｜
                {muse_pat.get('kd_status', '')} (K={muse_pat.get('kd_k', 50)} / D={muse_pat.get('kd_d', 50)}) ｜
                漲停價 {muse_pat.get('limit_up', 0)} / 跌停價 {muse_pat.get('limit_dn', 0)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 風控警告橫幅（完全對應圖2 紅底做多/做空不建議下單提示）
    if muse_pat.get("long_warn"):
        st.error(muse_pat["long_warn"])
    if muse_pat.get("short_warn"):
        st.warning(muse_pat["short_warn"])

    # === 中段雙欄：左側【8維度滿分100雷達圖】 ＋ 右側【10分鐘估值四象限 & 8維度明細】 ===
    col_radar, col_val = st.columns([1.05, 1.15])
    with col_radar:
        st.plotly_chart(
            plot_8dim_radar(dims_dict, total_8dim_score, f"{clean_cid} {disp_name}"),
            use_container_width=True,
        )

    with col_val:
        st.markdown("#### 🧭 10 分鐘估值檢查清單 & 四象限判定")
        v_c1, v_c2, v_c3, v_c4 = st.columns(4)
        v_c1.metric("本益比 (P/E)", str(val_quad["pe"]))
        v_c2.metric("成長比 (PEG)", str(val_quad["peg"]))
        v_c3.metric("營收年增率", str(val_quad["rev_growth"]))
        v_c4.metric("現金殖利率", str(val_quad["div_yield"]))

        st.info(f"**四象限估值結論：{val_quad['quadrant']}**\n\n便宜不是股價低，而是你付的價格低於它未來獲利真正價值。")

        # 8 維度分數條狀明細表
        dim_df = pd.DataFrame({
            "維度": list(dims_dict.keys()),
            "得分 (滿分100)": list(dims_dict.values()),
            "等級評估": [
                "🔥 極強" if v >= 80 else ("✅ 達標" if v >= 60 else ("⚪ 中性" if v >= 45 else "⚠️ 偏弱"))
                for v in dims_dict.values()
            ],
        })
        st.dataframe(dim_df, use_container_width=True, hide_index=True, height=215)

    # === 下方：三層連動 K 線圖（主圖 + 成交量 + KD） ===
    header_title = f"{clean_cid} {disp_name}（{full_tk}｜{tf_label}）"
    st.plotly_chart(plot_kline_chart(ind_df, header_title, bars=show_bars), use_container_width=True)

# ==============================================================================
# 分頁 2：排行榜（150檔評分篩選，完全對應圖5）
# ==============================================================================
elif "排行榜" in mode:
    st.subheader("🏆 台股 150 檔核心標的（台灣50 ＋ 中型100）多維度評分排行榜")

    f1, f2, f3 = st.columns([1.2, 1.2, 1.2])
    with f1:
        min_score_gate = st.number_input("總分門檻 ≥", min_value=0, max_value=100, value=65, step=5)
    with f2:
        grp_filter = st.selectbox("成分股範圍", ["全部 (150檔)", "台灣50", "中型100/一般"], index=0)
    with f3:
        sort_by_col = st.selectbox("排序依據", ["綜合總分", "漲跌幅(%)", "成交量", "殖利率(%)"], index=0)

    rank_pool = df_mkt_all.head(150).copy()
    if grp_filter != "全部 (150檔)":
        rank_pool = rank_pool[rank_pool["group"] == grp_filter]

    rank_rows = []
    for _, r in rank_pool.iterrows():
        c = float(r["close"])
        o = float(r["open"])
        h = float(r["high"])
        l = float(r["low"])
        pct = float(r["pct"])
        pe = float(r["pe"])
        dy = float(r["dy"])
        is_50 = r["code"] in TW50_CODES

        # 快速計算 8 維度分數
        s_trend = int(np.clip(55 + pct * 3.5 + (10 if c >= o else -8), 20, 100))
        s_mom = int(np.clip(52 + pct * 4.0, 20, 100))
        s_chip = int(np.clip(60 + (15 if pct > 0 and c >= (h + l) / 2 else -10), 25, 100))
        s_fund = int(np.clip(65 + dy * 3.0, 30, 98))
        s_val = int(np.clip(85 - max(0, pe - 12) * 1.3 if pe > 0 else 60, 25, 98))
        s_vol = int(np.clip(55 + min(40, float(r["volume"]) / 500000.0), 30, 98))
        rng_pct = ((h - l) / max(c, 1.0)) * 100.0
        s_stab = int(np.clip(80 - rng_pct * 4.5, 25, 95))
        s_idx = 68 if is_50 else 50

        tot = round(
            s_trend * 0.16 + s_mom * 0.14 + s_chip * 0.16 + s_fund * 0.14
            + s_val * 0.12 + s_vol * 0.10 + s_stab * 0.10 + s_idx * 0.08,
            1,
        )
        rank_rows.append({
            "代號": r["code"],
            "名稱": r["name"],
            "分類": r["group"],
            "達標": "✅ 達標" if tot >= min_score_gate else "—",
            "綜合總分": tot,
            "漲跌幅(%)": pct,
            "現價": c,
            "趨勢": s_trend,
            "動能": s_mom,
            "籌碼": s_chip,
            "基本面": s_fund,
            "估值": s_val,
            "量能": s_vol,
            "穩定度": s_stab,
            "指數調整": s_idx,
            "殖利率(%)": dy,
            "成交量": int(r["volume"]),
        })

    res_rank = pd.DataFrame(rank_rows)
    if not res_rank.empty:
        res_rank = res_rank[res_rank["綜合總分"] >= min_score_gate]
        res_rank = res_rank.sort_values(sort_by_col, ascending=False).reset_index(drop=True)
        res_rank.index = res_rank.index + 1
        st.caption(f"符合門檻（總分 ≥ {min_score_gate}）共 **{len(res_rank)}** 檔標的：")
        st.dataframe(res_rank, use_container_width=True, height=540)
    else:
        st.warning("目前無符合該門檻的標的，請調低總分門檻後再試。")

# ==============================================================================
# 分頁 3：成交百名 & 盤中結構型態掃描（完全對應圖6：破底翻/破頂翻/均量比/火焰燈號）
# ==============================================================================
elif "成交百名" in mode:
    st.subheader("🔥 成交量前百名 & Muse 盤中結構型態（破底翻 / 破頂翻 / 均量比）")

    top_n = st.radio("顯示檔數", [10, 15, 20, 25], index=3, horizontal=True)
    scan_df = df_mkt_all.head(int(top_n)).copy()

    rows_struct = []
    for _, r in scan_df.iterrows():
        c = float(r["close"])
        o = float(r["open"])
        h = float(r["high"])
        l = float(r["low"])
        pct = float(r["pct"])
        if c > o and l < o * 0.992:
            pat = f"破底翻 {l:.2f}"
            suit = "🔴 偏多 (+5分)"
        elif c < o and h > o * 1.008:
            pat = f"破頂翻 {h:.2f}"
            suit = "🟢 偏空 (-5分)"
        elif pct >= 3.0:
            pat = f"▲ 突破 {o:.2f}"
            suit = "🔴 偏多 (+6分)"
        elif pct <= -3.0:
            pat = f"▼ 跌破 {o:.2f}"
            suit = "🟢 偏空 (-6分)"
        else:
            pat = "區間整理"
            suit = "⚪ 觀望 (0分)"

        heat = "🔥🔥🔥" if abs(pct) >= 5.0 else ("🔥🔥" if abs(pct) >= 2.5 else "🔥")
        rows_struct.append({
            "代號": r["code"],
            "名稱": r["name"],
            "熱度": heat,
            "盤中結構標籤": pat,
            "現價": c,
            "漲跌%": f"{pct:+.2f}%",
            "成交量(股)": f"{int(r['volume']):,}",
            "適合方向": suit,
        })

    st.dataframe(pd.DataFrame(rows_struct), use_container_width=True, hide_index=True, height=540)

# ==============================================================================
# 分頁 4：回測分佈 & 雙階段整張模擬（完全對應圖7 + 台股嚴格整張制）
# ==============================================================================
elif "回測分佈" in mode:
    st.subheader("⚡ 雙階段每日重置當沖回測引擎（KD交叉平倉 + 停損=開盤價 + 嚴格整張制）")

    b1, b2, b3, b4, b5 = st.columns([1.8, 1.0, 1.1, 1.0, 1.0])
    with b1:
        bt_query = st.text_input(
            "回測標的（台股/美股代號或名稱）",
            value=st.session_state.get("active_symbol", "3231"),
            placeholder="例如：3231、緯創、6285、2330、0050、NVDA",
        ).strip()
    with b2:
        bt_days = st.selectbox("回測交易日區間", [7, 15, 30, 60, 120], index=2)
    with b3:
        bt_cap = st.number_input("初始設定本金", min_value=10000, max_value=50000000, value=int(default_cap), step=50000)
    with b4:
        disc_opts = [0.28, 0.30, 0.50, 0.60, 1.00]
        bt_disc = st.selectbox("台股手續費折讓", disc_opts, index=disc_opts.index(default_disc))
    with b5:
        bt_max_tr = st.selectbox("每日上限筆數", [5, 10], index=1)

    bt_sym = resolve_symbol_input(bt_query or "3231")
    end_dt = datetime.now(TW_TZ).date()
    start_dt = end_dt - timedelta(days=int(bt_days * 1.6) + 12)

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

    daily_slice = daily_raw.tail(int(bt_days) + 1).reset_index(drop=True)
    trades_df, summary = run_two_stage_daytrade_backtest(
        daily_slice,
        symbol=bt_sym,
        market=bt_mkt,
        initial_capital=bt_cap,
        fee_discount=bt_disc,
        max_daily_trades=bt_max_tr,
        internal_trials=100,
        use_kd_exit=use_kd_auto_exit,
        fixed_tp_ticks=tick_tp_setting,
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
    m1.metric("篩選範圍總筆數", f"{summary['交易天數']} 天 / {summary['總實戰筆數']} 筆")
    m2.metric("勝率", f"{summary['勝率(%)']:.2f}%")
    m3.metric("實際匹配本金", f"{summary['實際匹配本金']:,.0f}")
    m4.metric("總稅費成本", f"{summary['總稅費成本']:,.0f}")
    m5.metric("篩選範圍總損益", f"{summary['累計淨損益']:+,.0f} ({summary['累計報酬率(%)']:+.2f}%)")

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
            title=f"{bt_sym} 每日重置當沖損益分佈（台股紅賺綠賠）",
            height=340,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=12, r=12, t=38, b=12),
            hovermode="x unified",
        )
        st.plotly_chart(fig_eq, use_container_width=True)

    tab_t1, tab_t2 = st.tabs(["📋 逐筆當沖交易明細（含進出場與KD/停利停損原因）", "📅 每日結算彙總表"])
    with tab_t1:
        st.dataframe(trades_df, use_container_width=True, height=380)
    with tab_t2:
        st.dataframe(daily_df, use_container_width=True, height=340)
