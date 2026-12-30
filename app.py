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
    page_title="POPCO V1/V2 & Muse AI 多維度量化戰情室",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# === 全域清爽白底與高辨識度卡片樣式 ===
st.markdown(
    """
    <style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    .block-container { padding-top: 1.0rem; padding-bottom: 2rem; max-width: 1500px; }
    .status-strip {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 8px 14px; margin-bottom: 10px; font-size: 0.9rem;
        display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
    }
    .metric-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 11px 14px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
        height: 100%;
    }
    .metric-title { font-size: 0.78rem; color: #64748B; margin-bottom: 3px; }
    .metric-val { font-size: 1.18rem; font-weight: 700; color: #0F172A; }
    .metric-sub { font-size: 0.76rem; color: #475569; margin-top: 3px; }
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
    """繪製三層連動圖表：主K線(Kalman/ST/VWAP/Pivot/OB) + 成交量 + MACD/RSI"""
    sub = df.tail(int(bars)).copy().reset_index(drop=True)
    x_labels = sub["date"].astype(str).tolist()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.62, 0.18, 0.20],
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
        row=1, col=1,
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

    # 6. MACD (DIF, DEA, 紅綠柱)
    macd_colors = np.where(sub["macd_hist"] >= 0, "#EF4444", "#16A34A")
    fig.add_trace(
        go.Bar(
            x=x_labels, y=sub["macd_hist"], name="MACD 柱",
            marker_color=macd_colors, opacity=0.75
        ),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["macd_dif"], mode="lines", name="DIF",
            line=dict(color="#2563EB", width=1.3)
        ),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=sub["macd_dea"], mode="lines", name="DEA",
            line=dict(color="#F59E0B", width=1.3)
        ),
        row=3, col=1,
    )

    fig.update_layout(
        title=dict(text=title_text, font=dict(size=16, color="#0F172A")),
        height=720,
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


def build_muse_multidim_table(df, sig):
    """產生 Muse 7 大量化模組多維度拆解與結構評估表"""
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last
    c = float(last["close"])
    kalman = float(last["kalman"])
    kalman_prev = float(prev["kalman"])
    vwap = float(last["vwap"])
    rsi = float(last["rsi"])
    zscore = float(last["zscore"])
    ob_res = float(last["ob_res"])
    ob_sup = float(last["ob_sup"])
    vol = float(last["volume"])
    vol_ma = float(df["volume"].tail(10).mean()) if len(df) >= 1 else 1.0
    vol_ratio = vol / max(vol_ma, 1.0)

    dist_res_pct = ((ob_res - c) / c * 100.0) if c > 0 else 0.0
    dist_sup_pct = ((c - ob_sup) / c * 100.0) if c > 0 else 0.0

    rows = [
        {
            "分析維度 (Muse 7模組)": "1. 趨勢結構 (Supertrend + EMA20)",
            "即時數值": f"ST={'多頭(紅)' if last['st_dir']==1 else '空頭(綠)'} / EMA20={last['ema20']:.2f}",
            "多空判定": "🔴 偏多" if (last["st_dir"] == 1 and c >= last["ema20"]) else ("🟢 偏空" if last["st_dir"] == -1 else "⚪ 中性"),
            "技術判讀說明": "價格站穩均線且 Supertrend 翻紅為順勢多方結構",
        },
        {
            "分析維度 (Muse 7模組)": "2. Kalman 濾波趨勢斜率",
            "即時數值": f"Kalman={kalman:.2f} (斜率 {kalman - kalman_prev:+.2f})",
            "多空判定": "🔴 向上發散" if (c >= kalman and kalman >= kalman_prev) else ("🟢 向下壓制" if c < kalman else "🟠 橫盤整理"),
            "技術判讀說明": "過濾雜訊後的核心趨勢中軸，斜率翻正代表動能轉強",
        },
        {
            "分析維度 (Muse 7模組)": "3. VWAP 機構日內成本線",
            "即時數值": f"VWAP={vwap:.2f} (乖離 {(c - vwap)/max(vwap,1)*100:+.2f}%)",
            "多空判定": "🔴 成本之上" if c >= vwap else "🟢 成本之下",
            "技術判讀說明": "機構與當沖大戶平均持倉成本，站上代表買盤佔優",
        },
        {
            "分析維度 (Muse 7模組)": "4. Z-Score 統計均值回歸",
            "即時數值": f"Z-Score = {zscore:+.2f} σ",
            "多空判定": "⚠️ 過熱防追高" if zscore >= 2.0 else ("💡 超跌反彈區" if zscore <= -2.0 else "✅ 常態波動區"),
            "技術判讀說明": "超過 ±2.0σ 代表短線偏離均值過大，防範反向均值回歸",
        },
        {
            "分析維度 (Muse 7模組)": "5. RSI (14) 相對強弱動能",
            "即時數值": f"RSI = {rsi:.1f}",
            "多空判定": "🔴 多方強勢" if rsi >= 55 else ("🟢 空方弱勢" if rsi <= 45 else "⚪ 多空均衡"),
            "技術判讀說明": "50 以上為多方控盤區；高於 75 留意短線獲利了結",
        },
        {
            "分析維度 (Muse 7模組)": "6. 量能突波與資金參與度",
            "即時數值": f"量比 = {vol_ratio:.2f}x (現量/10均量)",
            "多空判定": "🔥 帶量表態" if vol_ratio >= 1.2 else "💧 量能溫和",
            "技術判讀說明": "突破關鍵位需搭配 1.2 倍以上量能確認真突破",
        },
        {
            "分析維度 (Muse 7模組)": "7. SMC Order Block 壓力/支撐",
            "即時數值": f"壓力 {ob_res:.2f} (+{dist_res_pct:.1f}%) / 支撐 {ob_sup:.2f} (-{dist_sup_pct:.1f}%)",
            "多空判定": "🟢 接近支撐區" if dist_sup_pct <= 1.2 else ("🔴 逼近壓力區" if dist_res_pct <= 1.2 else "⚪ 位於箱體中段"),
            "技術判讀說明": "評估上方空間與下方防守距離，計算風報比依據",
        },
    ]
    return pd.DataFrame(rows)


# === 取得市場快照與名稱對照表 ===
hot_list, mkt_stats = _cached_snapshot()
name_map = _cached_name_map()

if "active_symbol" not in st.session_state:
    st.session_state["active_symbol"] = "2330"

# ==============================================================================
# 完整恢復：左側邊欄清單（市場分類 + 標的清單一鍵切換 + 預設參數）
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
    if sb_filter_kw:
        filtered_pool = [x for x in sidebar_pool if sb_filter_kw in x.upper()] or sidebar_pool
    else:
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
    st.markdown("### ⚙️ 回測預設參數")
    default_cap = st.number_input("預設回測本金", min_value=10000, max_value=50000000, value=100000, step=50000)
    default_disc = st.selectbox("台股手續費折讓", [0.28, 0.30, 0.50, 0.60, 1.00], index=0)
    st.caption("註：台股嚴格執行整張制（1張=1,000股，無零股），若本金不足1張將自動匹配。")

# === 頂部精簡狀態列 + 刷新按鈕 ===
top_l, top_r = st.columns([6.5, 1.2])
with top_l:
    st.markdown(
        f"""
        <div class="status-strip">
            <span><b>📊 POPCO V1/V2 & Muse AI 多維度量化戰情室</b></span>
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
        "📈 1. K線看盤 & 多維度分析",
        "⚡ 2. 雙階段每日重置當沖回測",
        "🔥 3. 全市場強弱勢排行總覽",
        "🧭 4. 多標的共振掃描器",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

# ==============================================================================
# 分頁 1：K線看盤 & 多維度分析（自由查詢欄置頂於 K 線圖正上方 + 完整維度分析）
# ==============================================================================
if "1." in mode:
    # >>> 置頂：自由查詢台股 & 美股個股/ETF（名稱或代號） <<<
    q1, q2, q3, q4 = st.columns([2.8, 0.9, 0.9, 0.8])
    with q1:
        free_input = st.text_input(
            "🔍 自由查詢台股 & 美股個股/ETF（名稱或代號，亦可從左側清單點選）",
            value=st.session_state.get("active_symbol", "2330"),
            placeholder="輸入代號或名稱，如：2330、緯創、0050、00919、NVDA、QQQ",
            key="free_search_box",
        ).strip()
    with q2:
        tf_label = st.selectbox("K線週期", ["5分", "1分", "3分", "15分", "60分", "日K"], index=0)
        tf_code = {"5分": "5m", "1分": "1m", "3分": "3m", "15分": "15m", "60分": "60m", "日K": "1d"}[tf_label]
    with q3:
        pp_label = st.selectbox("資料範圍", ["5日", "1日", "1月", "3月", "6月", "1年"], index=0)
        period_code = {"5日": "5d", "1日": "1d", "1月": "1mo", "3月": "3mo", "6月": "6mo", "1年": "1y"}[pp_label]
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

    with st.spinner(f"正在載入 {resolved_sym}（{tf_label}）即時K線與多維度量化指標..."):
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
            <div class="metric-sub">時間：{sig['date']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-title">POPCO V2 / Muse 綜合判定</div>
            <div class="metric-val" style="font-size:1.05rem;">{sig['bias']}</div>
            <div class="metric-sub">V2 總分：{sig['popco_v2']:+.2f}（滿分 ±5.5）</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c3:
        v1_txt = "🔴 V1 偏多" if sig["popco_v1"] > 0 else ("🟢 V1 偏空" if sig["popco_v1"] < 0 else "⚪ V1 中性")
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-title">POPCO V1 vs V2 雙引擎對照</div>
            <div class="metric-val" style="font-size:1.05rem;">V1: {v1_txt} ({sig['popco_v1']:+d})</div>
            <div class="metric-sub">V2 已納入 Kalman 與 VWAP 濾網</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-title">核心位階（Kalman / VWAP / Z-Score）</div>
            <div class="metric-val" style="font-size:1.02rem;">{sig['kalman']} / {sig['vwap']} / {sig['zscore']:+.2f}σ</div>
            <div class="metric-sub">RSI(14)：{sig['rsi']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-title">SMC 關鍵價位與風控點位</div>
            <div class="metric-val" style="font-size:1.02rem;">進 {sig['entry_long']} ｜ 損 {sig['sl_long']} ｜ 利 {sig['tp_long']}</div>
            <div class="metric-sub">OB支撐 {sig['ob_sup']} / OB壓力 {sig['ob_res']}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    # 主 K 線 + 成交量 + MACD 三層圖表
    st.plotly_chart(plot_kline_chart(ind_df, header_title, bars=show_bars), use_container_width=True)

    # === 完整恢復：Muse 7 大量化模組多維度分析明細與多空診斷 ===
    st.markdown("### 🧬 Muse AI 7 大量化模組多維度深度診斷")
    multidim_df = build_muse_multidim_table(ind_df, sig)
    st.dataframe(multidim_df, use_container_width=True, hide_index=True)

# ==============================================================================
# 分頁 2：雙階段每日重置當沖回測
# ==============================================================================
elif "2." in mode:
    st.subheader("⚡ 雙階段每日重置當沖回測引擎（台股嚴格整張制 1,000 股 + 自動資金匹配）")

    b1, b2, b3, b4, b5 = st.columns([1.8, 1.1, 1.1, 1.1, 1.0])
    with b1:
        bt_query = st.text_input(
            "回測標的（台股/美股代號或名稱）",
            value=st.session_state.get("active_symbol", "3231"),
            placeholder="例如：3231、緯創、2330、0050、NVDA",
        ).strip()
    with b2:
        bt_days = st.selectbox("回測交易日區間", [10, 20, 30, 60, 120], index=2)
    with b3:
        bt_cap = st.number_input("初始設定本金 (TWD/USD)", min_value=10000, max_value=50000000, value=int(default_cap), step=50000)
    with b4:
        disc_opts = [0.28, 0.30, 0.50, 0.60, 1.00]
        bt_disc = st.selectbox("台股手續費折讓", disc_opts, index=disc_opts.index(default_disc))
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
# 分頁 3：全市場強弱勢排行總覽
# ==============================================================================
elif "3." in mode:
    st.subheader("🔥 全市場熱門成交量與波段強弱勢標的總覽")
    t1, t2, t3 = st.tabs(["🇹🇼 台股熱門排行", "🇹🇼 台股 ETF 專區", "🇺🇸 美股 & 美股 ETF"])
    with t1:
        cols = st.columns(5)
        for idx, item in enumerate(hot_list[:25]):
            with cols[idx % 5]:
                if st.button(item, key=f"btn_tw_{idx}", use_container_width=True):
                    st.session_state["active_symbol"] = item.split()[0]
                    st.rerun()
    with t2:
        cols = st.columns(4)
        for idx, item in enumerate(TW_ETF_LIST):
            with cols[idx % 4]:
                if st.button(item, key=f"btn_etf_{idx}", use_container_width=True):
                    st.session_state["active_symbol"] = item.split()[0]
                    st.rerun()
    with t3:
        cols = st.columns(4)
        for idx, item in enumerate(US_DEFAULT_LIST):
            with cols[idx % 4]:
                if st.button(item, key=f"btn_us_{idx}", use_container_width=True):
                    st.session_state["active_symbol"] = item.split()[0]
                    st.rerun()

# ==============================================================================
# 分頁 4：多標的共振掃描器
# ==============================================================================
elif "4." in mode:
    st.subheader("🧭 多標的 POPCO V1/V2 & Muse 多維度共振掃描器")
    scan_choice = st.selectbox("選擇掃描群組", ["台股熱門前 12 檔", "台股核心 ETF", "美股科技七巨頭 & ETF"])
    if "熱門" in scan_choice:
        scan_targets = [x.split()[0] for x in hot_list[:12]]
    elif "ETF" in scan_choice and "台股" in scan_choice:
        scan_targets = [x.split()[0] for x in TW_ETF_LIST]
    else:
        scan_targets = [x.split()[0] for x in US_DEFAULT_LIST[:12]]

    if st.button("🚀 開始執行多維度即時共振掃描"):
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
                    "Muse 綜合方向": sg["bias"],
                    "Kalman 趨勢": sg["kalman"],
                    "VWAP": sg["vwap"],
                    "Z-Score": sg["zscore"],
                    "RSI": sg["rsi"],
                    "參考進場": sg["entry_long"],
                    "參考停利": sg["tp_long"],
                })
            prog.progress((i + 1) / len(scan_targets))
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("目前無法取得即時掃描數據，請稍後再試。")
