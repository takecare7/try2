import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
from apscheduler.schedulers.background import BackgroundScheduler

from quant_data import (
    resolve_free_query,
    fetch_popco_v2_model,
    fetch_institutional_data,
    fetch_market_breadth_and_sectors,
    get_recent_trade_dates,
    fetch_twse_all_liquid,
    format_sym_name,
)
from quant_engine import (
    compute_luxalgo_smc_full,
    run_daily_100_trades_backtest,
    get_yesterday_daytrade_ranking,
    get_market_8_signals,
    job_0830,
    job_0930,
    job_1530,
)

st.set_page_config(page_title="POPCO V2 全球量化戰情室", layout="wide", initial_sidebar_state="expanded")

# --- 手機與電腦雙版自適應白色主題 CSS ---
st.markdown("""
<style>
    .stApp { background-color: #ffffff; color: #0f172a; }
    [data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; }
    .diamond-bull {
        background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%);
        border-left: 6px solid #e11d48;
        border: 1px solid #fecdd3;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
        line-height: 1.65;
    }
    .diamond-bear {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border-left: 6px solid #16a34a;
        border: 1px solid #bbf7d0;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
        line-height: 1.65;
    }
    .diamond-title {
        font-size: 1.12rem;
        font-weight: 800;
        letter-spacing: 0.3px;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 8px;
        margin-bottom: 12px;
    }
    .kpi-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 8px 10px;
    }
    .kpi-label {
        font-size: 0.75rem;
        color: #64748b;
        margin-bottom: 3px;
        font-weight: 600;
    }
    .kpi-val {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0f172a;
        word-break: break-word;
        line-height: 1.3;
    }
    .breadth-box {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }
    @media (max-width: 768px) {
        .block-container { padding: 0.7rem 0.5rem 2rem 0.5rem !important; }
        h1 { font-size: 1.25rem !important; margin-bottom: 0.3rem !important; }
        .diamond-title { font-size: 0.98rem !important; }
        .kpi-grid { grid-template-columns: repeat(2, 1fr); gap: 6px; }
        .kpi-val { font-size: 0.88rem !important; }
        .stTabs [data-baseweb="tab"] { padding: 6px 8px !important; font-size: 0.8rem !important; }
    }
</style>
""", unsafe_allow_html=True)

TW_ETF_PRESETS = [
    "0050 元大台灣50", "0056 元大高股息", "00878 國泰永續高股息",
    "00919 群益台灣精選高息", "00929 復華台灣科技優息", "00940 元大台灣價值高息",
    "00632R 元大台灣50反1", "00679B 元大美債20年", "00687B 國泰20年美債",
    "00713 元大台灣高息低波", "00915 凱基優選高股息30", "00881 國泰台灣5G+"
]

US_PRESETS = [
    "NVDA 輝達", "AAPL 蘋果", "TSLA 特斯拉", "MSFT 微軟", "AMZN 亞馬遜",
    "META 臉書", "GOOGL 谷歌", "AMD 超微", "AVGO 博通", "TSM 台積電ADR",
    "QQQ 納斯達克100", "SPY 標普500", "SOXX 費城半導體", "MU 美光"
]

if "active_query" not in st.session_state:
    st.session_state["active_query"] = "3037 欣興"


@st.cache_data(ttl=600, show_spinner=False)
def _get_sidebar_tw_hot():
    syms = fetch_twse_all_liquid(max_price=9999.0, top_n=35)
    labels = [format_sym_name(s) for s in syms]
    return labels if labels else ["2330 台積電", "3037 欣興", "3231 緯創", "2317 鴻海", "2454 聯發科"]


# --- 1. 標題列與即時刷新按鈕 ---
col_t1, col_t2 = st.columns([4, 1])
with col_t1:
    st.title("🚀 POPCO V2 — 零延遲雙態量化戰情室")
with col_t2:
    if st.button("⚡ 即時同步刷新", use_container_width=True):
        fetch_market_breadth_and_sectors.clear()
        get_market_8_signals.clear()
        st.rerun()


# --- 2. 安全啟動背景排程 ---
@st.cache_resource
def start_scheduler():
    try:
        tw_tz = pytz.timezone('Asia/Taipei')
        scheduler = BackgroundScheduler(timezone=tw_tz)
        scheduler.add_job(job_0830, 'cron', day_of_week='mon-fri', hour=8, minute=30, id='job_0830', replace_existing=True)
        scheduler.add_job(job_0930, 'cron', day_of_week='mon-fri', hour=9, minute=30, id='job_0930', replace_existing=True)
        scheduler.add_job(job_1530, 'cron', day_of_week='mon-fri', hour=15, minute=30, id='job_1530', replace_existing=True)
        if not scheduler.running:
            scheduler.start()
        return scheduler
    except Exception:
        return None


start_scheduler()

# --- 3. 左側邊欄：市場清單（與上方自由查詢欄雙向連動）+ 圖層控制 + Telegram 推播 ---
with st.sidebar:
    st.header("📋 市場標的清單（與上方查詢連動）")
    list_cat = st.radio(
        "清單分類",
        ["🔥 台股熱門排行", "🇹🇼 台股 ETF 專區", "🇺🇸 美股 & 美股 ETF"],
        index=0,
        horizontal=False,
    )
    if "台股熱門" in list_cat:
        pool_items = _get_sidebar_tw_hot()
    elif "台股 ETF" in list_cat:
        pool_items = TW_ETF_PRESETS
    else:
        pool_items = US_PRESETS

    kw_filter = st.text_input("快速過濾清單", placeholder="輸入代號或名稱...").strip().upper()
    filtered_items = [x for x in pool_items if kw_filter in x.upper()] if kw_filter else pool_items
    if not filtered_items:
        filtered_items = pool_items

    sb_pick = st.selectbox("選擇標的（點選後按套用或直接上方輸入）", filtered_items, index=0)
    if st.button("📌 載入此左側標的至圖表", use_container_width=True):
        st.session_state["active_query"] = sb_pick
        st.session_state["top_free_input"] = sb_pick
        st.rerun()

    st.divider()
    st.header("📐 POPCO V2 & LuxAlgo SMC 圖層控制")
    show_diamonds = st.checkbox("K線圖顯示關鍵轉折菱形標記", value=True)
    show_st10 = st.checkbox("Supertrend 短線 (ATR 10) [紅多綠空]", value=True)
    show_st50 = st.checkbox("Supertrend 中波段 (ATR 50) [紅多綠空]", value=True)
    show_st100 = st.checkbox("Supertrend 長趨勢 (ATR 100) [紅多綠空]", value=True)
    show_kr = st.checkbox("Epanechnikov 最優核回歸線", value=True)
    st.divider()
    st.subheader("🏦 LuxAlgo Smart Money Concepts")
    show_smc_struct = st.checkbox("SMC 市場結構 (BOS / CHoCH & EQH/EQL)", value=True)
    show_smc_ob = st.checkbox("SMC 機構訂單塊 (Internal & Swing OB)", value=True)
    show_smc_fvg = st.checkbox("SMC 失衡缺口 (Fair Value Gaps)", value=False)
    show_smc_pd = st.checkbox("SMC 溢價/折價區 (Premium/Discount)", value=False)

    st.divider()
    st.header("📲 Telegram 推播設定與測試")
    st.caption("若尚未設定 Streamlit Secrets，可直接於下方填入測試：")
    manual_token = st.text_input("Telegram Bot Token", type="password", placeholder="123456:ABC-DEF...")
    manual_chat_id = st.text_input("Telegram Chat ID", placeholder="-100123456789 或 個人ID")

    if st.button("測試【08:30 盤前早報】", use_container_width=True):
        ok, msg = job_0830(manual_token, manual_chat_id)
        st.success(msg) if ok else st.error(msg)
    if st.button("測試【09:30 盤中動能】", use_container_width=True):
        ok, msg = job_0930(manual_token, manual_chat_id)
        st.success(msg) if ok else st.error(msg)
    if st.button("測試【15:30 盤後法人】", use_container_width=True):
        ok, msg = job_1530(manual_token, manual_chat_id)
        st.success(msg) if ok else st.error(msg)

# --- 4. 全市場漲跌停家數 & 產業別列表（支援回溯近 10 交易日） ---
col_b1, col_b2 = st.columns([1.2, 3.8])
with col_b1:
    trade_dates = get_recent_trade_dates(10)
    sel_breadth_date = st.selectbox("📆 漲跌家數/產業日期（近10日）", trade_dates, index=0)

with col_b2:
    try:
        breadth = fetch_market_breadth_and_sectors(sel_breadth_date)
        st.markdown(f"""
        <div class="breadth-box" style="margin-top: 22px;">
            <div>
                <span style="font-size:0.85rem; color:#475569; font-weight:700;">📊 全市場漲跌家數（{breadth['data_date']}）：</span>
                <span style="color:#dc2626; font-weight:800; font-size:1.05rem;">🔴 上漲 {breadth['up_cnt']} 家（漲停 {breadth['limit_up_cnt']} 家）</span>
                <span style="margin: 0 8px; color:#94a3b8;">｜</span>
                <span style="color:#16a34a; font-weight:800; font-size:1.05rem;">🟢 下跌 {breadth['dn_cnt']} 家（跌停 {breadth['limit_dn_cnt']} 家）</span>
                <span style="margin: 0 8px; color:#94a3b8;">｜</span>
                <span style="color:#64748b; font-size:0.88rem;">平盤 {breadth['flat_cnt']} 家</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    except Exception as e:
        breadth = {"data_date": sel_breadth_date, "up_sectors": pd.DataFrame(), "dn_sectors": pd.DataFrame()}
        st.warning(f"全市場漲跌家數暫時無法連線：{e}")

with st.expander(f"🏭 查看【{breadth.get('data_date', sel_breadth_date)} 上漲產業別 / 下跌產業別】輪動排行", expanded=False):
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown("#### 🔴 上漲產業別（強勢資金流入）")
        if not breadth["up_sectors"].empty:
            st.dataframe(breadth["up_sectors"], use_container_width=True, hide_index=True)
        else:
            st.info("該交易日無上漲產業數據")
    with col_s2:
        st.markdown("#### 🟢 下跌產業別（弱勢資金流出）")
        if not breadth["dn_sectors"].empty:
            st.dataframe(breadth["dn_sectors"], use_container_width=True, hide_index=True)
        else:
            st.info("該交易日無下跌產業數據")

# --- 5. 大盤方向即時 8 訊號燈號看板 ---
try:
    mkt_8 = get_market_8_signals()
    if mkt_8.get("signals"):
        sig_html = " ｜ ".join([f"{'🔴' if ok else '⚪'} {name}" for name, ok in mkt_8["signals"]])
        st.info(
            f"**大盤方向即時版**：加權 `{mkt_8['curr']}` ({mkt_8['chg_pct']:+.2f}%) ｜ "
            f"5分K KD: K{mkt_8['k']} D{mkt_8['d']} ({mkt_8['kd_status']}) ｜ "
            f"綜合判定：**{mkt_8['advice']} (分數 {mkt_8['score']:+d})**\n\n{sig_html}"
        )
except Exception:
    pass

# --- 6. 置頂於圖表正上方：自由查詢台股 & 美股個股/ETF（與左側清單完全同步） ---
c1, c2, c3 = st.columns([2.4, 1, 1.1])
with c1:
    user_query = st.text_input(
        "🔍 自由查詢台股 & 美股個股/ETF（名稱或代號，與左側清單同步）",
        value=st.session_state.get("active_query", "3037 欣興"),
        placeholder="台股輸入：欣興、鴻海、3037、00919 ｜ 美股輸入：NVDA、AAPL、TSLA、輝達...",
        key="top_free_input",
    )
    if user_query and user_query != st.session_state.get("active_query"):
        st.session_state["active_query"] = user_query

with c2:
    period = st.selectbox("📅 K線區間", ["5d", "1mo", "3mo", "6mo", "1y", "2y"], index=3)
with c3:
    interval_map = {
        "日線 (1d)": "1d",
        "週線 (1wk)": "1wk",
        "60分鐘 (60m)": "60m",
        "30分鐘 (30m)": "30m",
        "15分鐘 (15m)": "15m",
        "5分鐘 (5m)": "5m"
    }
    interval_label = st.selectbox("⏱️ 時間分段", list(interval_map.keys()), index=0)
    interval = interval_map[interval_label]

display_label, yf_symbol = resolve_free_query(st.session_state["active_query"])

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 POPCO V2 綜合戰情室",
    "⚡ 每日10萬(百筆當沖回測)",
    "🔥 昨日當沖排行",
    "🏦 三大法人雷達"
])

# === 分頁 1：POPCO V2 統一整合戰情室 ===
with tab1:
    with st.spinner(f"正在載入 {display_label} ({yf_symbol}) 最新行情與 POPCO V2 模型..."):
        df, meta = fetch_popco_v2_model(yf_symbol, period=period, interval=interval)

    if df is not None and meta is not None:
        p_info = meta['popco']
        cards = meta['summary_cards']
        smc_full = compute_luxalgo_smc_full(df)
        last = df.iloc[-1]
        prev_c = df['Close'].iloc[-2]
        chg_pct = ((last['Close'] - prev_c) / prev_c) * 100
        chg_color = "#dc2626" if chg_pct >= 0 else "#16a34a"

        if meta.get("is_realtime"):
            st.success(f"⚡ 已同步官方最新數據（來源：{meta.get('sync_source', '官方同步')}｜最新K棒：{meta.get('latest_date', '')}）")

        for warn in meta.get("safety_warnings", []):
            st.error(warn)

        # 1. 唯一統一決策主卡片
        card_class = "diamond-bull" if p_info['side'] == "BULL" else "diamond-bear"
        st.markdown(f"""
        <div class="{card_class}">
            <div class="diamond-title">{p_info['strength_title']}</div>
            🎯 <b>建議進場區間：</b><code>{p_info['entry']}</code> ｜
            ✅ <b>動態停利目標：</b><code>{p_info['tp']}</code> ｜
            🛑 <b>ATR 移動停損：</b><code>{p_info['sl']}</code> ｜
            💰 <b>基本估值：</b><code>{meta.get('pe_status', '')}</code>
        </div>
        """, unsafe_allow_html=True)

        # 2. 五項關鍵指標卡片
        st.markdown(f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">最新收盤 ({meta.get('latest_date', '')})</div>
                <div class="kpi-val">{last['Close']:.2f} <span style="color:{chg_color}; font-size:0.82rem;">({chg_pct:+.2f}%)</span></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">ST 三線共振 (10/50/100)</div>
                <div class="kpi-val">{cards['st']}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Epanechnikov 核回歸</div>
                <div class="kpi-val">{cards['kernel']}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">轉折型態 & 均量比</div>
                <div class="kpi-val">{meta.get('rev_tag', '無')} ({meta.get('vol_ratio', 1.0)}x)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">LazyBear 擠壓動能</div>
                <div class="kpi-val">{cards['sqz']}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # 3. 統一整合區：左邊六角雷達圖 + 右邊六維度解析總表
        col_u1, col_u2 = st.columns([1, 1.8])
        with col_u1:
            u_scores = meta.get("unified_scores", {})
            if u_scores:
                cats = list(u_scores.keys())
                vals = list(u_scores.values())
                line_c = '#e11d48' if p_info['side'] == "BULL" else '#16a34a'
                fill_c = 'rgba(225, 29, 72, 0.20)' if p_info['side'] == "BULL" else 'rgba(22, 163, 74, 0.20)'
                radar_fig = go.Figure(data=go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=cats + [cats[0]],
                    fill='toself',
                    fillcolor=fill_c,
                    line=dict(color=line_c, width=2.2)
                ))
                radar_fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    showlegend=False,
                    height=265,
                    margin=dict(l=35, r=35, t=35, b=20),
                    title=dict(
                        text=f"POPCO V2 綜合評分：{meta.get('unified_total', 0)} 分",
                        font=dict(size=14)
                    )
                )
                st.plotly_chart(radar_fig, use_container_width=True, config={"displayModeBar": False})

        with col_u2:
            st.markdown("#### 📋 POPCO V2 六維度統一解析總表")
            st.dataframe(pd.DataFrame(meta['model_list']), use_container_width=True, hide_index=True)

        # 4. K線主圖與副圖（原版三層專業圖表）
        x_axis = df['Bar_Label']
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            vertical_spacing=0.03, row_heights=[0.65, 0.13, 0.22],
            subplot_titles=(f"{display_label} ({yf_symbol}) - {interval_label}", "成交量", "Squeeze Momentum 擠壓動能")
        )

        BULL_COLOR = '#ef5350'
        BEAR_COLOR = '#26a69a'

        fig.add_trace(go.Candlestick(
            x=x_axis, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
            name="K線", increasing_line_color=BULL_COLOR, decreasing_line_color=BEAR_COLOR,
            increasing_fillcolor=BULL_COLOR, decreasing_fillcolor=BEAR_COLOR
        ), row=1, col=1)

        if show_diamonds and 'Plot_Diamond' in df.columns:
            bull_mask = df['Plot_Diamond'] > 0
            bear_mask = df['Plot_Diamond'] < 0
            if bull_mask.any():
                fig.add_trace(go.Scatter(
                    x=x_axis[bull_mask], y=df.loc[bull_mask, 'Low'] * 0.992,
                    mode='markers+text', text=[f"Lv.{int(v)}" for v in df.loc[bull_mask, 'Plot_Diamond']],
                    textposition='bottom center', textfont=dict(color='#e11d48', size=10, family='Arial Black'),
                    name='紅菱形(偏多轉折)', marker=dict(symbol='diamond', size=11, color='#e11d48', line=dict(color='#ffffff', width=1.2))
                ), row=1, col=1)
            if bear_mask.any():
                fig.add_trace(go.Scatter(
                    x=x_axis[bear_mask], y=df.loc[bear_mask, 'High'] * 1.008,
                    mode='markers+text', text=[f"Lv.{abs(int(v))}" for v in df.loc[bear_mask, 'Plot_Diamond']],
                    textposition='top center', textfont=dict(color='#16a34a', size=10, family='Arial Black'),
                    name='綠菱形(偏空轉折)', marker=dict(symbol='diamond', size=11, color='#16a34a', line=dict(color='#ffffff', width=1.2))
                ), row=1, col=1)

        if show_st10:
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST10_Up'], mode='lines', name='ST10 多(紅)', line=dict(color='#dc2626', width=1.8)), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST10_Dn'], mode='lines', name='ST10 空(綠)', line=dict(color='#16a34a', width=1.8)), row=1, col=1)
        if show_st50:
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST50_Up'], mode='lines', name='ST50 多(紅)', line=dict(color='#ea580c', width=2.2, dash='dash')), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST50_Dn'], mode='lines', name='ST50 空(綠)', line=dict(color='#0d9488', width=2.2, dash='dash')), row=1, col=1)
        if show_st100:
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST100_Up'], mode='lines', name='ST100 長多(紅)', line=dict(color='#991b1b', width=2.8, dash='dot')), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST100_Dn'], mode='lines', name='ST100 長空(綠)', line=dict(color='#15803d', width=2.8, dash='dot')), row=1, col=1)

        if show_kr:
            fig.add_trace(go.Scatter(x=x_axis, y=df['Kernel_MA'], mode='lines', name='Epanechnikov 核線', line=dict(color='#2563eb', width=2.4)), row=1, col=1)

        if show_smc_struct:
            for st_item in smc_full['structures']:
                x0, x1 = x_axis.iloc[st_item['start_idx']], x_axis.iloc[st_item['end_idx']]
                mid_i = (st_item['start_idx'] + st_item['end_idx']) // 2
                s_col = '#dc2626' if st_item['bias'] == 1 else '#16a34a'
                fig.add_shape(type="line", x0=x0, y0=st_item['price'], x1=x1, y1=st_item['price'], line=dict(color=s_col, width=1.2, dash=('dash' if st_item['level'] == 'Internal' else 'solid')), row=1, col=1)
                fig.add_annotation(x=x_axis.iloc[mid_i], y=st_item['price'], text=st_item['tag'], showarrow=False, yshift=9 if st_item['bias'] == 1 else -9, font=dict(size=9 if st_item['level'] == 'Internal' else 11, color=s_col, family='Arial Black'), row=1, col=1)

            for eq in smc_full['eq_levels']:
                x0, x1 = x_axis.iloc[eq['start_idx']], x_axis.iloc[eq['end_idx']]
                e_col = '#16a34a' if eq['type'] == 'EQH' else '#dc2626'
                fig.add_shape(type="line", x0=x0, y0=eq['price'], x1=x1, y1=eq['price'], line=dict(color=e_col, width=1, dash='dot'), row=1, col=1)
                fig.add_annotation(x=x1, y=eq['price'], text=eq['type'], showarrow=False, yshift=9 if eq['type'] == 'EQH' else -9, font=dict(size=9, color=e_col), row=1, col=1)

        if show_smc_ob:
            for ob in smc_full['internal_obs']:
                fig.add_shape(type="rect", x0=x_axis.iloc[ob['start_idx']], y0=ob['bottom'], x1=x_axis.iloc[-1], y1=ob['top'], fillcolor=("rgba(239, 68, 68, 0.14)" if ob['bias'] == 1 else "rgba(22, 163, 74, 0.14)"), line=dict(color=("#ef4444" if ob['bias'] == 1 else "#16a34a"), width=1, dash="dot"), layer="below", row=1, col=1)
            for ob in smc_full['swing_obs']:
                fig.add_shape(type="rect", x0=x_axis.iloc[ob['start_idx']], y0=ob['bottom'], x1=x_axis.iloc[-1], y1=ob['top'], fillcolor=("rgba(220, 38, 38, 0.20)" if ob['bias'] == 1 else "rgba(21, 128, 61, 0.20)"), line=dict(color=("#dc2626" if ob['bias'] == 1 else "#15803d"), width=1.5), layer="below", row=1, col=1)

        if show_smc_fvg:
            for fvg in smc_full['fvgs']:
                fig.add_shape(type="rect", x0=x_axis.iloc[fvg['start_idx']], y0=fvg['bottom'], x1=x_axis.iloc[fvg['end_idx']], y1=fvg['top'], fillcolor=("rgba(244, 63, 94, 0.14)" if fvg['bias'] == 1 else "rgba(16, 185, 129, 0.14)"), line=dict(width=0), layer="below", row=1, col=1)

        if show_smc_pd and smc_full['pd_zones']:
            pdz = smc_full['pd_zones']
            x0, x1 = x_axis.iloc[max(0, len(x_axis) - 40)], x_axis.iloc[-1]
            fig.add_shape(type="rect", x0=x0, y0=pdz['premium_bottom'], x1=x1, y1=pdz['top'], fillcolor="rgba(22, 163, 74, 0.12)", line=dict(width=0), layer="below", row=1, col=1)
            fig.add_shape(type="rect", x0=x0, y0=pdz['bottom'], x1=x1, y1=pdz['discount_top'], fillcolor="rgba(220, 38, 38, 0.12)", line=dict(width=0), layer="below", row=1, col=1)
            fig.add_shape(type="line", x0=x0, y0=pdz['equilibrium'], x1=x1, y1=pdz['equilibrium'], line=dict(color="#64748b", width=1, dash="dash"), row=1, col=1)

        vol_colors = [BULL_COLOR if c >= o else BEAR_COLOR for c, o in zip(df['Close'], df['Open'])]
        fig.add_trace(go.Bar(x=x_axis, y=df['Volume'], name='成交量', marker_color=vol_colors), row=2, col=1)
        fig.add_trace(go.Bar(x=x_axis, y=df['SQZ_Val'], name='SQZ動能', marker_color=df['SQZ_Color']), row=3, col=1)
        fig.add_trace(go.Scatter(x=x_axis, y=np.zeros(len(df)), mode='markers', name='擠壓點', marker=dict(symbol='cross', size=5, color=df['SQZ_DotColor'])), row=3, col=1)

        fig.update_xaxes(type='category', nticks=10)
        fig.update_yaxes(fixedrange=False)
        fig.update_layout(
            template="plotly_white", xaxis_rangeslider_visible=False, height=750,
            dragmode="pan", hovermode="x unified", margin=dict(l=8, r=8, t=75, b=15),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10))
        )
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": False, "responsive": True})
    else:
        st.warning(f"查無 `{st.session_state['active_query']}` 在 `{interval_label}` 下的有效行情資料，請確認名稱或切換較長區間。")

# === 分頁 2：每日 10 萬重置 + 每日至少 100 筆當沖模擬 ===
with tab2:
    st.subheader(f"⚡ {display_label} — 每日 10 萬本金重置（每日高頻當沖模擬）")
    c_bt1, c_bt2, c_bt3 = st.columns(3)
    trades_per_day = c_bt1.number_input("每日模擬當沖筆數（至少 100 筆）", min_value=100, max_value=500, value=100, step=20)
    fee_disc = c_bt2.slider("券商手續費折數", 0.10, 1.00, 0.28, 0.02)
    bt_period = c_bt3.selectbox("模擬回測區間", ["1mo", "3mo", "6mo"], index=0)

    trades_df, day_df, bt_sum = run_daily_100_trades_backtest(
        yf_symbol, period=bt_period, daily_capital=100000, trades_per_day=int(trades_per_day), fee_discount=fee_disc
    )
    if trades_df is not None and not trades_df.empty and bt_sum and "錯誤" not in bt_sum:
        if bt_sum.get("自動調整資金"):
            st.info(f"💡 **台股整張自動資金匹配**：因 {display_label} 股價高於 100 元（1張超過10萬），系統已自動調配匹配本金為 **{bt_sum['實際匹配本金']:,} 元** 進行模擬（嚴格整張制 1,000 股，無零股）。")

        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("總模擬天數", f"{bt_sum['回測天數']} 天")
        s2.metric("累計總交易筆數", f"{bt_sum['總模擬筆數']:,} 筆")
        s3.metric("整體當沖勝率", bt_sum['總體勝率'])
        s4.metric("累計總淨利", f"${bt_sum['累計總淨利']:,}")
        s5.metric("最佳單日淨利", f"${bt_sum['最佳單日淨利']:,}")

        st.markdown("#### 📅 每日結算總表（每日開盤重置本金）")
        st.dataframe(day_df.iloc[::-1], use_container_width=True, hide_index=True)

        st.markdown(f"#### 🧾 逐筆當沖模擬明細（共 {len(trades_df):,} 筆紀錄，可依日期篩選）")
        sel_day = st.selectbox("選擇查看特定交易日明細", day_df['交易日'].iloc[::-1].tolist())
        st.dataframe(trades_df[trades_df['交易日'] == sel_day], use_container_width=True, hide_index=True)
    else:
        err_msg = bt_sum.get("錯誤", "目前無法取得足夠的歷史 K 棒進行百筆模擬，請確認標的代號。") if isinstance(bt_sum, dict) else "目前無法取得足夠的歷史 K 棒進行百筆模擬。"
        st.warning(err_msg)

# === 分頁 3：昨日當沖排行 ===
with tab3:
    st.subheader("🔥 前一交易日熱門個股 & ETF 當沖損益排行")
    rank_df = get_yesterday_daytrade_ranking()
    if not rank_df.empty:
        st.dataframe(rank_df, use_container_width=True, hide_index=True)

# === 分頁 4：三大法人雷達 ===
with tab4:
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.subheader("🏦 全市場三大法人買賣超籌碼雷達")
    with col_h2:
        if st.button("🔄 立即抓取最新法人資料", use_container_width=True):
            fetch_institutional_data.clear()

    inst_df = fetch_institutional_data()
    if not inst_df.empty:
        st.caption(f"最新證交所交易日：{inst_df['資料日期'].iloc[0]}（單位：張｜每個交易日 15:30 後更新）")
        ci1, ci2 = st.columns(2)
        with ci1:
            st.markdown("#### 🔴 外資+投信買超前 20 名")
            st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=False).head(20).drop(columns=['資料日期']), use_container_width=True, hide_index=True)
        with ci2:
            st.markdown("#### 🟢 外資+投信賣超前 20 名")
            st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=True).head(20).drop(columns=['資料日期']), use_container_width=True, hide_index=True)
    else:
        st.warning("目前無法取得證交所三大法人數據，請點擊上方「立即抓取最新法人資料」重試。")
