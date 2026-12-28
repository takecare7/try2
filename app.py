import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from quant_data import get_all_tw_tickers, resolve_custom_ticker, fetch_popco1_model, fetch_institutional_data
from quant_engine import run_daily_100_trades_backtest, get_yesterday_daytrade_ranking, job_0830, job_0930, job_1530

st.set_page_config(page_title="POPCO 1號全市場 AI 量化戰情室", layout="wide", initial_sidebar_state="collapsed")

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
        padding: 14px 18px;
        margin-bottom: 12px;
        line-height: 1.7;
    }
    .diamond-bear {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border-left: 6px solid #16a34a;
        border: 1px solid #bbf7d0;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 12px;
        line-height: 1.7;
    }
    .diamond-title {
        font-size: 1.2rem;
        font-weight: 800;
        letter-spacing: 0.5px;
    }
    @media (max-width: 768px) {
        .block-container { padding: 0.75rem 0.55rem 2rem 0.55rem !important; }
        h1 { font-size: 1.3rem !important; margin-bottom: 0.3rem !important; }
        .diamond-title { font-size: 1.05rem !important; }
        [data-testid="stMetricValue"] { font-size: 1.1rem !important; }
        .stTabs [data-baseweb="tab"] { padding: 6px 8px !important; font-size: 0.8rem !important; }
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def start_scheduler():
    tw_tz = pytz.timezone('Asia/Taipei')
    scheduler = BackgroundScheduler(timezone=tw_tz)
    scheduler.add_job(job_0830, 'cron', day_of_week='mon-fri', hour=8, minute=30, id='job_0830', replace_existing=True)
    scheduler.add_job(job_0930, 'cron', day_of_week='mon-fri', hour=9, minute=30, id='job_0930', replace_existing=True)
    scheduler.add_job(job_1530, 'cron', day_of_week='mon-fri', hour=15, minute=30, id='job_1530', replace_existing=True)
    scheduler.start()
    return scheduler

start_scheduler()

st.title("🚀 POPCO 1號 — 台股全市場 AI 量化戰情室")

# --- 全市場無限制搜尋列（支援中文模糊查詢 + 代號查詢 + 全市場清單） ---
all_tickers = get_all_tw_tickers()
ticker_names = sorted(list(all_tickers.keys()))
default_idx = ticker_names.index("2330 台積電") if "2330 台積電" in ticker_names else 0

c1, c2, c3, c4 = st.columns([2.0, 1.8, 1, 1])
with c1:
    selected_from_list = st.selectbox(f"📋 全市場清單選取 (共 {len(ticker_names)} 檔)", ticker_names, index=default_idx) if ticker_names else "2330 台積電"
with c2:
    custom_query = st.text_input("🔍 自由輸入【中文名稱】或【代號】查詢", placeholder="輸入：台積、高股息、元太、00919...")
with c3:
    period = st.selectbox("📅 K線區間", ["3mo", "6mo", "1y", "2y"], index=1)
with c4:
    interval = st.selectbox("⏱️ K線週期", ["1d", "1wk", "60m", "15m"], index=0)

raw_target = custom_query.strip() if custom_query.strip() else selected_from_list
display_label, yf_symbol = resolve_custom_ticker(raw_target, all_tickers)

# --- 側邊欄：三段式 Supertrend 與圖層開關 ---
with st.sidebar:
    st.header("📐 POPCO 1號圖層控制")
    show_st10 = st.checkbox("Supertrend 短線 (ATR 10)", value=True)
    show_st50 = st.checkbox("Supertrend 中波段 (ATR 50)", value=True)
    show_st100 = st.checkbox("Supertrend 長趨勢 (ATR 100)", value=True)
    show_kr = st.checkbox("Epanechnikov 最優核回歸線", value=True)
    show_lux = st.checkbox("LuxAlgo 機構訂單塊 (OB) & MSB", value=True)

    st.divider()
    st.header("📲 Telegram 推播控制")
    if st.button("測試【08:30 盤前】", use_container_width=True):
        st.toast("已發送" if job_0830() else "請檢查 Token")
    if st.button("測試【09:30 盤中】", use_container_width=True):
        st.toast("已發送" if job_0930() else "請檢查 Token")
    if st.button("測試【15:30 盤後】", use_container_width=True):
        st.toast("已發送" if job_1530() else "請檢查 Token")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 POPCO 1號 K線與強弱儀",
    "⚡ 每日10萬(百筆當沖回測)",
    "🔥 昨日當沖排行",
    "🏦 三大法人雷達"
])

# === 分頁 1：POPCO 1號全功能 K 線圖 + 紅綠菱形 5 級強弱儀 + 全模型清單 ===
with tab1:
    fetch_period = "1mo" if interval in ["60m", "15m"] else period
    df, meta = fetch_popco1_model(yf_symbol, period=fetch_period, interval=interval)

    if df is not None and meta is not None:
        p_info = meta['popco']
        last = df.iloc[-1]
        prev_c = df['Close'].iloc[-2]
        chg_pct = ((last['Close'] - prev_c) / prev_c) * 100

        # 1. 全新【紅/綠菱形 + 1~5級】股市強弱能量儀卡片
        card_class = "diamond-bull" if p_info['side'] == "BULL" else "diamond-bear"
        st.markdown(f"""
        <div class="{card_class}">
            <div class="diamond-title">{p_info['strength_title']}</div>
            🎯 <b>建議進場區間：</b><code>{p_info['entry']}</code> ｜
            ✅ <b>動態停利目標：</b><code>{p_info['tp']}</code> ｜
            🛑 <b>ATR 移動停損：</b><code>{p_info['sl']}</code>
        </div>
        """, unsafe_allow_html=True)

        # 2. 關鍵指標數據列
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("最新收盤", f"{last['Close']:.2f}", f"{chg_pct:+.2f}%")
        m2.metric("ST 10 (短線)", "多頭" if last['ST10_Trend'] == 1 else "空頭")
        m3.metric("ST 50 (波段)", "多頭" if last['ST50_Trend'] == 1 else "空頭")
        m4.metric("ST 100 (長線)", "多頭" if last['ST100_Trend'] == 1 else "空頭")
        m5.metric("Epanechnikov 核線", f"{last['Kernel_MA']:.2f}")

        # 3. 全模型逐項解析清單（涵蓋 ST 10/50/100、Kernel、LuxAlgo MSB/OB、LazyBear SQZ）
        with st.expander("📋 查看【全模型多維度解析清單】（點擊展開/收合）", expanded=True):
            model_df = pd.DataFrame(meta['model_list'])
            st.dataframe(model_df, use_container_width=True, hide_index=True)

        # 4. 三層式 K 線圖表
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            vertical_spacing=0.03, row_heights=[0.65, 0.13, 0.22],
            subplot_titles=(f"{display_label} ({yf_symbol})", "成交量", "Squeeze Momentum 擠壓動能")
        )

        # K線 (台灣紅漲綠跌)
        fig.add_trace(go.Candlestick(
            x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
            name="K線", increasing_line_color='#ef5350', decreasing_line_color='#26a69a',
            increasing_fillcolor='#ef5350', decreasing_fillcolor='#26a69a'
        ), row=1, col=1)

        # 三段式 Supertrend (10 / 50 / 100)
        if show_st10:
            fig.add_trace(go.Scatter(x=df.index, y=df['ST10_Up'], mode='lines', name='ST10 多', line=dict(color='#16a34a', width=1.8)), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['ST10_Dn'], mode='lines', name='ST10 空', line=dict(color='#dc2626', width=1.8)), row=1, col=1)
        if show_st50:
            fig.add_trace(go.Scatter(x=df.index, y=df['ST50_Up'], mode='lines', name='ST50 多', line=dict(color='#0d9488', width=2.2, dash='dash')), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['ST50_Dn'], mode='lines', name='ST50 空', line=dict(color='#ea580c', width=2.2, dash='dash')), row=1, col=1)
        if show_st100:
            fig.add_trace(go.Scatter(x=df.index, y=df['ST100_Up'], mode='lines', name='ST100 長多', line=dict(color='#15803d', width=2.8, dash='dot')), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['ST100_Dn'], mode='lines', name='ST100 長空', line=dict(color='#991b1b', width=2.8, dash='dot')), row=1, col=1)

        # Epanechnikov 核回歸線
        if show_kr:
            fig.add_trace(go.Scatter(x=df.index, y=df['Kernel_MA'], mode='lines', name='Epanechnikov 核線', line=dict(color='#2563eb', width=2.4)), row=1, col=1)

        # LuxAlgo MSB 與 OB 機構訂單塊
        if show_lux:
            for msb in meta['msbs'][-8:]:
                x0, x1 = df.index[msb['start_idx']], df.index[msb['idx']]
                col_m = '#089981' if msb['is_bull'] else '#f23645'
                fig.add_shape(type="line", x0=x0, y0=msb['level'], x1=x1, y1=msb['level'], line=dict(color=col_m, width=1.2), row=1, col=1)
            for ob in meta['obs']:
                x0, x1 = df.index[ob['start']], df.index[ob['end']]
                fill_c = "rgba(148, 163, 184, 0.1)" if ob['mit'] else ("rgba(16, 185, 129, 0.18)" if ob['is_bull'] else "rgba(239, 68, 68, 0.18)")
                line_c = "#94a3b8" if ob['mit'] else ("#10b981" if ob['is_bull'] else "#ef4444")
                fig.add_shape(type="rect", x0=x0, y0=ob['bot'], x1=x1, y1=ob['top'], fillcolor=fill_c, line=dict(color=line_c, width=1, dash="dot"), row=1, col=1)

        # 成交量 & Squeeze Momentum
        vol_colors = ['#ef5350' if c >= o else '#26a69a' for c, o in zip(df['Close'], df['Open'])]
        fig.add_trace(go.Bar(x=df.index, y=df['Volume'], name='成交量', marker_color=vol_colors), row=2, col=1)
        fig.add_trace(go.Bar(x=df.index, y=df['SQZ_Val'], name='SQZ動能', marker_color=df['SQZ_Color']), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=np.zeros(len(df)), mode='markers', name='擠壓點', marker=dict(symbol='cross', size=5, color=df['SQZ_DotColor'])), row=3, col=1)

        fig.update_layout(
            template="plotly_white",
            xaxis_rangeslider_visible=False,
            height=730,
            dragmode="pan",
            hovermode="x unified",
            margin=dict(l=8, r=8, t=70, b=15),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10))
        )
        fig.update_yaxes(fixedrange=False)
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": False, "responsive": True})
    else:
        st.warning(f"查無 `{raw_target}` 的有效行情資料，請確認中文名稱或代號是否正確。")

# === 分頁 2：每日 10 萬重置 + 每日至少 100 筆當沖模擬 ===
with tab2:
    st.subheader(f"⚡ {display_label} — 每日 10 萬本金重置（每日高頻當沖模擬）")
    c_bt1, c_bt2, c_bt3 = st.columns(3)
    trades_per_day = c_bt1.number_input("每日模擬當沖筆數（至少 100 筆）", min_value=100, max_value=500, value=100, step=20)
    fee_disc = c_bt2.slider("券商手續費折數", 0.10, 1.00, 0.28, 0.02)
    bt_period = c_bt3.selectbox("模擬回測區間", ["1mo", "3mo"], index=0)

    trades_df, day_df, bt_sum = run_daily_100_trades_backtest(
        yf_symbol, period=bt_period, daily_capital=100000, trades_per_day=int(trades_per_day), fee_discount=fee_disc
    )
    if trades_df is not None and not trades_df.empty and bt_sum:
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("總模擬天數", f"{bt_sum['回測天數']} 天")
        s2.metric("累計總交易筆數", f"{bt_sum['總模擬筆數']:,} 筆")
        s3.metric("整體當沖勝率", bt_sum['總體勝率'])
        s4.metric("累計總淨利", f"${bt_sum['累計總淨利']:,}")
        s5.metric("最佳單日淨利", f"${bt_sum['最佳單日淨利']:,}")

        st.markdown("#### 📅 每日結算總表（每日開盤重置 100,000 元本金）")
        st.dataframe(day_df.iloc[::-1], use_container_width=True, hide_index=True)

        st.markdown(f"#### 🧾 逐筆當沖模擬明細（共 {len(trades_df):,} 筆紀錄，可依日期篩選）")
        sel_day = st.selectbox("選擇查看特定交易日明細", day_df['交易日'].iloc[::-1].tolist())
        st.dataframe(trades_df[trades_df['交易日'] == sel_day], use_container_width=True, hide_index=True)
    else:
        st.info("目前無法取得足夠的歷史 K 棒進行百筆模擬，請嘗試切換其他標的或區間。")

# === 分頁 3：昨日當沖排行 ===
with tab3:
    st.subheader("🔥 前一交易日熱門個股 & ETF 當沖損益排行")
    rank_df = get_yesterday_daytrade_ranking()
    if not rank_df.empty:
        st.dataframe(rank_df, use_container_width=True, hide_index=True)

# === 分頁 4：三大法人雷達 ===
with tab4:
    st.subheader("🏦 全市場三大法人買賣超籌碼雷達")
    inst_df = fetch_institutional_data()
    if not inst_df.empty:
        st.caption(f"證交所資料日期：{inst_df['資料日期'].iloc[0]}（單位：張）")
        ci1, ci2 = st.columns(2)
        with ci1:
            st.markdown("#### 🔴 買超前 20 名")
            st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=False).head(20).drop(columns=['資料日期']), use_container_width=True, hide_index=True)
        with ci2:
            st.markdown("#### 🟢 賣超前 20 名")
            st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=True).head(20).drop(columns=['資料日期']), use_container_width=True, hide_index=True)
