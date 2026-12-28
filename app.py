import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from quant_data import (
    get_all_tw_tickers, fetch_advanced_kline,
    analyze_kline_signal, fetch_institutional_data
)
from quant_engine import (
    run_weekly_reset_backtest, get_yesterday_daytrade_ranking,
    job_0830, job_0930, job_1530
)

st.set_page_config(page_title="台股全市場 AI 量化交易戰情室", layout="wide", initial_sidebar_state="auto")

# --- 手機與電腦響應式 CSS 優化 (白色主題) ---
st.markdown("""
<style>
    .stApp { background-color: #ffffff; color: #0f172a; }
    [data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; }
    .diag-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    /* 手機螢幕自適應字體與間距 */
    @media (max-width: 768px) {
        .block-container { padding: 1rem 0.75rem 2rem 0.75rem !important; }
        h1 { font-size: 1.45rem !important; }
        [data-testid="stMetricValue"] { font-size: 1.2rem !important; }
        .stTabs [data-baseweb="tab"] { padding: 6px 10px !important; font-size: 0.85rem !important; }
    }
</style>
""", unsafe_allow_html=True)

# --- 啟動台北時間三時段排程 ---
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

st.title("📈 台股全市場 AI 量化交易戰情室")

# --- 載入全市場個股與 ETF ---
all_tickers = get_all_tw_tickers()
ticker_names = list(all_tickers.keys())
default_idx = ticker_names.index("2330 台積電") if "2330 台積電" in ticker_names else 0

# --- 主畫面頂部快速搜尋列（方便手機版一打開直接搜尋，不用點開側邊欄） ---
top_col1, top_col2, top_col3 = st.columns([2.5, 1, 1])
with top_col1:
    selected_label = st.selectbox(
        f"🔍 全市場個股 & ETF 搜尋（共 {len(ticker_names)} 檔，輸入代號或名稱）",
        ticker_names,
        index=default_idx
    )
with top_col2:
    period = st.selectbox("📅 K線區間", ["1mo", "3mo", "6mo", "1y", "2y"], index=2)
with top_col3:
    interval = st.selectbox("⏱️ K線週期", ["1d", "1wk", "60m", "15m"], index=0)

# --- 側邊欄：進階圖層開關與 Telegram 手動推播 ---
with st.sidebar:
    st.header("📐 K線分析模型圖層")
    show_kalman = st.checkbox("BigBeluga Kalman 趨勢通道", value=True)
    show_pivot = st.checkbox("Pivot / R1 停利 / S1 停損線", value=True)
    show_msb = st.checkbox("LuxAlgo MSB 結構突破訊號", value=True)
    show_ob = st.checkbox("Order Block (OB 機構訂單塊)", value=True)

    st.divider()
    st.header("📲 Telegram 三時段推播")
    st.caption("台北時間 08:30 / 09:30 / 15:30 自動發送")
    if st.button("立即測試【08:30 盤前早報】", use_container_width=True):
        st.toast("08:30 推播已發送！" if job_0830() else "發送失敗，請檢查 Token")
    if st.button("立即測試【09:30 盤中動能】", use_container_width=True):
        st.toast("09:30 推播已發送！" if job_0930() else "發送失敗，請檢查 Token")
    if st.button("立即測試【15:30 盤後法人】", use_container_width=True):
        st.toast("15:30 推播已發送！" if job_1530() else "發送失敗，請檢查 Token")

# --- 主畫面四大功能分頁 ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 K線模型分析",
    "💰 每週10萬回測",
    "🔥 昨日當沖排行",
    "🏦 三大法人雷達"
])

yf_symbol = all_tickers[selected_label]

# === 分頁 1：機構級 K 線分析模型（支援手機雙指縮放與拖曳） ===
with tab1:
    # 分K資料 yfinance 限制最多抓取 60 天
    fetch_period = "1mo" if interval in ["60m", "15m"] else period
    df = fetch_advanced_kline(yf_symbol, period=fetch_period, interval=interval)

    if df is not None and not df.empty:
        diag = analyze_kline_signal(df)
        last = df.iloc[-1]
        prev_c = df['Close'].iloc[-2]
        chg_pct = ((last['Close'] - prev_c) / prev_c) * 100

        # AI 模型綜合診斷與進出場建議卡片（手機與電腦皆清晰好讀）
        with st.container():
            st.markdown(f"""
            <div class="diag-card">
                <b>🤖 AI 技術模型綜合診斷：{diag['direction']}（多空評分：{diag['score']} / 100）</b><br>
                🎯 <b>建議參考進場：</b><code>{diag['entry_price']}</code> ｜
                ✅ <b>停利目標 (R1)：</b><code>{diag['take_profit']}</code> ｜
                🛑 <b>防守停損 (S1)：</b><code>{diag['stop_loss']}</code><br>
                <small>📌 判斷依據：{' ／ '.join(diag['reasons'])}</small>
            </div>
            """, unsafe_allow_html=True)

        # 關鍵數據指標列（手機自動換行排版）
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("最新收盤", f"{last['Close']:.2f}", f"{chg_pct:+.2f}%")
        m2.metric("Kalman 趨勢", f"{last['Kalman']:.2f}")
        m3.metric("Z-Score 乖離", f"{last['Z_Score']:.2f}")
        m4.metric("Pivot 樞紐", f"{last['Pivot']:.2f}")
        m5.metric("R1 壓力(停利)", f"{last['R1']:.2f}")
        m6.metric("S1 支撐(停損)", f"{last['S1']:.2f}")

        # 繪製三層式 K 線分析圖
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            vertical_spacing=0.04, row_heights=[0.62, 0.18, 0.20],
            subplot_titles=(f"{selected_label} ({yf_symbol})", "成交量", "Z-Score 乖離率")
        )

        # 主圖 K線 (台灣習慣：紅漲綠跌)
        fig.add_trace(go.Candlestick(
            x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
            name="K線", increasing_line_color='#ef5350', decreasing_line_color='#26a69a',
            increasing_fillcolor='#ef5350', decreasing_fillcolor='#26a69a'
        ), row=1, col=1)

        if show_kalman:
            fig.add_trace(go.Scatter(x=df.index, y=df['Kalman'], mode='lines', name='Kalman 趨勢', line=dict(color='#2563eb', width=2.2)), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['Kalman_Upper'], mode='lines', name='Kalman 上軌', line=dict(color='#93c5fd', width=1, dash='dash')), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['Kalman_Lower'], mode='lines', name='Kalman 下軌', line=dict(color='#93c5fd', width=1, dash='dash')), row=1, col=1)

        if show_pivot:
            fig.add_trace(go.Scatter(x=df.index, y=df['R1'], mode='lines', name='R1 停利線', line=dict(color='#dc2626', width=1.2, dash='dot')), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['S1'], mode='lines', name='S1 停損線', line=dict(color='#16a34a', width=1.2, dash='dot')), row=1, col=1)

        if show_msb:
            bull_msb = df[df['MSB_Bull']]
            bear_msb = df[df['MSB_Bear']]
            fig.add_trace(go.Scatter(x=bull_msb.index, y=bull_msb['Low'] * 0.99, mode='markers+text', text=['MSB↑']*len(bull_msb), textposition='bottom center', name='多頭 MSB', marker=dict(symbol='triangle-up', size=9, color='#dc2626')), row=1, col=1)
            fig.add_trace(go.Scatter(x=bear_msb.index, y=bear_msb['High'] * 1.01, mode='markers+text', text=['MSB↓']*len(bear_msb), textposition='top center', name='空頭 MSB', marker=dict(symbol='triangle-down', size=9, color='#16a34a')), row=1, col=1)

        if show_ob:
            for idx_dt, row_ob in df[df['Bull_OB']].tail(5).iterrows():
                fig.add_hrect(y0=row_ob['Open'], y1=row_ob['Close'], x0=idx_dt, x1=df.index[-1], fillcolor="rgba(239, 83, 80, 0.12)", line_width=0, row=1, col=1)
            for idx_dt, row_ob in df[df['Bear_OB']].tail(5).iterrows():
                fig.add_hrect(y0=row_ob['Close'], y1=row_ob['Open'], x0=idx_dt, x1=df.index[-1], fillcolor="rgba(38, 166, 154, 0.12)", line_width=0, row=1, col=1)

        # 副圖 1：成交量
        vol_colors = ['#ef5350' if c >= o else '#26a69a' for c, o in zip(df['Close'], df['Open'])]
        fig.add_trace(go.Bar(x=df.index, y=df['Volume'], name='成交量', marker_color=vol_colors), row=2, col=1)

        # 副圖 2：Z-Score 乖離率
        fig.add_trace(go.Scatter(x=df.index, y=df['Z_Score'], mode='lines', name='Z-Score', line=dict(color='#7c3aed', width=1.8)), row=3, col=1)
        fig.add_hline(y=2.0, line_dash="dash", line_color="#dc2626", row=3, col=1)
        fig.add_hline(y=-2.0, line_dash="dash", line_color="#16a34a", row=3, col=1)

        # 針對手機與電腦雙版優化的版面設定（圖例置頂水平排列、啟用觸控平移縮放、減少左右白邊）
        fig.update_layout(
            template="plotly_white",
            xaxis_rangeslider_visible=False,
            height=680,
            dragmode="pan",
            hovermode="x unified",
            margin=dict(l=10, r=10, t=65, b=20),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
                font=dict(size=11)
            )
        )
        fig.update_yaxes(fixedrange=False)

        # 啟用手機雙指縮放 (scrollZoom=True) 並隱藏會遮擋手機畫面的浮動工具列
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "scrollZoom": True,
                "displayModeBar": False,
                "responsive": True
            }
        )
        st.caption("💡 操作提示：手機版可直接用「雙指縮放」與「單指左右滑動」查看細部 K 線；電腦版可用滑鼠滾輪縮放、按住拖曳平移。")
    else:
        st.warning("目前無法取得該標的 K 線資料，請嘗試切換其他週期或標的。")

# === 分頁 2：每週 10 萬資金重置回測 ===
with tab2:
    st.subheader(f"💰 {selected_label} — 每週 10 萬本金重置回測")
    c_bt1, c_bt2 = st.columns(2)
    fee_disc = c_bt1.slider("券商手續費折數", min_value=0.10, max_value=1.00, value=0.28, step=0.02)
    bt_period = c_bt2.selectbox("回測區間", ["1mo", "3mo", "6mo", "1y"], index=1)

    bt_df, bt_summary = run_weekly_reset_backtest(yf_symbol, period=bt_period, weekly_capital=100000, fee_discount=fee_disc)
    if bt_df is not None and not bt_df.empty:
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("總交易次數", f"{bt_summary['總交易次數']} 次")
        s2.metric("日內當沖勝率", bt_summary['當沖勝率'])
        s3.metric("日內當沖淨利", f"${bt_summary['當沖累計淨利']:,}")
        s4.metric("隔夜沖淨利", f"${bt_summary['隔夜沖累計淨利']:,}")
        s5.metric("單筆最大獲利", f"${bt_summary['單筆最大獲利']:,}")

        fig_pnl = go.Figure()
        fig_pnl.add_trace(go.Bar(x=bt_df['日期'], y=bt_df['當沖淨損益'], name='單日淨損益', marker_color=['#ef5350' if x >= 0 else '#26a69a' for x in bt_df['當沖淨損益']]))
        fig_pnl.add_trace(go.Scatter(x=bt_df['日期'], y=bt_df['當沖淨損益'].cumsum(), mode='lines+markers', name='累計損益曲線', line=dict(color='#2563eb', width=2.5)))
        fig_pnl.update_layout(
            title="每週 10 萬本金重置 — 損益走勢",
            template="plotly_white",
            height=380,
            margin=dict(l=10, r=10, t=50, b=20),
            legend=dict(orientation="h", y=1.05, x=0)
        )
        st.plotly_chart(fig_pnl, use_container_width=True, config={"displayModeBar": False})
        st.dataframe(bt_df.iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info("該標的在此回測區間內無符合進場條件之交易紀錄。")

# === 分頁 3：昨日當沖實戰損益排行 ===
with tab3:
    st.subheader("🔥 前一交易日熱門個股 & ETF 當沖損益排行")
    if st.button("🔄 重新計算最新交易日排行"):
        st.cache_data.clear()
    rank_df = get_yesterday_daytrade_ranking()
    if not rank_df.empty:
        st.dataframe(rank_df, use_container_width=True, hide_index=True)
    else:
        st.warning("暫無前一交易日當沖統計資料。")

# === 分頁 4：波段三大法人籌碼雷達 ===
with tab4:
    st.subheader("🏦 全市場三大法人買賣超籌碼雷達")
    inst_df = fetch_institutional_data()
    if not inst_df.empty:
        st.caption(f"最新證交所資料日期：{inst_df['資料日期'].iloc[0]}（單位：張）")
        col_i1, col_i2 = st.columns(2)
        with col_i1:
            st.markdown("#### 🔴 法人合計買超前 20 名")
            st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=False).head(20).drop(columns=['資料日期']), use_container_width=True, hide_index=True)
        with col_i2:
            st.markdown("#### 🟢 法人合計賣超前 20 名")
            st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=True).head(20).drop(columns=['資料日期']), use_container_width=True, hide_index=True)
    else:
        st.info("目前尚未取得最新三大法人數據。")
