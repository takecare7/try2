import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from quant_data import get_all_tw_tickers, fetch_advanced_kline, fetch_institutional_data
from quant_engine import (
    run_weekly_reset_backtest, get_yesterday_daytrade_ranking,
    job_0830, job_0930, job_1530
)

st.set_page_config(page_title="台股全市場 AI 量化交易戰情室", layout="wide")

# --- 強制套用乾淨白色主題 ---
st.markdown("""
<style>
    .stApp { background-color: #ffffff; color: #0f172a; }
    [data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background-color: #f1f5f9; border-radius: 6px; padding: 8px 16px; }
    .stTabs [aria-selected="true"] { background-color: #2563eb !important; color: #ffffff !important; }
</style>
""", unsafe_allow_html=True)

# --- 啟動台北時間三時段排程 (防重複啟動) ---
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

# --- 側邊欄：全市場個股/ETF 搜尋 + 指標開關 + Telegram 推播 ---
with st.sidebar:
    st.header("🔍 全市場個股 & ETF 搜尋")
    all_tickers = get_all_tw_tickers()
    ticker_names = list(all_tickers.keys())
    default_idx = ticker_names.index("2330 台積電") if "2330 台積電" in ticker_names else 0

    selected_label = st.selectbox(
        f"共載入 {len(ticker_names)} 檔（支援所有上市櫃個股與ETF）",
        ticker_names,
        index=default_idx
    )
    period = st.selectbox("K線時間週期", ["1mo", "3mo", "6mo", "1y", "2y"], index=2)

    st.subheader("📐 進階技術圖層設定")
    show_kalman = st.checkbox("BigBeluga Kalman 趨勢通道", value=True)
    show_pivot = st.checkbox("Pivot / R1 停利 / S1 停損線", value=True)
    show_msb = st.checkbox("LuxAlgo MSB 結構突破訊號", value=True)
    show_ob = st.checkbox("Order Block (OB 機構訂單塊)", value=True)

    st.divider()
    st.header("📲 Telegram 三時段推播")
    st.caption("已鎖定台北時間 08:30 / 09:30 / 15:30")
    col_t1, col_t2, col_t3 = st.columns(3)
    if col_t1.button("08:30"):
        st.toast("08:30 盤前推播已發送！" if job_0830() else "發送失敗，請檢查 Token")
    if col_t2.button("09:30"):
        st.toast("09:30 盤中推播已發送！" if job_0930() else "發送失敗，請檢查 Token")
    if col_t3.button("15:30"):
        st.toast("15:30 盤後推播已發送！" if job_1530() else "發送失敗，請檢查 Token")

# --- 主畫面四大功能分頁 ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 機構級全市場 K線圖",
    "💰 每週 10 萬資金重置回測",
    "🔥 昨日當沖實戰損益排行",
    "🏦 波段三大法人籌碼雷達"
])

yf_symbol = all_tickers[selected_label]

# === 分頁 1：進階機構級 K 線圖 ===
with tab1:
    df = fetch_advanced_kline(yf_symbol, period=period)
    if df is not None and not df.empty:
        last = df.iloc[-1]
        prev_c = df['Close'].iloc[-2]
        chg_pct = ((last['Close'] - prev_c) / prev_c) * 100

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("最新收盤", f"{last['Close']:.2f}", f"{chg_pct:+.2f}%")
        m2.metric("Kalman 趨勢線", f"{last['Kalman']:.2f}")
        m3.metric("Z-Score 乖離", f"{last['Z_Score']:.2f}")
        m4.metric("Pivot 樞紐", f"{last['Pivot']:.2f}")
        m5.metric("R1 壓力(停利)", f"{last['R1']:.2f}")
        m6.metric("S1 支撐(停損)", f"{last['S1']:.2f}")

        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            vertical_spacing=0.04, row_heights=[0.62, 0.18, 0.20],
            subplot_titles=(f"{selected_label} ({yf_symbol}) 價格與機構結構", "成交量", "Z-Score 乖離率指標")
        )

        # 主圖 K線 (紅漲綠跌)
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
            fig.add_trace(go.Scatter(x=df.index, y=df['R1'], mode='lines', name='R1 停利壓力', line=dict(color='#dc2626', width=1.2, dash='dot')), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['S1'], mode='lines', name='S1 停損支撐', line=dict(color='#16a34a', width=1.2, dash='dot')), row=1, col=1)

        if show_msb:
            bull_msb = df[df['MSB_Bull']]
            bear_msb = df[df['MSB_Bear']]
            fig.add_trace(go.Scatter(x=bull_msb.index, y=bull_msb['Low'] * 0.99, mode='markers+text', text=['MSB↑']*len(bull_msb), textposition='bottom center', name='多頭 MSB', marker=dict(symbol='triangle-up', size=10, color='#dc2626')), row=1, col=1)
            fig.add_trace(go.Scatter(x=bear_msb.index, y=bear_msb['High'] * 1.01, mode='markers+text', text=['MSB↓']*len(bear_msb), textposition='top center', name='空頭 MSB', marker=dict(symbol='triangle-down', size=10, color='#16a34a')), row=1, col=1)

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

        fig.update_layout(template="plotly_white", xaxis_rangeslider_visible=False, height=820, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("目前無法取得該標的 K 線資料，請稍後再試。")

# === 分頁 2：每週 10 萬資金重置回測 ===
with tab2:
    st.subheader(f"💰 {selected_label} — 每週 10 萬本金重置回測（含台股手續費與證交稅）")
    c_bt1, c_bt2 = st.columns(2)
    fee_disc = c_bt1.slider("券商電子下單手續費折數", min_value=0.10, max_value=1.00, value=0.28, step=0.02)
    bt_period = c_bt2.selectbox("回測區間", ["1mo", "3mo", "6mo", "1y"], index=1)

    bt_df, bt_summary = run_weekly_reset_backtest(yf_symbol, period=bt_period, weekly_capital=100000, fee_discount=fee_disc)
    if bt_df is not None and not bt_df.empty:
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("總觸發交易次數", f"{bt_summary['總交易次數']} 次")
        s2.metric("日內當沖勝率", bt_summary['當沖勝率'])
        s3.metric("日內當沖累計淨利", f"${bt_summary['當沖累計淨利']:,}")
        s4.metric("隔夜沖累計淨利", f"${bt_summary['隔夜沖累計淨利']:,}")
        s5.metric("單筆最大獲利", f"${bt_summary['單筆最大獲利']:,}")

        fig_pnl = go.Figure()
        fig_pnl.add_trace(go.Bar(x=bt_df['日期'], y=bt_df['當沖淨損益'], name='當沖單日淨損益', marker_color=['#ef5350' if x >= 0 else '#26a69a' for x in bt_df['當沖淨損益']]))
        fig_pnl.add_trace(go.Scatter(x=bt_df['日期'], y=bt_df['當沖淨損益'].cumsum(), mode='lines+markers', name='當沖累計損益曲線', line=dict(color='#2563eb', width=2.5)))
        fig_pnl.update_layout(title="每週 10 萬本金重置 — 損益走勢圖", template="plotly_white", height=400)
        st.plotly_chart(fig_pnl, use_container_width=True)

        st.dataframe(bt_df.iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info("該標的在此回測區間內無符合進場條件之交易紀錄。")

# === 分頁 3：昨日當沖實戰損益排行 ===
with tab3:
    st.subheader("🔥 前一交易日熱門個股 & ETF 當沖實戰損益排行（10 萬本金基準）")
    if st.button("🔄 重新計算最新交易日當沖排行"):
        st.cache_data.clear()
    rank_df = get_yesterday_daytrade_ranking()
    if not rank_df.empty:
        st.dataframe(rank_df, use_container_width=True, hide_index=True)
    else:
        st.warning("暫無前一交易日當沖統計資料。")

# === 分頁 4：波段三大法人籌碼雷達 ===
with tab4:
    st.subheader("🏦 全市場三大法人買賣超籌碼雷達（每日 15:30 後更新）")
    inst_df = fetch_institutional_data()
    if not inst_df.empty:
        st.caption(f"最新證交所資料日期：{inst_df['資料日期'].iloc[0]}（單位：張）")
        col_i1, col_i2 = st.columns(2)
        with col_i1:
            st.markdown("#### 🔴 外資 + 投信合計買超前 20 名")
            st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=False).head(20).drop(columns=['資料日期']), use_container_width=True, hide_index=True)
        with col_i2:
            st.markdown("#### 🟢 外資 + 投信合計賣超前 20 名")
            st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=True).head(20).drop(columns=['資料日期']), use_container_width=True, hide_index=True)
    else:
        st.info("目前尚未取得最新三大法人數據。")
