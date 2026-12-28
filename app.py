import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from quant_data import get_all_tw_tickers, fetch_kline_with_levels, fetch_institutional_top
from quant_engine import job_0830, job_0930, job_1530

st.set_page_config(page_title="台股全市場量化雷達", layout="wide")

# --- 強制套用乾淨白色主題樣式 ---
st.markdown("""
<style>
    .stApp { background-color: #ffffff; color: #1e293b; }
    [data-testid="stSidebar"] { background-color: #f8fafc; }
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

scheduler = start_scheduler()

st.title("📈 台股全市場個股 & ETF 量化監控系統")

# --- 側邊欄：全市場搜尋與手動推播控制 ---
with st.sidebar:
    st.header("🔍 全市場個股 / ETF 搜尋")
    all_tickers = get_all_tw_tickers()
    ticker_names = list(all_tickers.keys())
    default_idx = ticker_names.index("2330 台積電") if "2330 台積電" in ticker_names else 0

    selected_label = st.selectbox(
        f"共載入 {len(ticker_names)} 檔上市櫃個股與 ETF（可直接輸入代號或名稱）",
        ticker_names,
        index=default_idx
    )
    period = st.selectbox("K線時間區間", ["1mo", "3mo", "6mo", "1y", "2y"], index=2)

    st.divider()
    st.header("📲 Telegram 自動推播排程")
    st.info("🕒 台北時間自動觸發：\n• 08:30 盤前早報\n• 09:30 盤中動能\n• 15:30 盤後法人籌碼")

    if st.button("立即發送【08:30 盤前】推播", use_container_width=True):
        ok = job_0830()
        st.success("發送成功！") if ok else st.error("發送失敗，請檢查 Token 設定")

    if st.button("立即發送【09:30 盤中】推播", use_container_width=True):
        ok = job_0930()
        st.success("發送成功！") if ok else st.error("發送失敗，請檢查 Token 設定")

    if st.button("立即發送【15:30 盤後】推播", use_container_width=True):
        ok = job_1530()
        st.success("發送成功！") if ok else st.error("發送失敗，請檢查 Token 設定")

# --- 主畫面分頁 ---
tab1, tab2 = st.tabs(["📊 全市場個股 & ETF K線分析", "🏦 最新三大法人買賣超排行"])

with tab1:
    yf_symbol = all_tickers[selected_label]
    df = fetch_kline_with_levels(yf_symbol, period=period)

    if df is not None and not df.empty:
        last_row = df.iloc[-1]
        prev_close = df['Close'].iloc[-2] if len(df) >= 2 else last_row['Close']
        change_pct = ((last_row['Close'] - prev_close) / prev_close) * 100

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("最新收盤價", f"{last_row['Close']:.2f}", f"{change_pct:+.2f}%")
        c2.metric("Kalman 趨勢線", f"{last_row['Kalman']:.2f}")
        c3.metric("Pivot 樞紐點", f"{last_row['Pivot']:.2f}")
        c4.metric("R1 壓力 (停利參考)", f"{last_row['R1']:.2f}")
        c5.metric("S1 支撐 (停損參考)", f"{last_row['S1']:.2f}")

        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            vertical_spacing=0.05, row_heights=[0.75, 0.25]
        )

        # 台灣習慣：紅漲綠跌
        fig.add_trace(go.Candlestick(
            x=df.index, open=df['Open'], high=df['High'],
            low=df['Low'], close=df['Close'], name="K線",
            increasing_line_color='#ef5350', decreasing_line_color='#26a69a',
            increasing_fillcolor='#ef5350', decreasing_fillcolor='#26a69a'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=df.index, y=df['Kalman'], mode='lines',
            name='Kalman 趨勢線', line=dict(color='#1e88e5', width=2)
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=df.index, y=df['R1'], mode='lines',
            name='R1 壓力 (停利線)', line=dict(color='#e53935', width=1.2, dash='dot')
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=df.index, y=df['S1'], mode='lines',
            name='S1 支撐 (停損線)', line=dict(color='#43a047', width=1.2, dash='dot')
        ), row=1, col=1)

        # 成交量副圖
        vol_colors = ['#ef5350' if c >= o else '#26a69a' for c, o in zip(df['Close'], df['Open'])]
        fig.add_trace(go.Bar(
            x=df.index, y=df['Volume'], name='成交量', marker_color=vol_colors
        ), row=2, col=1)

        fig.update_layout(
            title=f"{selected_label} ({yf_symbol}) K線與支撐壓力分析",
            template="plotly_white",
            xaxis_rangeslider_visible=False,
            height=680,
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(f"目前無法從 Yahoo Finance 取得 {selected_label} ({yf_symbol}) 的資料，請嘗試切換其他標的。")

with tab2:
    st.subheader("🏦 證交所最新三大法人買賣超彙整 (每日 15:30 後更新)")
    inst_df = fetch_institutional_top()
    if not inst_df.empty:
        st.caption(f"資料日期：{inst_df['資料日期'].iloc[0]}（單位：張）")
        col_buy, col_sell = st.columns(2)
        with col_buy:
            st.markdown("#### 🔴 法人合計買超前 15 名")
            st.dataframe(
                inst_df.sort_values(by="法人合計張數", ascending=False).head(15).drop(columns=['資料日期']),
                use_container_width=True, hide_index=True
            )
        with col_sell:
            st.markdown("#### 🟢 法人合計賣超前 15 名")
            st.dataframe(
                inst_df.sort_values(by="法人合計張數", ascending=True).head(15).drop(columns=['資料日期']),
                use_container_width=True, hide_index=True
            )
    else:
        st.info("目前尚未取得最新法人資料，或正值證交所資料更新時段。")
