import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from quant_data import get_tw_all_tickers, fetch_stock_data
from quant_engine import add_indicators, simulate_weekly_reset

st.set_page_config(page_title="台股量化回測 V12.0", layout="wide")

# 強制亮白清晰背景樣式
st.markdown("""
    <style>
    .stApp { background-color: #FFFFFF; color: #111111; }
    [data-testid="stSidebar"] { background-color: #F8F9FA; }
    </style>
""", unsafe_allow_html=True)

st.title("📈 台股全市場量化回測 & Kalman Trend 雷達 V12.0")

tickers_df = get_tw_all_tickers()
ticker_map = dict(zip(tickers_df['code'] + " " + tickers_df['name'], tickers_df['symbol']))

with st.sidebar:
    st.header("⚙️ 策略參數設定")
    selected_label = st.selectbox("選擇標的（股票 / ETF）", list(ticker_map.keys()), index=0)
    symbol = ticker_map[selected_label]
    mode = st.radio("交易模式", ["當沖", "隔日沖"], horizontal=True)
    period = st.selectbox("回測區間", ["3mo", "6mo", "1y"], index=1)
    kalman_len = st.slider("Kalman 趨勢平滑週期", 10, 50, 20)
    run_scan = st.button("🔍 掃描前 30 檔熱門標的機會")

# 單一標的圖表與回測
raw_df = fetch_stock_data(symbol, period=period)
if not raw_df.empty:
    df = add_indicators(raw_df, kalman_len=kalman_len)
    trades_df, stats = simulate_weekly_reset(raw_df, mode=mode)

    c1, c2, c3 = st.columns(3)
    c1.metric("總交易次數", f"{stats['總交易次數']} 次")
    c2.metric("策略勝率", stats['勝率'])
    c3.metric("每週10萬重置累積損益", f"{stats['累積總損益']:,} 元")

    # 繪製亮白背景 K 線與 Kalman Trend Levels
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name="K線"))
    fig.add_trace(go.Scatter(x=df.index, y=df['Kalman'], line=dict(color='#0066CC', width=2.5), name="Kalman 中軸"))
    fig.add_trace(go.Scatter(x=df.index, y=df['Kalman_Upper'], line=dict(color='rgba(220,53,69,0.5)', dash='dot'), name="Kalman 壓力帶"))
    fig.add_trace(go.Scatter(x=df.index, y=df['Kalman_Lower'], line=dict(color='rgba(40,167,69,0.5)', dash='dot'), name="Kalman 支撐帶"))
    fig.add_trace(go.Scatter(x=df.index, y=df['Bull_OB'], line=dict(color='#FF9900', width=1.5, dash='dash'), name="Bull OB 訂單塊"))

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis_rangeslider_visible=False,
        height=520,
        margin=dict(l=20, r=20, t=30, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 每週 10 萬本金重置交易明細")
    st.dataframe(trades_df, use_container_width=True)

# 全市場快速雷達掃描
if run_scan:
    st.subheader("📡 全市場訊號雷達（符合 Kalman 多頭 + Z-Score 動能突破）")
    hits = []
    progress = st.progress(0)
    sample_df = tickers_df.head(30)
    for idx, row in enumerate(sample_df.itertuples()):
        d = fetch_stock_data(row.symbol, period="3mo")
        if len(d) > 25:
            ind = add_indicators(d, kalman_len=kalman_len)
            last = ind.iloc[-1]
            if last['Kalman_Trend'] == 1 and last['Z_Score'] > 0.5:
                hits.append({
                    "代號": row.code, "名稱": row.name,
                    "最新收盤": round(last['Close'], 2),
                    "Kalman趨勢線": round(last['Kalman'], 2),
                    "Z-Score": round(last['Z_Score'], 2)
                })
        progress.progress((idx + 1) / len(sample_df))
    st.dataframe(pd.DataFrame(hits), use_container_width=True)
