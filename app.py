import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
from apscheduler.schedulers.background import BackgroundScheduler
from quant_data import get_all_tw_tickers, fetch_full_model_data, fetch_institutional_data
from quant_engine import run_weekly_reset_backtest, get_yesterday_daytrade_ranking, job_0830, job_0930, job_1530

st.set_page_config(page_title="台股全市場 AI 量化戰情室", layout="wide", initial_sidebar_state="collapsed")

# --- 手機與電腦響應式白色主題 CSS ---
st.markdown("""
<style>
    .stApp { background-color: #ffffff; color: #0f172a; }
    [data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; }
    .diag-box {
        background-color: #f8fafc;
        border-left: 4px solid #2563eb;
        border-top: 1px solid #e2e8f0;
        border-right: 1px solid #e2e8f0;
        border-bottom: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
        line-height: 1.6;
    }
    @media (max-width: 768px) {
        .block-container { padding: 0.8rem 0.6rem 2rem 0.6rem !important; }
        h1 { font-size: 1.35rem !important; margin-bottom: 0.4rem !important; }
        [data-testid="stMetricValue"] { font-size: 1.15rem !important; }
        .stTabs [data-baseweb="tab"] { padding: 6px 8px !important; font-size: 0.82rem !important; }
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

st.title("📈 台股全市場 AI 量化交易戰情室")

all_tickers = get_all_tw_tickers()
ticker_names = list(all_tickers.keys())
default_idx = ticker_names.index("2330 台積電") if "2330 台積電" in ticker_names else 0

# --- 頂部快速操作列（手機打開直接操作，不需展開側邊欄） ---
c_top1, c_top2, c_top3, c_top4 = st.columns([2.2, 1, 1, 1.2])
with c_top1:
    selected_label = st.selectbox(f"🔍 全市場個股 & ETF ({len(ticker_names)}檔)", ticker_names, index=default_idx)
with c_top2:
    period = st.selectbox("📅 區間", ["1mo", "3mo", "6mo", "1y", "2y"], index=2)
with c_top3:
    interval = st.selectbox("⏱️ 週期", ["1d", "1wk", "60m", "15m"], index=0)
with c_top4:
    kernel_type = st.selectbox("🧠 Kernel 核函數", ["Laplace", "Gaussian", "Epanechnikov", "Logistic", "Cosine", "Cauchy"], index=0)

# --- 側邊欄：圖層細部開關 & Telegram 推播控制 ---
with st.sidebar:
    st.header("📐 四大指標圖層開關")
    show_st = st.checkbox("1. Supertrend 超級趨勢 & Buy/Sell", value=True)
    show_kr = st.checkbox("2. Multi Kernel Regression 曲線", value=True)
    show_lux = st.checkbox("3. LuxAlgo MSB & OB 機構訂單塊", value=True)
    show_hpz_only = st.checkbox("   └ 僅顯示高機率訂單塊 (HPZ >80%)", value=False)
    show_pivot = st.checkbox("4. Pivot R1/S1 停利停損參考線", value=False)

    st.divider()
    st.header("📲 Telegram 三時段推播")
    st.caption("台北時間 08:30 / 09:30 / 15:30")
    if st.button("測試發送【08:30 盤前】", use_container_width=True):
        st.toast("發送成功" if job_0830() else "請檢查 Token")
    if st.button("測試發送【09:30 盤中】", use_container_width=True):
        st.toast("發送成功" if job_0930() else "請檢查 Token")
    if st.button("測試發送【15:30 盤後】", use_container_width=True):
        st.toast("發送成功" if job_1530() else "請檢查 Token")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 四大指標 K線圖",
    "💰 每週10萬回測",
    "🔥 昨日當沖排行",
    "🏦 三大法人雷達"
])

yf_symbol = all_tickers[selected_label]

# === 分頁 1：四大指標完整融合 K 線圖 ===
with tab1:
    fetch_period = "1mo" if interval in ["60m", "15m"] else period
    df, meta = fetch_full_model_data(yf_symbol, period=fetch_period, interval=interval, kernel_type=kernel_type)

    if df is not None and meta is not None:
        diag = meta['diag']
        lux = meta['lux_stats']
        last = df.iloc[-1]
        prev_c = df['Close'].iloc[-2]
        chg_pct = ((last['Close'] - prev_c) / prev_c) * 100

        # 綜合診斷與交易點位卡片
        st.markdown(f"""
        <div class="diag-box">
            <b>{diag['direction']}（共振評分：{diag['score']}/100）</b><br>
            🎯 <b>參考進場：</b><code>{diag['entry']}</code> ｜
            ✅ <b>停利目標：</b><code>{diag['tp']}</code> ｜
            🛑 <b>防守停損：</b><code>{diag['sl']}</code><br>
            <small>📌 {' ／ '.join(diag['reasons'])}</small>
        </div>
        """, unsafe_allow_html=True)

        # 關鍵指標數據列（包含 LuxAlgo Statistics 面板數據）
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("最新收盤", f"{last['Close']:.2f}", f"{chg_pct:+.2f}%")
        m2.metric(f"Kernel ({kernel_type})", f"{last['Kernel_MA']:.2f}")
        m3.metric("Supertrend", "多頭支撐" if last['ST_Trend'] == 1 else "空頭壓力")
        m4.metric("LuxAlgo 可信度", f"{lux['reliability']}%")
        m5.metric("活躍 HP-OB 數", f"{lux['hpz_count']} 個")
        m6.metric("SQZ 擠壓狀態", "蓄力擠壓⚫" if last['SQZ_On'] else "動能釋放⚪")

        # 建立三層式圖表：主圖 K線 + 成交量 + LazyBear Squeeze Momentum
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            vertical_spacing=0.03, row_heights=[0.64, 0.14, 0.22],
            subplot_titles=(f"{selected_label} ({yf_symbol})", "成交量", "Squeeze Momentum [LazyBear]")
        )

        # 0. 主圖 K線 (台灣習慣：紅漲綠跌)
        fig.add_trace(go.Candlestick(
            x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
            name="K線", increasing_line_color='#ef5350', decreasing_line_color='#26a69a',
            increasing_fillcolor='#ef5350', decreasing_fillcolor='#26a69a'
        ), row=1, col=1)

        # 1. Supertrend 趨勢線 + Buy/Sell 標籤
        if show_st:
            fig.add_trace(go.Scatter(x=df.index, y=df['ST_Up'], mode='lines', name='ST 多頭線', line=dict(color='#16a34a', width=2)), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['ST_Dn'], mode='lines', name='ST 空頭線', line=dict(color='#dc2626', width=2)), row=1, col=1)
            buys = df[df['ST_Buy']]
            sells = df[df['ST_Sell']]
            if not buys.empty:
                fig.add_trace(go.Scatter(x=buys.index, y=buys['ST_Up'], mode='markers+text', text=['Buy']*len(buys), textposition='bottom center', name='ST Buy', marker=dict(symbol='circle', size=8, color='#16a34a')), row=1, col=1)
            if not sells.empty:
                fig.add_trace(go.Scatter(x=sells.index, y=sells['ST_Dn'], mode='markers+text', text=['Sell']*len(sells), textposition='top center', name='ST Sell', marker=dict(symbol='circle', size=8, color='#dc2626')), row=1, col=1)

        # 2. Multi Kernel Regression 曲線
        if show_kr:
            fig.add_trace(go.Scatter(x=df.index, y=df['Kernel_MA'], mode='lines', name=f'Kernel ({kernel_type})', line=dict(color='#2563eb', width=2.3)), row=1, col=1)

        # 3. LuxAlgo MSB 突破線與 Order Block 機構訂單塊 + POC 中軸
        if show_lux:
            for msb in meta['msbs'][-8:]:
                x0, x1 = df.index[msb['start_idx']], df.index[msb['idx']]
                col_m = '#089981' if msb['is_bull'] else '#f23645'
                fig.add_shape(type="line", x0=x0, y0=msb['level'], x1=x1, y1=msb['level'], line=dict(color=col_m, width=1.2), row=1, col=1)
            for ob in meta['obs']:
                if show_hpz_only and not ob['hpz']:
                    continue
                x0, x1 = df.index[ob['start']], df.index[ob['end']]
                if ob['mit']:
                    fill_c, line_c = "rgba(148, 163, 184, 0.12)", "rgba(148, 163, 184, 0.5)"
                elif ob['is_bull']:
                    fill_c = "rgba(29, 233, 182, 0.22)" if ob['hpz'] else "rgba(8, 153, 129, 0.14)"
                    line_c = "#089981"
                else:
                    fill_c = "rgba(255, 82, 82, 0.22)" if ob['hpz'] else "rgba(242, 54, 69, 0.14)"
                    line_c = "#f23645"
                fig.add_shape(type="rect", x0=x0, y0=ob['bot'], x1=x1, y1=ob['top'], fillcolor=fill_c, line=dict(color=line_c, width=1, dash="dot"), row=1, col=1)
                fig.add_shape(type="line", x0=x0, y0=ob['poc'], x1=x1, y1=ob['poc'], line=dict(color=line_c, width=1, dash="dash"), row=1, col=1)

        # 4. Pivot R1 / S1
        if show_pivot:
            fig.add_trace(go.Scatter(x=df.index, y=df['R1'], mode='lines', name='R1 停利', line=dict(color='#dc2626', width=1, dash='dot')), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df['S1'], mode='lines', name='S1 停損', line=dict(color='#16a34a', width=1, dash='dot')), row=1, col=1)

        # 副圖 1：成交量
        vol_colors = ['#ef5350' if c >= o else '#26a69a' for c, o in zip(df['Close'], df['Open'])]
        fig.add_trace(go.Bar(x=df.index, y=df['Volume'], name='成交量', marker_color=vol_colors), row=2, col=1)

        # 副圖 2：LazyBear Squeeze Momentum (柱狀圖 + 中軸擠壓狀態點)
        fig.add_trace(go.Bar(x=df.index, y=df['SQZ_Val'], name='SQZ 動能', marker_color=df['SQZ_Color']), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=np.zeros(len(df)), mode='markers', name='擠壓狀態(黑點=擠壓)',
            marker=dict(symbol='cross', size=6, color=df['SQZ_DotColor'])
        ), row=3, col=1)

        # 手機與電腦雙版自適應排版
        fig.update_layout(
            template="plotly_white",
            xaxis_rangeslider_visible=False,
            height=740,
            dragmode="pan",
            hovermode="x unified",
            margin=dict(l=8, r=8, t=70, b=15),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10))
        )
        fig.update_yaxes(fixedrange=False)

        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": False, "responsive": True})
        st.caption("📱 手機操作：雙指縮放、單指左右拖曳查看細部 Order Block 與 Buy/Sell 訊號；💻 電腦操作：滾輪縮放、按住拖曳。")
    else:
        st.warning("目前無法取得該標的資料或 K 棒數不足 25 根，請切換其他週期。")

# === 分頁 2：每週 10 萬資金重置回測 ===
with tab2:
    st.subheader(f"💰 {selected_label} — 每週 10 萬本金重置回測")
    c_bt1, c_bt2 = st.columns(2)
    fee_disc = c_bt1.slider("券商手續費折數", 0.10, 1.00, 0.28, 0.02)
    bt_period = c_bt2.selectbox("回測區間", ["3mo", "6mo", "1y"], index=1)
    bt_df, bt_sum = run_weekly_reset_backtest(yf_symbol, period=bt_period, weekly_capital=100000, fee_discount=fee_disc)
    if bt_df is not None and not bt_df.empty:
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("交易次數", f"{bt_sum['總交易次數']} 次")
        s2.metric("當沖勝率", bt_sum['當沖勝率'])
        s3.metric("當沖淨利", f"${bt_sum['當沖累計淨利']:,}")
        s4.metric("隔夜沖淨利", f"${bt_sum['隔夜沖累計淨利']:,}")
        s5.metric("單筆最大獲利", f"${bt_sum['單筆最大獲利']:,}")
        st.dataframe(bt_df.iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info("此區間無符合 Supertrend + Kernel 共振進場條件之交易。")

# === 分頁 3：昨日當沖實戰損益排行 ===
with tab3:
    st.subheader("🔥 前一交易日熱門個股 & ETF 當沖損益排行")
    rank_df = get_yesterday_daytrade_ranking()
    if not rank_df.empty:
        st.dataframe(rank_df, use_container_width=True, hide_index=True)

# === 分頁 4：波段三大法人籌碼雷達 ===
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
