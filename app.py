import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from quant_data import fetch_market_kline

st.set_page_config(page_title="POPCO V2 跨市場量化戰情室", layout="wide")

# 注入簡潔白色主題與卡片樣式
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 8px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-title { font-size: 13px; color: #6c757d; margin-bottom: 4px; }
    .metric-value { font-size: 20px; font-weight: 700; color: #212529; }
    .metric-sub { font-size: 12px; color: #198754; margin-top: 2px; }
</style>
""", unsafe_allow_html=True)

# --- 左側導航欄：台美股分流 + 產業雷達 ---
st.sidebar.title("📊 POPCO V2 量化系統")
page = st.sidebar.radio(
    "選擇戰情室模組",
    [
        "🇹🇼 台股 POPCO K線戰情室",
        "🇺🇸 美股 POPCO K線戰情室",
        "🚀 雙模型潛力產業雷達 (2027 Q1)"
    ]
)

def render_kline_workspace(market: str):
    is_tw = (market == "TW")
    title = "🇹🇼 台股 POPCO V2 K線與基本面戰情室" if is_tw else "🇺🇸 美股 POPCO V2 K線與基本面戰情室"
    default_symbol = "3037" if is_tw else "NVDA"
    placeholder = "輸入代號或中文 (如: 2330, 欣興, 緯創)" if is_tw else "輸入代號或中文 (如: NVDA, TSLA, 輝達)"
    
    st.subheader(title)
    
    # 頂部精簡控制列
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        symbol_input = st.text_input("查詢標的", value=default_symbol, placeholder=placeholder)
    with col2:
        period = st.selectbox("K線時間區間", ["3mo", "6mo", "1y", "2y"], index=1)
    with col3:
        color_style = st.selectbox(
            "K線漲跌配色",
            ["台式 (紅漲綠跌)", "美式 (綠漲紅跌)"],
            index=0 if is_tw else 1
        )

    df, fundamentals, resolved_ticker = fetch_market_kline(symbol_input, market, period)

    if df is None or df.empty:
        st.error(f"查無標的 `{symbol_input}` ({resolved_ticker}) 的交易資料，請確認代號是否正確。")
        return

    # 決定漲跌顏色
    up_color = "#ef5350" if "紅漲" in color_style else "#26a69a"
    down_color = "#26a69a" if "紅漲" in color_style else "#ef5350"

    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest
    chg = latest['Close'] - prev['Close']
    chg_pct = (chg / prev['Close']) * 100

    # 頂部即時狀態條
    st.info(
        f"**{fundamentals['name']} ({resolved_ticker})** ｜ 最新收盤：**{latest['Close']:.2f}** "
        f"({chg:+.2f} / {chg_pct:+.2f}%) ｜ POPCO V2 訊號：**{latest['POPCO_Signal']}** ｜ 資料日期：{latest['DateStr']}"
    )

    # --- 繪製三層同步 K 線圖 (徹底對齊 X 軸) ---
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.62, 0.18, 0.20],
        subplot_titles=("價格與 POPCO 趨勢線", "成交量", "RSI (14) 動能指標")
    )

    # 1. 主圖：K線 + 均線 + Kalman 趨勢線
    fig.add_trace(go.Candlestick(
        x=df['DateStr'],
        open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
        increasing_line_color=up_color, decreasing_line_color=down_color,
        name="K線"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df['DateStr'], y=df['Trend_Line'],
        line=dict(color='#ff9800', width=2), name="POPCO 趨勢線"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df['DateStr'], y=df['MA20'],
        line=dict(color='#2196f3', width=1.2, dash='dot'), name="20MA 月線"
    ), row=1, col=1)

    # 2. 副圖一：成交量
    vol_colors = [up_color if c >= o else down_color for c, o in zip(df['Close'], df['Open'])]
    fig.add_trace(go.Bar(
        x=df['DateStr'], y=df['Volume'],
        marker_color=vol_colors, name="成交量"
    ), row=2, col=1)

    # 3. 副圖二：RSI 指標
    fig.add_trace(go.Scatter(
        x=df['DateStr'], y=df['RSI'],
        line=dict(color='#9c27b0', width=1.5), name="RSI(14)"
    ), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="gray", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="gray", row=3, col=1)

    # 【關鍵修正】強制三層子圖共用連續類別 X 軸，並控制刻度數量避免重疊
    fig.update_xaxes(type='category', nticks=10, showgrid=True, gridcolor='#f0f0f0')
    fig.update_layout(
        height=650,
        xaxis_rangeslider_visible=False,
        template="plotly_white",
        margin=dict(l=20, r=20, t=35, b=20),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, use_container_width=True)

    # --- K線圖正下方：四大基本面量化分析模型（精簡重點版） ---
    st.markdown("#### 📌 四大基本面量化快篩（低 PE 護城河檢核）")
    
    pe_val = fundamentals['pe']
    pe_tag = "✅ 低估值安全區 (<15x)" if isinstance(pe_val, float) and pe_val < 15 else "⚠️ 留意估值位階"
    if pe_val == "N/A":
        pe_tag = "暫無預估數據"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">1. 本益比估值 (PE)</div>
            <div class="metric-value">{pe_val}x</div>
            <div class="metric-sub">{pe_tag}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">2. 獲利成長動能 (EPS YoY)</div>
            <div class="metric-value">{fundamentals['eps_growth']}</div>
            <div class="metric-sub">排除低 PE 價值陷阱</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">3. 現金殖利率保護</div>
            <div class="metric-value">{fundamentals['div_yield']}</div>
            <div class="metric-sub">下檔高息防禦支撐</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">4. 機構法人持股共識</div>
            <div class="metric-value">{fundamentals['inst_held']}</div>
            <div class="metric-sub">籌碼穩定度指標</div>
        </div>
        """, unsafe_allow_html=True)

def render_sector_radar():
    st.subheader("🚀 四大基本面 + POPCO V2 雙模型潛力產業雷達")
    st.caption("結合「低 PE 估值安全邊際 + 獲利實質成長」與「POPCO V2 籌碼轉折/多頭共振」，篩選當前具備上漲動能的產業族群：")

    sector_data = [
        {
            "潛力產業別": "1. 生技醫療與 AI 智慧醫療",
            "四大基本面評析 (低PE/防禦)": "評價處於歷史低檔區，不受關稅戰與晶片管制直接衝擊，具備剛性需求與防禦護城河。",
            "POPCO V2 動能特徵": "大盤高檔震盪時資金避風港效應明顯，頻繁出現「破底翻」與底部出量紅燈訊號。",
            "觀察方向 / 指標股": "新藥研發、CDMO 委託製造（如：保瑞 6472、藥華藥 6446、美股 LLY）"
        },
        {
            "潛力產業別": "2. AI 伺服器電源與重電儲能",
            "四大基本面評析 (低PE/成長)": "800V 高壓直流電源與資料中心電力需求強勁，2027 獲利能見度高，修正後 PE 回落至合理區。",
            "POPCO V2 動能特徵": "股價回測季線或 POPCO 趨勢線後支撐強勁，法人買盤回補帶動多頭排列。",
            "觀察方向 / 指標股": "高階電源、重電變壓器（如：台達電 2308、華城 1519、美股 ETN）"
        },
        {
            "潛力產業別": "3. 人形機器人與邊緣 AI 工業電腦",
            "四大基本面評析 (訂單能見度)": "迎來機器人商業化放量與非紅供應鏈轉單，在手訂單明確、單季毛利率具三率三升潛力。",
            "POPCO V2 動能特徵": "受實體 AI (Physical AI) 題材催化，短線量能放大且站穩 20MA 之上。",
            "觀察方向 / 指標股": "精密傳動元件、AI 視覺與控制器（如：上銀 2049、所羅門 2359、美股 ISRG）"
        },
        {
            "潛力產業別": "4. 金融與高殖利率低基期傳產",
            "四大基本面評析 (低PE < 12x)": "本益比普遍低於 12 倍，受惠高股息配發預期，具備極高的估值安全邊際與下檔保護。",
            "POPCO V2 動能特徵": "權值電子股休息時，投信與外資防禦性資金明顯轉進，呈現穩健階梯式墊高。",
            "觀察方向 / 指標股": "壽險金控、高配息航運（如：富邦金 2881、長榮 2603）"
        }
    ]

    df_sectors = pd.DataFrame(sector_data)
    st.table(df_sectors)

    st.info("💡 **雙模型交叉操作心法**：先在「產業雷達」鎖定低估值且具題材催化的族群，再切換至左側 **台股/美股 K線戰情室**，確認該標的 PE 處於安全區間且 POPCO V2 亮出「多頭共振 (紅燈)」時再行分批切入。")

# --- 主畫面路由 ---
if page == "🇹🇼 台股 POPCO K線戰情室":
    render_kline_workspace("TW")
elif page == "🇺🇸 美股 POPCO K線戰情室":
    render_kline_workspace("US")
else:
    render_sector_radar()
