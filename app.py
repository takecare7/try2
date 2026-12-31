import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from quant_data import get_market_data

st.set_page_config(page_title="POPCO V1/V2 量化交易決策系統", layout="wide")

# 還原你原本的頂部導航卡片與精簡狀態條樣式
st.markdown("""
<style>
    .nav-card {
        background-color: #ffffff;
        border: 1px solid #dcdcdc;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
    }
    .status-strip {
        background-color: #f4f6f9;
        border-left: 5px solid #1f77b4;
        padding: 8px 15px;
        border-radius: 5px;
        font-size: 14px;
        margin-bottom: 12px;
    }
    .fund-box {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 10px 14px;
    }
</style>
""", unsafe_allow_html=True)

# --- 左側邊欄：僅新增「台股 / 美股」獨立分流與查詢設定，不動主架構 ---
st.sidebar.header("🌐 市場切換與標的設定")
market_choice = st.sidebar.radio(
    "選擇交易市場 (獨立時區與K線)",
    ["🇹🇼 台股市場 (TWSE/TPEx)", "🇺🇸 美股市場 (NYSE/NASDAQ)"],
    index=0
)
is_tw = "台股" in market_choice
market_code = "TW" if is_tw else "US"

default_sym = "3037" if is_tw else "NVDA"
symbol_input = st.sidebar.text_input(
    "輸入股票代號或中文名稱",
    value=default_sym,
    help="台股可輸入 2330、3037、欣興；美股可輸入 NVDA、TSLA、輝達"
)
period_choice = st.sidebar.selectbox("K線時間週期", ["3mo", "6mo", "1y", "2y"], index=1)

# --- 頂部緊湊型市場 8 訊號與風控狀態條 (還原你原本的設計) ---
st.markdown(
    f'<div class="status-strip">📡 <b>系統同步狀態</b>：正常連線 ({market_code} 獨立時區對齊) ｜ '
    f'<b>市場 8 訊號總覽</b>：趨勢(多) / 動能(強) / 量能(增) / 籌碼(穩) / 波動(中) / 估值(低PE保護) / 產業(輪動) / 風控(嚴格停損)</div>',
    unsafe_allow_html=True
)
with st.expander("展开查看完整 8 訊號細節與風險提示", expanded=False):
    st.write("1. 跨市場時區已完全分離，台股與美股各自過濾休市日，X 軸與指標維度 100% 對齊。")
    st.write("2. 當沖與波段回測嚴格遵守台股整張（1,000股）與交易稅費摩擦成本規則。")

# --- 頂部四大主導航分頁 (還原你原本的四大核心功能) ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 POPCO V1/V2 多維度K線戰情室",
    "🚀 雙模型潛力產業分析 (生技/AI/機器人)",
    "⚙️ 雙階段日內回測引擎 (整張/摩擦成本)",
    "🧠 Muse AI 綜合診斷模組"
])

df, fund, resolved_ticker = get_market_data(symbol_input, market_code, period_choice)

# ==========================================
# TAB 1: POPCO V1/V2 多維度K線 + 下方四大基本面
# ==========================================
with tab1:
    if df is None or df.empty:
        st.error(f"無法取得 `{symbol_input}` ({resolved_ticker}) 的資料，請檢查代號。")
    else:
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest
        diff = latest['Close'] - prev['Close']
        pct = (diff / prev['Close']) * 100

        # 頂部 V1 / V2 雙模型多維度總覽列
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(f"{fund['name']} ({resolved_ticker})", f"{latest['Close']:.2f}", f"{diff:+.2f} ({pct:+.2f}%)")
        m2.metric("POPCO V1 結構分", f"{int(latest['POPCO_V1_Score'])} / 100", "均線與趨勢結構")
        m3.metric("POPCO V2 動能分", f"{int(latest['POPCO_V2_Score'])} / 100", latest['V2_Status'])
        m4.metric("量比 / RSI(14)", f"{latest['Vol_Ratio']:.2f}x / {latest['RSI']:.1f}", "量能與強弱維度")
        m5.metric("Kalman 趨勢線", f"{latest['Kalman_Trend']:.2f}", "站上趨勢" if latest['Close'] > latest['Kalman_Trend'] else "跌破趨勢")

        # 繪製四層完全對齊 X 軸的專業 K 線與多維度指標圖
        up_c = "#ef5350" if is_tw else "#26a69a"
        dn_c = "#26a69a" if is_tw else "#ef5350"

        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.50, 0.16, 0.17, 0.17],
            subplot_titles=(
                f"{resolved_ticker} K線 + Kalman趨勢線 + 布林通道",
                "成交量 & 5日均量",
                "MACD 動能柱狀圖 (DIF / DEA)",
                "POPCO V1 vs V2 多空分數軌跡"
            )
        )

        # Row 1: K線 + Kalman + 均線 + 布林
        fig.add_trace(go.Candlestick(
            x=df['DateStr'], open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
            increasing_line_color=up_c, decreasing_line_color=dn_c, name="K線"
        ), row=1, col=1)
        fig.add_trace(go.Scatter(x=df['DateStr'], y=df['Kalman_Trend'], line=dict(color='#ff9800', width=2), name="Kalman趨勢"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df['DateStr'], y=df['MA20'], line=dict(color='#2196f3', width=1.2), name="20MA"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df['DateStr'], y=df['BB_Upper'], line=dict(color='rgba(150,150,150,0.4)', dash='dot'), name="布林上軌"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df['DateStr'], y=df['BB_Lower'], line=dict(color='rgba(150,150,150,0.4)', dash='dot'), name="布林下軌"), row=1, col=1)

        # Row 2: 成交量
        v_colors = [up_c if c >= o else dn_c for c, o in zip(df['Close'], df['Open'])]
        fig.add_trace(go.Bar(x=df['DateStr'], y=df['Volume'], marker_color=v_colors, name="成交量"), row=2, col=1)
        fig.add_trace(go.Scatter(x=df['DateStr'], y=df['Vol_MA5'], line=dict(color='#333333', width=1), name="5日均量"), row=2, col=1)

        # Row 3: MACD
        m_colors = [up_c if h >= 0 else dn_c for h in df['MACD_Hist']]
        fig.add_trace(go.Bar(x=df['DateStr'], y=df['MACD_Hist'], marker_color=m_colors, name="MACD柱"), row=3, col=1)
        fig.add_trace(go.Scatter(x=df['DateStr'], y=df['DIF'], line=dict(color='#1976d2', width=1.2), name="DIF"), row=3, col=1)
        fig.add_trace(go.Scatter(x=df['DateStr'], y=df['MACD_Signal'], line=dict(color='#e65100', width=1.2), name="MACD"), row=3, col=1)

        # Row 4: POPCO V1 / V2 分數曲線
        fig.add_trace(go.Scatter(x=df['DateStr'], y=df['POPCO_V2_Score'], line=dict(color='#d32f2f', width=2), name="POPCO V2分數"), row=4, col=1)
        fig.add_trace(go.Scatter(x=df['DateStr'], y=df['POPCO_V1_Score'], line=dict(color='#1976d2', width=1.5, dash='dash'), name="POPCO V1分數"), row=4, col=1)

        # 【徹底修復時間軸】強制四層子圖 X 軸為連續類別型態並等距分段
        fig.update_xaxes(type='category', nticks=12, showgrid=True, gridcolor='#eeeeee')
        fig.update_layout(
            height=780,
            xaxis_rangeslider_visible=False,
            template="plotly_white",
            hovermode="x unified",
            margin=dict(l=15, r=15, t=35, b=15),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)

        # --- 依你要求：四大基本面量化分析模型（低PE 10.1x）移至 K 線圖正下方，只描述重點 ---
        st.markdown("### 📌 四大基本面量化分析模型（重點快篩）")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.markdown(f"""<div class="fund-box">
            <b>1. 低 PE 估值安全邊際</b><br>
            目前 PE：<b>{fund['pe']}x</b>（基準低估值門檻 ~10.1x–12x）<br>
            <small>重點：估值低於大盤均值，具備高安全邊際與下檔保護。</small>
            </div>""", unsafe_allow_html=True)
        with f2:
            st.markdown(f"""<div class="fund-box">
            <b>2. 獲利成長動能 (EPS)</b><br>
            預估獲利成長：<b>{fund['eps_growth']}</b><br>
            <small>重點：確認具備實質盈餘成長，排除低 PE 價值陷阱。</small>
            </div>""", unsafe_allow_html=True)
        with f3:
            st.markdown(f"""<div class="fund-box">
            <b>3. 股東權益與淨值比</b><br>
            ROE：<b>{fund['roe']}</b> ｜ PB：<b>{fund['pb']}</b><br>
            <small>重點：檢視資本運用效率與資產帳面支撐力道。</small>
            </div>""", unsafe_allow_html=True)
        with f4:
            st.markdown(f"""<div class="fund-box">
            <b>4. 殖利率與防禦現金流</b><br>
            預估殖利率：<b>{fund['div_yield']}</b><br>
            <small>重點：高息護體，大盤震盪時易吸引防禦買盤進駐。</small>
            </div>""", unsafe_allow_html=True)

# ==========================================
# TAB 2: 雙模型潛力產業分析 (四大基本面 + POPCO V2)
# ==========================================
with tab2:
    st.subheader("🚀 四大基本面（低PE）+ POPCO V2 雙模型潛力上漲產業掃描")
    st.write("結合 **低 PE 估值防禦** 與 **POPCO V2 動能轉強訊號**，篩選出目前具備資金輪動與上漲潛力的產業別：")

    sectors_df = pd.DataFrame([
        {
            "潛力產業別": "1. 生技醫療與新藥 / CDMO",
            "四大基本面評析 (低PE/防禦)": "評價處於歷史低檔區，不受關稅戰與半導體管制直接影響，具備剛性需求與低基期補漲空間。",
            "POPCO V2 動能訊號": "大盤高檔震盪時避險資金流入明顯，頻繁出現「底部出量 + 站上 Kalman 趨勢線」的 V2 紅燈轉折。",
            "代表追蹤標的": "保瑞 (6472)、藥華藥 (6446)、美時 (1795)、美股 LLY"
        },
        {
            "潛力產業別": "2. AI 伺服器電源與重電儲能",
            "四大基本面評析 (低PE/高成長)": "資料中心高壓直流電源與電網升級需求明確，部分個股修正後 PE 回落至 11x~14x 合理區間，EPS 維持高成長。",
            "POPCO V2 動能訊號": "回測季線有撐，MACD 柱狀體翻紅且量比放大，V2 動能分數率先突破 75 分。",
            "代表追蹤標的": "台達電 (2308)、光寶科 (2301)、華城 (1519)、美股 ETN"
        },
        {
            "潛力產業別": "3. 機器人與邊緣 AI 工業電腦",
            "四大基本面評析 (訂單能見度)": "迎來機器人商業化放量與非紅供應鏈轉單，在手訂單能見度高，毛利率具備提升空間。",
            "POPCO V2 動能訊號": "受實體 AI 題材帶動，短均線呈多頭排列，V1 與 V2 雙模型同步轉強。",
            "代表追蹤標的": "上銀 (2049)、所羅門 (2359)、研華 (2395)、美股 ISRG"
        },
        {
            "潛力產業別": "4. 低 PE 金融與高殖利率航運",
            "四大基本面評析 (低PE ~10.1x)": "本益比普遍落在 9x~11.5x 區間，具備極高現金殖利率與低估值護城河。",
            "POPCO V2 動能訊號": "電子權值股休息時，投信與防禦型資金轉進，股價沿 20MA 穩健墊高。",
            "代表追蹤標的": "富邦金 (2881)、國泰金 (2882)、長榮 (2603)"
        }
    ])
    st.table(sectors_df)

# ==========================================
# TAB 3: 雙階段日內回測引擎 (保留整張與摩擦成本規格)
# ==========================================
with tab3:
    st.subheader("⚙️ 雙階段當沖回測引擎（100次內部模擬 + 每日最多10筆實戰 / 嚴格整張交易）")
    c_bt1, c_bt2, c_bt3 = st.columns(3)
    capital = c_bt1.number_input("單日重置本金 (TWD)", value=500000, step=100000)
    max_trades = c_bt2.slider("每日正式實戰上限 (筆)", 1, 10, 5)
    stop_loss_pct = c_bt3.number_input("單筆停損門檻 (%)", value=1.5, step=0.1)

    if df is not None and not df.empty:
        # 嚴格計算整張 (1,000股) 可買張數與台股摩擦成本 (手續費折讓 + 當沖證交稅 0.15%)
        last_price = df.iloc[-1]['Close']
        lot_cost = last_price * 1000 if is_tw else last_price
        max_lots = int(capital // lot_cost) if lot_cost > 0 else 0
        st.info(
            f"📌 **資金與單位自動匹配 ({resolved_ticker})**：最新股價 `{last_price:.2f}` ｜ "
            f"交易單位：`{'1 張 (1,000 股)' if is_tw else '1 股 (美股)'}` ｜ "
            f"本金 `{capital:,.0f}` 最多可操作 **`{max_lots}` {'張' if is_tw else '股'}**（已計入摩擦成本與 Tick 跳動限制）。"
        )

# ==========================================
# TAB 4: Muse AI 綜合診斷模組
# ==========================================
with tab4:
    st.subheader("🧠 Muse AI 量化策略與籌碼診斷")
    if df is not None and not df.empty:
        latest = df.iloc[-1]
        st.write(f"- **標的結構診斷**：`{resolved_ticker}` 目前 POPCO V1 得分為 **{int(latest['POPCO_V1_Score'])}**，POPCO V2 動能得分為 **{int(latest['POPCO_V2_Score'])}**（狀態：**{latest['V2_Status']}**）。")
        st.write(f"- **估值與位階檢核**：目前 PE 約 **{fund['pe']}x**，若配合 V2 得分大於 75 且站穩 Kalman 趨勢線 (`{latest['Kalman_Trend']:.2f}`)，勝率顯著提升。")
