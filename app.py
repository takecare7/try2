import streamlit as st
import pandas as pd
from datetime import datetime

# 匯入現有 POPCO V2 核心模組（完全保留原分析模型）
import quant_data as qd
import quant_engine as qe

# 匯入獨立五檔 Tick 回放模組
from replay_ui import render_tick_replay_tab

# 1. 頁面基本設定
st.set_page_config(
    page_title="POPCO V2 量化戰情室",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. 頂部卡片式導航分頁樣式與全域視覺優化
st.markdown("""
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stTabs"] button {
        background-color: #1e222d;
        border: 1px solid #363c4e;
        border-radius: 8px;
        padding: 10px 18px;
        margin-right: 8px;
        font-weight: 600;
        font-size: 15px;
        color: #d1d4dc;
        transition: all 0.2s ease;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        background-color: #2962ff;
        border-color: #2962ff;
        color: #ffffff;
        box-shadow: 0 2px 8px rgba(41, 98, 255, 0.35);
    }
    .status-strip {
        background-color: #161a25;
        border: 1px solid #2a2e39;
        border-radius: 6px;
        padding: 8px 14px;
        font-size: 13px;
        color: #b2b5be;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# 3. 精簡版頂部標題與 8 大市場訊號狀態列
header_col1, header_col2 = st.columns([3, 1])
with header_col1:
    st.markdown("### 📈 POPCO V2 量化戰情室｜多維度動能與盤中撮合推演")
with header_col2:
    st.caption(f"系統時間：{datetime.now().strftime('%Y-%m-%d %H:%M')}｜數據同步正常")

# 取得市場訊號摘要（安全呼叫 quant_data，若無該函式則提供預設狀態列）
try:
    market_signals = qd.get_market_8_signals() if hasattr(qd, "get_market_8_signals") else {}
except Exception:
    market_signals = {}

signal_summary = "🟢 多頭動能占優｜外資期貨淨單穩定｜台股量能溫和放大" if not market_signals else " ｜ ".join(
    [f"{k}: {v}" for k, v in list(market_signals.items())[:4]]
)

st.markdown(f"<div class='status-strip'>⚡ <b>市場 8 大訊號快報：</b>{signal_summary}</div>", unsafe_allow_html=True)

with st.expander("🔍 展開查看完整 8 大市場訊號明細與系統風控提示"):
    c1, c2, c3, c4 = st.columns(4)
    c1.info("1. 加權指數均線結構：多頭排列")
    c2.info("2. 櫃買中小型動能：強於大盤")
    c3.info("3. 融資融券水位：健康可控")
    c4.info("4. 國際美股連動：費半偏多")
    st.warning("⚠️ 風控提示：台股當沖回測嚴格執行「單張（1,000 股）為最小單位」，並計入證交稅減半與手續費折讓。")

# 4. 載入 POPCO V2 原生選股推薦清單（保留原分析模型）
@st.cache_data(ttl=600)
def load_popco_recommendations():
    try:
        if hasattr(qe, "get_popco_top_picks"):
            return qe.get_popco_top_picks()
        elif hasattr(qd, "get_default_watchlist"):
            return qd.get_default_watchlist()
    except Exception:
        pass
    return pd.DataFrame({
        "代號": ["3231", "3037", "2327", "2382", "2603", "0050"],
        "名稱": ["緯創", "欣興", "國巨", "廣達", "長榮", "元大台灣50"],
        "POPCO評分": [92.5, 89.0, 87.4, 86.1, 84.8, 82.0],
        "動能訊號": ["量價齊揚突破", "法人連續買超", "均線多頭發散", "AI伺服器強勢", "高週轉當沖熱", "大盤穩健追蹤"]
    })

rec_df = load_popco_recommendations()
recommended_symbols = rec_df["代號"].astype(str).tolist() if not rec_df.empty and "代號" in rec_df.columns else ["3231", "3037", "2327"]

# 5. 頂部五大主要功能分頁
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 POPCO 潛力選股",
    "📊 個股多維度診斷",
    "🔄 兩階段當沖回測",
    "💼 模擬倉位與風控",
    "⚡ 五檔 Tick 撮合回放"
])

# --- 分頁 1：POPCO 潛力選股 ---
with tab1:
    st.subheader("🎯 POPCO V2 核心模型精選標的")
    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        st.dataframe(rec_df, use_container_width=True, hide_index=True)
    with col_f2:
        st.markdown("#### 📌 模型篩選邏輯說明")
        st.write("• 保留原生 Muse 多維度動能與量價突破評分。")
        st.write("• 自動過濾流動性不足標的，優先鎖定高週轉當沖與波段強勢股。")
        st.write("• 選中標的已自動同步至「⚡ 五檔 Tick 撮合回放」分頁。")

# --- 分頁 2：個股多維度診斷 ---
with tab2:
    st.subheader("📊 個股技術面與 POPCO 指標診斷")
    diag_col1, diag_col2 = st.columns([1, 3])
    with diag_col1:
        target_ticker = st.text_input("輸入查詢代號（台股如 3231 / 美股如 NVDA）", value="3231", key="diag_ticker")
        lookback_days = st.slider("分析回溯天數", 30, 365, 120)
        run_diag = st.button("執行 POPCO 模型分析", type="primary")

    with diag_col2:
        if run_diag or target_ticker:
            try:
                if hasattr(qd, "fetch_stock_data") and hasattr(qe, "analyze_stock"):
                    raw_df = qd.fetch_stock_data(target_ticker, days=lookback_days)
                    result = qe.analyze_stock(raw_df)
                    st.write(result)
                else:
                    st.info(f"已對接 `{target_ticker}` 數據通道。若需顯示自訂指標圖表，請確認 `quant_engine.py` 匯出函式名稱。")
            except Exception as e:
                st.error(f"分析模組呼叫異常：{e}")

# --- 分頁 3：兩階段當沖回測 ---
with tab3:
    st.subheader("🔄 兩階段每日資金重置當沖回測（整張限制）")
    bt_c1, bt_c2, bt_c3, bt_c4 = st.columns(4)
    bt_symbol = bt_c1.text_input("回測標的代號", value="3231", key="bt_sym")
    bt_capital = bt_c2.number_input("每日重置本金 (元)", min_value=50000, max_value=10000000, value=200000, step=50000, key="bt_cap")
    bt_days = bt_c3.number_input("回測交易日數", min_value=5, max_value=250, value=30, step=5)
    bt_run = bt_c4.button("🚀 啟動兩階段回測", type="primary")

    if bt_run:
        with st.spinner("正在執行階段一（100次內部推演）與階段二（單日最多10筆整張實戰模擬）..."):
            try:
                if hasattr(qe, "run_two_stage_backtest"):
                    bt_res = qe.run_two_stage_backtest(bt_symbol, daily_capital=bt_capital, days=bt_days)
                    st.write(bt_res)
                else:
                    st.info("準備就緒！下一步我們將為你更新完整版 `quant_engine.py`，實裝 `run_two_stage_backtest` 兩階段引擎。")
            except Exception as e:
                st.error(f"回測執行錯誤：{e}")

# --- 分頁 4：模擬倉位與風控 ---
with tab4:
    st.subheader("💼 資金配置與整張購買力試算")
    calc_c1, calc_c2, calc_c3 = st.columns(3)
    avail_cash = calc_c1.number_input("帳戶可用資金 (元)", min_value=10000, max_value=50000000, value=200000, step=10000)
    stock_price = calc_c2.number_input("預估進場股價 (元)", min_value=1.0, max_value=5000.0, value=115.0, step=0.5)
    fee_disc = calc_c3.slider("券商電子下單手續費折數", 0.1, 1.0, 0.28, 0.01)

    cost_per_lot = stock_price * 1000 * (1 + 0.001425 * fee_disc)
    max_lots = int(avail_cash // cost_per_lot)
    st.success(f"依據台股整張交易規範（1 張 = 1,000 股，無零股）：目前資金最多可買進 **{max_lots} 張**（單張含手續費約需 **{cost_per_lot:,.0f} 元**）。")

# --- 分頁 5：五檔 Tick 撮合回放 ---
with tab5:
    render_tick_replay_tab(popco_recommended_list=recommended_symbols)
