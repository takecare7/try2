from datetime import datetime
import pandas as pd
from quant_backtest import run_weekly_reset_backtest
from quant_chart import plot_pro_kline_chart
from quant_chips import get_top_day_trade_stocks
from quant_data import fetch_kline_data, get_prev_day_volume, get_tw_stock_list
from quant_engine import (
    RealtimeIntradayMonitor,
    analyze_full_strategy_consensus,
    compute_indicators,
    compute_kalman_trend_levels,
    compute_luxalgo_msb_ob,
    scan_realtime_swing_signals,
)
import streamlit as st

st.set_page_config(
    page_title="台股量化交易與早盤即時監控系統",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 全白底高質感 CSS 樣式
st.markdown(
    """
<style>
    .stApp { background-color: #ffffff; color: #1e293b; }
    [data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; }
    .metric-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }
</style>
""",
    unsafe_allow_html=True,
)

# 初始化即時監控引擎
if "intraday_monitor" not in st.session_state:
  st.session_state.intraday_monitor = RealtimeIntradayMonitor(
      cooldown_minutes=15
  )

stock_dict = get_tw_stock_list()

# ==========================================
# 側邊欄：標的與策略參數設定
# ==========================================
with st.sidebar:
  st.title("📊 量化參數與即時監控")
  mkt = st.selectbox("市場", ["TW", "US"], index=0)
  symbol = st.text_input("股票 / ETF 代號", value="2330").strip().upper()
  stock_name = stock_dict.get(symbol, symbol)
  st.caption(f"當前標的：**{symbol} {stock_name}**")

  tf = st.selectbox(
      "K線週期", ["1d", "60m", "15m", "5m", "1m"], index=0
  )

  st.divider()
  st.subheader("🚨 開盤黃金1小時即時提醒參數")
  enable_realtime = st.toggle("啟用開盤半小時/1小時監控", value=True)
  test_mode = st.checkbox(
      "模擬盤中觸發測試 (非09:05~10:00時段可用)", value=True
  )
  vol_ratio_th = (
      st.slider("早盤半小時爆量門檻 (佔昨量 %)", 15, 80, 40, step=5) / 100.0
  )
  big_order_wan = st.number_input(
      "1小時內主力單分鐘大單門檻 (萬)", min_value=300, max_value=10000, value=1500, step=100
  )
  watch_list_str = st.text_input(
      "即時監控自選清單 (逗號分隔)", value="2330,2317,2382,3231,2603,0050"
  )

  st.divider()
  with st.expander("⚙️ 進階技術指標參數"):
    vm = st.number_input("量能均線週期", 3, 60, 5)
    rs = st.number_input("RSI 週期", 5, 30, 14)
    rb = st.number_input("RSI 超買門檻", 60, 90, 70)
    bbs = st.number_input("布林通道標準差", 1.0, 3.5, 2.0, step=0.1)
    ml = st.number_input("布林/Z-Score 均線週期", 10, 60, 20)
    stp = st.number_input("SuperTrend ATR週期", 5, 30, 10)
    stm = st.number_input("SuperTrend 乘數", 1.0, 5.0, 3.0, step=0.5)
    pl = st.number_input("Pivot 轉折左右K棒數", 2, 15, 5)
    mz = st.number_input("Z-Score 警戒值", 1.0, 4.0, 2.0, step=0.2)
    mo = st.number_input("最大顯示 Order Block 數", 1, 10, 3)
    ks = st.number_input("Kalman 過程噪聲", 0.001, 0.1, 0.01, format="%.3f")
    kl = st.number_input("Kalman 測量噪聲", 0.01, 1.0, 0.1, format="%.2f")

# ==========================================
# 主畫面分頁設計
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 主圖分析與策略共識",
    "🚨 開盤黃金1小時即時提醒",
    "🔥 昨日當沖排行與主力籌碼",
    "💰 每週10萬重置回測",
])

# ------------------------------------------
# 分頁 1：主圖分析與策略共識
# ------------------------------------------
with tab1:
  raw = fetch_kline_data(symbol, mkt=mkt, tf=tf)
  if raw is None or raw.empty or len(raw) < 2:
    st.warning(
        f"⚠️ 無法取得 {symbol} 的即時報價資料，請確認代號是否正確或稍後再試。"
    )
  else:
    df = compute_indicators(
        raw,
        mkt,
        tf,
        vm,
        rs,
        rb,
        bbs,
        ml,
        int(stp),
        float(stm),
        pl,
        mz,
        ks,
        kl,
    )
    pdf, obs, msbs = compute_luxalgo_msb_ob(df, pl, mz, mo)
    pdf, kb = compute_kalman_trend_levels(pdf, ks, kl)

    lat = pdf.iloc[-1]
    prv = pdf.iloc[-2]
    chg = float(lat["close"] - prv["close"])
    pct = (chg / float(prv["close"]) * 100) if float(prv["close"]) > 0 else 0.0

    consensus = analyze_full_strategy_consensus(pdf, obs, msbs)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"{symbol} {stock_name} 最新價",
        f"{lat['close']:.2f}",
        f"{chg:+.2f} ({pct:+.2f}%)",
    )
    c2.metric("成交量 (張)", f"{lat['volume']:,.0f}")
    c3.metric("多空策略共識", f"{consensus['signal']} ({consensus['score']}分)")
    c4.metric(
        "Kalman 趨勢線",
        f"{lat['kalman_trend']:.2f}",
        "站穩偏多" if lat["close"] >= lat["kalman_trend"] else "跌破偏空",
    )

    with st.expander("📋 查看多空策略共識判斷明細", expanded=True):
      for r in consensus["reasons"]:
        st.write(r)

    fig = plot_pro_kline_chart(
        pdf, symbol, stock_name, obs=obs, msbs=msbs, kb=kb
    )
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------
# 分頁 2：開盤黃金 1 小時即時提醒雷達
# ------------------------------------------
with tab2:
  st.subheader("🚨 開盤半小時 / 1 小時內大量進出點即時偵測")
  st.caption(
      "監控條件：09:05~09:30 累積量突破昨量設定比例且突破早盤前5分K高低點 + 站穩/跌破 VWAP；09:05~10:00 單分鐘大單急拉/倒貨。"
  )

  col_btn1, col_btn2 = st.columns([1, 4])
  with col_btn1:
    scan_now = st.button("🔄 立即掃描自選清單", type="primary")

  if enable_realtime or scan_now:
    watch_codes = [
        c.strip().upper() for c in watch_list_str.split(",") if c.strip()
    ]
    all_alerts = []
    with st.spinner("正在掃描盤中 1 分鐘 K 線與主力大單動向..."):
      for code in watch_codes:
        name = stock_dict.get(code, code)
        df_1m = fetch_kline_data(code, mkt="TW", tf="1m")
        prev_vol = get_prev_day_volume(code, mkt="TW")
        alerts = st.session_state.intraday_monitor.scan_stock(
            stock_id=code,
            stock_name=name,
            df_1m=df_1m,
            prev_vol=prev_vol,
            vol_ratio_th=vol_ratio_th,
            big_order_wan=big_order_wan,
            test_mode=test_mode,
        )
        all_alerts.extend(alerts)

    if all_alerts:
      st.success(f"🔔 共偵測到 {len(all_alerts)} 筆符合條件的即時進出訊號！")
      st.dataframe(pd.DataFrame(all_alerts), use_container_width=True)
    else:
      st.info(
          "目前監控清單尚未觸發新的爆量進出點（若非台股 09:05~10:00 盤中時段，請確認左側已勾選「模擬盤中觸發測試」）。"
      )

# ------------------------------------------
# 分頁 3：前一日當沖排行與主力籌碼
# ------------------------------------------
with tab3:
  st.subheader("🔥 前一交易日台股當沖熱門排行與損益追蹤")
  df_dt = get_top_day_trade_stocks(top_n=15)
  st.dataframe(df_dt, use_container_width=True)

# ------------------------------------------
# 分頁 4：每週 10 萬資金重置回測
# ------------------------------------------
with tab4:
  st.subheader("💰 每週 10 萬元資金重置回測模擬器")
  bt_col1, bt_col2 = st.columns(2)
  with bt_col1:
    bt_mode = st.radio("交易模式", ["當沖", "隔日沖"], horizontal=True)
  with bt_col2:
    bt_symbols_str = st.text_input(
        "回測標的池", value="2330,2317,2382,3231,2603,0050"
    )

  if st.button("▶️ 執行每週 10 萬重置回測"):
    bt_codes = [
        c.strip().upper() for c in bt_symbols_str.split(",") if c.strip()
    ]
    res_df, summary = run_weekly_reset_backtest(
        bt_codes, initial_capital=100000.0, mode=bt_mode
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("總交易次數", f"{summary['total_trades']} 筆")
    m2.metric("累計淨損益 (已扣稅費)", f"{summary['total_pnl']:+,.0f} 元")
    m3.metric("策略勝率", f"{summary['win_rate']:.1f} %")
    if not res_df.empty:
      st.dataframe(res_df, use_container_width=True)
    else:
      st.warning("區間內無符合進場條件之交易紀錄。")
