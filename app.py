import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta, date
from quant_engine import TW_TZ, get_now_tw_str, fetch_twse_top25_raw, fetch_swing_institutional_chips, fetch_history_raw, compute_indicators, detect_zones, scan_realtime_swing_signals, run_backtest_single

st.set_page_config(page_title="全球台美股 V9.5 多空強弱分級量化系統", layout="wide")
st.markdown("<style>.stApp{background-color:#0b0e14;color:#e0e3eb;}div[data-testid='stMetricValue']{font-size:1.2rem;color:#26a69a;}.block-container{padding-top:1.2rem;}.score-banner{background:linear-gradient(90deg,#161b26,#1e2536);border:1px solid #2e374d;border-radius:8px;padding:12px 18px;margin-bottom:12px;}</style>", unsafe_allow_html=True)

@st.cache_data(ttl=15)
def get_top25_cached(mode): return fetch_twse_top25_raw(mode=mode)
@st.cache_data(ttl=30)
def get_swing_chips_cached(): return fetch_swing_institutional_chips()
@st.cache_data(ttl=15)
def get_history_cached(sym, tf, s, e, p): return fetch_history_raw(sym, tf, s, e, p)

LVL_DESC = {
    1: "1級 (微弱試單/觀察)",
    2: "2級 (初步轉強/轉弱)",
    3: "3級 (多因子共振建議)",
    4: "4級 (強勢趨勢建議進出場)",
    5: "5級 (最強烈建議進出場🔥)"
}

c_top1, c_top2 = st.columns([3.2, 1.0])
c_top1.caption(f"🕒 台灣時間：`{get_now_tw_str()}` ｜ 1～5 級多因子強弱分級（5級最高）")
if c_top2.button("🔄 強制刷新即時數據", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.title("🌐 V9.5 多空分級中心")
app_mode = st.sidebar.radio("選擇功能頁面", ["📈 多週期 K 線看盤（1~5級強弱提示）", "📡 即時買入/賣空與波段主力雷達", "📊 V9.5 多空雙向當沖策略回測", "🔥 盤中即時熱門 25 強掃描器"])
trade_direction = st.sidebar.radio("🧭 操作方向模式", ["📈 做多 (Long)", "📉 賣空 (Short)"])

with st.sidebar.expander("📐 K 線圖表顯示開關", expanded=True):
    color_style = st.radio("K 線配色", ["台股慣例（紅漲綠跌）", "美股慣例（綠漲紅跌）"])
    show_star = st.checkbox("⭐ 顯示 1~5 級強弱提示標記", True)
    min_show_lvl = st.slider("最低顯示強弱等級 (1~5級)", 1, 5, 3, 1)
    show_zones = st.checkbox("顯示壓力/支撐色帶", True)
    show_pred = st.checkbox("顯示進/出場預測線", True)
    show_bb = st.checkbox("顯示布林通道", True)
    show_vwap = st.checkbox("顯示 VWAP 成本線", True)

with st.sidebar.expander("🎛️ 進階量化參數", expanded=False):
    vol_mult = st.slider("成交量放大倍數", 1.0, 3.0, 1.3, 0.1)
    rsi_sell = st.slider("RSI 過熱門檻", 70, 90, 80, 5)
    rsi_buy = st.slider("RSI 超賣門檻", 10, 35, 25, 5)
    bb_std = st.slider("布林標準差倍數", 1.5, 3.0, 2.0, 0.5)
    rr_ratio = st.slider("停利風險報酬比", 1.5, 4.0, 2.0, 0.5)

with st.sidebar.expander("📦 回測部位設定", expanded=False):
    def_lots = st.number_input("台股模擬張數", 1, 50, 1, 1)
    us_usd = st.number_input("美股模擬金額(USD)", 1000, 100000, 10000, 1000)

if app_mode == "📈 多週期 K 線看盤（1~5級強弱提示）":
    is_long = "做多" in trade_direction
    st.subheader(f"📈 多週期 K 線看盤（{'📈 做多' if is_long else '📉 賣空'} ｜ 🟡買1~5級 / ⚪空1~5級）")
    if "selected_symbol" not in st.session_state: st.session_state["selected_symbol"] = "2330"

    c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.3, 1.2])
    user_symbol = c1.text_input("🔎 股票代號 (台/美股)", key="selected_symbol").strip()
    tf_map = {"5分K (當沖主力)": "5m", "1分K (極短線)": "1m", "3分K (轉折常用)": "3m", "15分K (波段主力)": "15m", "30分K": "30m", "60分K (波段)": "60m", "日K線": "1d"}
    tf_lbl = c2.selectbox("⏱️ K 線週期", list(tf_map.keys()))
    tf_code = tf_map[tf_lbl]
    rng_map = {"近 5 日": "5d", "近 1 日": "1d", "近 2 日": "2d", "近 1 個月": "1mo", "近 3 個月": "3mo", "近 1 年": "1y", "📅 自訂日期": "custom"}
    rng_mode = rng_map[c3.selectbox("🗓️ 查看時間段", list(rng_map.keys()))]
    max_bars = c4.selectbox("📊 顯示根數", [80, 120, 200, 300, 500], index=2)

    s_str, e_str, p_param = None, None, rng_mode
    if rng_mode == "custom":
        dc1, dc2, _ = st.columns([1, 1, 2])
        td = datetime.now(TW_TZ).date()
        sd = dc1.date_input("開始日期", value=td - timedelta(days=5 if tf_code != "1d" else 90), max_value=td)
        ed = dc2.date_input("結束日期", value=td, min_value=sd, max_value=td)
        s_str, e_str = sd.strftime("%Y-%m-%d"), (ed + timedelta(days=1)).strftime("%Y-%m-%d")
    else:
        if tf_code == "1d" and rng_mode in ["1d", "2d", "5d"]: p_param = "3mo"
        elif tf_code in ["1m", "3m"] and rng_mode in ["1mo", "3mo", "1y"]: p_param = "5d"
        elif tf_code in ["5m", "15m", "30m"] and rng_mode in ["3mo", "1y"]: p_param = "1mo"

    df_raw, mkt, tk = get_history_cached(user_symbol, tf_code, s_str, e_str, p_param)
    if df_raw.empty or len(df_raw) < 2:
        st.error(f"查無 `{user_symbol}` 資料，請確認代號或重試。")
        st.stop()

    df = compute_indicators(df_raw, mkt, tf_code, vol_mult, rsi_sell, rsi_buy, bb_std, min_show_lvl)
    pdf = df.tail(max_bars).reset_index(drop=True)
    lv = detect_zones(pdf, trade_direction, rr_ratio)
    lat, prv = pdf.iloc[-1], pdf.iloc[-2]
    chg = lat["close"] - prv["close"]
    sc = int(lat["LONG_SCORE" if is_long else "SHORT_SCORE"])
    cur_lvl = int(lat["BUY_LVL" if is_long else "SELL_LVL"])
    sc_col = "#ffd740" if (cur_lvl >= 4 and is_long) else ("#ff9800" if cur_lvl >= 3 else "#90caf9")

    st.markdown(f"<div class='score-banner'><b>🤖 V9.5 {'買進' if is_long else '賣空'}強弱等級：<span style='color:{sc_col};font-size:1.3rem;'>{LVL_DESC[cur_lvl]}</span>（{sc}/100分）</b> ｜ <span style='color:#80cbc4;'>時間：{lat['date']}</span><br><small style='color:#9aa5b1;'>8大因子：VWAP({'站上' if lat['close']>lat['VWAP'] else '跌破'}) ｜ ADX：{lat['ADX']:.1f} ｜ KD：{lat['K']:.0f}/{lat['D']:.0f} ｜ RSI：{lat['RSI']:.1f} ｜ MACD柱：{lat['MACD_HIST']:+.2f}</small></div>", unsafe_allow_html=True)

    m = st.columns(6)
    m[0].metric(f"最新價 ({tk})", f"{lat['close']:.2f} {'TWD' if mkt=='TW' else 'USD'}", f"{chg:+.2f} ({chg/prv['close']*100:+.2f}%)")
    m[1].metric("買/空強弱對比", f"買{int(lat['BUY_LVL'])}級 / 空{int(lat['SELL_LVL'])}級", f"多{lat['LONG_SCORE']}分 vs 空{lat['SHORT_SCORE']}分")
    m[2].metric("累計 VWAP", f"{lat['VWAP']:.2f}")
    m[3].metric("🟡 建議買入" if is_long else "⚪ 建議放空", f"{lv['pred_entry']}")
    m[4].metric("🎯 目標停利", f"{lv['pred_target']}")
    m[5].metric("🛡️ 防守停損", f"{lv['pred_stop']}")

    up_c = "#ef5350" if "台股" in color_style else "#26a69a"
    dn_c = "#26a69a" if "台股" in color_style else "#ef5350"
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=[0.54, 0.14, 0.16, 0.16], subplot_titles=(f"{tk} 【{tf_lbl}】 K線（數字1~5級強弱標記）", "成交量", "MACD", "RSI(14)"))
    fig.add_trace(go.Candlestick(x=pdf["date"], open=pdf["open"], high=pdf["high"], low=pdf["low"], close=pdf["close"], increasing_line_color=up_c, decreasing_line_color=dn_c, name="K線"), row=1, col=1)
    for ma, col in [("MA5", "#ffd54f"), ("MA10", "#81d4fa"), ("MA20", "#29b6f6")]:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf[ma], line=dict(color=col, width=1), name=ma), row=1, col=1)
    if show_bb:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["BB_UPPER"], line=dict(color="rgba(186,104,200,0.6)", width=1, dash="dot"), name="布林上"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["BB_LOWER"], line=dict(color="rgba(186,104,200,0.6)", width=1, dash="dot"), fill="tonexty", fillcolor="rgba(186,104,200,0.06)", name="布林下"), row=1, col=1)
    if show_vwap:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["VWAP"], line=dict(color="#ff9800", width=2), name="VWAP"), row=1, col=1)
    if show_star:
        bp, sp = pdf[pdf["STAR_BUY"]], pdf[pdf["STAR_SELL"]]
        fig.add_trace(go.Scatter(x=bp["date"], y=bp["low"]*0.994, mode="markers+text", marker=dict(symbol="star", size=14, color="#ffd740", line=dict(width=1, color="#fff")), text=[f"買{int(v)}" for v in bp["BUY_LVL"]], textposition="bottom center", textfont=dict(color="#ffd740", size=11), name="🟡買1~5級"), row=1, col=1)
        fig.add_trace(go.Scatter(x=sp["date"], y=sp["high"]*1.006, mode="markers+text", marker=dict(symbol="star", size=14, color="#b0bec5", line=dict(width=1, color="#fff")), text=[f"空{int(v)}" for v in sp["SELL_LVL"]], textposition="top center", textfont=dict(color="#cfd8dc", size=11), name="⚪空1~5級"), row=1, col=1)
    if show_zones:
        fig.add_hrect(y0=lv["res_bottom"], y1=lv["res_top"], fillcolor="rgba(239,83,80,0.14)", line_width=0, annotation_text="壓力", row=1, col=1)
        fig.add_hrect(y0=lv["sup_bottom"], y1=lv["sup_top"], fillcolor="rgba(38,166,154,0.14)", line_width=0, annotation_text="支撐", row=1, col=1)
    if show_pred:
        fig.add_hline(y=lv["pred_target"], line_dash="dash", line_color="#00e676", annotation_text=f"停利 {lv['pred_target']}", row=1, col=1)
        fig.add_hline(y=lv["pred_entry"], line_dash="dot", line_color="#ffd740", annotation_text=f"進場 {lv['pred_entry']}", row=1, col=1)
        fig.add_hline(y=lv["pred_stop"], line_dash="dash", line_color="#ff5252", annotation_text=f"停損 {lv['pred_stop']}", row=1, col=1)

    fig.add_trace(go.Bar(x=pdf["date"], y=pdf["vol_display"], marker_color=[up_c if c >= o else dn_c for c, o in zip(pdf["close"], pdf["open"])], name="量"), row=2, col=1)
    fig.add_trace(go.Bar(x=pdf["date"], y=pdf["MACD_HIST"], marker_color=[up_c if h >= 0 else dn_c for h in pdf["MACD_HIST"]], name="MACD柱"), row=3, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["MACD_DIF"], line=dict(color="#ffd54f", width=1.2), name="DIF"), row=3, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["MACD_DEA"], line=dict(color="#4fc3f7", width=1.2), name="DEA"), row=3, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["RSI"], line=dict(color="#ffa726", width=1.5), name="RSI"), row=4, col=1)
    fig.add_hline(y=rsi_sell, line_dash="dash", line_color="rgba(224,64,251,0.5)", row=4, col=1)
    fig.add_hline(y=rsi_buy, line_dash="dash", line_color="rgba(38,166,154,0.5)", row=4, col=1)
    fig.update_yaxes(range=[0, 100], row=4, col=1)
    fig.update_layout(height=880, template="plotly_dark", xaxis_rangeslider_visible=False, hovermode="x unified", margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.02))
    fig.update_xaxes(type="category", nticks=10)
    st.plotly_chart(fig, use_container_width=True)

elif app_mode == "📡 即時買入/賣空與波段主力雷達":
    st.subheader("📡 波段主力籌碼追蹤 ＋ 1~5 級強弱雷達掃描")
    buy_c, sell_c, c_stat = get_swing_chips_cached()
    st.caption(f"📊 `{c_stat}`")
    cl, cr = st.columns(2)
    cl.markdown("#### 🟡 波段主力買進重心")
    cl.dataframe(buy_c, use_container_width=True, hide_index=True) if not buy_c.empty else cl.info("尚無資料")
    cr.markdown("#### ⚪ 波段主力調節賣空重心")
    cr.dataframe(sell_c, use_container_width=True, hide_index=True) if not sell_c.empty else cr.info("尚無資料")

    st.markdown("---")
    rc1, rc2, rc3 = st.columns([2.2, 1.0, 1.0])
    def_rad = ", ".join(list(dict.fromkeys(buy_c["代號"].head(6).tolist() + sell_c["代號"].head(6).tolist()))) + ", NVDA, TSLA" if not buy_c.empty else "2330, 2317, 2454, 2382, 3231, 2603, NVDA, TSLA"
    r_syms = rc1.text_input("波段監控清單", value=def_rad)
    r_tf = rc2.selectbox("波段週期", ["15m", "60m", "5m"])
    r_lvl = rc3.slider("最低觸發級數 (1~5級)", 1, 5, 3, 1)
    if st.button("📡 立即掃描 1~5 級買入/賣空訊號", type="primary"):
        rdf = scan_realtime_swing_signals([s.strip() for s in r_syms.split(",") if s.strip()], r_tf, r_lvl)
        st.dataframe(rdf, use_container_width=True, hide_index=True) if not rdf.empty else st.info("目前無達標標的，可調降級數後重試。")

elif app_mode == "📊 V9.5 多空雙向當沖策略回測":
    st.subheader("📊 V9.5 多空雙向當沖回測（已修復賣空觸發條件）")
    def_bt = st.session_state.get("bt_symbols_preset", "2330, 2317, 2454, 2382, 3231, 2603, 3017, 2303, 2881, 0050, NVDA, TSLA")
    bc = st.columns([1.0, 1.1, 1.9, 0.8, 0.8])
    bt_d = bc[0].date_input("回測日期", value=date(2026, 12, 24))
    bt_s = bc[1].selectbox("交易方向", ["📈 做多 (Long)", "📉 賣空 (Short)"], index=0 if "做多" in trade_direction else 1)
    bt_str = bc[2].text_input("股票清單", value=def_bt)
    f_disc = bc[3].number_input("手續費折數", 0.1, 1.0, 0.28, 0.05)
    m_fee = bc[4].number_input("最低手續費", 1, 20, 20, 1)

    pc = st.columns(4)
    v_sc = pc[0].slider("最低進場評分 (60=3級)", 40, 90, 60, 5)
    v_adx = pc[1].slider("最低 ADX 強度", 10, 35, 18, 2)
    v_vol = pc[2].slider("爆量倍數", 1.0, 3.0, 1.2, 0.1)
    v_max = pc[3].selectbox("單日最多次數", [1, 2, 3])

    ec = st.columns(5)
    v_be = ec[0].slider("啟動保本(%)", 0.5, 2.0, 1.0, 0.1)
    v_tp = ec[1].slider("固定停利(%)", 1.5, 5.0, 2.5, 0.2)
    atr_f = ec[2].checkbox("ATR 移動鎖利", True)
    vwap_f = ec[3].checkbox("破 VWAP 出場", False)
    macd_f = ec[4].checkbox("MACD 交叉出場", False)

    if st.button(f"🚀 執行 V9.5 【{bt_s}】回測", type="primary"):
        syms = [s.strip() for s in bt_str.split(",") if s.strip()]
        res = [run_backtest_single(s, bt_d.strftime("%Y-%m-%d"), bt_s, int(def_lots), float(us_usd), f_disc, int(m_fee), v_sc, float(v_adx), v_vol, v_be, v_tp, atr_f, vwap_f, macd_f, int(v_max)) for s in syms]
        rdf = pd.DataFrame(res)
        trig = rdf[rdf["交易次數"] > 0]
        win_c, loss_c, tot_t = len(trig[trig["淨損益金額"] > 0]), len(trig[trig["淨損益金額"] < 0]), len(trig)
        k = st.columns(4)
        k[0].metric("💰 總淨損益", f"{int(trig['淨損益金額'].sum()):+,} 元" if tot_t else "0 元")
        k[1].metric("📈 總獲利 / 📉 總虧損", f"+{int(trig[trig['淨損益金額']>0]['淨損益金額'].sum()):,} 元", f"{int(trig[trig['淨損益金額']<0]['淨損益金額'].sum()):,} 元")
        k[2].metric("🎯 勝率", f"{(win_c/tot_t*100):.1f}%" if tot_t else "0.0%", f"{win_c}勝/{loss_c}敗")
        k[3].metric("⚙️ 門檻", f"≥{v_sc}分 / ADX≥{v_adx}")
        rdf["實際損益金額"] = rdf["淨損益金額"].apply(lambda x: f"{x:+,} 元" if x != 0 else "0 元")
        st.dataframe(rdf[["代號", "市場", "方向", "1張所需資金", "交易張數", "進場強弱級數", "實際損益金額", "淨報酬率(%)", "狀態與出場原因", "進出場明細"]], use_container_width=True, hide_index=True)

else:
    st.subheader("🔥 證交所盤中熱門前 25 強掃描器")
    s_type = st.radio("排行榜切換", ["🔥 成交量前 25 強（爆量股）", "🚀 漲幅前 25 強（急漲股）"], horizontal=True)
    top25, is_live, f_time = get_top25_cached("volume" if "成交量" in s_type else "gainer")
    st.caption(f"🕒 同步時間：`{f_time}`")
    if not is_live: st.warning("⚠️ 目前無法連線證交所 OpenAPI，顯示參考清單。")
    top25["1張所需資金(元)"] = (top25["現價"] * 1000).round(0).astype(int)
    st.dataframe(top25, use_container_width=True, hide_index=True)
    if not top25.empty:
        c1, c2 = st.columns(2)
        pick = c1.selectbox("選擇單檔送往 K 線看盤", top25["代號"].tolist())
        if c1.button("📈 帶入 K 線看盤"):
            st.session_state["selected_symbol"] = pick
            st.success(f"已設定為 {pick}，請切換至左側「📈 多週期 K 線看盤」查看！")
        if c2.button("📊 全部送入 V9.5 回測"):
            st.session_state["bt_symbols_preset"] = ", ".join(top25["代號"].tolist())
            st.success("已匯入回測清單，請切換至左側「📊 V9.5 多空雙向當沖策略回測」執行！")
