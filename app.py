import streamlit as st, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from quant_data import TW_TZ, get_now_tw_str, fetch_twse_top25_raw, fetch_prev_day_trading_top, fetch_swing_institutional_chips, fetch_history_raw
from quant_engine import compute_indicators, compute_luxalgo_msb_ob, detect_zones, scan_realtime_swing_signals, run_weekly_ai_auto_backtest

st.set_page_config(page_title="全球台美股 V12.5 LuxAlgo量化系統", layout="wide")
st.markdown("<style>.stApp{background-color:#0b0e14;color:#e0e3eb;}div[data-testid='stMetricValue']{font-size:1.15rem;color:#26a69a;}.block-container{padding-top:1rem;}</style>", unsafe_allow_html=True)

@st.cache_data(ttl=15)
def c_top25(m): return fetch_twse_top25_raw(m)
@st.cache_data(ttl=60)
def c_prev_dt(): return fetch_prev_day_trading_top(25)
@st.cache_data(ttl=30)
def c_chips(): return fetch_swing_institutional_chips()
@st.cache_data(ttl=15)
def c_hist(s, tf, sd, ed, p): return fetch_history_raw(s, tf, sd, ed, p)

t1, t2 = st.columns([3.5, 1.0])
t1.caption(f"🕒 台灣時間：`{get_now_tw_str()}` ｜ V12.5（LuxAlgo MSB訂單塊 ＋ 全市場AI每週10萬回測）")
if t2.button("🔄 強制刷新數據", use_container_width=True): st.cache_data.clear(); st.rerun()

mode = st.sidebar.radio("功能頁面", ["📈 多週期 K 線看盤", "💰 全市場AI每週10萬回測", "📡 全市場主力籌碼與雷達", "🔥 熱門 25 強與昨日當沖"])
tdir = st.sidebar.radio("🧭 操作方向", ["📈 做多 (Long)", "📉 賣空 (Short)"])

with st.sidebar.expander("📊 K線指標與顯示開關", True):
    cstyle = st.radio("K線配色", ["台股（紅漲綠跌）", "美股（綠漲紅跌）"])
    s_ob = st.checkbox("🧱 LuxAlgo MSB & 訂單塊 (OB)", True)
    s_kr = st.checkbox("Multi Kernel 核迴歸主線", True)
    s_ema = st.checkbox("EMA 20 / 50 / 200", True)
    s_st = st.checkbox("Supertrend (10, 3)", True)
    s_vwap = st.checkbox("VWAP 機構成本線", True)
    s_poc = st.checkbox("VPVR 籌碼密集區 (POC)", True)
    s_bb = st.checkbox("布林通道 (20, 2)", False)
    s_macd_x = st.checkbox("🏹 MACD 金叉/死叉箭頭", True)
    s_star = st.checkbox("⭐ 1~5 級強弱星標", True)

with st.sidebar.expander("🎛️ LuxAlgo 與指標詳細參數", True):
    piv_len = st.slider("MSB Pivot 轉折週期", 3, 15, 7)
    msb_z = st.slider("MSB 動能 Z-Score 門檻", 0.1, 2.0, 0.5, 0.1)
    max_obs = st.slider("最大顯示訂單塊數量", 2, 15, 6)
    min_lv = st.slider("最低星級門檻", 1, 5, 1)
    k_type = st.selectbox("Kernel 核函數", ["Laplace", "Gaussian", "Epanechnikov", "Logistic", "Cauchy"])
    k_bw, k_dev = st.slider("Kernel 頻寬", 5, 30, 14), st.slider("標準差倍數", 1.0, 4.0, 2.0, 0.25)
    st_p, st_m = st.number_input("ST 週期", 5, 30, 10), st.slider("ST 乘數", 1.5, 5.0, 3.0, 0.5)
    vm, rs, rb, bbs, rr = st.slider("爆量倍數", 1.0, 3.0, 1.3, 0.1), st.slider("RSI 超買", 70, 90, 80, 5), st.slider("RSI 超賣", 10, 35, 25, 5), st.slider("布林倍數", 1.5, 3.0, 2.0, 0.5), st.slider("風險報酬比", 1.5, 4.0, 2.5, 0.5)

if mode == "📈 多週期 K 線看盤":
    isl = "做多" in tdir
    st.session_state.setdefault("selected_symbol", "2330")
    c = st.columns([1.2, 1.2, 1.2, 1.0])
    sym = c[0].text_input("🔎 股票代號", key="selected_symbol").strip()
    tfm = {"5分K": "5m", "1分K": "1m", "3分K": "3m", "15分K": "15m", "60分K": "60m", "日K": "1d"}
    tfl = c[1].selectbox("⏱️ 週期", list(tfm.keys())); tf = tfm[tfl]
    rngm = {"近5日": "5d", "近1日": "1d", "近1月": "1mo", "近3月": "3mo", "近1年": "1y"}
    pp = rngm[c[2].selectbox("🗓️ 範圍", list(rngm.keys()))]
    bars = c[3].selectbox("📊 根數", [80, 120, 200], index=1)
    if tf == "1d" and pp in ["1d", "5d"]: pp = "3mo"
    elif tf in ["1m", "3m"] and pp in ["1mo", "3mo", "1y"]: pp = "5d"

    raw, mkt, tk = c_hist(sym, tf, None, None, pp)
    if len(raw) < 2: st.error(f"查無 `{sym}` 資料。"); st.stop()
    df = compute_indicators(raw, mkt, tf, vm, rs, rb, bbs, min_lv, int(st_p), float(st_m), k_type, k_bw, k_dev, piv_len, msb_z)
    pdf = df.tail(bars).reset_index(drop=True)
    pdf, obs, ob_eff = compute_luxalgo_msb_ob(pdf, piv_len, msb_z, max_obs)
    lv = detect_zones(pdf, tdir, rr); lat, prv = pdf.iloc[-1], pdf.iloc[-2]
    
    m = st.columns(6)
    m[0].metric(f"最新價({tk})", f"{lat['close']:.2f}", f"{lat['close']-prv['close']:+.2f}")
    m[1].metric("多/空評分", f"買{int(lat['BUY_LVL'])}級 / 空{int(lat['SELL_LVL'])}級", f"{lat['LONG_SCORE']} vs {lat['SHORT_SCORE']}分")
    m[2].metric("OB 測試勝率", f"{ob_eff}%", f"活躍OB: {sum(1 for o in obs if not o['mit'])}個")
    m[3].metric("POC / VWAP", f"{lv['poc']} / {lat['VWAP']:.2f}")
    m[4].metric("建議進場", f"{lv['pred_entry']}")
    m[5].metric("停利 / 停損", f"{lv['pred_target']} / {lv['pred_stop']}")

    uc, dc = ("#ef5350", "#26a69a") if "台股" in cstyle else ("#26a69a", "#ef5350")
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=[0.56, 0.14, 0.15, 0.15])
    fig.add_trace(go.Candlestick(x=pdf["date"], open=pdf["open"], high=pdf["high"], low=pdf["low"], close=pdf["close"], increasing_line_color=uc, decreasing_line_color=dc, name="K線"), row=1, col=1)
    if s_ob:
        for ob in obs:
            col = "rgba(128,128,128,0.12)" if ob["mit"] else ("rgba(8,153,129,0.22)" if ob["bull"] else "rgba(242,54,69,0.22)")
            bcol = "gray" if ob["mit"] else ("#1de9b6" if (ob["bull"] and ob["hpz"]) else ("#089981" if ob["bull"] else "#f23645"))
            fig.add_shape(type="rect", x0=pdf["date"].iloc[ob["x0"]], x1=pdf["date"].iloc[min(ob["x1"], len(pdf)-1)], y0=ob["bot"], y1=ob["top"], fillcolor=col, line=dict(color=bcol, width=1, dash="dot"), row=1, col=1)
        mb, ms = pdf[pdf["MSB_BULL"]], pdf[pdf["MSB_BEAR"]]
        fig.add_trace(go.Scatter(x=mb["date"], y=mb["high"]*1.003, mode="text", text=["MSB▲"]*len(mb), textfont=dict(color="#089981", size=10), name="MSB多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=ms["date"], y=ms["low"]*0.997, mode="text", text=["MSB▼"]*len(ms), textfont=dict(color="#f23645", size=10), name="MSB空"), row=1, col=1)
    if s_kr:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["KR_BULL"], line=dict(color="#54c294", width=2), name="KR多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["KR_BEAR"], line=dict(color="#eb3939", width=2), name="KR空"), row=1, col=1)
    if s_ema:
        for e, cc in [("EMA20", "#ffd54f"), ("EMA50", "#29b6f6"), ("EMA200", "#e040fb")]: fig.add_trace(go.Scatter(x=pdf["date"], y=pdf[e], line=dict(color=cc, width=1.1), name=e), row=1, col=1)
    if s_st:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["ST_UP"], line=dict(color="#00e676", width=1.4), name="ST多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["ST_DN"], line=dict(color="#ff5252", width=1.4), name="ST空"), row=1, col=1)
    if s_vwap: fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["VWAP"], line=dict(color="#ff9800", width=1.6), name="VWAP"), row=1, col=1)
    if s_poc: fig.add_hline(y=lv["poc"], line_dash="dashdot", line_color="#4dd0e1", annotation_text=f"POC {lv['poc']}", row=1, col=1)
    if s_bb:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["BB_UPPER"], line=dict(color="rgba(186,104,200,0.5)", width=1, dash="dot"), name="BB上"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["BB_LOWER"], line=dict(color="rgba(186,104,200,0.5)", width=1, dash="dot"), name="BB下"), row=1, col=1)
    if s_macd_x:
        mg, md = pdf[pdf["MACD_GOLD"]], pdf[pdf["MACD_DEAD"]]
        fig.add_trace(go.Scatter(x=mg["date"], y=mg["low"]*0.997, mode="markers", marker=dict(symbol="triangle-up", size=10, color="#00e676"), name="MACD金叉"), row=1, col=1)
        fig.add_trace(go.Scatter(x=md["date"], y=md["high"]*1.003, mode="markers", marker=dict(symbol="triangle-down", size=10, color="#ff5252"), name="MACD死叉"), row=1, col=1)
    if s_star:
        bp, sp = pdf[pdf["STAR_BUY"]], pdf[pdf["STAR_SELL"]]
        fig.add_trace(go.Scatter(x=bp["date"], y=bp["low"]*0.992, mode="markers+text", marker=dict(symbol="star", size=12, color="#ffd740"), text=[f"買{int(v)}" for v in bp["BUY_LVL"]], textposition="bottom center", name="買訊"), row=1, col=1)
        fig.add_trace(go.Scatter(x=sp["date"], y=sp["high"]*1.008, mode="markers+text", marker=dict(symbol="star", size=12, color="#b0bec5"), text=[f"空{int(v)}" for v in sp["SELL_LVL"]], textposition="top center", name="空訊"), row=1, col=1)
    fig.add_trace(go.Bar(x=pdf["date"], y=pdf["vol_display"], marker_color=[uc if c >= o else dc for c, o in zip(pdf["close"], pdf["open"])], name="量"), row=2, col=1)
    fig.add_trace(go.Bar(x=pdf["date"], y=pdf["MACD_HIST"], marker_color=[uc if h >= 0 else dc for h in pdf["MACD_HIST"]], name="MACD"), row=3, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["RSI"], line=dict(color="#ffa726", width=1.4), name="RSI"), row=4, col=1)
    fig.update_yaxes(range=[0, 100], row=4, col=1); fig.update_layout(height=800, template="plotly_dark", xaxis_rangeslider_visible=False, hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10)); fig.update_xaxes(type="category", nticks=10)
    st.plotly_chart(fig, use_container_width=True)

elif mode == "💰 全市場AI每週10萬回測":
    st.subheader("💰 全市場個股 & ETF：AI 自動海選每週 10 萬資金池模擬")
    st.caption("🤖 AI 自動從全市場篩選單張符合 10 萬元預算且成交活絡的個股與 ETF，每日自動評分進出場（每週一自動重置 10 萬本金）。")
    wc = st.columns([1.1, 1.1, 1.1, 1.1, 1.0])
    td = datetime.now(TW_TZ).date()
    wsd = wc[0].date_input("起始日", td - timedelta(days=30), max_value=td)
    wed = wc[1].date_input("結束日", td, max_value=td)
    wmode = wc[2].selectbox("交易模式", ["當沖", "隔日沖"])
    wcap = wc[3].number_input("每週初始資金(元)", 50000, 1000000, 100000, 10000)
    wsc = wc[4].slider("AI 進場最低評分", 50, 85, 60, 2)
    if st.button(f"🚀 啟動全市場 AI【每週 {wcap:,} 元｜{wmode}】自動回測", type="primary"):
        with st.spinner("AI 正在掃描全市場符合 10 萬元門檻之個股與 ETF 並進行歷史模擬..."):
            wdf = run_weekly_ai_auto_backtest(wsd.strftime("%Y-%m-%d"), (wed + timedelta(days=1)).strftime("%Y-%m-%d"), wmode, wcap, 0.28, 20, wsc)
        if not wdf.empty:
            tot_pnl, win_n = int(wdf["淨損益"].sum()), len(wdf[wdf["淨損益"] > 0])
            k = st.columns(4)
            k[0].metric("💰 累計淨損益", f"{tot_pnl:+,} 元"); k[1].metric("📊 AI 交易筆數", f"{len(wdf)} 筆")
            k[2].metric("🎯 模擬勝率", f"{(win_n/len(wdf)*100):.1f}%", f"{win_n}勝 / {len(wdf)-win_n}敗"); k[3].metric("🔄 資金控管", f"每週重置 {wcap:,}")
            st.dataframe(wdf, use_container_width=True, hide_index=True)
        else: st.info("該區間無符合條件標的，建議調低 AI 進場最低評分。")

elif mode == "📡 全市場主力籌碼與雷達":
    st.subheader("📡 全市場三大法人籌碼 ＋ 自動多空訊號雷達")
    bc, sc, cstat = c_chips(); st.caption(f"📊 `{cstat}` ｜ 無需手動輸入清單，直接對全市場法人重倉股掃描")
    cl, cr = st.columns(2)
    cl.markdown("#### 🟡 全市場主力買超前 20 強"); cl.dataframe(bc, use_container_width=True, hide_index=True)
    cr.markdown("#### ⚪ 全市場主力賣超前 20 強"); cr.dataframe(sc, use_container_width=True, hide_index=True)
    rc = st.columns([1.2, 1.2, 2.0])
    rtf, rlv = rc[0].selectbox("掃描週期", ["15m", "60m", "5m"]), rc[1].slider("最低強弱級數", 1, 5, 3)
    if rc[2].button("📡 立即掃描全市場主力重倉股訊號", type="primary"):
        all_syms = list(dict.fromkeys((bc["代號"].tolist() if not bc.empty else []) + (sc["代號"].tolist() if not sc.empty else [])))
        with st.spinner(f"正在掃描全市場 {len(all_syms)} 檔主力重倉標的..."):
            rdf = scan_realtime_swing_signals(all_syms[:25], rtf, rlv)
        st.dataframe(rdf, use_container_width=True, hide_index=True) if not rdf.empty else st.info("目前無達標標的。")

else:
    st.subheader("🔥 證交所盤中熱門 25 強 ＆ 前一交易日當沖排行")
    st_type = st.radio("排行榜", ["⚡ 前一交易日當沖最多(含損益與主力進出)", "🔥 盤中成交量前 25 強", "🚀 盤中漲幅前 25 強"], horizontal=True)
    if "前一交易日" in st_type:
        dt_df, dt_stat = c_prev_dt(); st.caption(f"📊 `{dt_stat}`")
        if not dt_df.empty:
            st.dataframe(dt_df, use_container_width=True, hide_index=True)
            pk = st.selectbox("點選帶入 K 線看盤（查看 LuxAlgo 訂單塊與結構突破）", dt_df["代號"].tolist())
            if st.button("📈 帶入 K 線看盤"): st.session_state["selected_symbol"] = pk; st.success(f"已設定為 {pk}，請切換至 K 線看盤！")
        else: st.warning(dt_stat)
    else:
        t25, live, ft = c_top25("volume" if "成交量" in st_type else "gainer")
        st.caption(f"🕒 `{ft}`"); st.dataframe(t25, use_container_width=True, hide_index=True)
