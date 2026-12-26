import streamlit as st, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from quant_data import TW_TZ, get_now_tw_str, fetch_twse_top25_raw, fetch_prev_day_trading_top, fetch_swing_institutional_chips, fetch_history_raw
from quant_engine import compute_indicators, detect_zones, scan_realtime_swing_signals, run_backtest_single, run_weekly_100k_backtest

st.set_page_config(page_title="全球台美股 V12.1 量化系統", layout="wide")
st.markdown("<style>.stApp{background-color:#0b0e14;color:#e0e3eb;}div[data-testid='stMetricValue']{font-size:1.2rem;color:#26a69a;}.block-container{padding-top:1rem;}</style>", unsafe_allow_html=True)

@st.cache_data(ttl=15)
def c_top25(m): return fetch_twse_top25_raw(m)
@st.cache_data(ttl=60)
def c_prev_dt(): return fetch_prev_day_trading_top(25)
@st.cache_data(ttl=30)
def c_chips(): return fetch_swing_institutional_chips()
@st.cache_data(ttl=15)
def c_hist(s, tf, sd, ed, p): return fetch_history_raw(s, tf, sd, ed, p)

t1, t2 = st.columns([3.5, 1.0])
t1.caption(f"🕒 台灣時間：`{get_now_tw_str()}` ｜ V12.1 量化看盤與雙模式回測")
if t2.button("🔄 刷新數據", use_container_width=True): st.cache_data.clear(); st.rerun()

mode = st.sidebar.radio("功能頁面", ["📈 多週期 K 線看盤", "📊 策略C與每週10萬回測", "📡 波段主力籌碼與雷達", "🔥 熱門 25 強與昨日當沖"])
tdir = st.sidebar.radio("操作方向", ["📈 做多 (Long)", "📉 賣空 (Short)"])
with st.sidebar.expander("⚙️ 指標與資金參數", False):
    cstyle = st.radio("配色", ["台股（紅漲綠跌）", "美股（綠漲紅跌）"])
    min_lv = st.slider("最低星級", 1, 5, 1)
    k_type = st.selectbox("Kernel核函數", ["Laplace", "Gaussian", "Epanechnikov", "Logistic", "Cauchy"])
    k_bw, k_dev = st.slider("Kernel頻寬", 5, 30, 14), st.slider("標準差倍數", 1.0, 4.0, 2.0, 0.25)
    dlots, uusd = st.number_input("台股張數", 1, 50, 1), st.number_input("美股金額(USD)", 1000, 100000, 10000, 1000)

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
    df = compute_indicators(raw, mkt, tf, min_lvl=min_lv, k_type=k_type, k_bw=k_bw, k_dev=k_dev)
    pdf = df.tail(bars).reset_index(drop=True); lv = detect_zones(pdf, tdir); lat, prv = pdf.iloc[-1], pdf.iloc[-2]
    m = st.columns(5)
    m[0].metric(f"最新價({tk})", f"{lat['close']:.2f}", f"{lat['close']-prv['close']:+.2f}")
    m[1].metric("多/空評分", f"買{int(lat['BUY_LVL'])}級 / 空{int(lat['SELL_LVL'])}級", f"{lat['LONG_SCORE']} vs {lat['SHORT_SCORE']}分")
    m[2].metric("POC / VWAP", f"{lv['poc']} / {lat['VWAP']:.2f}")
    m[3].metric("建議進場", f"{lv['pred_entry']}")
    m[4].metric("停利 / 停損", f"{lv['pred_target']} / {lv['pred_stop']}")

    uc, dc = ("#ef5350", "#26a69a") if "台股" in cstyle else ("#26a69a", "#ef5350")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.64, 0.18, 0.18])
    fig.add_trace(go.Candlestick(x=pdf["date"], open=pdf["open"], high=pdf["high"], low=pdf["low"], close=pdf["close"], increasing_line_color=uc, decreasing_line_color=dc, name="K線"), row=1, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["KR_BULL"], line=dict(color="#54c294", width=2), name="KR多"), row=1, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["KR_BEAR"], line=dict(color="#eb3939", width=2), name="KR空"), row=1, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["VWAP"], line=dict(color="#ff9800", width=1.5), name="VWAP"), row=1, col=1)
    bp, sp = pdf[pdf["STAR_BUY"]], pdf[pdf["STAR_SELL"]]
    fig.add_trace(go.Scatter(x=bp["date"], y=bp["low"]*0.993, mode="markers+text", marker=dict(symbol="star", size=12, color="#ffd740"), text=[f"買{int(v)}" for v in bp["BUY_LVL"]], textposition="bottom center", name="買訊"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sp["date"], y=sp["high"]*1.007, mode="markers+text", marker=dict(symbol="star", size=12, color="#b0bec5"), text=[f"空{int(v)}" for v in sp["SELL_LVL"]], textposition="top center", name="空訊"), row=1, col=1)
    fig.add_trace(go.Bar(x=pdf["date"], y=pdf["vol_display"], marker_color=[uc if c >= o else dc for c, o in zip(pdf["close"], pdf["open"])], name="量"), row=2, col=1)
    fig.add_trace(go.Bar(x=pdf["date"], y=pdf["MACD_HIST"], marker_color=[uc if h >= 0 else dc for h in pdf["MACD_HIST"]], name="MACD"), row=3, col=1)
    fig.update_layout(height=720, template="plotly_dark", xaxis_rangeslider_visible=False, hovermode="x unified", margin=dict(l=10, r=10, t=20, b=10))
    fig.update_xaxes(type="category", nticks=10)
    st.plotly_chart(fig, use_container_width=True)

elif mode == "📊 策略C與每週10萬回測":
    bt_tab = st.radio("回測模式", ["💰 每週10萬資金池（每日當沖 / 隔日沖）", "🎯 單日 5分K 策略C精準回測"], horizontal=True)
    def_bt = st.session_state.get("bt_symbols_preset", "2330, 2317, 2454, 2382, 3231, 2603, 0050, 00631L, 00919")
    td = datetime.now(TW_TZ).date()
    if "每週10萬" in bt_tab:
        wc = st.columns([1, 1, 1, 2, 1])
        wsd, wed = wc[0].date_input("起始日", td - timedelta(days=30), max_value=td), wc[1].date_input("結束日", td, max_value=td)
        wmode, wsyms, wcap = wc[2].selectbox("交易方式", ["當沖", "隔日沖"]), wc[3].text_input("個股/ETF池", def_bt), wc[4].number_input("每週本金", 50000, 1000000, 100000, 10000)
        wc2 = st.columns(3)
        wsc, wdisc, wmfee = wc2[0].slider("最低評分", 50, 85, 60, 2), wc2[1].number_input("折數", 0.1, 1.0, 0.28, 0.05), wc2[2].number_input("低消", 1, 20, 20)
        if st.button(f"🚀 執行【每週 {wcap:,} 元｜{wmode}】模擬", type="primary"):
            wdf = run_weekly_100k_backtest([s.strip() for s in wsyms.split(",") if s.strip()], wsd.strftime("%Y-%m-%d"), (wed + timedelta(days=1)).strftime("%Y-%m-%d"), wmode, wcap, wdisc, int(wmfee), wsc)
            if not wdf.empty:
                tot_pnl, win_n = int(wdf["淨損益"].sum()), len(wdf[wdf["淨損益"] > 0])
                k = st.columns(4)
                k[0].metric("💰 累計淨損益", f"{tot_pnl:+,} 元"); k[1].metric("📊 總交易筆數", f"{len(wdf)} 筆")
                k[2].metric("🎯 勝率", f"{(win_n/len(wdf)*100):.1f}%", f"{win_n}勝/{len(wdf)-win_n}敗"); k[3].metric("🔄 資金控管", f"每週重置 {wcap:,}")
                st.dataframe(wdf, use_container_width=True, hide_index=True)
            else: st.info("無符合條件交易，請調低最低評分。")
    else:
        bc = st.columns([1.0, 1.1, 1.3, 1.6, 0.8])
        btd, bts, stm, btstr, disc = bc[0].date_input("回測日", td - timedelta(days=1), max_value=td), bc[1].selectbox("方向", ["📈 做多 (Long)", "📉 賣空 (Short)"]), bc[2].selectbox("策略C", ["🎯 順勢回踩 VWAP/EMA20", "🚀 強勢動能突破"]), bc[3].text_input("股票清單", def_bt), bc[4].number_input("折數", 0.1, 1.0, 0.28, 0.05)
        pc = st.columns(5)
        vsc, vadx, vbe, vtp, vmax = pc[0].slider("最低評分", 50, 90, 66, 2), pc[1].slider("最低ADX", 15, 35, 22, 1), pc[2].slider("保本(%)", 0.5, 2.0, 0.8, 0.1), pc[3].slider("停利(%)", 2.5, 8.0, 4.5, 0.5), pc[4].selectbox("單日次數", [1, 2])
        if st.button("🚀 執行策略C回測", type="primary"):
            rdf = pd.DataFrame([run_backtest_single(s.strip(), btd.strftime("%Y-%m-%d"), bts, stm, int(dlots), float(uusd), disc, 20, vsc, float(vadx), vbe, vtp, True, True, True, int(vmax)) for s in btstr.split(",") if s.strip()])
            trig = rdf[rdf["交易次數"] > 0]
            st.metric("💰 總淨損益", f"{int(trig['淨損益金額'].sum()):+,} 元" if len(trig) else "0 元")
            rdf["淨損益"] = rdf["淨損益金額"].apply(lambda x: f"{x:+,}" if x != 0 else "0")
            st.dataframe(rdf[["代號", "市場", "方向", "級數", "淨損益", "報酬(%)", "出場原因", "進出明細"]], use_container_width=True, hide_index=True)

elif mode == "📡 波段主力籌碼與雷達":
    bc, sc, cstat = c_chips(); st.caption(f"📊 `{cstat}`")
    cl, cr = st.columns(2)
    cl.markdown("#### 🟡 主力買進"); cl.dataframe(bc, use_container_width=True, hide_index=True)
    cr.markdown("#### ⚪ 主力賣空"); cr.dataframe(sc, use_container_width=True, hide_index=True)
    rc = st.columns([2.5, 1.0, 1.0])
    rsyms, rtf, rlv = rc[0].text_input("監控清單", "2330, 2317, 2454, 2382, 3231, 2603, NVDA, TSLA"), rc[1].selectbox("週期", ["15m", "60m", "5m"]), rc[2].slider("最低級數", 1, 5, 3)
    if st.button("📡 掃描訊號", type="primary"):
        st.dataframe(scan_realtime_swing_signals([s.strip() for s in rsyms.split(",") if s.strip()], rtf, rlv), use_container_width=True, hide_index=True)

else:
    st_type = st.radio("排行榜", ["⚡ 前一交易日當沖最多(含損益與主力進出)", "🔥 盤中成交量前 25 強", "🚀 盤中漲幅前 25 強"], horizontal=True)
    if "前一交易日" in st_type:
        dt_df, dt_stat = c_prev_dt(); st.caption(f"📊 `{dt_stat}`")
        if not dt_df.empty:
            st.dataframe(dt_df, use_container_width=True, hide_index=True)
            c1, c2 = st.columns(2)
            pk = c1.selectbox("送往看盤", dt_df["代號"].tolist())
            if c1.button("📈 帶入 K 線"): st.session_state["selected_symbol"] = pk; st.success(f"已帶入 {pk}")
            if c2.button("📊 全部送入回測"): st.session_state["bt_symbols_preset"] = ", ".join(dt_df["代號"].tolist()); st.success("已匯入回測清單！")
        else: st.warning(dt_stat)
    else:
        t25, live, ft = c_top25("volume" if "成交量" in st_type else "gainer")
        st.caption(f"🕒 `{ft}`"); st.dataframe(t25, use_container_width=True, hide_index=True)
        if not t25.empty and st.button("📊 全部送入回測"):
            st.session_state["bt_symbols_preset"] = ", ".join(t25["代號"].tolist()); st.success("已匯入回測清單！")
