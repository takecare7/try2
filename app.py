import streamlit as st, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta, date
from quant_engine import TW_TZ, get_now_tw_str, fetch_twse_top25_raw, fetch_swing_institutional_chips, fetch_financial_news, analyze_news_sentiment, fetch_history_raw, compute_indicators, detect_zones, scan_realtime_swing_signals, run_backtest_single

st.set_page_config(page_title="全球台美股 V11.2 量化系統", layout="wide")
st.markdown("<style>.stApp{background-color:#0b0e14;color:#e0e3eb;}div[data-testid='stMetricValue']{font-size:1.2rem;color:#26a69a;}.block-container{padding-top:1.1rem;}.score-banner{background:linear-gradient(90deg,#161b26,#1e2536);border:1px solid #2e374d;border-radius:8px;padding:10px 16px;margin-bottom:10px;}</style>", unsafe_allow_html=True)

@st.cache_data(ttl=15)
def c_top25(m): return fetch_twse_top25_raw(m)
@st.cache_data(ttl=30)
def c_chips(): return fetch_swing_institutional_chips()
@st.cache_data(ttl=60)
def c_news(): return fetch_financial_news()
@st.cache_data(ttl=15)
def c_hist(s, tf, sd, ed, p): return fetch_history_raw(s, tf, sd, ed, p)

LVL = {1: "1級(觀察)", 2: "2級(轉強弱)", 3: "3級(共振建議)", 4: "4級(強勢建議)", 5: "5級(最強烈建議🔥)"}
t1, t2 = st.columns([3.2, 1.0])
t1.caption(f"🕒 台灣時間：`{get_now_tw_str()}` ｜ V11.2（已修復籌碼編碼、自動財經新聞與回測欄寬）")
if t2.button("🔄 強制刷新數據", use_container_width=True): st.cache_data.clear(); st.rerun()

st.sidebar.title("🌐 V11.2 控制中心")
mode = st.sidebar.radio("功能頁面", ["📈 多週期 K 線看盤（1~5級）", "📰 國際財經新聞與股市影響(%)", "📊 V11.2 策略C雙模式回測", "📡 波段主力籌碼與雷達", "🔥 熱門 25 強掃描器"])
tdir = st.sidebar.radio("🧭 操作方向", ["📈 做多 (Long)", "📉 賣空 (Short)"])

with st.sidebar.expander("⭐ 1~5級強弱與圖表開關", True):
    cstyle = st.radio("K線配色", ["台股（紅漲綠跌）", "美股（綠漲紅跌）"])
    s_star = st.checkbox("⭐ 顯示 1~5 級強弱標記", True)
    min_lv = st.slider("最低顯示等級 (1=顯示1~5級)", 1, 5, 1, 1)
    s_zone = st.checkbox("顯示壓力/支撐色帶", True)
    s_pred = st.checkbox("顯示進/出場預測線", True)

with st.sidebar.expander("📊 TradingView 指標選單", True):
    s_ema = st.checkbox("EMA 20 / 50 / 200", True)
    s_st = st.checkbox("Supertrend (10, 3)", True)
    s_poc = st.checkbox("VPVR 籌碼密集區 (POC)", True)
    s_vwap = st.checkbox("VWAP 機構成本線", True)
    s_ma = st.checkbox("傳統 MA 5 / 10 / 20", False)
    s_bb = st.checkbox("布林通道 (20, 2)", False)

with st.sidebar.expander("🎛️ 參數與部位", False):
    st_p, st_m = st.number_input("ST週期", 5, 30, 10), st.slider("ST乘數", 1.5, 5.0, 3.0, 0.5)
    vm, rs, rb, bbs, rr = st.slider("爆量倍數", 1.0, 3.0, 1.3, 0.1), st.slider("RSI超買", 70, 90, 80, 5), st.slider("RSI超賣", 10, 35, 25, 5), st.slider("布林倍數", 1.5, 3.0, 2.0, 0.5), st.slider("風險報酬比", 1.5, 4.0, 2.5, 0.5)
    dlots, uusd = st.number_input("台股模擬張數", 1, 50, 1), st.number_input("美股金額(USD)", 1000, 100000, 10000, 1000)

if mode == "📈 多週期 K 線看盤（1~5級）":
    isl = "做多" in tdir
    if "selected_symbol" not in st.session_state: st.session_state["selected_symbol"] = "2330"
    c = st.columns([1.2, 1.3, 1.3, 1.2])
    sym = c[0].text_input("🔎 股票代號", key="selected_symbol").strip()
    tfm = {"5分K": "5m", "1分K": "1m", "3分K": "3m", "15分K": "15m", "30分K": "30m", "60分K": "60m", "日K": "1d"}
    tfl = c[1].selectbox("⏱️ 週期", list(tfm.keys())); tf = tfm[tfl]
    rngm = {"近5日": "5d", "近1日": "1d", "近2日": "2d", "近1月": "1mo", "近3月": "3mo", "近1年": "1y", "📅自訂": "custom"}
    rng = rngm[c[2].selectbox("🗓️ 時間段", list(rngm.keys()))]
    bars = c[3].selectbox("📊 根數", [80, 120, 200, 300], index=2)
    ss, es, pp = None, None, rng
    if rng == "custom":
        dc = st.columns([1, 1, 2]); td = datetime.now(TW_TZ).date()
        sd = dc[0].date_input("開始", td - timedelta(days=5 if tf != "1d" else 90), max_value=td)
        ed = dc[1].date_input("結束", td, min_value=sd, max_value=td)
        ss, es = sd.strftime("%Y-%m-%d"), (ed + timedelta(days=1)).strftime("%Y-%m-%d")
    elif tf == "1d" and rng in ["1d", "2d", "5d"]: pp = "3mo"
    elif tf in ["1m", "3m"] and rng in ["1mo", "3mo", "1y"]: pp = "5d"
    elif tf in ["5m", "15m", "30m"] and rng in ["3mo", "1y"]: pp = "1mo"

    raw, mkt, tk = c_hist(sym, tf, ss, es, pp)
    if len(raw) < 2: st.error(f"查無 `{sym}` 資料。"); st.stop()
    df = compute_indicators(raw, mkt, tf, vm, rs, rb, bbs, min_lv, int(st_p), float(st_m))
    pdf = df.tail(bars).reset_index(drop=True)
    lv = detect_zones(pdf, tdir, rr)
    lat, prv = pdf.iloc[-1], pdf.iloc[-2]
    sc, clv = int(lat["LONG_SCORE" if isl else "SHORT_SCORE"]), int(lat["BUY_LVL" if isl else "SELL_LVL"])
    scol = "#ffd740" if (clv >= 4 and isl) else ("#ff9800" if clv >= 3 else "#90caf9")
    st.markdown(f"<div class='score-banner'><b>🤖 {'買進' if isl else '賣空'}強弱：<span style='color:{scol};font-size:1.3rem;'>{LVL[clv]}</span>（{sc}/100分）</b> ｜ 時間：{lat['date']}<br><small style='color:#9aa5b1;'>ST：{'多頭' if lat['ST_DIR']==1 else '空頭'} ｜ POC：{lv['poc']} ｜ VWAP：{'站上' if lat['close']>lat['VWAP'] else '跌破'} ｜ ADX：{lat['ADX']:.1f} ｜ RSI：{lat['RSI']:.1f}</small></div>", unsafe_allow_html=True)

    m = st.columns(6)
    m[0].metric(f"最新價({tk})", f"{lat['close']:.2f}", f"{lat['close']-prv['close']:+.2f}")
    m[1].metric("買/空級數", f"買{int(lat['BUY_LVL'])}級 / 空{int(lat['SELL_LVL'])}級", f"{lat['LONG_SCORE']} vs {lat['SHORT_SCORE']}分")
    m[2].metric("POC密集價", f"{lv['poc']}", f"VWAP {lat['VWAP']:.2f}")
    m[3].metric("🟡買入價" if isl else "⚪放空價", f"{lv['pred_entry']}")
    m[4].metric("🎯停利價", f"{lv['pred_target']}")
    m[5].metric("🛡️停損價", f"{lv['pred_stop']}")

    uc, dc = ("#ef5350", "#26a69a") if "台股" in cstyle else ("#26a69a", "#ef5350")
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=[0.54, 0.14, 0.16, 0.16], subplot_titles=(f"{tk} 【{tfl}】 ({min_lv}~5級)", "成交量", "MACD", "RSI"))
    fig.add_trace(go.Candlestick(x=pdf["date"], open=pdf["open"], high=pdf["high"], low=pdf["low"], close=pdf["close"], increasing_line_color=uc, decreasing_line_color=dc, name="K線"), row=1, col=1)
    if s_ema:
        for e, cc in [("EMA20", "#ffd54f"), ("EMA50", "#29b6f6"), ("EMA200", "#e040fb")]: fig.add_trace(go.Scatter(x=pdf["date"], y=pdf[e], line=dict(color=cc, width=1.3), name=e), row=1, col=1)
    if s_st:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["ST_UP"], line=dict(color="#00e676", width=1.8), name="ST多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["ST_DN"], line=dict(color="#ff5252", width=1.8), name="ST空"), row=1, col=1)
    if s_poc: fig.add_hline(y=lv["poc"], line_dash="dashdot", line_color="#4dd0e1", annotation_text=f"POC {lv['poc']}", row=1, col=1)
    if s_vwap: fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["VWAP"], line=dict(color="#ff9800", width=2), name="VWAP"), row=1, col=1)
    if s_ma:
        for ma, cc in [("MA5", "#fff59d"), ("MA10", "#81d4fa"), ("MA20", "#4fc3f7")]: fig.add_trace(go.Scatter(x=pdf["date"], y=pdf[ma], line=dict(color=cc, width=1, dash="dot"), name=ma), row=1, col=1)
    if s_bb:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["BB_UPPER"], line=dict(color="rgba(186,104,200,0.6)", width=1, dash="dot"), name="布林上"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["BB_LOWER"], line=dict(color="rgba(186,104,200,0.6)", width=1, dash="dot"), fill="tonexty", fillcolor="rgba(186,104,200,0.06)", name="布林下"), row=1, col=1)
    if s_star:
        bp, sp = pdf[pdf["STAR_BUY"]], pdf[pdf["STAR_SELL"]]
        fig.add_trace(go.Scatter(x=bp["date"], y=bp["low"]*0.994, mode="markers+text", marker=dict(symbol="star", size=14, color="#ffd740"), text=[f"買{int(v)}" for v in bp["BUY_LVL"]], textposition="bottom center", textfont=dict(color="#ffd740", size=11), name="🟡買"), row=1, col=1)
        fig.add_trace(go.Scatter(x=sp["date"], y=sp["high"]*1.006, mode="markers+text", marker=dict(symbol="star", size=14, color="#b0bec5"), text=[f"空{int(v)}" for v in sp["SELL_LVL"]], textposition="top center", textfont=dict(color="#cfd8dc", size=11), name="⚪空"), row=1, col=1)
    if s_zone:
        fig.add_hrect(y0=lv["res_bottom"], y1=lv["res_top"], fillcolor="rgba(239,83,80,0.14)", line_width=0, annotation_text="壓力", row=1, col=1)
        fig.add_hrect(y0=lv["sup_bottom"], y1=lv["sup_top"], fillcolor="rgba(38,166,154,0.14)", line_width=0, annotation_text="支撐", row=1, col=1)
    if s_pred:
        fig.add_hline(y=lv["pred_target"], line_dash="dash", line_color="#00e676", annotation_text=f"停利 {lv['pred_target']}", row=1, col=1)
        fig.add_hline(y=lv["pred_entry"], line_dash="dot", line_color="#ffd740", annotation_text=f"進場 {lv['pred_entry']}", row=1, col=1)
        fig.add_hline(y=lv["pred_stop"], line_dash="dash", line_color="#ff5252", annotation_text=f"停損 {lv['pred_stop']}", row=1, col=1)
    fig.add_trace(go.Bar(x=pdf["date"], y=pdf["vol_display"], marker_color=[uc if c >= o else dc for c, o in zip(pdf["close"], pdf["open"])], name="量"), row=2, col=1)
    fig.add_trace(go.Bar(x=pdf["date"], y=pdf["MACD_HIST"], marker_color=[uc if h >= 0 else dc for h in pdf["MACD_HIST"]], name="MACD"), row=3, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["MACD_DIF"], line=dict(color="#ffd54f", width=1.2), name="DIF"), row=3, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["MACD_DEA"], line=dict(color="#4fc3f7", width=1.2), name="DEA"), row=3, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["RSI"], line=dict(color="#ffa726", width=1.5), name="RSI"), row=4, col=1)
    fig.update_yaxes(range=[0, 100], row=4, col=1)
    fig.update_layout(height=840, template="plotly_dark", xaxis_rangeslider_visible=False, hovermode="x unified", margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.02))
    fig.update_xaxes(type="category", nticks=10)
    st.plotly_chart(fig, use_container_width=True)

elif mode == "📰 國際財經新聞與股市影響(%)":
    st.subheader("📰 即時自動蒐集：國際與台美股財經新聞（AI 多空影響力 % 數評估）")
    if st.button("🔄 立即重新抓取最新財經頭條"): st.cache_data.clear(); st.rerun()
    ndf = c_news()
    if not ndf.empty:
        avg = int(round(ndf["影響分數"].mean()))
        k = st.columns(4)
        k[0].metric("📊 整體消息情緒", f"{avg:+d}%", "偏多有利" if avg > 0 else ("偏空承壓" if avg < 0 else "多空平衡"))
        k[1].metric("🟢 利多新聞", f"{len(ndf[ndf['影響分數']>0])} 則")
        k[2].metric("🔴 利空新聞", f"{len(ndf[ndf['影響分數']<0])} 則")
        k[3].metric("📰 總頭條數", f"{len(ndf)} 則")
        st.dataframe(ndf[["分類", "好壞影響(%)", "新聞標題", "市場解讀", "時間"]], use_container_width=True, hide_index=True)
    else: st.warning("⚠️ 目前無法自動連線新聞源，請稍後重試或使用下方手動分析。")
    st.markdown("---")
    cn = st.text_area("🔍 貼上任何財經快訊/法說會新聞進行即時多空 % 數測算：", placeholder="例如：Fed 宣布降息一碼，輝達財報優於預期，台積電上修營收...")
    if st.button("⚡ 分析影響力 (%)", type="primary") and cn.strip():
        sc, bg, nt = analyze_news_sentiment(cn)
        st.info(f"**評估結果：{bg}** ｜ **建議：{nt}**")

elif mode == "📊 V11.2 策略C雙模式回測":
    st.subheader("📊 V11.2 策略C雙模式回測（全欄位自適應不超出畫面）")
    def_bt = st.session_state.get("bt_symbols_preset", "2330, 2317, 2454, 2382, 3231, 2603, 3017, 2303, 2881, 0050, NVDA, TSLA")
    bc = st.columns([1.0, 1.1, 1.3, 1.6, 0.8])
    btd, bts, stm, btstr, disc = bc[0].date_input("回測日期", date(2026, 12, 24)), bc[1].selectbox("交易方向", ["📈 做多 (Long)", "📉 賣空 (Short)"], index=0 if "做多" in tdir else 1), bc[2].selectbox("策略C模式", ["🎯 順勢回踩 VWAP/EMA20", "🚀 強勢動能突破"]), bc[3].text_input("股票清單", def_bt), bc[4].number_input("折數", 0.1, 1.0, 0.28, 0.05)
    pc = st.columns(5)
    vsc, vadx, vbe, vtp, vmax = pc[0].slider("最低評分(66=4級)", 50, 90, 66, 2), pc[1].slider("最低ADX", 15, 35, 22, 1), pc[2].slider("保本(%)", 0.5, 2.0, 0.8, 0.1), pc[3].slider("停利(%)", 2.5, 8.0, 4.5, 0.5), pc[4].selectbox("單日次數", [1, 2])
    fc = st.columns(4)
    dfi, ghr, atrf, mfee = fc[0].checkbox("🛡️ 日線大方向過濾", True), fc[1].checkbox("⏰ 限黃金時段進場", True), fc[2].checkbox("🔒 達+1.5% ATR鎖利", True), fc[3].number_input("低消", 1, 20, 20, 1)
    if st.button(f"🚀 執行【{stm[:6]}｜{bts}】回測", type="primary"):
        rdf = pd.DataFrame([run_backtest_single(s.strip(), btd.strftime("%Y-%m-%d"), bts, stm, int(dlots), float(uusd), disc, int(mfee), vsc, float(vadx), vbe, vtp, atrf, dfi, ghr, int(vmax)) for s in btstr.split(",") if s.strip()])
        trig = rdf[rdf["交易次數"] > 0]
        wc, lc, tt = len(trig[trig["淨損益金額"] > 0]), len(trig[trig["淨損益金額"] < 0]), len(trig)
        k = st.columns(4)
        k[0].metric("💰 總淨損益", f"{int(trig['淨損益金額'].sum()):+,} 元" if tt else "0 元")
        k[1].metric("📈獲利 / 📉虧損", f"+{int(trig[trig['淨損益金額']>0]['淨損益金額'].sum()):,} 元", f"{int(trig[trig['淨損益金額']<0]['淨損益金額'].sum()):,} 元")
        k[2].metric("🎯 勝率", f"{(wc/tt*100):.1f}%" if tt else "0.0%", f"{wc}勝/{lc}敗")
        k[3].metric("⚙️ 門檻", f"≥{vsc}分 / ADX≥{vadx}")
        rdf["淨損益"] = rdf["淨損益金額"].apply(lambda x: f"{x:+,}" if x != 0 else "0")
        show_cols = ["代號", "市場", "方向", "級數", "淨損益", "報酬(%)", "出場原因", "進出明細"]
        st.dataframe(rdf[show_cols], use_container_width=True, hide_index=True, column_config={
            "代號": st.column_config.TextColumn(width="small"),
            "市場": st.column_config.TextColumn(width="small"),
            "方向": st.column_config.TextColumn(width="small"),
            "級數": st.column_config.TextColumn(width="small"),
            "淨損益": st.column_config.TextColumn(width="small"),
            "報酬(%)": st.column_config.NumberColumn(width="small", format="%.2f%%"),
            "出場原因": st.column_config.TextColumn(width="medium"),
            "進出明細": st.column_config.TextColumn(width="medium"),
        })

elif mode == "📡 波段主力籌碼與雷達":
    st.subheader("📡 波段主力籌碼（已修復UTF-8無亂碼）＋ 1~5 級強弱雷達")
    bc, sc, cstat = c_chips(); st.caption(f"📊 `{cstat}`")
    cl, cr = st.columns(2)
    cl.markdown("#### 🟡 主力買進重心"); cl.dataframe(bc, use_container_width=True, hide_index=True) if not bc.empty else cl.info("尚無資料")
    cr.markdown("#### ⚪ 主力賣空重心"); cr.dataframe(sc, use_container_width=True, hide_index=True) if not sc.empty else cr.info("尚無資料")
    st.markdown("---")
    rc = st.columns([2.2, 1.0, 1.0])
    drad = ", ".join(list(dict.fromkeys(bc["代號"].head(6).tolist() + sc["代號"].head(6).tolist()))) + ", NVDA, TSLA" if not bc.empty else "2330, 2317, 2454, 2382, 3231, 2603, NVDA, TSLA"
    rsyms, rtf, rlv = rc[0].text_input("監控清單", drad), rc[1].selectbox("週期", ["15m", "60m", "5m"]), rc[2].slider("最低級數", 1, 5, 3, 1)
    if st.button("📡 立即掃描 1~5 級訊號", type="primary"):
        rdf = scan_realtime_swing_signals([s.strip() for s in rsyms.split(",") if s.strip()], rtf, rlv)
        st.dataframe(rdf, use_container_width=True, hide_index=True) if not rdf.empty else st.info("無達標標的。")

else:
    st.subheader("🔥 證交所盤中熱門前 25 強掃描器")
    st_type = st.radio("排行榜", ["🔥 成交量前 25 強", "🚀 漲幅前 25 強"], horizontal=True)
    t25, live, ft = c_top25("volume" if "成交量" in st_type else "gainer")
    st.caption(f"🕒 同步時間：`{ft}`")
    if not live: st.warning("⚠️ 目前無法連線證交所，顯示參考清單。")
    t25["1張資金(元)"] = (t25["現價"] * 1000).round(0).astype(int)
    st.dataframe(t25, use_container_width=True, hide_index=True)
    if not t25.empty:
        c1, c2 = st.columns(2)
        pk = c1.selectbox("選擇送往 K 線看盤", t25["代號"].tolist())
        if c1.button("📈 帶入 K 線看盤"): st.session_state["selected_symbol"] = pk; st.success(f"已設定為 {pk}，請切換至 K 線看盤！")
        if c2.button("📊 全部送入回測"): st.session_state["bt_symbols_preset"] = ", ".join(t25["代號"].tolist()); st.success("已匯入清單，請切換至回測頁面！")
