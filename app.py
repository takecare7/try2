import streamlit as st, pandas as pd, numpy as np, plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from quant_data import TW_TZ, get_now_tw_str, format_sym_name, fetch_twse_top25_raw, fetch_prev_day_trading_top, fetch_swing_institutional_chips, fetch_history_raw
from quant_engine import compute_indicators, compute_luxalgo_msb_ob, compute_kalman_trend_levels, detect_zones, run_single_stock_backtest, scan_realtime_swing_signals, run_weekly_ai_auto_backtest

st.set_page_config(page_title="TradingView 亮色量化 V14.5", layout="wide", initial_sidebar_state="collapsed")
st.markdown("<style>.stApp{background:#fff;color:#131722;}section[data-testid='stSidebar']{background:#f8fafc;}.block-container{padding:.4rem .6rem 1rem .6rem!important;}div[data-testid='stMetric']{background:#f8fafc;border:1px solid #e0e3eb;border-radius:6px;padding:4px 8px;}div[data-testid='stMetricValue']{font-size:1.05rem!important;font-weight:700;}</style>", unsafe_allow_html=True)

@st.cache_data(ttl=15)
def c_top25(m): return fetch_twse_top25_raw(m)
@st.cache_data(ttl=60)
def c_prev_dt(): return fetch_prev_day_trading_top(25)
@st.cache_data(ttl=30)
def c_chips(): return fetch_swing_institutional_chips()
@st.cache_data(ttl=15)
def c_hist(s, tf, sd, ed, p): return fetch_history_raw(s, tf, sd, ed, p)

mode = st.radio("選單", ["📈 看盤圖表", "🧪 策略回測模型", "📡 主力雷達", "🔥 熱門/當沖"], horizontal=True, label_visibility="collapsed")

with st.sidebar:
    st.caption(f"🕒 {get_now_tw_str()} ｜ V14.5")
    if st.button("🔄 刷新數據", use_container_width=True): st.cache_data.clear(); st.rerun()
    tdir = st.radio("🧭 策略方向", ["📈 做多 (Long)", "📉 賣空 (Short)"])
    cstyle = st.radio("K線配色", ["台股（紅漲綠跌）", "美股（綠漲紅跌）"])
    layer_preset = st.radio("🎨 主圖疊加模式", ["🌊 僅卡爾曼趨勢（推薦清爽）", "🧱 僅 LuxAlgo 訂單塊", "⚡ 雙開：卡爾曼 ＋ 訂單塊", "🛠️ 自訂勾選"])
    with st.expander("📊 細部指標開關", False):
        s_kalman = st.checkbox("🌊 卡爾曼趨勢與箱體", ("卡爾曼" in layer_preset) or ("雙開" in layer_preset))
        s_kret = st.checkbox("📍 回踩訊號 (x/+ 已加分)", True)
        s_ob = st.checkbox("🧱 LuxAlgo MSB & 訂單塊", ("訂單塊" in layer_preset) or ("雙開" in layer_preset))
        s_zones = st.checkbox("🎯 建議進場/停利/停損線", True)
        s_ema = st.checkbox("EMA 20 / 50 / 200", True)
        s_vwap = st.checkbox("VWAP 機構成本線", True)
        s_poc = st.checkbox("VPVR 籌碼密集區 (POC)", True)
        s_kr = st.checkbox("Multi Kernel 核迴歸", False)
        s_st = st.checkbox("Supertrend (10, 3)", False)
        s_bb = st.checkbox("布林通道 (20, 2)", False)
        s_macd_x = st.checkbox("🏹 MACD 金叉/死叉", True)
        s_star = st.checkbox("⭐ 1~5 級星標", True)
    with st.expander("🎛️ 指標與回測參數", False):
        k_short, k_long = st.slider("Kalman 短", 10, 100, 50), st.slider("Kalman 長", 60, 250, 150)
        piv_len, msb_z = st.slider("MSB Pivot", 3, 15, 7), st.slider("MSB Z-Score", 0.1, 2.0, 0.5, 0.1)
        max_obs, min_lv = st.slider("最大訂單塊", 2, 15, 6), st.slider("最低星級", 1, 5, 1)
        bt_min_sc = st.slider("回測進場最低分", 45, 85, 60, 5)
        k_type = st.selectbox("Kernel 核函數", ["Laplace", "Gaussian", "Epanechnikov", "Logistic", "Cauchy"])
        k_bw, k_dev = st.slider("Kernel 頻寬", 5, 30, 14), st.slider("標準差倍數", 1.0, 4.0, 2.0, 0.25)
        st_p, st_m = st.number_input("ST 週期", 5, 30, 10), st.slider("ST 乘數", 1.5, 5.0, 3.0, 0.5)
        vm, rs, rb, bbs, rr = st.slider("爆量倍數", 1.0, 3.0, 1.3, 0.1), st.slider("RSI超買", 70, 90, 80, 5), st.slider("RSI超賣", 10, 35, 25, 5), st.slider("布林倍數", 1.5, 3.0, 2.0, 0.5), st.slider("風報比", 1.5, 4.0, 2.5, 0.5)

if mode == "📈 看盤圖表":
    st.session_state.setdefault("selected_symbol", "2330")
    c = st.columns([1.4, 1.0, 1.0, 0.8])
    sym = c[0].text_input("代號", key="selected_symbol", label_visibility="collapsed", placeholder="如 2330").strip()
    tfm = {"5分": "5m", "1分": "1m", "3分": "3m", "15分": "15m", "60分": "60m", "日K": "1d"}
    tf = tfm[c[1].selectbox("週期", list(tfm.keys()), label_visibility="collapsed")]
    rngm = {"5日": "5d", "1日": "1d", "1月": "1mo", "3月": "3mo", "1年": "1y"}
    pp = rngm[c[2].selectbox("範圍", list(rngm.keys()), label_visibility="collapsed")]
    bars = c[3].selectbox("K數", [80, 120, 200], index=0, label_visibility="collapsed")
    if tf == "1d" and pp in ["1d", "5d"]: pp = "3mo"
    elif tf in ["1m", "3m"] and pp in ["1mo", "3mo", "1y"]: pp = "5d"

    raw, mkt, tk = c_hist(sym, tf, None, None, pp)
    if len(raw) < 2: st.error(f"查無 `{sym}` 資料。"); st.stop()
    df = compute_indicators(raw, mkt, tf, vm, rs, rb, bbs, min_lv, int(st_p), float(st_m), k_type, k_bw, k_dev, piv_len, msb_z, k_short, k_long)
    pdf = df.tail(bars).reset_index(drop=True)
    pdf, obs, ob_eff = compute_luxalgo_msb_ob(pdf, piv_len, msb_z, max_obs)
    pdf, k_boxes = compute_kalman_trend_levels(pdf, k_short, k_long)
    lv = detect_zones(pdf, tdir, rr); lat, prv = pdf.iloc[-1], pdf.iloc[-2]

    chg = lat['close'] - prv['close']
    chg_pct = (chg / prv['close'] * 100) if prv['close'] > 0 else 0
    fg = lat['FEAR_GREED']
    fg_lbl = "極度貪婪" if fg >= 75 else ("貪婪" if fg >= 55 else ("極度恐懼" if fg <= 25 else ("恐懼" if fg <= 45 else "中性")))
    st.markdown(f"**{format_sym_name(tk)}** `{tf}` ｜ **現價 {lat['close']:.2f}** (`{chg:+.2f} / {chg_pct:+.2f}%`) ｜ 情緒：**{fg}** ({fg_lbl})")

    m = st.columns(4)
    m[0].metric("Kalman 趨勢", "🟢 多頭" if lat["K_TREND_UP"] else "🔴 空頭", f"買{int(lat['BUY_LVL'])}級 / 空{int(lat['SELL_LVL'])}級")
    m[1].metric("建議進場", f"{lv['pred_entry']}", f"OB勝率 {ob_eff}%")
    m[2].metric("停利 / 停損", f"{lv['pred_target']} / {lv['pred_stop']}")
    m[3].metric("POC / VWAP", f"{lv['poc']} / {lat['VWAP']:.2f}")

    uc, dc = ("#f23645", "#089981") if "台股" in cstyle else ("#089981", "#f23645")
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.018, row_heights=[0.55, 0.13, 0.16, 0.16])
    fig.add_trace(go.Candlestick(x=pdf["date"], open=pdf["open"], high=pdf["high"], low=pdf["low"], close=pdf["close"], increasing_line_color=uc, increasing_fillcolor=uc, decreasing_line_color=dc, decreasing_fillcolor=dc, name="K線"), row=1, col=1)
    if s_kalman:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["K_SHORT"], line=dict(color="#13bd6e", width=1.6), name="Kalman短"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["K_LONG"], line=dict(color="#af0d4b", width=2.2), fill="tonexty", fillcolor="rgba(19,189,110,0.10)", name="Kalman長"), row=1, col=1)
        for kb in k_boxes: fig.add_shape(type="rect", x0=pdf["date"].iloc[kb["x0"]], x1=pdf["date"].iloc[kb["x1"]], y0=kb["bot"], y1=kb["top"], fillcolor="rgba(19,189,110,0.22)" if kb["bull"] else "rgba(175,13,75,0.22)", line_width=0, row=1, col=1)
        ku, kd = pdf[pdf["K_SIG_UP"]], pdf[pdf["K_SIG_DN"]]
        fig.add_trace(go.Scatter(x=ku["date"], y=ku["K_SHORT"], mode="text", text=[f"▲{round(v,1)}" for v in ku["close"]], textposition="bottom center", textfont=dict(color="#13bd6e", size=10), name="轉多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=kd["date"], y=kd["K_SHORT"], mode="text", text=[f"{round(v,1)}▼" for v in kd["close"]], textposition="top center", textfont=dict(color="#af0d4b", size=10), name="轉空"), row=1, col=1)
    if s_kret:
        rx, rp = pdf[pdf["K_RET_X"]], pdf[pdf["K_RET_PLUS"]]
        fig.add_trace(go.Scatter(x=rx["date"], y=rx["high"]*1.002, mode="text", text=["x"]*len(rx), textfont=dict(color="#af0d4b", size=12), name="回踩x"), row=1, col=1)
        fig.add_trace(go.Scatter(x=rp["date"], y=rp["low"]*0.998, mode="text", text=["+"]*len(rp), textfont=dict(color="#13bd6e", size=12), name="回踩+"), row=1, col=1)
    if s_ob:
        for ob in obs:
            col = "rgba(156,163,175,0.16)" if ob["mit"] else ("rgba(8,153,129,0.18)" if ob["bull"] else "rgba(242,54,69,0.18)")
            bcol = "#9ca3af" if ob["mit"] else ("#089981" if ob["bull"] else "#f23645")
            fig.add_shape(type="rect", x0=pdf["date"].iloc[ob["x0"]], x1=pdf["date"].iloc[min(ob["x1"], len(pdf)-1)], y0=ob["bot"], y1=ob["top"], fillcolor=col, line=dict(color=bcol, width=1, dash="dot"), row=1, col=1)
        mb, ms = pdf[pdf["MSB_BULL"]], pdf[pdf["MSB_BEAR"]]
        fig.add_trace(go.Scatter(x=mb["date"], y=mb["high"]*1.003, mode="text", text=["MSB▲"]*len(mb), textfont=dict(color="#089981", size=9), name="MSB多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=ms["date"], y=ms["low"]*0.997, mode="text", text=["MSB▼"]*len(ms), textfont=dict(color="#f23645", size=9), name="MSB空"), row=1, col=1)
    if s_zones:
        fig.add_hline(y=lv["pred_entry"], line_dash="dash", line_color="#2962ff", annotation_text=f"進 {lv['pred_entry']}", row=1, col=1)
        fig.add_hline(y=lv["pred_target"], line_dash="dot", line_color="#089981", annotation_text=f"利 {lv['pred_target']}", row=1, col=1)
        fig.add_hline(y=lv["pred_stop"], line_dash="dot", line_color="#f23645", annotation_text=f"損 {lv['pred_stop']}", row=1, col=1)
    if s_ema:
        for e, cc in [("EMA20", "#ff9800"), ("EMA50", "#2962ff"), ("EMA200", "#9c27b0")]: fig.add_trace(go.Scatter(x=pdf["date"], y=pdf[e], line=dict(color=cc, width=1.1), name=e), row=1, col=1)
    if s_vwap: fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["VWAP"], line=dict(color="#e65100", width=1.5), name="VWAP"), row=1, col=1)
    if s_poc: fig.add_hline(y=lv["poc"], line_dash="dashdot", line_color="#00acc1", annotation_text=f"POC {lv['poc']}", row=1, col=1)
    if s_kr:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["KR_BULL"], line=dict(color="#089981", width=2), name="KR多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["KR_BEAR"], line=dict(color="#f23645", width=2), name="KR空"), row=1, col=1)
    if s_st:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["ST_UP"], line=dict(color="#089981", width=1.4), name="ST多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["ST_DN"], line=dict(color="#f23645", width=1.4), name="ST空"), row=1, col=1)
    if s_bb:
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["BB_UPPER"], line=dict(color="rgba(156,39,176,0.45)", width=1, dash="dot"), name="BB上"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["BB_LOWER"], line=dict(color="rgba(156,39,176,0.45)", width=1, dash="dot"), name="BB下"), row=1, col=1)
    if s_macd_x:
        mg, md = pdf[pdf["MACD_GOLD"]], pdf[pdf["MACD_DEAD"]]
        fig.add_trace(go.Scatter(x=mg["date"], y=mg["low"]*0.997, mode="markers", marker=dict(symbol="triangle-up", size=9, color="#089981"), name="金叉"), row=1, col=1)
        fig.add_trace(go.Scatter(x=md["date"], y=md["high"]*1.003, mode="markers", marker=dict(symbol="triangle-down", size=9, color="#f23645"), name="死叉"), row=1, col=1)
    if s_star:
        bp, sp = pdf[pdf["STAR_BUY"]], pdf[pdf["STAR_SELL"]]
        fig.add_trace(go.Scatter(x=bp["date"], y=bp["low"]*0.992, mode="markers+text", marker=dict(symbol="star", size=11, color="#f59e0b"), text=[f"買{int(v)}" for v in bp["BUY_LVL"]], textposition="bottom center", name="買訊"), row=1, col=1)
        fig.add_trace(go.Scatter(x=sp["date"], y=sp["high"]*1.008, mode="markers+text", marker=dict(symbol="star", size=11, color="#64748b"), text=[f"空{int(v)}" for v in sp["SELL_LVL"]], textposition="top center", name="空訊"), row=1, col=1)

    fig.add_trace(go.Bar(x=pdf["date"], y=pdf["vol_display"], marker_color=[uc if c >= o else dc for c, o in zip(pdf["close"], pdf["open"])], name="量"), row=2, col=1)
    fig.add_trace(go.Bar(x=pdf["date"], y=pdf["MACD_HIST"], marker_color=[uc if h >= 0 else dc for h in pdf["MACD_HIST"]], name="MACD"), row=3, col=1)
    fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["FEAR_GREED"], line=dict(color="#7c3aed", width=1.6), fill="tozeroy", fillcolor="rgba(124,58,237,0.08)", name="恐懼貪婪"), row=4, col=1)
    fig.add_hline(y=75, line_dash="dot", line_color="#f23645", row=4, col=1)
    fig.add_hline(y=25, line_dash="dot", line_color="#089981", row=4, col=1)

    fig.update_yaxes(range=[0, 100], title_text="情緒", row=4, col=1)
    fig.update_yaxes(side="right")
    fig.update_layout(height=640, template="plotly_white", xaxis_rangeslider_visible=False, dragmode="pan", hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=10)), margin=dict(l=5, r=45, t=25, b=5))
    fig.update_xaxes(type="category", nticks=6, showgrid=True, gridcolor="#f0f3fa")
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": False})

    # 看盤頁內嵌：單一標的即時回測驗證
    with st.expander(f"🧪 {format_sym_name(tk)} 當前週期策略回測績效（本金 10 萬模擬）", False):
        bt_df, bt_s = run_single_stock_backtest(df, mkt, 100000, bt_min_sc, "雙向", rr)
        bc1, bc2, bc3, bc4 = st.columns(4)
        bc1.metric("總損益", f"{bt_s['總損益']:+,} 元", bt_s["報酬率"])
        bc2.metric("勝率", bt_s["勝率"], f"共 {bt_s['筆數']} 筆")
        bc3.metric("盈虧比", bt_s["盈虧比"])
        bc4.metric("進場門檻", f"{bt_min_sc} 分")
        if not bt_df.empty:
            st.line_chart(bt_df.set_index("出場時間")["累計資金"], height=160)
            st.dataframe(bt_df, use_container_width=True, hide_index=True)
        else: st.info("此週期區間內無符合進場分數的訊號。")

elif mode == "🧪 策略回測模型":
    bt_mode = st.radio("回測模式選擇", ["📊 單一標的深度回測模型", "💰 全市場AI每週10萬資金池回測"], horizontal=True)
    if "單一標的" in bt_mode:
        sc_col = st.columns(4)
        bsym = sc_col[0].text_input("標的代號", st.session_state.get("selected_symbol", "2330")).strip()
        btf = {"日K": "1d", "60分K": "60m", "15分K": "15m", "5分K": "5m"}[sc_col[1].selectbox("K線週期", ["日K", "60分K", "15分K", "5分K"])]
        bper = {"近3月": "3mo", "近6月": "6mo", "近1年": "1y", "近5日": "5d"}[sc_col[2].selectbox("回測區間", ["近3月", "近6月", "近1年", "近5日"])]
        bcap = sc_col[3].number_input("初始本金(元)", 10000, 5000000, 100000, 10000)
        sc_col2 = st.columns(3)
        bside = sc_col2[0].selectbox("交易方向", ["雙向", "只做多", "只賣空"])
        bscore = sc_col2[1].slider("AI 進場最低分", 45, 85, 60, 5)
        brr = sc_col2[2].slider("停利風報比", 1.5, 4.0, 2.5, 0.5)
        if st.button(f"🚀 執行 {format_sym_name(bsym)} 深度回測", type="primary", use_container_width=True):
            raw, mkt, tk = c_hist(bsym, btf, None, None, bper)
            if len(raw) > 20:
                df = compute_indicators(raw, mkt, btf, vm, rs, rb, bbs, min_lv, int(st_p), float(st_m), k_type, k_bw, k_dev, piv_len, msb_z, k_short, k_long)
                tdf, st_res = run_single_stock_backtest(df, mkt, bcap, bscore, bside, brr)
                k = st.columns(4)
                k[0].metric("💰 總淨損益", f"{st_res['總損益']:+,} 元", st_res["報酬率"])
                k[1].metric("🎯 策略勝率", st_res["勝率"], f"{st_res['筆數']} 筆交易")
                k[2].metric("⚖️ 獲利因子(盈虧比)", st_res["盈虧比"])
                k[3].metric("📌 測試標的", format_sym_name(tk))
                if not tdf.empty:
                    st.line_chart(tdf.set_index("出場時間")["累計資金"], height=220)
                    st.dataframe(tdf, use_container_width=True, hide_index=True)
                else: st.warning("無符合條件之交易紀錄，請嘗試調低進場最低分。")
            else: st.error("歷史資料不足，請調整週期或區間。")
    else:
        wc = st.columns(5); td = datetime.now(TW_TZ).date()
        wsd, wed = wc[0].date_input("起始日", td - timedelta(days=30), max_value=td), wc[1].date_input("結束日", td, max_value=td)
        wmode, wcap, wsc = wc[2].selectbox("交易模式", ["當沖", "隔日沖"]), wc[3].number_input("每週資金", 50000, 1000000, 100000, 10000), wc[4].slider("AI最低分", 50, 85, 60, 2)
        if st.button(f"🚀 啟動全市場 AI【每週 {wcap:,} 元｜{wmode}】回測", type="primary", use_container_width=True):
            with st.spinner("AI 正在海選符合資金門檻之個股與 ETF..."):
                wdf = run_weekly_ai_auto_backtest(wsd.strftime("%Y-%m-%d"), (wed + timedelta(days=1)).strftime("%Y-%m-%d"), wmode, wcap, 0.28, 20, wsc)
            if not wdf.empty:
                tot_pnl, win_n = int(wdf["淨損益"].sum()), len(wdf[wdf["淨損益"] > 0])
                k = st.columns(4)
                k[0].metric("💰 累計淨損益", f"{tot_pnl:+,} 元"); k[1].metric("📊 交易筆數", f"{len(wdf)} 筆")
                k[2].metric("🎯 模擬勝率", f"{(win_n/len(wdf)*100):.1f}%", f"{win_n}勝 / {len(wdf)-win_n}敗"); k[3].metric("🔄 資金控管", f"每週重置 {wcap:,}")
                st.dataframe(wdf, use_container_width=True, hide_index=True)
            else: st.info("該區間無符合條件標的，建議調低 AI 最低評分。")

elif mode == "📡 主力雷達":
    st.subheader("📡 全市場三大法人籌碼 ＋ 自動多空訊號雷達")
    bc, sc, cstat = c_chips(); st.caption(f"📊 `{cstat}`")
    rc = st.columns([1.0, 1.0, 1.5])
    rtf, rlv = rc[0].selectbox("掃描週期", ["15m", "60m", "5m"]), rc[1].slider("最低級數", 1, 5, 3)
    if rc[2].button("📡 立即掃描主力重倉股訊號", type="primary", use_container_width=True):
        all_syms = list(dict.fromkeys((bc["代號"].tolist() if not bc.empty else []) + (sc["代號"].tolist() if not sc.empty else [])))
        with st.spinner(f"掃描 {len(all_syms)} 檔主力重倉標的..."): rdf = scan_realtime_swing_signals(all_syms[:25], rtf, rlv)
        st.dataframe(rdf, use_container_width=True, hide_index=True) if not rdf.empty else st.info("目前無達標標的。")
    cl, cr = st.columns(2)
    cl.markdown("#### 🟡 主力買超前 20 強"); cl.dataframe(bc.drop(columns=["代號"], errors="ignore"), use_container_width=True, hide_index=True)
    cr.markdown("#### ⚪ 主力賣超前 20 強"); cr.dataframe(sc.drop(columns=["代號"], errors="ignore"), use_container_width=True, hide_index=True)

else:
    st.subheader("🔥 證交所熱門 25 強 ＆ 昨日當沖排行")
    st_type = st.radio("排行榜", ["⚡ 昨日當沖最多(含損益與主力進出)", "🔥 盤中成交量前 25 強", "🚀 盤中漲幅前 25 強"], horizontal=True)
    if "昨日當沖" in st_type:
        dt_df, dt_stat = c_prev_dt(); st.caption(f"📊 `{dt_stat}`")
        if not dt_df.empty:
            st.dataframe(dt_df.drop(columns=["代號"]), use_container_width=True, hide_index=True)
            pk = st.selectbox("點選帶入 K 線看盤", dt_df["標的名稱"].tolist())
            if st.button("📈 帶入 K 線看盤", use_container_width=True):
                st.session_state["selected_symbol"] = pk.split()[0]
                st.success(f"已設定為 {pk}，請點擊上方「📈 看盤圖表」查看！")
        else: st.warning(dt_stat)
    else:
        t25, live, ft = c_top25("volume" if "成交量" in st_type else "gainer")
        st.caption(f"🕒 `{ft}`"); st.dataframe(t25.drop(columns=["代號"]), use_container_width=True, hide_index=True)
