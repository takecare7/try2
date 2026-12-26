import streamlit as st
from datetime import datetime, timedelta
from quant_data import TW_TZ, get_now_tw_str, format_sym_name, fetch_weekly_hot_stocks, fetch_twse_top25_raw, fetch_prev_day_trading_top, fetch_swing_institutional_chips, fetch_history_raw
from quant_engine import compute_indicators, compute_luxalgo_msb_ob, compute_kalman_trend_levels, analyze_full_strategy_consensus, scan_realtime_swing_signals
from quant_backtest import run_single_stock_backtest, run_weekly_single_reset_backtest, run_weekly_ai_auto_backtest
from quant_chart import build_tv_chart

st.set_page_config(page_title="TradingView 亮色量化 V19.0", layout="wide", initial_sidebar_state="collapsed")
st.markdown("<style>.stApp{background:#ffffff;color:#131722;font-family:-apple-system,BlinkMacSystemFont,'Trebuchet MS',Roboto,sans-serif;}section[data-testid='stSidebar']{background:#f8fafc;border-right:1px solid #e0e3eb;}.block-container{padding:0.35rem 0.6rem 1rem 0.6rem!important;}div[data-testid='stMetric']{background:#f8fafc;border:1px solid #e0e3eb;border-radius:6px;padding:4px 8px;}div[data-testid='stMetricValue']{font-size:1.02rem!important;font-weight:700;}.tv-bar{background:#f8fafc;border:1px solid #e0e3eb;border-radius:8px;padding:6px 10px;margin-bottom:6px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;}</style>", unsafe_allow_html=True)

@st.cache_data(ttl=300)
def c_hot():
    return fetch_weekly_hot_stocks(25)

@st.cache_data(ttl=15)
def c_top25(m):
    return fetch_twse_top25_raw(m)

@st.cache_data(ttl=60)
def c_prev_dt():
    return fetch_prev_day_trading_top(25)

@st.cache_data(ttl=30)
def c_chips():
    return fetch_swing_institutional_chips()

@st.cache_data(ttl=15)
def c_hist(s, tf, sd, ed, p):
    return fetch_history_raw(s, tf, sd, ed, p)

hot_list = c_hot()
PAGES = ["📈 TradingView K線看盤", "🧪 策略回測模型（當沖1張限損1萬）", "📡 全市場主力籌碼雷達", "🔥 熱門 25 強與昨日當沖"]

with st.sidebar:
    st.caption(f"🕒 {get_now_tw_str()} ｜ V19.0")
    sb_mode = st.radio("🧭 功能切換", PAGES, key="nav_radio")
    if st.button("🔄 刷新即時數據", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    cstyle = st.radio("K線配色", ["台股（紅漲綠跌）", "美股（綠漲紅跌）"])
    preset = st.radio("🎨 主圖疊加模式", ["🌊 僅卡爾曼趨勢（推薦清爽）", "🧱 僅 LuxAlgo 訂單塊", "⚡ 雙開：卡爾曼 ＋ 訂單塊", "🛠️ 自訂勾選"])
    with st.expander("📊 細部指標開關", False):
        cfg = {
            "kalman": st.checkbox("🌊 卡爾曼趨勢與箱體", ("卡爾曼" in preset) or ("雙開" in preset)),
            "kret": st.checkbox("📍 回踩訊號 (x/+ 已加分)", True),
            "ob": st.checkbox("🧱 LuxAlgo MSB & 訂單塊", ("訂單塊" in preset) or ("雙開" in preset)),
            "zones": st.checkbox("🎯 全策略建議進場/停利/停損線", True),
            "ema": st.checkbox("EMA 20 / 50 / 200", True),
            "vwap": st.checkbox("VWAP 機構成本線", True),
            "poc": st.checkbox("VPVR 籌碼密集區 (POC)", True),
            "kr": st.checkbox("Multi Kernel 核迴歸", False),
            "st": st.checkbox("Supertrend (10, 3)", False),
            "bb": st.checkbox("布林通道 (20, 2)", False),
            "macd": st.checkbox("🏹 MACD 金叉/死叉", True),
            "star": st.checkbox("⭐ 1~5 級星標", True)
        }
    with st.expander("🎛️ 風控回測與指標參數", False):
        max_wk_loss = st.number_input("🛑 當沖單週最大虧損上限(元)", 2000, 100000, 10000, 1000)
        use_be = st.checkbox("🛡️ 啟動移動保本（獲利0.8ATR移至成本）", True)
        filter_chop = st.checkbox("🚫 過濾盤整震盪與開盤洗盤", True)
        bt_min_sc = st.slider("回測進場最低分", 45, 85, 58, 2)
        rr = st.slider("停利風報比（1.25高勝率）", 1.0, 4.0, 1.25, 0.05)
        k_short, k_long = st.slider("Kalman 短", 10, 100, 50), st.slider("Kalman 長", 60, 250, 150)
        piv_len, msb_z = st.slider("MSB Pivot", 3, 15, 7), st.slider("MSB Z-Score", 0.1, 2.0, 0.5, 0.1)
        max_obs, min_lv = st.slider("最大訂單塊", 2, 15, 6), st.slider("最低星級", 1, 5, 1)
        k_type = st.selectbox("Kernel 核函數", ["Laplace", "Gaussian", "Epanechnikov"])
        k_bw, k_dev = st.slider("Kernel 頻寬", 5, 30, 14), st.slider("標準差倍數", 1.0, 4.0, 2.0, 0.25)
        st_p, st_m = st.number_input("ST 週期", 5, 30, 10), st.slider("ST 乘數", 1.5, 5.0, 3.0, 0.5)
        vm, rs, rb, bbs = st.slider("爆量倍數", 1.0, 3.0, 1.3, 0.1), st.slider("RSI超買", 70, 90, 80, 5), st.slider("RSI超賣", 10, 35, 25, 5), st.slider("布林倍數", 1.5, 3.0, 2.0, 0.5)

mode = st.selectbox("切換功能", PAGES, index=PAGES.index(sb_mode), label_visibility="collapsed")

def symbol_selector(key_prefix, default_idx=0):
    c1, c2 = st.columns([1.3, 1.0])
    picked = c1.selectbox("🔥 一週熱門股快選", ["✍️ 手動輸入代號..."] + hot_list, index=default_idx + 1, key=f"{key_prefix}_sel", label_visibility="collapsed")
    manual = c2.text_input("手動代號", value=st.session_state.get("custom_sym", ""), placeholder="手動輸入(如 NVDA/2330)", key=f"{key_prefix}_txt", label_visibility="collapsed").strip()
    return manual if manual else (picked.split()[0] if picked != "✍️ 手動輸入代號..." else hot_list[0].split()[0])

if "K線看盤" in mode:
    sym = symbol_selector("chart", 0)
    c = st.columns(3)
    tf = {"5分": "5m", "1分": "1m", "3分": "3m", "15分": "15m", "60分": "60m", "日K": "1d"}[c[0].selectbox("週期", ["5分", "1分", "3分", "15分", "60分", "日K"], label_visibility="collapsed")]
    pp = {"5日": "5d", "1日": "1d", "1月": "1mo", "3月": "3mo", "1年": "1y"}[c[1].selectbox("範圍", ["5日", "1日", "1月", "3月", "1年"], label_visibility="collapsed")]
    bars = c[2].selectbox("K數", [80, 120, 200], index=0, label_visibility="collapsed")
    if tf == "1d" and pp in ["1d", "5d"]:
        pp = "3mo"
    elif tf in ["1m", "3m"] and pp in ["1mo", "3mo", "1y"]:
        pp = "5d"

    raw, mkt, tk = c_hist(sym, tf, None, None, pp)
    if len(raw) < 2:
        st.error(f"查無 `{sym}` 資料。")
        st.stop()
    df = compute_indicators(raw, mkt, tf, vm, rs, rb, bbs, min_lv, int(st_p), float(st_m), k_type, k_bw, k_dev, piv_len, msb_z, k_short, k_long)
    pdf = df.tail(bars).reset_index(drop=True)
    pdf, obs, _ = compute_luxalgo_msb_ob(pdf, piv_len, msb_z, max_obs)
    pdf, k_boxes = compute_kalman_trend_levels(pdf, k_short, k_long)

    lv = analyze_full_strategy_consensus(pdf, obs, rr)
    lat, prv = pdf.iloc[-1], pdf.iloc[-2]
    chg = lat['close'] - prv['close']
    chg_pct = (chg / prv['close'] * 100) if prv['close'] > 0 else 0
    fg = lat['FEAR_GREED']
    fg_lbl = "極度貪婪" if fg >= 75 else ("貪婪" if fg >= 55 else ("極度恐懼" if fg <= 25 else ("恐懼" if fg <= 45 else "中性")))
    p_col = "#f23645" if chg >= 0 else "#089981"

    st.markdown(f"""<div class="tv-bar">
        <div><b style="font-size:1.1rem;">{format_sym_name(tk)}</b> <span style="background:#eef2ff;color:#2962ff;padding:2px 6px;border-radius:4px;font-size:0.8rem;">{tf}</span></div>
        <div><b style="font-size:1.15rem;color:{p_col};">{lat['close']:.2f}</b> <span style="color:{p_col};font-size:0.9rem;">({chg:+.2f} / {chg_pct:+.2f}%)</span></div>
        <div style="font-size:0.85rem;">情緒指數：<b>{fg}</b> ({fg_lbl})</div>
    </div>""", unsafe_allow_html=True)

    m = st.columns(4)
    m[0].metric("全策略綜合研判", lv["regime"], f"多{lv['bull_cnt']}票 vs 空{lv['bear_cnt']}票")
    m[1].metric("建議進場位置", f"{lv['pred_entry']}", lv["action"])
    m[2].metric("停利1 / 波段停利2", f"{lv['pred_target']} / {lv['pred_tp2']}")
    m[3].metric("嚴格停損 / POC", f"{lv['pred_stop']} / {lv['poc']}")
    st.caption(f"🔍 **6大策略共振**：`{lv['detail']}` ｜ 多頭分 `{int(lat['LONG_SCORE'])}` vs 空頭分 `{int(lat['SHORT_SCORE'])}`")

    st.plotly_chart(build_tv_chart(pdf, obs, k_boxes, lv, cstyle, cfg), use_container_width=True, config={"scrollZoom": True, "displayModeBar": True, "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toImage"]})

    st.markdown(f"#### 🧪 {format_sym_name(tk)} 當沖 1 張高勝率即時回測（單週虧損上限 {max_wk_loss:,} 元）")
    bt_df, bt_s = run_single_stock_backtest(df, mkt, 100000, bt_min_sc, "雙向", rr, 0.28, use_be, filter_chop, max_wk_loss)
    bc = st.columns(4)
    bc[0].metric("總淨損益", f"{bt_s['總損益']:+,} 元", bt_s["週風控"])
    bc[1].metric("策略勝率", bt_s["勝率"], f"共 {bt_s['筆數']} 筆")
    bc[2].metric("多空分布", bt_s["多空比"])
    bc[3].metric("停利風報比", f"{rr}x ATR")
    if not bt_df.empty:
        st.line_chart(bt_df.set_index("出場時間")["總累計損益"], height=180)
        with st.expander("📋 查看完整回測交易明細", False):
            st.dataframe(bt_df, use_container_width=True, hide_index=True)

elif "策略回測模型" in mode:
    bt_mode = st.radio("選擇回測模型", ["📊 單一標的深度回測(固定1張+單週限損1萬)", "🔄 單一標的每週模擬(當沖1張/隔日沖)", "💰 全市場AI海選(當沖1張限損1萬/隔日沖)"], horizontal=True)
    td = datetime.now(TW_TZ).date()
    if "單一標的深度" in bt_mode:
        bsym = symbol_selector("bt1", 0)
        c2, c3, c4 = st.columns(3)
        btf = {"日K": "1d", "60分K": "60m", "15分K": "15m", "5分K": "5m"}[c2.selectbox("K線週期", ["日K", "60分K", "15分K", "5分K"])]
        bper = {"近3月": "3mo", "近6月": "6mo", "近1年": "1y", "近5日": "5d"}[c3.selectbox("回測區間", ["近3月", "近6月", "近1年", "近5日"])]
        b_loss_cap = c4.number_input("單週最大虧損上限(元)", 2000, 100000, max_wk_loss, 1000)
        c5, c6, c7 = st.columns(3)
        bside, bscore, brr = c5.selectbox("方向", ["雙向", "只做多", "只賣空"]), c6.slider("進場最低分", 45, 85, bt_min_sc, 2), c7.slider("風報比", 1.0, 4.0, rr, 0.05)
        if st.button(f"🚀 執行 {format_sym_name(bsym)} 深度回測（固定 1 張）", type="primary", use_container_width=True):
            raw, mkt, tk = c_hist(bsym, btf, None, None, bper)
            if len(raw) > 20:
                df = compute_indicators(raw, mkt, btf, vm, rs, rb, bbs, min_lv, int(st_p), float(st_m), k_type, k_bw, k_dev, piv_len, msb_z, k_short, k_long)
                tdf, st_res = run_single_stock_backtest(df, mkt, 100000, bscore, bside, brr, 0.28, use_be, filter_chop, b_loss_cap)
                k = st.columns(4)
                k[0].metric("總淨損益", f"{st_res['總損益']:+,} 元", st_res["週風控"])
                k[1].metric("策略勝率", st_res["勝率"], f"{st_res['筆數']} 筆")
                k[2].metric("多空分布", st_res["多空比"])
                k[3].metric("標的", format_sym_name(tk))
                if not tdf.empty:
                    st.line_chart(tdf.set_index("出場時間")["總累計損益"], height=220)
                    st.dataframe(tdf, use_container_width=True, hide_index=True)
    elif "單一標的每週" in bt_mode:
        wsym = symbol_selector("bt2", 0)
        c2, c3, c4, c5 = st.columns(4)
        wsd, wed = c2.date_input("起始日", td - timedelta(days=60), max_value=td), c3.date_input("結束日", td, max_value=td)
        wmode = c4.selectbox("模式（當沖不限資金1張/隔日沖依本金）", ["當沖", "隔日沖"])
        wcap = c5.number_input("隔日沖每週資金(當沖無視此欄)", 50000, 2000000, 100000, 10000)
        if st.button(f"🚀 執行 {format_sym_name(wsym)} 回測", type="primary", use_container_width=True):
            wdf = run_weekly_single_reset_backtest(wsym, wsd.strftime("%Y-%m-%d"), (wed + timedelta(days=1)).strftime("%Y-%m-%d"), wmode, wcap, 0.28, 20, bt_min_sc, max_wk_loss)
            if not wdf.empty:
                tot_pnl, win_n = int(wdf["淨損益"].sum()), len(wdf[wdf["淨損益"] > 0])
                k = st.columns(3)
                k[0].metric("累計淨損益", f"{tot_pnl:+,} 元")
                k[1].metric("勝率", f"{(win_n/len(wdf)*100):.1f}%", f"{len(wdf)} 筆")
                k[2].metric("風控規則", f"單週限損 {max_wk_loss:,}" if wmode == "當沖" else f"每週本金 {wcap:,}")
                st.dataframe(wdf, use_container_width=True, hide_index=True)
    else:
        wc = st.columns(5)
        wsd, wed = wc[0].date_input("起始日", td - timedelta(days=30), max_value=td), wc[1].date_input("結束日", td, max_value=td)
        wmode = wc[2].selectbox("模式（當沖1張/隔日沖依本金）", ["當沖", "隔日沖"])
        wcap = wc[3].number_input("隔日沖每週資金", 50000, 2000000, 100000, 10000)
        wsc = wc[4].slider("AI最低分", 50, 85, bt_min_sc, 2)
        if st.button(f"🚀 啟動全市場 AI【{wmode}】海選回測", type="primary", use_container_width=True):
            with st.spinner("AI 正在海選全市場標的..."):
                wdf = run_weekly_ai_auto_backtest(wsd.strftime("%Y-%m-%d"), (wed + timedelta(days=1)).strftime("%Y-%m-%d"), wmode, wcap, 0.28, 20, wsc, max_wk_loss)
            if not wdf.empty:
                tot_pnl, win_n = int(wdf["淨損益"].sum()), len(wdf[wdf["淨損益"] > 0])
                k = st.columns(4)
                k[0].metric("累計淨損益", f"{tot_pnl:+,} 元")
                k[1].metric("交易筆數", f"{len(wdf)} 筆")
                k[2].metric("勝率", f"{(win_n/len(wdf)*100):.1f}%")
                k[3].metric("風控規則", f"單週限損 {max_wk_loss:,}" if wmode == "當沖" else f"每週本金 {wcap:,}")
                st.dataframe(wdf, use_container_width=True, hide_index=True)

elif "主力籌碼" in mode:
    bc, sc, cstat = c_chips()
    st.caption(f"📊 `{cstat}`")
    if bc.empty and sc.empty:
        st.warning("證交所三大法人盤後資料尚未更新或連線逾時，請點擊左側「刷新即時數據」重試。")
    else:
        rc = st.columns([1.0, 1.0, 1.5])
        rtf, rlv = rc[0].selectbox("掃描週期", ["15m", "60m", "5m"]), rc[1].slider("最低級數", 1, 5, 3)
        if rc[2].button("📡 立即掃描主力重倉股訊號", type="primary", use_container_width=True):
            all_syms = list(dict.fromkeys((bc["代號"].tolist() if not bc.empty else []) + (sc["代號"].tolist() if not sc.empty else [])))
            with st.spinner(f"掃描 {len(all_syms)} 檔主力重倉標的..."):
                rdf = scan_realtime_swing_signals(all_syms[:25], rtf, rlv)
            st.dataframe(rdf, use_container_width=True, hide_index=True) if not rdf.empty else st.info("目前無達標標的。")
        cl, cr = st.columns(2)
        cl.markdown("#### 🟡 主力買超前 25 強")
        cl.dataframe(bc.drop(columns=["代號"], errors="ignore"), use_container_width=True, hide_index=True)
        cr.markdown("#### ⚪ 主力賣超前 25 強")
        cr.dataframe(sc.drop(columns=["代號"], errors="ignore"), use_container_width=True, hide_index=True)

else:
    st_type = st.radio("排行榜（含每日外資/投信/自營商交易紀錄分析）", ["⚡ 昨日當沖最多(含法人與自營動向)", "🔥 盤中成交量前 25 強", "🚀 盤中漲幅前 25 強"], horizontal=True)
    if "昨日當沖" in st_type:
        dt_df, dt_stat = c_prev_dt()
        st.caption(f"📊 `{dt_stat}`")
        if not dt_df.empty:
            st.dataframe(dt_df.drop(columns=["代號"]), use_container_width=True, hide_index=True)
            pk = st.selectbox("點選帶入 K 線看盤", dt_df["標的名稱"].tolist())
            if st.button("📈 帶入 K 線看盤", use_container_width=True):
                st.session_state["custom_sym"] = pk.split()[0]
                st.success(f"已設定為 {pk}，請切換至「📈 TradingView K線看盤」！")
    else:
        t25, live, ft = c_top25("volume" if "成交量" in st_type else "gainer")
        st.caption(f"🕒 `{ft}`")
        if not t25.empty:
            st.dataframe(t25.drop(columns=["代號"]), use_container_width=True, hide_index=True)
            pk2 = st.selectbox("點選熱門股帶入 K 線分析", t25["標的名稱"].tolist())
            if st.button("📈 帶入 K 線看盤", use_container_width=True):
                st.session_state["custom_sym"] = pk2.split()[0]
                st.success(f"已設定為 {pk2}，請切換至「📈 TradingView K線看盤」！")
