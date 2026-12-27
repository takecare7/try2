import streamlit as st
import pandas as pd
import time
from datetime import datetime, timedelta
from quant_data import TW_TZ, get_now_tw_str, format_sym_name, fetch_weekly_hot_stocks, fetch_history_raw
from quant_chips import fetch_institutional_period_chips, fetch_twse_top25_raw, fetch_prev_day_trading_top
from quant_engine import compute_indicators, compute_luxalgo_msb_ob, compute_kalman_trend_levels, analyze_full_strategy_consensus, scan_realtime_swing_signals, generate_ai_nextday_daytrade_picks
from quant_backtest import run_single_stock_backtest, run_weekly_single_reset_backtest, run_weekly_ai_auto_backtest
from quant_chart import build_tv_chart
from quant_news import fetch_global_bigdata_intel, send_telegram_message

st.set_page_config(page_title="TradingView 亮色量化 V27.0", layout="wide", initial_sidebar_state="collapsed")
st.markdown("<style>.stApp{background:#fff;color:#131722;}section[data-testid='stSidebar']{background:#f8fafc;}.block-container{padding:.35rem .6rem 1rem .6rem!important;}div[data-testid='stMetric']{background:#f8fafc;border:1px solid #e0e3eb;border-radius:6px;padding:4px 8px;}div[data-testid='stMetricValue']{font-size:1.0rem!important;font-weight:700;}.tv-bar{background:#f8fafc;border:1px solid #e0e3eb;border-radius:8px;padding:6px 10px;margin-bottom:6px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;}.sess-bar{background:#f0fdf4;border:1px solid #bbf7d0;border-radius:6px;padding:5px 10px;margin-bottom:6px;font-size:.86rem;color:#14532d;}</style>", unsafe_allow_html=True)

@st.cache_data(ttl=300)
def c_hot(): return fetch_weekly_hot_stocks(25)

@st.cache_data(ttl=10)
def c_top25(m): return fetch_twse_top25_raw(m)

@st.cache_data(ttl=60)
def c_prev_dt(): return fetch_prev_day_trading_top(25)

@st.cache_data(ttl=600)
def c_chips_smart(d_cnt, end_date_obj):
    for offset in range(10):
        try_date = end_date_obj - timedelta(days=offset)
        bc, sc, cstat = fetch_institutional_period_chips(d_cnt, try_date.strftime("%Y%m%d"))
        if (bc is not None and not bc.empty) or (sc is not None and not sc.empty):
            return bc, sc, f"{cstat} (實際交易基準日：{try_date.strftime('%Y-%m-%d')})"
    return pd.DataFrame(), pd.DataFrame(), "近期無開市交易資料"

@st.cache_data(ttl=10)
def c_hist(s, tf, sd, ed, p): return fetch_history_raw(s, tf, sd, ed, p)

@st.cache_data(ttl=300)
def c_global_intel(): return fetch_global_bigdata_intel()

# 讀取 Secrets 或側邊欄輸入的 Telegram 設定
default_tg_token = st.secrets.get("TG_TOKEN", "") if hasattr(st, "secrets") else ""
default_tg_chat = st.secrets.get("TG_CHAT_ID", "") if hasattr(st, "secrets") else ""

hot_list = c_hot()
PAGES = [
    "📈 TradingView K線看盤",
    "🤖 AI 隔日當沖標的(法人籌碼+進出場時間)",
    "🧪 純量價回測模型(3%停損/5%停利)",
    "🌐 全網域大數據情報中心",
    "📡 全市場主力雷達(自動回溯開市日)",
    "🔥 熱門 25 強與昨日當沖"
]

KERNEL_LIST = [
    "Laplace", "Gaussian", "Triangular", "Epanechnikov", "Logistic",
    "Log Logistic", "Cosine", "Sinc", "Quartic", "Parabolic",
    "Exponential", "Silverman", "Cauchy", "Tent", "Wave", "Power", "Morters"
]

with st.sidebar:
    st.caption(f"🕒 {get_now_tw_str()} ｜ V27.0")
    sb_mode = st.radio("🧭 功能切換", PAGES, key="nav_radio")
    if st.button("🔄 立即強制清除快取", use_container_width=True): st.cache_data.clear(); st.rerun()

    with st.expander("📲 Telegram 機器人連動設定", False):
        tg_token = st.text_input("Bot Token", value=default_tg_token, type="password", placeholder="貼上 @BotFather 給的 Token")
        tg_chat_id = st.text_input("Chat ID", value=default_tg_chat, placeholder="貼上 @userinfobot 給的數字 ID")
        if st.button("🔔 發送測試訊息到 Telegram", use_container_width=True):
            ok, msg = send_telegram_message(tg_token, tg_chat_id, f"✅ 量化看盤系統連線成功！\n時間：{get_now_tw_str()}")
            st.success(msg) if ok else st.error(msg)

    cstyle = st.radio("K線配色", ["台股（紅漲綠跌）", "美股（綠漲紅跌）"])
    preset = st.radio("🎨 主圖疊加模式", ["🌊 僅卡爾曼趨勢", "🧱 僅 LuxAlgo 訂單塊", "⚡ 雙開：卡爾曼＋訂單塊", "🛠️ 自訂"], index=2)
    with st.expander("📊 細部指標開關", False):
        cfg = {
            "mkr": st.checkbox("📈 Multi Kernel 多核回歸", True),
            "mkr_lbl": st.checkbox("🏷️ MKR Up/Down 標籤", True),
            "mkr_dev": st.checkbox("〰️ MKR 標準差上下軌", False),
            "kalman": st.checkbox("🌊 卡爾曼趨勢", ("卡爾曼" in preset) or ("雙開" in preset)),
            "kret": st.checkbox("📍 回踩訊號", True),
            "ob": st.checkbox("🧱 LuxAlgo 訂單塊", ("訂單塊" in preset) or ("雙開" in preset)),
            "zones": st.checkbox("🎯 做多進場/停利/停損線", True),
            "ema": st.checkbox("EMA 20/50/200", True),
            "vwap": st.checkbox("VWAP 成本線", True),
            "poc": st.checkbox("POC 籌碼密集區", True),
            "star": st.checkbox("★ 1~5級星標數字", True)
        }
    with st.expander("🎛️ Multi Kernel 與風控參數", False):
        mkr_kernel = st.selectbox("Kernel 核函數", KERNEL_LIST, index=0)
        mkr_bw = st.slider("MKR Bandwidth 帶寬", 5, 50, 14)
        mkr_dev = st.slider("MKR Deviation 倍數", 0.5, 4.0, 2.0, 0.25)
        max_wk_loss = st.number_input("🛑 當沖單週最大虧損(元)", 2000, 100000, 10000, 1000)
        use_be = st.checkbox("🛡️ 啟動移動保本", True)
        filter_chop = st.checkbox("🚫 過濾盤整洗盤", True)
        bt_min_sc = st.slider("進場最低分", 45, 85, 58, 2)
        k_short, k_long = st.slider("Kalman 短", 10, 100, 50), st.slider("Kalman 長", 60, 250, 150)
        piv_len, msb_z = st.slider("MSB Pivot", 3, 15, 7), st.slider("MSB Z-Score", 0.1, 2.0, 0.5, 0.1)
        max_obs, min_lv = st.slider("最大訂單塊", 2, 15, 6), st.slider("最低星級", 1, 5, 1)
        st_p, st_m = st.number_input("ST 週期", 5, 30, 10), st.slider("ST 乘數", 1.5, 5.0, 3.0, 0.5)
        vm, rs, rb, bbs = st.slider("爆量倍數", 1.0, 3.0, 1.3, 0.1), st.slider("RSI超買", 70, 90, 80, 5), st.slider("RSI超賣", 10, 35, 25, 5), st.slider("布林倍數", 1.5, 3.0, 2.0, 0.5)

top_c1, top_c2 = st.columns([4, 1])
mode = top_c1.selectbox("切換功能", PAGES, index=PAGES.index(sb_mode), label_visibility="collapsed")
if top_c2.button("⚡ 立即刷新", use_container_width=True): st.cache_data.clear(); st.rerun()

def symbol_selector(kp, idx=0):
    c1, c2 = st.columns([1.3, 1.0])
    pk = c1.selectbox("熱門股", ["✍️ 手動輸入..."] + hot_list, index=idx + 1, key=f"{kp}_s", label_visibility="collapsed")
    mn = c2.text_input("手動", value=st.session_state.get("custom_sym", ""), placeholder="手動輸入(如 NVDA/2330)", key=f"{kp}_t", label_visibility="collapsed").strip()
    return mn if mn else (pk.split()[0] if pk != "✍️ 手動輸入..." else hot_list[0].split()[0])

FIXED_SL = 0.03
FIXED_TP = 0.05
FIXED_RR = round(FIXED_TP / FIXED_SL, 2)

if "K線看盤" in mode:
    sym = symbol_selector("chart", 0); c = st.columns(3)
    tf = {"5分": "5m", "1分": "1m", "3分": "3m", "15分": "15m", "60分": "60m", "日K": "1d"}[c[0].selectbox("週期", ["5分", "1分", "3分", "15分", "60分", "日K"], label_visibility="collapsed")]
    pp = {"5日": "5d", "1日": "1d", "1月": "1mo", "3月": "3mo", "1年": "1y"}[c[1].selectbox("範圍", ["5日", "1日", "1月", "3月", "1年"], label_visibility="collapsed")]
    bars = c[2].selectbox("K數", [80, 120, 200], index=0, label_visibility="collapsed")
    if tf == "1d" and pp in ["1d", "5d"]: pp = "3mo"
    elif tf in ["1m", "3m"] and pp in ["1mo", "3mo", "1y"]: pp = "5d"
    raw, mkt, tk = c_hist(sym, tf, None, None, pp)
    if len(raw) < 2: st.error(f"查無 {sym} 資料。"); st.stop()
    df = compute_indicators(raw, mkt, tf, vm, rs, rb, bbs, min_lv, int(st_p), float(st_m), piv_len, msb_z, k_short, k_long, mkr_bw, mkr_kernel, mkr_dev)
    pdf = df.tail(bars).reset_index(drop=True)
    pdf, obs, _ = compute_luxalgo_msb_ob(pdf, piv_len, msb_z, max_obs)
    pdf, k_boxes = compute_kalman_trend_levels(pdf, k_short, k_long)
    lv = analyze_full_strategy_consensus(pdf, obs, sl_pct=FIXED_SL, tp_pct=FIXED_TP)
    lat, prv = pdf.iloc[-1], pdf.iloc[-2]
    chg = lat['close'] - prv['close']; chg_pct = (chg / prv['close'] * 100) if prv['close'] > 0 else 0
    fg = lat['FEAR_GREED']; fg_lbl = "極度貪婪" if fg >= 75 else ("貪婪" if fg >= 55 else ("極度恐懼 💀" if fg <= 25 else ("恐懼" if fg <= 45 else "中性")))
    p_col = "#f23645" if chg >= 0 else "#089981"
    st.markdown(f"<div class='tv-bar'><div><b style='font-size:1.1rem;'>{format_sym_name(tk)}</b> <span style='background:#eef2ff;color:#2962ff;padding:2px 6px;border-radius:4px;font-size:.8rem;'>{tf} ｜ SQZ爆發指數:{lv['sqz_idx']} ｜ 🔄 每10秒自動更新</span></div><div><b style='font-size:1.15rem;color:{p_col};'>{lat['close']:.2f}</b> <span style='color:{p_col};font-size:.9rem;'>({chg:+.2f} / {chg_pct:+.2f}%)</span></div><div style='font-size:.85rem;'>情緒：<b>{fg}</b> ({fg_lbl}) ｜ 更新：{get_now_tw_str()[-8:]}</div></div>", unsafe_allow_html=True)

    m = st.columns(4)
    m[0].metric("全策略研判", lv["regime"], f"多{lv['bull_cnt']}票 vs 空{lv['bear_cnt']}票")
    m[1].metric("全參數時段預測", lv["short_session"], "早盤 / 盤中 / 尾盤")
    m[2].metric("做多建議進場", f"{lv['pred_entry']}", f"POC籌碼支撐 {lv['poc']}")
    m[3].metric("停利(+5%) / 停損(-3%)", f"{lv['pred_target']} / {lv['pred_stop']}", f"第二目標 {lv['pred_tp2']}")

    sc1, sc2 = st.columns([4.5, 1])
    sc1.markdown(f"<div class='sess-bar'>⏱️ <b>全參數各時間段預測：</b>{lv['session_summary']}</div>", unsafe_allow_html=True)
    if sc2.button("📲 推播此檔訊號", use_container_width=True):
        tg_msg = f"📈 【量化看盤訊號】{format_sym_name(tk)} ({tf})\n現價：{lat['close']:.2f} ({chg_pct:+.2f}%)\n研判：{lv['regime']}\n做多進場：{lv['pred_entry']}\n停利(+5%)：{lv['pred_target']} ｜ 停損(-3%)：{lv['pred_stop']}\nSQZ爆發指數：{lv['sqz_idx']}\n{lv['session_summary']}"
        ok, res_m = send_telegram_message(tg_token, tg_chat_id, tg_msg)
        st.toast(res_m)

    st.caption(f"🔍 6大指標明細：{lv['detail']} ｜ 主圖標示：★1~5=買賣星級、◆數字=SQZMOM爆發指數、💀=極度恐懼")
    st.plotly_chart(build_tv_chart(pdf, obs, k_boxes, lv, cstyle, cfg), use_container_width=True, config={"scrollZoom": True, "displayModeBar": True, "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toImage"]})

    time.sleep(10)
    st.rerun()

elif "AI 隔日當沖標的" in mode:
    st.subheader("🤖 AI 隔日當沖標的推薦（結合最後營業日法人/自營商籌碼＋個股與ETF）")
    st.caption("📌 統一風控紀律：觸及 **-3% 嚴格停損**，達 **+5% 獲利停利**，尾盤 **13:15 前強制平倉**。")
    if st.button("🚀 立即整合最後開市日法人＆自營商數據並推算隔日當沖名單", type="primary", use_container_width=True):
        td = datetime.now(TW_TZ).date()
        with st.spinner("正在擷取最後營業日三大法人、自營商買賣超與當沖高周轉標的..."):
            bc, sc, cstat = c_chips_smart(1, td)
            dt_df, _ = c_prev_dt()
            ai_picks_df = generate_ai_nextday_daytrade_picks(bc, sc, dt_df)
        st.session_state["last_ai_picks"] = (ai_picks_df, cstat)

    if "last_ai_picks" in st.session_state:
        ai_picks_df, cstat = st.session_state["last_ai_picks"]
        st.caption(f"📊 籌碼基準：{cstat}")
        if not ai_picks_df.empty:
            st.dataframe(ai_picks_df, use_container_width=True, hide_index=True)
            if st.button("📲 一鍵推播「AI 隔日當沖精選名單」到 Telegram", use_container_width=True):
                lines = [f"🤖 【AI 隔日當沖推薦】({cstat})"]
                for _, r in ai_picks_df.head(6).iterrows():
                    lines.append(f"• {r['標的']}｜{r['隔日AI策略']}｜進:{r['參考進場價']} 利:{r['停利價(+5%)']} 損:{r['停損價(-3%)']}")
                ok, res_m = send_telegram_message(tg_token, tg_chat_id, "\n".join(lines))
                st.success(res_m) if ok else st.error(res_m)
        else:
            st.warning("目前無符合嚴格法人與量能條件之標的。")

elif "純量價回測模型" in mode:
    bt_mode = st.radio("回測模型（純技術量價，統一 -3% 停損 / +5% 停利）", ["📊 單一標的深度(固定1張+限損1萬)", "🔄 單一標的每週模擬", "💰 全市場AI海選"], horizontal=True)
    td = datetime.now(TW_TZ).date()
    if "單一標的深度" in bt_mode:
        bsym = symbol_selector("bt1", 0); c2, c3, c4 = st.columns(3)
        btf = {"日K": "1d", "60分K": "60m", "15分K": "15m", "5分K": "5m"}[c2.selectbox("週期", ["5分K", "15分K", "60分K", "日K"])]
        bper = {"近5日": "5d", "近1月": "1mo", "近3月": "3mo", "近6月": "6mo"}[c3.selectbox("區間", ["近5日", "近1月", "近3月", "近6月"])]
        bloss = c4.number_input("單週最大虧損(元)", 2000, 100000, max_wk_loss, 1000)
        if st.button(f"🚀 執行 {format_sym_name(bsym)} 回測 (-3%損 / +5%利)", type="primary", use_container_width=True):
            raw, mkt, tk = c_hist(bsym, btf, None, None, bper)
            if len(raw) > 20:
                df = compute_indicators(raw, mkt, btf, vm, rs, rb, bbs, min_lv, int(st_p), float(st_m), piv_len, msb_z, k_short, k_long, mkr_bw, mkr_kernel, mkr_dev)
                tdf, sr = run_single_stock_backtest(df, mkt, 100000, bt_min_sc, "雙向", FIXED_RR, 0.28, use_be, filter_chop, bloss, news_bias=0)
                k = st.columns(4)
                k[0].metric("總淨損益", f"{sr['總損益']:+,} 元", sr["週風控"])
                k[1].metric("勝率", sr["勝率"], f"{sr['筆數']} 筆")
                k[2].metric("風控設定", "-3% 停損 / +5% 停利")
                k[3].metric("標的", format_sym_name(tk))
                if not tdf.empty:
                    st.line_chart(tdf.set_index("出場時間")["總累計損益"], height=210)
                    st.dataframe(tdf, use_container_width=True, hide_index=True)
                else:
                    st.warning("此區間無符合進場條件之訊號。")
    elif "單一標的每週" in bt_mode:
        wsym = symbol_selector("bt2", 0); c2, c3, c4, c5 = st.columns(4)
        wsd, wed = c2.date_input("起始日", td - timedelta(days=60), max_value=td), c3.date_input("結束日", td, max_value=td)
        wmode, wcap = c4.selectbox("模式", ["當沖", "隔日沖"]), c5.number_input("隔日沖資金", 50000, 2000000, 100000, 10000)
        if st.button(f"🚀 執行 {format_sym_name(wsym)} 回測 (-3%損 / +5%利)", type="primary", use_container_width=True):
            wdf = run_weekly_single_reset_backtest(wsym, wsd.strftime("%Y-%m-%d"), (wed + timedelta(days=1)).strftime("%Y-%m-%d"), wmode, wcap, 0.28, 20, bt_min_sc, max_wk_loss, news_bias=0)
            if not wdf.empty: st.metric("累計淨損益", f"{int(wdf['淨損益'].sum()):+,} 元"); st.dataframe(wdf, use_container_width=True, hide_index=True)
    else:
        wc = st.columns(4); wsd, wed = wc[0].date_input("起始日", td - timedelta(days=30), max_value=td), wc[1].date_input("結束日", td, max_value=td)
        wmode, wcap = wc[2].selectbox("模式", ["當沖", "隔日沖"]), wc[3].number_input("隔日沖資金", 50000, 2000000, 100000, 10000)
        if st.button(f"🚀 啟動全市場 AI【{wmode}】海選回測 (-3%損 / +5%利)", type="primary", use_container_width=True):
            with st.spinner("AI 海選中..."): wdf = run_weekly_ai_auto_backtest(wsd.strftime("%Y-%m-%d"), (wed + timedelta(days=1)).strftime("%Y-%m-%d"), wmode, wcap, 0.28, 20, bt_min_sc, max_wk_loss, news_bias=0)
            if not wdf.empty: st.metric("累計淨損益", f"{int(wdf['淨損益'].sum()):+,} 元"); st.dataframe(wdf, use_container_width=True, hide_index=True)

elif "全網域大數據情報中心" in mode:
    st.subheader("🌐 全網域大數據情報中心（台股／國際外電自動繁中／多空影響預測）")
    with st.spinner("正在全網域掃描新聞並將外語自動翻譯成繁體中文..."):
        intel_rows, _, summary_txt = c_global_intel()
    ic1, ic2 = st.columns([4, 1])
    ic1.caption(f"📡 {summary_txt}")
    if ic2.button("📲 推播頭條到 TG", use_container_width=True) and intel_rows:
        top_lines = [f"🌐 【全網域大數據重點情報】"]
        for r in intel_rows[:6]:
            top_lines.append(f"[{r['時間(台灣)']}] {r['多空影響預測']}｜{r['媒體來源']}\n{r['情報標題(自動繁中)']}")
        ok, res_m = send_telegram_message(tg_token, tg_chat_id, "\n\n".join(top_lines))
        st.success(res_m) if ok else st.error(res_m)

    cat_pick = st.radio("情報分類篩選", ["全部情報", "📰 財經媒體頭條", "💬 社群 / 小道熱議", "🌐 國際與美股風向"], horizontal=True)
    if intel_rows:
        idf = pd.DataFrame(intel_rows)
        if cat_pick != "全部情報":
            idf = idf[idf["情報分類"] == cat_pick]
        st.dataframe(
            idf[["時間(台灣)", "媒體來源", "情報分類", "多空影響預測", "情報標題(自動繁中)", "連結"]],
            column_config={"連結": st.column_config.LinkColumn("原文連結", display_text="開啟閱讀")},
            use_container_width=True, hide_index=True
        )
    else:
        st.info("目前暫無抓取到最新網路情報，請點擊右上角「立即刷新」重試。")

elif "主力雷達" in mode:
    td = datetime.now(TW_TZ).date(); fc1, fc2 = st.columns([1.4, 1.0])
    plbl = fc1.radio("統計週期", ["📅 指定日單日", "📆 往前一週(5交易日)", "🗓️ 往前一個月(20交易日)"], horizontal=True)
    edp = fc2.date_input("歷史截止基準日（遇假日將自動回溯最近開市日）", td, min_value=td - timedelta(days=365), max_value=td)
    dcnt = 1 if "單日" in plbl else (5 if "一週" in plbl else 20)
    with st.spinner("正在回溯最近開市日之三大法人與自營商歷史籌碼..."):
        bc, sc, cstat = c_chips_smart(dcnt, edp)
    st.caption(f"📊 {cstat}")
    if not bc.empty or not sc.empty:
        rc = st.columns([1.0, 1.0, 1.5]); rtf, rlv = rc[0].selectbox("週期", ["15m", "60m", "5m"]), rc[1].slider("最低級數", 1, 5, 3)
        if rc[2].button("📡 掃描主力重倉股訊號 (-3%損/+5%利)", type="primary", use_container_width=True):
            syms = list(dict.fromkeys((bc["代號"].tolist() if not bc.empty else []) + (sc["代號"].tolist() if not sc.empty else [])))
            with st.spinner("掃描中..."): rdf = scan_realtime_swing_signals(syms[:25], rtf, rlv)
            st.dataframe(rdf, use_container_width=True, hide_index=True) if not rdf.empty else st.info("目前無達標標的。")
        cl, cr = st.columns(2)
        cl.markdown("#### 🟡 買超前 25 強"); cl.dataframe(bc.drop(columns=["代號"], errors="ignore"), use_container_width=True, hide_index=True)
        cr.markdown("#### ⚪ 賣超前 25 強"); cr.dataframe(sc.drop(columns=["代號"], errors="ignore"), use_container_width=True, hide_index=True)
    else:
        st.warning(cstat)

else:
    st_type = st.radio("排行榜", ["⚡ 昨日當沖最多(含法人/自營)", "🔥 盤中成交量前 25 強", "🚀 盤中漲幅前 25 強"], horizontal=True)
    if "昨日當沖" in st_type:
        dt_df, dt_stat = c_prev_dt(); st.caption(f"📊 {dt_stat}")
        if not dt_df.empty:
            st.dataframe(dt_df.drop(columns=["代號"]), use_container_width=True, hide_index=True)
            pk = st.selectbox("帶入 K 線看盤", dt_df["標的名稱"].tolist())
            if st.button("📈 帶入看盤", use_container_width=True): st.session_state["custom_sym"] = pk.split()[0]; st.success(f"已設定 {pk}，請切換至「📈 TradingView K線看盤」！")
    else:
        t25, ft = c_top25("volume" if "成交量" in st_type else "gainer"); st.caption(f"🕒 {ft}")
        if not t25.empty:
            st.dataframe(t25.drop(columns=["代號"]), use_container_width=True, hide_index=True)
            pk2 = st.selectbox("帶入 K 線分析", t25["標的名稱"].tolist())
            if st.button("📈 帶入看盤", use_container_width=True): st.session_state["custom_sym"] = pk2.split()[0]; st.success(f"已設定 {pk2}，請切換至「📈 TradingView K線看盤」！")
