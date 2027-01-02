from datetime import datetime, timedelta, timezone
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from streamlit_lightweight_charts import renderLightweightCharts
import pytz
from apscheduler.schedulers.background import BackgroundScheduler

import quant_data as qd
import quant_engine as qe

TW_TZ = timezone(timedelta(hours=8))

st.set_page_config(page_title="POPCO V2 全球量化戰情室", layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
.stApp { background-color: #ffffff; color: #0f172a; }
[data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; }
.compact-strip { background: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid #2563eb; border-radius: 8px; padding: 7px 12px; margin-bottom: 8px; font-size: 0.84rem; line-height: 1.6; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.strip-pill { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 2px 8px; font-weight: 600; color: #1e293b; }
.diamond-bull { background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%); border-left: 6px solid #e11d48; border: 1px solid #fecdd3; border-radius: 10px; padding: 11px 15px; margin-bottom: 10px; line-height: 1.65; }
.diamond-bear { background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%); border-left: 6px solid #16a34a; border: 1px solid #bbf7d0; border-radius: 10px; padding: 11px 15px; margin-bottom: 10px; line-height: 1.65; }
.diamond-neutral { background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%); border-left: 6px solid #64748b; border: 1px solid #cbd5e1; border-radius: 10px; padding: 11px 15px; margin-bottom: 10px; line-height: 1.65; }
.diamond-title { font-size: 1.1rem; font-weight: 800; letter-spacing: 0.3px; margin-bottom: 3px; }
.kpi-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 10px; }
.kpi-card { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px; }
.kpi-label { font-size: 0.74rem; color: #64748b; margin-bottom: 2px; font-weight: 600; }
.kpi-val { font-size: 0.93rem; font-weight: 700; color: #0f172a; word-break: break-word; line-height: 1.3; }
.fund4-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 10px 0 12px 0; }
.fund4-card { background: #f8fafc; border: 1px solid #cbd5e1; border-top: 3px solid #2563eb; border-radius: 8px; padding: 8px 11px; }
.fund4-title { font-size: 0.76rem; color: #475569; font-weight: 700; margin-bottom: 2px; }
.fund4-val { font-size: 0.95rem; font-weight: 800; color: #0f172a; }
.fund4-desc { font-size: 0.75rem; color: #64748b; margin-top: 2px; }
@media (max-width: 768px) { .block-container { padding: 0.6rem 0.45rem 1.8rem 0.45rem !important; } h1 { font-size: 1.22rem !important; } .kpi-grid, .fund4-grid { grid-template-columns: repeat(2, 1fr); } }
</style>""", unsafe_allow_html=True)

DEFAULT_WATCHLIST = [
    {"name": "台積電", "code": "2330", "query": "2330 台積電", "market": "TW"},
    {"name": "欣興", "code": "3037", "query": "3037 欣興", "market": "TW"},
    {"name": "資通", "code": "2471", "query": "2471 資通", "market": "TW"},
    {"name": "鴻海", "code": "2317", "query": "2317 鴻海", "market": "TW"},
    {"name": "緯創", "code": "3231", "query": "3231 緯創", "market": "TW"},
    {"name": "輝達", "code": "NVDA", "query": "NVDA 輝達", "market": "US"},
    {"name": "特斯拉", "code": "TSLA", "query": "TSLA 特斯拉", "market": "US"},
    {"name": "禮來(生技)", "code": "LLY", "query": "LLY 禮來", "market": "US"},
]

if "watchlist" not in st.session_state: st.session_state["watchlist"] = DEFAULT_WATCHLIST.copy()
if "active_query_tw" not in st.session_state: st.session_state["active_query_tw"] = "2330 台積電"
if "active_query_us" not in st.session_state: st.session_state["active_query_us"] = "NVDA 輝達"

col_t1, col_t2 = st.columns([4.2, 1])
with col_t1: st.title("🚀 POPCO V2 — 零延遲雙態量化戰情室")
with col_t2:
    if st.button("⚡ 即時同步刷新", use_container_width=True):
        qd.clear_all_market_caches()
        st.rerun()

@st.cache_resource
def start_scheduler():
    try:
        scheduler = BackgroundScheduler(timezone=pytz.timezone('Asia/Taipei'))
        scheduler.add_job(qe.job_0830, 'cron', day_of_week='mon-fri', hour=8, minute=30, id='job_0830', replace_existing=True)
        scheduler.add_job(qe.job_0930, 'cron', day_of_week='mon-fri', hour=9, minute=30, id='job_0930', replace_existing=True)
        scheduler.add_job(qe.job_1530, 'cron', day_of_week='mon-fri', hour=15, minute=30, id='job_1530', replace_existing=True)
        if not scheduler.running: scheduler.start()
        return scheduler
    except Exception: return None

start_scheduler()

with st.sidebar:
    st.header("⏱️ 盤中看盤局部自動刷新")
    auto_refresh = st.toggle("🔄 盤中自動跳動 (每 15 秒)", value=True, help="採用局部刷新技術，僅更新 K 線與報價區塊，整頁不閃爍、不重置縮放比例")

    st.divider()
    st.header("🌐 市場別獨立切換（台美股分流）")
    market_mode = st.radio("選擇獨立看盤市場", ["🇹🇼 台股 K線戰情 (TWSE/TPEx)", "🇺🇸 美股 K線戰情 (NYSE/NASDAQ)"], index=0)
    is_tw_mode = market_mode.startswith("🇹🇼")
    active_key = "active_query_tw" if is_tw_mode else "active_query_us"

    st.divider()
    st.header("🔍 股票搜尋與自選清單")
    ph_txt = "如：資通、2330、1795 美時..." if is_tw_mode else "如：NVDA、TSLA、LLY、輝達..."
    sb_search = st.text_input("輸入名稱或代號直接查詢", placeholder=ph_txt, key="sb_unified_search").strip()

    c_add1, c_add2 = st.columns(2)
    with c_add1:
        if st.button("🔎 立即查詢", use_container_width=True) and sb_search:
            st.session_state[active_key] = sb_search
            st.rerun()
    with c_add2:
        if st.button("➕ 加入自選", use_container_width=True):
            target_q = sb_search if sb_search else st.session_state[active_key]
            lbl, sym = qd.resolve_free_query(target_q, force_market="TW" if is_tw_mode else "US")
            code_clean = sym.replace(".TW", "").replace(".TWO", "")
            name_clean = lbl.replace(code_clean, "").replace("(", "").replace(")", "").strip() or code_clean
            mkt_tag = "TW" if (str(sym).endswith((".TW", ".TWO")) or code_clean.isdigit()) else "US"
            if not any(item["code"] == code_clean for item in st.session_state["watchlist"]):
                st.session_state["watchlist"].append({"name": name_clean, "code": code_clean, "query": lbl, "market": mkt_tag})
            st.session_state[active_key] = lbl
            st.rerun()

    # 每日高機率上漲潛力股（支援產業別細項分類）
    st.markdown(f"**🎯 每日高機率上漲潛力股（{'台股' if is_tw_mode else '美股'}）**")
    all_daily_picks = qd.get_daily_high_prob_picks(is_tw=is_tw_mode, top_n=40)
    if is_tw_mode and all_daily_picks:
        sec_counts = {}
        for item in all_daily_picks:
            s_name = item.get("sector", "其他類股")
            sec_counts[s_name] = sec_counts.get(s_name, 0) + 1
        sec_options = ["🌐 全部產業 (綜合前5名)"] + [f"{s} ({cnt}檔)" for s, cnt in sec_counts.items()]
        sel_sec_label = st.selectbox("📂 依產業別篩選潛力股", sec_options, index=0, key="sb_pick_sector_filter")
        if sel_sec_label.startswith("🌐"):
            shown_picks = all_daily_picks[:5]
        else:
            target_sec = sel_sec_label.rsplit(" (", 1)[0]
            shown_picks = [p for p in all_daily_picks if p.get("sector") == target_sec][:5]
    else:
        shown_picks = all_daily_picks[:5]

    for p_idx, pk in enumerate(shown_picks):
        sec_tag = f"[{pk['sector']}] " if (is_tw_mode and pk.get("sector")) else ""
        if st.button(f"🔥 {pk['name']} ({pk['code']})｜{sec_tag}{pk['reason']}", key=f"dpick_{is_tw_mode}_{p_idx}_{pk['code']}", use_container_width=True):
            if not any(item["code"] == pk["code"] for item in st.session_state["watchlist"]):
                st.session_state["watchlist"].append({"name": pk["name"], "code": pk["code"], "query": pk["query"], "market": "TW" if is_tw_mode else "US"})
            st.session_state[active_key] = pk["query"]
            st.rerun()

    st.caption(f"📌 我的{'台股' if is_tw_mode else '美股'}自選清單：")
    for idx, item in enumerate(st.session_state["watchlist"]):
        item_mkt = item.get("market", "TW" if str(item["code"]).isdigit() else "US")
        if (is_tw_mode and item_mkt != "TW") or ((not is_tw_mode) and item_mkt != "US"): continue
        wc1, wc2 = st.columns([4.2, 1])
        is_curr = item["code"] in st.session_state[active_key].upper()
        with wc1:
            if st.button(f"{'📍' if is_curr else '📈'} {item['name']} ({item['code']})", key=f"wl_sel_{idx}_{item['code']}", use_container_width=True):
                st.session_state[active_key] = item["query"]
                st.rerun()
        with wc2:
            if st.button("🗑️", key=f"wl_del_{idx}_{item['code']}", help="刪除此自選"):
                st.session_state["watchlist"] = [w for w in st.session_state["watchlist"] if w["code"] != item["code"]]
                st.rerun()

    st.divider()
    st.header("📐 TradingView 圖層控制")
    show_diamonds = st.checkbox("🚀起漲 / 🔻轉弱 / 菱形標記", value=True)
    show_st10 = st.checkbox("Supertrend 短線 (10)", value=True)
    show_st50 = st.checkbox("Supertrend 中波段 (50)", value=True)
    show_st100 = st.checkbox("Supertrend 長趨勢 (100)", value=False)
    show_kr = st.checkbox("Epanechnikov 核回歸線", value=True)
    show_smc_struct = st.checkbox("SMC 結構與訂單塊支撐壓力", value=True)

    st.divider()
    st.header("📲 Telegram 推播設定")
    manual_token = st.text_input("Bot Token", type="password", placeholder="123456:ABC-DEF...")
    manual_chat_id = st.text_input("Chat ID", placeholder="-100123456789")
    if st.button("測試【08:30 盤前早報】", use_container_width=True):
        ok, msg = qe.job_0830(manual_token, manual_chat_id); st.success(msg) if ok else st.error(msg)
    if st.button("測試【09:30 盤中動能】", use_container_width=True):
        ok, msg = qe.job_0930(manual_token, manual_chat_id); st.success(msg) if ok else st.error(msg)
    if st.button("測試【15:30 盤後法人】", use_container_width=True):
        ok, msg = qe.job_1530(manual_token, manual_chat_id); st.success(msg) if ok else st.error(msg)

display_label, yf_symbol = qd.resolve_free_query(st.session_state[active_key], force_market="TW" if is_tw_mode else "US")
is_tw_market = str(yf_symbol).endswith((".TW", ".TWO")) or str(yf_symbol).isdigit()

c_hdr, c_per, c_int = st.columns([2.4, 1, 1.1])
with c_hdr:
    st.markdown(f"### 📌 目前檢視標的（{'🇹🇼 台股' if is_tw_market else '🇺🇸 美股'}）：`{display_label}` (`{yf_symbol}`)")
with c_per:
    period = st.selectbox("📅 K線區間", ["5d", "1mo", "3mo", "6mo", "1y", "2y"], index=3)
with c_int:
    interval_map = {"日線 (1d)": "1d", "週線 (1wk)": "1wk", "60分鐘 (60m)": "60m", "30分鐘 (30m)": "30m", "15分鐘 (15m)": "15m", "5分鐘 (5m)": "5m"}
    interval = interval_map[st.selectbox("⏱️ 時間分段", list(interval_map.keys()), index=0)]

def _build_lightweight_charts(df, interval_str, smc_full, opts):
    df_c = df.copy().dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df_c = df_c[~df_c.index.duplicated(keep="last")].sort_index()
    is_intraday = interval_str not in ["1d", "1wk"]
    times = [int((pd.Timestamp(t) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")) for t in df_c.index] if is_intraday else [pd.Timestamp(t).strftime("%Y-%m-%d") for t in df_c.index]

    candles, volumes, sqz_bars, markers = [], [], [], []
    st10_up, st10_dn, st50_up, st50_dn, st100_up, st100_dn, kr_line = [], [], [], [], [], [], []
    last_marker_idx, BULL_C, BEAR_C = -99, "#ef5350", "#26a69a"

    for i in range(len(df_c)):
        t_val = times[i]
        o_v, h_v, l_v, c_v, v_v = float(df_c["Open"].iloc[i]), float(df_c["High"].iloc[i]), float(df_c["Low"].iloc[i]), float(df_c["Close"].iloc[i]), float(df_c["Volume"].iloc[i])
        candles.append({"time": t_val, "open": o_v, "high": h_v, "low": l_v, "close": c_v})
        volumes.append({"time": t_val, "value": v_v, "color": "rgba(239, 83, 80, 0.55)" if c_v >= o_v else "rgba(38, 166, 154, 0.55)"})
        sqz_v = float(df_c["SQZ_Val"].iloc[i]) if ("SQZ_Val" in df_c.columns and not pd.isna(df_c["SQZ_Val"].iloc[i])) else 0.0
        sqz_c = str(df_c["SQZ_Color"].iloc[i]) if ("SQZ_Color" in df_c.columns and not pd.isna(df_c["SQZ_Val"].iloc[i])) else "rgba(148, 163, 184, 0.2)"
        sqz_bars.append({"time": t_val, "value": sqz_v, "color": sqz_c})

        if opts["st10"]:
            if not pd.isna(df_c["ST10_Up"].iloc[i]): st10_up.append({"time": t_val, "value": float(df_c["ST10_Up"].iloc[i])})
            if not pd.isna(df_c["ST10_Dn"].iloc[i]): st10_dn.append({"time": t_val, "value": float(df_c["ST10_Dn"].iloc[i])})
        if opts["st50"]:
            if not pd.isna(df_c["ST50_Up"].iloc[i]): st50_up.append({"time": t_val, "value": float(df_c["ST50_Up"].iloc[i])})
            if not pd.isna(df_c["ST50_Dn"].iloc[i]): st50_dn.append({"time": t_val, "value": float(df_c["ST50_Dn"].iloc[i])})
        if opts["st100"]:
            if not pd.isna(df_c["ST100_Up"].iloc[i]): st100_up.append({"time": t_val, "value": float(df_c["ST100_Up"].iloc[i])})
            if not pd.isna(df_c["ST100_Dn"].iloc[i]): st100_dn.append({"time": t_val, "value": float(df_c["ST100_Dn"].iloc[i])})
        if opts["kr"] and not pd.isna(df_c["Kernel_MA"].iloc[i]): kr_line.append({"time": t_val, "value": float(df_c["Kernel_MA"].iloc[i])})

        if opts["diamonds"]:
            rk = int(df_c["Rocket_Signal"].iloc[i]) if "Rocket_Signal" in df_c.columns else 0
            dv = int(df_c["Plot_Diamond"].iloc[i]) if "Plot_Diamond" in df_c.columns else 0
            if (rk != 0 or dv != 0) and (i == len(df_c) - 1 or (i - last_marker_idx >= 5)):
                if rk == 1:
                    markers.append({"time": t_val, "position": "belowBar", "color": "#e11d48", "shape": "arrowUp", "text": f"🚀起漲{f' Lv.{dv}' if dv > 0 else ''}"}); last_marker_idx = i
                elif rk == -1:
                    markers.append({"time": t_val, "position": "aboveBar", "color": "#16a34a", "shape": "arrowDown", "text": f"🔻轉弱{f' Lv.{abs(dv)}' if dv < 0 else ''}"}); last_marker_idx = i
                elif dv > 0:
                    markers.append({"time": t_val, "position": "belowBar", "color": "#e11d48", "shape": "arrowUp", "text": f"♦Lv.{dv}"}); last_marker_idx = i
                elif dv < 0:
                    markers.append({"time": t_val, "position": "aboveBar", "color": "#16a34a", "shape": "arrowDown", "text": f"❇Lv.{abs(dv)}"}); last_marker_idx = i

    main_series = [{"type": "Candlestick", "data": candles, "options": {"upColor": BULL_C, "downColor": BEAR_C, "borderVisible": False, "wickUpColor": BULL_C, "wickDownColor": BEAR_C}, "markers": markers}]
    if opts["kr"] and kr_line: main_series.append({"type": "Line", "data": kr_line, "options": {"color": "#2563eb", "lineWidth": 2, "title": "核回歸線"}})
    if opts["st10"]:
        if st10_up: main_series.append({"type": "Line", "data": st10_up, "options": {"color": "#dc2626", "lineWidth": 1, "lineStyle": 0, "title": "ST10多"}})
        if st10_dn: main_series.append({"type": "Line", "data": st10_dn, "options": {"color": "#16a34a", "lineWidth": 1, "lineStyle": 0, "title": "ST10空"}})
    if opts["st50"]:
        if st50_up: main_series.append({"type": "Line", "data": st50_up, "options": {"color": "#ea580c", "lineWidth": 2, "lineStyle": 2, "title": "ST50多"}})
        if st50_dn: main_series.append({"type": "Line", "data": st50_dn, "options": {"color": "#0d9488", "lineWidth": 2, "lineStyle": 2, "title": "ST50空"}})
    if opts["st100"]:
        if st100_up: main_series.append({"type": "Line", "data": st100_up, "options": {"color": "#991b1b", "lineWidth": 2, "lineStyle": 1, "title": "ST100多"}})
        if st100_dn: main_series.append({"type": "Line", "data": st100_dn, "options": {"color": "#15803d", "lineWidth": 2, "lineStyle": 1, "title": "ST100空"}})

    if opts["smc"] and smc_full:
        for st_item in smc_full.get("structures", [])[-4:]:
            s_i, e_i = st_item["start_idx"], st_item["end_idx"]
            if 0 <= s_i < len(times) and 0 <= e_i < len(times) and s_i < e_i:
                main_series.append({"type": "Line", "data": [{"time": times[s_i], "value": st_item["price"]}, {"time": times[e_i], "value": st_item["price"]}], "options": {"color": "#dc2626" if st_item["bias"] == 1 else "#16a34a", "lineWidth": 1, "lineStyle": 2, "lastValueVisible": False, "priceLineVisible": False}})
        for ob in (smc_full.get("swing_obs", []) + smc_full.get("internal_obs", []))[-2:]:
            s_i = ob["start_idx"]
            if 0 <= s_i < len(times) - 1:
                ob_col = "rgba(225, 29, 72, 0.55)" if ob["bias"] == 1 else "rgba(22, 163, 74, 0.55)"
                main_series.append({"type": "Line", "data": [{"time": times[s_i], "value": ob["top"]}, {"time": times[-1], "value": ob["top"]}], "options": {"color": ob_col, "lineWidth": 1, "lineStyle": 1, "lastValueVisible": False, "priceLineVisible": False}})
                main_series.append({"type": "Line", "data": [{"time": times[s_i], "value": ob["bottom"]}, {"time": times[-1], "value": ob["bottom"]}], "options": {"color": ob_col, "lineWidth": 1, "lineStyle": 1, "lastValueVisible": False, "priceLineVisible": False}})

    main_layout = {"layout": {"textColor": "#1e293b", "background": {"type": "solid", "color": "#ffffff"}}, "grid": {"vertLines": {"color": "#f1f5f9"}, "horzLines": {"color": "#f1f5f9"}}, "crosshair": {"mode": 1}, "timeScale": {"timeVisible": is_intraday, "secondsVisible": False, "borderColor": "#cbd5e1", "rightOffset": 8, "barSpacing": 9}, "rightPriceScale": {"borderColor": "#cbd5e1", "minimumWidth": 65, "scaleMargins": {"top": 0.24, "bottom": 0.24}}}
    sub_layout = {"layout": {"textColor": "#1e293b", "background": {"type": "solid", "color": "#ffffff"}}, "grid": {"vertLines": {"color": "#f1f5f9"}, "horzLines": {"color": "#f1f5f9"}}, "crosshair": {"mode": 1}, "timeScale": {"timeVisible": is_intraday, "secondsVisible": False, "borderColor": "#cbd5e1", "rightOffset": 8, "barSpacing": 9}, "rightPriceScale": {"borderColor": "#cbd5e1", "minimumWidth": 65}}
    return [
        {"chart": {**main_layout, "height": 480}, "series": main_series},
        {"chart": {**sub_layout, "height": 115}, "series": [{"type": "Histogram", "data": volumes, "options": {"priceFormat": {"type": "volume"}, "title": "成交量"}}]},
        {"chart": {**sub_layout, "height": 135}, "series": [{"type": "Histogram", "data": sqz_bars, "options": {"title": "SQZ擠壓動能(紅漲綠跌)"}}]}
    ]

tab1, tab2, tab3, tab4 = st.tabs(["📊 POPCO V2 綜合戰情室", "⚡ AI 自由資金當沖回測", "🔥 昨日當沖排行", "🏦 上市櫃三大法人雷達"])

with tab1:
    now_tw = datetime.now(TW_TZ)
    wd, hm = now_tw.weekday(), now_tw.hour * 100 + now_tw.minute
    in_session = (is_tw_market and wd < 5 and 900 <= hm <= 1335) or ((not is_tw_market) and ((wd < 5 and hm >= 2130) or (1 <= wd <= 5 and hm <= 500)))
    frag_interval = "15s" if (auto_refresh and in_session) else None

    @st.fragment(run_every=frag_interval)
    def render_war_room_live():
        df, meta = qd.fetch_popco_v2_model(yf_symbol, period=period, interval=interval)
        if df is not None and meta is not None and "error" not in meta:
            p_info, cards, f_info = meta['popco'], meta['summary_cards'], meta.get('fundamental_info', {})
            smc_full = qe.compute_luxalgo_smc_full(df)
            last, prev_c = df.iloc[-1], df['Close'].iloc[-2]
            chg_pct = ((last['Close'] - prev_c) / prev_c) * 100
            chg_color = "#dc2626" if chg_pct >= 0 else "#16a34a"

            pills = [f"<span class='strip-pill'>⚡ {meta.get('sync_source', '官方同步')} ({meta.get('latest_date', '')})</span>"]
            mkt_8, breadth = {}, None
            if is_tw_market:
                mkt_8, breadth = qe.get_market_8_signals(), qd.fetch_market_breadth_and_sectors("")
                if mkt_8.get("curr"): pills.append(f"<span class='strip-pill'>🧭 加權 {mkt_8['curr']} ({mkt_8['chg_pct']:+.2f}%)｜{mkt_8.get('advice', '')} ({mkt_8.get('score', 0):+d}分)</span>")
                if breadth and breadth.get("total_cnt", 0) > 0: pills.append(f"<span class='strip-pill'>📊 <span style='color:#dc2626;'>漲 {breadth['up_cnt']}(停{breadth['limit_up_cnt']})</span> / <span style='color:#16a34a;'>跌 {breadth['dn_cnt']}(停{breadth['limit_dn_cnt']})</span></span>")
            if auto_refresh and in_session: pills.append(f"<span class='strip-pill' style='color:#16a34a;'>🟢 盤中即時跳動中 ({datetime.now(TW_TZ).strftime('%H:%M:%S')})</span>")
            st.markdown(f"<div class='compact-strip'>{''.join(pills)}</div>", unsafe_allow_html=True)

            if is_tw_market:
                up_sec_df = breadth["up_sectors"] if (breadth and isinstance(breadth.get("up_sectors"), pd.DataFrame)) else pd.DataFrame()
                dn_sec_df = breadth["dn_sectors"] if (breadth and isinstance(breadth.get("dn_sectors"), pd.DataFrame)) else pd.DataFrame()
                total_sec_cnt = len(up_sec_df) + len(dn_sec_df)
                with st.expander(f"🏭 展開大盤 8 大燈號明細 & 台股全產業輪動排行（共 {total_sec_cnt} 個產業）", expanded=False):
                    if mkt_8 and mkt_8.get("signals"):
                        st.markdown(f"**大盤 8 大方向燈號（5分K KD: K{mkt_8.get('k', '-')} / D{mkt_8.get('d', '-')}）：** " + " ｜ ".join([f"{'🔴' if ok else '⚪'} {name}" for name, ok in mkt_8["signals"]]))
                    else:
                        st.info("📡 大盤 8 大方向燈號：目前為休市時段或官方盤中 5分K 尚未開盤，開盤後自動更新即時燈號。")
                    if total_sec_cnt > 0:
                        cs1, cs2 = st.columns(2)
                        with cs1:
                            st.markdown(f"##### 🔴 上漲產業別（共 {len(up_sec_df)} 個）")
                            if not up_sec_df.empty: st.dataframe(up_sec_df, use_container_width=True, hide_index=True)
                        with cs2:
                            st.markdown(f"##### 🟢 下跌產業別（共 {len(dn_sec_df)} 個）")
                            if not dn_sec_df.empty: st.dataframe(dn_sec_df, use_container_width=True, hide_index=True)
                    else:
                        st.warning("⚠️ 證交所/櫃買中心全市場產業行情快照連線逾時，請點擊右上角「⚡ 即時同步刷新」重試。")

            for warn in meta.get("safety_warnings", []): st.warning(warn)

            card_class = "diamond-bull" if p_info['side'] == "BULL" else ("diamond-bear" if p_info['side'] == "BEAR" else "diamond-neutral")
            st.markdown(f"<div class='{card_class}'><div class='diamond-title'>{p_info['strength_title']}</div>🎯 <b>操作區間參考：</b><code>{p_info['entry']}</code> ｜ ✅ <b>動態停利目標：</b><code>{p_info['tp']}</code> ｜ 🛑 <b>ATR 移動停損：</b><code>{p_info['sl']}</code> ｜ 💎 <b>基本面與估值：</b><code>{meta.get('pe_status', '')}</code></div>", unsafe_allow_html=True)

            st.markdown(f"<div class='kpi-grid'><div class='kpi-card'><div class='kpi-label'>最新報價 ({meta.get('latest_date', '')})</div><div class='kpi-val'>{last['Close']:.2f} <span style='color:{chg_color}; font-size:0.82rem;'>({chg_pct:+.2f}%)</span></div></div><div class='kpi-card'><div class='kpi-label'>ST 多空共振 (10/50/100)</div><div class='kpi-val'>{cards['st']}</div></div><div class='kpi-card'><div class='kpi-label'>Epanechnikov 核回歸</div><div class='kpi-val'>{cards['kernel']}</div></div><div class='kpi-card'><div class='kpi-label'>轉折型態 & 均量比</div><div class='kpi-val'>{meta.get('rev_tag', '無')} ({meta.get('vol_ratio', 1.0)}x)</div></div><div class='kpi-card'><div class='kpi-label'>LazyBear 擠壓動能</div><div class='kpi-val'>{cards['sqz']}</div></div></div>", unsafe_allow_html=True)

            lw_charts = _build_lightweight_charts(df, interval, smc_full, {"diamonds": show_diamonds, "st10": show_st10, "st50": show_st50, "st100": show_st100, "kr": show_kr, "smc": show_smc_struct})
            renderLightweightCharts(lw_charts, key=f"tv_chart_{yf_symbol}_{interval}_{period}")

            pe_v, dy_v, fair_v = f_info.get("pe", 0.0), f_info.get("dy", 0.0), f_info.get("fair_price", 0.0)
            pe_str = f"PE {pe_v:.1f}x" if pe_v > 0 else "動態校準"
            fair_disp = f"合理價 {fair_v:.2f} ({f_info.get('fair_tag', '')})" if fair_v > 0 else "合理價動態校準"
            dy_str = f"殖利率 {dy_v:.2f}%" if dy_v > 0 else "尚未公布/不配息"
            dy_note = "✅ 高息護體抗震 (≥4%)" if dy_v >= 4.0 else ("穩健配息水準" if dy_v > 0 else "成長型資本保留")
            st.markdown(f"<div class='fund4-grid'><div class='fund4-card'><div class='fund4-title'>1. 低 PE 保護 & 合理股價</div><div class='fund4-val'>{pe_str} ｜ 合理價 {fair_v:.2f}</div><div class='fund4-desc'>{fair_disp}｜PB {f_info.get('pb', 0.0):.2f}</div></div><div class='fund4-card'><div class='fund4-title'>2. 盈餘與營收成長動能</div><div class='fund4-val'>營收YoY {f_info.get('rev_yoy', 0.0):+.1f}% ｜ EPS {f_info.get('eps_ttm', 0.0):.2f}</div><div class='fund4-desc'>獲利成長 {f_info.get('earn_growth', 0.0):+.1f}%（排除價值陷阱）</div></div><div class='fund4-card'><div class='fund4-title'>3. 現金殖利率防禦力</div><div class='fund4-val'>{dy_str}</div><div class='fund4-desc'>{dy_note}</div></div><div class='fund4-card'><div class='fund4-title'>4. 戴維斯雙擊量化總評</div><div class='fund4-val'>{f_info.get('davis_score', 60)} 分</div><div class='fund4-desc'>{f_info.get('davis_tag', '估值中性')}</div></div></div>", unsafe_allow_html=True)

            col_u1, col_u2 = st.columns([1, 2.3])
            with col_u1:
                u_scores = meta.get("unified_scores", {})
                if u_scores:
                    cats, vals = list(u_scores.keys()), list(u_scores.values())
                    line_c = '#e11d48' if p_info['side'] == "BULL" else ('#16a34a' if p_info['side'] == "BEAR" else '#64748b')
                    fill_c = 'rgba(225, 29, 72, 0.20)' if p_info['side'] == "BULL" else ('rgba(22, 163, 74, 0.20)' if p_info['side'] == "BEAR" else 'rgba(100, 116, 139, 0.20)')
                    radar_fig = go.Figure(data=go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], fill='toself', fillcolor=fill_c, line=dict(color=line_c, width=2.2)))
                    radar_fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False, height=275, margin=dict(l=35, r=35, t=35, b=20), title=dict(text=f"POPCO V2 六維度評分：{meta.get('unified_total', 0)} 分", font=dict(size=14)))
                    st.plotly_chart(radar_fig, use_container_width=True, config={"displayModeBar": False})
            with col_u2:
                st.markdown("#### 📋 POPCO V2 六維度與戴維斯雙擊解析總表（趨勢確立）")
                st.dataframe(pd.DataFrame(meta['model_list']), use_container_width=True, hide_index=True)

            st.markdown("#### 🚀 雙模型交叉篩選：潛力上漲產業別雷達（低PE安全邊際 × POPCO V2 動能轉強）")
            st.dataframe(qd.get_dual_model_potential_sectors(breadth), use_container_width=True, hide_index=True)
        else:
            st.warning(f"無法載入 `{st.session_state[active_key]}`：{meta.get('error', '查無有效行情資料') if isinstance(meta, dict) else '查無有效行情資料'}")

    render_war_room_live()

with tab2:
    st.subheader(f"⚡ {display_label} — AI 自由資金配置當沖回測（整張 1,000 股自動資金匹配）")
    c_bt1, c_bt2, c_bt3, c_bt4 = st.columns([1.4, 1, 1, 1])
    bt_mode = "real_intraday" if c_bt1.selectbox("模擬引擎模式", ["A. 真實歷史 5分K 順序撮合（無未來函數）", "B. 蒙地卡羅隨機路徑壓力測試"]).startswith("A.") else "monte_carlo"
    trades_per_day = c_bt2.number_input("壓力測試每日次數", min_value=100, max_value=500, value=100, step=20)
    fee_disc = c_bt3.slider("券商手續費折數", 0.10, 1.00, 0.28, 0.02)
    bt_period = c_bt4.selectbox("模擬回測區間", ["5d", "1mo", "3mo"], index=1)

    trades_df, day_df, bt_sum = qe.run_daily_100_trades_backtest(yf_symbol, period=bt_period, daily_capital=0, trades_per_day=int(trades_per_day), fee_discount=fee_disc, mode=bt_mode)
    if trades_df is not None and not trades_df.empty and "錯誤" not in bt_sum:
        st.info(f"🧠 **引擎模式**：{bt_sum.get('回測模式', '')} ｜ AI 依標的股價自由配置資金（平均單日配置 **{bt_sum.get('實際匹配本金', 0):,} 元**）")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("交易天數", f"{bt_sum['回測天數']} 天"); s2.metric("累計成交筆數", f"{bt_sum['總模擬筆數']:,} 筆"); s3.metric("整體當沖勝率", bt_sum['總體勝率']); s4.metric("累計總淨利", f"${bt_sum['累計總淨利']:,}"); s5.metric("最佳單日淨利", f"${bt_sum['最佳單日淨利']:,}")
        st.markdown("#### 📅 每日結算總表")
        st.dataframe(day_df.iloc[::-1], use_container_width=True, hide_index=True)
        st.markdown(f"#### 🧾 逐筆當沖成交明細（共 {len(trades_df):,} 筆）")
        sel_day = st.selectbox("選擇查看特定交易日明細", day_df['交易日'].iloc[::-1].tolist())
        st.dataframe(trades_df[trades_df['交易日'] == sel_day], use_container_width=True, hide_index=True)
    else:
        st.warning(bt_sum.get("錯誤", "目前無符合進場條件的當沖訊號或歷史分K不足。") if isinstance(bt_sum, dict) else "無資料")

with tab3:
    st.subheader("🔥 前一交易日熱門個股 & ETF 當沖損益排行")
    rank_df = qe.get_yesterday_daytrade_ranking()
    if not rank_df.empty: st.dataframe(rank_df, use_container_width=True, hide_index=True)

with tab4:
    col_h1, col_h2, col_h3 = st.columns([2.4, 1, 1])
    with col_h1: st.subheader("🏦 上市櫃三大法人籌碼雷達（外資・投信・自營商）")
    with col_h2: mkt_filter = st.selectbox("市場範圍", ["全部 (上市+上櫃)", "上市", "上櫃"], index=0)
    with col_h3:
        if st.button("🔄 刷新法人資料", use_container_width=True):
            qd.fetch_institutional_data.clear(); st.rerun()

    inst_df = qd.fetch_institutional_data()
    if not inst_df.empty:
        if mkt_filter != "全部 (上市+上櫃)" and "市場別" in inst_df.columns: inst_df = inst_df[inst_df["市場別"] == mkt_filter]
        st.caption(f"最新完整交易日：{inst_df['資料日期'].iloc[0]}（單位：張｜涵蓋外資、投信、自營商及近5日/20日累計）")
        disp_cols = [c for c in ["證券代號", "證券名稱", "市場別", "外資張數", "投信張數", "自營商張數", "法人合計張數", "近5日法人合計", "近20日法人合計"] if c in inst_df.columns]
        ci1, ci2 = st.columns(2)
        with ci1:
            st.markdown("#### 🔴 三大法人買超前 20 名")
            st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=False).head(20)[disp_cols], use_container_width=True, hide_index=True)
        with ci2:
            st.markdown("#### 🟢 三大法人賣超前 20 名")
            st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=True).head(20)[disp_cols], use_container_width=True, hide_index=True)
        if "三大同步買超" in inst_df.columns:
            sync_buy = inst_df[inst_df["三大同步買超"]].sort_values(by="法人合計張數", ascending=False).head(15)
            if not sync_buy.empty:
                st.markdown("#### 🎯 三大法人（外資・投信・自營商）同日同步買超焦點")
                st.dataframe(sync_buy[disp_cols], use_container_width=True, hide_index=True)
    else:
        st.warning("目前無法取得上市櫃三大法人數據，請點擊上方「刷新法人資料」重試。")
