import time
from datetime import datetime, timedelta, timezone
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
from apscheduler.schedulers.background import BackgroundScheduler

import quant_data as qd
import quant_engine as qe

TW_TZ = timezone(timedelta(hours=8))

st.set_page_config(page_title="POPCO V2 全球量化戰情室", layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
.stApp { background-color: #ffffff; color: #0f172a; }
[data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; }
.diamond-bull { background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%); border-left: 6px solid #e11d48; border: 1px solid #fecdd3; border-radius: 10px; padding: 12px 16px; margin-bottom: 10px; line-height: 1.65; }
.diamond-bear { background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%); border-left: 6px solid #16a34a; border: 1px solid #bbf7d0; border-radius: 10px; padding: 12px 16px; margin-bottom: 10px; line-height: 1.65; }
.diamond-neutral { background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%); border-left: 6px solid #64748b; border: 1px solid #cbd5e1; border-radius: 10px; padding: 12px 16px; margin-bottom: 10px; line-height: 1.65; }
.diamond-title { font-size: 1.12rem; font-weight: 800; letter-spacing: 0.3px; }
.kpi-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 12px; }
.kpi-card { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px; }
.kpi-label { font-size: 0.75rem; color: #64748b; margin-bottom: 3px; font-weight: 600; }
.kpi-val { font-size: 0.95rem; font-weight: 700; color: #0f172a; word-break: break-word; line-height: 1.3; }
.unified-banner { background: #f8fafc; border: 1px solid #cbd5e1; border-left: 5px solid #2563eb; border-radius: 8px; padding: 10px 14px; margin-bottom: 10px; font-size: 0.9rem; line-height: 1.8; }
.banner-row { padding: 3px 0; border-bottom: 1px dashed #e2e8f0; }
.banner-row:last-child { border-bottom: none; }
@media (max-width: 768px) { .block-container { padding: 0.7rem 0.5rem 2rem 0.5rem !important; } h1 { font-size: 1.25rem !important; } .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
</style>""", unsafe_allow_html=True)

DEFAULT_WATCHLIST = [
    {"name": "台積電", "code": "2330", "query": "2330 台積電"},
    {"name": "欣興", "code": "3037", "query": "3037 欣興"},
    {"name": "鴻海", "code": "2317", "query": "2317 鴻海"},
    {"name": "緯創", "code": "3231", "query": "3231 緯創"},
    {"name": "輝達", "code": "NVDA", "query": "NVDA 輝達"},
    {"name": "蘋果", "code": "AAPL", "query": "AAPL 蘋果"},
]

if "watchlist" not in st.session_state:
    st.session_state["watchlist"] = DEFAULT_WATCHLIST.copy()
if "active_query" not in st.session_state:
    st.session_state["active_query"] = "3037 欣興"

col_t1, col_t2 = st.columns([4, 1])
with col_t1:
    st.title("🚀 POPCO V2 — 零延遲雙態量化戰情室")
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
        if not scheduler.running:
            scheduler.start()
        return scheduler
    except Exception:
        return None

start_scheduler()

with st.sidebar:
    st.header("⏱️ 盤中看盤自動刷新")
    auto_refresh = st.toggle("🔄 盤中自動刷新 (每 60 秒)", value=False, help="僅在交易時段更新 K 線報價，不重複抓取證交所/櫃買官方表，安全防鎖 IP")

    st.divider()
    st.header("🔍 股票搜尋與自選清單")
    sb_search = st.text_input("輸入名稱或代號直接查詢", placeholder="如：欣興、大立光、2330、00919、NVDA...", key="sb_unified_search").strip()

    c_add1, c_add2 = st.columns(2)
    with c_add1:
        if st.button("🔎 立即查詢", use_container_width=True) and sb_search:
            st.session_state["active_query"] = sb_search
            st.rerun()
    with c_add2:
        if st.button("➕ 加入自選", use_container_width=True):
            target_q = sb_search if sb_search else st.session_state["active_query"]
            lbl, sym = qd.resolve_free_query(target_q)
            code_clean = sym.replace(".TW", "").replace(".TWO", "")
            name_clean = lbl.replace(code_clean, "").replace("(", "").replace(")", "").strip() or code_clean
            if not any(item["code"] == code_clean for item in st.session_state["watchlist"]):
                st.session_state["watchlist"].append({"name": name_clean, "code": code_clean, "query": lbl})
            st.session_state["active_query"] = lbl
            st.rerun()

    st.caption("點擊下方自選標的直接切換 K 線圖：")
    for idx, item in enumerate(st.session_state["watchlist"]):
        wc1, wc2 = st.columns([4.2, 1])
        is_curr = item["code"] in st.session_state["active_query"].upper()
        with wc1:
            if st.button(f"{'📍' if is_curr else '📈'} {item['name']} ({item['code']})", key=f"wl_sel_{idx}_{item['code']}", use_container_width=True):
                st.session_state["active_query"] = item["query"]
                st.rerun()
        with wc2:
            if st.button("🗑️", key=f"wl_del_{idx}_{item['code']}", help="刪除此自選"):
                st.session_state["watchlist"].pop(idx)
                st.rerun()

    st.divider()
    st.header("📐 POPCO V2 & SMC 圖層")
    show_diamonds = st.checkbox("關鍵轉折菱形標記", value=True)
    show_st10 = st.checkbox("Supertrend 短線 (10)", value=True)
    show_st50 = st.checkbox("Supertrend 中波段 (50)", value=True)
    show_st100 = st.checkbox("Supertrend 長趨勢 (100)", value=True)
    show_kr = st.checkbox("Epanechnikov 核回歸線", value=True)
    show_smc_struct = st.checkbox("SMC 結構 (BOS / CHoCH & EQ)", value=True)
    show_smc_ob = st.checkbox("SMC 機構訂單塊 (OB)", value=True)
    show_smc_fvg = st.checkbox("SMC 失衡缺口 (FVG)", value=False)
    show_smc_pd = st.checkbox("SMC 溢價/折價區 (P/D)", value=False)

    st.divider()
    st.header("📲 Telegram 推播設定")
    manual_token = st.text_input("Bot Token", type="password", placeholder="123456:ABC-DEF...")
    manual_chat_id = st.text_input("Chat ID", placeholder="-100123456789")
    if st.button("測試【08:30 盤前早報】", use_container_width=True):
        ok, msg = qe.job_0830(manual_token, manual_chat_id)
        st.success(msg) if ok else st.error(msg)
    if st.button("測試【09:30 盤中動能】", use_container_width=True):
        ok, msg = qe.job_0930(manual_token, manual_chat_id)
        st.success(msg) if ok else st.error(msg)
    if st.button("測試【15:30 盤後法人】", use_container_width=True):
        ok, msg = qe.job_1530(manual_token, manual_chat_id)
        st.success(msg) if ok else st.error(msg)

display_label, yf_symbol = qd.resolve_free_query(st.session_state["active_query"])
is_tw_market = str(yf_symbol).endswith((".TW", ".TWO")) or str(yf_symbol).isdigit()

c_hdr, c_per, c_int = st.columns([2.4, 1, 1.1])
with c_hdr:
    st.markdown(f"### 📌 目前檢視標的：`{display_label}` (`{yf_symbol}`)")
with c_per:
    period = st.selectbox("📅 K線區間", ["5d", "1mo", "3mo", "6mo", "1y", "2y"], index=3)
with c_int:
    interval_map = {"日線 (1d)": "1d", "週線 (1wk)": "1wk", "60分鐘 (60m)": "60m", "30分鐘 (30m)": "30m", "15分鐘 (15m)": "15m", "5分鐘 (5m)": "5m"}
    interval_label = st.selectbox("⏱️ 時間分段", list(interval_map.keys()), index=0)
    interval = interval_map[interval_label]

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 POPCO V2 綜合戰情室",
    "⚡ AI 自由資金當沖回測",
    "🔥 昨日當沖排行",
    "🏦 上市櫃三大法人雷達"
])

with tab1:
    with st.spinner(f"正在載入 {display_label} ({yf_symbol}) 最新行情與 POPCO V2 七大訊號模型..."):
        df, meta = qd.fetch_popco_v2_model(yf_symbol, period=period, interval=interval)

    if df is not None and meta is not None and "error" not in meta:
        p_info = meta['popco']
        cards = meta['summary_cards']
        smc_full = qe.compute_luxalgo_smc_full(df)
        last = df.iloc[-1]
        prev_c = df['Close'].iloc[-2]
        chg_pct = ((last['Close'] - prev_c) / prev_c) * 100
        chg_color = "#dc2626" if chg_pct >= 0 else "#16a34a"

        banner_rows = []
        row_src = (
            f"<div class='banner-row'>⚡ <b>資料來源：</b>{meta.get('sync_source', '官方同步')} ｜ "
            f"<b>最新行情：</b>{meta.get('latest_date', '')} ｜ "
            f"<b>最新完整收盤日：</b>{meta.get('last_complete_close_date', meta.get('latest_date', ''))} ｜ "
            f"<b>盤中狀態：</b>{meta.get('intraday_date', '完整收盤')}</div>"
        )
        banner_rows.append(row_src)

        if is_tw_market:
            mkt_8 = {}
            try:
                mkt_8 = qe.get_market_8_signals()
                if mkt_8.get("signals"):
                    sig_html = " ".join([f"{'🔴' if ok else '⚪'}{name}" for name, ok in mkt_8["signals"]])
                    row_mkt = (
                        f"<div class='banner-row'>🧭 <b>大盤方向即時版：</b>加權 <code>{mkt_8['curr']}</code> ({mkt_8['chg_pct']:+.2f}%) ｜ "
                        f"5分K KD: K{mkt_8['k']} D{mkt_8['d']} ({mkt_8['kd_status']}) ｜ <span style='font-size:0.82rem;'>{sig_html}</span></div>"
                    )
                    banner_rows.append(row_mkt)
            except Exception:
                pass

            try:
                breadth = qd.fetch_market_breadth_and_sectors("")
                row_brd = (
                    f"<div class='banner-row'>📊 <b>台股上市櫃全市場（{breadth['data_date']}｜共 {breadth.get('total_cnt', 0)} 檔）：</b>"
                    f"<span style='color:#dc2626; font-weight:700;'>🔴 上漲 {breadth['up_cnt']} 家（漲停 {breadth['limit_up_cnt']} 家）</span> ｜ "
                    f"<span style='color:#16a34a; font-weight:700;'>🟢 下跌 {breadth['dn_cnt']} 家（跌停 {breadth['limit_dn_cnt']} 家）</span> ｜ "
                    f"<span style='color:#64748b;'>平盤 {breadth['flat_cnt']} 家</span></div>"
                )
                banner_rows.append(row_brd)
            except Exception:
                breadth = {"data_date": "", "up_sectors": pd.DataFrame(), "dn_sectors": pd.DataFrame()}

            if mkt_8.get("advice"):
                row_adv = f"<div class='banner-row'>🎯 <b>判定：</b><b>{mkt_8['advice']}（大盤多空總分 {mkt_8['score']:+d} 分）</b></div>"
                banner_rows.append(row_adv)
        else:
            breadth = None

        st.markdown(f"<div class='unified-banner'>{''.join(banner_rows)}</div>", unsafe_allow_html=True)

        if is_tw_market and breadth is not None:
            total_sec_cnt = len(breadth['up_sectors']) + len(breadth['dn_sectors'])
            with st.expander(f"🏭 查看台股【{breadth.get('data_date', '')} 全產業上漲 / 下跌】輪動排行（共 {total_sec_cnt} 個產業）", expanded=False):
                cs1, cs2 = st.columns(2)
                with cs1:
                    st.markdown(f"#### 🔴 上漲產業別（共 {len(breadth['up_sectors'])} 個）")
                    if not breadth["up_sectors"].empty:
                        st.dataframe(breadth["up_sectors"], use_container_width=True, hide_index=True)
                    else:
                        st.info("無上漲產業數據")
                with cs2:
                    st.markdown(f"#### 🟢 下跌產業別（共 {len(breadth['dn_sectors'])} 個）")
                    if not breadth["dn_sectors"].empty:
                        st.dataframe(breadth["dn_sectors"], use_container_width=True, hide_index=True)
                    else:
                        st.info("無下跌產業數據")

        for warn in meta.get("safety_warnings", []):
            st.warning(warn)

        card_class = "diamond-bull" if p_info['side'] == "BULL" else ("diamond-bear" if p_info['side'] == "BEAR" else "diamond-neutral")
        card_html = (
            f"<div class='{card_class}'>"
            f"<div class='diamond-title'>{p_info['strength_title']}</div>"
            f"🎯 <b>操作區間參考：</b><code>{p_info['entry']}</code> ｜ "
            f"✅ <b>動態停利目標：</b><code>{p_info['tp']}</code> ｜ "
            f"🛑 <b>ATR 移動停損：</b><code>{p_info['sl']}</code> ｜ "
            f"💰 <b>估值狀態：</b><code>{meta.get('pe_status', '')}</code>"
            f"</div>"
        )
        st.markdown(card_html, unsafe_allow_html=True)

        kpi_html = (
            f"<div class='kpi-grid'>"
            f"<div class='kpi-card'><div class='kpi-label'>最新收盤 ({meta.get('latest_date', '')})</div><div class='kpi-val'>{last['Close']:.2f} <span style='color:{chg_color}; font-size:0.82rem;'>({chg_pct:+.2f}%)</span></div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>ST 多空共振 (10/50/100)</div><div class='kpi-val'>{cards['st']}</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>Epanechnikov 核回歸</div><div class='kpi-val'>{cards['kernel']}</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>轉折型態 & 均量比</div><div class='kpi-val'>{meta.get('rev_tag', '無')} ({meta.get('vol_ratio', 1.0)}x)</div></div>"
            f"<div class='kpi-card'><div class='kpi-label'>LazyBear 擠壓動能</div><div class='kpi-val'>{cards['sqz']}</div></div>"
            f"</div>"
        )
        st.markdown(kpi_html, unsafe_allow_html=True)

        col_u1, col_u2 = st.columns([1, 1.8])
        with col_u1:
            u_scores = meta.get("unified_scores", {})
            if u_scores:
                cats, vals = list(u_scores.keys()), list(u_scores.values())
                line_c = '#e11d48' if p_info['side'] == "BULL" else ('#16a34a' if p_info['side'] == "BEAR" else '#64748b')
                fill_c = 'rgba(225, 29, 72, 0.20)' if p_info['side'] == "BULL" else ('rgba(22, 163, 74, 0.20)' if p_info['side'] == "BEAR" else 'rgba(100, 116, 139, 0.20)')
                radar_fig = go.Figure(data=go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], fill='toself', fillcolor=fill_c, line=dict(color=line_c, width=2.2)))
                radar_fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False, height=265, margin=dict(l=35, r=35, t=35, b=20), title=dict(text=f"POPCO V2 六維度評分：{meta.get('unified_total', 0)} 分", font=dict(size=14)))
                st.plotly_chart(radar_fig, use_container_width=True, config={"displayModeBar": False})
        with col_u2:
            st.markdown("#### 📋 POPCO V2 六維度與七大訊號解析總表")
            st.dataframe(pd.DataFrame(meta['model_list']), use_container_width=True, hide_index=True)

        x_axis = df['Bar_Label']
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.65, 0.13, 0.22], subplot_titles=(f"{display_label} ({yf_symbol}) - {interval_label}", "成交量", "Squeeze Momentum 擠壓動能"))
        BULL_COLOR, BEAR_COLOR = '#ef5350', '#26a69a'
        fig.add_trace(go.Candlestick(x=x_axis, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name="K線", increasing_line_color=BULL_COLOR, decreasing_line_color=BEAR_COLOR, increasing_fillcolor=BULL_COLOR, decreasing_fillcolor=BEAR_COLOR), row=1, col=1)

        if show_diamonds and 'Plot_Diamond' in df.columns:
            bm, sm = df['Plot_Diamond'] > 0, df['Plot_Diamond'] < 0
            if bm.any():
                fig.add_trace(go.Scatter(x=x_axis[bm], y=df.loc[bm, 'Low'] * 0.992, mode='markers+text', text=[f"Lv.{int(v)}" for v in df.loc[bm, 'Plot_Diamond']], textposition='bottom center', textfont=dict(color='#e11d48', size=10), name='紅菱形(偏多)', marker=dict(symbol='diamond', size=11, color='#e11d48')), row=1, col=1)
            if sm.any():
                fig.add_trace(go.Scatter(x=x_axis[sm], y=df.loc[sm, 'High'] * 1.008, mode='markers+text', text=[f"Lv.{abs(int(v))}" for v in df.loc[sm, 'Plot_Diamond']], textposition='top center', textfont=dict(color='#16a34a', size=10), name='綠菱形(偏空)', marker=dict(symbol='diamond', size=11, color='#16a34a')), row=1, col=1)

        if show_st10:
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST10_Up'], mode='lines', name='ST10 多', line=dict(color='#dc2626', width=1.8)), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST10_Dn'], mode='lines', name='ST10 空', line=dict(color='#16a34a', width=1.8)), row=1, col=1)
        if show_st50:
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST50_Up'], mode='lines', name='ST50 多', line=dict(color='#ea580c', width=2.2, dash='dash')), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST50_Dn'], mode='lines', name='ST50 空', line=dict(color='#0d9488', width=2.2, dash='dash')), row=1, col=1)
        if show_st100:
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST100_Up'], mode='lines', name='ST100 多', line=dict(color='#991b1b', width=2.6, dash='dot')), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST100_Dn'], mode='lines', name='ST100 空', line=dict(color='#15803d', width=2.6, dash='dot')), row=1, col=1)
        if show_kr:
            fig.add_trace(go.Scatter(x=x_axis, y=df['Kernel_MA'], mode='lines', name='核回歸線', line=dict(color='#2563eb', width=2.4)), row=1, col=1)

        if show_smc_struct:
            for st_item in smc_full['structures']:
                x0, x1 = x_axis.iloc[st_item['start_idx']], x_axis.iloc[st_item['end_idx']]
                s_col = '#dc2626' if st_item['bias'] == 1 else '#16a34a'
                fig.add_shape(type="line", x0=x0, y0=st_item['price'], x1=x1, y1=st_item['price'], line=dict(color=s_col, width=1.2, dash=('dash' if st_item['level'] == 'Internal' else 'solid')), row=1, col=1)
                fig.add_annotation(x=x_axis.iloc[(st_item['start_idx'] + st_item['end_idx']) // 2], y=st_item['price'], text=st_item['tag'], showarrow=False, yshift=9 if st_item['bias'] == 1 else -9, font=dict(size=9, color=s_col), row=1, col=1)
        if show_smc_ob:
            for ob in smc_full['internal_obs'] + smc_full['swing_obs']:
                fig.add_shape(type="rect", x0=x_axis.iloc[ob['start_idx']], y0=ob['bottom'], x1=x_axis.iloc[-1], y1=ob['top'], fillcolor=("rgba(239, 68, 68, 0.16)" if ob['bias'] == 1 else "rgba(22, 163, 74, 0.16)"), line=dict(color=("#ef4444" if ob['bias'] == 1 else "#16a34a"), width=1), layer="below", row=1, col=1)
        if show_smc_fvg:
            for fvg in smc_full['fvgs']:
                fig.add_shape(type="rect", x0=x_axis.iloc[fvg['start_idx']], y0=fvg['bottom'], x1=x_axis.iloc[fvg['end_idx']], y1=fvg['top'], fillcolor=("rgba(244, 63, 94, 0.14)" if fvg['bias'] == 1 else "rgba(16, 185, 129, 0.14)"), line=dict(width=0), layer="below", row=1, col=1)
        if show_smc_pd and smc_full['pd_zones']:
            pdz = smc_full['pd_zones']
            x0, x1 = x_axis.iloc[max(0, len(x_axis) - 40)], x_axis.iloc[-1]
            fig.add_shape(type="rect", x0=x0, y0=pdz['premium_bottom'], x1=x1, y1=pdz['top'], fillcolor="rgba(22, 163, 74, 0.12)", line=dict(width=0), layer="below", row=1, col=1)
            fig.add_shape(type="rect", x0=x0, y0=pdz['bottom'], x1=x1, y1=pdz['discount_top'], fillcolor="rgba(220, 38, 38, 0.12)", line=dict(width=0), layer="below", row=1, col=1)

        fig.add_trace(go.Bar(x=x_axis, y=df['Volume'], name='成交量', marker_color=[BULL_COLOR if c >= o else BEAR_COLOR for c, o in zip(df['Close'], df['Open'])]), row=2, col=1)
        fig.add_trace(go.Bar(x=x_axis, y=df['SQZ_Val'], name='SQZ動能', marker_color=df['SQZ_Color']), row=3, col=1)
        fig.add_trace(go.Scatter(x=x_axis, y=np.zeros(len(df)), mode='markers', name='擠壓點', marker=dict(symbol='cross', size=5, color=df['SQZ_DotColor'])), row=3, col=1)
        fig.update_xaxes(type='category', nticks=10)
        fig.update_layout(template="plotly_white", xaxis_rangeslider_visible=False, height=740, dragmode="pan", hovermode="x unified", margin=dict(l=8, r=8, t=75, b=15), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": False})
    else:
        err = meta.get("error", "查無有效行情資料") if isinstance(meta, dict) else "查無有效行情資料"
        st.warning(f"無法載入 `{st.session_state['active_query']}`：{err}")

with tab2:
    st.subheader(f"⚡ {display_label} — AI 自由資金配置當沖回測（無 10 萬本金限制）")
    c_bt1, c_bt2, c_bt3, c_bt4 = st.columns([1.4, 1, 1, 1])
    bt_mode_label = c_bt1.selectbox("模擬引擎模式", ["A. 真實歷史 5分K 順序撮合（無未來函數）", "B. 蒙地卡羅隨機路徑壓力測試"])
    bt_mode = "real_intraday" if bt_mode_label.startswith("A.") else "monte_carlo"
    trades_per_day = c_bt2.number_input("壓力測試每日次數", min_value=100, max_value=500, value=100, step=20)
    fee_disc = c_bt3.slider("券商手續費折數", 0.10, 1.00, 0.28, 0.02)
    bt_period = c_bt4.selectbox("模擬回測區間", ["5d", "1mo", "3mo"], index=1)

    trades_df, day_df, bt_sum = qe.run_daily_100_trades_backtest(
        yf_symbol, period=bt_period, daily_capital=0, trades_per_day=int(trades_per_day), fee_discount=fee_disc, mode=bt_mode
    )
    if trades_df is not None and not trades_df.empty and "錯誤" not in bt_sum:
        st.info(f"🧠 **引擎模式**：{bt_sum.get('回測模式', '')} ｜ AI 依標的股價自由配置資金（平均單日配置 **{bt_sum.get('實際匹配本金', 0):,} 元**，無 10 萬上限阻擋）")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("交易天數", f"{bt_sum['回測天數']} 天")
        s2.metric("累計成交筆數", f"{bt_sum['總模擬筆數']:,} 筆")
        s3.metric("整體當沖勝率", bt_sum['總體勝率'])
        s4.metric("累計總淨利", f"${bt_sum['累計總淨利']:,}")
        s5.metric("最佳單日淨利", f"${bt_sum['最佳單日淨利']:,}")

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
    if not rank_df.empty:
        st.dataframe(rank_df, use_container_width=True, hide_index=True)

with tab4:
    col_h1, col_h2, col_h3 = st.columns([2.4, 1, 1])
    with col_h1:
        st.subheader("🏦 上市櫃三大法人籌碼雷達（外資・投信・自營商）")
    with col_h2:
        mkt_filter = st.selectbox("市場範圍", ["全部 (上市+上櫃)", "上市", "上櫃"], index=0)
    with col_h3:
        if st.button("🔄 刷新法人資料", use_container_width=True):
            qd.fetch_institutional_data.clear()
            st.rerun()

    inst_df = qd.fetch_institutional_data()
    if not inst_df.empty:
        if mkt_filter != "全部 (上市+上櫃)" and "市場別" in inst_df.columns:
            inst_df = inst_df[inst_df["市場別"] == mkt_filter]
        st.caption(f"最新完整交易日：{inst_df['資料日期'].iloc[0]}（單位：張｜涵蓋外資、投信、自營商及近5日/20日累計）")
        want_cols = ["證券代號", "證券名稱", "市場別", "外資張數", "投信張數", "自營商張數", "法人合計張數", "近5日法人合計", "近20日法人合計"]
        disp_cols = [c for c in want_cols if c in inst_df.columns]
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

# --- 安全盤中自動刷新引擎（交易時段每 60 秒僅更新報價，不重複抓官方表） ---
if auto_refresh:
    now_tw = datetime.now(TW_TZ)
    wd = now_tw.weekday()
    hm = now_tw.hour * 100 + now_tw.minute
    in_tw_session = is_tw_market and (wd < 5) and (900 <= hm <= 1335)
    in_us_session = (not is_tw_market) and ((wd < 5 and hm >= 2130) or (1 <= wd <= 5 and hm <= 500))

    if in_tw_session or in_us_session:
        st.sidebar.success(f"🟢 盤中監控中（上次更新 {now_tw.strftime('%H:%M:%S')}，60 秒後自動更新報價）")
        time.sleep(60)
        try:
            qd._cached_download_ohlcv.clear()
            qe.get_market_8_signals.clear()
        except Exception:
            pass
        st.rerun()
    else:
        st.sidebar.info(f"💤 目前為非交易時段（{now_tw.strftime('%H:%M')}），自動刷新已休眠以保護 IP。")
