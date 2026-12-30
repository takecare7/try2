import streamlit as st, numpy as np, pandas as pd, pytz
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from apscheduler.schedulers.background import BackgroundScheduler
from quant_data import resolve_free_query, fetch_popco_v2_model, fetch_institutional_data, fetch_market_breadth_and_sectors, get_recent_trade_dates
from quant_engine import compute_luxalgo_smc_full, run_daily_100_trades_backtest, get_yesterday_daytrade_ranking, get_market_8_signals, job_0830, job_0930, job_1530

st.set_page_config(page_title="POPCO V2 全球量化戰情室", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .stApp { background-color: #ffffff; color: #0f172a; }
    [data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; background-color: #f1f5f9; padding: 6px; border-radius: 10px; border: 1px solid #cbd5e1; margin-bottom: 10px; flex-wrap: wrap; }
    .stTabs [data-baseweb="tab"] { background-color: #ffffff; border: 2px solid #cbd5e1; border-radius: 8px; padding: 8px 14px; font-weight: 800; font-size: 0.9rem; color: #1e293b; }
    .stTabs [aria-selected="true"] { background: linear-gradient(135deg, #e11d48 0%, #be123c 100%) !important; color: #ffffff !important; border-color: #9f1239 !important; }
    .status-strip { background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 7px 12px; margin-bottom: 8px; font-size: 0.85rem; line-height: 1.5; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    .diamond-bull { background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%); border-left: 6px solid #e11d48; border: 1px solid #fecdd3; border-radius: 10px; padding: 10px 14px; margin-bottom: 8px; line-height: 1.6; }
    .diamond-bear { background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%); border-left: 6px solid #16a34a; border: 1px solid #bbf7d0; border-radius: 10px; padding: 10px 14px; margin-bottom: 8px; line-height: 1.6; }
    .diamond-title { font-size: 1.08rem; font-weight: 800; }
    .kpi-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 10px; }
    .kpi-card { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 7px 10px; }
    .kpi-label { font-size: 0.74rem; color: #64748b; margin-bottom: 2px; font-weight: 600; }
    .kpi-val { font-size: 0.92rem; font-weight: 700; color: #0f172a; }
    @media (max-width: 768px) {
        .block-container { padding: 0.6rem 0.4rem 1.8rem 0.4rem !important; }
        h1 { font-size: 1.2rem !important; }
        .kpi-grid { grid-template-columns: repeat(2, 1fr); gap: 6px; }
    }
</style>
""", unsafe_allow_html=True)

col_t1, col_t2 = st.columns([4, 1])
with col_t1: st.title("🚀 POPCO V2 — 零延遲雙態量化戰情室")
with col_t2:
    if st.button("⚡ 即時同步刷新", use_container_width=True):
        fetch_market_breadth_and_sectors.clear(); st.rerun()

@st.cache_resource
def start_scheduler():
    try:
        scheduler = BackgroundScheduler(timezone=pytz.timezone('Asia/Taipei'))
        scheduler.add_job(job_0830, 'cron', day_of_week='mon-fri', hour=8, minute=30, id='job_0830', replace_existing=True)
        scheduler.add_job(job_0930, 'cron', day_of_week='mon-fri', hour=9, minute=30, id='job_0930', replace_existing=True)
        scheduler.add_job(job_1530, 'cron', day_of_week='mon-fri', hour=15, minute=30, id='job_1530', replace_existing=True)
        if not scheduler.running: scheduler.start()
        return scheduler
    except Exception: return None
start_scheduler()

with st.sidebar:
    st.header("📐 POPCO V2 & SMC 圖層控制")
    show_diamonds = st.checkbox("顯示關鍵轉折菱形標記", value=True)
    show_st10 = st.checkbox("Supertrend 短線 (10)", value=True)
    show_st50 = st.checkbox("Supertrend 中波段 (50)", value=True)
    show_st100 = st.checkbox("Supertrend 長趨勢 (100)", value=True)
    show_kr = st.checkbox("Epanechnikov 核回歸線", value=True)
    show_smc_struct = st.checkbox("SMC 市場結構 (BOS/CHoCH)", value=True)
    show_smc_ob = st.checkbox("SMC 機構訂單塊 (OB)", value=True)
    st.divider()
    st.header("📲 Telegram 推播設定")
    manual_token = st.text_input("Telegram Bot Token", type="password")
    manual_chat_id = st.text_input("Telegram Chat ID")
    if st.button("測試【08:30 盤前】", use_container_width=True):
        ok, msg = job_0830(manual_token, manual_chat_id); st.success(msg) if ok else st.error(msg)
    if st.button("測試【09:30 盤中】", use_container_width=True):
        ok, msg = job_0930(manual_token, manual_chat_id); st.success(msg) if ok else st.error(msg)
    if st.button("測試【15:30 盤後】", use_container_width=True):
        ok, msg = job_1530(manual_token, manual_chat_id); st.success(msg) if ok else st.error(msg)

tab1, tab2, tab3, tab4 = st.tabs(["📊 POPCO V2 綜合戰情室", "⚡ 每日整張當沖(內部百次回測/正式10次)", "🔥 昨日當沖排行", "🏦 三大法人雷達"])

c1, c2, c3 = st.columns([2.4, 1, 1.1])
with c1: user_query = st.text_input("🔍 自由查詢台股 & 美股個股/ETF（名稱或代號）", value="欣興", placeholder="如：欣興、2327、3231、NVDA...")
with c2: period = st.selectbox("📅 K線區間", ["5d", "1mo", "3mo", "6mo", "1y", "2y"], index=3)
with c3:
    interval_map = {"日線 (1d)": "1d", "週線 (1wk)": "1wk", "60分鐘 (60m)": "60m", "30分鐘 (30m)": "30m", "15分鐘 (15m)": "15m", "5分鐘 (5m)": "5m"}
    interval_label = st.selectbox("⏱️ 時間分段", list(interval_map.keys()), index=0)
    interval = interval_map[interval_label]

display_label, yf_symbol = resolve_free_query(user_query)

with tab1:
    with st.spinner(f"載入 {display_label} ({yf_symbol}) 即時數據..."):
        df, meta = fetch_popco_v2_model(yf_symbol, period=period, interval=interval)

    # 濃縮整合：大盤燈號 + 官方同步狀態 + 風控熔斷 全部收進單一狀態列
    mkt_8 = get_market_8_signals()
    mkt_txt = f"📈 <b>大盤：</b>{mkt_8.get('curr','-')} ({mkt_8.get('chg_pct',0):+.2f}%) · 5分KD {mkt_8.get('kd_status','-')} · <b>{mkt_8.get('advice','-')} ({mkt_8.get('score',0):+d})</b>" if mkt_8.get("signals") else ""
    sync_txt = f"⚡ <b>數據：</b>{meta.get('sync_source','同步')} ({meta.get('latest_date','')})" if (meta and meta.get("is_realtime")) else ""
    warn_txt = f"<span style='color:#dc2626;font-weight:800;'>⚠️ {'；'.join(meta.get('safety_warnings',[]))}</span>" if (meta and meta.get("safety_warnings")) else ""
    st.markdown(f"<div class='status-strip'>{mkt_txt} {'｜' if mkt_txt and sync_txt else ''} {sync_txt} {'｜' if warn_txt else ''} {warn_txt}</div>", unsafe_allow_html=True)

    with st.expander("📊 展開【大盤 8 訊號明細】與【全市場漲跌家數 / 產業輪動（近10日）】", expanded=False):
        if mkt_8.get("signals"):
            st.caption(" ｜ ".join([f"{'🔴' if ok else '⚪'} {name}" for name, ok in mkt_8["signals"]]))
        cb1, cb2 = st.columns([1.2, 3.8])
        with cb1: sel_b_date = st.selectbox("回溯交易日", get_recent_trade_dates(10), index=0)
        with cb2:
            br = fetch_market_breadth_and_sectors(sel_b_date)
            st.markdown(f"**{br['data_date']} 全市場：** 🔴 上漲 `{br['up_cnt']}` 家（漲停 `{br['limit_up_cnt']}`）｜ 🟢 下跌 `{br['dn_cnt']}` 家（跌停 `{br['limit_dn_cnt']}`）｜ 平盤 `{br['flat_cnt']}` 家")
        cs1, cs2 = st.columns(2)
        with cs1:
            st.markdown("**🔴 上漲產業別**")
            st.dataframe(br["up_sectors"], use_container_width=True, hide_index=True) if not br["up_sectors"].empty else st.info("無數據")
        with cs2:
            st.markdown("**🟢 下跌產業別**")
            st.dataframe(br["dn_sectors"], use_container_width=True, hide_index=True) if not br["dn_sectors"].empty else st.info("無數據")

    if df is not None and meta is not None:
        p_info, cards, smc_full = meta['popco'], meta['summary_cards'], compute_luxalgo_smc_full(df)
        last, prev_c = df.iloc[-1], df['Close'].iloc[-2]
        chg_pct = ((last['Close'] - prev_c) / prev_c) * 100
        chg_color = "#dc2626" if chg_pct >= 0 else "#16a34a"

        st.markdown(f"""
        <div class="{'diamond-bull' if p_info['side']=='BULL' else 'diamond-bear'}">
            <div class="diamond-title">{p_info['strength_title']}</div>
            🎯 <b>進場區間：</b><code>{p_info['entry']}</code> ｜ ✅ <b>動態停利：</b><code>{p_info['tp']}</code> ｜ 🛑 <b>移動停損：</b><code>{p_info['sl']}</code> ｜ 💰 <b>估值：</b><code>{meta.get('pe_status', '')}</code>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-label">最新收盤 ({meta.get('latest_date', '')})</div><div class="kpi-val">{last['Close']:.2f} <span style="color:{chg_color}; font-size:0.8rem;">({chg_pct:+.2f}%)</span></div></div>
            <div class="kpi-card"><div class="kpi-label">ST 三線共振 (10/50/100)</div><div class="kpi-val">{cards['st']}</div></div>
            <div class="kpi-card"><div class="kpi-label">Epanechnikov 核回歸</div><div class="kpi-val">{cards['kernel']}</div></div>
            <div class="kpi-card"><div class="kpi-label">轉折型態 & 均量比</div><div class="kpi-val">{meta.get('rev_tag', '無')} ({meta.get('vol_ratio', 1.0)}x)</div></div>
            <div class="kpi-card"><div class="kpi-label">LazyBear 擠壓動能</div><div class="kpi-val">{cards['sqz']}</div></div>
        </div>
        """, unsafe_allow_html=True)

        col_u1, col_u2 = st.columns([1, 1.8])
        with col_u1:
            u_scores = meta.get("unified_scores", {})
            if u_scores:
                cats, vals = list(u_scores.keys()), list(u_scores.values())
                line_c = '#e11d48' if p_info['side'] == "BULL" else '#16a34a'
                fill_c = 'rgba(225, 29, 72, 0.20)' if p_info['side'] == "BULL" else 'rgba(22, 163, 74, 0.20)'
                radar_fig = go.Figure(data=go.Scatterpolar(r=vals+[vals[0]], theta=cats+[cats[0]], fill='toself', fillcolor=fill_c, line=dict(color=line_c, width=2.2)))
                radar_fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False, height=255, margin=dict(l=35, r=35, t=32, b=18), title=dict(text=f"POPCO V2 綜合評分：{meta.get('unified_total', 0)} 分", font=dict(size=14)))
                st.plotly_chart(radar_fig, use_container_width=True, config={"displayModeBar": False})
        with col_u2:
            st.markdown("#### 📋 POPCO V2 六維度統一解析總表")
            st.dataframe(pd.DataFrame(meta['model_list']), use_container_width=True, hide_index=True)

        x_axis = df['Bar_Label']
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.65, 0.13, 0.22], subplot_titles=(f"{display_label} ({yf_symbol}) - {interval_label}", "成交量", "Squeeze Momentum 擠壓動能"))
        fig.add_trace(go.Candlestick(x=x_axis, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name="K線", increasing_line_color='#ef5350', decreasing_line_color='#26a69a', increasing_fillcolor='#ef5350', decreasing_fillcolor='#26a69a'), row=1, col=1)
        if show_diamonds and 'Plot_Diamond' in df.columns:
            bm, sm = df['Plot_Diamond'] > 0, df['Plot_Diamond'] < 0
            if bm.any(): fig.add_trace(go.Scatter(x=x_axis[bm], y=df.loc[bm, 'Low']*0.992, mode='markers+text', text=[f"Lv.{int(v)}" for v in df.loc[bm, 'Plot_Diamond']], textposition='bottom center', textfont=dict(color='#e11d48', size=10), name='紅菱形(偏多)', marker=dict(symbol='diamond', size=11, color='#e11d48')), row=1, col=1)
            if sm.any(): fig.add_trace(go.Scatter(x=x_axis[sm], y=df.loc[sm, 'High']*1.008, mode='markers+text', text=[f"Lv.{abs(int(v))}" for v in df.loc[sm, 'Plot_Diamond']], textposition='top center', textfont=dict(color='#16a34a', size=10), name='綠菱形(偏空)', marker=dict(symbol='diamond', size=11, color='#16a34a')), row=1, col=1)
        if show_st10:
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST10_Up'], mode='lines', name='ST10多', line=dict(color='#dc2626', width=1.8)), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST10_Dn'], mode='lines', name='ST10空', line=dict(color='#16a34a', width=1.8)), row=1, col=1)
        if show_st50:
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST50_Up'], mode='lines', name='ST50多', line=dict(color='#ea580c', width=2.2, dash='dash')), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST50_Dn'], mode='lines', name='ST50空', line=dict(color='#0d9488', width=2.2, dash='dash')), row=1, col=1)
        if show_st100:
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST100_Up'], mode='lines', name='ST100多', line=dict(color='#991b1b', width=2.8, dash='dot')), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_axis, y=df['ST100_Dn'], mode='lines', name='ST100空', line=dict(color='#15803d', width=2.8, dash='dot')), row=1, col=1)
        if show_kr: fig.add_trace(go.Scatter(x=x_axis, y=df['Kernel_MA'], mode='lines', name='核回歸線', line=dict(color='#2563eb', width=2.4)), row=1, col=1)
        if show_smc_struct:
            for st_i in smc_full['structures']:
                s_col = '#dc2626' if st_i['bias'] == 1 else '#16a34a'
                fig.add_shape(type="line", x0=x_axis.iloc[st_i['start_idx']], y0=st_i['price'], x1=x_axis.iloc[st_i['end_idx']], y1=st_i['price'], line=dict(color=s_col, width=1.2, dash=('dash' if st_i['level']=='Internal' else 'solid')), row=1, col=1)
        if show_smc_ob:
            for ob in smc_full['internal_obs'] + smc_full['swing_obs']:
                fig.add_shape(type="rect", x0=x_axis.iloc[ob['start_idx']], y0=ob['bottom'], x1=x_axis.iloc[-1], y1=ob['top'], fillcolor=("rgba(220,38,38,0.16)" if ob['bias']==1 else "rgba(22,163,74,0.16)"), line=dict(width=1), layer="below", row=1, col=1)
        fig.add_trace(go.Bar(x=x_axis, y=df['Volume'], name='成交量', marker_color=['#ef5350' if c>=o else '#26a69a' for c, o in zip(df['Close'], df['Open'])]), row=2, col=1)
        fig.add_trace(go.Bar(x=x_axis, y=df['SQZ_Val'], name='SQZ動能', marker_color=df['SQZ_Color']), row=3, col=1)
        fig.update_xaxes(type='category', nticks=10); fig.update_yaxes(fixedrange=False)
        fig.update_layout(template="plotly_white", xaxis_rangeslider_visible=False, height=740, dragmode="pan", hovermode="x unified", margin=dict(l=8, r=8, t=75, b=15), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": False, "responsive": True})
    else:
        st.warning(f"查無 `{user_query}` 在 `{interval_label}` 下的有效行情資料。")

with tab2:
    st.subheader(f"⚡ {display_label} — 每日基準重置（內部 100 次推演 ➔ 正式整張當沖 ≤ 10 次）")
    c_bt1, c_bt2, c_bt3 = st.columns(3)
    daily_cap = c_bt1.number_input("每日重置本金（元，自動匹配 1 張整張）", min_value=50000, max_value=5000000, value=150000, step=10000)
    fee_disc = c_bt2.slider("券商手續費折數", 0.10, 1.00, 0.28, 0.02)
    bt_period = c_bt3.selectbox("模擬回測區間", ["1mo", "3mo", "6mo"], index=0)

    trades_df, day_df, bt_sum = run_daily_100_trades_backtest(yf_symbol, period=bt_period, daily_capital=int(daily_cap), trades_per_day=100, fee_discount=fee_disc)
    if trades_df is not None and not trades_df.empty and bt_sum:
        if bt_sum.get("cap_note"): st.info(bt_sum["cap_note"])
        s1, s2, s3, s4, s5, s6 = st.columns(6)
        s1.metric("總回測天數", f"{bt_sum['回測天數']} 天")
        s2.metric("內部累計推演", f"{bt_sum['總模擬筆數']:,} 次")
        s3.metric("正式整張執行", f"{bt_sum['正式執行筆數']} 張")
        s4.metric("正式實戰勝率", bt_sum['總體勝率'])
        s5.metric("累計總淨利", f"${bt_sum['累計總淨利']:,}")
        s6.metric("最佳單日淨利", f"${bt_sum['最佳單日淨利']:,}")
        st.dataframe(day_df.iloc[::-1], use_container_width=True, hide_index=True)
        sel_day = st.selectbox("選擇查看特定交易日正式整張明細", day_df['交易日'].iloc[::-1].tolist())
        st.dataframe(trades_df[trades_df['交易日'] == sel_day], use_container_width=True, hide_index=True)
    else:
        st.warning(f"無法取得 `{display_label} ({yf_symbol})` 足夠的日線 K 棒或該區間無波動，請確認標的代號。")

with tab3:
    st.subheader("🔥 前一交易日熱門個股 & ETF 整張當沖損益排行")
    rank_df = get_yesterday_daytrade_ranking()
    if not rank_df.empty: st.dataframe(rank_df, use_container_width=True, hide_index=True)

with tab4:
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1: st.subheader("🏦 全市場三大法人買賣超籌碼雷達")
    with col_h2:
        if st.button("🔄 立即抓取最新法人資料", use_container_width=True): fetch_institutional_data.clear()
    inst_df = fetch_institutional_data()
    if not inst_df.empty:
        st.caption(f"最新證交所交易日：{inst_df['資料日期'].iloc[0]}（單位：張）")
        ci1, ci2 = st.columns(2)
        with ci1: st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=False).head(20).drop(columns=['資料日期']), use_container_width=True, hide_index=True)
        with ci2: st.dataframe(inst_df.sort_values(by="法人合計張數", ascending=True).head(20).drop(columns=['資料日期']), use_container_width=True, hide_index=True)
    else:
        st.warning("目前無法取得證交所三大法人數據，請重試。")
