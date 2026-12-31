import json
from datetime import datetime, timedelta, timezone
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytz
from apscheduler.schedulers.background import BackgroundScheduler

import quant_data as qd
import quant_engine as qe

TW_TZ = timezone(timedelta(hours=8))

st.set_page_config(page_title="POPCO V2 全球量化戰情室", layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
.stApp { background-color: #ffffff; color: #0f172a; }
[data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; }
.compact-strip { background: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid #2563eb; border-radius: 8px; padding: 7px 12px; margin-bottom: 8px; font-size: 0.84rem; line-height: 1.6; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.strip-pill { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 2px 8px; font-weight: 600; color: #1e293b; }
.diamond-bull { background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%); border-left: 6px solid #e11d48; border: 1px solid #fecdd3; border-radius: 10px; padding: 11px 15px; margin-bottom: 8px; line-height: 1.65; }
.diamond-bear { background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%); border-left: 6px solid #16a34a; border: 1px solid #bbf7d0; border-radius: 10px; padding: 11px 15px; margin-bottom: 8px; line-height: 1.65; }
.diamond-neutral { background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%); border-left: 6px solid #64748b; border: 1px solid #cbd5e1; border-radius: 10px; padding: 11px 15px; margin-bottom: 8px; line-height: 1.65; }
.diamond-title { font-size: 1.08rem; font-weight: 800; letter-spacing: 0.3px; margin-bottom: 3px; }
.red-risk-box { background-color: #fef2f2; border: 1.5px solid #ef4444; border-left: 6px solid #dc2626; color: #b91c1c; border-radius: 8px; padding: 10px 14px; margin-bottom: 10px; font-weight: 700; font-size: 0.94rem; }
.kpi-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 10px; }
.kpi-card { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px; }
.kpi-label { font-size: 0.74rem; color: #64748b; margin-bottom: 2px; font-weight: 600; }
.kpi-val { font-size: 0.92rem; font-weight: 700; color: #0f172a; word-break: break-word; line-height: 1.3; }
@media (max-width: 768px) { .block-container { padding: 0.6rem 0.45rem 1.8rem 0.45rem !important; } h1 { font-size: 1.22rem !important; } .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
</style>""", unsafe_allow_html=True)

DEFAULT_WATCHLIST = [
    {"name": "台積電", "code": "2330", "query": "2330 台積電"},
    {"name": "資通", "code": "2471", "query": "2471 資通"},
    {"name": "欣興", "code": "3037", "query": "3037 欣興"},
    {"name": "鴻海", "code": "2317", "query": "2317 鴻海"},
    {"name": "緯創", "code": "3231", "query": "3231 緯創"},
    {"name": "輝達", "code": "NVDA", "query": "NVDA 輝達"},
]

if "watchlist" not in st.session_state:
    st.session_state["watchlist"] = DEFAULT_WATCHLIST.copy()
if "active_query" not in st.session_state:
    st.session_state["active_query"] = "2471 資通"

col_t1, col_t2 = st.columns([4.2, 1])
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
    st.header("⏱️ 盤中看盤局部自動刷新")
    auto_refresh = st.toggle("🔄 盤中自動跳動 (每 15 秒)", value=True, help="僅在交易時段局部更新 K 線與報價，整頁不閃爍")

    st.divider()
    st.header("🔍 股票搜尋與自選清單")
    sb_search = st.text_input("輸入名稱或代號直接查詢", placeholder="如：資通、安碁資訊、2330、NVDA...", key="sb_unified_search").strip()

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
    st.header("📐 TradingView 圖層控制")
    show_diamonds = st.checkbox("🚀起漲 & 轉折菱形標記", value=True)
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

def _render_tv_lightweight_html(df, interval_str, smc_full, opts):
    """零套件依賴：直接內嵌官方 TradingView Lightweight Charts JS 引擎渲染同步三窗格看盤圖"""
    df_c = df.copy().dropna(subset=["Open", "High", "Low", "Close"]).copy()
    is_intraday = interval_str not in ["1d", "1wk"]

    if is_intraday:
        times = [int(pd.Timestamp(t).timestamp()) + 28800 for t in df_c.index]
    else:
        times = [pd.Timestamp(t).strftime("%Y-%m-%d") for t in df_c.index]

    candles, volumes, sqz_bars = [], [], []
    st10_up, st10_dn, st50_up, st50_dn, st100_up, st100_dn, kr_line = [], [], [], [], [], [], []
    markers = []
    smc_lines = []

    BULL_C, BEAR_C = "#ef5350", "#26a69a"

    for i in range(len(df_c)):
        t_val = times[i]
        o_v, h_v, l_v, c_v = float(df_c["Open"].iloc[i]), float(df_c["High"].iloc[i]), float(df_c["Low"].iloc[i]), float(df_c["Close"].iloc[i])
        v_v = float(df_c["Volume"].iloc[i])
        is_up = c_v >= o_v
        c_col = BULL_C if is_up else BEAR_C

        candles.append({"time": t_val, "open": o_v, "high": h_v, "low": l_v, "close": c_v})
        volumes.append({"time": t_val, "value": v_v, "color": "rgba(239, 83, 80, 0.55)" if is_up else "rgba(38, 166, 154, 0.55)"})

        if "SQZ_Val" in df_c.columns and not pd.isna(df_c["SQZ_Val"].iloc[i]):
            sqz_bars.append({
                "time": t_val,
                "value": float(df_c["SQZ_Val"].iloc[i]),
                "color": str(df_c["SQZ_Color"].iloc[i]) if "SQZ_Color" in df_c.columns else c_col
            })

        if opts["st10"]:
            if not pd.isna(df_c["ST10_Up"].iloc[i]): st10_up.append({"time": t_val, "value": float(df_c["ST10_Up"].iloc[i])})
            if not pd.isna(df_c["ST10_Dn"].iloc[i]): st10_dn.append({"time": t_val, "value": float(df_c["ST10_Dn"].iloc[i])})
        if opts["st50"]:
            if not pd.isna(df_c["ST50_Up"].iloc[i]): st50_up.append({"time": t_val, "value": float(df_c["ST50_Up"].iloc[i])})
            if not pd.isna(df_c["ST50_Dn"].iloc[i]): st50_dn.append({"time": t_val, "value": float(df_c["ST50_Dn"].iloc[i])})
        if opts["st100"]:
            if not pd.isna(df_c["ST100_Up"].iloc[i]): st100_up.append({"time": t_val, "value": float(df_c["ST100_Up"].iloc[i])})
            if not pd.isna(df_c["ST100_Dn"].iloc[i]): st100_dn.append({"time": t_val, "value": float(df_c["ST100_Dn"].iloc[i])})
        if opts["kr"] and not pd.isna(df_c["Kernel_MA"].iloc[i]):
            kr_line.append({"time": t_val, "value": float(df_c["Kernel_MA"].iloc[i])})

        if opts["diamonds"]:
            is_bo = bool(df_c["Breakout_1st"].iloc[i]) if "Breakout_1st" in df_c.columns else False
            dv = int(df_c["Plot_Diamond"].iloc[i]) if "Plot_Diamond" in df_c.columns else 0
            if is_bo:
                markers.append({
                    "time": t_val, "position": "belowBar", "color": "#dc2626",
                    "shape": "arrowUp", "text": f"🚀起漲(Lv.{max(3, abs(dv))})"
                })
            elif dv > 0:
                markers.append({
                    "time": t_val, "position": "belowBar", "color": "#e11d48",
                    "shape": "arrowUp", "text": f"♦Lv.{dv}"
                })
            elif dv < 0:
                markers.append({
                    "time": t_val, "position": "aboveBar", "color": "#16a34a",
                    "shape": "arrowDown", "text": f"❇Lv.{abs(dv)}"
                })

    if opts["smc"] and smc_full:
        for st_item in smc_full.get("structures", [])[-4:]:
            s_i, e_i = st_item["start_idx"], st_item["end_idx"]
            if 0 <= s_i < len(times) and 0 <= e_i < len(times) and s_i < e_i:
                smc_lines.append({
                    "color": "#dc2626" if st_item["bias"] == 1 else "#16a34a",
                    "style": 2,
                    "data": [{"time": times[s_i], "value": st_item["price"]}, {"time": times[e_i], "value": st_item["price"]}]
                })
        for ob in (smc_full.get("swing_obs", []) + smc_full.get("internal_obs", []))[-2:]:
            s_i = ob["start_idx"]
            if 0 <= s_i < len(times) - 1:
                ob_col = "rgba(225, 29, 72, 0.65)" if ob["bias"] == 1 else "rgba(22, 163, 74, 0.65)"
                smc_lines.append({"color": ob_col, "style": 1, "data": [{"time": times[s_i], "value": ob["top"]}, {"time": times[-1], "value": ob["top"]}]})
                smc_lines.append({"color": ob_col, "style": 1, "data": [{"time": times[s_i], "value": ob["bottom"]}, {"time": times[-1], "value": ob["bottom"]}]})

    payload = json.dumps({
        "is_intraday": is_intraday,
        "candles": candles, "volumes": volumes, "sqz_bars": sqz_bars,
        "kr": kr_line, "st10_up": st10_up, "st10_dn": st10_dn,
        "st50_up": st50_up, "st50_dn": st50_dn, "st100_up": st100_up, "st100_dn": st100_dn,
        "markers": markers, "smc_lines": smc_lines
    })

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <script src="https://unpkg.com"></script>
      <style>
        body {{ margin: 0; padding: 0; background: #ffffff; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
        .chart-wrap {{ border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; }}
        .pane-label {{ font-size: 11px; font-weight: 700; color: #475569; padding: 3px 10px; background: #f8fafc; border-top: 1px solid #e2e8f0; border-bottom: 1px solid #f1f5f9; }}
        .pane-label:first-child {{ border-top: none; }}
      </style>
    </head>
    <body>
      <div class="chart-wrap">
        <div class="pane-label">📈 K線主圖（紅漲綠跌｜藍線:核回歸｜紅綠線:Supertrend｜🚀起漲 & ♦轉折標記）</div>
        <div id="c_main" style="width:100%; height:450px;"></div>
        <div class="pane-label">📊 成交量（紅買綠賣）</div>
        <div id="c_vol" style="width:100%; height:110px;"></div>
        <div class="pane-label">⚡ Squeeze Momentum 擠壓動能（亮紅強攻 / 暗紅趨緩 / 亮綠弱殺 / 暗綠止跌）</div>
        <div id="c_sqz" style="width:100%; height:130px;"></div>
      </div>
      <script>
        const data = {payload};
        const baseOpts = {{
          layout: {{ textColor: '#1e293b', background: {{ type: 'solid', color: '#ffffff' }} }},
          grid: {{ vertLines: {{ color: '#f1f5f9' }}, horzLines: {{ color: '#f1f5f9' }} }},
          crosshair: {{ mode: 1 }},
          timeScale: {{ timeVisible: data.is_intraday, secondsVisible: false, borderColor: '#cbd5e1' }},
          rightPriceScale: {{ borderColor: '#cbd5e1', minimumWidth: 68 }}
        }};

        const cMain = LightweightCharts.createChart(document.getElementById('c_main'), baseOpts);
        const cVol = LightweightCharts.createChart(document.getElementById('c_vol'), {{ ...baseOpts, timeScale: {{ visible: false }} }});
        const cSqz = LightweightCharts.createChart(document.getElementById('c_sqz'), baseOpts);

        const candleSeries = cMain.addCandlestickSeries({{
          upColor: '#ef5350', downColor: '#26a69a', borderVisible: false,
          wickUpColor: '#ef5350', wickDownColor: '#26a69a'
        }});
        candleSeries.setData(data.candles);
        if (data.markers && data.markers.length > 0) candleSeries.setMarkers(data.markers);

        const addLine = (arr, color, width, style=0) => {{
          if (!arr || arr.length === 0) return;
          const s = cMain.addLineSeries({{ color, lineWidth: width, lineStyle: style, lastValueVisible: false, priceLineVisible: false }});
          s.setData(arr);
        }};
        addLine(data.kr, '#2563eb', 2, 0);
        addLine(data.st10_up, '#dc2626', 1, 0);
        addLine(data.st10_dn, '#16a34a', 1, 0);
        addLine(data.st50_up, '#ea580c', 2, 2);
        addLine(data.st50_dn, '#0d9488', 2, 2);
        addLine(data.st100_up, '#991b1b', 2, 1);
        addLine(data.st100_dn, '#15803d', 2, 1);

        if (data.smc_lines) {{
          data.smc_lines.forEach(item => addLine(item.data, item.color, 1, item.style));
        }}

        const volSeries = cVol.addHistogramSeries({{ priceFormat: {{ type: 'volume' }} }});
        volSeries.setData(data.volumes);

        const sqzSeries = cSqz.addHistogramSeries({{}});
        sqzSeries.setData(data.sqz_bars);

        // 三圖時間軸完全同步縮放與平移
        const charts = [cMain, cVol, cSqz];
        charts.forEach((c, idx) => {{
          c.timeScale().subscribeVisibleLogicalRangeChange(range => {{
            if (!range) return;
            charts.forEach((other, oIdx) => {{
              if (idx !== oIdx) other.timeScale().setVisibleLogicalRange(range);
            }});
          }});
        }});
        cMain.timeScale().fitContent();

        window.addEventListener('resize', () => {{
          const w = document.body.clientWidth;
          cMain.applyOptions({{ width: w }});
          cVol.applyOptions({{ width: w }});
          cSqz.applyOptions({{ width: w }});
        }});
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=765, scrolling=False)

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 POPCO V2 綜合戰情室",
    "⚡ AI 自由資金當沖回測",
    "🔥 昨日當沖排行",
    "🏦 上市櫃三大法人雷達"
])

with tab1:
    now_tw = datetime.now(TW_TZ)
    wd, hm = now_tw.weekday(), now_tw.hour * 100 + now_tw.minute
    in_session = (is_tw_market and wd < 5 and 900 <= hm <= 1335) or ((not is_tw_market) and ((wd < 5 and hm >= 2130) or (1 <= wd <= 5 and hm <= 500)))
    frag_interval = "15s" if (auto_refresh and in_session) else None

    @st.fragment(run_every=frag_interval)
    def render_war_room_live():
        df, meta = qd.fetch_popco_v2_model(yf_symbol, period=period, interval=interval)

        if df is not None and meta is not None and "error" not in meta:
            p_info = meta['popco']
            cards = meta['summary_cards']
            fund_info = meta.get('fundamental_info', {})
            smc_full = qe.compute_luxalgo_smc_full(df)
            last = df.iloc[-1]
            prev_c = df['Close'].iloc[-2]
            chg_pct = ((last['Close'] - prev_c) / prev_c) * 100
            chg_color = "#dc2626" if chg_pct >= 0 else "#16a34a"

            # 1. 緊湊型頂部狀態條
            pills = [
                f"<span class='strip-pill'>⚡ {meta.get('sync_source', '官方同步')} ({meta.get('latest_date', '')})</span>"
            ]
            mkt_8 = {}
            breadth = None
            if is_tw_market:
                mkt_8 = qe.get_market_8_signals()
                breadth = qd.fetch_market_breadth_and_sectors("")
                if mkt_8.get("curr"):
                    pills.append(f"<span class='strip-pill'>🧭 加權 {mkt_8['curr']} ({mkt_8['chg_pct']:+.2f}%)｜{mkt_8.get('advice', '')} ({mkt_8.get('score', 0):+d}分)</span>")
                if breadth and breadth.get("total_cnt", 0) > 0:
                    pills.append(
                        f"<span class='strip-pill'>📊 <span style='color:#dc2626;'>漲 {breadth['up_cnt']}(停{breadth['limit_up_cnt']})</span> / "
                        f"<span style='color:#16a34a;'>跌 {breadth['dn_cnt']}(停{breadth['limit_dn_cnt']})</span></span>"
                    )
            if auto_refresh and in_session:
                pills.append(f"<span class='strip-pill' style='color:#16a34a;'>🟢 盤中即時跳動中 ({datetime.now(TW_TZ).strftime('%H:%M:%S')})</span>")

            st.markdown(f"<div class='compact-strip'>{''.join(pills)}</div>", unsafe_allow_html=True)

            # 可展開的大盤細節 & 四大基本面量化模型面板
            c_exp1, c_exp2 = st.columns(2)
            with c_exp1:
                if is_tw_market and (mkt_8.get("signals") or breadth is not None):
                    total_sec_cnt = (len(breadth['up_sectors']) + len(breadth['dn_sectors'])) if breadth else 0
                    with st.expander(f"🏭 大盤 8 大燈號 & 台股全產業輪動（{total_sec_cnt} 產業）", expanded=False):
                        if mkt_8.get("signals"):
                            sig_html = " ｜ ".join([f"{'🔴' if ok else '⚪'} {name}" for name, ok in mkt_8["signals"]])
                            st.markdown(f"**5分K KD: K{mkt_8['k']} / D{mkt_8['d']}：** {sig_html}")
                        if breadth is not None:
                            cs1, cs2 = st.columns(2)
                            with cs1:
                                st.markdown(f"##### 🔴 上漲產業（{len(breadth['up_sectors'])}）")
                                if not breadth["up_sectors"].empty:
                                    st.dataframe(breadth["up_sectors"], use_container_width=True, hide_index=True)
                            with cs2:
                                st.markdown(f"##### 🟢 下跌產業（{len(breadth['dn_sectors'])}）")
                                if not breadth["dn_sectors"].empty:
                                    st.dataframe(breadth["dn_sectors"], use_container_width=True, hide_index=True)

            with c_exp2:
                with st.expander(f"💎 四大基本面量化分析模型（{fund_info.get('davis_tag', '估值檢視')}）", expanded=False):
                    if fund_info.get("applicable"):
                        f1, f2, f3, f4 = st.columns(4)
                        f1.metric("近四季 EPS", f"{fund_info.get('eps_ttm', 0):.2f} 元")
                        f2.metric("目前本益比 (PE)", f"{fund_info.get('pe', 0):.1f} x")
                        f3.metric("戴維斯雙擊評分", f"{fund_info.get('davis_score', 60)} 分")
                        f4.metric("PEG 本益成長比", f"{fund_info.get('peg', 0):.2f}" if fund_info.get("peg", 0) > 0 else "N/A")

                        rb = fund_info.get("river_bands", {})
                        if rb:
                            st.markdown("**📊 本益比河流位階價格帶：** " + " ｜ ".join([f"`{k}: {v}元`" for k, v in rb.items()]))
                        if fund_info.get("floor_5pct", 0) > 0:
                            st.markdown(f"**🛡️ 高殖利率下檔鐵底測算：** 5% 殖利率防禦價 **`{fund_info['floor_5pct']} 元`** ｜ 6% 殖利率鐵底價 **`{fund_info['floor_6pct']} 元`**（現金股利約 {fund_info.get('div_cash', 0)} 元）")
                    else:
                        st.info("目前標的為 ETF 或指數商品，已自動切換為「純技術與籌碼模式」。")

            # 2. POPCO V2 核心多空與戴維斯雙擊結論卡
            card_class = "diamond-bull" if p_info['side'] == "BULL" else ("diamond-bear" if p_info['side'] == "BEAR" else "diamond-neutral")
            card_html = (
                f"<div class='{card_class}'>"
                f"<div class='diamond-title'>{p_info['strength_title']}</div>"
                f"🎯 <b>操作區間參考：</b><code>{p_info['entry']}</code> ｜ "
                f"✅ <b>動態停利目標：</b><code>{p_info['tp']}</code> ｜ "
                f"🛑 <b>ATR 移動停損：</b><code>{p_info['sl']}</code> ｜ "
                f"💎 <b>基本面與估值：</b><code>{meta.get('pe_status', '')}</code>"
                f"</div>"
            )
            st.markdown(card_html, unsafe_allow_html=True)

            # 紅色高估值追高風控警示（當 PE 超過同業平均或觸及河流上緣時強制亮紅警告）
            for r_alert in meta.get("red_alerts", []):
                st.markdown(f"<div class='red-risk-box'>{r_alert}</div>", unsafe_allow_html=True)

            for warn in meta.get("safety_warnings", []):
                st.warning(warn)

            # 3. 五大核心指標快覽
            kpi_html = (
                f"<div class='kpi-grid'>"
                f"<div class='kpi-card'><div class='kpi-label'>最新報價 ({meta.get('latest_date', '')})</div><div class='kpi-val'>{last['Close']:.2f} <span style='color:{chg_color}; font-size:0.82rem;'>({chg_pct:+.2f}%)</span></div></div>"
                f"<div class='kpi-card'><div class='kpi-label'>ST 多空共振 (10/50/100)</div><div class='kpi-val'>{cards['st']}</div></div>"
                f"<div class='kpi-card'><div class='kpi-label'>Epanechnikov 核回歸</div><div class='kpi-val'>{cards['kernel']}</div></div>"
                f"<div class='kpi-card'><div class='kpi-label'>起漲型態 & 均量比</div><div class='kpi-val'>{meta.get('rev_tag', '無')} ({meta.get('vol_ratio', 1.0)}x)</div></div>"
                f"<div class='kpi-card'><div class='kpi-label'>LazyBear 擠壓動能</div><div class='kpi-val'>{cards['sqz']}</div></div>"
                f"</div>"
            )
            st.markdown(kpi_html, unsafe_allow_html=True)

            # 4. 內嵌 TradingView Lightweight Charts 專業看盤主圖（零套件依賴）
            chart_opts = {
                "diamonds": show_diamonds, "st10": show_st10, "st50": show_st50,
                "st100": show_st100, "kr": show_kr, "smc": show_smc_struct
            }
            _render_tv_lightweight_html(df, interval, smc_full, chart_opts)

            # 5. 六維度雷達圖與模型解析總表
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
                st.markdown("#### 📋 POPCO V2 六維度與戴維斯雙擊解析總表")
                st.dataframe(pd.DataFrame(meta['model_list']), use_container_width=True, hide_index=True)
        else:
            err = meta.get("error", "查無有效行情資料") if isinstance(meta, dict) else "查無有效行情資料"
            st.warning(f"無法載入 `{st.session_state['active_query']}`：{err}")

    render_war_room_live()

with tab2:
    st.subheader(f"⚡ {display_label} — AI 自由資金配置當沖回測（整張 1,000 股自動資金匹配）")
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
        st.info(f"🧠 **引擎模式**：{bt_sum.get('回測模式', '')} ｜ AI 依標的股價自由配置資金（平均單日配置 **{bt_sum.get('實際匹配本金', 0):,} 元**）")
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
