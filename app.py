import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta, timezone
import time

st.set_page_config(page_title="台股當沖即時突破雷達與量化看盤系統", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #0b0e14; color: #e0e3eb; }
    div[data-testid="stMetricValue"] { font-size: 1.3rem; color: #26a69a; }
    .alert-box {
        background-color: rgba(239, 83, 80, 0.18);
        border-left: 4px solid #ff5252;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 10px;
    }
    .level-card {
        background-color: #151924;
        border: 1px solid #2a2e39;
        border-radius: 8px;
        padding: 15px;
    }
</style>
""", unsafe_allow_html=True)

TW_TZ = timezone(timedelta(hours=8))
FINMIND_URL = "https://finmindtrade.com"
TWSE_MIS_URL = "https://twse.com.tw"

# ==========================================
# 1. 手機即時推播函數 (Discord / Telegram)
# ==========================================
def send_push_notification(msg: str, discord_url: str = "", tg_token: str = "", tg_chat_id: str = ""):
    sent = False
    if discord_url.strip():
        try:
            requests.post(discord_url.strip(), json={"content": msg}, timeout=5)
            sent = True
        except Exception:
            pass
    if tg_token.strip() and tg_chat_id.strip():
        try:
            url = f"https://telegram.org{tg_token.strip()}/sendMessage"
            requests.post(url, json={"chat_id": tg_chat_id.strip(), "text": msg}, timeout=5)
            sent = True
        except Exception:
            pass
    return sent

# ==========================================
# 2. 證交所/櫃買中心 盤中即時報價抓取
# ==========================================
def fetch_realtime_quotes(symbols: list) -> pd.DataFrame:
    if not symbols:
        return pd.DataFrame()
    # 同時查詢上市(tse)與上櫃(otc)代碼
    ex_ch_list = []
    for s in symbols:
        s = s.strip()
        if s:
            ex_ch_list.append(f"tse_{s}.tw")
            ex_ch_list.append(f"otc_{s}.tw")
    ex_ch = "|".join(ex_ch_list)
    params = {"ex_ch": ex_ch, "json": "1", "delay": "0", "_": int(time.time() * 1000)}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(TWSE_MIS_URL, params=params, headers=headers, timeout=8)
        data = res.json()
        rows = []
        for item in data.get("msgArray", []):
            code = item.get("c", "")
            name = item.get("n", "")
            # z 為最近成交價，若盤中撮合暫無 z 則取最佳買價或昨收
            z_str = item.get("z", "-")
            y_str = item.get("y", "0")
            o_str = item.get("o", "-")
            h_str = item.get("h", "-")
            l_str = item.get("l", "-")
            v_str = item.get("v", "0")

            if y_str in ("-", "", None):
                continue
            prev_close = float(y_str)
            price = float(z_str) if z_str not in ("-", "", None) else prev_close
            open_p = float(o_str) if o_str not in ("-", "", None) else price
            high_p = float(h_str) if h_str not in ("-", "", None) else price
            low_p = float(l_str) if l_str not in ("-", "", None) else price
            vol_lots = int(float(v_str)) if v_str not in ("-", "", None) else 0

            # 盤中即時 VWAP 估算（典型價近似法：(開+高+低+2*現價)/5，實際逐筆可用成交金額/股數）
            intraday_vwap = round((open_p + high_p + low_p + price * 2) / 5.0, 2)
            chg_pct = ((price - prev_close) / prev_close) * 100 if prev_close > 0 else 0

            rows.append({
                "代號": code,
                "名稱": name,
                "現價": price,
                "昨收": prev_close,
                "漲跌幅(%)": round(chg_pct, 2),
                "開盤": open_p,
                "最高": high_p,
                "最低": low_p,
                "累計張數": vol_lots,
                "即時VWAP": intraday_vwap,
                "更新時間": item.get("t", "")
            })
        if rows:
            df_rt = pd.DataFrame(rows).drop_duplicates(subset=["代號"])
            return df_rt
    except Exception:
        pass
    return pd.DataFrame()

# ==========================================
# 3. 盤後歷史 K 線與技術指標（波段看盤用）
# ==========================================
@st.cache_data(ttl=1800)
def fetch_finmind(dataset: str, data_id: str, start_date: str, token: str = "") -> pd.DataFrame:
    params = {"dataset": dataset, "data_id": data_id, "start_date": start_date}
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        res = requests.get(FINMIND_URL, params=params, headers=headers, timeout=15)
        data = res.json()
        if data.get("status") == 200 and data.get("data"):
            return pd.DataFrame(data["data"])
    except Exception:
        pass
    return pd.DataFrame()

def compute_daily_indicators(df: pd.DataFrame, vol_mult: float = 1.3) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)
    df["high"] = df["max"].astype(float)
    df["low"] = df["min"].astype(float)
    df["open"] = df["open"].astype(float)
    df["close"] = df["close"].astype(float)
    df["vol_lots"] = df["Trading_Volume"].astype(float) / 1000.0

    df["MA5"] = df["close"].rolling(5).mean()
    df["MA10"] = df["close"].rolling(10).mean()
    df["MA20"] = df["close"].rolling(20).mean()
    df["MA60"] = df["close"].rolling(60).mean()
    df["VOL_MA5"] = df["vol_lots"].rolling(5).mean()
    df["HIGH20"] = df["high"].rolling(20).max().shift(1)

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    df["VWAP20"] = (typical_price * df["vol_lots"]).rolling(20).sum() / df["vol_lots"].rolling(20).sum().replace(0, np.nan)

    df["vwap_cross_up"] = (df["close"] > df["VWAP20"]) & (df["close"].shift(1) <= df["VWAP20"].shift(1))
    range10_high = df["high"].rolling(10).max().shift(1)
    range10_low = df["low"].rolling(10).min().shift(1)
    df["orb_breakout"] = (((range10_high - range10_low) / range10_low) < 0.12) & (df["close"] > range10_high) & (df["vol_lots"] > df["VOL_MA5"] * vol_mult)

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    return df

def detect_zones(plot_df: pd.DataFrame, rr_ratio: float = 2.0):
    recent = plot_df.tail(60)
    latest = plot_df.iloc[-1]
    curr_close = latest["close"]
    atr = latest["ATR14"] if pd.notna(latest["ATR14"]) else curr_close * 0.025

    res_top = float(recent["high"].max())
    res_bottom = max(res_top - atr * 0.8, curr_close * 1.005) if res_top > curr_close else res_top * 1.02
    sup_bottom = float(plot_df.tail(25)["low"].min())
    sup_top = min(sup_bottom + atr * 0.8, curr_close * 0.995)

    recent_5d_high = float(plot_df.tail(5)["high"].max())
    pred_entry = round(recent_5d_high + atr * 0.15, 2) if curr_close >= latest["VWAP20"] else round(max(latest["VWAP20"], latest["MA20"]), 2)
    pred_stop = round(max(pred_entry - atr * 1.5, sup_bottom * 0.99), 2)
    risk = max(pred_entry - pred_stop, atr)
    pred_target = round(max(pred_entry + risk * rr_ratio, res_top), 2)

    return {
        "res_top": round(res_top, 2), "res_bottom": round(res_bottom, 2),
        "sup_top": round(sup_top, 2), "sup_bottom": round(sup_bottom, 2),
        "pred_entry": pred_entry, "pred_stop": pred_stop, "pred_target": pred_target
    }

# ==========================================
# 4. 多層次側邊欄導航選單
# ==========================================
st.sidebar.title("🧭 量化交易與當沖導航中心")

# 第一層：主模式切換
app_mode = st.sidebar.radio(
    "【第一層】選擇操作模式",
    [
        "⚡ 當沖即時突破監控 ＋ 推播雷達",
        "📈 單股深度 K 線與壓力預測",
        "🔍 自選股盤後多策略掃描"
    ],
    index=0
)

st.sidebar.markdown("---")

# 第二層（折疊選單 1）：當沖即時監控與推播設定
with st.sidebar.expander("⚡ 【第二層】當沖突破條件與手機推播", expanded=True):
    watchlist_str = st.text_area("監控股票代號（逗號分隔）", value="2330, 2317, 2454, 2382, 3231, 2603, 3017, 2303, 2881", height=75)
    orb_minutes = st.selectbox("ORB 開盤區間鎖定時間", [15, 30], index=0, help="09:00 開盤後前 N 分鐘高低點作為當沖箱型區間")
    breakout_pct_thresh = st.slider("當日漲幅突破門檻 (%)", min_value=1.0, max_value=7.0, value=2.5, step=0.5)
    min_vol_lots = st.number_input("最小成交張數濾網 (張)", min_value=100, max_value=50000, value=1500, step=500)
    auto_refresh = st.checkbox("開啟盤中自動輪詢監控（每 15 秒）", value=False)

    st.markdown("**📲 手機即時通知設定（選填）**")
    discord_webhook = st.text_input("Discord Webhook 網址", type="password", placeholder="https://discord.com...")
    tg_bot_token = st.text_input("Telegram Bot Token", type="password")
    tg_chat_id = st.text_input("Telegram Chat ID")
    if st.button("🔔 發送測試推播通知"):
        ok = send_push_notification("✅ 【台股當沖雷達】測試通知成功！突破訊號將即時發送至此。", discord_webhook, tg_bot_token, tg_chat_id)
        st.success("測試通知已發送！") if ok else st.warning("請先填寫 Discord Webhook 或 Telegram 設定。")

# 第二層（折疊選單 2）：波段看盤圖層與策略參數
with st.sidebar.expander("📐 【第二層】波段 K 線圖層與參數", expanded=False):
    days_back = st.slider("K 線顯示天數", min_value=60, max_value=365, value=150, step=15)
    show_zones = st.checkbox("顯示壓力區與支撐區", value=True)
    show_predictions = st.checkbox("顯示進/出場預測點位線", value=True)
    show_vwap = st.checkbox("顯示 VWAP 成本線與買點", value=True)
    show_orb = st.checkbox("顯示 ORB 區間突破標記", value=True)
    vol_mult = st.slider("波段突破量能倍數", min_value=1.0, max_value=3.0, value=1.3, step=0.1)
    rr_ratio = st.slider("停利風險報酬比 (1:N)", min_value=1.5, max_value=4.0, value=2.0, step=0.5)
    api_token = st.text_input("FinMind Token（盤後資料選填）", type="password")

# 初始化 Session State 記錄開盤區間高低點與已發送通知
if "orb_ranges" not in st.session_state:
    st.session_state.orb_ranges = {}
if "sent_alerts" not in st.session_state:
    st.session_state.sent_alerts = set()

# ==========================================
# 模式 1：當沖即時突破監控 ＋ 推播雷達
# ==========================================
if app_mode == "⚡ 當沖即時突破監控 ＋ 推播雷達":
    now_tw = datetime.now(TW_TZ)
    st.title("⚡ 台股當沖即時突破監控雷達（ORB ＋ VWAP ＋ 爆量突破）")
    st.caption(f"台灣時間：{now_tw.strftime('%Y-%m-%d %H:%M:%S')} ｜ 交易時段：09:00 ~ 13:30（非盤中時段將顯示最新一盤收盤數據供測試）")

    symbols = [s.strip() for s in watchlist_str.split(",") if s.strip()]
    rt_df = fetch_realtime_quotes(symbols)

    if rt_df.empty:
        st.warning("目前無法取得即時報價（可能為證交所系統維護或網路延遲），請稍後點擊重新整理。")
    else:
        # 計算 ORB 開盤區間與即時突破條件
        orb_cutoff = now_tw.replace(hour=9, minute=orb_minutes, second=0, microsecond=0)
        is_orb_forming = (now_tw.hour == 9 and now_tw.minute < orb_minutes)

        triggered_rows = []
        status_list = []

        for _, row in rt_df.iterrows():
            code = row["代號"]
            price = row["現價"]
            high_p = row["最高"]
            low_p = row["最低"]
            open_p = row["開盤"]
            vwap = row["即時VWAP"]
            vol = row["累計張數"]
            chg = row["漲跌幅(%)"]

            # 紀錄開盤前 N 分鐘高低點作為 ORB 區間
            if code not in st.session_state.orb_ranges or is_orb_forming:
                st.session_state.orb_ranges[code] = {"orb_high": high_p, "orb_low": low_p}

            orb_h = st.session_state.orb_ranges[code]["orb_high"]
            orb_l = st.session_state.orb_ranges[code]["orb_low"]

            # 當沖多方突破三大條件判定
            cond_orb = (price > orb_h) and (price > open_p) and (not is_orb_forming)
            cond_vwap = (price > vwap) and (chg >= breakout_pct_thresh)
            cond_vol = (vol >= min_vol_lots)

            signals = []
            if cond_orb and cond_vol:
                signals.append("🔥 ORB開盤區間突破")
            if cond_vwap and cond_vol:
                signals.append("🟠 帶量站上即時VWAP")
            if price >= high_p * 0.998 and chg >= breakout_pct_thresh and cond_vol:
                signals.append("🚀 創當日新高動能")

            sig_text = " / ".join(signals) if signals else "⏳ 區間震盪觀察"
            status_list.append(sig_text)

            # 當沖即時停利停損建議（以即時 VWAP 為防守線）
            day_stop = round(min(vwap * 0.992, orb_l), 2)
            day_target = round(price + (price - day_stop) * 1.5, 2)

            if signals:
                triggered_rows.append({
                    "代號": code, "名稱": row["名稱"], "現價": price, "漲跌幅(%)": chg,
                    "觸發突破訊號": sig_text, "即時VWAP": vwap, "ORB高點": orb_h,
                    "當沖停利目標": day_target, "當沖防守停損": day_stop, "累計張數": vol
                })
                # 發送手機推播（每檔同日同訊號僅推播一次，避免洗版）
                alert_key = f"{now_tw.strftime('%Y-%m-%d')}_{code}_{sig_text}"
                if alert_key not in st.session_state.sent_alerts:
                    push_msg = (
                        f"🚨 【台股當沖突破警示】{code} {row['名稱']}\n"
                        f"• 訊號：{sig_text}\n"
                        f"• 現價：{price} 元 ({chg:+.2f}%)\n"
                        f"• 即時 VWAP：{vwap} ｜ ORB 突破點：{orb_h}\n"
                        f"• 建議停利：{day_target} ｜ 防守停損：{day_stop}\n"
                        f"• 累計成交：{vol:,} 張 ({row['更新時間']})"
                    )
                    if send_push_notification(push_msg, discord_webhook, tg_bot_token, tg_chat_id):
                        st.session_state.sent_alerts.add(alert_key)

        rt_df["突破訊號狀態"] = status_list

        # 頂部即時警示橫幅
        if triggered_rows:
            st.subheader(f"🚨 即時觸發突破標的（共 {len(triggered_rows)} 檔）")
            for tr in triggered_rows:
                st.markdown(f"""
                <div class="alert-box">
                    <b>【{tr['代號']} {tr['名稱']}】</b> 現價 <b>{tr['現價']}</b> ({tr['漲跌幅(%)']:+.2f}%) — <b>{tr['觸發突破訊號']}</b><br>
                    <small>即時 VWAP 成本：{tr['即時VWAP']} ｜ ORB 突破價：{tr['ORB高點']} ｜ 🎯 當沖停利：{tr['當沖停利目標']} ｜ 🛑 當沖停損：{tr['當沖防守停損']} ｜ 成交量：{tr['累計張數']:,} 張</small>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("目前監控清單尚未有股票同時滿足「突破門檻 ＋ 最小成交量濾網」，系統持續監控中。")

        # 全部自選股即時報價總表
        st.subheader("📡 自選股盤中即時報價與 VWAP / ORB 監控表")
        st.dataframe(rt_df, use_container_width=True, hide_index=True)

    # 自動輪詢刷新機制
    if auto_refresh:
        time.sleep(15)
        st.rerun()
    else:
        if st.button("🔄 立即手動更新最新報價"):
            st.rerun()

# ==========================================
# 模式 2：單股深度 K 線與壓力預測
# ==========================================
elif app_mode == "📈 單股深度 K 線與壓力預測":
    col_t, col_in = st.columns([3, 1])
    with col_in:
        stock_id = st.text_input("🔎 輸入台股代號（如 2330）", value="2330").strip()
    with col_t:
        st.title(f"📈 {stock_id} 深度 K 線、壓力支撐區與預測點位")

    start_date = (datetime.now() - timedelta(days=days_back + 150)).strftime("%Y-%m-%d")
    price_df = fetch_finmind("TaiwanStockPrice", stock_id, start_date, api_token)

    if price_df.empty:
        st.error(f"找不到代號 `{stock_id}` 的歷史資料，請確認代號或稍後再試。")
        st.stop()

    df = compute_daily_indicators(price_df, vol_mult=vol_mult)
    plot_df = df.tail(days_back).reset_index(drop=True)
    levels = detect_zones(plot_df, rr_ratio=rr_ratio)

    latest = plot_df.iloc[-1]
    prev = plot_df.iloc[-2]
    chg = latest["close"] - prev["close"]
    pct = (chg / prev["close"]) * 100

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("最新收盤價", f"{latest['close']:.2f}", f"{chg:+.2f} ({pct:+.2f}%)")
    c2.metric("20日 VWAP 成本", f"{latest['VWAP20']:.2f}")
    c3.metric("上檔壓力區", f"{levels['res_bottom']} ~ {levels['res_top']}")
    c4.metric("🎯 預測突破進場", f"{levels['pred_entry']}")
    c5.metric("💰 預測目標停利", f"{levels['pred_target']}")
    c6.metric("🛡️ 預測防守停損", f"{levels['pred_stop']}")

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.65, 0.18, 0.17],
        subplot_titles=("日 K 線 ＋ 壓力支撐區 ＋ VWAP/ORB 標記 ＋ 預測點位線", "成交量 (張)", "RSI (14)")
    )

    fig.add_trace(go.Candlestick(
        x=plot_df["date"], open=plot_df["open"], high=plot_df["high"],
        low=plot_df["low"], close=plot_df["close"],
        increasing_line_color="#ef5350", decreasing_line_color="#26a69a", name="日K線"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA5"], line=dict(color="#ffd54f", width=1), name="5MA"), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA20"], line=dict(color="#4fc3f7", width=1.2), name="20MA"), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA60"], line=dict(color="#ba68c8", width=1.4), name="60MA"), row=1, col=1)

    if show_vwap:
        fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["VWAP20"], line=dict(color="#ff9800", width=2), name="VWAP(20日成本)"), row=1, col=1)
        vwap_pts = plot_df[plot_df["vwap_cross_up"]]
        fig.add_trace(go.Scatter(
            x=vwap_pts["date"], y=vwap_pts["low"] * 0.99, mode="markers+text",
            marker=dict(symbol="diamond", size=9, color="#ff9800"),
            text=["VWAP買"] * len(vwap_pts), textposition="bottom center", name="VWAP突破"
        ), row=1, col=1)

    if show_orb:
        orb_pts = plot_df[plot_df["orb_breakout"]]
        fig.add_trace(go.Scatter(
            x=orb_pts["date"], y=orb_pts["high"] * 1.01, mode="markers+text",
            marker=dict(symbol="star", size=11, color="#00e5ff"),
            text=["ORB突破"] * len(orb_pts), textposition="top center", name="ORB突破"
        ), row=1, col=1)

    if show_zones:
        fig.add_hrect(y0=levels["res_bottom"], y1=levels["res_top"], fillcolor="rgba(239,83,80,0.16)", line_width=0, annotation_text="壓力區", row=1, col=1)
        fig.add_hrect(y0=levels["sup_bottom"], y1=levels["sup_top"], fillcolor="rgba(38,166,154,0.16)", line_width=0, annotation_text="支撐區", row=1, col=1)

    if show_predictions:
        fig.add_hline(y=levels["pred_target"], line_dash="dash", line_color="#00e676", annotation_text=f"停利 {levels['pred_target']}", row=1, col=1)
        fig.add_hline(y=levels["pred_entry"], line_dash="dot", line_color="#29b6f6", annotation_text=f"進場 {levels['pred_entry']}", row=1, col=1)
        fig.add_hline(y=levels["pred_stop"], line_dash="dash", line_color="#ff5252", annotation_text=f"停損 {levels['pred_stop']}", row=1, col=1)

    vol_colors = ["#ef5350" if c >= o else "#26a69a" for c, o in zip(plot_df["close"], plot_df["open"])]
    fig.add_trace(go.Bar(x=plot_df["date"], y=plot_df["vol_lots"], marker_color=vol_colors, name="成交張數"), row=2, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["RSI"], line=dict(color="#ffa726", width=1.3), name="RSI(14)"), row=3, col=1)

    fig.update_layout(height=800, template="plotly_dark", xaxis_rangeslider_visible=False, hovermode="x unified", margin=dict(l=15, r=15, t=40, b=15))
    fig.update_xaxes(type="category", nticks=12)
    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 模式 3：自選股盤後多策略掃描
# ==========================================
else:
    st.title("🔍 自選股盤後多策略掃描器")
    symbols = [s.strip() for s in watchlist_str.split(",") if s.strip()]
    if st.button("🚀 開始掃描全清單盤後訊號", type="primary"):
        scan_start = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")
        results = []
        bar = st.progress(0)
        for idx, sym in enumerate(symbols):
            p_df = fetch_finmind("TaiwanStockPrice", sym, scan_start, api_token)
            if not p_df.empty and len(p_df) >= 60:
                d = compute_daily_indicators(p_df, vol_mult=vol_mult)
                lv = detect_zones(d.tail(90), rr_ratio=rr_ratio)
                last = d.iloc[-1]
                prev = d.iloc[-2]
                chg = ((last["close"] - prev["close"]) / prev["close"]) * 100
                tags = []
                if d.tail(3)["vwap_cross_up"].any(): tags.append("🟠 VWAP突破")
                if d.tail(3)["orb_breakout"].any(): tags.append("🔵 ORB突破")
                results.append({
                    "股票代號": sym, "最新日期": last["date"], "收盤價": round(last["close"], 2),
                    "漲跌幅(%)": round(chg, 2), "近3日訊號": " / ".join(tags) if tags else "⚪ 觀察中",
                    "壓力區": f"{lv['res_bottom']}~{lv['res_top']}", "預測進場": lv["pred_entry"], "防守停損": lv["pred_stop"]
                })
            bar.progress((idx + 1) / len(symbols))
            time.sleep(0.15)
        bar.empty()
        if results:
            st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
