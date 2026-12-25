import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

st.set_page_config(page_title="台股量化看盤與策略訊號系統", layout="wide")

# 深色看盤風格樣式
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #e0e3eb; }
    div[data-testid="stMetricValue"] { font-size: 1.5rem; color: #26a69a; }
</style>
""", unsafe_allow_html=True)

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

@st.cache_data(ttl=1800)  # 快取 30 分鐘，避免超過免費 API 次數限制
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

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)
    # FinMind 欄位 max/min 對應最高/最低價
    df["high"] = df["max"].astype(float)
    df["low"] = df["min"].astype(float)
    df["open"] = df["open"].astype(float)
    df["close"] = df["close"].astype(float)
    df["vol_lots"] = df["Trading_Volume"].astype(float) / 1000.0  # 換算為「張」

    # 均線與成交量均線
    df["MA5"] = df["close"].rolling(5).mean()
    df["MA10"] = df["close"].rolling(10).mean()
    df["MA20"] = df["close"].rolling(20).mean()
    df["MA60"] = df["close"].rolling(60).mean()
    df["VOL_MA5"] = df["vol_lots"].rolling(5).mean()
    df["HIGH20"] = df["high"].rolling(20).max().shift(1)

    # 布林通道 (20, 2)
    std20 = df["close"].rolling(20).std()
    df["BB_UPPER"] = df["MA20"] + 2 * std20
    df["BB_LOWER"] = df["MA20"] - 2 * std20

    # RSI (14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    return df

def generate_signals(df: pd.DataFrame, strategy: str, use_market_filter: bool) -> pd.DataFrame:
    df = df.copy()
    df["signal"] = 0  # 1: 買進, -1: 賣出
    in_position = False
    entry_price = 0.0
    peak_price = 0.0

    for i in range(60, len(df)):
        row = df.iloc[i]
        market_ok = True if not use_market_filter else bool(row.get("taiex_bull", True))

        if not in_position:
            buy_cond = False
            if strategy == "1. 營收動能突破":
                buy_cond = (row.get("rev_yoy", 0) > 20) and row.get("rev_12m_high", False) and (row["close"] > row["MA20"])
            elif strategy == "2. 均線與量價突破":
                buy_cond = (row["MA5"] > row["MA20"] > row["MA60"]) and (row["close"] > row["HIGH20"]) and (row["vol_lots"] > row["VOL_MA5"] * 1.5)
            elif strategy == "3. 主力籌碼跟單":
                buy_cond = (row.get("inst_3d_buy", 0) > 0) and (row.get("inst_buy_days", 0) >= 3) and (row["close"] > row["MA20"])
            elif strategy == "4. 乖離均值回歸":
                buy_cond = (row["close"] <= row["BB_LOWER"]) and (row["RSI"] < 30)

            if buy_cond and market_ok:
                df.at[i, "signal"] = 1
                in_position = True
                entry_price = row["close"]
                peak_price = row["close"]
        else:
            peak_price = max(peak_price, row["close"])
            sell_cond = False
            if strategy == "1. 營收動能突破":
                sell_cond = (row.get("rev_yoy", 0) < 0) or (row["close"] < row["MA20"])
            elif strategy == "2. 均線與量價突破":
                sell_cond = (row["close"] < row["MA10"]) or (row["close"] < peak_price * 0.92)
            elif strategy == "3. 主力籌碼跟單":
                sell_cond = (row.get("inst_net", 0) < 0) and (row["close"] < row["open"]) and (row["close"] < row["MA10"])
            elif strategy == "4. 乖離均值回歸":
                sell_cond = (row["close"] >= row["MA20"]) or (row["RSI"] > 70)

            # 統一硬停損 -8%
            if row["close"] < entry_price * 0.92:
                sell_cond = True

            if sell_cond:
                df.at[i, "signal"] = -1
                in_position = False

    return df

# --- 側邊欄控制面板 ---
st.sidebar.title("⚙️ 真實市場監控設定")
stock_id = st.sidebar.text_input("台股代號（上市/上櫃/ETF）", value="2330")
days_back = st.sidebar.slider("載入歷史天數", min_value=120, max_value=730, value=365, step=30)
strategy = st.sidebar.selectbox(
    "選擇量化進出場策略",
    ["2. 均線與量價突破", "1. 營收動能突破", "3. 主力籌碼跟單", "4. 乖離均值回歸"]
)
use_market_filter = st.sidebar.checkbox("啟用大盤季線（60MA）多頭濾網", value=True)
api_token = st.sidebar.text_input("FinMind API Token（選填，免填亦可查）", type="password")

start_date = (datetime.now() - timedelta(days=days_back + 120)).strftime("%Y-%m-%d")

with st.spinner(f"正在抓取 {stock_id} 真實行情與籌碼數據..."):
    price_df = fetch_finmind("TaiwanStockPrice", stock_id, start_date, api_token)

if price_df.empty:
    st.error(f"找不到代號 `{stock_id}` 的資料，請確認代號是否正確或稍後再試（免費 API 每小時上限 300 次）。")
    st.stop()

df = compute_indicators(price_df)

# 抓取三大法人籌碼
inst_df = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", stock_id, start_date, api_token)
if not inst_df.empty:
    inst_df["net"] = (inst_df["buy"].astype(float) - inst_df["sell"].astype(float)) / 1000.0
    daily_inst = inst_df.groupby("date")["net"].sum().reset_index().rename(columns={"net": "inst_net"})
    df = pd.merge(df, daily_inst, on="date", how="left")
    df["inst_net"] = df["inst_net"].fillna(0)
    df["inst_3d_buy"] = df["inst_net"].rolling(3).sum()
    df["inst_buy_days"] = (df["inst_net"] > 0).rolling(3).sum()
else:
    df["inst_net"] = 0

# 抓取月營收並對齊交易日
rev_start = (datetime.now() - timedelta(days=days_back + 450)).strftime("%Y-%m-%d")
rev_df = fetch_finmind("TaiwanStockMonthRevenue", stock_id, rev_start, api_token)
if not rev_df.empty:
    rev_df = rev_df.sort_values(["revenue_year", "revenue_month"]).reset_index(drop=True)
    rev_df["rev_yoy"] = rev_df["revenue"].astype(float).pct_change(12) * 100
    rev_df["rev_12m_high"] = rev_df["revenue"].astype(float) >= rev_df["revenue"].astype(float).rolling(12).max()
    rev_df["ym"] = rev_df["date"].str.slice(0, 7)
    df["ym"] = df["date"].str.slice(0, 7)
    df = pd.merge(df, rev_df[["ym", "rev_yoy", "rev_12m_high"]], on="ym", how="left")

# 抓取加權指數計算大盤季線濾網
taiex_df = fetch_finmind("TaiwanStockPrice", "TAIEX", start_date, api_token)
if not taiex_df.empty:
    taiex_df = taiex_df.sort_values("date")
    taiex_df["taiex_close"] = taiex_df["close"].astype(float)
    taiex_df["taiex_ma60"] = taiex_df["taiex_close"].rolling(60).mean()
    taiex_df["taiex_bull"] = taiex_df["taiex_close"] > taiex_df["taiex_ma60"]
    df = pd.merge(df, taiex_df[["date", "taiex_bull"]], on="date", how="left")
    df["taiex_bull"] = df["taiex_bull"].ffill().fillna(True)

# 執行策略訊號與截取顯示區間
df = generate_signals(df, strategy, use_market_filter)
plot_df = df.tail(days_back).reset_index(drop=True)

# --- 頂部數據指標列 ---
latest = plot_df.iloc[-1]
prev = plot_df.iloc[-2]
change = latest["close"] - prev["close"]
pct = (change / prev["close"]) * 100

st.title(f"📈 台股真實市場看盤看板 — {stock_id}")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("最新收盤價", f"{latest['close']:.2f}", f"{change:+.2f} ({pct:+.2f}%)")
c2.metric("成交張數", f"{int(latest['vol_lots']):,} 張")
c3.metric("三大法人當日買賣超", f"{int(latest['inst_net']):+,} 張")
c4.metric("最新月營收 YoY", f"{latest.get('rev_yoy', 0):.1f}%" if pd.notna(latest.get("rev_yoy")) else "N/A")
c5.metric("大盤季線環境", "多頭 (站上60MA)" if latest.get("taiex_bull", True) else "空頭 (跌破60MA)")

# --- 繪製類 TradingView 互動 K 線圖 ---
fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
    row_heights=[0.6, 0.2, 0.2],
    subplot_titles=("日 K 線與策略進出場訊號", "成交量 (張) 與三大法人買賣超", "RSI (14) 動能指標")
)

# 主圖 K 線（台股紅漲綠跌配色）
fig.add_trace(go.Candlestick(
    x=plot_df["date"], open=plot_df["open"], high=plot_df["high"],
    low=plot_df["low"], close=plot_df["close"],
    increasing_line_color="#ef5350", decreasing_line_color="#26a69a", name="K線"
), row=1, col=1)

# 均線與布林通道
fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA5"], line=dict(color="#ffeb3b", width=1), name="5MA"), row=1, col=1)
fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA20"], line=dict(color="#29b6f6", width=1.2), name="20MA"), row=1, col=1)
fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["MA60"], line=dict(color="#ab47bc", width=1.5), name="60MA"), row=1, col=1)

if strategy == "4. 乖離均值回歸":
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["BB_UPPER"], line=dict(color="rgba(255,255,255,0.3)", dash="dot"), name="布林上軌"), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["BB_LOWER"], line=dict(color="rgba(255,255,255,0.3)", dash="dot"), name="布林下軌"), row=1, col=1)

# 買賣訊號標記
buys = plot_df[plot_df["signal"] == 1]
sells = plot_df[plot_df["signal"] == -1]
fig.add_trace(go.Scatter(
    x=buys["date"], y=buys["low"] * 0.985, mode="markers+text",
    marker=dict(symbol="triangle-up", size=12, color="#ff5252"),
    text=["買進"] * len(buys), textposition="bottom center", name="策略買點"
), row=1, col=1)
fig.add_trace(go.Scatter(
    x=sells["date"], y=sells["high"] * 1.015, mode="markers+text",
    marker=dict(symbol="triangle-down", size=12, color="#00e676"),
    text=["賣出"] * len(sells), textposition="top center", name="策略賣點"
), row=1, col=1)

# 副圖 1：成交量
vol_colors = ["#ef5350" if c >= o else "#26a69a" for c, o in zip(plot_df["close"], plot_df["open"])]
fig.add_trace(go.Bar(x=plot_df["date"], y=plot_df["vol_lots"], marker_color=vol_colors, name="成交張數"), row=2, col=1)

# 副圖 2：RSI
fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["RSI"], line=dict(color="#ffa726", width=1.3), name="RSI(14)"), row=3, col=1)
fig.add_hline(y=70, line_dash="dash", line_color="rgba(239,83,80,0.5)", row=3, col=1)
fig.add_hline(y=30, line_dash="dash", line_color="rgba(38,166,154,0.5)", row=3, col=1)

fig.update_layout(
    height=780, template="plotly_dark", xaxis_rangeslider_visible=False,
    hovermode="x unified", margin=dict(l=20, r=20, t=40, b=20)
)
fig.update_xaxes(type="category", nticks=12)
st.plotly_chart(fig, use_container_width=True)

# --- 歷史訊號明細表 ---
st.subheader("📋 策略歷史觸發紀錄")
signals_table = plot_df[plot_df["signal"] != 0][["date", "signal", "close", "vol_lots", "inst_net", "RSI"]].copy()
if not signals_table.empty:
    signals_table["動作"] = signals_table["signal"].map({1: "🟢 進場買進", -1: "🔴 出場賣出"})
    signals_table = signals_table[["date", "動作", "close", "vol_lots", "inst_net", "RSI"]]
    signals_table.columns = ["日期", "訊號", "觸發收盤價", "成交張數", "法人買賣超(張)", "RSI"]
    st.dataframe(signals_table.iloc[::-1], use_container_width=True, hide_index=True)
else:
    st.info("此觀察區間內尚未觸發該策略的買賣訊號，可嘗試切換其他策略或關閉大盤濾網觀察。")
