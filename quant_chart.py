import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_pro_kline_chart(
    df: pd.DataFrame,
    symbol: str,
    name: str,
    obs: list = None,
    msbs: list = None,
    kb: list = None,
) -> go.Figure:
  """繪製全白底、專業級 K 線主圖 (含均線、Kalman趨勢線、Order Block、VWAP、成交量與 RSI)"""
  fig = make_subplots(
      rows=3,
      cols=1,
      shared_xaxes=True,
      vertical_spacing=0.04,
      row_heights=[0.62, 0.18, 0.20],
  )

  # 1. K線主圖 (台股紅漲綠跌)
  fig.add_trace(
      go.Candlestick(
          x=df.index,
          open=df["open"],
          high=df["high"],
          low=df["low"],
          close=df["close"],
          name="K線",
          increasing_line_color="#ef4444",
          increasing_fillcolor="#ef4444",
          decreasing_line_color="#10b981",
          decreasing_fillcolor="#10b981",
      ),
      row=1,
      col=1,
  )

  # 均線與 Kalman 趨勢線
  if "ma5" in df.columns:
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ma5"],
            name="MA5",
            line=dict(color="#f59e0b", width=1.2),
        ),
        row=1,
        col=1,
    )
  if "ma20" in df.columns:
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ma20"],
            name="MA20",
            line=dict(color="#3b82f6", width=1.5),
        ),
        row=1,
        col=1,
    )
  if "kalman_trend" in df.columns:
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["kalman_trend"],
            name="Kalman Trend",
            line=dict(color="#8b5cf6", width=2.2),
        ),
        row=1,
        col=1,
    )
  if "vwap" in df.columns:
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["vwap"],
            name="VWAP均價",
            line=dict(color="#ec4899", width=1.5, dash="dot"),
        ),
        row=1,
        col=1,
    )

  # 繪製 Order Block 訂單塊區域
  if obs:
    for ob in obs:
      fill_color = (
          "rgba(239, 68, 68, 0.12)"
          if ob.get("bullish")
          else "rgba(16, 185, 129, 0.12)"
      )
      border_color = (
          "rgba(239, 68, 68, 0.5)"
          if ob.get("bullish")
          else "rgba(16, 185, 129, 0.5)"
      )
      fig.add_shape(
          type="rect",
          x0=ob["start_date"],
          x1=ob["end_date"],
          y0=ob["bottom"],
          y1=ob["top"],
          fillcolor=fill_color,
          line=dict(color=border_color, width=1),
          row=1,
          col=1,
      )

  # 2. 成交量副圖
  if "volume" in df.columns:
    colors = [
        "#ef4444" if c >= o else "#10b981"
        for c, o in zip(df["close"], df["open"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["volume"],
            name="成交量(張)",
            marker_color=colors,
            opacity=0.8,
        ),
        row=2,
        col=1,
    )
    if "vol_ma" in df.columns:
      fig.add_trace(
          go.Scatter(
              x=df.index,
              y=df["vol_ma"],
              name="量均線",
              line=dict(color="#6366f1", width=1.2),
          ),
          row=2,
          col=1,
      )

  # 3. RSI 副圖
  if "rsi" in df.columns:
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["rsi"],
            name="RSI",
            line=dict(color="#0ea5e9", width=1.5),
        ),
        row=3,
        col=1,
    )
    fig.add_hline(
        y=70, line_dash="dash", line_color="#ef4444", opacity=0.5, row=3, col=1
    )
    fig.add_hline(
        y=30, line_dash="dash", line_color="#10b981", opacity=0.5, row=3, col=1
    )

  # 全白底主題設定
  fig.update_layout(
      title=dict(
          text=f"<b>{symbol} {name} — 量化多維度技術分析圖表</b>",
          font=dict(size=18, color="#1e293b"),
      ),
      template="plotly_white",
      paper_bgcolor="#ffffff",
      plot_bgcolor="#ffffff",
      font=dict(color="#334155"),
      xaxis_rangeslider_visible=False,
      height=720,
      margin=dict(l=40, r=40, t=60, b=40),
      legend=dict(
          orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1
      ),
  )
  fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
  fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
  return fig
