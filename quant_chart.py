import plotly.graph_objects as go
from plotly.subplots import make_subplots

def build_tv_chart(pdf, obs, k_boxes, lv, cstyle, cfg):
    is_tw = "台股" in cstyle
    up_col = "#f23645" if is_tw else "#089981"
    dn_col = "#089981" if is_tw else "#f23645"

    x_labels = pdf["dt"].dt.strftime("%m-%d %H:%M") if "dt" in pdf.columns else pdf.index.astype(str)

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        vertical_spacing=0.025, row_heights=[0.64, 0.14, 0.22]
    )

    # 1. 主 K 線圖
    fig.add_trace(go.Candlestick(
        x=x_labels,
        open=pdf["open"], high=pdf["high"],
        low=pdf["low"], close=pdf["close"],
        increasing_line_color=up_col, increasing_fillcolor=up_col,
        decreasing_line_color=dn_col, decreasing_fillcolor=dn_col,
        name="K線"
    ), row=1, col=1)

    # 2. BigBeluga Kalman 趨勢線
    if cfg.get("kalman", True) and "K_SHORT" in pdf.columns:
        fig.add_trace(go.Scatter(x=x_labels, y=pdf["K_SHORT"], mode="lines", name="Kalman短", line=dict(color="#2962ff", width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=pdf["K_LONG"], mode="lines", name="Kalman長", line=dict(color="#ff9800", width=1.8, dash="dot")), row=1, col=1)

    # 3. LuxAlgo 訂單塊 (Order Blocks)
    if cfg.get("ob", True) and obs:
        for ob in obs:
            x0_idx = max(0, min(len(x_labels) - 1, ob["x0"]))
            x1_idx = max(0, min(len(x_labels) - 1, ob["x1"]))
            fill_c = "rgba(8, 153, 129, 0.16)" if ob["bull"] else "rgba(242, 54, 69, 0.16)"
            line_c = "rgba(8, 153, 129, 0.65)" if ob["bull"] else "rgba(242, 54, 69, 0.65)"
            fig.add_shape(
                type="rect", x0=x_labels.iloc[x0_idx], x1=x_labels.iloc[x1_idx],
                y0=ob["bot"], y1=ob["top"], fillcolor=fill_c, line=dict(color=line_c, width=1),
                row=1, col=1
            )

    # 4. 均線 / VWAP / POC
    if cfg.get("ema", True):
        fig.add_trace(go.Scatter(x=x_labels, y=pdf["EMA20"], mode="lines", name="EMA20", line=dict(color="#ab47bc", width=1.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=pdf["EMA50"], mode="lines", name="EMA50", line=dict(color="#00acc1", width=1.2)), row=1, col=1)
    if cfg.get("vwap", True) and "VWAP" in pdf.columns:
        fig.add_trace(go.Scatter(x=x_labels, y=pdf["VWAP"], mode="lines", name="VWAP", line=dict(color="#f59e0b", width=1.6, dash="dash")), row=1, col=1)
    if cfg.get("poc", True) and "POC" in pdf.columns:
        fig.add_hline(y=float(pdf["POC"].iloc[-1]), line_dash="dot", line_color="#64748b", annotation_text="POC", row=1, col=1)

    # 5. 進場 / 停利(+5%) / 停損(-3%) 水平線
    if cfg.get("zones", True) and lv:
        fig.add_hline(y=lv["pred_entry"], line_color="#2962ff", line_width=1.2, annotation_text=f"進場 {lv['pred_entry']}", row=1, col=1)
        fig.add_hline(y=lv["pred_target"], line_color="#089981", line_dash="dash", line_width=1.2, annotation_text=f"停利+5% {lv['pred_target']}", row=1, col=1)
        fig.add_hline(y=lv["pred_stop"], line_color="#f23645", line_dash="dash", line_width=1.2, annotation_text=f"停損-3% {lv['pred_stop']}", row=1, col=1)

    # 6. 買賣星標
    if cfg.get("star", True):
        b_df, s_df = pdf[pdf["STAR_BUY"]], pdf[pdf["STAR_SELL"]]
        if not b_df.empty:
            fig.add_trace(go.Scatter(x=x_labels.loc[b_df.index], y=b_df["low"] * 0.997, mode="markers", marker=dict(symbol="triangle-up", size=11, color="#f59e0b"), name="買進星標"), row=1, col=1)
        if not s_df.empty:
            fig.add_trace(go.Scatter(x=x_labels.loc[s_df.index], y=s_df["high"] * 1.003, mode="markers", marker=dict(symbol="triangle-down", size=11, color="#6366f1"), name="賣空星標"), row=1, col=1)

    # 7. 主圖直接標示極度恐懼訊號（紫色小骷髏頭 💀）
    if "FEAR_GREED" in pdf.columns:
        f_sub = pdf[pdf["FEAR_GREED"] <= 25]
        if not f_sub.empty:
            fig.add_trace(go.Scatter(
                x=x_labels.loc[f_sub.index], y=f_sub["low"] * 0.993,
                mode="text", text=["💀"] * len(f_sub),
                textfont=dict(size=14, color="#9333ea"),
                name="極度恐懼(≤25)",
                hovertext=[f"恐懼指數: {v}" for v in f_sub["FEAR_GREED"]]
            ), row=1, col=1)

    # 8. 中層副圖：成交量
    vol_colors = [up_col if c >= o else dn_col for c, o in zip(pdf["close"], pdf["open"])]
    fig.add_trace(go.Bar(x=x_labels, y=pdf["vol_display"], marker_color=vol_colors, name="成交量", showlegend=False), row=2, col=1)

    # 9. 底層副圖：LazyBear Squeeze Momentum (SQZMOM_LB)
    if "SQZ_VAL" in pdf.columns:
        fig.add_trace(go.Bar(
            x=x_labels, y=pdf["SQZ_VAL"],
            marker_color=pdf["SQZ_BCOLOR"],
            name="SQZMOM動能", showlegend=False
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=x_labels, y=[0] * len(pdf),
            mode="markers",
            marker=dict(symbol="cross", size=6, color=pdf["SQZ_SCOLOR"]),
            name="擠壓訊號(黑=蓄力/灰=爆發)", showlegend=True
        ), row=3, col=1)

    fig.update_layout(
        template="plotly_white",
        dragmode="pan",
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        height=640,
        margin=dict(l=8, r=52, t=36, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11)),
        yaxis=dict(side="right", showgrid=True, gridcolor="#f1f5f9", fixedrange=False),
        yaxis2=dict(side="right", showgrid=False, title_text="量", title_font=dict(size=10)),
        yaxis3=dict(side="right", showgrid=True, gridcolor="#f1f5f9", title_text="SQZ", title_font=dict(size=10)),
        xaxis=dict(type="category", nticks=6, showgrid=True, gridcolor="#f1f5f9"),
        xaxis2=dict(type="category", nticks=6),
        xaxis3=dict(type="category", nticks=6)
    )
    return fig
