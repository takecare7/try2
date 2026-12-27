import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

def build_tv_chart(pdf, obs, k_boxes, lv, cstyle, cfg):
    is_tw = "台股" in cstyle
    up_col = "#f23645" if is_tw else "#089981"
    dn_col = "#089981" if is_tw else "#f23645"

    x_labels = pdf["dt"].dt.strftime("%m-%d %H:%M") if "dt" in pdf.columns else pdf.index.astype(str)

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        vertical_spacing=0.025, row_heights=[0.65, 0.14, 0.21]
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

    # 2. ChartPrime Multi Kernel Regression 多核回歸趨勢線與 Up/Down 標籤
    if cfg.get("mkr", True) and "MKR_EST" in pdf.columns:
        mkr_y = pdf["MKR_EST"].to_numpy()
        mkr_dir = pdf["MKR_DIR"].to_numpy()
        y_bull = np.where(mkr_dir, mkr_y, np.nan)
        y_bear = np.where(~mkr_dir, mkr_y, np.nan)
        for i in range(1, len(mkr_y)):
            if mkr_dir[i] != mkr_dir[i - 1]:
                if mkr_dir[i]: y_bull[i - 1] = mkr_y[i - 1]
                else: y_bear[i - 1] = mkr_y[i - 1]

        fig.add_trace(go.Scatter(x=x_labels, y=y_bull, mode="lines", name="MKR多核(多)", line=dict(color="#54c294", width=2.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=y_bear, mode="lines", name="MKR多核(空)", line=dict(color="#eb3939", width=2.5)), row=1, col=1)

        if cfg.get("mkr_dev", False) and "MKR_UPPER" in pdf.columns:
            fig.add_trace(go.Scatter(x=x_labels, y=pdf["MKR_UPPER"], mode="lines", name="MKR上軌", line=dict(color="rgba(84,194,148,0.45)", width=1.1, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_labels, y=pdf["MKR_LOWER"], mode="lines", name="MKR下軌", line=dict(color="rgba(235,57,57,0.45)", width=1.1, dash="dot")), row=1, col=1)

        if cfg.get("mkr_lbl", True):
            u_df = pdf[pdf["MKR_UP_SIG"]]
            d_df = pdf[pdf["MKR_DN_SIG"]]
            if not u_df.empty:
                fig.add_trace(go.Scatter(
                    x=x_labels.loc[u_df.index], y=u_df["low"] * 0.996,
                    mode="text", text=["Up"] * len(u_df), textposition="bottom center",
                    textfont=dict(size=10, color="#0f766e"), name="MKR Up", showlegend=False
                ), row=1, col=1)
            if not d_df.empty:
                fig.add_trace(go.Scatter(
                    x=x_labels.loc[d_df.index], y=d_df["high"] * 1.004,
                    mode="text", text=["Down"] * len(d_df), textposition="top center",
                    textfont=dict(size=10, color="#b91c1c"), name="MKR Down", showlegend=False
                ), row=1, col=1)

    # 3. BigBeluga Kalman 趨勢線
    if cfg.get("kalman", True) and "K_SHORT" in pdf.columns:
        fig.add_trace(go.Scatter(x=x_labels, y=pdf["K_SHORT"], mode="lines", name="Kalman短", line=dict(color="#2962ff", width=1.7)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=pdf["K_LONG"], mode="lines", name="Kalman長", line=dict(color="#ff9800", width=1.4, dash="dot")), row=1, col=1)

    # 4. LuxAlgo 訂單塊 (Order Blocks)
    if cfg.get("ob", True) and obs:
        for ob in obs:
            x0_idx = max(0, min(len(x_labels) - 1, ob["x0"]))
            x1_idx = max(0, min(len(x_labels) - 1, ob["x1"]))
            fill_c = "rgba(8, 153, 129, 0.14)" if ob["bull"] else "rgba(242, 54, 69, 0.14)"
            line_c = "rgba(8, 153, 129, 0.55)" if ob["bull"] else "rgba(242, 54, 69, 0.55)"
            fig.add_shape(
                type="rect", x0=x_labels.iloc[x0_idx], x1=x_labels.iloc[x1_idx],
                y0=ob["bot"], y1=ob["top"], fillcolor=fill_c, line=dict(color=line_c, width=1),
                row=1, col=1
            )

    # 5. 均線 / VWAP / POC
    if cfg.get("ema", True):
        fig.add_trace(go.Scatter(x=x_labels, y=pdf["EMA20"], mode="lines", name="EMA20", line=dict(color="#ab47bc", width=1.1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=pdf["EMA50"], mode="lines", name="EMA50", line=dict(color="#00acc1", width=1.1)), row=1, col=1)
    if cfg.get("vwap", True) and "VWAP" in pdf.columns:
        fig.add_trace(go.Scatter(x=x_labels, y=pdf["VWAP"], mode="lines", name="VWAP", line=dict(color="#f59e0b", width=1.5, dash="dash")), row=1, col=1)
    if cfg.get("poc", True) and "POC" in pdf.columns:
        fig.add_hline(y=float(pdf["POC"].iloc[-1]), line_dash="dot", line_color="#64748b", annotation_text="POC", annotation_position="top left", row=1, col=1)

    # 6. 做多進場 / 上方停利(+5%) / 下方停損(-3%)
    if cfg.get("zones", True) and lv:
        ent_p = float(lv["pred_entry"])
        tp_p = round(ent_p * 1.05, 2)
        sl_p = round(ent_p * 0.97, 2)
        fig.add_hline(y=tp_p, line_color="#089981", line_dash="dash", line_width=1.4, annotation_text=f"▲ 停利+5% ({tp_p})", annotation_position="top right", annotation_font_color="#089981", row=1, col=1)
        fig.add_hline(y=ent_p, line_color="#2962ff", line_width=1.3, annotation_text=f"● 做多進場 ({ent_p})", annotation_position="right", annotation_font_color="#2962ff", row=1, col=1)
        fig.add_hline(y=sl_p, line_color="#f23645", line_dash="dash", line_width=1.4, annotation_text=f"▼ 停損-3% ({sl_p})", annotation_position="bottom right", annotation_font_color="#f23645", row=1, col=1)

    # 7. 星星圖示 + 1~5 級數字 (★1 ~ ★5)
    if cfg.get("star", True):
        b_df, s_df = pdf[pdf["STAR_BUY"]], pdf[pdf["STAR_SELL"]]
        if not b_df.empty:
            b_texts = [f"★{int(lvl)}" for lvl in b_df["BUY_LVL"]]
            fig.add_trace(go.Scatter(
                x=x_labels.loc[b_df.index], y=b_df["low"] * 0.994,
                mode="text", text=b_texts, textposition="bottom center",
                textfont=dict(size=12, color="#d97706"),
                name="買進星級(★1~5)",
                hovertext=[f"買進訊號 {t} (總分:{sc})" for t, sc in zip(b_texts, b_df["LONG_SCORE"])]
            ), row=1, col=1)
        if not s_df.empty:
            s_texts = [f"★{int(lvl)}" for lvl in s_df["SELL_LVL"]]
            fig.add_trace(go.Scatter(
                x=x_labels.loc[s_df.index], y=s_df["high"] * 1.006,
                mode="text", text=s_texts, textposition="top center",
                textfont=dict(size=12, color="#4f46e5"),
                name="警戒星級(★1~5)",
                hovertext=[f"警戒訊號 {t} (總分:{sc})" for t, sc in zip(s_texts, s_df["SHORT_SCORE"])]
            ), row=1, col=1)

    # 8. SQZMOM 爆發指數直接加入 K 線圖內（菱形 ◆ + 數字）
    if "SQZ_BURST_BULL" in pdf.columns and "SQZ_INDEX" in pdf.columns:
        bb_df = pdf[pdf["SQZ_BURST_BULL"]]
        sb_df = pdf[pdf["SQZ_BURST_BEAR"]]
        if not bb_df.empty:
            bb_txt = [f"◆{int(v)}" for v in bb_df["SQZ_INDEX"]]
            fig.add_trace(go.Scatter(
                x=x_labels.loc[bb_df.index], y=bb_df["low"] * 0.989,
                mode="text", text=bb_txt, textposition="bottom center",
                textfont=dict(size=11, color="#059669"),
                name="多頭擠壓爆發(◆指數)",
                hovertext=[f"SQZMOM 多頭爆發指數: {v}/100" for v in bb_df["SQZ_INDEX"]]
            ), row=1, col=1)
        if not sb_df.empty:
            sb_txt = [f"◆{int(v)}" for v in sb_df["SQZ_INDEX"]]
            fig.add_trace(go.Scatter(
                x=x_labels.loc[sb_df.index], y=sb_df["high"] * 1.011,
                mode="text", text=sb_txt, textposition="top center",
                textfont=dict(size=11, color="#dc2626"),
                name="空頭擠壓爆發(◆指數)",
                hovertext=[f"SQZMOM 空頭爆發指數: {v}/100" for v in sb_df["SQZ_INDEX"]]
            ), row=1, col=1)

    # 9. 主圖直接標示極度恐懼訊號（紫色小骷髏頭 💀）
    if "FEAR_GREED" in pdf.columns:
        f_sub = pdf[pdf["FEAR_GREED"] <= 25]
        if not f_sub.empty:
            fig.add_trace(go.Scatter(
                x=x_labels.loc[f_sub.index], y=f_sub["low"] * 0.984,
                mode="text", text=["💀"] * len(f_sub),
                textfont=dict(size=14, color="#9333ea"),
                name="極度恐懼(≤25)",
                hovertext=[f"恐懼指數: {v}" for v in f_sub["FEAR_GREED"]]
            ), row=1, col=1)

    # 10. 中層副圖：成交量
    vol_colors = [up_col if c >= o else dn_col for c, o in zip(pdf["close"], pdf["open"])]
    fig.add_trace(go.Bar(x=x_labels, y=pdf["vol_display"], marker_color=vol_colors, name="成交量", showlegend=False), row=2, col=1)

    # 11. 底層副圖：LazyBear Squeeze Momentum 動能柱
    if "SQZ_VAL" in pdf.columns:
        fig.add_trace(go.Bar(x=x_labels, y=pdf["SQZ_VAL"], marker_color=pdf["SQZ_BCOLOR"], name="SQZMOM動能", showlegend=False), row=3, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=[0] * len(pdf), mode="markers", marker=dict(symbol="cross", size=6, color=pdf["SQZ_SCOLOR"]), name="擠壓點(黑=蓄力/灰=爆發)", showlegend=True), row=3, col=1)

    fig.update_layout(
        template="plotly_white",
        dragmode="pan",
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        height=660,
        margin=dict(l=8, r=55, t=38, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11)),
        yaxis=dict(side="right", showgrid=True, gridcolor="#f1f5f9", fixedrange=False),
        yaxis2=dict(side="right", showgrid=False, title_text="量", title_font=dict(size=10)),
        yaxis3=dict(side="right", showgrid=True, gridcolor="#f1f5f9", title_text="SQZ", title_font=dict(size=10)),
        xaxis=dict(type="category", nticks=6, showgrid=True, gridcolor="#f1f5f9"),
        xaxis2=dict(type="category", nticks=6),
        xaxis3=dict(type="category", nticks=6)
    )
    return fig
