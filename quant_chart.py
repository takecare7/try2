import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def build_tv_chart(pdf, obs, k_boxes, lv, cstyle, cfg):
    pdf = pdf.reset_index(drop=True)
    uc, dc = ("#f23645", "#089981") if "台股" in cstyle else ("#089981", "#f23645")
    x_idx = np.arange(len(pdf))
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.015, row_heights=[0.58, 0.12, 0.15, 0.15])
    fig.add_trace(go.Candlestick(x=x_idx, open=pdf["open"], high=pdf["high"], low=pdf["low"], close=pdf["close"], increasing_line_color=uc, increasing_fillcolor=uc, decreasing_line_color=dc, decreasing_fillcolor=dc, name="K線"), row=1, col=1)

    if cfg["kalman"]:
        fig.add_trace(go.Scatter(x=x_idx, y=pdf["K_SHORT"], line=dict(color="#13bd6e", width=1.6), name="Kalman短"), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_idx, y=pdf["K_LONG"], line=dict(color="#af0d4b", width=2.2), fill="tonexty", fillcolor="rgba(19,189,110,0.10)", name="Kalman長"), row=1, col=1)
        for kb in k_boxes:
            fig.add_shape(type="rect", x0=kb["x0"], x1=kb["x1"], y0=kb["bot"], y1=kb["top"], fillcolor="rgba(19,189,110,0.22)" if kb["bull"] else "rgba(175,13,75,0.22)", line_width=0, row=1, col=1)
        ku, kd = pdf[pdf["K_SIG_UP"]], pdf[pdf["K_SIG_DN"]]
        fig.add_trace(go.Scatter(x=ku.index, y=ku["K_SHORT"], mode="text", text=[f"▲{round(v,1)}" for v in ku["close"]], textposition="bottom center", textfont=dict(color="#13bd6e", size=10), name="轉多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=kd.index, y=kd["K_SHORT"], mode="text", text=[f"{round(v,1)}▼" for v in kd["close"]], textposition="top center", textfont=dict(color="#af0d4b", size=10), name="轉空"), row=1, col=1)

    if cfg["kret"]:
        rx, rp = pdf[pdf["K_RET_X"]], pdf[pdf["K_RET_PLUS"]]
        fig.add_trace(go.Scatter(x=rx.index, y=rx["high"]*1.002, mode="text", text=["x"]*len(rx), textfont=dict(color="#af0d4b", size=12), name="回踩x"), row=1, col=1)
        fig.add_trace(go.Scatter(x=rp.index, y=rp["low"]*0.998, mode="text", text=["+"]*len(rp), textfont=dict(color="#13bd6e", size=12), name="回踩+"), row=1, col=1)

    if cfg["ob"]:
        for ob in obs:
            col = "rgba(156,163,175,0.16)" if ob["mit"] else ("rgba(8,153,129,0.18)" if ob["bull"] else "rgba(242,54,69,0.18)")
            bcol = "#9ca3af" if ob["mit"] else ("#089981" if ob["bull"] else "#f23645")
            fig.add_shape(type="rect", x0=ob["x0"], x1=min(ob["x1"], len(pdf)-1), y0=ob["bot"], y1=ob["top"], fillcolor=col, line=dict(color=bcol, width=1, dash="dot"), row=1, col=1)
        mb, ms = pdf[pdf["MSB_BULL"]], pdf[pdf["MSB_BEAR"]]
        fig.add_trace(go.Scatter(x=mb.index, y=mb["high"]*1.003, mode="text", text=["MSB▲"]*len(mb), textfont=dict(color="#089981", size=9), name="MSB多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=ms.index, y=ms["low"]*0.997, mode="text", text=["MSB▼"]*len(ms), textfont=dict(color="#f23645", size=9), name="MSB空"), row=1, col=1)

    if cfg["zones"]:
        fig.add_hline(y=lv["pred_entry"], line_dash="dash", line_color="#2962ff", annotation_text=f"進 {lv['pred_entry']}", annotation_position="top left", row=1, col=1)
        fig.add_hline(y=lv["pred_target"], line_dash="dot", line_color="#089981", annotation_text=f"利 {lv['pred_target']}", annotation_position="top right", row=1, col=1)
        fig.add_hline(y=lv["pred_stop"], line_dash="dot", line_color="#f23645", annotation_text=f"損 {lv['pred_stop']}", annotation_position="bottom right", row=1, col=1)

    if cfg["ema"]:
        for e, cc in [("EMA20", "#ff9800"), ("EMA50", "#2962ff"), ("EMA200", "#9c27b0")]:
            fig.add_trace(go.Scatter(x=x_idx, y=pdf[e], line=dict(color=cc, width=1.1), name=e), row=1, col=1)
    if cfg["vwap"]:
        fig.add_trace(go.Scatter(x=x_idx, y=pdf["VWAP"], line=dict(color="#e65100", width=1.5), name="VWAP"), row=1, col=1)
    if cfg["poc"]:
        fig.add_hline(y=lv["poc"], line_dash="dashdot", line_color="#00acc1", annotation_text=f"POC {lv['poc']}", annotation_position="bottom left", row=1, col=1)
    if cfg["st"]:
        fig.add_trace(go.Scatter(x=x_idx, y=pdf["ST_UP"], line=dict(color="#089981", width=1.4), name="ST多"), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_idx, y=pdf["ST_DN"], line=dict(color="#f23645", width=1.4), name="ST空"), row=1, col=1)
    if cfg["bb"]:
        fig.add_trace(go.Scatter(x=x_idx, y=pdf["BB_UPPER"], line=dict(color="rgba(156,39,176,0.45)", width=1, dash="dot"), name="BB上"), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_idx, y=pdf["BB_LOWER"], line=dict(color="rgba(156,39,176,0.45)", width=1, dash="dot"), name="BB下"), row=1, col=1)
    if cfg["macd"]:
        mg, md = pdf[pdf["MACD_GOLD"]], pdf[pdf["MACD_DEAD"]]
        fig.add_trace(go.Scatter(x=mg.index, y=mg["low"]*0.997, mode="markers", marker=dict(symbol="triangle-up", size=9, color="#089981"), name="金叉"), row=1, col=1)
        fig.add_trace(go.Scatter(x=md.index, y=md["high"]*1.003, mode="markers", marker=dict(symbol="triangle-down", size=9, color="#f23645"), name="死叉"), row=1, col=1)
    if cfg["star"]:
        bp, sp = pdf[pdf["STAR_BUY"]], pdf[pdf["STAR_SELL"]]
        fig.add_trace(go.Scatter(x=bp.index, y=bp["low"]*0.992, mode="markers+text", marker=dict(symbol="star", size=11, color="#f59e0b"), text=[f"買{int(v)}" for v in bp["BUY_LVL"]], textposition="bottom center", name="買訊"), row=1, col=1)
        fig.add_trace(go.Scatter(x=sp.index, y=sp["high"]*1.008, mode="markers+text", marker=dict(symbol="star", size=11, color="#64748b"), text=[f"空{int(v)}" for v in sp["SELL_LVL"]], textposition="top center", name="空訊"), row=1, col=1)

    fig.add_trace(go.Bar(x=x_idx, y=pdf["vol_display"], marker_color=[uc if c >= o else dc for c, o in zip(pdf["close"], pdf["open"])], name="量"), row=2, col=1)
    fig.add_trace(go.Bar(x=x_idx, y=pdf["MACD_HIST"], marker_color=[uc if h >= 0 else dc for h in pdf["MACD_HIST"]], name="MACD"), row=3, col=1)
    fig.add_trace(go.Scatter(x=x_idx, y=pdf["FEAR_GREED"], line=dict(color="#7c3aed", width=1.6), fill="tozeroy", fillcolor="rgba(124,58,237,0.08)", name="恐懼貪婪"), row=4, col=1)
    fig.add_hline(y=75, line_dash="dot", line_color="#f23645", row=4, col=1)
    fig.add_hline(y=25, line_dash="dot", line_color="#089981", row=4, col=1)

    step = max(1, len(pdf) // 6)
    tick_vals = list(range(0, len(pdf), step))
    tick_text = [str(pdf["date"].iloc[i]).split(" ")[-1] if ":" in str(pdf["date"].iloc[i]) else str(pdf["date"].iloc[i])[5:] for i in tick_vals]
    fig.update_xaxes(type="linear", tickvals=tick_vals, ticktext=tick_text, showgrid=True, gridcolor="#f0f3fa", fixedrange=False)
    fig.update_yaxes(range=[0, 100], title_text="情緒", row=4, col=1)
    fig.update_yaxes(side="right", fixedrange=False)
    fig.update_layout(height=630, template="plotly_white", xaxis_rangeslider_visible=False, dragmode="pan", hovermode="x", legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=10)), margin=dict(l=4, r=46, t=28, b=6))
    return fig
