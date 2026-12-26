import pandas as pd, numpy as np, math
from datetime import timedelta
from quant_data import fetch_history_raw, fetch_twse_all_liquid, format_sym_name

def _kalman_1d(src, length, r=0.01, q=0.1):
    n = len(src)
    est = np.zeros(n)
    if n == 0: return est
    est[0] = src[0]
    err_est, err_meas, q_step = 1.0, r * max(1, int(length)), q / max(1, int(length))
    for i in range(1, n):
        pred = est[i - 1]
        kg = err_est / (err_est + err_meas)
        est[i] = pred + kg * (src[i] - pred)
        err_est = (1.0 - kg) * err_est + q_step
    return est

def compute_kalman_trend_levels(df, short_len=50, long_len=150):
    c, h, l = df["close"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    sk, lk = _kalman_1d(c, short_len), _kalman_1d(c, long_len)
    tup = sk > lk
    pc = pd.Series(c).shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    atr_half = (tr.rolling(200, min_periods=1).mean() * 0.5).fillna(df["close"] * 0.005).to_numpy()
    k_boxes, sig_up, sig_dn, ret_x, ret_plus = [], np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    cur_box = None
    for i in range(1, n):
        if tup[i] and not tup[i-1]:
            sig_up[i], cur_box = True, {"x0": i, "x1": i, "top": float(l[i] + atr_half[i]), "bot": float(l[i]), "bull": True}
            k_boxes.append(cur_box)
        elif (not tup[i]) and tup[i-1]:
            sig_dn[i], cur_box = True, {"x0": i, "x1": i, "top": float(h[i]), "bot": float(h[i] - atr_half[i]), "bull": False}
            k_boxes.append(cur_box)
        elif cur_box is not None: cur_box["x1"] = i
        if i >= 2 and cur_box is not None:
            if (not cur_box["bull"]) and h[i] < cur_box["bot"] and h[i-1] >= cur_box["bot"]: ret_x[i-1] = True
            if cur_box["bull"] and l[i] > cur_box["top"] and l[i-1] <= cur_box["top"]: ret_plus[i-1] = True
    df["K_SHORT"], df["K_LONG"], df["K_TREND_UP"] = sk, lk, tup
    df["K_SIG_UP"], df["K_SIG_DN"], df["K_RET_X"], df["K_RET_PLUS"] = sig_up, sig_dn, ret_x, ret_plus
    return df, k_boxes[-12:]

def compute_luxalgo_msb_ob(df, pivot_len=7, msb_z=0.5, max_obs=6):
    c, h, l, o = df["close"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["open"].to_numpy()
    n = len(df)
    chg = pd.Series(c).diff().fillna(0.0)
    mom_z = ((chg - chg.rolling(50, min_periods=5).mean()) / chg.rolling(50, min_periods=5).std().replace(0, np.nan)).fillna(0.0).to_numpy()
    msb_bull, msb_bear = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    obs, last_ph, last_pl, tot_obs, tot_mit = [], np.nan, np.nan, 0, 0
    for i in range(pivot_len * 2, n):
        p_idx = i - pivot_len
        if h[p_idx] == np.max(h[p_idx - pivot_len : i + 1]): last_ph = h[p_idx]
        if l[p_idx] == np.min(l[p_idx - pivot_len : i + 1]): last_pl = l[p_idx]
        is_b = (not np.isnan(last_ph)) and c[i] > last_ph and c[i-1] <= last_ph and mom_z[i] > msb_z
        is_s = (not np.isnan(last_pl)) and c[i] < last_pl and c[i-1] >= last_pl and mom_z[i] < -msb_z
        if is_b or is_s:
            if is_b: msb_bull[i], last_ph = True, np.nan
            else: msb_bear[i], last_pl = True, np.nan
            tot_obs += 1
            ob_i = max(0, i - 1)
            for k in range(1, min(11, i)):
                if (is_b and c[i-k] < o[i-k]) or (is_s and c[i-k] > o[i-k]): ob_i = i - k; break
            obs.append({"x0": ob_i, "x1": n - 1, "top": float(h[ob_i]), "bot": float(l[ob_i]), "bull": is_b, "mit": False})
        for ob in obs:
            if not ob["mit"] and ((ob["bull"] and l[i] < ob["bot"]) or ((not ob["bull"]) and h[i] > ob["top"])):
                ob["mit"], ob["x1"], tot_mit = True, i, tot_mit + 1
    df["MSB_BULL"], df["MSB_BEAR"] = msb_bull, msb_bear
    return df, obs[-max_obs:], (round((tot_mit / tot_obs) * 100, 1) if tot_obs > 0 else 0.0)

def compute_indicators(df, market, tf_code="5m", vol_mult=1.3, rsi_sell=80, rsi_buy=25, bb_std=2.0, min_lvl=1, st_p=10, st_m=3.0, k_type="Laplace", k_bw=14, k_dev=2.0, piv_len=7, msb_z=0.5, k_short=50, k_long=150):
    df = df.copy()
    df["vol_display"] = df["volume"] / 1000.0 if market == "TW" else df["volume"]
    for n in [20, 50, 200]: df[f"EMA{n}"] = df["close"].ewm(span=n, adjust=False).mean()
    df["MA20"], df["VOL_MA5"] = df["close"].rolling(20).mean(), df["vol_display"].rolling(5).mean()
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14, min_periods=1).mean()
    hl2, c_arr = ((df["high"] + df["low"]) / 2.0).to_numpy(), df["close"].to_numpy()
    atr_st = tr.ewm(alpha=1/st_p, adjust=False).mean().to_numpy()
    ub, lb = hl2 + st_m * atr_st, hl2 - st_m * atr_st
    st_l, st_d = np.full(len(df), np.nan), np.ones(len(df), dtype=int)
    for i in range(1, len(df)):
        if ub[i] >= ub[i-1] and c_arr[i-1] <= ub[i-1]: ub[i] = ub[i-1]
        if lb[i] <= lb[i-1] and c_arr[i-1] >= lb[i-1]: lb[i] = lb[i-1]
        st_d[i] = (-1 if c_arr[i] < lb[i] else 1) if st_d[i-1] == 1 else (1 if c_arr[i] > ub[i] else -1)
        st_l[i] = lb[i] if st_d[i] == 1 else ub[i]
    df["ST_DIR"], df["ST_UP"], df["ST_DN"] = st_d, np.where(st_d == 1, st_l, np.nan), np.where(st_d == -1, st_l, np.nan)

    bw = int(k_bw); j = (np.arange(bw, dtype=float) ** 2) / (bw ** 2)
    w = np.exp(-(j**2)/2) if k_type=="Gaussian" else (np.where(j<=1, 0.75*(1-j**2), 0) if k_type=="Epanechnikov" else (1/(np.exp(j)+2+np.exp(-j)) if k_type=="Logistic" else (1/(np.pi*(1+j**2)) if k_type=="Cauchy" else 0.5*np.exp(-np.abs(j)))))
    w /= np.sum(w); kr = np.full(len(df), np.nan)
    for t in range(bw - 1, len(df)): kr[t] = np.dot(c_arr[t - bw + 1:t + 1][::-1], w)
    df["KR"] = pd.Series(kr, index=df.index).bfill()
    df["KR_SLOPE"] = df["KR"].diff().fillna(0.0)
    df["KR_BULL"], df["KR_BEAR"] = np.where(df["KR_SLOPE"] >= 0, df["KR"], np.nan), np.where(df["KR_SLOPE"] < 0, df["KR"], np.nan)

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    s_day = ((df["dt"] - timedelta(hours=12)).dt.date if market == "US" else df["dt"].dt.date) if tf_code != "1d" else df.index // 20
    df["VWAP"] = ((tp * df["volume"]).groupby(s_day).cumsum() / df["volume"].groupby(s_day).cumsum().replace(0, np.nan)).fillna(tp)
    df["BB_UPPER"], df["BB_LOWER"] = df["MA20"] + bb_std * df["close"].rolling(20).std(), df["MA20"] - bb_std * df["close"].rolling(20).std()
    df["MACD_DIF"] = df["close"].ewm(span=12, adjust=False).mean() - df["close"].ewm(span=26, adjust=False).mean()
    df["MACD_DEA"] = df["MACD_DIF"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = (df["MACD_DIF"] - df["MACD_DEA"]) * 2
    df["MACD_GOLD"] = (df["MACD_DIF"] > df["MACD_DEA"]) & (df["MACD_DIF"].shift(1) <= df["MACD_DEA"].shift(1))
    df["MACD_DEAD"] = (df["MACD_DIF"] < df["MACD_DEA"]) & (df["MACD_DIF"].shift(1) >= df["MACD_DEA"].shift(1))
    d = df["close"].diff()
    df["RSI"] = (100 - (100 / (1 + (d.clip(lower=0).rolling(14).mean() / (-d.clip(upper=0)).rolling(14).mean().replace(0, np.nan))))).fillna(50.0)

    ma_bias = ((df["close"] - df["EMA50"]) / df["EMA50"].replace(0, np.nan) * 500 + 50).clip(0, 100).fillna(50)
    vol_rank = (100 - (df["ATR14"] / df["close"]).rolling(50, min_periods=5).rank(pct=True).fillna(0.5) * 100)
    df["FEAR_GREED"] = (df["RSI"] * 0.45 + ma_bias * 0.35 + vol_rank * 0.20).clip(0, 100).round(1)

    sub = df.tail(120); lo, hi = float(sub["low"].min()), float(sub["high"].max())
    edges = np.linspace(lo, hi, 25) if hi > lo else np.linspace(lo - 1, hi + 1, 25)
    idx = np.clip(np.digitize(((sub["high"] + sub["low"] + sub["close"]) / 3.0).to_numpy(), edges) - 1, 0, 23)
    best = int(np.argmax(np.bincount(idx, weights=sub["volume"].to_numpy(), minlength=24)))
    df["POC"] = round(float((edges[best] + edges[best + 1]) / 2.0), 2)

    df, _, _ = compute_luxalgo_msb_ob(df, piv_len, msb_z)
    df, _ = compute_kalman_trend_levels(df, k_short, k_long)
    vp = np.where(df["vol_display"] > df["VOL_MA5"] * vol_mult, 14.0, np.where(df["vol_display"] > df["VOL_MA5"], 7.0, 0.0))
    rp_plus = np.where(df["K_RET_PLUS"] | df["K_RET_PLUS"].shift(1, fill_value=False), 12, 0)
    rp_x = np.where(df["K_RET_X"] | df["K_RET_X"].shift(1, fill_value=False), 12, 0)

    df["LONG_SCORE"] = np.clip(np.where(df["close"] > df["VWAP"], 15, 0) + np.where(df["ST_DIR"] == 1, 15, 0) + np.where(df["close"] > df["EMA20"], 12, 0) + np.where(df["MACD_DIF"] > df["MACD_DEA"], 12, 0) + vp + np.where((df["RSI"] >= 50) & (df["RSI"] < rsi_sell), 10, 0) + np.where(df["K_TREND_UP"], 10, 0) + np.where(df["MSB_BULL"], 10, 0) + rp_plus, 0, 100).astype(int)
    df["SHORT_SCORE"] = np.clip(np.where(df["close"] < df["VWAP"], 15, 0) + np.where(df["ST_DIR"] == -1, 15, 0) + np.where(df["close"] < df["EMA20"], 12, 0) + np.where(df["MACD_DIF"] < df["MACD_DEA"], 12, 0) + vp + np.where((df["RSI"] <= 50) & (df["RSI"] > rsi_buy), 10, 0) + np.where(~df["K_TREND_UP"], 10, 0) + np.where(df["MSB_BEAR"], 10, 0) + rp_x, 0, 100).astype(int)

    to_l = lambda s: np.select([s >= 80, s >= 66, s >= 52, s >= 38], [5, 4, 3, 2], default=1)
    df["BUY_LVL"], df["SELL_LVL"] = to_l(df["LONG_SCORE"]), to_l(df["SHORT_SCORE"])
    rb, rs = (df["BUY_LVL"] >= min_lvl) & (df["close"] > df["open"]) & (df["LONG_SCORE"] > df["SHORT_SCORE"]), (df["SELL_LVL"] >= min_lvl) & (df["close"] < df["open"]) & (df["SHORT_SCORE"] > df["LONG_SCORE"])
    sb, ss, li, lt = np.zeros(len(df), dtype=bool), np.zeros(len(df), dtype=bool), -99, ""
    for i in range(len(df)):
        if i - li < 4: continue
        if rb.iloc[i] and lt != "B": sb[i], li, lt = True, i, "B"
        elif rs.iloc[i] and lt != "S": ss[i], li, lt = True, i, "S"
    df["STAR_BUY"], df["STAR_SELL"] = sb, ss
    return df

def detect_zones(pdf, side="做多", rr=2.5):
    lat = pdf.iloc[-1]; c, atr, poc, vwap = lat["close"], (lat["ATR14"] if pd.notna(lat["ATR14"]) and lat["ATR14"] > 0 else lat["close"]*0.012), float(lat.get("POC", lat["close"])), lat["VWAP"]
    rt, sb = float(pdf.tail(50)["high"].max()), float(pdf.tail(25)["low"].min())
    if "做多" in side:
        ent = round(float(pdf.tail(5)["high"].max()) + atr*0.15, 2) if c >= vwap else round(max(vwap, poc), 2)
        stp = round(max(ent - atr*1.8, sb*0.992), 2); tgt = round(max(ent + max(ent - stp, atr)*rr, rt), 2)
    else:
        ent = round(float(pdf.tail(5)["low"].min()) - atr*0.15, 2) if c <= vwap else round(min(vwap, poc), 2)
        stp = round(min(ent + atr*1.8, rt*1.008), 2); tgt = round(min(ent - max(stp - ent, atr)*rr, sb), 2)
    return {"pred_entry": ent, "pred_stop": stp, "pred_target": tgt, "poc": round(poc, 2)}

def run_single_stock_backtest(df, market="TW", init_cap=100000, min_sc=60, side_mode="雙向", rr=2.5, disc=0.28):
    """單一標的深度回測模型（Kalman趨勢 + 回踩訊號 + MSB + 恐懼貪婪過濾）"""
    trades, cap, pos = [], float(init_cap), None
    fee_r = 0.001425 * disc if market == "TW" else 0.0005
    tax_r = 0.0015 if market == "TW" else 0.0

    for i in range(20, len(df)):
        r = df.iloc[i]
        c, h, l, atr = float(r["close"]), float(r["high"]), float(r["low"]), float(r["ATR14"] if pd.notna(r["ATR14"]) else r["close"]*0.015)
        if pos is not None:
            exit_p, reason = None, ""
            if pos["side"] == "做多":
                if l <= pos["stop"]: exit_p, reason = pos["stop"], "觸及停損"
                elif h >= pos["target"]: exit_p, reason = pos["target"], "達標停利"
                elif not r["K_TREND_UP"] and r["SHORT_SCORE"] >= 55: exit_p, reason = c, "Kalman轉空"
            else:
                if h >= pos["stop"]: exit_p, reason = pos["stop"], "觸及停損"
                elif l <= pos["target"]: exit_p, reason = pos["target"], "達標停利"
                elif r["K_TREND_UP"] and r["LONG_SCORE"] >= 55: exit_p, reason = c, "Kalman轉多"

            if exit_p is not None or i == len(df) - 1:
                if exit_p is None: exit_p, reason = c, "期末平倉"
                sh = pos["shares"]
                ba = (pos["entry"] if pos["side"] == "做多" else exit_p) * sh
                sa = (exit_p if pos["side"] == "做多" else pos["entry"]) * sh
                pnl = (sa - ba) - (ba + sa) * fee_r - sa * tax_r
                cap += pnl
                trades.append({"進場時間": pos["time"], "出場時間": r["date"], "方向": pos["side"], "進場價": round(pos["entry"], 2), "出場價": round(exit_p, 2), "原因": reason, "淨損益": int(round(pnl)), "累計資金": int(round(cap))})
                pos = None
        else:
            can_long = ("賣空" not in side_mode) and r["LONG_SCORE"] >= min_sc and r["K_TREND_UP"] and r["FEAR_GREED"] < 80
            can_short = ("做多" not in side_mode) and r["SHORT_SCORE"] >= min_sc and (not r["K_TREND_UP"]) and r["FEAR_GREED"] > 20
            if can_long or can_short:
                sd = "做多" if can_long else "賣空"
                sh = max(1, int((cap * 0.95) // c))
                stp = round(c - atr * 1.8, 2) if sd == "做多" else round(c + atr * 1.8, 2)
                tgt = round(c + atr * 1.8 * rr, 2) if sd == "做多" else round(c - atr * 1.8 * rr, 2)
                pos = {"side": sd, "entry": c, "stop": stp, "target": tgt, "shares": sh, "time": r["date"]}

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        return tdf, {"總損益": 0, "報酬率": "0.0%", "勝率": "0.0%", "筆數": 0, "盈虧比": "0.0"}
    wins = tdf[tdf["淨損益"] > 0]["淨損益"]
    losses = tdf[tdf["淨損益"] <= 0]["淨損益"].abs()
    pf = round(wins.sum() / losses.sum(), 2) if len(losses) > 0 and losses.sum() > 0 else 9.99
    tot = int(tdf["淨損益"].sum())
    return tdf, {"總損益": tot, "報酬率": f"{(tot/init_cap*100):+.1f}%", "勝率": f"{(len(wins)/len(tdf)*100):.1f}%", "筆數": len(tdf), "盈虧比": f"{pf}"}

def scan_realtime_swing_signals(syms, tf="15m", min_lvl=3):
    rows = []
    for s in syms:
        raw, mkt, tk = fetch_history_raw(s, tf, period="5d")
        if len(raw) < 20: continue
        df = compute_indicators(raw, mkt, tf, min_lvl=min_lvl); lat = df.iloc[-1]; bl, sl = int(lat["BUY_LVL"]), int(lat["SELL_LVL"])
        k_tag = ("Kalman多" if lat["K_TREND_UP"] else "Kalman空") + ("(+回踩)" if lat["K_RET_PLUS"] else ("(x回踩)" if lat["K_RET_X"] else ""))
        if bl >= min_lvl and lat["LONG_SCORE"] > lat["SHORT_SCORE"]: act, sc, z = f"🟡 買進 {bl}級", int(lat["LONG_SCORE"]), detect_zones(df.tail(60), "做多")
        elif sl >= min_lvl and lat["SHORT_SCORE"] > lat["LONG_SCORE"]: act, sc, z = f"⚪ 賣空 {sl}級", int(lat["SHORT_SCORE"]), detect_zones(df.tail(60), "賣空")
        else: continue
        rows.append({"訊號": act, "標的": format_sym_name(tk), "趨勢": k_tag, "報價": round(float(lat["close"]), 2), "情緒": int(lat["FEAR_GREED"]), "總分": f"{sc}分", "操作價": z["pred_entry"], "停利": z["pred_target"], "停損": z["pred_stop"]})
    return pd.DataFrame(rows)

def run_weekly_ai_auto_backtest(start_d, end_d, mode="當沖", wk_cap=100000, disc=0.28, m_fee=20, min_sc=60):
    syms = fetch_twse_all_liquid(max_price=(wk_cap / 1000.0) * 0.95, top_n=35)
    is_dt = ("當沖" in mode); data_map = {}
    for s in syms:
        raw, mkt, tk = fetch_history_raw(s, "1d", start_d, end_d)
        if len(raw) >= 15 and mkt == "TW":
            df = compute_indicators(raw, "TW", "1d")
            df["d_str"], df["wk"] = df["dt"].dt.strftime("%Y-%m-%d"), df["dt"].apply(lambda x: f"{x.isocalendar()[0]}-W{x.isocalendar()[1]:02d}")
            data_map[tk] = df.set_index("d_str")
    all_dates = sorted(list(set(d for df in data_map.values() for d in df.index)))
    logs, cur_wk, cap = [], None, float(wk_cap)
    for i in range(1, len(all_dates) - 1):
        today, tmr = all_dates[i], all_dates[i + 1]
        wk = next(df.loc[today, "wk"] for df in data_map.values() if today in df.index)
        if wk != cur_wk: cur_wk, cap = wk, float(wk_cap)
        cands = []
        for tk, df in data_map.items():
            if today in df.index and (is_dt or tmr in df.index):
                r, pr = df.loc[today], df.iloc[df.index.get_loc(today) - 1]
                if pr["close"] * 1000 > cap: continue
                if int(pr["LONG_SCORE"]) >= min_sc and pr["K_TREND_UP"]: cands.append((tk, "做多", int(pr["LONG_SCORE"]), r, df.loc[tmr] if tmr in df.index else r))
                elif int(pr["SHORT_SCORE"]) >= min_sc and (not pr["K_TREND_UP"]): cands.append((tk, "賣空", int(pr["SHORT_SCORE"]), r, df.loc[tmr] if tmr in df.index else r))
        cands.sort(key=lambda x: x[2], reverse=True); picks = cands[:2]
        if not picks or cap < 10000: continue
        alloc, day_pnl = min(cap / len(picks), wk_cap * 0.5), 0.0
        for tk, side, sc, r, nr in picks:
            p1, p2, sd = float(r["open"] if is_dt else r["close"]), float(r["close"] if is_dt else nr["open"]), (today if is_dt else tmr)
            lots = int(alloc // (p1 * 1000))
            sh = lots * 1000 if lots >= 1 else int(alloc // p1)
            if sh <= 0: continue
            cid = tk.replace(".TW", "").replace(".TWO", "")
            tax_r = 0.001 if cid.startswith("00") else (0.0015 if is_dt else 0.003)
            ba, sa = (p1 if side=="做多" else p2) * sh, (p2 if side=="做多" else p1) * sh
            pnl = (sa - ba) - max(math.floor(ba*0.001425*disc), m_fee) - max(math.floor(sa*0.001425*disc), m_fee) - math.floor(sa*tax_r)
            day_pnl += pnl
            logs.append({"週次": wk, "進場日": today, "出場日": sd, "模式": f"{mode}({side})", "標的": f"{format_sym_name(tk)}({'ETF' if cid.startswith('00') else '個股'})", "AI評分": f"{sc}分", "股數": sh, "進價": round(p1, 2), "出價": round(p2, 2), "淨損益": int(round(pnl)), "週餘額": int(round(cap + day_pnl))})
        cap += day_pnl
    return pd.DataFrame(logs)
