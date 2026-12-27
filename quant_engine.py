import pandas as pd, numpy as np
from datetime import timedelta
from quant_data import fetch_history_raw, format_sym_name

def _kalman_1d(src, length, r=0.01, q=0.1):
    n = len(src); est = np.zeros(n)
    if n == 0: return est
    est[0] = src[0]; err_est, err_meas, q_step = 1.0, r * max(1, int(length)), q / max(1, int(length))
    for i in range(1, n):
        pred = est[i - 1]; kg = err_est / (err_est + err_meas)
        est[i] = pred + kg * (src[i] - pred); err_est = (1.0 - kg) * err_est + q_step
    return est

def compute_kalman_trend_levels(df, short_len=50, long_len=150):
    c, h, l = df["close"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(); n = len(df)
    sk, lk = _kalman_1d(c, short_len), _kalman_1d(c, long_len); tup = sk > lk
    pc = pd.Series(c).shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    atr_h = (tr.rolling(200, min_periods=1).mean() * 0.5).fillna(df["close"] * 0.005).to_numpy()
    boxes, su, sd, rx, rp = [], np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    cb = None
    for i in range(1, n):
        if tup[i] and not tup[i-1]:
            su[i], cb = True, {"x0": i, "x1": i, "top": float(l[i] + atr_h[i]), "bot": float(l[i]), "bull": True}; boxes.append(cb)
        elif (not tup[i]) and tup[i-1]:
            sd[i], cb = True, {"x0": i, "x1": i, "top": float(h[i]), "bot": float(h[i] - atr_h[i]), "bull": False}; boxes.append(cb)
        elif cb is not None: cb["x1"] = i
        if i >= 2 and cb is not None:
            if (not cb["bull"]) and h[i] < cb["bot"] and h[i-1] >= cb["bot"]: rx[i-1] = True
            if cb["bull"] and l[i] > cb["top"] and l[i-1] <= cb["top"]: rp[i-1] = True
    df["K_SHORT"], df["K_LONG"], df["K_TREND_UP"] = sk, lk, tup
    df["K_SIG_UP"], df["K_SIG_DN"], df["K_RET_X"], df["K_RET_PLUS"] = su, sd, rx, rp
    return df, boxes[-12:]

def compute_luxalgo_msb_ob(df, pivot_len=7, msb_z=0.5, max_obs=6):
    c, h, l, o = df["close"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["open"].to_numpy(); n = len(df)
    chg = pd.Series(c).diff().fillna(0.0)
    mz = ((chg - chg.rolling(50, min_periods=5).mean()) / chg.rolling(50, min_periods=5).std().replace(0, np.nan)).fillna(0.0).to_numpy()
    mb, ms = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool); obs, lph, lpl, tot, mit = [], np.nan, np.nan, 0, 0
    for i in range(pivot_len * 2, n):
        p = i - pivot_len
        if h[p] == np.max(h[p - pivot_len : i + 1]): lph = h[p]
        if l[p] == np.min(l[p - pivot_len : i + 1]): lpl = l[p]
        ib = (not np.isnan(lph)) and c[i] > lph and c[i-1] <= lph and mz[i] > msb_z
        is_ = (not np.isnan(lpl)) and c[i] < lpl and c[i-1] >= lpl and mz[i] < -msb_z
        if ib or is_:
            if ib: mb[i], lph = True, np.nan
            else: ms[i], lpl = True, np.nan
            tot += 1; obi = max(0, i - 1)
            for k in range(1, min(11, i)):
                if (ib and c[i-k] < o[i-k]) or (is_ and c[i-k] > o[i-k]): obi = i - k; break
            obs.append({"x0": obi, "x1": n - 1, "top": float(h[obi]), "bot": float(l[obi]), "bull": ib, "mit": False})
        for ob in obs:
            if not ob["mit"] and ((ob["bull"] and l[i] < ob["bot"]) or ((not ob["bull"]) and h[i] > ob["top"])):
                ob["mit"], ob["x1"], mit = True, i, mit + 1
    df["MSB_BULL"], df["MSB_BEAR"] = mb, ms
    return df, obs[-max_obs:], (round((mit / tot) * 100, 1) if tot > 0 else 0.0)

def compute_indicators(df, market, tf_code="5m", vol_mult=1.3, rsi_sell=80, rsi_buy=25, bb_std=2.0, min_lvl=1, st_p=10, st_m=3.0, piv_len=7, msb_z=0.5, k_short=50, k_long=150):
    df = df.copy(); df["vol_display"] = df["volume"] / 1000.0 if market == "TW" else df["volume"]
    for n in [20, 50, 200]: df[f"EMA{n}"] = df["close"].ewm(span=n, adjust=False).mean()
    df["MA20"], df["VOL_MA5"] = df["close"].rolling(20).mean(), df["vol_display"].rolling(5).mean()
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14, min_periods=1).mean()
    hl2, ca = ((df["high"] + df["low"]) / 2.0).to_numpy(), df["close"].to_numpy()
    atr_st = tr.ewm(alpha=1/st_p, adjust=False).mean().to_numpy()
    ub, lb = hl2 + st_m * atr_st, hl2 - st_m * atr_st; stl, std = np.full(len(df), np.nan), np.ones(len(df), dtype=int)
    for i in range(1, len(df)):
        if ub[i] >= ub[i-1] and ca[i-1] <= ub[i-1]: ub[i] = ub[i-1]
        if lb[i] <= lb[i-1] and ca[i-1] >= lb[i-1]: lb[i] = lb[i-1]
        std[i] = (-1 if ca[i] < lb[i] else 1) if std[i-1] == 1 else (1 if ca[i] > ub[i] else -1)
        stl[i] = lb[i] if std[i] == 1 else ub[i]
    df["ST_DIR"], df["ST_UP"], df["ST_DN"] = std, np.where(std == 1, stl, np.nan), np.where(std == -1, stl, np.nan)

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    sd = ((df["dt"] - timedelta(hours=12)).dt.date if market == "US" else df["dt"].dt.date) if tf_code != "1d" else df.index // 20
    df["VWAP"] = ((tp * df["volume"]).groupby(sd).cumsum() / df["volume"].groupby(sd).cumsum().replace(0, np.nan)).fillna(tp)
    df["BB_UPPER"], df["BB_LOWER"] = df["MA20"] + bb_std * df["close"].rolling(20).std(), df["MA20"] - bb_std * df["close"].rolling(20).std()
    df["MACD_DIF"] = df["close"].ewm(span=12, adjust=False).mean() - df["close"].ewm(span=26, adjust=False).mean()
    df["MACD_DEA"] = df["MACD_DIF"].ewm(span=9, adjust=False).mean(); df["MACD_HIST"] = (df["MACD_DIF"] - df["MACD_DEA"]) * 2
    df["MACD_GOLD"] = (df["MACD_DIF"] > df["MACD_DEA"]) & (df["MACD_DIF"].shift(1) <= df["MACD_DEA"].shift(1))
    df["MACD_DEAD"] = (df["MACD_DIF"] < df["MACD_DEA"]) & (df["MACD_DIF"].shift(1) >= df["MACD_DEA"].shift(1))
    d = df["close"].diff()
    df["RSI"] = (100 - (100 / (1 + (d.clip(lower=0).rolling(14).mean() / (-d.clip(upper=0)).rolling(14).mean().replace(0, np.nan))))).fillna(50.0)
    df["FEAR_GREED"] = (df["RSI"] * 0.45 + ((df["close"] - df["EMA50"]) / df["EMA50"].replace(0, np.nan) * 500 + 50).clip(0, 100).fillna(50) * 0.35 + (100 - (df["ATR14"] / df["close"]).rolling(50, min_periods=5).rank(pct=True).fillna(0.5) * 100) * 0.20).clip(0, 100).round(1)

    sub = df.tail(120); lo, hi = float(sub["low"].min()), float(sub["high"].max())
    edges = np.linspace(lo, hi, 25) if hi > lo else np.linspace(lo - 1, hi + 1, 25)
    idx = np.clip(np.digitize(((sub["high"] + sub["low"] + sub["close"]) / 3.0).to_numpy(), edges) - 1, 0, 23)
    best = int(np.argmax(np.bincount(idx, weights=sub["volume"].to_numpy(), minlength=24)))
    df["POC"] = round(float((edges[best] + edges[best + 1]) / 2.0), 2)

    df, obs, _ = compute_luxalgo_msb_ob(df, piv_len, msb_z); df, _ = compute_kalman_trend_levels(df, k_short, k_long)
    df.attrs["obs"] = obs
    vp = np.where(df["vol_display"] > df["VOL_MA5"] * vol_mult, 14.0, np.where(df["vol_display"] > df["VOL_MA5"], 8.0, 0.0))
    rp = np.where(df["K_RET_PLUS"] | df["K_RET_PLUS"].shift(1, fill_value=False), 14, 0)
    rx = np.where(df["K_RET_X"] | df["K_RET_X"].shift(1, fill_value=False), 14, 0)

    df["LONG_SCORE"] = np.clip(np.where(df["close"] >= df["VWAP"], 16, 0) + np.where(df["ST_DIR"] == 1, 16, 0) + np.where(df["close"] > df["EMA20"], 14, 0) + np.where(df["MACD_DIF"] >= df["MACD_DEA"], 12, 0) + vp + np.where((df["RSI"] >= 48) & (df["RSI"] < rsi_sell), 10, 0) + np.where(df["K_TREND_UP"], 14, 0) + np.where(df["MSB_BULL"], 10, 0) + rp, 0, 100).astype(int)
    df["SHORT_SCORE"] = np.clip(np.where(df["close"] <= df["VWAP"], 16, 0) + np.where(df["ST_DIR"] == -1, 16, 0) + np.where(df["close"] < df["EMA20"], 14, 0) + np.where(df["MACD_DIF"] <= df["MACD_DEA"], 12, 0) + vp + np.where((df["RSI"] <= 52) & (df["RSI"] > rsi_buy), 10, 0) + np.where(~df["K_TREND_UP"], 14, 0) + np.where(df["MSB_BEAR"], 10, 0) + rx, 0, 100).astype(int)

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

def analyze_full_strategy_consensus(pdf, obs, rr=1.25):
    lat = pdf.iloc[-1]; c = float(lat["close"]); atr = float(lat["ATR14"] if pd.notna(lat["ATR14"]) and lat["ATR14"] > 0 else c * 0.015)
    poc, vwap = float(lat.get("POC", c)), float(lat["VWAP"])
    bob, sob = [o for o in obs if o["bull"] and not o["mit"]], [o for o in obs if (not o["bull"]) and not o["mit"]]
    votes = [("Kalman", 1 if lat["K_TREND_UP"] else -1), ("Supertrend", 1 if lat["ST_DIR"] == 1 else -1), ("EMA均線", 1 if (c > lat["EMA20"] and lat["EMA20"] >= lat["EMA50"]) else (-1 if (c < lat["EMA20"] and lat["EMA20"] <= lat["EMA50"]) else 0)), ("VWAP", 1 if c >= vwap else -1), ("MACD", 1 if lat["MACD_HIST"] >= 0 else -1), ("訂單塊", 1 if len(bob) > len(sob) else (-1 if len(sob) > len(bob) else 0))]
    bc, sc = sum(1 for _, v in votes if v == 1), sum(1 for _, v in votes if v == -1)
    lsc, ssc = int(lat["LONG_SCORE"]), int(lat["SHORT_SCORE"])
    if bc >= 4 and lsc >= ssc:
        reg, act = "🟢 強勢多頭共振", "建議偏多操作"
        ent = round(max(bob[-1]["top"] if bob else min(vwap, poc), min(c, (vwap + lat["EMA20"]) / 2.0)), 2)
        if abs(ent - c) > atr * 1.2: ent = round(c - atr * 0.25, 2)
        stp = round(ent - atr * 1.5, 2); tp1 = round(ent + (ent - stp) * rr, 2); tp2 = round(ent + (ent - stp) * (rr + 0.8), 2)
    elif sc >= 4 and ssc > lsc:
        reg, act = "🔴 強勢空頭共振", "建議偏空操作"
        ent = round(min(sob[-1]["bot"] if sob else max(vwap, poc), max(c, (vwap + lat["EMA20"]) / 2.0)), 2)
        if abs(ent - c) > atr * 1.2: ent = round(c + atr * 0.25, 2)
        stp = round(ent + atr * 1.5, 2); tp1 = round(ent - (stp - ent) * rr, 2); tp2 = round(ent - (stp - ent) * (rr + 0.8), 2)
    else:
        reg, act = "🟡 震盪整理", "區間高出低進"
        ent = round(min(vwap, poc), 2) if lsc >= ssc else round(max(vwap, poc), 2)
        stp = round(ent - atr * 1.3, 2) if lsc >= ssc else round(ent + atr * 1.3, 2)
        tp1 = round(ent + atr * 1.5, 2) if lsc >= ssc else round(ent - atr * 1.5, 2)
        tp2 = round(float(pdf.tail(40)["high"].max()), 2) if lsc >= ssc else round(float(pdf.tail(40)["low"].min()), 2)
    return {"regime": reg, "action": act, "bull_cnt": bc, "bear_cnt": sc, "pred_entry": ent, "pred_stop": stp, "pred_target": tp1, "pred_tp2": tp2, "poc": round(poc, 2), "detail": "｜".join([f"{k}:{'多' if v==1 else ('空' if v==-1 else '平')}" for k, v in votes])}

def scan_realtime_swing_signals(syms, tf="15m", min_lvl=3):
    rows = []
    for s in syms:
        raw, mkt, tk = fetch_history_raw(s, tf, period="5d")
        if len(raw) < 20: continue
        df = compute_indicators(raw, mkt, tf, min_lvl=min_lvl); lat = df.iloc[-1]; bl, sl = int(lat["BUY_LVL"]), int(lat["SELL_LVL"])
        z = analyze_full_strategy_consensus(df.tail(60), df.attrs.get("obs", []))
        if bl >= min_lvl and lat["LONG_SCORE"] > lat["SHORT_SCORE"]: act, sc = f"🟡 買進 {bl}級", int(lat["LONG_SCORE"])
        elif sl >= min_lvl and lat["SHORT_SCORE"] > lat["LONG_SCORE"]: act, sc = f"⚪ 賣空 {sl}級", int(lat["SHORT_SCORE"])
        else: continue
        rows.append({"訊號": act, "標的": format_sym_name(tk), "綜合研判": z["regime"], "報價": round(float(lat["close"]), 2), "情緒": int(lat["FEAR_GREED"]), "總分": f"{sc}分", "建議進場": z["pred_entry"], "停利": z["pred_target"], "停損": z["pred_stop"]})
    return pd.DataFrame(rows)

def generate_ai_daytrade_picks(syms, rr=1.25):
    picks = []
    for s in syms[:15]:
        raw, mkt, tk = fetch_history_raw(s, "5m", period="5d")
        if len(raw) < 30: continue
        df = compute_indicators(raw, mkt, "5m")
        lat = df.iloc[-1]; z = analyze_full_strategy_consensus(df.tail(60), df.attrs.get("obs", []), rr)
        vol_ratio = round(float(lat["vol_display"] / (lat["VOL_MA5"] + 1e-9)), 2)
        lsc, ssc = int(lat["LONG_SCORE"]), int(lat["SHORT_SCORE"])
        best_sc = max(lsc, ssc)
        if best_sc < 55 and vol_ratio < 1.2: continue
        is_long = lsc >= ssc
        t_in = "09:05–09:35 (突破站穩 VWAP 切入)" if is_long else "09:15–09:45 (反彈不過 VWAP 放空)"
        t_out = "11:00 前分批止盈，最遲 13:15 強制平倉"
        picks.append({
            "標的": format_sym_name(tk),
            "AI 策略方向": f"🟢 偏多做多 ({lsc}分)" if is_long else f"🔴 先賣後買 ({ssc}分)",
            "建議進場時間": t_in,
            "建議出場時間": t_out,
            "進場 / 停利 / 停損": f"{z['pred_entry']} / {z['pred_target']} / {z['pred_stop']}",
            "量能倍數": f"{vol_ratio}x",
            "_sort": best_sc + vol_ratio * 5
        })
    if not picks: return pd.DataFrame()
    return pd.DataFrame(picks).sort_values("_sort", ascending=False).drop(columns=["_sort"]).head(6)
