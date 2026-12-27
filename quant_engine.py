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

def compute_squeeze_momentum(df, length=20, mult=2.0, length_kc=20, mult_kc=1.5):
    c, h, l = df["close"], df["high"], df["low"]
    basis = c.rolling(length, min_periods=1).mean()
    dev = mult_kc * c.rolling(length, min_periods=1).std().fillna(0)
    upper_bb, lower_bb = basis + dev, basis - dev

    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    ma_kc = c.rolling(length_kc, min_periods=1).mean()
    rangema = tr.rolling(length_kc, min_periods=1).mean()
    upper_kc, lower_kc = ma_kc + rangema * mult_kc, ma_kc - rangema * mult_kc

    sqz_on = (lower_bb > lower_kc) & (upper_bb < upper_kc)
    sqz_off = (lower_bb < lower_kc) & (upper_bb > upper_kc)

    hh = h.rolling(length_kc, min_periods=1).max()
    ll = l.rolling(length_kc, min_periods=1).min()
    delta = c - (((hh + ll) / 2.0 + ma_kc) / 2.0)

    def _linreg_end(arr):
        n = len(arr)
        if n < 2: return float(arr[-1])
        x = np.arange(n, dtype=float)
        slope, intercept = np.polyfit(x, arr, 1)
        return float(intercept + slope * (n - 1))

    val = delta.rolling(length_kc, min_periods=1).apply(_linreg_end, raw=True).fillna(0.0)
    prev_val = val.shift(1).fillna(0.0)

    # 將 SQZMOM 動能換算成 0~100 爆發指數 (50為中性零軸，>70多頭爆發，<30空頭爆發)
    scale = (tr.rolling(30, min_periods=1).mean() * 0.8).replace(0, np.nan).fillna(c * 0.01)
    sqz_idx = np.clip(50 + (val / scale) * 25, 0, 100).round(0).astype(int)

    # 標記關鍵爆發轉折點（避免每根重疊，僅標示擠壓釋放或強動能加速點）
    burst_bull = (sqz_idx >= 68) & (val > prev_val) & (sqz_off | (sqz_idx.shift(1, fill_value=50) < 68))
    burst_bear = (sqz_idx <= 32) & (val < prev_val) & (sqz_off | (sqz_idx.shift(1, fill_value=50) > 32))

    bcolor = np.where(val > 0, np.where(val > prev_val, "#00e676", "#00897b"), np.where(val < prev_val, "#ff1744", "#880e4f"))
    scolor = np.where(sqz_on, "#131722", np.where(sqz_off, "#94a3b8", "#2962ff"))

    df["SQZ_VAL"], df["SQZ_BCOLOR"], df["SQZ_SCOLOR"] = val, bcolor, scolor
    df["SQZ_ON"], df["SQZ_OFF"], df["SQZ_INDEX"] = sqz_on, sqz_off, sqz_idx
    df["SQZ_BURST_BULL"], df["SQZ_BURST_BEAR"] = burst_bull, burst_bear
    return df

def _eval_kernel(u, style="Laplace"):
    au = np.abs(u)
    if style == "Gaussian": return np.exp(-0.5 * (u ** 2)) / np.sqrt(2.0 * np.pi)
    elif style == "Triangular": return np.where(au <= 1.0, 1.0 - au, 0.0)
    elif style == "Epanechnikov": return np.where(au <= 1.0, 0.75 * (1.0 - u ** 2), 0.0)
    elif style == "Quartic": return np.where(au <= 1.0, (15.0 / 16.0) * ((1.0 - u ** 2) ** 2), 0.0)
    elif style == "Logistic": return 1.0 / (np.exp(np.clip(u, -20, 20)) + 2.0 + np.exp(np.clip(-u, -20, 20)))
    elif style == "Cosine": return np.where(au <= 1.0, (np.pi / 4.0) * np.cos((np.pi / 2.0) * u), 0.0)
    elif style == "Exponential": return np.exp(-au)
    elif style == "Silverman": return np.where(au <= 0.5, 0.5 * np.exp(-u / 2.0) * np.sin(u / 2.0 + np.pi / 4.0), 0.0)
    elif style == "Tent": return np.where(au <= 1.0, 1.0 - au, 0.0)
    elif style == "Cauchy": return 1.0 / (np.pi * (1.0 + u ** 2))
    elif style == "Sinc": return np.where(u == 0, 1.0, np.sin(np.pi * np.where(u == 0, 1e-9, u)) / (np.pi * np.where(u == 0, 1e-9, u)))
    elif style == "Wave": return np.where(au <= 1.0, (1.0 - au) * np.cos(np.pi * u), 0.0)
    elif style == "Parabolic": return np.where(au <= 1.0, 1.0 - u ** 2, 0.0)
    elif style == "Power": return np.where(au <= 1.0, (1.0 - au ** 3) ** 3, 0.0)
    elif style == "Log Logistic": return 1.0 / ((1.0 + au) ** 2)
    elif style == "Morters": return np.where(au <= np.pi, (1.0 + np.cos(u)) / (2.0 * np.pi), 0.0)
    else: return 0.5 * np.exp(-au)

def compute_multi_kernel_regression(df, bandwidth=14, kernel_style="Laplace", deviations=2.0):
    src = df["close"].to_numpy(dtype=float); n = len(src); bw = max(2, int(bandwidth))
    lags = np.arange(bw, dtype=float)
    weights = _eval_kernel((lags ** 2) / (bw ** 2), kernel_style)
    if np.sum(weights) == 0: weights = np.ones(bw)
    weights = weights / np.sum(weights)

    mkr_est, mkr_std = np.copy(src), np.zeros(n)
    for idx in range(n):
        k_len = min(idx + 1, bw)
        w_sub = weights[:k_len] / np.sum(weights[:k_len])
        window = src[idx - k_len + 1 : idx + 1][::-1]
        est_val = float(np.sum(window * w_sub))
        mkr_est[idx] = est_val
        if k_len > 1: mkr_std[idx] = float(np.sqrt(np.mean((window - est_val) ** 2)) * deviations)

    est_s = pd.Series(mkr_est, index=df.index)
    up_dir = est_s.diff().fillna(0.0) > 0
    df["MKR_EST"], df["MKR_UPPER"], df["MKR_LOWER"], df["MKR_DIR"] = est_s, est_s + mkr_std, est_s - mkr_std, up_dir
    df["MKR_UP_SIG"] = up_dir & (~up_dir.shift(1, fill_value=False))
    df["MKR_DN_SIG"] = (~up_dir) & (up_dir.shift(1, fill_value=True))
    return df

def compute_indicators(df, market, tf_code="5m", vol_mult=1.3, rsi_sell=80, rsi_buy=25, bb_std=2.0, min_lvl=1, st_p=10, st_m=3.0, piv_len=7, msb_z=0.5, k_short=50, k_long=150, mkr_bw=14, mkr_kernel="Laplace", mkr_dev=2.0):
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

    df, obs, _ = compute_luxalgo_msb_ob(df, piv_len, msb_z)
    df, _ = compute_kalman_trend_levels(df, k_short, k_long)
    df = compute_squeeze_momentum(df)
    df = compute_multi_kernel_regression(df, mkr_bw, mkr_kernel, mkr_dev)
    df.attrs["obs"] = obs

    vp = np.where(df["vol_display"] > df["VOL_MA5"] * vol_mult, 14.0, np.where(df["vol_display"] > df["VOL_MA5"], 8.0, 0.0))
    rp = np.where(df["K_RET_PLUS"] | df["K_RET_PLUS"].shift(1, fill_value=False), 14, 0)
    rx = np.where(df["K_RET_X"] | df["K_RET_X"].shift(1, fill_value=False), 14, 0)
    sqz_b = np.where((df["SQZ_VAL"] > 0) & df["SQZ_OFF"], 8, 0)
    sqz_s = np.where((df["SQZ_VAL"] < 0) & df["SQZ_OFF"], 8, 0)
    mkr_b = np.where(df["MKR_DIR"], 6, 0)
    mkr_s = np.where(~df["MKR_DIR"], 6, 0)

    df["LONG_SCORE"] = np.clip(np.where(df["close"] >= df["VWAP"], 16, 0) + np.where(df["ST_DIR"] == 1, 16, 0) + np.where(df["close"] > df["EMA20"], 14, 0) + np.where(df["MACD_DIF"] >= df["MACD_DEA"], 12, 0) + vp + np.where((df["RSI"] >= 48) & (df["RSI"] < rsi_sell), 10, 0) + np.where(df["K_TREND_UP"], 14, 0) + np.where(df["MSB_BULL"], 10, 0) + rp + sqz_b + mkr_b, 0, 100).astype(int)
    df["SHORT_SCORE"] = np.clip(np.where(df["close"] <= df["VWAP"], 16, 0) + np.where(df["ST_DIR"] == -1, 16, 0) + np.where(df["close"] < df["EMA20"], 14, 0) + np.where(df["MACD_DIF"] <= df["MACD_DEA"], 12, 0) + vp + np.where((df["RSI"] <= 52) & (df["RSI"] > rsi_buy), 10, 0) + np.where(~df["K_TREND_UP"], 14, 0) + np.where(df["MSB_BEAR"], 10, 0) + rx + sqz_s + mkr_s, 0, 100).astype(int)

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

def analyze_full_strategy_consensus(pdf, obs, sl_pct=0.03, tp_pct=0.05):
    """以做多為主設定標記，並產出全參數各時間段（早盤/盤中/尾盤）做多、偏空預測"""
    lat = pdf.iloc[-1]; c = float(lat["close"]); atr = float(lat["ATR14"] if pd.notna(lat["ATR14"]) and lat["ATR14"] > 0 else c * 0.015)
    poc, vwap = float(lat.get("POC", c)), float(lat["VWAP"])
    sqz_idx = int(lat.get("SQZ_INDEX", 50))
    rsi_val = float(lat.get("RSI", 50.0))
    bob, sob = [o for o in obs if o["bull"] and not o["mit"]], [o for o in obs if (not o["bull"]) and not o["mit"]]

    votes = [
        ("Kalman", 1 if lat["K_TREND_UP"] else -1),
        ("多核回歸", 1 if lat.get("MKR_DIR", True) else -1),
        ("EMA均線", 1 if (c > lat["EMA20"] and lat["EMA20"] >= lat["EMA50"]) else (-1 if (c < lat["EMA20"] and lat["EMA20"] <= lat["EMA50"]) else 0)),
        ("VWAP", 1 if c >= vwap else -1),
        ("SQZMOM", 1 if sqz_idx >= 55 else (-1 if sqz_idx <= 45 else 0)),
        ("訂單塊", 1 if len(bob) > len(sob) else (-1 if len(sob) > len(bob) else 0))
    ]
    bc, sc = sum(1 for _, v in votes if v == 1), sum(1 for _, v in votes if v == -1)
    lsc, ssc = int(lat["LONG_SCORE"]), int(lat["SHORT_SCORE"])

    if bc >= 4 and lsc >= ssc:
        reg, act = "🟢 強勢多頭共振", "建議偏多買進"
    elif sc >= 4 and ssc > lsc:
        reg, act = "🔴 短線偏空警戒", "反彈偏空/低接觀察"
    else:
        reg, act = "🟡 震盪整理", "區間回測支撐做多"

    ent = round(max(bob[-1]["top"] if bob else min(vwap, poc), min(c, (vwap + lat["EMA20"]) / 2.0)), 2)
    if abs(ent - c) > atr * 1.2:
        ent = round(c, 2)
    stp = round(ent * (1 - sl_pct), 2)
    tp1 = round(ent * (1 + tp_pct), 2)
    tp2 = round(ent * (1 + tp_pct * 1.5), 2)

    # 全參數各時間段做多 / 偏空預測邏輯
    # 1. 早盤 (09:00-10:30)：看 SQZMOM 爆發指數與開盤均價 VWAP
    if sqz_idx >= 60 and c >= vwap:
        p_morning = f"🟢 偏多爆發 (SQZ {sqz_idx})"
    elif sqz_idx <= 40 and c < vwap:
        p_morning = f"🔴 偏空下殺 (SQZ {sqz_idx})"
    else:
        p_morning = f"🟡 震盪洗盤 (SQZ {sqz_idx})"

    # 2. 盤中 (10:30-12:00)：看 Multi Kernel 多核回歸斜率與 Kalman 趨勢
    if lat.get("MKR_DIR", True) and lat["K_TREND_UP"]:
        p_midday = "🟢 沿多核均線偏多"
    elif (not lat.get("MKR_DIR", True)) and (not lat["K_TREND_UP"]):
        p_midday = "🔴 雙趨勢轉弱偏空"
    else:
        p_midday = "🟡 均線糾結高出低進"

    # 3. 尾盤 (12:00-13:30)：看 RSI 過熱度與籌碼 POC 支撐壓力
    if rsi_val >= 75:
        p_close = "🔴 RSI過熱防獲利回吐"
    elif c >= poc and lsc > ssc:
        p_close = "🟢 站穩POC尾盤偏多"
    else:
        p_close = "⚪ 壓在POC下偏空防守"

    session_summary = f"早盤：{p_morning} ｜ 盤中：{p_midday} ｜ 尾盤：{p_close}"
    short_session = f"早:{'多' if '偏多' in p_morning else ('空' if '偏空' in p_morning else '盤')} / 中:{'多' if '偏多' in p_midday else ('空' if '偏空' in p_midday else '盤')} / 尾:{'多' if '偏多' in p_close else '空'}"

    return {
        "regime": reg, "action": act, "bull_cnt": bc, "bear_cnt": sc,
        "pred_entry": ent, "pred_stop": stp, "pred_target": tp1, "pred_tp2": tp2,
        "poc": round(poc, 2), "sqz_idx": sqz_idx,
        "session_summary": session_summary, "short_session": short_session,
        "detail": "｜".join([f"{k}:{'多' if v==1 else ('空' if v==-1 else '平')}" for k, v in votes])
    }

def scan_realtime_swing_signals(syms, tf="15m", min_lvl=3):
    rows = []
    for s in syms:
        raw, mkt, tk = fetch_history_raw(s, tf, period="5d")
        if len(raw) < 20: continue
        df = compute_indicators(raw, mkt, tf, min_lvl=min_lvl); lat = df.iloc[-1]; bl, sl = int(lat["BUY_LVL"]), int(lat["SELL_LVL"])
        z = analyze_full_strategy_consensus(df.tail(60), df.attrs.get("obs", []))
        if bl >= min_lvl and lat["LONG_SCORE"] > lat["SHORT_SCORE"]: act, sc = f"★{bl} 買進", int(lat["LONG_SCORE"])
        elif sl >= min_lvl and lat["SHORT_SCORE"] > lat["LONG_SCORE"]: act, sc = f"★{sl} 警戒", int(lat["SHORT_SCORE"])
        else: continue
        rows.append({"訊號": act, "標的": format_sym_name(tk), "綜合研判": z["regime"], "報價": round(float(lat["close"]), 2), "SQZ爆發": z["sqz_idx"], "總分": f"{sc}分", "建議進場": z["pred_entry"], "停利(+5%) / 停損(-3%)": f"{z['pred_target']} / {z['pred_stop']}"})
    return pd.DataFrame(rows)

def generate_ai_nextday_daytrade_picks(buy_chips_df, sell_chips_df, prev_dt_df):
    chip_map = {}
    if buy_chips_df is not None and not buy_chips_df.empty:
        for _, r in buy_chips_df.iterrows():
            code = str(r.get("代號", "")).strip()
            if code:
                chip_map[code] = {"法人動向": "🟢 法人/自營買超", "籌碼明細": f"合計{r.get('法人合計',0)}張(自營{r.get('自營商(張)',0)})"}
    if sell_chips_df is not None and not sell_chips_df.empty:
        for _, r in sell_chips_df.iterrows():
            code = str(r.get("代號", "")).strip()
            if code:
                chip_map[code] = {"法人動向": "🔴 法人/自營賣超", "籌碼明細": f"合計{r.get('法人合計',0)}張(自營{r.get('自營商(張)',0)})"}

    dt_codes = [str(x).strip() for x in prev_dt_df["代號"].tolist()] if (prev_dt_df is not None and not prev_dt_df.empty) else []
    etf_pool = ["0050", "0056", "00878", "00919", "00929", "00632R", "00680L", "00715L"]
    candidates = list(dict.fromkeys(list(chip_map.keys())[:15] + dt_codes[:15] + etf_pool))

    picks = []
    for code in candidates[:28]:
        raw, mkt, tk = fetch_history_raw(code, "15m", period="5d")
        if len(raw) < 20: continue
        df = compute_indicators(raw, mkt, "15m")
        lat = df.iloc[-1]; c_price = float(lat["close"])
        vol_ratio = round(float(lat["vol_display"] / (lat["VOL_MA5"] + 1e-9)), 2)
        lsc, ssc = int(lat["LONG_SCORE"]), int(lat["SHORT_SCORE"])
        c_info = chip_map.get(code, {"法人動向": "⚡ 當沖高周轉熱門", "籌碼明細": "量能活躍"})

        is_bull_chip = "買超" in c_info["法人動向"]
        is_bear_chip = "賣超" in c_info["法人動向"]

        if is_bull_chip or lsc >= ssc:
            direction = "🟢 偏多做多當沖"
            entry_p = round(c_price, 2)
            sl_p, tp_p = round(entry_p * 0.97, 2), round(entry_p * 1.05, 2)
            t_in = "09:05–09:30 (開盤確認站穩 VWAP 切入)"
            t_out = "11:00 前達 +5% 停利，最遲 13:15 平倉"
            score = lsc + (15 if is_bull_chip else 0) + vol_ratio * 4
        else:
            direction = "🔴 先賣後買當沖"
            entry_p = round(c_price, 2)
            sl_p, tp_p = round(entry_p * 1.03, 2), round(entry_p * 0.95, 2)
            t_in = "09:10–09:40 (反彈不過 VWAP 放空)"
            t_out = "11:30 前達 +5% 停利，最遲 13:15 回補"
            score = ssc + (15 if is_bear_chip else 0) + vol_ratio * 4

        asset_type = "ETF" if code.startswith("00") else "個股"
        picks.append({
            "類型": asset_type, "標的": format_sym_name(tk), "隔日AI策略": direction,
            "最後營業日法人/自營動向": f"{c_info['法人動向']} ({c_info['籌碼明細']})",
            "建議進場時間": t_in, "建議出場時間": t_out,
            "參考進場價": entry_p, "停利價(+5%)": tp_p, "停損價(-3%)": sl_p,
            "量能倍數": f"{vol_ratio}x", "_rank": score
        })

    if not picks: return pd.DataFrame()
    return pd.DataFrame(picks).sort_values("_rank", ascending=False).drop(columns=["_rank"]).head(12)
