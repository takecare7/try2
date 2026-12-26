import pandas as pd, numpy as np, math
from datetime import datetime, timedelta
from quant_data import fetch_history_raw

def compute_indicators(df, market, tf_code="5m", vol_mult=1.3, rsi_sell=80, rsi_buy=25, bb_std=2.0, min_lvl=1, st_p=10, st_m=3.0, k_type="Laplace", k_bw=14, k_dev=2.0):
    df = df.copy()
    df["vol_display"] = df["volume"] / 1000.0 if market == "TW" else df["volume"]
    for n in [5, 10, 20]: df[f"MA{n}"] = df["close"].rolling(n).mean()
    for n in [20, 50, 200]: df[f"EMA{n}"] = df["close"].ewm(span=n, adjust=False).mean()
    df["VOL_MA5"] = df["vol_display"].rolling(5).mean()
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
    std = (df["close"] - df["KR"]).rolling(bw, min_periods=2).std().fillna(0.0) * float(k_dev)
    df["KR_UP"], df["KR_DN"], df["KR_SLOPE"] = df["KR"] + std, df["KR"] - std, df["KR"].diff().fillna(0.0)
    df["KR_BULL"], df["KR_BEAR"] = np.where(df["KR_SLOPE"] >= 0, df["KR"], np.nan), np.where(df["KR_SLOPE"] < 0, df["KR"], np.nan)

    up, dn = df["high"].diff(), -df["low"].diff()
    atr_s = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    p_di = 100 * (pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr_s)
    m_di = 100 * (pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr_s)
    df["ADX"] = (100 * ((p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan))).ewm(alpha=1/14, adjust=False).mean().fillna(20.0)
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
    rsv = ((df["close"] - df["low"].rolling(9).min()) / (df["high"].rolling(9).max() - df["low"].rolling(9).min()).replace(0, np.nan)) * 100
    df["K"] = rsv.ewm(com=2, adjust=False).mean().fillna(50.0); df["D"] = df["K"].ewm(com=2, adjust=False).mean().fillna(50.0)
    sub = df.tail(120); lo, hi = float(sub["low"].min()), float(sub["high"].max())
    edges = np.linspace(lo, hi, 25) if hi > lo else np.linspace(lo - 1, hi + 1, 25)
    idx = np.clip(np.digitize(((sub["high"] + sub["low"] + sub["close"]) / 3.0).to_numpy(), edges) - 1, 0, 23)
    poc = round(float((edges[int(np.argmax(np.bincount(idx, weights=sub["volume"].to_numpy(), minlength=24)))] + edges[int(np.argmax(np.bincount(idx, weights=sub["volume"].to_numpy(), minlength=24))) + 1]) / 2.0), 2)
    df["POC"] = poc

    vp = np.where(df["vol_display"] > df["VOL_MA5"] * 1.3, 12.0, np.where(df["vol_display"] > df["VOL_MA5"], 6.0, 0.0))
    ap = np.where(df["ADX"] >= 25, 12.0, np.where(df["ADX"] >= 20, 7.0, 0.0))
    df["LONG_SCORE"] = (np.where(df["close"] > df["VWAP"], 14, 0) + np.where(df["ST_DIR"] == 1, 14, 0) + np.where((df["close"] > df["EMA20"]) & (df["EMA20"] > df["EMA50"]), 14, np.where(df["close"] > df["EMA20"], 7, 0)) + np.where((df["MACD_DIF"] > df["MACD_DEA"]) & (df["MACD_HIST"] > 0), 12, np.where(df["MACD_DIF"] > df["MACD_DEA"], 6, 0)) + vp + ap + np.where((df["RSI"] >= 50) & (df["RSI"] < rsi_sell), 8, 0) + np.where(df["K"] > df["D"], 4, 0) + np.where((df["close"] > df["KR"]) & (df["KR_SLOPE"] > 0), 6, 0) + np.where(df["close"] >= poc, 4, 0)).astype(int)
    df["SHORT_SCORE"] = (np.where(df["close"] < df["VWAP"], 14, 0) + np.where(df["ST_DIR"] == -1, 14, 0) + np.where((df["close"] < df["EMA20"]) & (df["EMA20"] < df["EMA50"]), 14, np.where(df["close"] < df["EMA20"], 7, 0)) + np.where((df["MACD_DIF"] < df["MACD_DEA"]) & (df["MACD_HIST"] < 0), 12, np.where(df["MACD_DIF"] < df["MACD_DEA"], 6, 0)) + vp + ap + np.where((df["RSI"] <= 50) & (df["RSI"] > rsi_buy), 8, 0) + np.where(df["K"] < df["D"], 4, 0) + np.where((df["close"] < df["KR"]) & (df["KR_SLOPE"] < 0), 6, 0) + np.where(df["close"] <= poc, 4, 0)).astype(int)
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
    return {"res_top": round(rt, 2), "res_bottom": round(max(rt - atr*0.8, c*1.002), 2), "sup_top": round(min(sb + atr*0.8, c*0.998), 2), "sup_bottom": round(sb, 2), "pred_entry": ent, "pred_stop": stp, "pred_target": tgt, "poc": round(poc, 2)}

def scan_realtime_swing_signals(syms, tf="15m", min_lvl=3):
    rows = []
    for s in syms:
        raw, mkt, tk = fetch_history_raw(s, tf, period="5d")
        if len(raw) < 20: continue
        df = compute_indicators(raw, mkt, tf, min_lvl=min_lvl); lat = df.iloc[-1]; bl, sl = int(lat["BUY_LVL"]), int(lat["SELL_LVL"])
        if bl >= min_lvl and lat["LONG_SCORE"] > lat["SHORT_SCORE"]: act, sc, z = f"🟡 買進 {bl}級", int(lat["LONG_SCORE"]), detect_zones(df.tail(60), "做多")
        elif sl >= min_lvl and lat["SHORT_SCORE"] > lat["LONG_SCORE"]: act, sc, z = f"⚪ 賣空 {sl}級", int(lat["SHORT_SCORE"]), detect_zones(df.tail(60), "賣空")
        else: continue
        rows.append({"訊號": act, "代號": tk, "市場": "🇹🇼台" if mkt=="TW" else "🇺🇸美", "報價": round(float(lat["close"]), 2), "ST": "多" if lat["ST_DIR"]==1 else "空", "POC": z["poc"], "總分": f"{sc}分", "操作價": z["pred_entry"], "停利": z["pred_target"], "停損": z["pred_stop"]})
    return pd.DataFrame(rows)

def run_weekly_100k_backtest(syms, start_d, end_d, mode="當沖", wk_cap=100000, disc=0.28, m_fee=20, min_sc=60):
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
                if int(pr["LONG_SCORE"]) >= min_sc and pr["ST_DIR"] == 1: cands.append((tk, "做多", int(pr["LONG_SCORE"]), r, df.loc[tmr] if tmr in df.index else r))
                elif int(pr["SHORT_SCORE"]) >= min_sc and pr["ST_DIR"] == -1: cands.append((tk, "賣空", int(pr["SHORT_SCORE"]), r, df.loc[tmr] if tmr in df.index else r))
        cands.sort(key=lambda x: x[2], reverse=True); picks = cands[:2]
        if not picks or cap < 5000: continue
        alloc, day_pnl = min(cap / len(picks), wk_cap * 0.5), 0.0
        for tk, side, sc, r, nr in picks:
            p1, p2, sd = float(r["open"] if is_dt else r["close"]), float(r["close"] if is_dt else nr["open"]), (today if is_dt else tmr)
            sh = int(alloc // p1)
            if sh <= 0: continue
            cid = tk.replace(".TW", "").replace(".TWO", "")
            tax_r = 0.001 if cid.startswith("00") else (0.0015 if is_dt else 0.003)
            ba, sa = (p1 if side=="做多" else p2) * sh, (p2 if side=="做多" else p1) * sh
            pnl = (sa - ba) - max(math.floor(ba*0.001425*disc), m_fee) - max(math.floor(sa*0.001425*disc), m_fee) - math.floor(sa*tax_r)
            day_pnl += pnl
            logs.append({"週次": wk, "進場日": today, "出場日": sd, "模式": f"{mode}({side})", "標的": f"{tk}({'ETF' if cid.startswith('00') else '個股'})", "評分": f"{sc}分", "股數": sh, "進價": round(p1, 2), "出價": round(p2, 2), "淨損益": int(round(pnl)), "週餘額": int(round(cap + day_pnl))})
        cap += day_pnl
    return pd.DataFrame(logs)

def run_backtest_single(sym, d_str, side, strat, lots, us_usd, disc, m_fee, min_sc, min_adx, be_pct, tp_pct, atr_tr, d_filt, g_hr, max_t):
    is_l, is_pb = ("做多" in side), ("回踩" in strat); stag = "🟡做多" if is_l else "⚪賣空"; tdt = datetime.strptime(d_str, "%Y-%m-%d")
    df_all, mkt, tk = fetch_history_raw(sym, "5m", (tdt - timedelta(days=7)).strftime("%Y-%m-%d"), (tdt + timedelta(days=3)).strftime("%Y-%m-%d"))
    mlbl = "🇹🇼台" if mkt == "TW" else "🇺🇸美"
    if df_all.empty: return {"代號": tk, "市場": mlbl, "方向": stag, "級數": "-", "交易次數": 0, "淨損益金額": 0, "報酬(%)": 0.0, "出場原因": "❌無資料", "進出明細": "-"}
    df_all = compute_indicators(df_all, mkt, "5m")
    if mkt == "TW": prv, day = df_all[df_all["date"] < d_str], df_all[df_all["date"].str.startswith(d_str)].reset_index(drop=True)
    else: st_t, ed_t = tdt + timedelta(hours=20), tdt + timedelta(days=1, hours=6); prv, day = df_all[df_all["dt"] < st_t], df_all[(df_all["dt"] >= st_t) & (df_all["dt"] <= ed_t)].reset_index(drop=True)
    if len(day) < 6: return {"代號": tk, "市場": mlbl, "方向": stag, "級數": "-", "交易次數": 0, "淨損益金額": 0, "報酬(%)": 0.0, "出場原因": "💤休市", "進出明細": "-"}
    if d_filt and len(prv) >= 20:
        dc, dma = float(prv["close"].iloc[-1]), float(prv["close"].tail(250).mean())
        if (is_l and dc < dma*0.992) or (not is_l and dc > dma*1.008): return {"代號": tk, "市場": mlbl, "方向": stag, "級數": "-", "交易次數": 0, "淨損益金額": 0, "報酬(%)": 0.0, "出場原因": "🛡️日線逆勢擋下", "進出明細": "-"}
    dop = float(day.iloc[0]["open"]); lt = max(1, int(lots)) if mkt == "TW" else max(1, int(us_usd // dop)); sh = lt * 1000 if mkt == "TW" else lt
    tp = (day["high"] + day["low"] + day["close"]) / 3.0
    day["ivwap"] = ((tp * day["volume"]).cumsum() / day["volume"].cumsum().replace(0, np.nan)).ffill(); day["vma3"] = day["volume"].rolling(3).mean().shift(1)
    oh, ol = float(day.iloc[:3]["high"].max()), float(day.iloc[:3]["low"].min())
    inp, ep, et, einf, sp, extp, bea, trds = False, 0.0, "", "", 0.0, 0.0, False, []
    for i in range(3, len(day)):
        r = day.iloc[i]; ts, p, op, hp, lp, v = r["date"][-5:], float(r["close"]), float(r["open"]), float(r["high"]), float(r["low"]), float(r["volume"])
        vm3 = float(r["vma3"]) if pd.notna(r["vma3"]) else v; vwap, atr = float(r["ivwap"]), (float(r["ATR14"]) if pd.notna(r["ATR14"]) and r["ATR14"] > 0 else p*0.01)
        in_w = (("09:15" <= ts <= "11:30") if g_hr else ("09:15" <= ts <= "13:15")) if mkt == "TW" else ((3 <= i <= 26) if g_hr else (3 <= i < len(day)-3))
        eod = (i >= len(day)-2) or (mkt == "TW" and ts >= "13:25")
        if not inp and in_w and len(trds) < max_t:
            if is_l and r["ST_DIR"] == 1 and r["EMA20"] >= r["EMA50"] and p > vwap and p > op and int(r["LONG_SCORE"]) >= min_sc and r["ADX"] >= min_adx:
                if (lp <= max(vwap, r["EMA20"])*1.003 and p > max(vwap, r["EMA20"])) if is_pb else (p > oh and v >= vm3*1.3):
                    inp, ep, et, einf, extp, bea, sp = True, p, ts, f"{int(r['BUY_LVL'])}級({int(r['LONG_SCORE'])})", p, False, round(max(min(vwap, r["EMA20"])*0.994, p - atr*1.5, p*0.986), 2)
            elif not is_l and r["ST_DIR"] == -1 and r["EMA20"] <= r["EMA50"] and p < vwap and p < op and int(r["SHORT_SCORE"]) >= min_sc and r["ADX"] >= min_adx:
                if (hp >= min(vwap, r["EMA20"])*0.997 and p < min(vwap, r["EMA20"])) if is_pb else (p < ol and v >= vm3*1.3):
                    inp, ep, et, einf, extp, bea, sp = True, p, ts, f"{int(r['SELL_LVL'])}級({int(r['SHORT_SCORE'])})", p, False, round(min(max(vwap, r["EMA20"])*1.006, p + atr*1.5, p*1.014), 2)
        elif inp:
            exp, exr = None, ""
            if is_l:
                tgt = round(ep * (1 + tp_pct/100.0), 2)
                if lp <= sp: exp, exr = sp, ("🛡️鎖利保本" if bea else "🛑停損")
                elif hp >= tgt: exp, exr = tgt, f"🎯停利+{tp_pct}%"
                elif eod: exp, exr = p, "⏰尾盤平倉"
                else:
                    extp = max(extp, hp); g = (extp - ep)/ep*100
                    if not bea and g >= be_pct: bea, sp = True, max(sp, round(ep*1.0035, 2))
                    if atr_tr and g >= 1.5: sp = max(sp, round(extp - atr, 2))
            else:
                tgt = round(ep * (1 - tp_pct/100.0), 2)
                if hp >= sp: exp, exr = sp, ("🛡️空單保本" if bea else "🛑空單停損")
                elif lp <= tgt: exp, exr = tgt, f"🎯空停利+{tp_pct}%"
                elif eod: exp, exr = p, "⏰尾盤回補"
                else:
                    extp = min(extp, lp); g = (ep - extp)/ep*100
                    if not bea and g >= be_pct: bea, sp = True, min(sp, round(ep*0.9965, 2))
                    if atr_tr and g >= 1.5: sp = min(sp, round(extp + atr, 2))
            if exp is not None:
                if mkt == "TW":
                    ba, sa = (ep if is_l else exp)*sh, (exp if is_l else ep)*sh
                    pnl = (sa - ba) - max(math.floor(ba*0.001425*disc), m_fee) - max(math.floor(sa*0.001425*disc), m_fee) - math.floor(sa*0.0015); cost = ep*sh
                else: pnl = ((exp - ep) if is_l else (ep - exp))*sh*32.5; cost = ep*sh*32.5
                trds.append({"in": f"{et}@{round(ep,2)}", "out": f"{ts}@{round(exp,2)}", "r": exr, "pnl": int(round(pnl)), "pct": round(pnl/cost*100, 2)}); inp = False
    return {"代號": tk, "市場": mlbl, "方向": stag, "級數": einf if trds else "-", "交易次數": len(trds), "淨損益金額": int(round(sum(t["pnl"] for t in trds))), "報酬(%)": round(sum(t["pct"] for t in trds), 2), "出場原因": trds[-1]["r"] if trds else f"⚪未觸發(<{min_sc})", "進出明細": " ｜ ".join([f"{t['in']}->{t['out']}" for t in trds]) if trds else "-"}
