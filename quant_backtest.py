import pandas as pd, numpy as np, math
from quant_data import fetch_history_raw, fetch_twse_all_liquid, format_sym_name
from quant_engine import compute_indicators

def run_single_stock_backtest(df, market="TW", init_cap=100000, min_sc=62, side_mode="雙向", rr=1.3, disc=0.28, use_be=True, filter_chop=True):
    """模型 1：高勝率深度回測（移動保本 + 盤整過濾 + 黃金時間窗 + 1.3x 停利）"""
    trades, cap, pos = [], float(init_cap), None
    fee_r = 0.001425 * disc if market == "TW" else 0.0005
    tax_r = 0.0015 if market == "TW" else 0.0
    is_intraday = len(df) > 0 and (":" in str(df["date"].iloc[0]))

    for i in range(20, len(df)):
        r = df.iloc[i]
        c, h, l = float(r["close"]), float(r["high"]), float(r["low"])
        atr = float(r["ATR14"] if pd.notna(r["ATR14"]) else r["close"]*0.015)

        if pos is not None:
            exit_p, reason = None, ""
            if pos["side"] == "做多":
                # 移動保本：獲利超過 0.9 ATR 時，停損上移至成本保本價
                if use_be and not pos["be"] and h >= pos["entry"] + pos["atr"] * 0.9:
                    pos["stop"] = round(pos["entry"] * (1 + fee_r * 2 + tax_r), 2)
                    pos["be"] = True
                if l <= pos["stop"]: exit_p, reason = pos["stop"], ("保本出場" if pos["be"] else "觸及停損")
                elif h >= pos["target"]: exit_p, reason = pos["target"], "達標停利"
                elif not r["K_TREND_UP"] and r["SHORT_SCORE"] >= 60: exit_p, reason = c, "Kalman轉空"
            else:
                if use_be and not pos["be"] and l <= pos["entry"] - pos["atr"] * 0.9:
                    pos["stop"] = round(pos["entry"] * (1 - fee_r * 2 - tax_r), 2)
                    pos["be"] = True
                if h >= pos["stop"]: exit_p, reason = pos["stop"], ("保本出場" if pos["be"] else "觸及停損")
                elif l <= pos["target"]: exit_p, reason = pos["target"], "達標停利"
                elif r["K_TREND_UP"] and r["LONG_SCORE"] >= 60: exit_p, reason = c, "Kalman轉多"

            if exit_p is not None or i == len(df) - 1:
                if exit_p is None: exit_p, reason = c, "期末平倉"
                sh = pos["shares"]
                ba = (pos["entry"] if pos["side"] == "做多" else exit_p) * sh
                sa = (exit_p if pos["side"] == "做多" else pos["entry"]) * sh
                pnl = (sa - ba) - (ba + sa) * fee_r - sa * tax_r
                cap += pnl
                trades.append({"進場時間": pos["time"], "出場時間": r["date"], "方向": pos["side"], "進場價": round(pos["entry"], 2), "出場價": round(exit_p, 2), "出場原因": reason, "淨損益": int(round(pnl)), "累計資金": int(round(cap))})
                pos = None
        else:
            # 1. 台股分K黃金時間窗過濾（避開 09:00~09:15 洗盤與 12:30 後無力盤）
            if is_intraday and market == "TW":
                hm = str(r["date"]).split(" ")[-1]
                if hm < "09:15" or hm > "12:30": continue

            # 2. 震盪盤過濾：Kalman 雙線開口需大於 0.25 ATR，且成交量大於均量
            k_spread = abs(float(r["K_SHORT"]) - float(r["K_LONG"]))
            vol_ok = float(r["vol_display"]) >= float(r["VOL_MA5"]) * 0.95
            if filter_chop and (k_spread < atr * 0.25 or not vol_ok): continue

            # 3. 順勢 + VWAP 共振過濾
            can_long = ("賣空" not in side_mode) and r["LONG_SCORE"] >= min_sc and r["K_TREND_UP"] and c > r["VWAP"] and r["FEAR_GREED"] < 78
            can_short = ("做多" not in side_mode) and r["SHORT_SCORE"] >= min_sc and (not r["K_TREND_UP"]) and c < r["VWAP"] and r["FEAR_GREED"] > 22

            if can_long or can_short:
                sd = "做多" if can_long else "賣空"
                sh = max(1, int((cap * 0.95) // c))
                sl_dist = atr * 1.5
                stp = round(c - sl_dist, 2) if sd == "做多" else round(c + sl_dist, 2)
                tgt = round(c + sl_dist * rr, 2) if sd == "做多" else round(c - sl_dist * rr, 2)
                pos = {"side": sd, "entry": c, "stop": stp, "target": tgt, "shares": sh, "time": r["date"], "atr": atr, "be": False}

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        return tdf, {"總損益": 0, "報酬率": "0.0%", "勝率": "0.0%", "筆數": 0, "盈虧比": "0.0"}
    wins = tdf[tdf["淨損益"] >= 0]["淨損益"]
    losses = tdf[tdf["淨損益"] < 0]["淨損益"].abs()
    pf = round(wins.sum() / losses.sum(), 2) if len(losses) > 0 and losses.sum() > 0 else 9.99
    tot = int(tdf["淨損益"].sum())
    return tdf, {"總損益": tot, "報酬率": f"{(tot/init_cap*100):+.1f}%", "勝率": f"{(len(wins)/len(tdf)*100):.1f}%", "筆數": len(tdf), "盈虧比": f"{pf}"}

def run_weekly_single_reset_backtest(symbol, start_d, end_d, mode="當沖", wk_cap=100000, disc=0.28, m_fee=20, min_sc=62):
    """模型 2：單一標的每週 10 萬重置（順勢 + 量能共振濾網）"""
    raw, mkt, tk = fetch_history_raw(symbol, "1d", start_d, end_d)
    if len(raw) < 15 or mkt != "TW": return pd.DataFrame()
    df = compute_indicators(raw, "TW", "1d")
    df["d_str"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["wk"] = df["dt"].apply(lambda x: f"{x.isocalendar()[0]}-W{x.isocalendar()[1]:02d}")
    is_dt = ("當沖" in mode)
    cid = tk.replace(".TW", "").replace(".TWO", "")
    tax_r = 0.001 if cid.startswith("00") else (0.0015 if is_dt else 0.003)

    logs, cur_wk, cap = [], None, float(wk_cap)
    for i in range(1, len(df) - 1):
        r, pr, nr = df.iloc[i], df.iloc[i - 1], df.iloc[i + 1]
        if r["wk"] != cur_wk: cur_wk, cap = r["wk"], float(wk_cap)
        # 加上 EMA20 順勢濾網提升勝率
        long_ok = int(pr["LONG_SCORE"]) >= min_sc and pr["K_TREND_UP"] and pr["close"] > pr["EMA20"]
        short_ok = int(pr["SHORT_SCORE"]) >= min_sc and (not pr["K_TREND_UP"]) and pr["close"] < pr["EMA20"]
        side = "做多" if long_ok else ("賣空" if short_ok else None)
        if not side or cap < 5000: continue
        p1 = float(r["open"] if is_dt else r["close"])
        p2 = float(r["close"] if is_dt else nr["open"])
        sd = r["d_str"] if is_dt else nr["d_str"]
        lots = int(cap // (p1 * 1000))
        sh = lots * 1000 if lots >= 1 else int(cap // p1)
        if sh <= 0: continue
        ba, sa = (p1 if side == "做多" else p2) * sh, (p2 if side == "做多" else p1) * sh
        pnl = (sa - ba) - max(math.floor(ba * 0.001425 * disc), m_fee) - max(math.floor(sa * 0.001425 * disc), m_fee) - math.floor(sa * tax_r)
        cap += pnl
        logs.append({"週次": r["wk"], "進場日": r["d_str"], "出場日": sd, "模式": f"{mode}({side})", "標的": format_sym_name(tk), "股數": sh, "進價": round(p1, 2), "出價": round(p2, 2), "淨損益": int(round(pnl)), "週餘額": int(round(cap))})
    return pd.DataFrame(logs)

def run_weekly_ai_auto_backtest(start_d, end_d, mode="當沖", wk_cap=100000, disc=0.28, m_fee=20, min_sc=62):
    """模型 3：全市場個股 & ETF AI 自動海選每週 10 萬資金池（加入均線多空排列濾網）"""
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
                if int(pr["LONG_SCORE"]) >= min_sc and pr["K_TREND_UP"] and pr["close"] > pr["EMA20"]:
                    cands.append((tk, "做多", int(pr["LONG_SCORE"]), r, df.loc[tmr] if tmr in df.index else r))
                elif int(pr["SHORT_SCORE"]) >= min_sc and (not pr["K_TREND_UP"]) and pr["close"] < pr["EMA20"]:
                    cands.append((tk, "賣空", int(pr["SHORT_SCORE"]), r, df.loc[tmr] if tmr in df.index else r))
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
