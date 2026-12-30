import pandas as pd
import numpy as np
import math
import random
from quant_data import fetch_popco_v2_model, resolve_free_query, _load_tw_market_directory

SL_PCT = 0.03  # 嚴格虧損 3% 停損
TP_PCT = 0.05  # 嚴格盈利 5% 停利


def _prepare_v2_backtest_df(symbol, interval="1d", start_d=None, end_d=None):
    """對接 POPCO V2 核心引擎，轉換為回測標準欄位"""
    label, tk = resolve_free_query(symbol)
    mkt = "TW" if (tk.endswith(".TW") or tk.endswith(".TWO")) else "US"
    df, _ = fetch_popco_v2_model(tk, period="1y", interval=interval)
    if df is None or len(df) < 20:
        return pd.DataFrame(), mkt, tk, label

    bt = df.copy()
    bt["dt"] = bt.index
    bt["date"] = bt["Bar_Label"]
    bt["open"] = bt["Open"].astype(float)
    bt["high"] = bt["High"].astype(float)
    bt["low"] = bt["Low"].astype(float)
    bt["close"] = bt["Close"].astype(float)
    bt["volume"] = bt["Volume"].astype(float)

    tr = pd.concat([
        bt["high"] - bt["low"],
        (bt["high"] - bt["close"].shift(1)).abs(),
        (bt["low"] - bt["close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    bt["ATR14"] = tr.rolling(14, min_periods=1).mean()
    bt["EMA20"] = bt["close"].ewm(span=20, adjust=False).mean()
    bt["VWAP"] = (bt["close"] * bt["volume"]).cumsum() / bt["volume"].cumsum().replace(0, np.nan)
    bt["VWAP"] = bt["VWAP"].fillna(bt["close"])

    bt["K_SHORT"] = bt["close"].ewm(span=8, adjust=False).mean()
    bt["K_LONG"] = bt["Kernel_MA"]
    bt["K_TREND_UP"] = bt["Kernel_Bull"]
    bt["ST_DIR"] = bt["ST10_Trend"]

    # 將 POPCO V2 菱形等級 (-5 ~ +5) 轉換為百分制多空分數
    dlvl = bt["Diamond_Lvl"].fillna(0)
    bt["LONG_SCORE"] = np.where(dlvl > 0, 50 + dlvl * 9, 30)
    bt["SHORT_SCORE"] = np.where(dlvl < 0, 50 + dlvl.abs() * 9, 30)

    if start_d:
        bt = bt[bt["dt"].strftime("%Y-%m-%d") >= str(start_d)]
    if end_d:
        bt = bt[bt["dt"].strftime("%Y-%m-%d") <= str(end_d)]

    return bt.reset_index(drop=True), mkt, tk, label


def run_single_stock_backtest(df, market="TW", init_cap=100000, min_sc=58, side_mode="雙向", rr=1.67, disc=0.28, use_be=True, filter_chop=True, max_wk_loss=10000, news_bias=0):
    trades, cum_pnl, pos = [], 0.0, None
    fee_r = 0.001425 * disc if market == "TW" else 0.0005
    tax_r = 0.0015 if market == "TW" else 0.0
    is_intra = len(df) > 0 and (":" in str(df["date"].iloc[0]))
    cur_wk, wk_pnl = None, 0.0

    for i in range(20, len(df)):
        r = df.iloc[i]
        c, h, l = float(r["close"]), float(r["high"]), float(r["low"])
        atr = float(r["ATR14"] if pd.notna(r["ATR14"]) else c * 0.015)
        wk = f"{r['dt'].isocalendar()[0]}-W{r['dt'].isocalendar()[1]:02d}"
        if wk != cur_wk:
            cur_wk, wk_pnl = wk, 0.0

        l_sc = int(r["LONG_SCORE"]) + (news_bias if news_bias > 0 else 0)
        s_sc = int(r["SHORT_SCORE"]) + (abs(news_bias) if news_bias < 0 else 0)

        if pos is not None:
            exit_p, reason = None, ""
            if pos["side"] == "做多":
                if use_be and not pos["be"] and h >= pos["entry"] * 1.025:
                    pos["stop"], pos["be"] = round(pos["entry"] * (1 + fee_r * 2 + tax_r), 2), True
                if l <= pos["stop"]:
                    exit_p, reason = pos["stop"], ("保本出場" if pos["be"] else "觸及-3%停損")
                elif h >= pos["target"]:
                    exit_p, reason = pos["target"], "達標+5%停利"
                elif not r["K_TREND_UP"] and s_sc >= 65:
                    exit_p, reason = c, "趨勢轉空平倉"
            else:
                if use_be and not pos["be"] and l <= pos["entry"] * 0.975:
                    pos["stop"], pos["be"] = round(pos["entry"] * (1 - fee_r * 2 - tax_r), 2), True
                if h >= pos["stop"]:
                    exit_p, reason = pos["stop"], ("保本出場" if pos["be"] else "觸及-3%停損")
                elif l <= pos["target"]:
                    exit_p, reason = pos["target"], "達標+5%停利"
                elif r["K_TREND_UP"] and l_sc >= 65:
                    exit_p, reason = c, "趨勢轉多平倉"

            if exit_p is not None or i == len(df) - 1:
                if exit_p is None:
                    exit_p, reason = c, "期末平倉"
                sh = pos["shares"]
                ba = (pos["entry"] if pos["side"] == "做多" else exit_p) * sh
                sa = (exit_p if pos["side"] == "做多" else pos["entry"]) * sh
                pnl = (sa - ba) - (ba + sa) * fee_r - sa * tax_r
                cum_pnl += pnl
                wk_pnl += pnl
                trades.append({
                    "週次": wk, "進場時間": pos["time"], "出場時間": r["date"],
                    "方向": pos["side"], "單位": "1張" if market == "TW" else f"{sh}股",
                    "進場價": round(pos["entry"], 2), "出場價": round(exit_p, 2),
                    "原因": reason, "淨損益": int(round(pnl)),
                    "當週累計": int(round(wk_pnl)), "總累計損益": int(round(cum_pnl))
                })
                pos = None
        else:
            if wk_pnl <= -abs(max_wk_loss):
                continue
            if is_intra and market == "TW":
                hm = str(r["date"]).split(" ")[-1]
                if hm < "09:15" or hm > "12:30":
                    continue
            if filter_chop and abs(float(r["K_SHORT"]) - float(r["K_LONG"])) < atr * 0.2:
                continue

            can_l = ("賣空" not in side_mode) and l_sc >= min_sc and (r["K_TREND_UP"] or r["ST_DIR"] == 1) and c >= r["VWAP"] and c > r["EMA20"]
            can_s = ("做多" not in side_mode) and s_sc >= min_sc and ((not r["K_TREND_UP"]) or r["ST_DIR"] == -1) and c <= r["VWAP"] and c < r["EMA20"]
            if can_l and can_s:
                can_l = l_sc >= s_sc
                can_s = not can_l
            if can_l or can_s:
                sh = 1000 if market == "TW" else max(1, int((init_cap * 0.95) // c))
                sd = "做多" if can_l else "賣空"
                stp = round(c * (1 - SL_PCT), 2) if sd == "做多" else round(c * (1 + SL_PCT), 2)
                tgt = round(c * (1 + TP_PCT), 2) if sd == "做多" else round(c * (1 - TP_PCT), 2)
                pos = {"side": sd, "entry": c, "stop": stp, "target": tgt, "shares": sh, "time": r["date"], "be": False}

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        return tdf, {"總損益": 0, "週風控": f"單週限損 {max_wk_loss:,}", "勝率": "0.0%", "筆數": 0, "多空比": "0多/0空"}
    wins = tdf[tdf["淨損益"] >= 0]["淨損益"]
    tot = int(tdf["淨損益"].sum())
    return tdf, {
        "總損益": tot,
        "週風控": f"單週限損 {max_wk_loss:,}",
        "勝率": f"{(len(wins)/len(tdf)*100):.1f}%",
        "筆數": len(tdf),
        "多空比": f"{len(tdf[tdf['方向']=='做多'])}多/{len(tdf[tdf['方向']=='賣空'])}空"
    }


def _calc_day_exit_price(side, p1, bar_row):
    h, l, c = float(bar_row["high"]), float(bar_row["low"]), float(bar_row["close"])
    if side == "做多":
        sl_p = round(p1 * (1 - SL_PCT), 2)
        tp_p = round(p1 * (1 + TP_PCT), 2)
        if l <= sl_p:
            return sl_p, "觸及-3%停損"
        if h >= tp_p:
            return tp_p, "達標+5%停利"
        return c, "收盤平倉"
    else:
        sl_p = round(p1 * (1 + SL_PCT), 2)
        tp_p = round(p1 * (1 - TP_PCT), 2)
        if h >= sl_p:
            return sl_p, "觸及-3%停損"
        if l <= tp_p:
            return tp_p, "達標+5%停利"
        return c, "收盤平倉"


def run_weekly_single_reset_backtest(symbol, start_d, end_d, mode="當沖", wk_cap=100000, disc=0.28, m_fee=20, min_sc=58, max_wk_loss=10000, news_bias=0):
    df, mkt, tk, lbl = _prepare_v2_backtest_df(symbol, "1d", start_d, end_d)
    if len(df) < 15 or mkt != "TW":
        return pd.DataFrame()
    df["d_str"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["wk"] = df["dt"].apply(lambda x: f"{x.isocalendar()[0]}-W{x.isocalendar()[1]:02d}")
    is_dt = ("當沖" in mode)
    cid = tk.replace(".TW", "").replace(".TWO", "")
    tax_r = 0.001 if cid.startswith("00") else (0.0015 if is_dt else 0.003)
    logs, cur_wk, cap, wk_pnl = [], None, float(wk_cap), 0.0

    for i in range(1, len(df) - 1):
        r, pr, nr = df.iloc[i], df.iloc[i - 1], df.iloc[i + 1]
        if r["wk"] != cur_wk:
            cur_wk, cap, wk_pnl = r["wk"], float(wk_cap), 0.0
        if is_dt and wk_pnl <= -abs(max_wk_loss):
            continue
        # 漲停/跌停鎖死一字線過濾：開盤即漲停或跌停無法成交則跳過
        if float(r["high"]) == float(r["low"]):
            continue

        l_sc = int(pr["LONG_SCORE"]) + (news_bias if news_bias > 0 else 0)
        s_sc = int(pr["SHORT_SCORE"]) + (abs(news_bias) if news_bias < 0 else 0)
        lok = l_sc >= min_sc and (pr["K_TREND_UP"] or pr["ST_DIR"] == 1) and pr["close"] > pr["EMA20"]
        sok = s_sc >= min_sc and ((not pr["K_TREND_UP"]) or pr["ST_DIR"] == -1) and pr["close"] < pr["EMA20"]
        side = "做多" if (lok and l_sc >= s_sc) else ("賣空" if sok else None)
        if not side:
            continue

        p1 = float(r["open"] if is_dt else r["close"])
        exit_bar = r if is_dt else nr
        p2, exit_note = _calc_day_exit_price(side, p1, exit_bar)
        sd = r["d_str"] if is_dt else nr["d_str"]

        if is_dt:
            sh, unit_lbl = 1000, "1張"
        else:
            if cap < 5000:
                continue
            lots = int(cap // (p1 * 1000))
            sh, unit_lbl = (lots * 1000, f"{lots}張") if lots >= 1 else (int(cap // p1), f"{int(cap // p1)}股")
            if sh <= 0:
                continue

        ba, sa = (p1 if side == "做多" else p2) * sh, (p2 if side == "做多" else p1) * sh
        pnl = (sa - ba) - max(math.floor(ba * 0.001425 * disc), m_fee) - max(math.floor(sa * 0.001425 * disc), m_fee) - math.floor(sa * tax_r)
        cap += pnl
        wk_pnl += pnl
        logs.append({
            "週次": r["wk"], "進場日": r["d_str"], "出場日": sd,
            "模式": f"{mode}({side})", "標的": lbl, "數量": unit_lbl,
            "進價": round(p1, 2), "出價": round(p2, 2), "出場原因": exit_note,
            "淨損益": int(round(pnl)), "當週損益": int(round(wk_pnl))
        })
    return pd.DataFrame(logs)


def run_weekly_ai_auto_backtest(start_d, end_d, mode="當沖", wk_cap=100000, disc=0.28, m_fee=20, min_sc=58, max_wk_loss=10000, news_bias=0):
    is_dt = ("當沖" in mode)
    directory = _load_tw_market_directory()
    extra_pool = [
        "0050.TW", "0056.TW", "00878.TW", "00919.TW", "00929.TW",
        "2330.TW", "2317.TW", "2382.TW", "3231.TW", "2376.TW", "3017.TW",
        "3324.TW", "2603.TW", "2609.TW", "2303.TW", "2454.TW", "3037.TW",
        "3189.TW", "8046.TW", "3711.TW", "2881.TW", "2882.TW", "2891.TW"
    ]
    dir_syms = list(directory.values())[:60] if directory else []
    merged_pool = list(dict.fromkeys(extra_pool + dir_syms))
    syms = random.sample(merged_pool, min(25, len(merged_pool)))

    data_map, label_map = {}, {}
    for s in syms:
        df, mkt, tk, lbl = _prepare_v2_backtest_df(s, "1d", start_d, end_d)
        if len(df) >= 15 and mkt == "TW":
            df["d_str"] = df["dt"].dt.strftime("%Y-%m-%d")
            df["wk"] = df["dt"].apply(lambda x: f"{x.isocalendar()[0]}-W{x.isocalendar()[1]:02d}")
            data_map[tk] = df.set_index("d_str")
            label_map[tk] = lbl

    all_dates = sorted(list(set(d for df in data_map.values() for d in df.index)))
    logs, cur_wk, cap, wk_pnl = [], None, float(wk_cap), 0.0
    for i in range(1, len(all_dates) - 1):
        today, tmr = all_dates[i], all_dates[i + 1]
        wk = next(df.loc[today, "wk"] for df in data_map.values() if today in df.index)
        if wk != cur_wk:
            cur_wk, cap, wk_pnl = wk, float(wk_cap), 0.0
        if is_dt and wk_pnl <= -abs(max_wk_loss):
            continue

        cands = []
        for tk, df in data_map.items():
            if today in df.index and (is_dt or tmr in df.index):
                pos_idx = df.index.get_loc(today)
                if pos_idx < 1:
                    continue
                r, pr = df.loc[today], df.iloc[pos_idx - 1]
                if float(r["high"]) == float(r["low"]):
                    continue
                if not is_dt and pr["close"] * 1000 > cap:
                    continue
                l_sc = int(pr["LONG_SCORE"]) + (news_bias if news_bias > 0 else 0)
                s_sc = int(pr["SHORT_SCORE"]) + (abs(news_bias) if news_bias < 0 else 0)
                if l_sc >= min_sc and (pr["K_TREND_UP"] or pr["ST_DIR"] == 1) and pr["close"] > pr["EMA20"]:
                    cands.append((tk, "做多", l_sc, r, df.loc[tmr] if tmr in df.index else r))
                elif s_sc >= min_sc and ((not pr["K_TREND_UP"]) or pr["ST_DIR"] == -1) and pr["close"] < pr["EMA20"]:
                    cands.append((tk, "賣空", s_sc, r, df.loc[tmr] if tmr in df.index else r))

        cands.sort(key=lambda x: x[2], reverse=True)
        picks = cands[:2]
        if not picks or (not is_dt and cap < 10000):
            continue
        alloc = cap / len(picks)

        for tk, side, sc, r, nr in picks:
            if is_dt and wk_pnl <= -abs(max_wk_loss):
                break
            p1 = float(r["open"] if is_dt else r["close"])
            exit_bar = r if is_dt else nr
            p2, exit_note = _calc_day_exit_price(side, p1, exit_bar)
            sd = today if is_dt else tmr

            if is_dt:
                sh, unit_lbl = 1000, "1張"
            else:
                lots = int(alloc // (p1 * 1000))
                sh, unit_lbl = (lots * 1000, f"{lots}張") if lots >= 1 else (int(alloc // p1), f"{int(alloc // p1)}股")
                if sh <= 0:
                    continue

            cid = tk.replace(".TW", "").replace(".TWO", "")
            tax_r = 0.001 if cid.startswith("00") else (0.0015 if is_dt else 0.003)
            ba, sa = (p1 if side == "做多" else p2) * sh, (p2 if side == "做多" else p1) * sh
            pnl = (sa - ba) - max(math.floor(ba * 0.001425 * disc), m_fee) - max(math.floor(sa * 0.001425 * disc), m_fee) - math.floor(sa * tax_r)
            cap += pnl
            wk_pnl += pnl
            logs.append({
                "週次": wk, "進場日": today, "出場日": sd,
                "模式": f"{mode}({side})", "標的": f"{label_map.get(tk, tk)}({'ETF' if cid.startswith('00') else '個股'})",
                "數量": unit_lbl, "進價": round(p1, 2), "出價": round(p2, 2),
                "出場原因": exit_note, "淨損益": int(round(pnl)), "當週損益": int(round(wk_pnl))
            })
    return pd.DataFrame(logs)
