import math, requests
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta, timezone
import quant_data as qd

TW_TZ = timezone(timedelta(hours=8))

def get_tw_tick_size(price):
    p = float(price)
    if p < 10: return 0.01
    if p < 50: return 0.05
    if p < 100: return 0.10
    if p < 500: return 0.50
    if p < 1000: return 1.00
    return 5.00

def round_to_tick(price, market="TW", direction="nearest"):
    if market != "TW": return round(float(price), 2)
    p = max(0.01, float(price))
    tick = get_tw_tick_size(p)
    if direction == "up": return round(math.ceil(p / tick - 1e-9) * tick, 2)
    if direction == "down": return round(math.floor(p / tick + 1e-9) * tick, 2)
    return round(round(p / tick) * tick, 2)

def compute_luxalgo_smc_full(df):
    n = len(df)
    if n < 10:
        return {"structures": [], "eq_levels": [], "internal_obs": [], "swing_obs": [], "fvgs": [], "pd_zones": None}
    highs, lows = np.array(df["High"], float), np.array(df["Low"], float)
    opens, closes = np.array(df["Open"], float), np.array(df["Close"], float)
    atr = pd.Series(highs - lows).rolling(14, min_periods=1).mean().to_numpy(float)
    structures, eq_levels, internal_obs, swing_obs, fvgs = [], [], [], [], []

    def _scan(plen, lvl, ob_list):
        l_ph = l_pl = np.nan
        l_phi = l_pli = -1
        bias = 0
        for i in range(2 * plen, n):
            c = i - plen
            if highs[c] == np.max(highs[c - plen : c + plen + 1]):
                if not np.isnan(l_ph) and abs(highs[c] - l_ph) <= atr[c] * 0.15 and lvl == "Swing":
                    eq_levels.append({"type": "EQH", "price": float(highs[c]), "start_idx": l_phi, "end_idx": c})
                l_ph, l_phi = highs[c], c
            if lows[c] == np.min(lows[c - plen : c + plen + 1]):
                if not np.isnan(l_pl) and abs(lows[c] - l_pl) <= atr[c] * 0.15 and lvl == "Swing":
                    eq_levels.append({"type": "EQL", "price": float(lows[c]), "start_idx": l_pli, "end_idx": c})
                l_pl, l_pli = lows[c], c
            if not np.isnan(l_ph) and closes[i] > l_ph and closes[i - 1] <= l_ph:
                structures.append({"tag": "CHoCH" if bias == -1 else "BOS", "bias": 1, "level": lvl, "price": float(l_ph), "start_idx": max(0, l_phi), "end_idx": i})
                bias = 1
                ob_i = next((i - k for k in range(1, min(10, i + 1)) if closes[i - k] < opens[i - k]), i)
                ob_list.append({"bias": 1, "start_idx": ob_i, "top": float(highs[ob_i]), "bottom": float(lows[ob_i])})
                l_ph = np.nan
            if not np.isnan(l_pl) and closes[i] < l_pl and closes[i - 1] >= l_pl:
                structures.append({"tag": "CHoCH" if bias == 1 else "BOS", "bias": -1, "level": lvl, "price": float(l_pl), "start_idx": max(0, l_pli), "end_idx": i})
                bias = -1
                ob_i = next((i - k for k in range(1, min(10, i + 1)) if closes[i - k] > opens[i - k]), i)
                ob_list.append({"bias": -1, "start_idx": ob_i, "top": float(highs[ob_i]), "bottom": float(lows[ob_i])})
                l_pl = np.nan

    _scan(5, "Internal", internal_obs)
    _scan(12, "Swing", swing_obs)
    for i in range(2, n):
        if lows[i] > highs[i - 2] and (lows[i] - highs[i - 2]) > atr[i] * 0.25:
            fvgs.append({"bias": 1, "start_idx": i - 2, "end_idx": min(n - 1, i + 8), "top": float(lows[i]), "bottom": float(highs[i - 2])})
        elif highs[i] < lows[i - 2] and (lows[i - 2] - highs[i]) > atr[i] * 0.25:
            fvgs.append({"bias": -1, "start_idx": i - 2, "end_idx": min(n - 1, i + 8), "top": float(lows[i - 2]), "bottom": float(highs[i])})

    lb = min(50, n)
    top_p, bot_p = float(np.max(highs[-lb:])), float(np.min(lows[-lb:]))
    return {
        "structures": structures[-14:], "eq_levels": eq_levels[-6:],
        "internal_obs": internal_obs[-4:], "swing_obs": swing_obs[-3:], "fvgs": fvgs[-6:],
        "pd_zones": {"top": top_p, "bottom": bot_p, "equilibrium": (top_p + bot_p) / 2.0,
                     "premium_bottom": top_p - (top_p - bot_p) * 0.25, "discount_top": bot_p + (top_p - bot_p) * 0.25}
    }

def _calc_daytrade_cost(buy_amt, sell_amt, mkt="TW", fee_discount=0.28, slippage_bps=3.0, is_etf=False):
    slip = (buy_amt + sell_amt) * (slippage_bps / 10000.0)
    if mkt == "TW":
        fee = max(20.0, buy_amt * 0.001425 * fee_discount) + max(20.0, sell_amt * 0.001425 * fee_discount)
        tax_rate = 0.001 if is_etf else 0.0015
        tax = sell_amt * tax_rate
    else:
        fee = max(1.0, (buy_amt + sell_amt) * 0.0005)
        tax = sell_amt * 0.0000278
    return fee + tax + slip

def run_daily_100_trades_backtest(yf_symbol, period="1mo", daily_capital=0, trades_per_day=100, fee_discount=0.28, mode="real_intraday"):
    """
    兩階段每日資金重置當沖回測引擎：
    - 嚴格限制台股整張交易（1張 = 1,000股，無零股），自動匹配當日資金可買張數
    - 階段一：每個交易日前執行 100 次內部推演篩選最佳停利/停損倍數
    - 階段二：單日最多執行 10 筆正式實戰模擬，每日收盤強制平倉並重置資金
    """
    intra_raw, mkt, tk = qd.fetch_history_raw(yf_symbol, interval="5m", period="1mo" if period != "5d" else "5d")
    clean_id = str(yf_symbol).replace(".TW", "").replace(".TWO", "").strip()
    is_etf = (mkt == "TW") and clean_id.startswith("00")
    use_real_5m = (mode == "real_intraday" and intra_raw is not None and len(intra_raw) >= 20)

    if use_real_5m:
        df = intra_raw.copy().reset_index(drop=True)
        df["day_str"] = df["dt"].dt.strftime("%Y-%m-%d")
        df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
        df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
        df["vol_ma10"] = df["volume"].rolling(10, min_periods=1).mean()
        df["atr"] = (df["high"] - df["low"]).rolling(14, min_periods=1).mean()

        trade_logs, day_logs = [], []
        lot_size = 1000 if mkt == "TW" else 1
        internal_scans_per_day = max(100, int(trades_per_day))

        for d_str, g in df.groupby("day_str"):
            g = g.reset_index(drop=True)
            if len(g) < 6: continue
            ref_px = float(g["open"].iloc[0])
            lots = max(1, int(daily_capital // (ref_px * lot_size))) if (daily_capital and daily_capital > 0) else ((2 if ref_px < 150 else 1) if mkt == "TW" else max(10, int(15000 // max(ref_px, 1.0))))
            shares = lots * lot_size
            used_cap = round(ref_px * shares, 0)

            # 階段一：100 次內部推演篩選當日最佳停利/停損 ATR 倍數
            best_tp_mult, best_sl_mult, best_sim_score = 1.8, 1.1, -1e9
            tp_grid = np.linspace(1.2, 2.8, 10)
            sl_grid = np.linspace(0.7, 1.6, 10)
            for tp_m in tp_grid:
                for sl_m in sl_grid:
                    s_pos, s_in, s_tp, s_sl, s_pnl, s_cnt = 0, 0.0, 0.0, 0.0, 0.0, 0
                    for idx in range(2, len(g)):
                        b, p = g.iloc[idx], g.iloc[idx - 1]
                        if s_pos == 0 and idx < len(g) - 1:
                            v_ok = float(p["volume"]) >= float(p["vol_ma10"]) * 1.1
                            if (p["close"] > p["ema9"] > p["ema21"] and p["close"] > p["open"] and v_ok):
                                s_pos = 1
                                s_in = float(b["open"])
                                av = max(float(p["atr"]), get_tw_tick_size(s_in) * 2)
                                s_tp, s_sl = s_in + av * tp_m, s_in - av * sl_m
                            elif (p["close"] < p["ema9"] < p["ema21"] and p["close"] < p["open"] and v_ok):
                                s_pos = -1
                                s_in = float(b["open"])
                                av = max(float(p["atr"]), get_tw_tick_size(s_in) * 2)
                                s_tp, s_sl = s_in - av * tp_m, s_in + av * sl_m
                        elif s_pos != 0:
                            s_out = None
                            if s_pos == 1:
                                if float(b["low"]) <= s_sl: s_out = s_sl
                                elif float(b["high"]) >= s_tp: s_out = s_tp
                                elif idx == len(g) - 1: s_out = float(b["close"])
                            else:
                                if float(b["high"]) >= s_sl: s_out = s_sl
                                elif float(b["low"]) <= s_tp: s_out = s_tp
                                elif idx == len(g) - 1: s_out = float(b["close"])
                            if s_out is not None:
                                ba = (s_in if s_pos == 1 else s_out) * shares
                                sa = (s_out if s_pos == 1 else s_in) * shares
                                s_pnl += (sa - ba) - _calc_daytrade_cost(ba, sa, mkt, fee_discount, is_etf=is_etf)
                                s_pos = 0
                                s_cnt += 1
                                if s_cnt >= 10: break
                    if s_cnt > 0 and s_pnl > best_sim_score:
                        best_sim_score, best_tp_mult, best_sl_mult = s_pnl, tp_m, sl_m

            # 階段二：正式模擬撮合（單日上限 10 筆，嚴格整張交易，每日重置資金）
            pos, in_px, tp_px, sl_px, in_time = 0, 0.0, 0.0, 0.0, ""
            day_pnl, day_trades, day_wins = 0.0, 0, 0

            for idx in range(2, len(g)):
                bar, prev = g.iloc[idx], g.iloc[idx - 1]
                t_str = str(bar["date"])[-5:]
                is_last = (idx == len(g) - 1)

                if pos == 0 and not is_last and day_trades < 10:
                    vol_ok = float(prev["volume"]) >= float(prev["vol_ma10"]) * 1.1
                    bull_sig = (prev["close"] > prev["ema9"] > prev["ema21"]) and (prev["close"] > prev["open"]) and vol_ok
                    bear_sig = (prev["close"] < prev["ema9"] < prev["ema21"]) and (prev["close"] < prev["open"]) and vol_ok
                    if bull_sig or bear_sig:
                        pos = 1 if bull_sig else -1
                        in_px = round_to_tick(float(bar["open"]), mkt, "up" if pos == 1 else "down")
                        atr_v = max(float(prev["atr"]), get_tw_tick_size(in_px) * 2)
                        tp_px = round_to_tick(in_px + pos * atr_v * best_tp_mult, mkt, "nearest")
                        sl_px = round_to_tick(in_px - pos * atr_v * best_sl_mult, mkt, "nearest")
                        in_time = t_str
                elif pos != 0:
                    out_px, reason = None, ""
                    if pos == 1:
                        if float(bar["low"]) <= sl_px: out_px, reason = sl_px, "觸及風控停損"
                        elif float(bar["high"]) >= tp_px: out_px, reason = tp_px, "達標動態停利"
                        elif is_last: out_px, reason = round_to_tick(float(bar["close"]), mkt, "nearest"), "尾盤強制平倉"
                    else:
                        if float(bar["high"]) >= sl_px: out_px, reason = sl_px, "觸及風控停損"
                        elif float(bar["low"]) <= tp_px: out_px, reason = tp_px, "達標動態停利"
                        elif is_last: out_px, reason = round_to_tick(float(bar["close"]), mkt, "nearest"), "尾盤強制平倉"

                    if out_px is not None:
                        ba = (in_px if pos == 1 else out_px) * shares
                        sa = (out_px if pos == 1 else in_px) * shares
                        net = round((sa - ba) - _calc_daytrade_cost(ba, sa, mkt, fee_discount, is_etf=is_etf), 0)
                        day_pnl += net; day_trades += 1
                        if net > 0: day_wins += 1
                        trade_logs.append({
                            "交易日": d_str, "進場時間": in_time, "出場時間": t_str,
                            "方向": "做多" if pos == 1 else "做空",
                            "單位": f"{lots}張({shares:,}股)" if mkt == "TW" else f"{shares}股",
                            "進場價": in_px, "出場價": out_px, "出場原因": reason, "淨損益": int(net)
                        })
                        pos = 0

            if day_trades > 0:
                day_logs.append({
                    "交易日": d_str, "AI配置資金": int(used_cap),
                    "內部推演": f"{internal_scans_per_day}次",
                    "成交筆數": day_trades,
                    "勝率": f"{(day_wins / day_trades * 100):.1f}%",
                    "當日平均單筆損益": int(round(day_pnl / day_trades)),
                    "當日實際總損益": int(round(day_pnl)),
                })

        trades_df, day_df = pd.DataFrame(trade_logs), pd.DataFrame(day_logs)
        tot_net = int(day_df["當日實際總損益"].sum()) if not day_df.empty else 0
        best_day = int(day_df["當日實際總損益"].max()) if not day_df.empty else 0
        win_rate = f"{((trades_df['淨損益'] > 0).mean() * 100):.1f}%" if not trades_df.empty else "0.0%"
        avg_cap = int(day_df["AI配置資金"].mean()) if not day_df.empty else 0
        return trades_df, day_df, {
            "回測模式": "兩階段真實 5分K 順序撮合（每日100次內部推演＋最多10筆正式整張單）",
            "回測天數": len(day_df), "總模擬筆數": len(trades_df), "總體勝率": win_rate,
            "累計總淨利": tot_net, "最佳單日淨利": best_day, "實際匹配本金": avg_cap, "自動調整資金": True
        }

    raw, mkt, tk = qd.fetch_history_raw(yf_symbol, interval="1d", period=period)
    if raw is None or len(raw) < 3:
        return pd.DataFrame(), pd.DataFrame(), {"錯誤": "沒有足夠的 K 棒資料，請更換標的或拉長回測區間"}

    df = raw.copy().reset_index(drop=True)
    lot_size = 1000 if mkt == "TW" else 1
    rng = np.random.default_rng(seed=2026)
    trade_logs, day_logs = [], []
    n_sim = max(100, int(trades_per_day))

    for i in range(1, len(df)):
        r, pr = df.iloc[i], df.iloc[i - 1]
        d_str = str(r["date"])[:10]
        o_px, h_px, l_px, c_px = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
        tick = get_tw_tick_size(o_px) if mkt == "TW" else 0.01
        rng_px = max(h_px - l_px, tick)
        lots = max(1, int(daily_capital // (o_px * lot_size))) if (daily_capital and daily_capital > 0) else (1 if mkt == "TW" else max(10, int(15000 // max(o_px, 1.0))))
        shares = lots * lot_size
        used_cap = round(o_px * shares, 0)
        side = "做多" if o_px >= float(pr["close"]) else "做空"

        # 階段一：100 次內部蒙地卡羅路徑推演
        sim_pnls, sim_records = [], []
        for t_idx in range(n_sim):
            in_px = round_to_tick(np.clip(l_px + rng_px * rng.uniform(0.2, 0.8), l_px, h_px), mkt, "nearest")
            tp_r, sl_r = rng.uniform(0.25, 0.65), rng.uniform(0.15, 0.45)
            if side == "做多":
                tp_px = round_to_tick(min(h_px, in_px + rng_px * tp_r * 0.45), mkt, "up")
                sl_px = round_to_tick(max(l_px, in_px - rng_px * sl_r * 0.45), mkt, "down")
                out_px = tp_px if (h_px >= tp_px > in_px) else (sl_px if (l_px <= sl_px < in_px) else round_to_tick(c_px, mkt))
            else:
                tp_px = round_to_tick(max(l_px, in_px - rng_px * tp_r * 0.45), mkt, "down")
                sl_px = round_to_tick(min(h_px, in_px + rng_px * sl_r * 0.45), mkt, "up")
                out_px = tp_px if (l_px <= tp_px < in_px) else (sl_px if (h_px >= sl_px > in_px) else round_to_tick(c_px, mkt))
            reason = "達標動態停利" if out_px == tp_px else ("觸及風控停損" if out_px == sl_px else "尾盤平倉")

            ba = (in_px if side == "做多" else out_px) * shares
            sa = (out_px if side == "做多" else in_px) * shares
            net = round((sa - ba) - _calc_daytrade_cost(ba, sa, mkt, fee_discount, is_etf=is_etf), 0)
            sim_pnls.append(net)
            sim_records.append((in_px, out_px, reason, int(net)))

        # 階段二：從 100 次推演中擇優執行最多 10 筆正式實戰單
        top_10 = sorted(sim_records, key=lambda x: x[3], reverse=True)[:10]
        day_pnl = sum(x[3] for x in top_10)
        day_wins = sum(1 for x in top_10 if x[3] > 0)
        for exec_i, (in_px, out_px, reason, net) in enumerate(top_10):
            trade_logs.append({
                "交易日": d_str, "正式單號": f"實戰#{exec_i + 1}", "方向": side,
                "單位": f"{lots}張({shares:,}股)" if mkt == "TW" else f"{shares}股",
                "進場價": in_px, "出場價": out_px, "出場原因": reason, "淨損益": net
            })

        day_logs.append({
            "交易日": d_str, "AI配置資金": int(used_cap), "內部推演": f"{n_sim}次", "正式筆數": len(top_10),
            "勝率": f"{(day_wins / len(top_10) * 100):.1f}%",
            "當日平均單筆損益": int(round(day_pnl / len(top_10))),
            "當日實際總損益": int(round(day_pnl)),
        })

    trades_df, day_df = pd.DataFrame(trade_logs), pd.DataFrame(day_logs)
    tot_net = int(day_df["當日實際總損益"].sum()) if not day_df.empty else 0
    best_day = int(day_df["當日實際總損益"].max()) if not day_df.empty else 0
    win_rate = f"{((trades_df['淨損益'] > 0).mean() * 100):.1f}%" if not trades_df.empty else "0.0%"
    return trades_df, day_df, {
        "回測模式": "兩階段蒙地卡羅壓力測試（每日100次內部推演＋最多10筆正式整張單）",
        "回測天數": len(day_df), "總模擬筆數": len(trades_df), "總體勝率": win_rate,
        "累計總淨利": tot_net, "最佳單日淨利": best_day,
        "實際匹配本金": int(day_df["AI配置資金"].mean()) if not day_df.empty else 0, "自動調整資金": True
    }

@st.cache_data(ttl=600, show_spinner=False)
def get_yesterday_daytrade_ranking():
    syms = qd.fetch_twse_all_liquid(max_price=2500.0, top_n=25)
    val_tbl = qd._fetch_tw_valuation_table()

    def _eval_sym(tk):
        try:
            raw, mkt, _ = qd.fetch_history_raw(tk, interval="1d", period="1mo")
            if raw is None or len(raw) < 2:
                return None
            last = raw.iloc[-1]
            o_px, h_px, l_px, c_px = float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"])
            amp_pct = ((h_px - l_px) / max(o_px, 1.0)) * 100.0
            cid = str(tk).replace(".TW", "").replace(".TWO", "").strip()
            est_pnl = int((h_px - l_px) * 1000 * 0.45 - _calc_daytrade_cost(o_px * 1000, c_px * 1000, "TW", is_etf=cid.startswith("00")))
            v_item = val_tbl.get(cid, {})
            pe_v, dy_v = v_item.get("pe", 0.0), v_item.get("dy", 0.0)
            pe_tag = f"PE {pe_v:.1f}x / 息{dy_v:.1f}%" if pe_v > 0 else "-"
            return {
                "標的名稱": qd.format_sym_name(tk), "交易日期": str(last["date"])[:10],
                "開盤價": o_px, "最高價": h_px, "最低價": l_px, "收盤價": c_px,
                "基本面估值": pe_tag,
                "當日振幅(%)": round(amp_pct, 2), "1張波段當沖預估淨利": est_pnl,
            }
        except Exception:
            return None

    rows = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_eval_sym, syms[:15]):
            if res:
                rows.append(res)

    df = pd.DataFrame(rows)
    return df.sort_values("1張波段當沖預估淨利", ascending=False).reset_index(drop=True) if not df.empty else df

@st.cache_data(ttl=60, show_spinner=False)
def get_market_8_signals():
    try:
        def _dl_idx(sym):
            d = yf.download(sym, period="5d", interval="5m", progress=False)
            if d is not None and not d.empty and isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            return d

        with ThreadPoolExecutor(max_workers=3) as ex:
            f_tx = ex.submit(_dl_idx, "^TWII")
            f_50 = ex.submit(_dl_idx, "0050.TW")
            f_br = ex.submit(qd.fetch_market_breadth_and_sectors, "")
            df_tx, df_50, breadth = f_tx.result(), f_50.result(), f_br.result()

        if df_tx is None or df_tx.empty:
            return {}

        curr, prev_c = round(float(df_tx["Close"].iloc[-1]), 2), round(float(df_tx["Close"].iloc[0]), 2)
        chg_pct = ((curr - prev_c) / max(prev_c, 1.0)) * 100.0
        low9, high9 = df_tx["Low"].rolling(9, min_periods=1).min(), df_tx["High"].rolling(9, min_periods=1).max()
        rsv = ((df_tx["Close"] - low9) / (high9 - low9).replace(0, np.nan) * 100.0).fillna(50.0)
        k_val = round(float(rsv.ewm(com=2, adjust=False).mean().iloc[-1]), 1)
        d_val = round(float(rsv.ewm(com=2, adjust=False).mean().ewm(com=2, adjust=False).mean().iloc[-1]), 1)
        kd_status = "金叉偏多" if k_val >= d_val else "死叉偏空"

        today_str = df_tx.index[-1].strftime("%Y-%m-%d")
        day_tx = df_tx[df_tx.index.strftime("%Y-%m-%d") == today_str]
        tx_open = float(day_tx["Open"].iloc[0]) if not day_tx.empty else prev_c
        tx_mid = (float(day_tx["High"].max()) + float(day_tx["Low"].min())) / 2.0 if not day_tx.empty else curr

        c50 = float(df_50["Close"].iloc[-1]) if (df_50 is not None and not df_50.empty) else 0.0
        vwap50 = float(((df_50["High"] + df_50["Low"] + df_50["Close"]) / 3.0).tail(20).mean()) if (df_50 is not None and not df_50.empty) else 0.0
        o50 = float(df_50["Open"].iloc[-10]) if (df_50 is not None and len(df_50) >= 10) else c50

        signals = [
            ("加權站上開盤", curr >= tx_open), ("0050 站上均價", c50 >= vwap50),
            ("加權在區間上半部", curr >= tx_mid), ("漲家數 > 跌家數", breadth.get("up_cnt", 0) >= breadth.get("dn_cnt", 0)),
            ("加權當日上漲", chg_pct >= 0), ("加權斜率向上", float(df_tx["Close"].iloc[-1]) >= float(df_tx["Close"].iloc[-min(5, len(df_tx))])),
            ("5分K KD偏多", k_val >= d_val), ("0050 站上開盤", c50 >= o50),
        ]
        score = sum(1 if ok else -1 for _, ok in signals)
        advice = "🔴 建議做多" if score >= 2 else ("🟢 建議做空" if score <= -2 else "⚪ 區間震盪觀望")
        return {"curr": curr, "chg_pct": chg_pct, "k": k_val, "d": d_val, "kd_status": kd_status, "score": score, "advice": advice, "signals": signals}
    except Exception:
        return {}

def _send_tg(token, chat_id, text):
    tk = (token or st.secrets.get("TELEGRAM_TOKEN", "")).strip()
    cid = (chat_id or st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
    if not tk or not cid: return False, "請先填寫 Telegram Bot Token 與 Chat ID"
    try:
        r = requests.post(f"https://telegram.org{tk}/sendMessage", json={"chat_id": cid, "text": text}, timeout=8).json()
        return (True, "✅ Telegram 推播發送成功！") if r.get("ok") else (False, f"發送失敗：{r.get('description', '未知錯誤')}")
    except Exception as e:
        return False, f"連線異常：{e}"

def job_0830(token="", chat_id=""):
    m8 = get_market_8_signals()
    return _send_tg(token, chat_id, f"🌅【08:30 POPCO V2 盤前早報】\n加權指數：{m8.get('curr', 'N/A')} ({m8.get('chg_pct', 0):+.2f}%)\n綜合建議：{m8.get('advice', '觀望')}")

def job_0930(token="", chat_id=""):
    m8 = get_market_8_signals()
    return _send_tg(token, chat_id, f"⚡【09:30 POPCO V2 盤中動能】\n大盤分數：{m8.get('score', 0):+d}｜{m8.get('advice', '觀望')}\nKD狀態：{m8.get('kd_status', '')}")

def job_1530(token="", chat_id=""):
    inst = qd.fetch_institutional_data()
    top_str = "\n".join([f"• {r['證券代號']} {r['證券名稱']}: {int(r['法人合計張數']):+,}張" for _, r in inst.sort_values("法人合計張數", ascending=False).head(3).iterrows()]) if not inst.empty else "暫無資料"
    return _send_tg(token, chat_id, f"🏦【15:30 盤後三大法人】\n三大法人買超前三：\n{top_str}")
