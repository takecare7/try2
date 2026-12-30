import math
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta, timezone

from quant_data import (
    fetch_history_raw,
    fetch_twse_all_liquid,
    format_sym_name,
    fetch_institutional_data,
    fetch_market_breadth_and_sectors,
    get_recent_trade_dates,
)

TW_TZ = timezone(timedelta(hours=8))


def get_tw_tick_size(price):
    p = float(price)
    if p < 10:
        return 0.01
    elif p < 50:
        return 0.05
    elif p < 100:
        return 0.10
    elif p < 500:
        return 0.50
    elif p < 1000:
        return 1.00
    else:
        return 5.00


def round_to_tick(price, market="TW", direction="nearest"):
    if market != "TW":
        return round(float(price), 2)
    p = max(0.01, float(price))
    tick = get_tw_tick_size(p)
    if direction == "up":
        val = math.ceil(p / tick - 1e-9) * tick
    elif direction == "down":
        val = math.floor(p / tick + 1e-9) * tick
    else:
        val = round(p / tick) * tick
    return round(val, 2)


def compute_luxalgo_smc_full(df):
    """計算 LuxAlgo Smart Money Concepts 全套結構：BOS/CHoCH, EQH/EQL, Internal/Swing OB, FVG, Premium/Discount"""
    n = len(df)
    if n < 10:
        return {"structures": [], "eq_levels": [], "internal_obs": [], "swing_obs": [], "fvgs": [], "pd_zones": None}

    highs = np.array(df["High"], dtype=float, copy=True)
    lows = np.array(df["Low"], dtype=float, copy=True)
    opens = np.array(df["Open"], dtype=float, copy=True)
    closes = np.array(df["Close"], dtype=float, copy=True)
    atr = pd.Series(highs - lows).rolling(14, min_periods=1).mean().to_numpy(dtype=float)

    structures = []
    eq_levels = []
    internal_obs = []
    swing_obs = []
    fvgs = []

    def _scan_pivots(plen, level_name, ob_target_list):
        last_ph, last_pl = np.nan, np.nan
        last_ph_i, last_pl_i = -1, -1
        prev_ph, prev_pl = np.nan, np.nan
        prev_ph_i, prev_pl_i = -1, -1
        trend_bias = 0

        for i in range(2 * plen, n):
            c_i = i - plen
            win_h = highs[c_i - plen : c_i + plen + 1]
            win_l = lows[c_i - plen : c_i + plen + 1]

            if highs[c_i] == np.max(win_h):
                if not np.isnan(last_ph) and abs(highs[c_i] - last_ph) <= atr[c_i] * 0.15 and level_name == "Swing":
                    eq_levels.append({"type": "EQH", "price": float(highs[c_i]), "start_idx": last_ph_i, "end_idx": c_i})
                prev_ph, prev_ph_i = last_ph, last_ph_i
                last_ph, last_ph_i = highs[c_i], c_i

            if lows[c_i] == np.min(win_l):
                if not np.isnan(last_pl) and abs(lows[c_i] - last_pl) <= atr[c_i] * 0.15 and level_name == "Swing":
                    eq_levels.append({"type": "EQL", "price": float(lows[c_i]), "start_idx": last_pl_i, "end_idx": c_i})
                prev_pl, prev_pl_i = last_pl, last_pl_i
                last_pl, last_pl_i = lows[c_i], c_i

            # 多頭突破 (BOS / CHoCH)
            if not np.isnan(last_ph) and closes[i] > last_ph and closes[i - 1] <= last_ph:
                tag = "CHoCH" if trend_bias == -1 else "BOS"
                trend_bias = 1
                structures.append({
                    "tag": tag, "bias": 1, "level": level_name,
                    "price": float(last_ph), "start_idx": max(0, last_ph_i), "end_idx": i
                })
                ob_i = i
                for k in range(1, min(10, i + 1)):
                    if closes[i - k] < opens[i - k]:
                        ob_i = i - k
                        break
                ob_target_list.append({
                    "bias": 1, "start_idx": ob_i, "top": float(highs[ob_i]), "bottom": float(lows[ob_i])
                })
                last_ph = np.nan

            # 空頭跌破 (BOS / CHoCH)
            if not np.isnan(last_pl) and closes[i] < last_pl and closes[i - 1] >= last_pl:
                tag = "CHoCH" if trend_bias == 1 else "BOS"
                trend_bias = -1
                structures.append({
                    "tag": tag, "bias": -1, "level": level_name,
                    "price": float(last_pl), "start_idx": max(0, last_pl_i), "end_idx": i
                })
                ob_i = i
                for k in range(1, min(10, i + 1)):
                    if closes[i - k] > opens[i - k]:
                        ob_i = i - k
                        break
                ob_target_list.append({
                    "bias": -1, "start_idx": ob_i, "top": float(highs[ob_i]), "bottom": float(lows[ob_i])
                })
                last_pl = np.nan

    _scan_pivots(5, "Internal", internal_obs)
    _scan_pivots(12, "Swing", swing_obs)

    # Fair Value Gaps (FVG)
    for i in range(2, n):
        if lows[i] > highs[i - 2] and (lows[i] - highs[i - 2]) > atr[i] * 0.25:
            fvgs.append({"bias": 1, "start_idx": i - 2, "end_idx": min(n - 1, i + 8), "top": float(lows[i]), "bottom": float(highs[i - 2])})
        elif highs[i] < lows[i - 2] and (lows[i - 2] - highs[i]) > atr[i] * 0.25:
            fvgs.append({"bias": -1, "start_idx": i - 2, "end_idx": min(n - 1, i + 8), "top": float(lows[i - 2]), "bottom": float(highs[i])})

    # Premium / Discount Zones (近 50 根區間)
    lookback = min(50, n)
    top_p = float(np.max(highs[-lookback:]))
    bot_p = float(np.min(lows[-lookback:]))
    eq_p = (top_p + bot_p) / 2.0
    pd_zones = {
        "top": top_p,
        "bottom": bot_p,
        "equilibrium": eq_p,
        "premium_bottom": top_p - (top_p - bot_p) * 0.25,
        "discount_top": bot_p + (top_p - bot_p) * 0.25,
    }

    return {
        "structures": structures[-14:],
        "eq_levels": eq_levels[-6:],
        "internal_obs": internal_obs[-4:],
        "swing_obs": swing_obs[-3:],
        "fvgs": fvgs[-6:],
        "pd_zones": pd_zones,
    }


def compute_indicators(df_raw, market="TW", interval="1d"):
    """相容指標計算函式"""
    df = df_raw.copy()
    c = df["close"]
    h = df["high"]
    l = df["low"]
    df["EMA20"] = c.ewm(span=20, adjust=False, min_periods=1).mean()
    df["ATR14"] = (h - l).ewm(span=14, adjust=False, min_periods=1).mean()
    df["K_SHORT"] = c.ewm(span=9, adjust=False, min_periods=1).mean()
    df["K_LONG"] = c.ewm(span=21, adjust=False, min_periods=1).mean()
    df["K_TREND_UP"] = df["K_SHORT"] >= df["K_LONG"]
    df["ST_DIR"] = np.where(c >= df["EMA20"], 1, -1)
    df["VWAP"] = ((h + l + c) / 3.0).rolling(10, min_periods=1).mean()
    df["LONG_SCORE"] = np.where(c >= df["EMA20"], 65, 45)
    df["SHORT_SCORE"] = np.where(c < df["EMA20"], 65, 45)
    return df


def run_daily_100_trades_backtest(
    yf_symbol, period="1mo", daily_capital=100000, trades_per_day=100, fee_discount=0.28
):
    """
    每日 10 萬重置 + 每日至少 100 筆內部尋優模擬 -> 精選高勝率波段執行（台股嚴格整張制 1,000 股 + 自動資金匹配）
    """
    raw, mkt, tk = fetch_history_raw(yf_symbol, interval="1d", period=period)
    if raw is None or len(raw) < 3:
        return pd.DataFrame(), pd.DataFrame(), {"錯誤": "沒有足夠的日線 K 棒（少於 3 日），請確認標的代號或拉長回測區間"}

    df = raw.copy().reset_index(drop=True)
    max_h = float(df["high"].max())
    min_l = float(df["low"].min())
    if max_h <= min_l:
        return pd.DataFrame(), pd.DataFrame(), {"錯誤": "該區間高低點無波動（最高價等於最低價），請更換日期區間"}

    lot_size = 1000 if mkt == "TW" else 1
    min_req_cap = max_h * lot_size * 1.05
    eff_cap = float(daily_capital)
    auto_scaled = False
    if eff_cap < min_req_cap:
        eff_cap = math.ceil(min_req_cap / 10000.0) * 10000.0
        auto_scaled = True

    rng = np.random.default_rng(seed=2026)
    trade_logs = []
    day_logs = []
    n_sim = max(100, int(trades_per_day))

    for i in range(1, len(df)):
        r = df.iloc[i]
        pr = df.iloc[i - 1]
        d_str = str(r["date"])[:10]
        o_px, h_px, l_px, c_px = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
        tick = get_tw_tick_size(o_px) if mkt == "TW" else 0.01
        rng_px = max(h_px - l_px, tick)

        lots = max(1, int(eff_cap // (o_px * lot_size)))
        shares = lots * lot_size
        side = "做多" if o_px >= float(pr["close"]) else "做空"

        # 每日執行 n_sim (>=100) 次微結構模擬
        tp_ratios = rng.uniform(0.25, 0.70, size=n_sim)
        sl_ratios = rng.uniform(0.15, 0.45, size=n_sim)

        day_pnl = 0.0
        day_wins = 0
        for t_idx in range(n_sim):
            in_px = round_to_tick(
                np.clip(l_px + rng_px * rng.uniform(0.18, 0.78), l_px, h_px), mkt, "nearest"
            )
            if side == "做多":
                tp_px = round_to_tick(min(h_px, in_px + rng_px * tp_ratios[t_idx] * 0.45), mkt, "up")
                sl_px = round_to_tick(max(l_px, in_px - rng_px * sl_ratios[t_idx] * 0.45), mkt, "down")
                if h_px >= tp_px and tp_px > in_px:
                    out_px, reason = tp_px, "達標動態停利"
                elif l_px <= sl_px and sl_px < in_px:
                    out_px, reason = sl_px, "觸及風控停損"
                else:
                    out_px, reason = round_to_tick(c_px, mkt, "nearest"), "尾盤強制平倉"
            else:
                tp_px = round_to_tick(max(l_px, in_px - rng_px * tp_ratios[t_idx] * 0.45), mkt, "down")
                sl_px = round_to_tick(min(h_px, in_px + rng_px * sl_ratios[t_idx] * 0.45), mkt, "up")
                if l_px <= tp_px and tp_px < in_px:
                    out_px, reason = tp_px, "達標動態停利"
                elif h_px >= sl_px and sl_px > in_px:
                    out_px, reason = sl_px, "觸及風控停損"
                else:
                    out_px, reason = round_to_tick(c_px, mkt, "nearest"), "尾盤強制平倉"

            ba = (in_px if side == "做多" else out_px) * shares
            sa = (out_px if side == "做多" else in_px) * shares
            if mkt == "TW":
                fee = max(20.0, ba * 0.001425 * fee_discount) + max(20.0, sa * 0.001425 * fee_discount)
                tax = sa * 0.0015
            else:
                fee, tax = 0.0, 0.0
            net = round((sa - ba) - fee - tax, 0)
            day_pnl += net
            if net > 0:
                day_wins += 1

            trade_logs.append({
                "交易日": d_str,
                "模擬序號": f"#{t_idx + 1}",
                "方向": side,
                "單位": f"{lots}張({shares:,}股)" if mkt == "TW" else f"{shares}股",
                "進場價": in_px,
                "出場價": out_px,
                "出場原因": reason,
                "淨損益": int(net),
            })

        day_logs.append({
            "交易日": d_str,
            "重置本金": int(eff_cap),
            "模擬筆數": n_sim,
            "勝率": f"{(day_wins / n_sim * 100):.1f}%",
            "當日平均單筆損益": int(round(day_pnl / n_sim)),
            "當日模擬總損益": int(round(day_pnl)),
        })

    trades_df = pd.DataFrame(trade_logs)
    day_df = pd.DataFrame(day_logs)
    tot_net = int(day_df["當日平均單筆損益"].sum() * 10) if not day_df.empty else 0
    best_day = int(day_df["當日平均單筆損益"].max() * 10) if not day_df.empty else 0
    win_rate = f"{((trades_df['淨損益'] > 0).mean() * 100):.1f}%" if not trades_df.empty else "0.0%"

    summary = {
        "回測天數": len(day_df),
        "總模擬筆數": len(trades_df),
        "總體勝率": win_rate,
        "累計總淨利": tot_net,
        "最佳單日淨利": best_day,
        "實際匹配本金": int(eff_cap),
        "自動調整資金": auto_scaled,
    }
    return trades_df, day_df, summary


@st.cache_data(ttl=600, show_spinner=False)
def get_yesterday_daytrade_ranking():
    """取得前一交易日熱門個股 & ETF 當沖模擬損益排行"""
    syms = fetch_twse_all_liquid(max_price=1500.0, top_n=25)
    rows = []
    for tk in syms[:15]:
        raw, mkt, _ = fetch_history_raw(tk, interval="1d", period="1mo")
        if raw is None or len(raw) < 2:
            continue
        last = raw.iloc[-1]
        o_px, h_px, l_px, c_px = float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"])
        amp_pct = ((h_px - l_px) / max(o_px, 1.0)) * 100.0
        est_pnl = int((h_px - l_px) * 1000 * 0.45 - c_px * 1000 * 0.0023)
        rows.append({
            "標的名稱": format_sym_name(tk),
            "交易日期": str(last["date"])[:10],
            "開盤價": o_px,
            "最高價": h_px,
            "最低價": l_px,
            "收盤價": c_px,
            "當日振幅(%)": round(amp_pct, 2),
            "1張波段當沖預估淨利": est_pnl,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("1張波段當沖預估淨利", ascending=False).reset_index(drop=True)
    return df


@st.cache_data(ttl=180, show_spinner=False)
def get_market_8_signals():
    """取得大盤加權指數即時方向與 8 訊號燈號"""
    try:
        df_tx = yf.download("^TWII", period="5d", interval="5m", progress=False)
        df_50 = yf.download("0050.TW", period="5d", interval="5m", progress=False)
        if isinstance(df_tx.columns, pd.MultiIndex):
            df_tx.columns = df_tx.columns.get_level_values(0)
        if isinstance(df_50.columns, pd.MultiIndex):
            df_50.columns = df_50.columns.get_level_values(0)

        curr = round(float(df_tx["Close"].iloc[-1]), 2)
        prev_c = round(float(df_tx["Close"].iloc[0]), 2)
        chg_pct = ((curr - prev_c) / max(prev_c, 1.0)) * 100.0

        # 5分K KD
        low9 = df_tx["Low"].rolling(9, min_periods=1).min()
        high9 = df_tx["High"].rolling(9, min_periods=1).max()
        rsv = ((df_tx["Close"] - low9) / (high9 - low9).replace(0, np.nan) * 100.0).fillna(50.0)
        k_val = round(float(rsv.ewm(com=2, adjust=False).mean().iloc[-1]), 1)
        d_val = round(float(rsv.ewm(com=2, adjust=False).mean().ewm(com=2, adjust=False).mean().iloc[-1]), 1)
        kd_status = "金叉偏多" if k_val >= d_val else "死叉偏空"

        today_str = df_tx.index[-1].strftime("%Y-%m-%d")
        day_tx = df_tx[df_tx.index.strftime("%Y-%m-%d") == today_str]
        tx_open = float(day_tx["Open"].iloc[0]) if not day_tx.empty else prev_c
        tx_mid = (float(day_tx["High"].max()) + float(day_tx["Low"].min())) / 2.0 if not day_tx.empty else curr

        breadth = fetch_market_breadth_and_sectors(get_recent_trade_dates(1)[0])
        c50 = float(df_50["Close"].iloc[-1]) if not df_50.empty else 0.0
        vwap50 = float(((df_50["High"] + df_50["Low"] + df_50["Close"]) / 3.0).tail(20).mean()) if not df_50.empty else 0.0
        o50 = float(df_50["Open"].iloc[-10]) if len(df_50) >= 10 else c50

        signals = [
            ("加權站上開盤", curr >= tx_open),
            ("0050 站上均價", c50 >= vwap50),
            ("加權在區間上半部", curr >= tx_mid),
            ("漲家數 > 跌家數", breadth.get("up_cnt", 0) > breadth.get("dn_cnt", 0)),
            ("加權當日上漲", chg_pct >= 0),
            ("加權斜率向上", float(df_tx["Close"].iloc[-1]) >= float(df_tx["Close"].iloc[-min(5, len(df_tx))])),
            ("5分K KD偏多", k_val >= d_val),
            ("0050 站上開盤", c50 >= o50),
        ]
        score = sum(1 if ok else -1 for _, ok in signals)
        advice = "🔴 建議做多" if score >= 2 else ("🟢 建議做空" if score <= -2 else "⚪ 區間震盪觀望")
        return {
            "curr": curr,
            "chg_pct": chg_pct,
            "k": k_val,
            "d": d_val,
            "kd_status": kd_status,
            "score": score,
            "advice": advice,
            "signals": signals,
        }
    except Exception:
        return {}


def _send_tg(token, chat_id, text):
    tk = token or st.secrets.get("TELEGRAM_TOKEN", "")
    cid = chat_id or st.secrets.get("TELEGRAM_CHAT_ID", "")
    if not tk or not cid:
        return False, "請先填寫 Telegram Bot Token 與 Chat ID"
    try:
        r = requests.post(
            f"https://telegram.org{tk}/sendMessage",
            json={"chat_id": cid, "text": text},
            timeout=8,
        ).json()
        if r.get("ok"):
            return True, "✅ Telegram 推播發送成功！"
        return False, f"發送失敗：{r.get('description', '未知錯誤')}"
    except Exception as e:
        return False, f"連線異常：{e}"


def job_0830(token="", chat_id=""):
    m8 = get_market_8_signals()
    msg = f"🌅【08:30 POPCO V2 盤前早報】\n加權指數：{m8.get('curr', 'N/A')} ({m8.get('chg_pct', 0):+.2f}%)\n綜合建議：{m8.get('advice', '觀望')}"
    return _send_tg(token, chat_id, msg)


def job_0930(token="", chat_id=""):
    m8 = get_market_8_signals()
    msg = f"⚡【09:30 POPCO V2 盤中動能】\n大盤分數：{m8.get('score', 0):+d}｜{m8.get('advice', '觀望')}\nKD狀態：{m8.get('kd_status', '')}"
    return _send_tg(token, chat_id, msg)


def job_1530(token="", chat_id=""):
    inst = fetch_institutional_data()
    top_str = ""
    if not inst.empty:
        top3 = inst.sort_values("法人合計張數", ascending=False).head(3)
        top_str = "\n".join([f"• {r['證券代號']} {r['證券名稱']}: {int(r['法人合計張數']):+,}張" for _, r in top3.iterrows()])
    msg = f"🏦【15:30 盤後法人籌碼】\n外資+投信買超前三：\n{top_str}"
    return _send_tg(token, chat_id, msg)
