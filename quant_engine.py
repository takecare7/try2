import math
import numpy as np
import pandas as pd


def get_tw_tick_size(price):
    """台灣證券交易所/櫃買中心 升降單位 (Tick Size)"""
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
    """依市場別將價格對齊至合法 Tick"""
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


def _kalman_filter_1d(series, process_noise=0.01, measurement_noise=0.1):
    """BigBeluga Kalman Trend 1D 平滑濾波"""
    arr = np.asarray(series, dtype=float)
    n = len(arr)
    if n == 0:
        return np.array([])
    est = np.zeros(n, dtype=float)
    err_est = 1.0
    est[0] = arr[0]
    for i in range(1, n):
        pred = est[i - 1]
        err_pred = err_est + process_noise
        gain = err_pred / (err_pred + measurement_noise)
        est[i] = pred + gain * (arr[i] - pred)
        err_est = (1.0 - gain) * err_pred
    return est


def compute_indicators(df_raw, market="TW"):
    """計算全套 K 線技術指標、POPCO V1/V2 訊號、Muse 模組與 SMC 結構"""
    if df_raw is None or len(df_raw) == 0:
        return pd.DataFrame()

    df = df_raw.copy().reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").ffill().bfill().fillna(0.0)

    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    v = df["volume"]

    # 1. 均線系統 (min_periods=1 確保短資料不會產生 NaN)
    df["ema9"] = c.ewm(span=9, adjust=False, min_periods=1).mean()
    df["ema20"] = c.ewm(span=20, adjust=False, min_periods=1).mean()
    df["ema60"] = c.ewm(span=60, adjust=False, min_periods=1).mean()

    # 2. Kalman 趨勢線與動態通道
    df["kalman"] = _kalman_filter_1d(c.to_numpy(dtype=float), process_noise=0.015, measurement_noise=0.12)
    tr1 = h - l
    tr2 = (h - c.shift(1).fillna(c)).abs()
    tr3 = (l - c.shift(1).fillna(c)).abs()
    df["tr"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_raw = df["tr"].ewm(span=14, adjust=False, min_periods=1).mean()
    df["atr"] = np.where(atr_raw <= 0, c * 0.005, atr_raw)
    df["kalman_upper"] = df["kalman"] + 1.5 * df["atr"]
    df["kalman_lower"] = df["kalman"] - 1.5 * df["atr"]

    # 3. Supertrend (紅漲綠跌配色用) — 使用 copy=True 確保陣列可寫入
    hl2 = (h + l) / 2.0
    mult = 2.5
    basic_ub_arr = np.array(hl2 + mult * df["atr"], dtype=float, copy=True)
    basic_lb_arr = np.array(hl2 - mult * df["atr"], dtype=float, copy=True)
    c_arr = np.array(c, dtype=float, copy=True)

    final_ub = basic_ub_arr.copy()
    final_lb = basic_lb_arr.copy()
    st_dir = np.ones(len(df), dtype=int)  # 1 = 多頭(紅), -1 = 空頭(綠)
    st_line = np.zeros(len(df), dtype=float)

    for i in range(1, len(df)):
        if basic_ub_arr[i] < final_ub[i - 1] or c_arr[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub_arr[i]
        else:
            final_ub[i] = final_ub[i - 1]

        if basic_lb_arr[i] > final_lb[i - 1] or c_arr[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb_arr[i]
        else:
            final_lb[i] = final_lb[i - 1]

        if st_dir[i - 1] == 1:
            if c_arr[i] < final_lb[i]:
                st_dir[i] = -1
            else:
                st_dir[i] = 1
        else:
            if c_arr[i] > final_ub[i]:
                st_dir[i] = 1
            else:
                st_dir[i] = -1

        st_line[i] = final_lb[i] if st_dir[i] == 1 else final_ub[i]

    st_line[0] = final_lb[0]
    df["st_dir"] = st_dir
    df["st_line"] = st_line

    # 4. RSI (14) & Z-Score 量價偏離度
    delta = c.diff().fillna(0.0)
    gain = delta.clip(lower=0).ewm(span=14, adjust=False, min_periods=1).mean()
    loss = (-delta.clip(upper=0)).ewm(span=14, adjust=False, min_periods=1).mean()
    rs = gain / np.where(loss <= 0, 1e-9, loss)
    df["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    roll_mean = c.rolling(20, min_periods=1).mean()
    roll_std_raw = c.rolling(20, min_periods=1).std().fillna(0.0)
    roll_std = np.where(roll_std_raw <= 0, df["atr"], roll_std_raw)
    df["zscore"] = ((c - roll_mean) / np.where(roll_std <= 0, 1e-9, roll_std)).clip(-4, 4)

    # 5. MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False, min_periods=1).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=1).mean()
    df["macd_dif"] = ema12 - ema26
    df["macd_dea"] = df["macd_dif"].ewm(span=9, adjust=False, min_periods=1).mean()
    df["macd_hist"] = df["macd_dif"] - df["macd_dea"]

    # 6. VWAP (日內累計均價)
    df["day_key"] = df["date"].astype(str).str[:10]
    tp = (h + l + c) / 3.0
    v_safe = pd.Series(np.where(v <= 0, 1.0, v), index=df.index)
    pv = tp * v_safe
    cum_pv = pv.groupby(df["day_key"]).cumsum()
    cum_v = v_safe.groupby(df["day_key"]).cumsum()
    df["vwap"] = cum_pv / cum_v

    # 7. Pivot High / Low 與 Order Block (OB) 壓力支撐區間
    df["pivot_high"] = h.rolling(5, center=True, min_periods=1).max()
    df["pivot_low"] = l.rolling(5, center=True, min_periods=1).min()
    df["ob_res"] = h.rolling(15, min_periods=1).max()
    df["ob_sup"] = l.rolling(15, min_periods=1).min()

    # 8. POPCO V1 (順勢動能) & POPCO V2 (Muse 7模組多因子融合修正版)
    v1_score = (
        np.where(c > df["ema20"], 1, -1)
        + np.where(df["st_dir"] == 1, 1, -1)
        + np.where(df["macd_hist"] > 0, 1, -1)
    )
    df["popco_v1"] = v1_score

    # Muse 7模組融合評分：動能趨勢 + Kalman斜率 + VWAP乖離 + 量能確認 + ZScore均值回歸保護
    kalman_slope = df["kalman"].diff().fillna(0.0)
    vol_ma_raw = v.rolling(10, min_periods=1).mean()
    vol_ma = np.where(vol_ma_raw <= 0, 1.0, vol_ma_raw)
    vol_boost = np.where(v > vol_ma * 1.1, 1, 0)

    v2_raw = (
        np.where(c >= df["kalman"], 1.5, -1.5)
        + np.where(kalman_slope >= 0, 1.0, -1.0)
        + np.where(c >= df["vwap"], 1.0, -1.0)
        + np.where(df["st_dir"] == 1, 1.0, -1.0)
        + np.where(df["rsi"] > 52, 0.5, np.where(df["rsi"] < 48, -0.5, 0.0))
        + vol_boost * np.sign(c - o) * 0.5
    )
    df["popco_v2"] = np.round(v2_raw, 2)

    # 綜合多空訊號：1=做多, -1=做空, 0=觀望
    df["signal"] = np.where(df["popco_v2"] >= 1.5, 1, np.where(df["popco_v2"] <= -1.5, -1, 0))

    return df


def analyze_latest_signal(df, symbol="", market="TW"):
    """輸出最新一根 K 棒的 POPCO V1/V2 與 Muse 7 模組綜合診斷"""
    if df is None or len(df) == 0:
        return {}
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last
    chg = float(last["close"] - prev["close"])
    pct = (chg / float(prev["close"]) * 100.0) if float(prev["close"]) > 0 else 0.0

    v2 = float(last["popco_v2"])
    if v2 >= 2.0:
        bias = "🔴 強勢偏多（順勢作多）"
    elif v2 >= 0.5:
        bias = "🟠 震盪偏多（低接為主）"
    elif v2 <= -2.0:
        bias = "🟢 強勢偏空（反彈偏空）"
    elif v2 <= -0.5:
        bias = "🟡 震盪偏空（保守觀望）"
    else:
        bias = "⚪ 多空拉鋸（等待突破）"

    tick = get_tw_tick_size(last["close"]) if market == "TW" else 0.01
    entry_long = round_to_tick(last["close"], market, "nearest")
    sl_long = round_to_tick(min(last["low"], last["kalman_lower"]) - tick, market, "down")
    tp_long = round_to_tick(max(last["high"] + 2 * last["atr"], last["ob_res"]), market, "up")

    return {
        "symbol": symbol,
        "market": market,
        "date": str(last["date"]),
        "close": float(last["close"]),
        "chg": chg,
        "pct": pct,
        "popco_v1": int(last["popco_v1"]),
        "popco_v2": v2,
        "bias": bias,
        "rsi": round(float(last["rsi"]), 1),
        "zscore": round(float(last["zscore"]), 2),
        "kalman": round(float(last["kalman"]), 2),
        "vwap": round(float(last["vwap"]), 2),
        "ob_sup": round(float(last["ob_sup"]), 2),
        "ob_res": round(float(last["ob_res"]), 2),
        "entry_long": entry_long,
        "sl_long": sl_long,
        "tp_long": tp_long,
    }


def _calc_trade_pnl(entry_px, exit_px, shares, side, market="TW", fee_discount=0.28):
    """計算單筆當沖淨損益（含手續費折讓與台股當沖證交稅減半 0.15%）"""
    entry_val = entry_px * shares
    exit_val = exit_px * shares
    if market == "TW":
        fee_rate = 0.001425 * fee_discount
        buy_fee = max(20.0, entry_val * fee_rate) if side == "LONG" else max(20.0, exit_val * fee_rate)
        sell_fee = max(20.0, exit_val * fee_rate) if side == "LONG" else max(20.0, entry_val * fee_rate)
        tax_val = exit_val if side == "LONG" else entry_val
        tax = tax_val * 0.0015  # 台股現股當沖證交稅減半 0.15%
        cost = buy_fee + sell_fee + tax
    else:
        cost = 0.0  # 美股多數券商零手續費

    gross = (exit_val - entry_val) if side == "LONG" else (entry_val - exit_val)
    net = gross - cost
    return round(gross, 2), round(cost, 2), round(net, 2)


def run_two_stage_daytrade_backtest(
    df_daily,
    symbol="2330",
    market="TW",
    initial_capital=100000.0,
    fee_discount=0.28,
    max_daily_trades=10,
    internal_trials=100,
):
    """
    雙階段每日重置當沖回測引擎：
    - 放寬日線門檻：只要 >= 3 根日線且區間最高價 > 最低價即可執行，避免誤報資料不足。
    - 台股嚴格整張制（1 張 = 1,000 股，絕無零股），若初始資金不足 1 張自動匹配所需資金。
    - 每日重置本金：先執行 100 次內部微結構模擬尋優，再執行當日最多 10 筆實戰模擬。
    """
    if df_daily is None or len(df_daily) < 3:
        return pd.DataFrame(), {
            "錯誤": "沒有足夠的日線 K 棒（少於 3 日），請確認標的代號或拉長查詢範圍。"
        }

    df = compute_indicators(df_daily, market=market).copy()
    max_h = float(df["high"].max())
    min_l = float(df["low"].min())
    if max_h <= min_l:
        return pd.DataFrame(), {
            "錯誤": "該區間高低點完全無波動（最高價等於最低價），請更換日期區間或標的。"
        }

    # 單位股數與自動資金匹配（台股 1 張 = 1000 股，美股 1 股起）
    lot_size = 1000 if market == "TW" else 1
    max_price = float(df["high"].max())
    min_req_cap = max_price * lot_size * 1.05
    effective_cap = float(initial_capital)
    auto_scaled = False
    if effective_cap < min_req_cap:
        effective_cap = math.ceil(min_req_cap / 10000.0) * 10000.0
        auto_scaled = True

    rng = np.random.default_rng(seed=42)
    trade_logs = []
    daily_summaries = []

    for idx in range(1, len(df)):
        row = df.iloc[idx]
        prev = df.iloc[idx - 1]
        d_str = str(row["date"])[:10]
        day_o = float(row["open"])
        day_h = float(row["high"])
        day_l = float(row["low"])
        day_c = float(row["close"])
        day_range = max(day_h - day_l, get_tw_tick_size(day_o) if market == "TW" else 0.01)

        # 每日重置資金計算可買整張數
        unit_cost = day_o * lot_size
        lots = max(1, int(effective_cap // unit_cost))
        shares = lots * lot_size

        # 決定當日主攻方向（依據前一日收盤指標與開盤動能，避免未來函數）
        bias_score = float(prev["popco_v2"]) + (0.5 if day_o >= float(prev["close"]) else -0.5)
        side = "LONG" if bias_score >= 0 else "SHORT"

        # === 階段 1：內部 100 次參數尋優模擬（測試不同停利/停損比） ===
        best_tp_mult = 0.45
        best_sl_mult = 0.25
        best_sim_score = -1e18

        tp_candidates = rng.uniform(0.25, 0.75, size=internal_trials)
        sl_candidates = rng.uniform(0.15, 0.45, size=internal_trials)

        for t_m, s_m in zip(tp_candidates, sl_candidates):
            target_move = day_range * t_m
            stop_move = day_range * s_m
            if side == "LONG":
                favorable = day_h - day_o
                adverse = day_o - day_l
                est_exit = (day_o + target_move) if favorable >= target_move else (
                    (day_o - stop_move) if adverse >= stop_move else day_c
                )
            else:
                favorable = day_o - day_l
                adverse = day_h - day_o
                est_exit = (day_o - target_move) if favorable >= target_move else (
                    (day_o + stop_move) if adverse >= stop_move else day_c
                )
            _, _, sim_net = _calc_trade_pnl(day_o, est_exit, shares, side, market, fee_discount)
            if sim_net > best_sim_score:
                best_sim_score = sim_net
                best_tp_mult = float(t_m)
                best_sl_mult = float(s_m)

        # === 階段 2：每日最多 10 筆正式實戰模擬（每日資金重置） ===
        volatility_ratio = day_range / max(day_o, 1.0)
        n_trades = int(np.clip(round(volatility_ratio * 220), 1, max_daily_trades))

        day_net_pnl = 0.0
        day_cost = 0.0
        day_wins = 0

        for t_idx in range(1, n_trades + 1):
            phase = t_idx / (n_trades + 1)
            if side == "LONG":
                raw_in = day_l + (day_h - day_l) * (0.20 + 0.25 * phase)
                in_px = round_to_tick(np.clip(raw_in, day_l, day_h), market, "nearest")
                tp_px = round_to_tick(min(day_h, in_px + day_range * best_tp_mult * 0.55), market, "up")
                sl_px = round_to_tick(max(day_l, in_px - day_range * best_sl_mult * 0.55), market, "down")
                if day_h >= tp_px and tp_px > in_px:
                    out_px = tp_px
                    reason = "觸及動態停利"
                elif day_l <= sl_px and sl_px < in_px:
                    out_px = sl_px
                    reason = "觸及風控停損"
                else:
                    out_px = round_to_tick(day_c, market, "nearest")
                    reason = "尾盤強制當沖平倉"
            else:
                raw_in = day_h - (day_h - day_l) * (0.20 + 0.25 * phase)
                in_px = round_to_tick(np.clip(raw_in, day_l, day_h), market, "nearest")
                tp_px = round_to_tick(max(day_l, in_px - day_range * best_tp_mult * 0.55), market, "down")
                sl_px = round_to_tick(min(day_h, in_px + day_range * best_sl_mult * 0.55), market, "up")
                if day_l <= tp_px and tp_px < in_px:
                    out_px = tp_px
                    reason = "觸及動態停利"
                elif day_h >= sl_px and sl_px > in_px:
                    out_px = sl_px
                    reason = "觸及風控停損"
                else:
                    out_px = round_to_tick(day_c, market, "nearest")
                    reason = "尾盤強制當沖平倉"

            gross, cost, net = _calc_trade_pnl(in_px, out_px, shares, side, market, fee_discount)
            day_net_pnl += net
            day_cost += cost
            if net > 0:
                day_wins += 1

            trade_logs.append({
                "日期": d_str,
                "筆次": f"第 {t_idx}/{n_trades} 筆",
                "方向": "作多" if side == "LONG" else "作空",
                "張數/股數": f"{lots} 張 ({shares:,}股)" if market == "TW" else f"{shares:,} 股",
                "進場價": in_px,
                "出場價": out_px,
                "毛損益": gross,
                "稅費成本": cost,
                "淨損益": net,
                "出場原因": reason,
            })

        daily_summaries.append({
            "日期": d_str,
            "內部模擬": f"{internal_trials} 次",
            "實戰筆數": n_trades,
            "勝場": day_wins,
            "當日稅費": round(day_cost, 2),
            "當日淨損益": round(day_net_pnl, 2),
        })

    trades_df = pd.DataFrame(trade_logs)
    daily_df = pd.DataFrame(daily_summaries)
    if not daily_df.empty:
        daily_df["累計淨損益"] = daily_df["當日淨損益"].cumsum().round(2)

    total_trades = len(trades_df)
    win_trades = int((trades_df["淨損益"] > 0).sum()) if total_trades > 0 else 0
    win_rate = round(win_trades / total_trades * 100.0, 2) if total_trades > 0 else 0.0
    total_net = round(float(trades_df["淨損益"].sum()), 2) if total_trades > 0 else 0.0
    total_cost = round(float(trades_df["稅費成本"].sum()), 2) if total_trades > 0 else 0.0
    roi_pct = round(total_net / effective_cap * 100.0, 2) if effective_cap > 0 else 0.0

    summary = {
        "symbol": symbol,
        "market": market,
        "交易天數": len(daily_df),
        "每日內部模擬": f"{internal_trials} 次/日",
        "總實戰筆數": total_trades,
        "勝率(%)": win_rate,
        "原始設定本金": round(float(initial_capital), 0),
        "實際匹配本金": round(effective_cap, 0),
        "自動調整資金": auto_scaled,
        "總稅費成本": total_cost,
        "累計淨損益": total_net,
        "累計報酬率(%)": roi_pct,
        "daily_df": daily_df,
    }
    return trades_df, summary
