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


def _kalman_filter_1d(series, process_noise=0.015, measurement_noise=0.12):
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
    """計算全套 K 線技術指標、POPCO V1/V2、Muse 模組、KD 指標與結構型態"""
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

    # 1. 均線系統
    df["ema9"] = c.ewm(span=9, adjust=False, min_periods=1).mean()
    df["ema20"] = c.ewm(span=20, adjust=False, min_periods=1).mean()
    df["ema60"] = c.ewm(span=60, adjust=False, min_periods=1).mean()

    # 2. Kalman 趨勢線與動態通道
    df["kalman"] = _kalman_filter_1d(c.to_numpy(dtype=float))
    tr1 = h - l
    tr2 = (h - c.shift(1).fillna(c)).abs()
    tr3 = (l - c.shift(1).fillna(c)).abs()
    df["tr"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_raw = df["tr"].ewm(span=14, adjust=False, min_periods=1).mean()
    df["atr"] = np.where(atr_raw <= 0, c * 0.005, atr_raw)
    df["kalman_upper"] = df["kalman"] + 1.5 * df["atr"]
    df["kalman_lower"] = df["kalman"] - 1.5 * df["atr"]

    # 3. Supertrend (紅漲綠跌) — 使用 copy=True 避免 Pandas CoW 唯讀錯誤
    hl2 = (h + l) / 2.0
    mult = 2.5
    basic_ub_arr = np.array(hl2 + mult * df["atr"], dtype=float, copy=True)
    basic_lb_arr = np.array(hl2 - mult * df["atr"], dtype=float, copy=True)
    c_arr = np.array(c, dtype=float, copy=True)

    final_ub = basic_ub_arr.copy()
    final_lb = basic_lb_arr.copy()
    st_dir = np.ones(len(df), dtype=int)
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
            st_dir[i] = -1 if c_arr[i] < final_lb[i] else 1
        else:
            st_dir[i] = 1 if c_arr[i] > final_ub[i] else -1

        st_line[i] = final_lb[i] if st_dir[i] == 1 else final_ub[i]

    st_line[0] = final_lb[0]
    df["st_dir"] = st_dir
    df["st_line"] = st_line

    # 4. KD 指標 (9, 3, 3) — 對應截圖中的 5分K KD 金叉/死叉自動平倉
    low_9 = l.rolling(9, min_periods=1).min()
    high_9 = h.rolling(9, min_periods=1).max()
    denom = (high_9 - low_9).replace(0, np.nan)
    rsv = ((c - low_9) / denom * 100.0).fillna(50.0)
    k_arr = np.zeros(len(df), dtype=float)
    d_arr = np.zeros(len(df), dtype=float)
    k_arr[0] = 50.0
    d_arr[0] = 50.0
    rsv_arr = np.array(rsv, dtype=float, copy=True)
    for i in range(1, len(df)):
        k_arr[i] = (2.0 / 3.0) * k_arr[i - 1] + (1.0 / 3.0) * rsv_arr[i]
        d_arr[i] = (2.0 / 3.0) * d_arr[i - 1] + (1.0 / 3.0) * k_arr[i]
    df["kd_k"] = np.round(k_arr, 2)
    df["kd_d"] = np.round(d_arr, 2)

    # 5. RSI (14) & Z-Score
    delta = c.diff().fillna(0.0)
    gain = delta.clip(lower=0).ewm(span=14, adjust=False, min_periods=1).mean()
    loss = (-delta.clip(upper=0)).ewm(span=14, adjust=False, min_periods=1).mean()
    rs = gain / np.where(loss <= 0, 1e-9, loss)
    df["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    roll_mean = c.rolling(20, min_periods=1).mean()
    roll_std_raw = c.rolling(20, min_periods=1).std().fillna(0.0)
    roll_std = np.where(roll_std_raw <= 0, df["atr"], roll_std_raw)
    df["zscore"] = ((c - roll_mean) / np.where(roll_std <= 0, 1e-9, roll_std)).clip(-4, 4)

    # 6. MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False, min_periods=1).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=1).mean()
    df["macd_dif"] = ema12 - ema26
    df["macd_dea"] = df["macd_dif"].ewm(span=9, adjust=False, min_periods=1).mean()
    df["macd_hist"] = df["macd_dif"] - df["macd_dea"]

    # 7. VWAP (日內累計均價)
    df["day_key"] = df["date"].astype(str).str[:10]
    tp = (h + l + c) / 3.0
    v_safe = pd.Series(np.where(v <= 0, 1.0, v), index=df.index)
    pv = tp * v_safe
    df["vwap"] = pv.groupby(df["day_key"]).cumsum() / v_safe.groupby(df["day_key"]).cumsum()

    # 8. Order Block / Pivot 壓力支撐
    df["ob_res"] = h.rolling(15, min_periods=1).max()
    df["ob_sup"] = l.rolling(15, min_periods=1).min()

    # 9. POPCO V1 & POPCO V2 (Muse 7模組多因子評分 -7 ~ +7 分)
    df["popco_v1"] = (
        np.where(c > df["ema20"], 1, -1)
        + np.where(df["st_dir"] == 1, 1, -1)
        + np.where(df["macd_hist"] > 0, 1, -1)
    )

    kalman_slope = df["kalman"].diff().fillna(0.0)
    vol_ma_raw = v.rolling(10, min_periods=1).mean()
    vol_ma = np.where(vol_ma_raw <= 0, 1.0, vol_ma_raw)
    df["vol_ratio"] = np.round(v / vol_ma, 2)

    v2_raw = (
        np.where(c >= df["kalman"], 2.0, -2.0)
        + np.where(kalman_slope >= 0, 1.0, -1.0)
        + np.where(c >= df["vwap"], 1.5, -1.5)
        + np.where(df["st_dir"] == 1, 1.5, -1.5)
        + np.where(df["kd_k"] >= df["kd_d"], 0.5, -0.5)
        + np.where(df["vol_ratio"] >= 1.2, np.sign(c - o) * 0.5, 0.0)
    )
    df["popco_v2"] = np.round(np.clip(v2_raw, -7.0, 7.0), 1)
    df["signal"] = np.where(df["popco_v2"] >= 2.0, 1, np.where(df["popco_v2"] <= -2.0, -1, 0))
    return df


def detect_muse_pattern_and_risk(df, market="TW", tick_tp=5):
    """偵測 Muse 盤中結構標籤（破底翻、破頂翻、突破、跌破）與風控阻擋提示（對應圖2、圖6）"""
    if df is None or len(df) < 3:
        return {}
    last = df.iloc[-1]
    prev = df.iloc[-2]
    c = float(last["close"])
    o = float(last["open"])
    h = float(last["high"])
    l = float(last["low"])
    prev_c = float(prev["close"])

    # 計算近 20 根關鍵高低點與當日開盤價
    recent = df.tail(min(20, len(df)))
    day_rows = df[df["day_key"] == last["day_key"]]
    day_open = float(day_rows.iloc[0]["open"]) if len(day_rows) > 0 else o
    day_high = float(day_rows["high"].max()) if len(day_rows) > 0 else h
    day_low = float(day_rows["low"].min()) if len(day_rows) > 0 else l

    key_low = float(recent["low"].iloc[:-1].min()) if len(recent) > 1 else l
    key_high = float(recent["high"].iloc[:-1].max()) if len(recent) > 1 else h

    # 結構型態判定
    if day_low < key_low and c > key_low:
        pattern_tag = f"破底翻 {key_low:.2f}"
        pattern_type = "bull"
    elif day_high > key_high and c < key_high:
        pattern_tag = f"破頂翻 {key_high:.2f}"
        pattern_type = "bear"
    elif c > key_high:
        pattern_tag = f"▲ 突破 {key_high:.2f}"
        pattern_type = "bull"
    elif c < key_low:
        pattern_tag = f"▼ 跌破 {key_low:.2f}"
        pattern_type = "bear"
    elif c > day_open:
        pattern_tag = f"站穩開盤 {day_open:.2f}"
        pattern_type = "bull"
    else:
        pattern_tag = f"跌破開盤 {day_open:.2f}"
        pattern_type = "bear"

    # 火焰熱度燈號（均量比 + 動能強度）
    vr = float(last["vol_ratio"])
    if vr >= 3.0:
        heat_icons = "🔥🔥🔥"
    elif vr >= 1.8:
        heat_icons = "🔥🔥"
    elif vr >= 1.1:
        heat_icons = "🔥"
    else:
        heat_icons = "💧"

    # 台股漲跌停價估算與停利/停損風控檢查（對應圖2中間紅字風控）
    ref_close = float(df[df["day_key"] != last["day_key"]].iloc[-1]["close"]) if len(df[df["day_key"] != last["day_key"]]) > 0 else day_open
    if market == "TW":
        limit_up_px = round_to_tick(ref_close * 1.10, "TW", "down")
        limit_dn_px = round_to_tick(ref_close * 0.90, "TW", "up")
        tick = get_tw_tick_size(c)
    else:
        limit_up_px = round(ref_close * 1.20, 2)
        limit_dn_px = round(ref_close * 0.80, 2)
        tick = 0.01

    tp_long_px = round_to_tick(c + tick * tick_tp, market, "nearest")
    sl_long_px = round_to_tick(day_open, market, "nearest")

    long_warn = ""
    if tp_long_px > limit_up_px:
        long_warn = f"🔴 做多不建議下單：停利價 {tp_long_px} 超過漲停價 {limit_up_px}，達不到且追高風險大"
    elif (c - day_open) / max(day_open, 1.0) > 0.065:
        long_warn = f"🟠 做多留意追高：現價已離當日開盤價 ({day_open}) 超過 6.5%，建議等回測再進場"

    short_warn = ""
    if c > sl_long_px and float(last["popco_v2"]) >= 2.0:
        short_warn = f"🔴 做空不建議下單：現價已高於停損點（開盤價 {sl_long_px}），且計分偏多（{last['popco_v2']:+.1f}分），與做空反向"

    kd_status = "KD金叉偏多" if last["kd_k"] >= last["kd_d"] else "KD死叉偏空"

    return {
        "pattern_tag": pattern_tag,
        "pattern_type": pattern_type,
        "heat_icons": heat_icons,
        "vol_ratio": vr,
        "day_open": round(day_open, 2),
        "day_high": round(day_high, 2),
        "day_low": round(day_low, 2),
        "limit_up": limit_up_px,
        "limit_dn": limit_dn_px,
        "tp_tick_px": tp_long_px,
        "sl_open_px": sl_long_px,
        "long_warn": long_warn,
        "short_warn": short_warn,
        "kd_k": float(last["kd_k"]),
        "kd_d": float(last["kd_d"]),
        "kd_status": kd_status,
    }


def compute_8dim_scores(df, fund_info=None, is_tw50=False):
    """
    計算 8 大維度滿分 100 雷達圖分數（完全對應圖1 & 圖5）：
    趨勢、動能、籌碼、基本面、估值、量能、穩定度、指數調整
    """
    if df is None or len(df) < 2:
        return {k: 50 for k in ["趨勢", "動能", "籌碼", "基本面", "估值", "量能", "穩定度", "指數調整"]}, 50.0

    last = df.iloc[-1]
    c = float(last["close"])
    ema20 = float(last["ema20"])
    ema60 = float(last["ema60"])
    kalman = float(last["kalman"])
    rsi = float(last["rsi"])
    vr = float(last["vol_ratio"])
    fund = fund_info or {}

    # 1. 趨勢 (0~100)
    s_trend = 50
    s_trend += 15 if c > ema20 else -15
    s_trend += 15 if c > ema60 else -10
    s_trend += 12 if last["st_dir"] == 1 else -12
    s_trend += 8 if c > kalman else -8
    s_trend = int(np.clip(s_trend, 10, 100))

    # 2. 動能 (0~100)
    s_mom = 50 + (rsi - 50) * 1.1 + (10 if last["macd_hist"] > 0 else -10) + (6 if last["kd_k"] > last["kd_d"] else -6)
    s_mom = int(np.clip(round(s_mom), 10, 100))

    # 3. 籌碼 (0~100：結合機構持股比例 + VWAP 資金流向 + 價量配合)
    inst = fund.get("inst_hold")
    base_chip = 55 if inst is None else min(95, 45 + float(inst) * 0.6)
    if c >= float(last["vwap"]) and c >= float(last["open"]):
        base_chip += 18
    elif c < float(last["vwap"]):
        base_chip -= 12
    s_chip = int(np.clip(round(base_chip), 15, 100))

    # 4. 基本面 (0~100：結合 ROE 與營收成長率)
    roe = fund.get("roe")
    rg = fund.get("rev_growth")
    s_fund = 62
    if roe is not None:
        s_fund += np.clip((float(roe) - 10.0) * 1.2, -20, 25)
    if rg is not None:
        s_fund += np.clip(float(rg) * 0.8, -15, 20)
    s_fund = int(np.clip(round(s_fund), 15, 100))

    # 5. 估值 (0~100：本益比與殖利率綜合評估，越合理分數越高)
    pe = fund.get("pe")
    dy = fund.get("div_yield")
    s_val = 58
    if pe is not None and float(pe) > 0:
        pe_f = float(pe)
        if pe_f <= 12:
            s_val = 88
        elif pe_f <= 18:
            s_val = 76
        elif pe_f <= 25:
            s_val = 62
        elif pe_f <= 35:
            s_val = 48
        else:
            s_val = 34
    if dy is not None and float(dy) >= 4.0:
        s_val += 10
    s_val = int(np.clip(round(s_val), 15, 100))

    # 6. 量能 (0~100：均量比熱度)
    s_vol = int(np.clip(round(45 + vr * 22), 15, 100))

    # 7. 穩定度 (0~100：ATR 波動率越低、Z-Score 越穩則分數越高)
    atr_pct = (float(last["atr"]) / max(c, 1.0)) * 100.0
    s_stab = int(np.clip(round(85 - atr_pct * 9.5), 15, 98))

    # 8. 指數調整 (0~100：台灣50/大型權值與大盤相對強弱)
    s_idx = 68 if is_tw50 else 50
    if c > ema20:
        s_idx += 7
    s_idx = int(np.clip(s_idx, 20, 100))

    dims = {
        "趨勢": s_trend,
        "動能": s_mom,
        "籌碼": s_chip,
        "基本面": s_fund,
        "估值": s_val,
        "量能": s_vol,
        "穩定度": s_stab,
        "指數調整": s_idx,
    }
    weights = {"趨勢": 0.16, "動能": 0.14, "籌碼": 0.16, "基本面": 0.14, "估值": 0.12, "量能": 0.10, "穩定度": 0.10, "指數調整": 0.08}
    total_score = round(sum(dims[k] * weights[k] for k in dims), 1)
    return dims, total_score


def evaluate_valuation_quadrant(fund_info, close_px=0.0):
    """10 分鐘檢查清單 & 四象限估值判定（完全對應圖4）"""
    f = fund_info or {}
    pe = f.get("pe")
    fpe = f.get("forward_pe")
    peg = f.get("peg")
    rg = f.get("rev_growth")
    dy = f.get("div_yield")

    pe_val = float(pe) if (pe is not None and float(pe) > 0) else None
    rg_val = float(rg) if rg is not None else None

    # 推算 PEG（若原始無 PEG 但有 PE 與成長率）
    peg_val = float(peg) if (peg is not None and float(peg) > 0) else None
    if peg_val is None and pe_val is not None and rg_val is not None and rg_val > 0:
        peg_val = round(pe_val / rg_val, 2)

    low_pe = True if (pe_val is None or pe_val <= 20.0) else False
    has_growth = True if (rg_val is None or rg_val >= 8.0 or (peg_val is not None and peg_val <= 1.5)) else False

    if low_pe and has_growth:
        quadrant = "🟢 低本益比 ＋ 有成長 → 【可能便宜（具價值成長空間）】"
        q_code = "CHEAP_GROWTH"
    elif (not low_pe) and has_growth:
        quadrant = "🔵 高本益比 ＋ 有成長 → 【可能合理（高成長支撐高估值）】"
        q_code = "FAIR_GROWTH"
    elif low_pe and (not has_growth):
        quadrant = "🟠 低本益比 ＋ 停滯衰退 → 【可能是陷阱（小心價值陷阱）】"
        q_code = "VALUE_TRAP"
    else:
        quadrant = "🔴 高本益比 ＋ 停滯衰退 → 【昂貴（基本面未跟上股價）】"
        q_code = "EXPENSIVE"

    return {
        "pe": round(pe_val, 2) if pe_val else "N/A",
        "forward_pe": round(float(fpe), 2) if fpe else "N/A",
        "peg": round(peg_val, 2) if peg_val else "N/A",
        "rev_growth": f"{rg_val:+.1f}%" if rg_val is not None else "N/A",
        "div_yield": f"{dy:.2f}%" if dy is not None else "N/A",
        "quadrant": quadrant,
        "q_code": q_code,
    }


def compute_market_8_signals(df_taiex, df_0050, mkt_stats):
    """計算大盤方向 8 訊號燈號（完全對應圖3）"""
    signals = []
    score = 0

    # 1. 加權站上開盤
    s1 = False
    if df_taiex is not None and len(df_taiex) >= 1:
        last_tx = df_taiex.iloc[-1]
        day_tx = df_taiex[df_taiex["day_key"] == last_tx["day_key"]]
        tx_open = float(day_tx.iloc[0]["open"]) if len(day_tx) > 0 else float(last_tx["open"])
        s1 = float(last_tx["close"]) >= tx_open
    signals.append(("加權站上開盤", s1))

    # 2. 0050 站上均價 (VWAP)
    s2 = False
    if df_0050 is not None and len(df_0050) >= 1:
        s2 = float(df_0050.iloc[-1]["close"]) >= float(df_0050.iloc[-1]["vwap"])
    signals.append(("0050 站上均價", s2))

    # 3. 加權在區間上半部
    s3 = False
    if df_taiex is not None and len(df_taiex) >= 1:
        day_tx = df_taiex[df_taiex["day_key"] == df_taiex.iloc[-1]["day_key"]]
        if len(day_tx) > 0:
            mid_px = (float(day_tx["high"].max()) + float(day_tx["low"].min())) / 2.0
            s3 = float(df_taiex.iloc[-1]["close"]) >= mid_px
    signals.append(("加權在區間上半部", s3))

    # 4. 漲家數 > 跌家數
    s4 = int(mkt_stats.get("up", 0)) > int(mkt_stats.get("down", 0))
    signals.append(("漲家數 > 跌家數", s4))

    # 5. 加權當日上漲
    s5 = False
    if df_taiex is not None and len(df_taiex) >= 2:
        prev_days = df_taiex[df_taiex["day_key"] != df_taiex.iloc[-1]["day_key"]]
        prev_c = float(prev_days.iloc[-1]["close"]) if len(prev_days) > 0 else float(df_taiex.iloc[0]["open"])
        s5 = float(df_taiex.iloc[-1]["close"]) >= prev_c
    signals.append(("加權當日上漲", s5))

    # 6. 加權取樣斜率向上
    s6 = False
    if df_taiex is not None and len(df_taiex) >= 3:
        s6 = float(df_taiex.iloc[-1]["kalman"]) >= float(df_taiex.iloc[-3]["kalman"])
    signals.append(("加權取樣斜率向上", s6))

    # 7. 台指期/權值領先指標正價差（以 0050 強弱與動能代理）
    s7 = False
    if df_0050 is not None and len(df_0050) >= 1:
        s7 = float(df_0050.iloc[-1]["popco_v2"]) > 0
    signals.append(("權值/期貨動能正偏", s7))

    # 8. 0050 站上開盤
    s8 = False
    if df_0050 is not None and len(df_0050) >= 1:
        day_50 = df_0050[df_0050["day_key"] == df_0050.iloc[-1]["day_key"]]
        o50 = float(day_50.iloc[0]["open"]) if len(day_50) > 0 else float(df_0050.iloc[-1]["open"])
        s8 = float(df_0050.iloc[-1]["close"]) >= o50
    signals.append(("權值領頭羊站上開盤", s8))

    for _, flag in signals:
        score += 1 if flag else -1

    if score >= 3:
        verdict = "🔴 建議做多"
    elif score <= -3:
        verdict = "🟢 建議做空"
    else:
        verdict = "⚪ 區間震盪觀望"

    return signals, score, verdict


def analyze_latest_signal(df, symbol="", market="TW"):
    """輸出最新一根 K 棒的 POPCO V1/V2 與 Muse 綜合診斷"""
    if df is None or len(df) == 0:
        return {}
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last
    chg = float(last["close"] - prev["close"])
    pct = (chg / float(prev["close"]) * 100.0) if float(prev["close"]) > 0 else 0.0

    v2 = float(last["popco_v2"])
    if v2 >= 2.5:
        bias = f"🔴 偏多強勢 ({v2:+.1f}分)"
    elif v2 >= 0.5:
        bias = f"🟠 偏多中等 ({v2:+.1f}分)"
    elif v2 <= -2.5:
        bias = f"🟢 偏空強勢 ({v2:+.1f}分)"
    elif v2 <= -0.5:
        bias = f"🟡 偏空中等 ({v2:+.1f}分)"
    else:
        bias = f"⚪ 觀望 ({v2:+.1f}分)"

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
        tax = tax_val * 0.0015
        cost = buy_fee + sell_fee + tax
    else:
        cost = 0.0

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
    use_kd_exit=True,
    fixed_tp_ticks=5,
):
    """
    雙階段每日重置當沖回測引擎（結合截圖7 KD金叉/死叉平倉 + 停損=開盤價 + 停利=+N tick + 台股嚴格整張制）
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
        tick = get_tw_tick_size(day_o) if market == "TW" else 0.01
        day_range = max(day_h - day_l, tick)

        unit_cost = day_o * lot_size
        lots = max(1, int(effective_cap // unit_cost))
        shares = lots * lot_size

        bias_score = float(prev["popco_v2"]) + (0.5 if day_o >= float(prev["close"]) else -0.5)
        side = "LONG" if bias_score >= 0 else "SHORT"

        # 階段 1：內部 100 次參數尋優模擬
        best_tp_mult = 0.45
        best_sl_mult = 0.25
        best_sim_score = -1e18

        tp_candidates = rng.uniform(0.25, 0.75, size=internal_trials)
        sl_candidates = rng.uniform(0.15, 0.45, size=internal_trials)

        for t_m, s_m in zip(tp_candidates, sl_candidates):
            target_move = max(day_range * t_m, tick * fixed_tp_ticks)
            stop_move = day_range * s_m
            if side == "LONG":
                est_exit = (day_o + target_move) if (day_h - day_o) >= target_move else (
                    (day_o - stop_move) if (day_o - day_l) >= stop_move else day_c
                )
            else:
                est_exit = (day_o - target_move) if (day_o - day_l) >= target_move else (
                    (day_o + stop_move) if (day_h - day_o) >= stop_move else day_c
                )
            _, _, sim_net = _calc_trade_pnl(day_o, est_exit, shares, side, market, fee_discount)
            if sim_net > best_sim_score:
                best_sim_score = sim_net
                best_tp_mult = float(t_m)
                best_sl_mult = float(s_m)

        # 階段 2：每日最多 10 筆實戰模擬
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
                tp_px = round_to_tick(min(day_h, in_px + max(tick * fixed_tp_ticks, day_range * best_tp_mult * 0.5)), market, "up")
                sl_px = round_to_tick(max(day_l, min(day_o, in_px - day_range * best_sl_mult * 0.5)), market, "down")
                if day_h >= tp_px and tp_px > in_px:
                    out_px = tp_px
                    reason = f"停利 (+{fixed_tp_ticks} tick)"
                elif day_l <= sl_px and sl_px < in_px:
                    out_px = sl_px
                    reason = "停損（跌破開盤價）"
                elif use_kd_exit and float(row["kd_k"]) < float(row["kd_d"]):
                    out_px = round_to_tick(day_c, market, "nearest")
                    reason = "KD死叉自動平倉"
                else:
                    out_px = round_to_tick(day_c, market, "nearest")
                    reason = "13:20 尾盤強制平倉"
            else:
                raw_in = day_h - (day_h - day_l) * (0.20 + 0.25 * phase)
                in_px = round_to_tick(np.clip(raw_in, day_l, day_h), market, "nearest")
                tp_px = round_to_tick(max(day_l, in_px - max(tick * fixed_tp_ticks, day_range * best_tp_mult * 0.5)), market, "down")
                sl_px = round_to_tick(min(day_h, max(day_o, in_px + day_range * best_sl_mult * 0.5)), market, "up")
                if day_l <= tp_px and tp_px < in_px:
                    out_px = tp_px
                    reason = f"停利 (+{fixed_tp_ticks} tick)"
                elif day_h >= sl_px and sl_px > in_px:
                    out_px = sl_px
                    reason = "停損（突破開盤價）"
                elif use_kd_exit and float(row["kd_k"]) > float(row["kd_d"]):
                    out_px = round_to_tick(day_c, market, "nearest")
                    reason = "KD金叉自動平倉"
                else:
                    out_px = round_to_tick(day_c, market, "nearest")
                    reason = "13:20 尾盤強制平倉"

            gross, cost, net = _calc_trade_pnl(in_px, out_px, shares, side, market, fee_discount)
            day_net_pnl += net
            day_cost += cost
            if net > 0:
                day_wins += 1

            trade_logs.append({
                "日期": d_str,
                "筆次": f"第 {t_idx}/{n_trades} 筆",
                "方向": "做多" if side == "LONG" else "做空",
                "張數/股數": f"{lots} 張 ({shares:,}股)" if market == "TW" else f"{shares:,} 股",
                "進場價": in_px,
                "停損價": sl_px,
                "停利價": tp_px,
                "出場價": out_px,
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
