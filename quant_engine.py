from datetime import datetime, time, timedelta
import numpy as np
import pandas as pd
from quant_data import normalize_df


# ==========================================
# 1. 動態技術指標計算 (全小寫欄位標準)
# ==========================================
def compute_indicators(
    df: pd.DataFrame,
    mkt: str = "TW",
    tf: str = "1d",
    vm: int = 5,
    rs: int = 14,
    rb: float = 70.0,
    bbs: float = 2.0,
    ml: int = 20,
    stp: int = 10,
    stm: float = 3.0,
    pl: int = 5,
    mz: float = 2.0,
    ks: float = 0.01,
    kl: float = 0.1,
    *args,
    **kwargs,
) -> pd.DataFrame:
  df = normalize_df(df)
  if df is None or df.empty or "close" not in df.columns:
    return df

  close = df["close"]
  high = df["high"] if "high" in df.columns else close
  low = df["low"] if "low" in df.columns else close

  # 均線
  df["ma5"] = close.rolling(5).mean()
  df["ma10"] = close.rolling(10).mean()
  df["ma20"] = close.rolling(int(ml)).mean()
  df["ma60"] = close.rolling(60).mean()

  # RSI
  delta = close.diff()
  gain = (delta.where(delta > 0, 0)).rolling(int(rs)).mean()
  loss = (-delta.where(delta < 0, 0)).rolling(int(rs)).mean()
  rs_val = gain / loss.replace(0, np.nan)
  df["rsi"] = 100 - (100 / (1 + rs_val))
  df["rsi_overbought"] = df["rsi"] >= float(rb)

  # 布林通道 & Z-Score
  std_ml = close.rolling(int(ml)).std().replace(0, np.nan)
  df["bb_mid"] = df["ma20"]
  df["bb_upper"] = df["bb_mid"] + float(bbs) * std_ml
  df["bb_lower"] = df["bb_mid"] - float(bbs) * std_ml
  df["z_score"] = (close - df["ma20"]) / std_ml
  df["z_alert"] = df["z_score"].abs() >= float(mz)

  # MACD
  ema12 = close.ewm(span=12, adjust=False).mean()
  ema26 = close.ewm(span=26, adjust=False).mean()
  df["macd"] = ema12 - ema26
  df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
  df["macd_hist"] = df["macd"] - df["macd_signal"]

  # SuperTrend
  tr = pd.concat(
      [
          high - low,
          (high - close.shift(1)).abs(),
          (low - close.shift(1)).abs(),
      ],
      axis=1,
  ).max(axis=1)
  atr = tr.rolling(int(stp)).mean().bfill()
  hl2 = (high + low) / 2
  basic_upper = (hl2 + float(stm) * atr).copy()
  basic_lower = (hl2 - float(stm) * atr).copy()

  supertrend = np.zeros(len(df))
  direction = np.ones(len(df))
  for i in range(1, len(df)):
    if close.iloc[i] > basic_upper.iloc[i - 1]:
      direction[i] = 1
    elif close.iloc[i] < basic_lower.iloc[i - 1]:
      direction[i] = -1
    else:
      direction[i] = direction[i - 1]
      if direction[i] == 1 and basic_lower.iloc[i] < basic_lower.iloc[i - 1]:
        basic_lower.iloc[i] = basic_lower.iloc[i - 1]
      if direction[i] == -1 and basic_upper.iloc[i] > basic_upper.iloc[i - 1]:
        basic_upper.iloc[i] = basic_upper.iloc[i - 1]
    supertrend[i] = (
        basic_lower.iloc[i] if direction[i] == 1 else basic_upper.iloc[i]
    )

  df["supertrend"] = supertrend
  df["st_dir"] = direction

  # 成交量均線與即時 VWAP
  if "volume" in df.columns:
    df["vol_ma"] = df["volume"].rolling(int(vm)).mean()
    typical = (high + low + close) / 3
    cum_vol = df["volume"].cumsum().replace(0, np.nan)
    df["vwap"] = ((typical * df["volume"]).cumsum() / cum_vol).bfill()

  return df.bfill()


def compute_luxalgo_msb_ob(
    df: pd.DataFrame,
    pl: int = 5,
    mz: float = 2.0,
    mo: int = 3,
    *args,
    **kwargs,
):
  """計算 Pivot 轉折、結構突破 (MSB) 與訂單塊 (OB)，回傳: pdf, obs, msbs"""
  df = normalize_df(df)
  if df is None or df.empty:
    return df, [], []

  df = df.copy()
  swing_len = max(1, int(pl))
  max_obs = max(1, int(mo))

  df["pivot_high"] = np.nan
  df["pivot_low"] = np.nan

  if len(df) < swing_len * 2 + 1:
    return df, [], []

  highs = df["high"].values
  lows = df["low"].values
  closes = df["close"].values
  opens = df["open"].values
  dates = df.index

  pivots_high, pivots_low, obs, msbs = [], [], [], []

  for i in range(swing_len, len(df) - swing_len):
    if highs[i] == max(highs[i - swing_len : i + swing_len + 1]):
      pivots_high.append({"idx": i, "date": dates[i], "price": float(highs[i])})
      df.iloc[i, df.columns.get_loc("pivot_high")] = float(highs[i])
    if lows[i] == min(lows[i - swing_len : i + swing_len + 1]):
      pivots_low.append({"idx": i, "date": dates[i], "price": float(lows[i])})
      df.iloc[i, df.columns.get_loc("pivot_low")] = float(lows[i])

  for ph in pivots_high:
    p_idx, p_price = ph["idx"], ph["price"]
    for j in range(p_idx + 1, len(df)):
      if closes[j] > p_price:
        msbs.append({
            "idx": j,
            "date": dates[j],
            "price": p_price,
            "type": "Bullish MSB",
        })
        for k in range(j - 1, max(p_idx - 5, 0), -1):
          if closes[k] < opens[k]:
            obs.append({
                "start_date": dates[k],
                "end_date": dates[-1],
                "top": float(highs[k]),
                "bottom": float(lows[k]),
                "type": "Bullish OB",
                "bullish": True,
            })
            break
        break

  for pl_item in pivots_low:
    p_idx, p_price = pl_item["idx"], pl_item["price"]
    for j in range(p_idx + 1, len(df)):
      if closes[j] < p_price:
        msbs.append({
            "idx": j,
            "date": dates[j],
            "price": p_price,
            "type": "Bearish MSB",
        })
        for k in range(j - 1, max(p_idx - 5, 0), -1):
          if closes[k] > opens[k]:
            obs.append({
                "start_date": dates[k],
                "end_date": dates[-1],
                "top": float(highs[k]),
                "bottom": float(lows[k]),
                "type": "Bearish OB",
                "bullish": False,
            })
            break
        break

  return df, obs[-max_obs:], msbs[-max_obs:]


def compute_kalman_trend_levels(
    df: pd.DataFrame,
    ks: float = 0.01,
    kl: float = 0.1,
    *args,
    **kwargs,
):
  """計算 BigBeluga Kalman Trend Levels，回傳: pdf, kb"""
  df = normalize_df(df)
  if df is None or df.empty:
    return df, []

  df = df.copy()
  prices = df["close"].values
  n = len(prices)
  kalman = np.zeros(n)

  p_noise = max(1e-5, float(ks))
  m_noise = max(1e-4, float(kl))

  if n > 0:
    est = prices[0]
    err_est = 1.0
    for i in range(n):
      pred = est
      err_pred = err_est + p_noise
      gain = err_pred / (err_pred + m_noise)
      est = pred + gain * (prices[i] - pred)
      err_est = (1 - gain) * err_pred
      kalman[i] = est

  df["kalman_trend"] = kalman
  atr = (df["high"] - df["low"]).rolling(14).mean().bfill()
  df["kalman_upper"] = df["kalman_trend"] + 1.5 * atr
  df["kalman_lower"] = df["kalman_trend"] - 1.5 * atr

  kb = [
      {
          "level": float(df["kalman_upper"].iloc[-1]),
          "type": "Resistance",
          "label": "Kalman Upper",
      },
      {
          "level": float(df["kalman_trend"].iloc[-1]),
          "type": "Trend",
          "label": "Kalman Trend",
      },
      {
          "level": float(df["kalman_lower"].iloc[-1]),
          "type": "Support",
          "label": "Kalman Lower",
      },
  ]
  return df, kb


def analyze_full_strategy_consensus(
    df: pd.DataFrame, obs: list = None, msbs: list = None, *args, **kwargs
) -> dict:
  """全維度策略共識評分引擎"""
  if df is None or len(df) < 10:
    return {"score": 50, "signal": "資料不足", "reasons": ["K線筆數不足"]}

  lat = df.iloc[-1]
  close = float(lat["close"])
  score = 50
  reasons = []

  if "kalman_trend" in df.columns:
    if close > lat["kalman_trend"]:
      score += 15
      reasons.append("✅ 站穩 Kalman 趨勢線之上 (多方控盤)")
    else:
      score -= 15
      reasons.append("🔻 跌破 Kalman 趨勢線之下 (空方控盤)")

  if "st_dir" in df.columns:
    if lat["st_dir"] == 1:
      score += 10
      reasons.append("✅ SuperTrend 維持多頭趨勢")
    else:
      score -= 10
      reasons.append("🔻 SuperTrend 處於空頭趨勢")

  if "ma5" in df.columns and "ma20" in df.columns:
    if close > lat["ma5"] > lat["ma20"]:
      score += 10
      reasons.append("✅ 短中期均線多頭排列")
    elif close < lat["ma5"] < lat["ma20"]:
      score -= 10
      reasons.append("🔻 短中期均線空頭排列")

  if "rsi" in df.columns:
    rsi = float(lat["rsi"])
    if 55 <= rsi <= 75:
      score += 10
      reasons.append(f"✅ RSI({rsi:.1f}) 動能強勁")
    elif rsi > 80:
      score -= 5
      reasons.append(f"⚠️ RSI({rsi:.1f}) 短線過熱留意拉回")
    elif rsi < 30:
      score += 5
      reasons.append(f"💎 RSI({rsi:.1f}) 超賣區醞釀反彈")

  if msbs and len(msbs) > 0:
    last_msb = msbs[-1]
    if last_msb.get("type") == "Bullish MSB":
      score += 10
      reasons.append("🔥 近期觸發多頭結構突破 (Bullish MSB)")
    else:
      score -= 10
      reasons.append("❄️ 近期觸發空頭結構跌破 (Bearish MSB)")

  score = max(0, min(100, score))
  if score >= 70:
    signal = "強力做多"
  elif score >= 55:
    signal = "偏多操作"
  elif score <= 30:
    signal = "強力做空 / 避開"
  elif score <= 45:
    signal = "偏空觀望"
  else:
    signal = "區間震盪"

  return {"score": score, "signal": signal, "reasons": reasons}


def scan_realtime_swing_signals(
    stock_id: str, stock_name: str, df: pd.DataFrame, *args, **kwargs
) -> list:
  """全市場波段雷達掃描"""
  alerts = []
  if df is None or len(df) < 20:
    return alerts
  lat, prv = df.iloc[-1], df.iloc[-2]
  close = float(lat["close"])

  if "ma20" in df.columns and "vol_ma" in df.columns:
    if (
        prv["close"] <= prv["ma20"]
        and close > lat["ma20"]
        and lat["volume"] > lat["vol_ma"] * 1.5
    ):
      alerts.append({
          "stock_id": stock_id,
          "stock_name": stock_name,
          "signal": "波段帶量突破月線",
          "price": close,
          "msg": (
              f"🚀 [波段雷達] {stock_id} {stock_name} 帶量突破 20MA ({lat['ma20']:.2f})，量能放大 1.5 倍！"
          ),
      })

  if "z_score" in df.columns and lat["z_score"] <= -2.0:
    alerts.append({
        "stock_id": stock_id,
        "stock_name": stock_name,
        "signal": "負乖離極端低接",
        "price": close,
        "msg": (
            f"💎 [波段雷達] {stock_id} {stock_name} Z-Score 達 {lat['z_score']:.2f}，負乖離過大浮現買點！"
        ),
    })
  return alerts


# ==========================================
# 2. 開盤黃金 1 小時即時監控提醒引擎 (09:05~09:30 / 10:00)
# ==========================================
class RealtimeIntradayMonitor:

  def __init__(self, cooldown_minutes: int = 15):
    self.cooldowns = {}
    self.cooldown_minutes = cooldown_minutes

  def _can_alert(self, stock_id: str, sig: str) -> bool:
    key = f"{stock_id}_{sig}"
    now = datetime.now()
    if key in self.cooldowns and (now - self.cooldowns[key]) < timedelta(
        minutes=self.cooldown_minutes
    ):
      return False
    self.cooldowns[key] = now
    return True

  def scan_stock(
      self,
      stock_id: str,
      stock_name: str,
      df_1m: pd.DataFrame,
      prev_vol: float,
      vol_ratio_th: float = 0.40,
      big_order_wan: float = 1500.0,
      test_mode: bool = False,
  ) -> list:
    alerts = []
    df_1m = normalize_df(df_1m)
    if df_1m is None or len(df_1m) < 6 or prev_vol < 1000:
      return alerts

    cur_p = float(df_1m["close"].iloc[-1])
    if not (15.0 <= cur_p <= 1500.0):
      return alerts

    typical = (df_1m["high"] + df_1m["low"] + df_1m["close"]) / 3
    vwap = float(
        (typical * df_1m["volume"]).cumsum().iloc[-1]
        / max(1.0, df_1m["volume"].sum())
    )
    cum_vol = float(df_1m["volume"].sum())
    vol_ratio = cum_vol / prev_vol if prev_vol > 0 else 0

    first_5m_high = float(df_1m["high"].iloc[:5].max())
    first_5m_low = float(df_1m["low"].iloc[:5].min())
    open_p = float(df_1m["open"].iloc[0])
    gain_pct = (cur_p - open_p) / open_p if open_p > 0 else 0

    lat_vol = float(df_1m["volume"].iloc[-1])
    lat_amt_wan = (cur_p * lat_vol * 1000) / 10000.0  # 單位：萬台幣
    now_t = datetime.now().time()
    time_str = now_t.strftime("%H:%M:%S")

    # 1. 開盤半小時內 (09:05 ~ 09:30) 爆量突破/跌破 (測試模式不受時間限制)
    in_half_hr = (time(9, 5) <= now_t <= time(9, 30)) or test_mode
    if in_half_hr:
      if (
          vol_ratio >= vol_ratio_th
          and cur_p > first_5m_high
          and cur_p > vwap
      ):
        sig = "開盤半小時爆量起漲"
        if self._can_alert(stock_id, sig):
          alerts.append({
              "time": time_str,
              "code": stock_id,
              "name": stock_name,
              "action": "🟢 買進突破",
              "signal": sig,
              "price": cur_p,
              "vwap": round(vwap, 2),
              "detail": (
                  f"累積量達昨量 {vol_ratio:.1%}，突破早盤高點({first_5m_high:.2f})並站穩均價"
              ),
          })
      elif (
          vol_ratio >= vol_ratio_th
          and cur_p < first_5m_low
          and cur_p < vwap
      ):
        sig = "開盤半小時帶量下殺"
        if self._can_alert(stock_id, sig):
          alerts.append({
              "time": time_str,
              "code": stock_id,
              "name": stock_name,
              "action": "🔴 放空/停損",
              "signal": sig,
              "price": cur_p,
              "vwap": round(vwap, 2),
              "detail": (
                  f"累積量達昨量 {vol_ratio:.1%}，跌破早盤低點({first_5m_low:.2f})且壓在均價下"
              ),
          })

    # 2. 開盤 1 小時內 (09:05 ~ 10:00) 主力大單連續敲進/倒貨
    in_one_hr = (time(9, 5) <= now_t <= time(10, 0)) or test_mode
    if in_one_hr and lat_amt_wan >= big_order_wan:
      is_buy = cur_p >= vwap and cur_p >= float(df_1m["open"].iloc[-1])
      sig = "1小時內主力大單急拉" if is_buy else "1小時內主力大單倒貨"
      if self._can_alert(stock_id, sig):
        alerts.append({
            "time": time_str,
            "code": stock_id,
            "name": stock_name,
            "action": "🟢 大單敲進" if is_buy else "🔴 大單倒貨",
            "signal": sig,
            "price": cur_p,
            "vwap": round(vwap, 2),
            "detail": f"單分鐘成交金額爆出 {lat_amt_wan:,.0f} 萬台幣",
        })

    # 3. 高檔漲逾 5% 跌破 VWAP (隔日沖倒貨出場警告)
    if gain_pct >= 0.05 and cur_p < vwap:
      sig = "高檔跌破均價出場警告"
      if self._can_alert(stock_id, sig):
        alerts.append({
            "time": time_str,
            "code": stock_id,
            "name": stock_name,
            "action": "⚠️ 停利出場",
            "signal": sig,
            "price": cur_p,
            "vwap": round(vwap, 2),
            "detail": (
                f"早盤漲幅達 {gain_pct:.1%} 後跌破 VWAP({vwap:.2f})，留意主力倒貨"
            ),
        })

    return alerts
