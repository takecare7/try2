from datetime import datetime, time, timedelta
import numpy as np
import pandas as pd


# ==========================================
# 0. 資料欄位自動正規化 (解決 yfinance MultiIndex / 小寫欄位 KeyError)
# ==========================================
def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
  """自動攤平 MultiIndex 並統一將欄位名稱標準化為 Open, High, Low, Close, Volume"""
  if df is None or df.empty:
    return df

  df = df.copy()

  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

  col_map = {}
  for c in df.columns:
    c_str = str(c).strip().lower()
    if c_str in ["open", "開盤", "開盤價"]:
      col_map[c] = "Open"
    elif c_str in ["high", "最高", "最高價"]:
      col_map[c] = "High"
    elif c_str in ["low", "最低", "最低價"]:
      col_map[c] = "Low"
    elif c_str in ["close", "adj close", "收盤", "收盤價"]:
      if "Close" not in col_map.values():
        col_map[c] = "Close"
    elif c_str in ["volume", "vol", "成交量", "成交股數"]:
      col_map[c] = "Volume"

  df = df.rename(columns=col_map)
  df = df.loc[:, ~df.columns.duplicated()]

  for req in ["Open", "High", "Low", "Close"]:
    if req in df.columns:
      df[req] = pd.to_numeric(df[req], errors="coerce")

  if "Volume" in df.columns:
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0)

  return df


# ==========================================
# 1. 核心技術指標與策略計算 (完整對齊 app.py 解包格式)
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
  """計算動態參數技術指標：均線、RSI、布林通道、SuperTrend、Z-Score、MACD 與成交量均線"""
  df = _normalize_ohlcv(df)
  if df is None or df.empty or "Close" not in df.columns:
    return df

  close = df["Close"]
  high = df["High"] if "High" in df.columns else close
  low = df["Low"] if "Low" in df.columns else close

  # 1. 動態均線 (MA)
  df["MA5"] = close.rolling(5).mean()
  df["MA10"] = close.rolling(10).mean()
  df["MA20"] = close.rolling(int(ml)).mean()
  df["MA60"] = close.rolling(60).mean()

  # 2. 動態 RSI (rs: 週期, rb: 超買門檻)
  delta = close.diff()
  gain = (delta.where(delta > 0, 0)).rolling(int(rs)).mean()
  loss = (-delta.where(delta < 0, 0)).rolling(int(rs)).mean()
  rs_val = gain / loss.replace(0, np.nan)
  df["RSI"] = 100 - (100 / (1 + rs_val))
  df["RSI_Overbought"] = df["RSI"] >= float(rb)

  # 3. 動態布林通道 (ml: 週期, bbs: 標準差倍數)
  std_ml = close.rolling(int(ml)).std().replace(0, np.nan)
  df["BB_Mid"] = df["MA20"]
  df["BB_Upper"] = df["BB_Mid"] + float(bbs) * std_ml
  df["BB_Lower"] = df["BB_Mid"] - float(bbs) * std_ml

  # 4. 動態 Z-Score (ml: 週期, mz: Z-Score 警戒值)
  df["Z_Score"] = (close - df["MA20"]) / std_ml
  df["Z_Alert"] = df["Z_Score"].abs() >= float(mz)

  # 5. MACD (12, 26, 9)
  ema12 = close.ewm(span=12, adjust=False).mean()
  ema26 = close.ewm(span=26, adjust=False).mean()
  df["MACD"] = ema12 - ema26
  df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
  df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

  # 6. 動態 SuperTrend (stp: ATR週期, stm: 乘數)
  tr1 = high - low
  tr2 = (high - close.shift(1)).abs()
  tr3 = (low - close.shift(1)).abs()
  tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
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

  df["SuperTrend"] = supertrend
  df["ST_Dir"] = direction

  # 7. 動態成交量均線 (vm: 量能均線週期)
  if "Volume" in df.columns:
    df["Vol_MA5"] = df["Volume"].rolling(int(vm)).mean()
    df["Vol_MA"] = df["Vol_MA5"]

  return df.bfill()


def compute_luxalgo_msb_ob(
    df: pd.DataFrame,
    pl: int = 5,
    mz: float = 2.0,
    mo: int = 3,
    *args,
    **kwargs,
):
  """計算結構突破 (MSB)、訂單塊 (Order Block) 與 Pivot 轉折高低點

  回傳格式對齊: pdf, obs, msbs
  """
  df = _normalize_ohlcv(df)
  if (
      df is None
      or df.empty
      or not all(k in df.columns for k in ["Open", "High", "Low", "Close"])
  ):
    return df, [], []

  df = df.copy()
  swing_len = max(1, int(pl))
  max_obs = max(1, int(mo))

  df["Pivot_High"] = np.nan
  df["Pivot_Low"] = np.nan
  df["MSB_Bull"] = np.nan
  df["MSB_Bear"] = np.nan

  if len(df) < swing_len * 2 + 1:
    return df, [], []

  highs = df["High"].values
  lows = df["Low"].values
  closes = df["Close"].values
  opens = df["Open"].values
  dates = df.index

  pivots_high = []
  pivots_low = []
  obs = []
  msbs = []

  for i in range(swing_len, len(df) - swing_len):
    if highs[i] == max(highs[i - swing_len : i + swing_len + 1]):
      pivots_high.append({"idx": i, "date": dates[i], "price": float(highs[i])})
      df.iloc[i, df.columns.get_loc("Pivot_High")] = float(highs[i])
    if lows[i] == min(lows[i - swing_len : i + swing_len + 1]):
      pivots_low.append({"idx": i, "date": dates[i], "price": float(lows[i])})
      df.iloc[i, df.columns.get_loc("Pivot_Low")] = float(lows[i])

  for ph in pivots_high:
    p_idx = ph["idx"]
    p_price = ph["price"]
    for j in range(p_idx + 1, len(df)):
      if closes[j] > p_price:
        msbs.append({
            "idx": j,
            "date": dates[j],
            "price": p_price,
            "type": "Bullish MSB",
        })
        df.iloc[j, df.columns.get_loc("MSB_Bull")] = p_price
        for k in range(j - 1, max(p_idx - 5, 0), -1):
          if closes[k] < opens[k]:
            obs.append({
                "start_idx": k,
                "end_idx": len(df) - 1,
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
    p_idx = pl_item["idx"]
    p_price = pl_item["price"]
    for j in range(p_idx + 1, len(df)):
      if closes[j] < p_price:
        msbs.append({
            "idx": j,
            "date": dates[j],
            "price": p_price,
            "type": "Bearish MSB",
        })
        df.iloc[j, df.columns.get_loc("MSB_Bear")] = p_price
        for k in range(j - 1, max(p_idx - 5, 0), -1):
          if closes[k] > opens[k]:
            obs.append({
                "start_idx": k,
                "end_idx": len(df) - 1,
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
  """計算 BigBeluga 風格 Kalman Trend Levels 趨勢線與動態支撐壓力

  回傳格式對齊: pdf, kb
  """
  df = _normalize_ohlcv(df)
  if df is None or df.empty or "Close" not in df.columns:
    return df, []

  df = df.copy()
  prices = df["Close"].values
  n = len(prices)
  kalman = np.zeros(n)

  process_noise = max(1e-5, float(ks))
  measurement_noise = max(1e-4, float(kl))

  if n > 0:
    est = prices[0]
    err_est = 1.0
    for i in range(n):
      pred = est
      err_pred = err_est + process_noise
      gain = err_pred / (err_pred + measurement_noise)
      est = pred + gain * (prices[i] - pred)
      err_est = (1 - gain) * err_pred
      kalman[i] = est

  df["Kalman_Trend"] = kalman
  atr = (df["High"] - df["Low"]).rolling(14).mean().bfill()
  df["Kalman_Upper"] = df["Kalman_Trend"] + 1.5 * atr
  df["Kalman_Lower"] = df["Kalman_Trend"] - 1.5 * atr

  # 建立 Kalman 關鍵支撐壓力水平線 (供圖表繪製水平箱體或線段)
  kb = []
  if n >= 5:
    latest_k = float(df["Kalman_Trend"].iloc[-1])
    latest_u = float(df["Kalman_Upper"].iloc[-1])
    latest_l = float(df["Kalman_Lower"].iloc[-1])
    kb = [
        {"level": latest_u, "type": "Resistance", "label": "Kalman Upper"},
        {"level": latest_k, "type": "Trend", "label": "Kalman Trend"},
        {"level": latest_l, "type": "Support", "label": "Kalman Lower"},
    ]

  return df, kb


def analyze_full_strategy_consensus(
    df: pd.DataFrame, struct_data: dict = None, *args, **kwargs
) -> dict:
  """整合均線、Kalman趨勢、RSI、Z-Score與MSB結構的多空共識評分"""
  df = _normalize_ohlcv(df)
  if df is None or len(df) < 20 or "Close" not in df.columns:
    return {"score": 50, "signal": "資料不足", "reasons": []}

  latest = df.iloc[-1]
  close = float(latest["Close"])
  score = 50
  reasons = []

  if "Kalman_Trend" in df.columns:
    if close > latest["Kalman_Trend"]:
      score += 15
      reasons.append("站穩 Kalman 趨勢線之上 (偏多)")
    else:
      score -= 15
      reasons.append("跌破 Kalman 趨勢線之下 (偏空)")

  if "ST_Dir" in df.columns:
    if latest["ST_Dir"] == 1:
      score += 10
      reasons.append("SuperTrend 維持多頭趨勢")
    else:
      score -= 10
      reasons.append("SuperTrend 處於空頭趨勢")

  if "MA5" in df.columns and "MA20" in df.columns:
    if close > latest["MA5"] > latest["MA20"]:
      score += 10
      reasons.append("短中期均線多頭排列")
    elif close < latest["MA5"] < latest["MA20"]:
      score -= 10
      reasons.append("短中期均線空頭排列")

  if "RSI" in df.columns:
    rsi = float(latest["RSI"])
    if 55 <= rsi <= 75:
      score += 10
      reasons.append(f"RSI({rsi:.1f}) 處於強勢多頭區間")
    elif rsi > 80:
      score -= 5
      reasons.append(f"RSI({rsi:.1f}) 短線過熱留意拉回")
    elif rsi < 30:
      score += 5
      reasons.append(f"RSI({rsi:.1f}) 超賣區醞釀反彈")

  if isinstance(struct_data, dict) and struct_data.get("msbs"):
    last_msb = struct_data["msbs"][-1]
    if last_msb["type"] == "Bullish MSB":
      score += 10
      reasons.append("近期出現多頭結構突破 (Bullish MSB)")
    else:
      score -= 10
      reasons.append("近期出現空頭結構跌破 (Bearish MSB)")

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
  """波段籌碼與技術面雷達掃描 (供全市場波段監控呼叫)"""
  df = _normalize_ohlcv(df)
  alerts = []
  if df is None or len(df) < 20 or "Close" not in df.columns:
    return alerts

  latest = df.iloc[-1]
  prev = df.iloc[-2]
  close = float(latest["Close"])

  if "MA20" in df.columns and "Vol_MA5" in df.columns:
    if (
        prev["Close"] <= prev["MA20"]
        and close > latest["MA20"]
        and latest["Volume"] > latest["Vol_MA5"] * 1.5
    ):
      alerts.append({
          "stock_id": stock_id,
          "stock_name": stock_name,
          "signal": "波段帶量突破月線",
          "price": close,
          "msg": (
              f"🚀 [波段雷達] {stock_id} {stock_name} 帶量突破 20MA ({latest['MA20']:.2f})，成交量達均量 1.5 倍以上！"
          ),
      })

  if "Z_Score" in df.columns and latest["Z_Score"] <= -2.0:
    alerts.append({
        "stock_id": stock_id,
        "stock_name": stock_name,
        "signal": "負乖離過大波段佈局",
        "price": close,
        "msg": (
            f"💎 [波段雷達] {stock_id} {stock_name} Z-Score 達 {latest['Z_Score']:.2f}，負乖離極端值出現低接機會！"
        ),
    })

  return alerts


# ==========================================
# 2. 盤中開盤黃金 1 小時即時監控引擎
# ==========================================
class QuantEngine:

  def __init__(self):
    self.alert_cooldowns = {}
    self.cooldown_minutes = 15

  def _can_trigger_alert(self, stock_id: str, signal_type: str) -> bool:
    key = f"{stock_id}_{signal_type}"
    now = datetime.now()
    if key in self.alert_cooldowns:
      if now - self.alert_cooldowns[key] < timedelta(
          minutes=self.cooldown_minutes
      ):
        return False
    self.alert_cooldowns[key] = now
    return True

  def calculate_vwap(self, df: pd.DataFrame) -> pd.Series:
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    cum_vol = df["Volume"].cumsum().replace(0, np.nan)
    vwap = (typical_price * df["Volume"]).cumsum() / cum_vol
    return vwap.bfill()

  def scan_realtime_intraday_signals(
      self,
      stock_id: str,
      stock_name: str,
      df_1m: pd.DataFrame,
      prev_day_vol: float,
      current_time: time = None,
  ) -> list:
    alerts = []
    df_1m = _normalize_ohlcv(df_1m)

    if df_1m is None or len(df_1m) < 6 or "Close" not in df_1m.columns:
      return alerts

    if prev_day_vol < 1500:
      return alerts

    current_price = float(df_1m["Close"].iloc[-1])
    if not (15.0 <= current_price <= 1000.0):
      return alerts

    now_t = current_time if current_time is not None else datetime.now().time()

    df_1m["VWAP"] = self.calculate_vwap(df_1m)
    vwap = float(df_1m["VWAP"].iloc[-1])
    cum_vol = float(df_1m["Volume"].sum())
    vol_ratio = cum_vol / prev_day_vol if prev_day_vol > 0 else 0

    first_5m_high = float(df_1m["High"].iloc[:5].max())
    first_5m_low = float(df_1m["Low"].iloc[:5].min())
    open_price = float(df_1m["Open"].iloc[0])

    latest_vol = float(df_1m["Volume"].iloc[-1])
    latest_amount = current_price * latest_vol * 1000
    gain_pct = (
        (current_price - open_price) / open_price if open_price > 0 else 0
    )

    # 訊號 A：開盤半小時內 (09:05 ~ 09:30) 爆量突破/跌破
    if time(9, 5) <= now_t <= time(9, 30):
      if (
          vol_ratio >= 0.40
          and current_price > first_5m_high
          and current_price > vwap
      ):
        sig_name = "早盤半小時爆量起漲"
        if self._can_trigger_alert(stock_id, sig_name):
          alerts.append({
              "time": now_t.strftime("%H:%M:%S"),
              "stock_id": stock_id,
              "stock_name": stock_name,
              "type": "BUY",
              "signal": sig_name,
              "price": current_price,
              "vwap": round(vwap, 2),
              "msg": (
                  f"🔥 [{sig_name}] {stock_id} {stock_name} 現價:{current_price} |"
                  f" 累積量已達昨量 {vol_ratio:.1%}，突破早盤高點({first_5m_high})並站穩均價線！"
              ),
          })

      elif (
          vol_ratio >= 0.40
          and current_price < first_5m_low
          and current_price < vwap
      ):
        sig_name = "早盤半小時帶量下殺"
        if self._can_trigger_alert(stock_id, sig_name):
          alerts.append({
              "time": now_t.strftime("%H:%M:%S"),
              "stock_id": stock_id,
              "stock_name": stock_name,
              "type": "SELL",
              "signal": sig_name,
              "price": current_price,
              "vwap": round(vwap, 2),
              "msg": (
                  f"❄️ [{sig_name}] {stock_id} {stock_name} 現價:{current_price} |"
                  f" 累積量已達昨量 {vol_ratio:.1%}，跌破早盤低點({first_5m_low})且壓在均價線下！"
              ),
          })

    # 訊號 B：開盤 1 小時內 (09:05 ~ 10:00) 主力大單連續敲進/倒貨
    if time(9, 5) <= now_t <= time(10, 0):
      if latest_amount >= 15_000_000:
        is_bullish = current_price >= vwap and current_price >= float(
            df_1m["Open"].iloc[-1]
        )
        sig_name = "主力大單急拉買進" if is_bullish else "主力大單急殺倒貨"
        if self._can_trigger_alert(stock_id, sig_name):
          alerts.append({
              "time": now_t.strftime("%H:%M:%S"),
              "stock_id": stock_id,
              "stock_name": stock_name,
              "type": "BUY" if is_bullish else "SELL",
              "signal": sig_name,
              "price": current_price,
              "vwap": round(vwap, 2),
              "msg": (
                  f"⚡ [{sig_name}] {stock_id} {stock_name} 單分鐘爆出"
                  f" {latest_amount/10000:.0f} 萬大單，現價:{current_price} (VWAP:{vwap:.2f})"
              ),
          })

    # 訊號 C：全時段高檔爆量轉弱 (停利/出場警告)
    if gain_pct >= 0.05 and current_price < vwap:
      sig_name = "高檔跌破均價出場警告"
      if self._can_trigger_alert(stock_id, sig_name):
        alerts.append({
            "time": now_t.strftime("%H:%M:%S"),
            "stock_id": stock_id,
            "stock_name": stock_name,
            "type": "EXIT",
            "signal": sig_name,
            "price": current_price,
            "vwap": round(vwap, 2),
            "msg": (
                f"⚠️ [{sig_name}] {stock_id} {stock_name} 漲幅逾 {gain_pct:.1%}"
                f" 但跌破均價線({vwap:.2f})，慎防隔日沖主力倒貨！"
            ),
        })

    # 訊號 D：10:00 後量縮回測 VWAP 不破 (二次安全上車點)
    if now_t > time(10, 0) and gain_pct >= 0.02:
      avg_vol_1m = df_1m["Volume"].mean()
      near_vwap = abs(current_price - vwap) / vwap <= 0.005
      is_shrink_vol = latest_vol <= (avg_vol_1m * 0.35)
      is_green_k = current_price > float(df_1m["Open"].iloc[-1])

      if near_vwap and is_shrink_vol and is_green_k:
        sig_name = "量縮回測均價二次進場"
        if self._can_trigger_alert(stock_id, sig_name):
          alerts.append({
              "time": now_t.strftime("%H:%M:%S"),
              "stock_id": stock_id,
              "stock_name": stock_name,
              "type": "BUY",
              "signal": sig_name,
              "price": current_price,
              "vwap": round(vwap, 2),
              "msg": (
                  f"🎯 [{sig_name}] {stock_id} {stock_name} 量縮回測 VWAP({vwap:.2f})"
                  f" 獲支撐轉紅，現價:{current_price}"
              ),
          })

    return alerts
