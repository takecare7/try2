from datetime import datetime, time, timedelta
import numpy as np
import pandas as pd


class QuantEngine:

  def __init__(self):
    # 記錄訊號冷卻時間，格式: {"2330_早盤半小時爆量起漲": datetime}
    self.alert_cooldowns = {}
    self.cooldown_minutes = 15

  def _can_trigger_alert(self, stock_id: str, signal_type: str) -> bool:
    """防洗版機制：同一檔股票的相同訊號在 15 分鐘內不重複觸發"""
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
    """計算當日即時成交均價 (VWAP)"""
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    cum_vol = df["Volume"].cumsum()
    # 避免除以零
    cum_vol = cum_vol.replace(0, np.nan)
    vwap = (typical_price * df["Volume"]).cumsum() / cum_vol
    return vwap.bfill()

  def calculate_kalman_levels(
      self, df: pd.DataFrame, process_noise=0.01, measurement_noise=0.1
  ) -> pd.Series:
    """計算簡化版 Kalman Filter 趨勢線 (供日K或分K趨勢過濾)"""
    prices = df["Close"].values
    n = len(prices)
    kalman = np.zeros(n)
    if n == 0:
      return pd.Series(kalman, index=df.index)

    est = prices[0]
    err_est = 1.0
    for i in range(n):
      pred = est
      err_pred = err_est + process_noise
      gain = err_pred / (err_pred + measurement_noise)
      est = pred + gain * (prices[i] - pred)
      err_est = (1 - gain) * err_pred
      kalman[i] = est
    return pd.Series(kalman, index=df.index)

  def scan_realtime_intraday_signals(
      self,
      stock_id: str,
      stock_name: str,
      df_1m: pd.DataFrame,
      prev_day_vol: float,
      current_time: time = None,
  ) -> list:
    """盤中即時監控主引擎 (開盤半小時、1小時內大量進出點偵測)

    :param stock_id: 股票代號
    :param stock_name: 股票名稱
    :param df_1m: 當日 1 分鐘 K 線 DataFrame (需含 Open, High, Low, Close, Volume，單位：張)
    :param prev_day_vol: 昨日總成交量 (張)
    :param current_time: 當前時間 (測試回測時可手動傳入，實盤預設抓系統時間)
    :return: 觸發的提醒訊息列表 (list of dict)
    """
    alerts = []

    # 1. 基礎資料與流動性防呆過濾
    if df_1m is None or len(df_1m) < 6:
      return alerts  # 09:05 前不發訊號，過濾集合競價雜訊

    if prev_day_vol < 1500:
      return alerts  # 排除昨日成交量低於 1,500 張的冷門股

    current_price = float(df_1m["Close"].iloc[-1])
    if not (15.0 <= current_price <= 1000.0):
      return alerts  # 排除低於15元(跳動過大)或高於1000元(單張本金過高)標的

    now_t = current_time if current_time is not None else datetime.now().time()

    # 2. 計算盤中關鍵數據
    df_1m = df_1m.copy()
    df_1m["VWAP"] = self.calculate_vwap(df_1m)
    vwap = float(df_1m["VWAP"].iloc[-1])
    cum_vol = float(df_1m["Volume"].sum())
    vol_ratio = cum_vol / prev_day_vol if prev_day_vol > 0 else 0

    # 開盤前 5 分鐘 (09:00 ~ 09:05) 高低點基準
    first_5m_high = float(df_1m["High"].iloc[:5].max())
    first_5m_low = float(df_1m["Low"].iloc[:5].min())
    open_price = float(df_1m["Open"].iloc[0])

    # 單分鐘最新成交金額 (台幣：股價 * 張數 * 1000)
    latest_vol = float(df_1m["Volume"].iloc[-1])
    latest_amount = current_price * latest_vol * 1000
    gain_pct = (
        (current_price - open_price) / open_price if open_price > 0 else 0
    )

    # ==========================================
    # 訊號 A：開盤半小時內 (09:05 ~ 09:30) 爆量突破/跌破
    # ==========================================
    if time(9, 5) <= now_t <= time(9, 30):
      # A1. 早盤爆量起漲 (做多進場點)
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

      # A2. 早盤帶量下殺 (做空/停損點)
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

    # ==========================================
    # 訊號 B：開盤 1 小時內 (09:05 ~ 10:00) 主力大單連續敲進/倒貨
    # ==========================================
    if time(9, 5) <= now_t <= time(10, 0):
      # 單分鐘成交金額 >= 1,500 萬台幣 (代表連續多筆 500 萬以上大單敲進)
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

    # ==========================================
    # 訊號 C：全時段高檔爆量轉弱 (停利/出場警告)
    # ==========================================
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

    # ==========================================
    # 訊號 D：10:00 後量縮回測 VWAP 不破 (二次安全上車點)
    # ==========================================
    if now_t > time(10, 0) and gain_pct >= 0.02:
      avg_vol_1m = df_1m["Volume"].mean()
      # 股價貼近 VWAP (誤差 0.5% 內) 且當前量縮至早盤均量的 35% 以下，且收紅K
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
