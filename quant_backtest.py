import numpy as np
import pandas as pd
from quant_data import fetch_kline_data


def run_weekly_reset_backtest(
    symbols: list,
    initial_capital: float = 100000.0,
    mode: str = "當沖",
    fee_discount: float = 0.28,
) -> tuple:
  """每週 10 萬元資金重置回測引擎 (自動計入台股手續費與當沖證交稅減半 0.15%)"""
  records = []
  weekly_capital = initial_capital
  total_net_pnl = 0.0

  # 交易成本設定
  buy_fee_rate = 0.001425 * fee_discount
  sell_fee_rate = 0.001425 * fee_discount
  tax_rate = 0.0015 if mode == "當沖" else 0.0030

  for sym in symbols[:6]:
    df = fetch_kline_data(sym, mkt="TW", tf="1d", period="3mo")
    if df is None or len(df) < 10:
      continue

    for i in range(1, len(df)):
      date_obj = df.index[i]
      # 每週一重置本金為 100,000 元
      if hasattr(date_obj, "weekday") and date_obj.weekday() == 0:
        weekly_capital = initial_capital

      open_p = float(df["open"].iloc[i])
      close_p = float(df["close"].iloc[i])
      prev_close = float(df["close"].iloc[i - 1])
      prev_ma5 = (
          float(df["close"].iloc[max(0, i - 5) : i].mean())
          if i >= 5
          else prev_close
      )

      # 進場條件：前一日收盤站上 5 日線，當日開盤順勢進場
      if prev_close > prev_ma5 and open_p > 0:
        shares = int(weekly_capital // open_p)
        if shares < 100:  # 至少買進 100 股零股
          continue

        exit_p = (
            close_p
            if mode == "當沖"
            else float(df["open"].iloc[min(i + 1, len(df) - 1)])
        )
        buy_cost = shares * open_p * (1 + buy_fee_rate)
        sell_rev = shares * exit_p * (1 - sell_fee_rate - tax_rate)
        net_pnl = sell_rev - buy_cost

        weekly_capital += net_pnl
        total_net_pnl += net_pnl

        records.append({
            "日期": str(date_obj)[:10],
            "標的": sym,
            "模式": mode,
            "買進價": round(open_p, 2),
            "賣出價": round(exit_p, 2),
            "股數": shares,
            "淨損益(元)": round(net_pnl, 0),
            "當週剩餘資金": round(weekly_capital, 0),
        })

  res_df = pd.DataFrame(records)
  if not res_df.empty:
    res_df = res_df.sort_values(by="日期", ascending=False).reset_index(
        drop=True
    )
    win_rate = (res_df["淨損益(元)"] > 0).mean() * 100
  else:
    win_rate = 0.0

  summary = {
      "total_trades": len(res_df),
      "total_pnl": round(total_net_pnl, 0),
      "win_rate": round(win_rate, 1),
  }
  return res_df, summary
