import numpy as np
import pandas as pd

def calc_kalman(series, length=20):
    n = len(series)
    est = np.zeros(n)
    err_est = 1.0
    err_meas = length * 0.1
    q = 0.01
    est[0] = series.iloc[0]
    for i in range(1, n):
        pred = est[i - 1]
        err_pred = err_est + q
        kg = err_pred / (err_pred + err_meas)
        est[i] = pred + kg * (series.iloc[i] - pred)
        err_est = (1 - kg) * err_pred
    return pd.Series(est, index=series.index)

def add_indicators(df, kalman_len=20, pivot_len=5, z_len=20):
    df = df.copy()
    # 1. Kalman Trend Levels [BigBeluga 邏輯]
    df['Kalman'] = calc_kalman(df['Close'], kalman_len)
    df['Kalman_Trend'] = np.where(df['Close'] > df['Kalman'], 1, -1)
    tr = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['Close'].shift(1)), abs(df['Low'] - df['Close'].shift(1))))
    atr = pd.Series(tr, index=df.index).rolling(14).mean().bfill()
    df['Kalman_Upper'] = df['Kalman'] + atr * 1.5
    df['Kalman_Lower'] = df['Kalman'] - atr * 1.5

    # 2. Pivot 支撐壓力
    df['Pivot_High'] = df['High'].rolling(pivot_len * 2 + 1, center=True).max()
    df['Pivot_Low'] = df['Low'].rolling(pivot_len * 2 + 1, center=True).min()

    # 3. Order Block (OB 訂單塊)
    df['Bull_OB'] = np.where((df['Close'].shift(1) < df['Open'].shift(1)) & (df['Close'] > df['High'].shift(1)), df['Low'].shift(1), np.nan)
    df['Bull_OB'] = df['Bull_OB'].ffill()
    df['Bear_OB'] = np.where((df['Close'].shift(1) > df['Open'].shift(1)) & (df['Close'] < df['Low'].shift(1)), df['High'].shift(1), np.nan)
    df['Bear_OB'] = df['Bear_OB'].ffill()

    # 4. Z-Score 動能偏離度
    mean = df['Close'].rolling(z_len).mean()
    std = df['Close'].rolling(z_len).std().replace(0, np.nan)
    df['Z_Score'] = ((df['Close'] - mean) / std).fillna(0)
    return df

def simulate_weekly_reset(df, mode="當沖", weekly_cap=100000):
    """每週重置 10 萬台幣本金回測（含台股手續費與當沖減半證交稅）"""
    if len(df) < 25:
        return pd.DataFrame(), {}
    df = add_indicators(df)
    df['YearWeek'] = df.index.to_series().dt.strftime('%Y-%U')
    fee_rate = 0.001425 * 0.6
    tax_rate = 0.0015 if mode == "當沖" else 0.003

    trades = []
    curr_week = None
    cash = weekly_cap

    for i in range(20, len(df) - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        wk = row['YearWeek']
        if wk != curr_week:
            curr_week = wk
            cash = weekly_cap  # 每週一重置 10 萬本金

        # 進場條件：Kalman 多頭趨勢 + Z-Score > 0.5 + 站上支撐
        if row['Kalman_Trend'] == 1 and row['Z_Score'] > 0.5 and row['Close'] > row['Bull_OB']:
            entry_p = next_row['Open']
            shares = int(cash // (entry_p * 1000)) * 1000
            if shares == 0 and cash >= entry_p * 100:  # 支援零股交易（如高價股或 ETF）
                shares = int(cash // entry_p)
            if shares > 0:
                exit_p = next_row['Close'] if mode == "當沖" else df.iloc[min(i + 2, len(df) - 1)]['Close']
                cost = entry_p * shares * (1 + fee_rate)
                rev = exit_p * shares * (1 - fee_rate - tax_rate)
                pnl = rev - cost
                cash += pnl
                trades.append({
                    "日期": next_row.name.strftime('%Y-%m-%d'),
                    "週別": wk,
                    "股數": shares,
                    "進場價": round(entry_p, 2),
                    "出場價": round(exit_p, 2),
                    "單筆損益": round(pnl, 0),
                    "當週餘額": round(cash, 0)
                })

    res_df = pd.DataFrame(trades)
    if res_df.empty:
        return res_df, {"總交易次數": 0, "勝率": "0%", "累積總損益": 0}
    win_rate = (res_df['單筆損益'] > 0).mean() * 100
    summary = {
        "總交易次數": len(res_df),
        "勝率": f"{win_rate:.1f}%",
        "累積總損益": int(res_df['單筆損益'].sum())
    }
    return res_df, summary
