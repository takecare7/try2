import pandas as pd
import numpy as np


class DayTradeReplaySimulator:
    def __init__(self, initial_capital: float = 100000.0, fee_discount: float = 0.28, is_etf: bool = False):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.fee_discount = fee_discount
        self.tax_rate = 0.001 if is_etf else 0.0015  # 現股當沖稅減半 0.15%，ETF 0.1%
        self.position_lots = 0  # 持有張數 (1張 = 1000股，嚴格禁止零股)
        self.avg_cost = 0.0
        self.trade_log = []
        self.internal_sim_count = 0   # 階段一：內部推演筆數 (上限 100)
        self.official_exec_count = 0  # 階段二：正式模擬執行筆數 (上限 10)

    def calc_max_affordable_lots(self, price: float) -> int:
        """計算當前資金可買進之最大整張數（含預留買進手續費）"""
        if price <= 0:
            return 0
        cost_per_lot = price * 1000 * (1 + 0.001425 * self.fee_discount)
        return int(self.cash // cost_per_lot)

    def calc_fee(self, amount: float) -> int:
        """計算單邊手續費（最低 20 元）"""
        raw_fee = amount * 0.001425 * self.fee_discount
        return max(20, int(round(raw_fee)))

    def calc_tax(self, amount: float) -> int:
        """計算賣出當沖證交稅（無條件捨去至整數）"""
        return int(amount * self.tax_rate)

    def execute_market_buy(self, time_str: str, ask1_price: float, lots: int = 1, reason: str = "手動/策略買進") -> tuple[bool, str]:
        """以賣一價 (Ask1) 市價買進整張"""
        if self.official_exec_count >= 10:
            return False, "已達單日正式執行上限 (10 筆)"
        if lots < 1:
            return False, "台股整張限制：至少需買進 1 張 (1,000 股)"

        trade_val = ask1_price * 1000 * lots
        buy_fee = self.calc_fee(trade_val)
        total_outflow = trade_val + buy_fee

        if self.cash < total_outflow:
            return False, f"資金不足（需 {total_outflow:,.0f} 元，可用 {self.cash:,.0f} 元）"

        total_shares_before = self.position_lots * 1000
        total_cost_before = self.avg_cost * total_shares_before
        new_total_shares = total_shares_before + (lots * 1000)

        self.avg_cost = (total_cost_before + total_outflow) / new_total_shares
        self.position_lots += lots
        self.cash -= total_outflow
        self.official_exec_count += 1

        self.trade_log.append({
            "時間": time_str,
            "動作": f"買進 {lots} 張",
            "成交價": ask1_price,
            "手續費": buy_fee,
            "證交稅": 0,
            "單筆淨損益": 0,
            "原因": reason
        })
        return True, f"買進 {lots} 張 @ {ask1_price}"

    def execute_market_sell(self, time_str: str, bid1_price: float, lots: int = None, reason: str = "手動/策略平倉") -> tuple[bool, str]:
        """以買一價 (Bid1) 市價賣出平倉"""
        if self.position_lots <= 0:
            return False, "目前無庫存部位可賣出"
        sell_lots = self.position_lots if lots is None else min(lots, self.position_lots)

        trade_val = bid1_price * 1000 * sell_lots
        sell_fee = self.calc_fee(trade_val)
        sell_tax = self.calc_tax(trade_val)
        net_inflow = trade_val - sell_fee - sell_tax

        cost_basis = self.avg_cost * 1000 * sell_lots
        realized_pnl = int(round(net_inflow - cost_basis))

        self.cash += net_inflow
        self.position_lots -= sell_lots
        if self.position_lots == 0:
            self.avg_cost = 0.0

        self.trade_log.append({
            "時間": time_str,
            "動作": f"賣出 {sell_lots} 張",
            "成交價": bid1_price,
            "手續費": sell_fee,
            "證交稅": sell_tax,
            "單筆淨損益": realized_pnl,
            "原因": reason
        })
        return True, f"賣出 {sell_lots} 張 @ {bid1_price}，淨損益 {realized_pnl:+,d} 元"

    def run_internal_strategy_scan(self, df_book: pd.DataFrame, max_scans: int = 100) -> dict:
        """
        階段一：內部高速推演（最多 100 次參數組合），尋找當日最佳量價突破進場訊號
        保留現有 POPCO V2 量能動能邏輯，不更動主系統模型
        """
        if df_book.empty:
            return {"best_vol_mult": 2.0, "best_tp": 0.015, "best_sl": 0.008, "est_win_rate": 0.0}

        best_score = -999999
        best_params = {"best_vol_mult": 2.5, "best_tp": 0.012, "best_sl": 0.006, "est_win_rate": 0.0}

        vol_grid = np.linspace(1.5, 4.0, 10)
        tp_grid = np.linspace(0.008, 0.025, 10)  # 10 x 10 = 100 次內部推演

        avg_vol = df_book["volume"].rolling(20, min_periods=1).mean()
        prices = df_book["price"].values
        vols = df_book["volume"].values
        types = df_book["tick_type"].values
        round_trip_cost_rate = (0.001425 * self.fee_discount * 2) + self.tax_rate

        scans = 0
        for v_mult in vol_grid:
            for tp in tp_grid:
                if scans >= max_scans:
                    break
                scans += 1
                sl = tp * 0.5
                sim_pnl = 0
                wins = 0
                trades = 0
                in_pos = False
                entry_p = 0.0

                for i in range(20, len(prices) - 1):
                    if not in_pos:
                        if types[i] == "外盤" and vols[i] > avg_vol.iloc[i] * v_mult:
                            entry_p = prices[i]
                            in_pos = True
                    else:
                        ret = (prices[i] - entry_p) / entry_p
                        if ret >= tp or ret <= -sl or i == len(prices) - 2:
                            net = (prices[i] - entry_p) * 1000 - (entry_p * 1000 * round_trip_cost_rate)
                            sim_pnl += net
                            if net > 0:
                                wins += 1
                            trades += 1
                            in_pos = False
                            if trades >= 10:
                                break

                if trades > 0 and sim_pnl > best_score:
                    best_score = sim_pnl
                    best_params = {
                        "best_vol_mult": round(float(v_mult), 2),
                        "best_tp": round(float(tp), 4),
                        "best_sl": round(float(sl), 4),
                        "est_win_rate": round(wins / trades * 100, 1),
                    }

        self.internal_sim_count = scans
        return best_params
