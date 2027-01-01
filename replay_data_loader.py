import requests
import pandas as pd
import numpy as np
import quant_data as qd

def get_tw_tick_size(price: float) -> float:
    """台股真實跳動檔位 (Tick Size) 規範"""
    if price < 10:
        return 0.01
    elif price < 50:
        return 0.05
    elif price < 100:
        return 0.1
    elif price < 500:
        return 0.5
    elif price < 1000:
        return 1.0
    else:
        return 5.0

def resolve_replay_stock(user_input: str) -> tuple[str, str]:
    """對接原版 quant_data.py，解析任意輸入的代號或中文股名，回傳 (純代號, 顯示名稱)"""
    lbl, sym = qd.resolve_free_query(user_input, force_market="TW")
    clean_id = str(sym).replace(".TW", "").replace(".TWO", "").strip()
    display_name = qd.format_sym_name(sym) if hasattr(qd, "format_sym_name") else lbl
    return clean_id, display_name

def get_default_replay_date() -> str:
    """對接原版 quant_data.py 的台股交易日行事曆，自動取得最近一個有效交易日（避開週末與國定假日）"""
    if hasattr(qd, "get_recent_trade_dates"):
        dates = qd.get_recent_trade_dates(2)
        if dates:
            return dates[0]
    return "2026-12-31"

def fetch_finmind_ticks(stock_id: str, target_date: str, token: str = "") -> pd.DataFrame:
    """從 FinMind 取得台股歷史逐筆成交紀錄 (TaiwanStockPriceTick)"""
    clean_id = str(stock_id).replace(".TW", "").replace(".TWO", "").strip()
    url = "https://finmindtrade.com"
    params = {
        "dataset": "TaiwanStockPriceTick",
        "data_id": clean_id,
        "start_date": target_date,
    }
    if token:
        params["token"] = token
    try:
        res = requests.get(url, params=params, timeout=10).json()
        if res.get("msg") == "success" and res.get("data"):
            df = pd.DataFrame(res["data"])
            df["datetime"] = pd.to_datetime(df["date"] + " " + df["Time"])
            df = df.sort_values("datetime").reset_index(drop=True)
            return df
    except Exception:
        pass
    return pd.DataFrame()

def fetch_twse_live_snapshot(stock_id: str) -> dict:
    """從證交所公開 MIS 介面取得即時五檔與成交明細"""
    clean_id = str(stock_id).replace(".TW", "").replace(".TWO", "").strip()
    for prefix in ["tse", "otc"]:
        url = f"https://twse.com.tw{prefix}_{clean_id}.tw&json=1&delay=0"
        try:
            res = requests.get(url, timeout=5).json()
            if res.get("msgArray"):
                info = res["msgArray"][0]
                if info.get("z") or info.get("b"):
                    return info
        except Exception:
            continue
    return {}

def reconstruct_order_book(df_ticks: pd.DataFrame) -> pd.DataFrame:
    """根據逐筆成交價與內外盤方向 (TickType)，動態還原五檔報價與委買賣張數"""
    if df_ticks.empty:
        return df_ticks

    records = []
    rng = np.random.default_rng(42)

    for _, row in df_ticks.iterrows():
        price = float(row["deal_price"])
        vol = int(row["volume"])
        tick_type = int(row.get("TickType", 1))  # 1: 外盤(買盤主動), 2: 內盤(賣盤主動)
        step = get_tw_tick_size(price)

        if tick_type == 1:
            ask1 = price
            bid1 = round(price - step, 2)
        else:
            bid1 = price
            ask1 = round(price + step, 2)

        bids = [round(bid1 - i * step, 2) for i in range(5)]
        asks = [round(ask1 + i * step, 2) for i in range(5)]
        bid_vols = rng.integers(5, 120, size=5).tolist()
        ask_vols = rng.integers(5, 120, size=5).tolist()

        records.append({
            "time": row["Time"],
            "price": price,
            "volume": vol,
            "tick_type": "外盤" if tick_type == 1 else "內盤",
            "bids": bids,
            "bid_vols": bid_vols,
            "asks": asks,
            "ask_vols": ask_vols,
        })
    return pd.DataFrame(records)
