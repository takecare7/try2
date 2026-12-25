import os
import re
import json
import math
import requests
from datetime import datetime, timedelta, timezone

TW_TZ = timezone(timedelta(hours=8))
TWSE_MIS_URL = "https://twse.com.tw"
STATE_FILE = "alert_state.json"

# ==========================================
# 1. 自選當沖金額與 V3.0 勝率防呆預設參數
# (也可直接在 GitHub Secrets 設定 MAX_BUDGET_TWD 覆蓋，免改程式碼)
# ==========================================
DEFAULT_BUDGET_TWD = 20000.0   # 預設當沖可用本金 (新台幣 20,000 元)
STRICT_LOT_RULE = True         # 開啟防呆：台股強制以「1 張 (1,000 股)」計算，買不起 1 張絕對不推播
BREAKOUT_PCT = 2.0             # 突破漲幅門檻 (%)
MAX_OPEN_GAP_PCT = 4.5         # 開盤跳空上限 (%)，超過視為開高過熱、防呆略過避免接刀
MIN_VOL_LOTS = 1500            # 最小成交張數濾網 (確保流動性，避免滑價無法平倉)
FEE_DISCOUNT = 0.28            # 券商電子下單手續費折數 (預設 2.8 折)
MIN_FEE_TWD = 20               # 單筆最低手續費 (元)

# 讀取 GitHub Secrets 設定
env_budget = os.environ.get("MAX_BUDGET_TWD", "").strip()
MAX_BUDGET_TWD = float(env_budget) if env_budget.replace(".", "", 1).isdigit() else DEFAULT_BUDGET_TWD

DISCORD_WEBHOOK = os.environ.get("DISCORD_WEBHOOK", "").strip()
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

def get_realtime_tw_hot_list() -> list:
    """動態抓取盤中即時「成交量前 25 強」＋「漲幅前 25 強」（含上市 TAI 與上櫃 TWO）＋ 小資低價熱門池"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    urls = [
        "https://yahoo.com",
        "https://yahoo.com",
        "https://yahoo.com",
        "https://yahoo.com"
    ]
    popular_etfs = {"0050", "0056", "00878", "00919", "00929", "00632R", "00712", "00680L", "00940", "00939"}
    # 內建高流動性低價當沖觀察池（確保小資預算 1.5萬~3萬 也有充足候選標的）
    low_price_backup = ["2888", "2883", "2887", "2884", "2002", "2609", "2615", "00940", "00878", "2344", "2409", "3481", "2324", "2353"]

    codes = []
    for url in urls:
        try:
            res = requests.get(url, headers=headers, timeout=8)
            found = re.findall(r'/quote/(\d{4,6})\.TW', res.text)
            for c in found:
                if c not in codes and (not c.startswith("00") or c in popular_etfs):
                    codes.append(c)
        except Exception:
            pass

    for backup_c in low_price_backup:
        if backup_c not in codes:
            codes.append(backup_c)

    return codes[:60]

def load_state(today_str: str) -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if data.get("date") == today_str:
                    return data
        except Exception:
            pass
    return {"date": today_str, "orb_ranges": {}, "sent": []}

def save_state(state: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

def send_notify(msg: str):
    if DISCORD_WEBHOOK.startswith("http"):
        try:
            requests.post(DISCORD_WEBHOOK, json={"content": msg}, timeout=8)
        except Exception as e:
            print("Discord 發送失敗:", e)
    if TG_BOT_TOKEN and TG_CHAT_ID:
        try:
            url = f"https://telegram.org{TG_BOT_TOKEN}/sendMessage"
            requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg}, timeout=8)
        except Exception as e:
            print("Telegram 發送失敗:", e)

def calc_estimated_net_profit(entry_p: float, target_p: float, lots: int) -> int:
    """精算整張達標停利後的實拿淨獲利（已扣除買賣手續費與 0.15% 當沖證交稅）"""
    shares = lots * 1000
    buy_amt = entry_p * shares
    sell_amt = target_p * shares
    buy_fee = max(math.floor(buy_amt * 0.001425 * FEE_DISCOUNT), MIN_FEE_TWD)
    sell_fee = max(math.floor(sell_amt * 0.001425 * FEE_DISCOUNT), MIN_FEE_TWD)
    tax = math.floor(sell_amt * 0.0015)
    return int(round((sell_amt - buy_amt) - buy_fee - sell_fee - tax))

def main():
    now = datetime.now(TW_TZ)
    today_str = now.strftime("%Y-%m-%d")

    is_trading_time = (
        (now.hour == 9 and now.minute >= 0) or
        (10 <= now.hour <= 12) or
        (now.hour == 13 and now.minute <= 35)
    )
    if not is_trading_time and os.environ.get("FORCE_RUN") != "true":
        print("非台股盤中時段，略過掃描。")
        return

    state = load_state(today_str)
    is_orb_forming = (now.hour == 9 and now.minute <= 15)
    # V3.0 黃金進場窗口：09:15 ~ 11:00（避開 11:00 後午盤量縮緩跌）
    is_golden_window = (
        (now.hour == 9 and now.minute > 15) or
        (now.hour == 10) or
        (now.hour == 11 and now.minute == 0) or
        (os.environ.get("FORCE_RUN") == "true")
    )

    watchlist = get_realtime_tw_hot_list()
    print(f"[{now.strftime('%H:%M:%S')}] 啟動資金防呆掃描｜可用本金：{int(MAX_BUDGET_TWD):,} 元｜候選池：{len(watchlist)} 檔")

    seen_codes = set()
    affordable_checked = 0
    blocked_over_budget = 0

    for i in range(0, len(watchlist), 25):
        batch = watchlist[i:i+25]
        ex_ch = "|".join([f"tse_{s}.tw|otc_{s}.tw" for s in batch])
        try:
            res = requests.get(TWSE_MIS_URL, params={"ex_ch": ex_ch, "json": "1", "delay": "0"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=10).json()
        except Exception as e:
            print("證交所 API 讀取失敗:", e)
            continue

        for item in res.get("msgArray", []):
            code = item.get("c", "")
            if not code or code in seen_codes:
                continue
            seen_codes.add(code)

            name = item.get("n", "")
            z, y, o, h, l, v = item.get("z", "-"), item.get("y", "0"), item.get("o", "-"), item.get("h", "-"), item.get("l", "-"), item.get("v", "0")
            if z in ("-", "") or y in ("-", "0"):
                continue

            price, prev_c = float(z), float(y)
            open_p = float(o) if o not in ("-", "") else price
            high_p = float(h) if h not in ("-", "") else price
            low_p = float(l) if l not in ("-", "") else price
            vol = int(float(v)) if v not in ("-", "") else 0

            # === 防呆第一關：整張資金預算過濾 ===
            one_lot_cost = price * 1000.0
            affordable_lots = int(MAX_BUDGET_TWD // one_lot_cost)
            if STRICT_LOT_RULE and affordable_lots < 1:
                blocked_over_budget += 1
                continue

            affordable_checked += 1
            vwap = round((open_p + high_p + low_p + price * 2) / 5.0, 2)
            chg = ((price - prev_c) / prev_c) * 100
            open_gap_pct = ((open_p - prev_c) / prev_c) * 100

            if code not in state["orb_ranges"] or is_orb_forming:
                state["orb_ranges"][code] = {"high": high_p, "low": low_p}

            orb_h = state["orb_ranges"][code]["high"]

            # === 防呆第二關：V3.0 趨勢、跳空防追高與黃金時段過濾 ===
            if not is_golden_window:
                continue
            if open_gap_pct >= MAX_OPEN_GAP_PCT:
                continue
            if vol < MIN_VOL_LOTS or price <= vwap or price <= prev_c:
                continue

            signals = []
            if price > orb_h and price > open_p:
                signals.append("🔥V3.0 ORB強勢突破")
            if chg >= BREAKOUT_PCT:
                signals.append("🟠V3.0 站穩VWAP動能")

            if signals:
                sig_str = " / ".join(signals)
                alert_key = f"{code}_{sig_str}"
                if alert_key not in state["sent"]:
                    be_trigger = round(price * 1.008, 2)
                    day_target = round(price * 1.018, 2)
                    day_stop = round(max(vwap * 0.994, price * 0.990), 2)
                    est_profit = calc_estimated_net_profit(price, day_target, affordable_lots)

                    # 若扣完稅費淨獲利低於 50 元（價差太小不划算），防呆略過
                    if est_profit < 50:
                        continue

                    msg = (
                        f"🚨 **【V3.0 預算內當沖快訊】{code} {name}**\n"
                        f"• 資金檢核：本金 `{int(MAX_BUDGET_TWD):,}` 元 ➔ 可買 **`{affordable_lots}` 張**（1張成本 `{int(round(one_lot_cost)):,}` 元）\n"
                        f"• 觸發訊號：{sig_str}\n"
                        f"• 最新現價：`{price}` 元 ({chg:+.2f}%)｜即時 VWAP：`{vwap}`\n"
                        f"• 🛡️ 保本啟動：`{be_trigger}` (+0.8% 停損上移至成本)\n"
                        f"• 🎯 目標停利：`{day_target}` (+1.8%，預估實拿 **`+{est_profit:,}` 元**)\n"
                        f"• 🛑 嚴控停損：`{day_stop}` (-1.0%)｜成交量：`{vol:,}` 張（{now.strftime('%H:%M')}）"
                    )
                    send_notify(msg)
                    state["sent"].append(alert_key)
                    print(f"已發送推播：{code} {name} (可買{affordable_lots}張, 預估獲利+{est_profit}元)")

    print(f"掃描結束：通過預算檢核 {affordable_checked} 檔，防呆攔截超額高價股 {blocked_over_budget} 檔。")
    save_state(state)

if __name__ == "__main__":
    main()
