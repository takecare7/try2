import os
import re
import json
import requests
from datetime import datetime, timedelta, timezone

TW_TZ = timezone(timedelta(hours=8))
TWSE_MIS_URL = "https://twse.com.tw"
STATE_FILE = "alert_state.json"

BREAKOUT_PCT = 2.5     # 突破漲幅門檻 (%)
MIN_VOL_LOTS = 1500    # 最小成交張數

DISCORD_WEBHOOK = os.environ.get("DISCORD_WEBHOOK", "").strip()
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

def get_realtime_tw_hot_list() -> list:
    """同步抓取盤中即時「成交量前 25 強」＋「漲幅前 25 強」（含上市 TAI 與上櫃 TWO）"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    urls = [
        "https://yahoo.com",
        "https://yahoo.com",
        "https://yahoo.com",
        "https://yahoo.com"
    ]
    popular_etfs = {"0050", "0056", "00878", "00919", "00929", "00632R", "00712", "00680L"}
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
    return codes[:45] if len(codes) >= 10 else ["2330", "2317", "2454", "2382", "3231", "2603", "3017", "2303", "2881", "0050"]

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
    watchlist = get_realtime_tw_hot_list()
    print(f"[{now.strftime('%H:%M:%S')}] 雙榜即時掃描共 {len(watchlist)} 檔（爆量＋急漲）：{watchlist}")

    seen_codes = set()
    # 分批向證交所查詢即時報價（每次最多 25 檔避免網址過長）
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

            vwap = round((open_p + high_p + low_p + price * 2) / 5.0, 2)
            chg = ((price - prev_c) / prev_c) * 100

            if code not in state["orb_ranges"] or is_orb_forming:
                state["orb_ranges"][code] = {"high": high_p, "low": low_p}

            orb_h = state["orb_ranges"][code]["high"]
            orb_l = state["orb_ranges"][code]["low"]

            signals = []
            if not is_orb_forming and price > orb_h and price > open_p and vol >= MIN_VOL_LOTS:
                signals.append("🔥ORB開盤區間突破")
            if price > vwap and chg >= BREAKOUT_PCT and vol >= MIN_VOL_LOTS:
                signals.append("🟠帶量站上即時VWAP")

            if signals:
                sig_str = " / ".join(signals)
                alert_key = f"{code}_{sig_str}"
                if alert_key not in state["sent"]:
                    day_stop = round(min(vwap * 0.992, orb_l), 2)
                    day_target = round(price + (price - day_stop) * 1.5, 2)
                    msg = (
                        f"🚨 **【全市場雙榜突破】{code} {name}**\n"
                        f"• 訊號：{sig_str}\n"
                        f"• 現價：`{price}` 元 ({chg:+.2f}%)\n"
                        f"• 即時 VWAP：`{vwap}` ｜ ORB 高點：`{orb_h}`\n"
                        f"• 參考停利：`{day_target}` ｜ 參考停損：`{day_stop}`\n"
                        f"• 成交量：`{vol:,}` 張（{now.strftime('%H:%M')}）"
                    )
                    send_notify(msg)
                    state["sent"].append(alert_key)
                    print(f"已發送推播：{code} {name} -> {sig_str}")

    save_state(state)

if __name__ == "__main__":
    main()
