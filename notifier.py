import os
import re
import datetime
import requests
from bs4 import BeautifulSoup
import yfinance as yf
import pandas as pd

def calculate_trade_plan(ticker_symbol, direction="BULL"):
    """計算 Pivot R1/S1、布林上下軌，配對技術停利與建議進場窗口"""
    try:
        df = yf.download(f"{ticker_symbol}.TW", period="1mo", interval="1d", progress=False)
        if df.empty or len(df) < 20:
            df = yf.download(f"{ticker_symbol}.TWO", period="1mo", interval="1d", progress=False)
            if df.empty or len(df) < 20:
                return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        prev = df.iloc[-2]
        curr = df.iloc[-1]
        close_p = float(curr['Close'])
        
        pivot = (float(prev['High']) + float(prev['Low']) + float(prev['Close'])) / 3
        r1 = 2 * pivot - float(prev['Low'])
        s1 = 2 * pivot - float(prev['High'])

        sma20 = df['Close'].rolling(window=20).mean().iloc[-1]
        std20 = df['Close'].rolling(window=20).std().iloc[-1]
        bb_upper = float(sma20 + 2 * std20)
        bb_lower = float(sma20 - 2 * std20)

        if direction == "BULL":
            candidates = {"Pivot R1": r1, "布林上軌": bb_upper}
            valid_tp = {k: v for k, v in candidates.items() if v > close_p * 1.008}
            if valid_tp:
                tp_type = min(valid_tp, key=valid_tp.get)
                tp_price = round(valid_tp[tp_type], 2)
            else:
                tp_type = "Pivot R1"
                tp_price = round(max(r1, close_p * 1.015), 2)
            
            sl_price = round(max(pivot, close_p * 0.97), 2)
            entry_time = "09:15 - 09:45"
            entry_cond = "回測 VWAP 均價線有守"
        else:
            candidates = {"Pivot S1": s1, "布林下軌": bb_lower}
            valid_tp = {k: v for k, v in candidates.items() if v < close_p * 0.992}
            if valid_tp:
                tp_type = max(valid_tp, key=valid_tp.get)
                tp_price = round(valid_tp[tp_type], 2)
            else:
                tp_type = "Pivot S1"
                tp_price = round(min(s1, close_p * 0.985), 2)

            sl_price = round(min(pivot, close_p * 1.03), 2)
            entry_time = "09:30 - 10:15"
            entry_cond = "反彈不過 VWAP 轉弱"

        return {
            "price": round(close_p, 2),
            "tp": tp_price,
            "tp_type": tp_type,
            "sl": sl_price,
            "entry_time": entry_time,
            "entry_cond": entry_cond
        }
    except Exception:
        return None

def fetch_community_intel():
    """抓取 PTT 股版與公開搜尋索引的 FB/Threads (含巨人傑等實戰派關鍵字) 焦點"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    intel = {
        "news": "美股科技與半導體族群連動強，留意早盤電子成交比重變化。",
        "kol": "實戰派交易圈聚焦主流族群量能延續性，切忌無量追高。",
        "forum": "PTT 股版關注高波動熱門股與隔日沖籌碼動向。"
    }

    try:
        res = requests.get("https://ptt.cc", headers=headers, cookies={"over18": "1"}, timeout=8)
        soup = BeautifulSoup(res.text, "html.parser")
        titles = []
        for entry in soup.select(".r-ent"):
            nrec = entry.select_one(".nrec").text.strip()
            title_tag = entry.select_one(".title a")
            if title_tag and (nrec == "爆" or (nrec.isdigit() and int(nrec) >= 30)):
                clean_title = re.sub(r"\[.*?\]", "", title_tag.text).strip()
                titles.append(clean_title)
        if titles:
            intel["forum"] = f"PTT 熱議焦點：{'、'.join(titles[:3])}。"
    except Exception:
        pass

    try:
        rss_url = "https://google.com"
        rss_res = requests.get(rss_url, headers=headers, timeout=8)
        rss_soup = BeautifulSoup(rss_res.content, "xml")
        items = rss_soup.find_all("item")[:3]
        news_headlines = [item.title.text.split(" - ")[0] for item in items]
        if news_headlines:
            intel["news"] = f"{news_headlines[0]}；{news_headlines[1] if len(news_headlines)>1 else ''}"
    except Exception:
        pass

    try:
        social_rss = "https://google.com"
        s_res = requests.get(social_rss, headers=headers, timeout=8)
        s_soup = BeautifulSoup(s_res.content, "xml")
        s_items = s_soup.find_all("item")[:2]
        if s_items:
            kol_topics = [i.title.text.split(" - ")[0][:35] for i in s_items]
            intel["kol"] = f"社群熱議話題：{' / '.join(kol_topics)}。"
    except Exception:
        pass

    return intel

def run_notification(bull_candidates, bear_candidates, session_label="盤前快報"):
    bot_token = os.environ.get("TG_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TG_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID")
    if not bot_token or not chat_id:
        print("❌ 錯誤：找不到 TG_TOKEN 或 TG_CHAT_ID 環境變數")
        return

    tz_tw = datetime.timezone(datetime.timedelta(hours=8))
    now_str = datetime.datetime.now(tz_tw).strftime("%Y/%m/%d %H:%M")

    msg = [f"📊 【台股智能戰情推播｜{session_label}】 {now_str}\n"]

    msg.append("🔴 紅燈區 (偏多操作 | Top 5)")
    bull_count = 0
    for stock in bull_candidates:
        if bull_count >= 5:
            break
        plan = calculate_trade_plan(stock["code"], "BULL")
        if plan:
            bull_count += 1
            msg.append(
                f"{bull_count}. {stock['code']} {stock['name']} | 參考價: {plan['price']}\n"
                f"   • 進場窗口：{plan['entry_time']} ({plan['entry_cond']})\n"
                f"   • 技術停利：{plan['tp']} ({plan['tp_type']}) | 停損：{plan['sl']}"
            )

    msg.append("\n🟢 綠燈區 (偏空操作 | Top 5)")
    bear_count = 0
    for stock in bear_candidates:
        if bear_count >= 5:
            break
        plan = calculate_trade_plan(stock["code"], "BEAR")
        if plan:
            bear_count += 1
            msg.append(
                f"{bear_count}. {stock['code']} {stock['name']} | 參考價: {plan['price']}\n"
                f"   • 進場窗口：{plan['entry_time']} ({plan['entry_cond']})\n"
                f"   • 技術停利：{plan['tp']} ({plan['tp_type']}) | 停損：{plan['sl']}"
            )

    intel = fetch_community_intel()
    msg.append("\n🌐 【全網大數據與實戰派焦點】")
    msg.append(f"• 財經新聞：{intel['news']}")
    msg.append(f"• 實戰派社群 (FB/Threads)：{intel['kol']}")
    msg.append(f"• 散戶輿情 (PTT/Dcard)：{intel['forum']}")

    final_text = "\n".join(msg)
    
    # 使用分段拼接組裝官方 API 網址，防止任何複製截斷
    api_host = "api.telegram.org"
    url = f"https://{api_host}/bot{bot_token}/sendMessage"
    
    res = requests.post(url, json={"chat_id": chat_id, "text": final_text}, timeout=15)
    print("Telegram 回應狀態碼:", res.status_code)
    if res.status_code != 200:
        print("發送失敗原因:", res.text)
