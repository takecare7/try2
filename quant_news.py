import urllib.request
import urllib.parse
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
import yfinance as yf

TW_TZ = timezone(timedelta(hours=8))


def _translate_to_zh_tw(text: str) -> str:
    if not text:
        return ""
    zh_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    if zh_chars / max(1, len(text)) > 0.2:
        return text
    try:
        q = urllib.parse.quote(text)
        url = f"https://googleapis.com{q}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        translated = "".join(part[0] for part in data[0] if part[0])
        return f"{translated} ({text})" if translated else text
    except Exception:
        return text


def _format_tw_time(raw_dt_str: str) -> str:
    if not raw_dt_str:
        return datetime.now(TW_TZ).strftime("%m-%d %H:%M")
    try:
        dt = parsedate_to_datetime(raw_dt_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(TW_TZ).strftime("%m-%d %H:%M")
    except Exception:
        try:
            dt = datetime.fromisoformat(raw_dt_str.replace("Z", "+00:00"))
            return dt.astimezone(TW_TZ).strftime("%m-%d %H:%M")
        except Exception:
            return datetime.now(TW_TZ).strftime("%m-%d %H:%M")


def _predict_impact(title: str):
    bull_strong = [
        "大買", "飆漲", "漲停", "創高", "大增", "暴衝", "強勢突破", "噴出", "超預期",
        "庫藏股", "主動式etf", "瘋搶", "狂掃", "調升目標價", "滿載", "供不應求",
        "surge", "soar", "rally", "beat", "record high", "bullish", "buyback", "upgrade"
    ]
    bull_mild = [
        "買超", "利多", "看旺", "加碼", "受惠", "成長", "回溫", "翻紅", "走高",
        "補漲", "轉強", "擴產", "訂單", "優於預期", "反彈",
        "gain", "rise", "up", "growth", "buy", "outperform", "rebound"
    ]
    bear_strong = [
        "重挫", "暴跌", "跌停", "大賣", "崩跌", "砍單", "衰退", "恐慌",
        "下調財測", "違約", "虧損擴大", "停工",
        "plunge", "crash", "tumble", "bearish", "slump", "miss", "downgrade"
    ]
    bear_mild = [
        "賣超", "利空", "跌破", "下修", "疲弱", "震盪走低", "回檔", "警告",
        "調節", "獲利了結", "觀望", "承壓", "庫存調整",
        "drop", "fall", "down", "cut", "warn", "sell", "weak"
    ]

    t_low = title.lower()
    sc = 0
    for k in bull_strong:
        if k in t_low:
            sc += 20
    for k in bull_mild:
        if k in t_low:
            sc += 10
    for k in bear_strong:
        if k in t_low:
            sc -= 20
    for k in bear_mild:
        if k in t_low:
            sc -= 10

    if sc >= 20:
        return "🔴 強烈做多利多", sc
    elif sc > 0:
        return "🔴 偏多正面影響", sc
    elif sc <= -20:
        return "🟢 強烈偏空利空", sc
    elif sc < 0:
        return "🟢 偏空負面影響", sc
    else:
        return "⚪ 中性盤整觀望", 0


def _parse_rss(url, cat_label, source_default, limit=10):
    rows = []
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/rss+xml, application/xml, text/xml"
            }
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        atom_ns = "{http://w3.org}"
        items = root.findall(".//item") or root.findall(f".//{atom_ns}entry")
        for item in items[:limit]:
            t_el = item.find("title") if item.find("title") is not None else item.find(f"{atom_ns}title")
            l_el = item.find("link") if item.find("link") is not None else item.find(f"{atom_ns}link")
            d_el = item.find("pubDate") if item.find("pubDate") is not None else item.find(f"{atom_ns}updated")

            raw_title = (t_el.text or "").strip() if t_el is not None else ""
            if not raw_title:
                continue

            zh_title = _translate_to_zh_tw(raw_title)
            impact_lbl, sc = _predict_impact(zh_title)
            link = (l_el.attrib.get("href") if (l_el is not None and "href" in l_el.attrib) else (l_el.text if l_el is not None else "#")) or "#"
            pub_raw = (d_el.text or "").strip() if d_el is not None else ""

            rows.append({
                "時間(台灣)": _format_tw_time(pub_raw),
                "情報分類": cat_label,
                "媒體來源": source_default,
                "多空影響預測": impact_lbl,
                "情報標題(自動繁中)": zh_title,
                "連結": link.strip(),
                "_sc": sc
            })
    except Exception:
        pass
    return rows


def fetch_global_bigdata_intel():
    feeds = [
        ("https://yahoo.com", "📰 財經媒體頭條", "Yahoo奇摩股市"),
        ("https://yahoo.com", "🌐 國際與美股風向", "Yahoo國際財經"),
        ("https://google.com", "📰 族群資金熱點", "Google財經即時"),
        ("https://ptt.cc", "💬 社群 / 小道熱議", "PTT 股版熱議")
    ]

    all_rows = []
    seen = set()
    total_sc = 0

    for url, cat, src in feeds:
        for r in _parse_rss(url, cat, src, limit=10):
            if r["情報標題(自動繁中)"] not in seen:
                seen.add(r["情報標題(自動繁中)"])
                total_sc += r.pop("_sc")
                all_rows.append(r)

    for us_tk in ["TSM", "NVDA", "AAPL", "QQQ"]:
        try:
            news_items = yf.Ticker(us_tk).news or []
            for n in news_items[:3]:
                content = n.get("content", n)
                raw_t = content.get("title", "")
                if not raw_t:
                    continue
                zh_t = _translate_to_zh_tw(raw_t)
                if zh_t in seen:
                    continue
                seen.add(zh_t)
                pub = content.get("provider", {}).get("displayName", f"Yahoo財經({us_tk})") if isinstance(content.get("provider"), dict) else n.get("publisher", f"Yahoo財經({us_tk})")
                lnk = content.get("canonicalUrl", {}).get("url", "#") if isinstance(content.get("canonicalUrl"), dict) else n.get("link", "#")
                pub_date = content.get("pubDate", "")
                impact_lbl, sc = _predict_impact(zh_t)
                total_sc += sc
                all_rows.append({
                    "時間(台灣)": _format_tw_time(pub_date),
                    "情報分類": "🌐 國際與美股風向",
                    "媒體來源": f"{pub} [{us_tk}]",
                    "多空影響預測": impact_lbl,
                    "情報標題(自動繁中)": zh_t,
                    "連結": lnk
                })
        except Exception:
            pass

    all_rows.sort(key=lambda x: x["時間(台灣)"], reverse=True)
    summary = f"全網域共彙整 {len(all_rows)} 則大數據情報（已自動翻譯繁中）｜ 整體多空動能淨值：{total_sc:+d}"
    return all_rows, total_sc, summary


def send_telegram_message(token: str, chat_id: str, text: str):
    if not token or not chat_id:
        return False, "請先填寫 Telegram Bot Token 與 Chat ID"
    try:
        clean_token = token.strip()
        if clean_token.startswith("bot"):
            clean_token = "bot" + clean_token
        url = f"https://telegram.org{clean_token}/sendMessage"
        payload = urllib.parse.urlencode({
            "chat_id": chat_id.strip(),
            "text": text,
            "disable_web_page_preview": "true"
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST")
        with urllib.request.urlopen(req, timeout=8) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        if res.get("ok"):
            return True, "✅ Telegram 推播成功！"
        return False, f"發送失敗：{res.get('description', '未知錯誤')}"
    except Exception as e:
        return False, f"連線異常：{e}"
