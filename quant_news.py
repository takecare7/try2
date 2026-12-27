import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
import yfinance as yf

def fetch_global_bigdata_intel():
    """全網域大數據情報收集：涵蓋台股大盤、權值科技、PTT/社群熱議、美股風向"""
    queries = [
        ("📰 財經媒體頭條", "台股 法人 外資 營收"),
        ("📰 財經媒體頭條", "半導體 AI 伺服器 ETF"),
        ("💬 社群 / 小道熱議", "台股 PTT 爆料 傳聞 飆股"),
        ("💬 社群 / 小道熱議", "當沖 隔日沖 主力 籌碼"),
        ("🌐 國際與美股風向", "輝達 台積電ADR 美股 聯準會")
    ]
    bull_kw = ["大買", "創高", "飆", "利多", "突破", "看旺", "加碼", "受惠", "大漲", "爆量", "買超", "強勢", "樂觀"]
    bear_kw = ["大賣", "重挫", "利空", "跌破", "下修", "砍單", "賣超", "疲弱", "暴跌", "恐慌", "警告", "衰退"]

    seen_titles = set()
    intel_rows = []
    total_score = 0

    for cat, q in queries:
        try:
            encoded_q = urllib.parse.quote(q)
            url = f"https://google.com{encoded_q}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            for item in root.findall(".//item")[:8]:
                title = item.find("title").text if item.find("title") is not None else ""
                pub_date = item.find("pubDate").text if item.find("pubDate") is not None else ""
                link = item.find("link").text if item.find("link") is not None else "#"
                clean_title = title.split(" - ")[0].strip()
                source = title.split(" - ")[-1].strip() if " - " in title else "網路媒體"
                if not clean_title or clean_title in seen_titles:
                    continue
                seen_titles.add(clean_title)

                b_hit = sum(1 for k in bull_kw if k in clean_title)
                s_hit = sum(1 for k in bear_kw if k in clean_title)
                sc = (b_hit - s_hit) * 10
                total_score += sc
                sentiment = "🔴 偏多利多" if sc > 0 else ("🟢 偏空利空" if sc < 0 else "⚪ 中性觀望")

                try:
                    dt_obj = datetime.strptime(pub_date[:25], "%a, %d %b %Y %H:%M:%S")
                    t_str = dt_obj.strftime("%m-%d %H:%M")
                except Exception:
                    t_str = "最新即時"

                intel_rows.append({
                    "情報分類": cat,
                    "發布時間": t_str,
                    "來源": source,
                    "多空風向": sentiment,
                    "情報標題": clean_title,
                    "連結": link
                })
        except Exception:
            continue

    # 補充美股核心指標即時新聞
    for us_tk in ["NVDA", "TSM", "AAPL"]:
        try:
            for n in (yf.Ticker(us_tk).news or [])[:3]:
                t = n.get("title", "")
                if t and t not in seen_titles:
                    seen_titles.add(t)
                    intel_rows.append({
                        "情報分類": "🌐 國際與美股風向",
                        "發布時間": "美股最新",
                        "來源": n.get("publisher", us_tk),
                        "多空風向": "⚪ 國際連動",
                        "情報標題": f"[{us_tk}] {t}",
                        "連結": n.get("link", "#")
                    })
        except Exception:
            pass

    summary = f"全網域共彙整 {len(intel_rows)} 則大數據情報 ｜ 市場情緒淨值：{total_score:+d}"
    return intel_rows, total_score, summary
