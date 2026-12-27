import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
import yfinance as yf

def _parse_rss(url, cat_label, source_default, bull_kw, bear_kw, limit=10):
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
        # 支援標準 RSS (<item>) 與 Atom (<entry>)
        items = root.findall(".//item") or root.findall(".//{http://w3.org}entry")
        for item in items[:limit]:
            t_el = item.find("title") if item.find("title") is not None else item.find("{http://w3.org}title")
            l_el = item.find("link") if item.find("link") is not None else item.find("{http://w3.org}link")
            d_el = item.find("pubDate") if item.find("pubDate") is not None else item.find("{http://w3.org}updated")

            title = (t_el.text or "").strip() if t_el is not None else ""
            link = (l_el.attrib.get("href") if (l_el is not None and "href" in l_el.attrib) else (l_el.text if l_el is not None else "#")) or "#"
            pub_raw = (d_el.text or "").strip() if d_el is not None else "最新即時"

            if not title:
                continue

            b_hit = sum(1 for k in bull_kw if k in title)
            s_hit = sum(1 for k in bear_kw if k in title)
            sc = (b_hit - s_hit) * 10
            sentiment = "🔴 偏多利多" if sc > 0 else ("🟢 偏空利空" if sc < 0 else "⚪ 中性觀望")

            t_str = pub_raw[:16] if len(pub_raw) >= 16 else pub_raw
            rows.append({
                "情報分類": cat_label,
                "發布時間": t_str,
                "來源": source_default,
                "多空風向": sentiment,
                "情報標題": title,
                "連結": link.strip(),
                "_sc": sc
            })
    except Exception:
        pass
    return rows

def fetch_global_bigdata_intel():
    """多源全網域大數據情報收集：Yahoo股市 + 鉅亨網 + PTT股版 + 美股龍頭"""
    bull_kw = ["大買", "創高", "飆", "利多", "突破", "看旺", "加碼", "受惠", "大漲", "爆量", "買超", "強勢", "樂觀", "噴", "漲停", "紅盤"]
    bear_kw = ["大賣", "重挫", "利空", "跌破", "下修", "砍單", "賣超", "疲弱", "暴跌", "恐慌", "警告", "衰退", "跌停", "綠燈", "出貨"]

    feeds = [
        ("https://yahoo.com", "📰 財經媒體頭條", "Yahoo奇摩股市"),
        ("https://yahoo.com", "🌐 國際與美股風向", "Yahoo國際財經"),
        ("https://feedburner.com", "📰 財經媒體頭條", "鉅亨網 Anue"),
        ("https://ptt.cc", "💬 社群 / 小道熱議", "PTT 股版熱議")
    ]

    all_rows = []
    seen = set()
    total_sc = 0

    for url, cat, src in feeds:
        for r in _parse_rss(url, cat, src, bull_kw, bear_kw, limit=12):
            if r["情報標題"] not in seen:
                seen.add(r["情報標題"])
                total_sc += r.pop("_sc")
                all_rows.append(r)

    # 補充美股與台積電 ADR 即時動態（保證絕對有資料）
    for us_tk in ["^TWII", "TSM", "NVDA", "QQQ"]:
        try:
            news_items = yf.Ticker(us_tk).news or []
            for n in news_items[:4]:
                # 兼容新版與舊版 yfinance news 結構
                content = n.get("content", n)
                t = content.get("title", "")
                pub = content.get("provider", {}).get("displayName", us_tk) if isinstance(content.get("provider"), dict) else n.get("publisher", us_tk)
                lnk = content.get("canonicalUrl", {}).get("url", "#") if isinstance(content.get("canonicalUrl"), dict) else n.get("link", "#")
                if t and t not in seen:
                    seen.add(t)
                    all_rows.append({
                        "情報分類": "🌐 國際與美股風向",
                        "發布時間": "即時連線",
                        "來源": pub,
                        "多空風向": "⚪ 國際連動",
                        "情報標題": f"[{us_tk}] {t}",
                        "連結": lnk
                    })
        except Exception:
            pass

    summary = f"全網域共彙整 {len(all_rows)} 則大數據情報 ｜ 市場情緒淨值：{total_sc:+d}"
    return all_rows, total_sc, summary
