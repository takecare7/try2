import requests, urllib3
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from datetime import datetime, timedelta
from quant_data import TW_TZ, format_sym_name

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BULL_KW = ["利多", "大漲", "飆漲", "創高", "新高", "突破", "買超", "調升", "優於預期", "訂單", "擴產", "AI", "法說報喜", "營收增", "成長", "反彈", "強勢", "獲利", "surge", "rally", "beat", "upgrade", "growth", "record", "bullish", "soar", "gain"]
BEAR_KW = ["利空", "大跌", "重挫", "暴跌", "破底", "新低", "賣超", "調降", "不如預期", "砍單", "衰退", "虧損", "裁員", "升息", "通膨", "警告", "下修", "疲軟", "drop", "plunge", "miss", "downgrade", "slump", "bearish", "loss", "cut", "fall"]

def _score_headline(title):
    t = title.lower()
    b = sum(1 for k in BULL_KW if k.lower() in t)
    s = sum(1 for k in BEAR_KW if k.lower() in t)
    if b > s: return min(15, (b - s) * 5), "🟢 利多"
    if s > b: return max(-15, -(s - b) * 5), "🔴 利空"
    return 0, "⚪ 中性"

def fetch_premarket_news(symbol=None, target_date_str=None):
    """
    抓取指定日期開盤前(09:00前)或前一日的即時財經新聞，並計算 AI 影響力評分
    target_date_str: 'YYYY-MM-DD'，若為 None 則以今日台灣時間為準
    """
    now_tw = datetime.now(TW_TZ)
    if target_date_str:
        t_date = datetime.strptime(target_date_str[:10], "%Y-%m-%d").date()
        cutoff_end = datetime(t_date.year, t_date.month, t_date.day, 9, 0, tzinfo=TW_TZ)
        cutoff_start = cutoff_end - timedelta(days=3)
    else:
        cutoff_end = now_tw
        cutoff_start = now_tw - timedelta(days=2)

    queries = ["台股 盤前 美股", "NVDA TSMC 半導體 財經"]
    if symbol:
        clean_name = format_sym_name(symbol).replace(".TW", "").replace(".TWO", "")
        queries.insert(0, f"{clean_name} 股市")

    feeds = []
    for q in queries[:2]:
        feeds.append(f"https://google.com{requests.utils.quote(q)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant")
    feeds.append("https://yahoo.com")

    articles, seen = [], set()
    for url in feeds:
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6, verify=False)
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:15]:
                title = (item.findtext("title") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                link = (item.findtext("link") or "").strip()
                if not title or title in seen: continue
                try:
                    dt_pub = parsedate_to_datetime(pub).astimezone(TW_TZ)
                except Exception:
                    dt_pub = now_tw
                if target_date_str and not (cutoff_start <= dt_pub <= cutoff_end):
                    continue
                seen.add(title)
                sc, tag = _score_headline(title)
                articles.append({
                    "發布時間": dt_pub.strftime("%m-%d %H:%M"),
                    "影響": tag,
                    "評分": sc,
                    "新聞標題": title,
                    "連結": link,
                    "_ts": dt_pub.timestamp()
                })
        except Exception:
            continue

    articles.sort(key=lambda x: x["_ts"], reverse=True)
    top_articles = articles[:12]
    for a in top_articles: a.pop("_ts", None)
    net_score = int(max(-15, min(15, sum(a["評分"] for a in top_articles[:6]))))
    summary = f"掃描 {len(top_articles)} 則盤前/前日新聞 ｜ AI 情緒淨值：{net_score:+d} 分"
    return top_articles, net_score, summary
