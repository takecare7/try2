import os
import requests
import pytz
import yfinance as yf
from datetime import datetime
from quant_data import fetch_kline_with_levels, fetch_institutional_top

TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TW_TZ = pytz.timezone('Asia/Taipei')

# 核心流動性觀察池（涵蓋權值股、熱門當沖股、主流高股息/市值型ETF）
CORE_WATCH_POOL = [
    ("2330", "台積電", "2330.TW"), ("2317", "鴻海", "2317.TW"),
    ("2454", "聯發科", "2454.TW"), ("2382", "廣達", "2382.TW"),
    ("3231", "緯創", "3231.TW"), ("2356", "英業達", "2356.TW"),
    ("2603", "長榮", "2603.TW"), ("2609", "陽明", "2609.TW"),
    ("2881", "富邦金", "2881.TW"), ("2882", "國泰金", "2882.TW"),
    ("2891", "中信金", "2891.TW"), ("2303", "聯電", "2303.TW"),
    ("3017", "奇鋐", "3017.TW"), ("3037", "欣興", "3037.TW"),
    ("0050", "元大台灣50", "0050.TW"), ("0056", "元大高股息", "0056.TW"),
    ("00878", "國泰永續高股息", "00878.TW"), ("00919", "群益台灣精選高息", "00919.TW"),
    ("00929", "復華台灣科技優息", "00929.TW"), ("00713", "元大台灣高息低波", "00713.TW"),
    ("8069", "元太", "8069.TWO"), ("3293", "鈊象", "3293.TWO")
]

def send_telegram_msg(text):
    """發送 Telegram HTML 格式訊息"""
    if not TG_TOKEN or not TG_CHAT_ID:
        print("錯誤：尚未設定 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID 環境變數")
        return False
    url = f"https://telegram.org{TG_TOKEN}/sendMessage"
    payload = {
        "chat_id": TG_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    try:
        res = requests.post(url, json=payload, timeout=12)
        return res.status_code == 200
    except Exception as e:
        print(f"Telegram 發送失敗: {e}")
        return False

def get_intraday_vwap_status(symbol):
    """抓取當日 5 分K 判斷是否站穩均價線(VWAP)與開盤價"""
    try:
        df_5m = yf.download(symbol, period="1d", interval="5m", progress=False)
        if df_5m is None or df_5m.empty:
            return None
        if isinstance(df_5m.columns, pd.MultiIndex):
            df_5m.columns = df_5m.columns.get_level_values(0)
        vwap = (df_5m['Close'] * df_5m['Volume']).sum() / max(df_5m['Volume'].sum(), 1)
        curr_price = float(df_5m['Close'].iloc[-1])
        open_price = float(df_5m['Open'].iloc[0])
        return {
            "curr": curr_price,
            "open": open_price,
            "vwap": float(vwap),
            "above_vwap": curr_price >= vwap and curr_price >= open_price
        }
    except Exception:
        return None

def analyze_candidates(mode="pre"):
    """
    依時段執行差異化選股：
    - pre (08:30): 依昨日收盤與 Kalman 趨勢、Pivot 計算開盤進場/停利/停損點位
    - intraday (09:30): 結合當日 5 分K 即時價與均價線(VWAP)，過濾開高走低
    - post (15:30): 結合最新三大法人買賣超張數與收盤結構，規劃明日預選單
    """
    inst_df = fetch_institutional_top() if mode in ["pre", "post"] else None
    inst_map = {}
    if inst_df is not None and not inst_df.empty:
        for _, row in inst_df.iterrows():
            inst_map[row['證券代號']] = int(row['法人合計張數'])

    long_list, short_list = [], []

    for code, name, symbol in CORE_WATCH_POOL:
        df = fetch_kline_with_levels(symbol, period="2mo", interval="1d")
        if df is None or len(df) < 5:
            continue

        last = df.iloc[-1]
        close = round(float(last['Close']), 2)
        kalman = float(last['Kalman'])
        r1 = round(float(last['R1']), 2)
        s1 = round(float(last['S1']), 2)
        vol_ratio = float(last['Volume']) / max(float(last['Vol_MA5']), 1)
        net_inst = inst_map.get(code, 0)

        # 09:30 盤中即時檢查均價線
        if mode == "intraday":
            intra = get_intraday_vwap_status(symbol)
            if intra:
                close = round(intra['curr'], 2)
                is_bull = intra['above_vwap']
            else:
                is_bull = close >= kalman
            entry_time = "09:35 - 10:00 (回測均價不破)"
            reason = f"站穩均價線 | 量比 {vol_ratio:.1f}x" if is_bull else f"跌破均價線 | 轉弱"
        elif mode == "pre":
            is_bull = close >= kalman
            entry_time = "09:05 - 09:20 (開高>3%勿追)"
            reason = f"趨勢偏多 | 法人 {net_inst:+d}張" if is_bull else f"趨勢偏空 | 法人 {net_inst:+d}張"
        else:  # post 15:30
            is_bull = (close >= kalman) and (net_inst >= 0)
            entry_time = "明日 09:05 觀察開盤量"
            reason = f"法人買超 {net_inst:+d}張" if is_bull else f"法人賣超 {net_inst:+d}張"

        score = abs(close - kalman) / close * 100 + abs(net_inst) / 1000

        if is_bull:
            tp = max(r1, round(close * 1.04, 2))
            sl = round(close * 0.97, 2)
            long_list.append({
                "code": code, "name": name, "entry_time": entry_time,
                "entry_price": close, "take_profit": tp, "stop_loss": sl,
                "reason": reason, "score": score
            })
        else:
            tp = min(s1, round(close * 0.96, 2))
            sl = round(close * 1.03, 2)
            short_list.append({
                "code": code, "name": name, "entry_time": entry_time,
                "entry_price": close, "take_profit": tp, "stop_loss": sl,
                "reason": reason, "score": score
            })

    long_list.sort(key=lambda x: x['score'], reverse=True)
    short_list.sort(key=lambda x: x['score'], reverse=True)
    return long_list[:5], short_list[:5]

def format_alert_message(title, summary, long_list, short_list):
    now_str = datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M")
    msg = f"📊 <b>【台股量化雷達】{title}</b>\n"
    msg += f"🕒 推播時間：{now_str} (台北時間)\n"
    msg += f"💡 <b>盤勢策略：</b>{summary}\n"
    msg += "━━━━━━━━━━━━━━━━━━\n"

    msg += "🔴 <b>紅燈區（偏多/做多觀察 Top 5）</b>\n"
    if not long_list:
        msg += "   • 目前無符合條件之強勢多方標的\n"
    for item in long_list:
        msg += (
            f"▪️ <b>{item['code']} {item['name']}</b> ({item['reason']})\n"
            f"   • 進場：{item['entry_time']} | 參考價 <code>{item['entry_price']}</code>\n"
            f"   • 停利：<code>{item['take_profit']}</code> | 停損：<code>{item['stop_loss']}</code>\n"
        )

    msg += "\n🟢 <b>綠燈區（偏空/反彈空觀察 Top 5）</b>\n"
    if not short_list:
        msg += "   • 目前無符合條件之弱勢空方標的\n"
    for item in short_list:
        msg += (
            f"▪️ <b>{item['code']} {item['name']}</b> ({item['reason']})\n"
            f"   • 進場：{item['entry_time']} | 參考價 <code>{item['entry_price']}</code>\n"
            f"   • 停利：<code>{item['take_profit']}</code> | 停損：<code>{item['stop_loss']}</code>\n"
        )
    return msg

# --- 三大排程任務 ---
def job_0830():
    longs, shorts = analyze_candidates("pre")
    msg = format_alert_message(
        "08:30 盤前早報 & 開盤點位",
        "觀察 09:00-09:20 量價結構，跳空開高超過 3% 避免追價",
        longs, shorts
    )
    return send_telegram_msg(msg)

def job_0930():
    longs, shorts = analyze_candidates("intraday")
    msg = format_alert_message(
        "09:30 盤中即時動能突破",
        "已過濾早盤假突破，僅保留站穩均價線(VWAP)之強勢標的",
        longs, shorts
    )
    return send_telegram_msg(msg)

def job_1530():
    longs, shorts = analyze_candidates("post")
    inst_df = fetch_institutional_top()
    inst_note = "三大法人籌碼已更新"
    if not inst_df.empty:
        data_date = inst_df['資料日期'].iloc[0]
        top3 = inst_df.sort_values(by="法人合計張數", ascending=False).head(3)
        names = [f"{r['證券名稱']}({int(r['法人合計張數']):+d}張)" for _, r in top3.iterrows()]
        inst_note = f"[{data_date}] 法人買超前三：" + "、".join(names)
    msg = format_alert_message(
        "15:30 盤後法人籌碼 & 明日預選",
        inst_note,
        longs, shorts
    )
    return send_telegram_msg(msg)
