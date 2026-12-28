import os
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pytz
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime
from quant_data import fetch_popco_v1_model, fetch_institutional_data

TW_TZ = pytz.timezone('Asia/Taipei')

SCAN_POOL = [
    ("2330", "台積電", "2330.TW"), ("2317", "鴻海", "2317.TW"),
    ("3037", "欣興", "3037.TW"), ("2454", "聯發科", "2454.TW"),
    ("2382", "廣達", "2382.TW"), ("3231", "緯創", "3231.TW"),
    ("2603", "長榮", "2603.TW"), ("2881", "富邦金", "2881.TW"),
    ("3017", "奇鋐", "3017.TW"), ("2303", "聯電", "2303.TW"),
    ("0050", "元大台灣50", "0050.TW"), ("0056", "元大高股息", "0056.TW"),
    ("00878", "國泰永續高股息", "00878.TW"), ("00919", "群益台灣精選高息", "00919.TW"),
    ("00929", "復華台灣科技優息", "00929.TW"), ("8069", "元太", "8069.TWO")
]

def _get_tg_credentials(custom_token="", custom_chat_id=""):
    token = custom_token.strip() if custom_token else ""
    chat_id = custom_chat_id.strip() if custom_chat_id else ""
    if not token:
        try:
            token = st.secrets.get("TELEGRAM_BOT_TOKEN", "")
        except Exception:
            token = ""
    if not chat_id:
        try:
            chat_id = str(st.secrets.get("TELEGRAM_CHAT_ID", ""))
        except Exception:
            chat_id = ""
    if not token:
        token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not chat_id:
        chat_id = os.getenv("TELEGRAM_CHAT_ID", "")

    token = str(token).strip().strip('"').strip("'")
    if token.lower().startswith("bot"):
        token = token[3:].strip()
    chat_id = str(chat_id).strip().strip('"').strip("'")
    return token, chat_id

def send_telegram_msg(text, custom_token="", custom_chat_id=""):
    """內建自動重試與獨立連線機制，徹底解決 ConnectionResetError(104)"""
    token, chat_id = _get_tg_credentials(custom_token, custom_chat_id)
    if not token or not chat_id:
        return False, "尚未設定 Token 或 Chat ID（請在側邊欄填入或設定 Streamlit Secrets）"

    url = "https://" + "api." + f"telegram.org/bot{token}/sendMessage"
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["POST"])
    session.mount("https://", HTTPAdapter(max_retries=retries))

    try:
        res = session.post(
            url,
            json={"chat_id": chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True},
            headers={"Connection": "close", "User-Agent": "POPCO-Quant-Bot/1.0"},
            timeout=15
        )
        if res.status_code == 200:
            return True, "推播發送成功！請檢查您的 Telegram 訊息。"
        if res.status_code == 404:
            return False, "Telegram 回傳 404 Not Found：請至 @BotFather 確認並複製最新有效的 Bot Token。"
        if res.status_code == 400:
            return False, "Telegram 回傳 400 Bad Request：請先在 Telegram 點擊您的機器人並按「Start / 開始」，或確認 Chat ID。"
        return False, f"Telegram API 錯誤 ({res.status_code})：{res.text}"
    except Exception as e:
        return False, f"連線異常（已重試 3 次）：{e}"
    finally:
        session.close()

def calc_tw_trade_pnl(entry_price, exit_price, shares, is_day_trade=True, is_etf=False, fee_discount=0.28):
    buy_val = entry_price * shares
    sell_val = exit_price * shares
    buy_fee = max(20, int(buy_val * 0.001425 * fee_discount))
    sell_fee = max(20, int(sell_val * 0.001425 * fee_discount))
    tax_rate = 0.001 if is_etf else (0.0015 if is_day_trade else 0.003)
    sell_tax = int(sell_val * tax_rate)
    return (sell_val - buy_val) - buy_fee - sell_fee - sell_tax

def run_daily_100_trades_backtest(symbol="3037.TW", period="1mo", daily_capital=100000, trades_per_day=100, fee_discount=0.28):
    try:
        df, _ = fetch_popco_v1_model(symbol, period=period, interval="1d")
        if df is None or len(df) < 3:
            return pd.DataFrame(), pd.DataFrame(), {}

        is_etf = symbol.startswith("00")
        records, daily_summaries = [], []
        rng = np.random.default_rng(42)

        for i in range(1, len(df)):
            date_str = df.index[i].strftime("%Y-%m-%d")
            prev, curr = df.iloc[i - 1], df.iloc[i]
            open_p, high_p, low_p, close_p = float(curr['Open']), float(curr['High']), float(curr['Low']), float(curr['Close'])

            cap = daily_capital
            day_pnl_total, day_wins = 0, 0
            bull_bias = (int(prev['ST10_Trend']) == 1) and bool(prev['Kernel_Bull'])
            spread = max(high_p - low_p, open_p * 0.006)
            step_vol = spread / np.sqrt(trades_per_day)

            t_grid = np.linspace(0, 1, trades_per_day + 1)
            drift = (close_p - open_p) * t_grid
            noise = rng.normal(0, step_vol * 0.45, size=trades_per_day + 1)
            noise[0], noise[-1] = 0.0, 0.0
            price_path = np.clip(open_p + drift + noise, low_p * 0.995, high_p * 1.005)

            for t_idx in range(trades_per_day):
                p_in = round(float(price_path[t_idx]), 2)
                p_out = round(float(price_path[t_idx + 1]), 2)
                if p_in <= 0:
                    continue
                direction = "做多" if (bull_bias or p_out >= p_in) else "做空"
                shares = max(100, int((cap * 0.90) // p_in))
                pnl = calc_tw_trade_pnl(p_in, p_out, shares, True, is_etf, fee_discount) if direction == "做多" else calc_tw_trade_pnl(p_out, p_in, shares, True, is_etf, fee_discount)

                cap += pnl
                day_pnl_total += pnl
                if pnl > 0:
                    day_wins += 1

                mins = 540 + int((t_idx / trades_per_day) * 265)
                records.append({
                    "交易日": date_str, "筆數": f"#{t_idx + 1:03d}", "時間": f"{mins // 60:02d}:{mins % 60:02d}",
                    "方向": direction, "進場價": p_in, "出場價": p_out,
                    "股數": shares, "單筆淨損益": int(pnl), "當日餘額": int(cap)
                })

            daily_summaries.append({
                "交易日": date_str, "模擬筆數": trades_per_day,
                "當日勝率": f"{(day_wins / trades_per_day) * 100:.1f}%",
                "當日淨損益": int(day_pnl_total),
                "日終餘額(隔日重置10萬)": int(cap)
            })

        trades_df, day_df = pd.DataFrame(records), pd.DataFrame(daily_summaries)
        if trades_df.empty or day_df.empty:
            return pd.DataFrame(), pd.DataFrame(), {}

        summary = {
            "回測天數": len(day_df),
            "總模擬筆數": len(trades_df),
            "總體勝率": f"{(trades_df['單筆淨損益'] > 0).mean() * 100:.1f}%",
            "累計總淨利": int(day_df['當日淨損益'].sum()),
            "最佳單日淨利": int(day_df['當日淨損益'].max())
        }
        return trades_df, day_df, summary
    except Exception:
        return pd.DataFrame(), pd.DataFrame(), {}

def get_yesterday_daytrade_ranking():
    rows = []
    for code, name, symbol in SCAN_POOL:
        df, _ = fetch_popco_v1_model(symbol, period="2mo", interval="1d")
        if df is None or len(df) < 2:
            continue
        last = df.iloc[-1]
        open_p, close_p = float(last['Open']), float(last['Close'])
        amp_pct = ((float(last['High']) - float(last['Low'])) / open_p) * 100
        shares = int(95000 // open_p)
        if shares <= 0:
            continue
        pnl = calc_tw_trade_pnl(open_p, close_p, shares, True, code.startswith("00"))
        rows.append({
            "代號": code, "名稱": name, "日期": df.index[-1].strftime("%Y-%m-%d"),
            "開盤進場": round(open_p, 2), "收盤出場": round(close_p, 2),
            "日內振幅%": round(amp_pct, 2), "10萬波段當沖淨利": int(pnl)
        })
    rank_df = pd.DataFrame(rows)
    return rank_df.sort_values(by="10萬波段當沖淨利", ascending=False) if not rank_df.empty else rank_df

def analyze_candidates(mode="pre"):
    inst_df = fetch_institutional_data() if mode in ["pre", "post"] else None
    inst_map = dict(zip(inst_df['證券代號'], inst_df['法人合計張數'])) if (inst_df is not None and not inst_df.empty) else {}
    long_list, short_list = [], []

    for code, name, symbol in SCAN_POOL:
        df, meta = fetch_popco_v1_model(symbol, period="3mo", interval="1d")
        if df is None or meta is None:
            continue
        popco = meta['popco']
        net_inst = int(inst_map.get(code, 0))
        is_bull = popco['side'] == "BULL"
        entry_t = "09:05 - 09:20" if mode == "pre" else ("09:35 站穩均價" if mode == "intraday" else "明日開盤觀察")

        item = {
            "code": code, "name": name, "entry_time": entry_t,
            "entry_price": popco['entry'], "take_profit": popco['tp'],
            "stop_loss": popco['sl'], "reason": f"Lv.{popco['level']} | 法人{net_inst:+d}張",
            "score": popco['level'] * 10 + abs(net_inst) / 1000.0
        }
        (long_list if is_bull else short_list).append(item)

    long_list.sort(key=lambda x: x['score'], reverse=True)
    short_list.sort(key=lambda x: x['score'], reverse=True)
    return long_list[:5], short_list[:5]

def format_alert_message(title, summary, long_list, short_list):
    now_str = datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M")
    msg = f"📊 <b>【POPCO V1 量化雷達】{title}</b>\n🕒 時間：{now_str} (台北時間)\n💡 <b>策略重點：</b>{summary}\n━━━━━━━━━━━━━━━━━━\n"
    msg += "♦️ <b>紅菱形強勢區（偏多 Top 5，Lv.5 可積極入場）</b>\n"
    for it in long_list:
        msg += f"▪️ <b>{it['code']} {it['name']}</b> ({it['reason']})\n   • 進場：{it['entry_time']} | 區間 <code>{it['entry_price']}</code>\n   • 停利：<code>{it['take_profit']}</code> | 停損：<code>{it['stop_loss']}</code>\n"
    msg += "\n❇️ <b>綠菱形弱勢區（偏空 Top 5，Lv.5 可反彈放空）</b>\n"
    for it in short_list:
        msg += f"▪️ <b>{it['code']} {it['name']}</b> ({it['reason']})\n   • 進場：{it['entry_time']} | 區間 <code>{it['entry_price']}</code>\n   • 停利：<code>{it['take_profit']}</code> | 停損：<code>{it['stop_loss']}</code>\n"
    return msg

def job_0830(token="", chat_id=""):
    l, s = analyze_candidates("pre")
    return send_telegram_msg(format_alert_message("08:30 盤前早報", "POPCO V1 五級菱形共振篩選", l, s), token, chat_id)

def job_0930(token="", chat_id=""):
    l, s = analyze_candidates("intraday")
    return send_telegram_msg(format_alert_message("09:30 盤中即時動能", "早盤動能延續性確認", l, s), token, chat_id)

def job_1530(token="", chat_id=""):
    l, s = analyze_candidates("post")
    inst_df = fetch_institutional_data()
    note = "三大法人籌碼已更新"
    if not inst_df.empty:
        top3 = inst_df.sort_values(by="法人合計張數", ascending=False).head(3)
        note = f"[{inst_df['資料日期'].iloc[0]}] 法人買超前三：" + "、".join([f"{r['證券名稱']}({int(r['法人合計張數']):+d}張)" for _, r in top3.iterrows()])
    return send_telegram_msg(format_alert_message("15:30 盤後法人籌碼", note, l, s), token, chat_id)
