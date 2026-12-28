import os
import requests
import pytz
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from quant_data import fetch_advanced_kline, fetch_institutional_data

TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TW_TZ = pytz.timezone('Asia/Taipei')

# AI 全市場核心流動性掃描池（涵蓋權值股、熱門當沖股、主流 ETF）
AI_MARKET_POOL = [
    ("2330", "台積電", "2330.TW"), ("2317", "鴻海", "2317.TW"),
    ("2454", "聯發科", "2454.TW"), ("2382", "廣達", "2382.TW"),
    ("3231", "緯創", "3231.TW"), ("2356", "英業達", "2356.TW"),
    ("2603", "長榮", "2603.TW"), ("2609", "陽明", "2609.TW"),
    ("2881", "富邦金", "2881.TW"), ("2882", "國泰金", "2882.TW"),
    ("2891", "中信金", "2891.TW"), ("2303", "聯電", "2303.TW"),
    ("3017", "奇鋐", "3017.TW"), ("3037", "欣興", "3037.TW"),
    ("2368", "金像電", "2368.TW"), ("3443", "創意", "3443.TW"),
    ("0050", "元大台灣50", "0050.TW"), ("0056", "元大高股息", "0056.TW"),
    ("00878", "國泰永續高股息", "00878.TW"), ("00919", "群益台灣精選高息", "00919.TW"),
    ("00929", "復華台灣科技優息", "00929.TW"), ("00713", "元大台灣高息低波", "00713.TW"),
    ("8069", "元太", "8069.TWO"), ("3293", "鈊象", "3293.TWO")
]

def calc_tw_trade_pnl(entry_price, exit_price, shares, is_day_trade=True, is_etf=False, fee_discount=0.28):
    """計算台股精確稅後損益（手續費 0.1425% * 折數 + 當沖稅 0.15% / 一般稅 0.3% / ETF 0.1%）"""
    buy_val = entry_price * shares
    sell_val = exit_price * shares
    buy_fee = max(20, int(buy_val * 0.001425 * fee_discount))
    sell_fee = max(20, int(sell_val * 0.001425 * fee_discount))
    if is_etf:
        tax_rate = 0.001
    else:
        tax_rate = 0.0015 if is_day_trade else 0.003
    sell_tax = int(sell_val * tax_rate)
    net_pnl = (sell_val - buy_val) - buy_fee - sell_fee - sell_tax
    return net_pnl, (buy_fee + sell_fee + sell_tax)

def run_weekly_reset_backtest(symbol="2330.TW", period="3mo", weekly_capital=100000, fee_discount=0.28):
    """每週 10 萬資金重置回測引擎（模擬日內當沖 + 隔夜沖雙軌策略）"""
    df = fetch_advanced_kline(symbol, period=period, interval="1d")
    if df is None or len(df) < 10:
        return None, None

    is_etf = symbol.startswith("00")
    records = []
    current_cap = weekly_capital
    last_week = None

    for i in range(1, len(df)):
        date_idx = df.index[i]
        curr_week = date_idx.isocalendar()[1]
        if last_week is not None and curr_week != last_week:
            current_cap = weekly_capital  # 每週一重置 10 萬本金
        last_week = curr_week

        prev = df.iloc[i - 1]
        curr = df.iloc[i]
        open_p = float(curr['Open'])
        close_p = float(curr['Close'])
        prev_close = float(prev['Close'])

        # 策略訊號：收盤站上 Kalman 線且 Z-Score 未過熱 (< 2.0)
        bull_signal = (prev['Close'] >= prev['Kalman']) and (prev['Z_Score'] < 2.0)
        if not bull_signal:
            continue

        # 1. 日內當沖模擬 (開盤買、收盤賣)
        shares_dt = int((current_cap * 0.95) // open_p)
        if shares_dt > 0:
            dt_pnl, dt_cost = calc_tw_trade_pnl(open_p, close_p, shares_dt, is_day_trade=True, is_etf=is_etf, fee_discount=fee_discount)
            # 2. 隔夜沖模擬 (前日收盤買、今日開盤賣)
            shares_on = int((current_cap * 0.95) // prev_close)
            on_pnl, _ = calc_tw_trade_pnl(prev_close, open_p, shares_on, is_day_trade=False, is_etf=is_etf, fee_discount=fee_discount)

            current_cap += dt_pnl
            records.append({
                "日期": date_idx.strftime("%Y-%m-%d"),
                "週次": f"W{curr_week}",
                "進場價(開)": round(open_p, 2),
                "出場價(收)": round(close_p, 2),
                "股數": shares_dt,
                "當沖淨損益": round(dt_pnl, 0),
                "隔夜沖損益": round(on_pnl, 0),
                "週內剩餘資金": round(current_cap, 0)
            })

    res_df = pd.DataFrame(records)
    if res_df.empty:
        return res_df, {}

    summary = {
        "總交易次數": len(res_df),
        "當沖勝率": f"{(res_df['當沖淨損益'] > 0).mean() * 100:.1f}%",
        "當沖累計淨利": int(res_df['當沖淨損益'].sum()),
        "隔夜沖累計淨利": int(res_df['隔夜沖損益'].sum()),
        "單筆最大獲利": int(res_df['當沖淨損益'].max()),
        "單筆最大虧損": int(res_df['當沖淨損益'].min())
    }
    return res_df, summary

def get_yesterday_daytrade_ranking():
    """提取前一交易日全市場觀察池當沖表現排行（含交易預估次數、進出場價與稅後PnL）"""
    rows = []
    for code, name, symbol in AI_MARKET_POOL:
        df = fetch_advanced_kline(symbol, period="1mo", interval="1d")
        if df is None or len(df) < 2:
            continue
        last = df.iloc[-1]
        open_p = float(last['Open'])
        close_p = float(last['Close'])
        high_p = float(last['High'])
        low_p = float(last['Low'])
        vol = int(last['Volume'])
        amp_pct = ((high_p - low_p) / open_p) * 100
        shares = int(95000 // open_p)
        if shares <= 0:
            continue
        pnl, _ = calc_tw_trade_pnl(open_p, close_p, shares, is_day_trade=True, is_etf=code.startswith("00"))
        rows.append({
            "代號": code, "名稱": name,
            "日期": df.index[-1].strftime("%Y-%m-%d"),
            "開盤進場": round(open_p, 2), "收盤出場": round(close_p, 2),
            "日內振幅%": round(amp_pct, 2),
            "成交量(張)": int(vol // 1000),
            "10萬本金當沖淨利": int(pnl)
        })
    rank_df = pd.DataFrame(rows)
    if not rank_df.empty:
        rank_df = rank_df.sort_values(by="10萬本金當沖淨利", ascending=False)
    return rank_df

# ================= Telegram 推播與三時段選股引擎 =================

def send_telegram_msg(text):
    if not TG_TOKEN or not TG_CHAT_ID:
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
    except Exception:
        return False

def get_intraday_vwap(symbol):
    """抓取當日 5 分K 計算盤中均價線(VWAP)"""
    try:
        df_5m = yf.download(symbol, period="1d", interval="5m", progress=False)
        if df_5m is None or df_5m.empty:
            return None
        if isinstance(df_5m.columns, pd.MultiIndex):
            df_5m.columns = df_5m.columns.get_level_values(0)
        vwap = (df_5m['Close'] * df_5m['Volume']).sum() / max(df_5m['Volume'].sum(), 1)
        curr = float(df_5m['Close'].iloc[-1])
        open_p = float(df_5m['Open'].iloc[0])
        return {"curr": curr, "vwap": float(vwap), "above_vwap": curr >= vwap and curr >= open_p}
    except Exception:
        return None

def analyze_candidates(mode="pre"):
    inst_df = fetch_institutional_data() if mode in ["pre", "post"] else None
    inst_map = dict(zip(inst_df['證券代號'], inst_df['法人合計張數'])) if (inst_df is not None and not inst_df.empty) else {}

    long_list, short_list = [], []
    for code, name, symbol in AI_MARKET_POOL:
        df = fetch_advanced_kline(symbol, period="2mo", interval="1d")
        if df is None or len(df) < 5:
            continue
        last = df.iloc[-1]
        close = round(float(last['Close']), 2)
        kalman = float(last['Kalman'])
        r1 = round(float(last['R1']), 2)
        s1 = round(float(last['S1']), 2)
        z_score = float(last['Z_Score'])
        net_inst = int(inst_map.get(code, 0))

        if mode == "intraday":
            intra = get_intraday_vwap(symbol)
            if intra:
                close = round(intra['curr'], 2)
                is_bull = intra['above_vwap']
            else:
                is_bull = close >= kalman
            entry_time = "09:35 - 10:00 (回測均價不破)"
            reason = f"站穩均價線 | Z={z_score:.1f}" if is_bull else f"跌破均價線 | Z={z_score:.1f}"
        elif mode == "pre":
            is_bull = (close >= kalman) and (z_score < 2.2)
            entry_time = "09:05 - 09:20 (跳空>3%勿追)"
            reason = f"Kalman多頭 | 法人{net_inst:+d}張" if is_bull else f"Kalman空頭 | 法人{net_inst:+d}張"
        else:
            is_bull = (close >= kalman) and (net_inst >= 0)
            entry_time = "明日 09:05 觀察開盤量"
            reason = f"法人買超 {net_inst:+d}張" if is_bull else f"法人賣超 {net_inst:+d}張"

        score = abs(close - kalman) / close * 100 + abs(net_inst) / 1000
        if is_bull:
            tp = max(r1, round(close * 1.04, 2))
            sl = round(close * 0.97, 2)
            long_list.append({"code": code, "name": name, "entry_time": entry_time, "entry_price": close, "take_profit": tp, "stop_loss": sl, "reason": reason, "score": score})
        else:
            tp = min(s1, round(close * 0.96, 2))
            sl = round(close * 1.03, 2)
            short_list.append({"code": code, "name": name, "entry_time": entry_time, "entry_price": close, "take_profit": tp, "stop_loss": sl, "reason": reason, "score": score})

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
    for item in long_list:
        msg += (
            f"▪️ <b>{item['code']} {item['name']}</b> ({item['reason']})\n"
            f"   • 進場：{item['entry_time']} | 參考價 <code>{item['entry_price']}</code>\n"
            f"   • 停利：<code>{item['take_profit']}</code> | 停損：<code>{item['stop_loss']}</code>\n"
        )
    msg += "\n🟢 <b>綠燈區（偏空/反彈空觀察 Top 5）</b>\n"
    for item in short_list:
        msg += (
            f"▪️ <b>{item['code']} {item['name']}</b> ({item['reason']})\n"
            f"   • 進場：{item['entry_time']} | 參考價 <code>{item['entry_price']}</code>\n"
            f"   • 停利：<code>{item['take_profit']}</code> | 停損：<code>{item['stop_loss']}</code>\n"
        )
    return msg

def job_0830():
    longs, shorts = analyze_candidates("pre")
    msg = format_alert_message("08:30 盤前早報 & 開盤點位", "觀察 09:00-09:20 量價配合，開高超過 3% 避免追高", longs, shorts)
    return send_telegram_msg(msg)

def job_0930():
    longs, shorts = analyze_candidates("intraday")
    msg = format_alert_message("09:30 盤中即時動能篩選", "已過濾開高走低假突破，鎖定站穩均價線(VWAP)標的", longs, shorts)
    return send_telegram_msg(msg)

def job_1530():
    longs, shorts = analyze_candidates("post")
    inst_df = fetch_institutional_data()
    inst_note = "三大法人籌碼已更新"
    if not inst_df.empty:
        data_date = inst_df['資料日期'].iloc[0]
        top3 = inst_df.sort_values(by="法人合計張數", ascending=False).head(3)
        names = [f"{r['證券名稱']}({int(r['法人合計張數']):+d}張)" for _, r in top3.iterrows()]
        inst_note = f"[{data_date}] 法人買超前三：" + "、".join(names)
    msg = format_alert_message("15:30 盤後法人籌碼 & 明日預選", inst_note, longs, shorts)
    return send_telegram_msg(msg)
