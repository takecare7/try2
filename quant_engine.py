import os
import requests
import pytz
import pandas as pd
import yfinance as yf
from datetime import datetime
from quant_data import fetch_full_model_data, fetch_institutional_data

TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TW_TZ = pytz.timezone('Asia/Taipei')

AI_MARKET_POOL = [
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

def calc_tw_trade_pnl(entry_price, exit_price, shares, is_day_trade=True, is_etf=False, fee_discount=0.28):
    buy_val = entry_price * shares
    sell_val = exit_price * shares
    buy_fee = max(20, int(buy_val * 0.001425 * fee_discount))
    sell_fee = max(20, int(sell_val * 0.001425 * fee_discount))
    tax_rate = 0.001 if is_etf else (0.0015 if is_day_trade else 0.003)
    sell_tax = int(sell_val * tax_rate)
    return (sell_val - buy_val) - buy_fee - sell_fee - sell_tax

def run_weekly_reset_backtest(symbol="2330.TW", period="3mo", weekly_capital=100000, fee_discount=0.28):
    df, _ = fetch_full_model_data(symbol, period=period, interval="1d")
    if df is None or len(df) < 25:
        return None, None

    is_etf = symbol.startswith("00")
    records = []
    current_cap = weekly_capital
    last_week = None

    for i in range(1, len(df)):
        date_idx = df.index[i]
        curr_week = date_idx.isocalendar()[1]
        if last_week is not None and curr_week != last_week:
            current_cap = weekly_capital
        last_week = curr_week

        prev = df.iloc[i - 1]
        curr = df.iloc[i]
        open_p = float(curr['Open'])
        close_p = float(curr['Close'])
        prev_close = float(prev['Close'])

        # 進場條件：Supertrend 多頭且 Kernel Regression 向上
        if int(prev['ST_Trend']) == 1 and bool(prev['Kernel_Bull']):
            shares_dt = int((current_cap * 0.95) // open_p)
            if shares_dt > 0:
                dt_pnl = calc_tw_trade_pnl(open_p, close_p, shares_dt, True, is_etf, fee_discount)
                shares_on = int((current_cap * 0.95) // prev_close)
                on_pnl = calc_tw_trade_pnl(prev_close, open_p, shares_on, False, is_etf, fee_discount)
                current_cap += dt_pnl
                records.append({
                    "日期": date_idx.strftime("%Y-%m-%d"),
                    "週次": f"W{curr_week}",
                    "進場(開)": round(open_p, 2),
                    "出場(收)": round(close_p, 2),
                    "股數": shares_dt,
                    "當沖淨損益": round(dt_pnl, 0),
                    "隔夜沖損益": round(on_pnl, 0),
                    "週內資金": round(current_cap, 0)
                })

    res_df = pd.DataFrame(records)
    if res_df.empty:
        return res_df, {}
    summary = {
        "總交易次數": len(res_df),
        "當沖勝率": f"{(res_df['當沖淨損益'] > 0).mean() * 100:.1f}%",
        "當沖累計淨利": int(res_df['當沖淨損益'].sum()),
        "隔夜沖累計淨利": int(res_df['隔夜沖損益'].sum()),
        "單筆最大獲利": int(res_df['當沖淨損益'].max())
    }
    return res_df, summary

def get_yesterday_daytrade_ranking():
    rows = []
    for code, name, symbol in AI_MARKET_POOL:
        df, _ = fetch_full_model_data(symbol, period="2mo", interval="1d")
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
            "日內振幅%": round(amp_pct, 2), "成交量(張)": int(last['Volume'] // 1000),
            "10萬本金當沖淨利": int(pnl)
        })
    rank_df = pd.DataFrame(rows)
    return rank_df.sort_values(by="10萬本金當沖淨利", ascending=False) if not rank_df.empty else rank_df

def send_telegram_msg(text):
    if not TG_TOKEN or not TG_CHAT_ID:
        return False
    url = f"https://telegram.org{TG_TOKEN}/sendMessage"
    try:
        res = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True}, timeout=12)
        return res.status_code == 200
    except Exception:
        return False

def get_intraday_vwap(symbol):
    try:
        df_5m = yf.download(symbol, period="1d", interval="5m", progress=False)
        if df_5m is None or df_5m.empty:
            return None
        if isinstance(df_5m.columns, pd.MultiIndex):
            df_5m.columns = df_5m.columns.get_level_values(0)
        vwap = (df_5m['Close'] * df_5m['Volume']).sum() / max(df_5m['Volume'].sum(), 1)
        curr = float(df_5m['Close'].iloc[-1])
        open_p = float(df_5m['Open'].iloc[0])
        return {"curr": curr, "above_vwap": curr >= vwap and curr >= open_p}
    except Exception:
        return None

def analyze_candidates(mode="pre"):
    inst_df = fetch_institutional_data() if mode in ["pre", "post"] else None
    inst_map = dict(zip(inst_df['證券代號'], inst_df['法人合計張數'])) if (inst_df is not None and not inst_df.empty) else {}
    long_list, short_list = [], []

    for code, name, symbol in AI_MARKET_POOL:
        df, meta = fetch_full_model_data(symbol, period="3mo", interval="1d")
        if df is None or meta is None:
            continue
        last = df.iloc[-1]
        close = round(float(last['Close']), 2)
        st_bull = int(last['ST_Trend']) == 1
        kr_bull = bool(last['Kernel_Bull'])
        net_inst = int(inst_map.get(code, 0))

        if mode == "intraday":
            intra = get_intraday_vwap(symbol)
            close = round(intra['curr'], 2) if intra else close
            is_bull = intra['above_vwap'] if intra else (st_bull and kr_bull)
            entry_time = "09:35 - 10:00 (回測均價不破)"
            reason = f"站穩均價線 | ST{'多' if st_bull else '空'}" if is_bull else f"跌破均價線 | ST{'多' if st_bull else '空'}"
        elif mode == "pre":
            is_bull = st_bull and kr_bull
            entry_time = "09:05 - 09:20 (跳空>3%勿追)"
            reason = f"ST+Kernel共振 | 法人{net_inst:+d}張"
        else:
            is_bull = st_bull and (net_inst >= 0)
            entry_time = "明日 09:05 觀察開盤量"
            reason = f"法人買超 {net_inst:+d}張" if is_bull else f"法人賣超 {net_inst:+d}張"

        diag = meta['diag']
        item = {
            "code": code, "name": name, "entry_time": entry_time,
            "entry_price": close, "take_profit": diag['tp'],
            "stop_loss": diag['sl'], "reason": reason,
            "score": diag['score'] + abs(net_inst) / 1000.0
        }
        (long_list if is_bull else short_list).append(item)

    long_list.sort(key=lambda x: x['score'], reverse=True)
    short_list.sort(key=lambda x: x['score'], reverse=True)
    return long_list[:5], short_list[:5]

def format_alert_message(title, summary, long_list, short_list):
    now_str = datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M")
    msg = f"📊 <b>【台股量化雷達】{title}</b>\n🕒 時間：{now_str} (台北時間)\n💡 <b>策略重點：</b>{summary}\n━━━━━━━━━━━━━━━━━━\n"
    msg += "🔴 <b>紅燈區（偏多/做多觀察 Top 5）</b>\n"
    for it in long_list:
        msg += f"▪️ <b>{it['code']} {it['name']}</b> ({it['reason']})\n   • 進場：{it['entry_time']} | 參考價 <code>{it['entry_price']}</code>\n   • 停利：<code>{it['take_profit']}</code> | 停損：<code>{it['stop_loss']}</code>\n"
    msg += "\n🟢 <b>綠燈區（偏空/反彈空觀察 Top 5）</b>\n"
    for it in short_list:
        msg += f"▪️ <b>{it['code']} {it['name']}</b> ({it['reason']})\n   • 進場：{it['entry_time']} | 參考價 <code>{it['entry_price']}</code>\n   • 停利：<code>{it['take_profit']}</code> | 停損：<code>{it['stop_loss']}</code>\n"
    return msg

def job_0830():
    l, s = analyze_candidates("pre")
    return send_telegram_msg(format_alert_message("08:30 盤前早報 & 開盤點位", "觀察 09:00-09:20 量價結構，開高超過 3% 避免追價", l, s))

def job_0930():
    l, s = analyze_candidates("intraday")
    return send_telegram_msg(format_alert_message("09:30 盤中即時動能篩選", "已過濾假突破，鎖定站穩均價線(VWAP)之強勢標的", l, s))

def job_1530():
    l, s = analyze_candidates("post")
    inst_df = fetch_institutional_data()
    note = "三大法人籌碼已更新"
    if not inst_df.empty:
        top3 = inst_df.sort_values(by="法人合計張數", ascending=False).head(3)
        note = f"[{inst_df['資料日期'].iloc[0]}] 法人買超前三：" + "、".join([f"{r['證券名稱']}({int(r['法人合計張數']):+d}張)" for _, r in top3.iterrows()])
    return send_telegram_msg(format_alert_message("15:30 盤後法人籌碼 & 明日預選", note, l, s))
