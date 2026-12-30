import os
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pytz
import numpy as np
import pandas as pd
import yfinance as yf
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
    ("00878", "國泰永續高息", "00878.TW"), ("00919", "群益台灣精選高息", "00919.TW"),
    ("00929", "復華台灣科技優息", "00929.TW"), ("8069", "元太", "8069.TWO")
]


def get_market_8_signals():
    """✅ 整合 Muse 截圖4：大盤方向即時 8 訊號計分板（加權指數 + 0050）"""
    try:
        twii = yf.download("^TWII", period="5d", interval="5m", progress=False)
        etf50 = yf.download("0050.TW", period="5d", interval="5m", progress=False)
        if twii is None or twii.empty:
            return {"score": 0, "advice": "資料載入中", "signals": []}
        if isinstance(twii.columns, pd.MultiIndex):
            twii.columns = twii.columns.get_level_values(0)
        if etf50 is not None and not etf50.empty and isinstance(etf50.columns, pd.MultiIndex):
            etf50.columns = etf50.columns.get_level_values(0)

        today_str = twii.index[-1].strftime("%Y-%m-%d")
        t_day = twii[twii.index.strftime("%Y-%m-%d") == today_str]
        prev_df = twii[twii.index.strftime("%Y-%m-%d") < today_str]

        open_p = float(t_day['Open'].iloc[0])
        curr_p = float(t_day['Close'].iloc[-1])
        high_p = float(t_day['High'].max())
        low_p = float(t_day['Low'].min())
        prev_c = float(prev_df['Close'].iloc[-1]) if not prev_df.empty else open_p
        prev_low = float(prev_df['Low'].iloc[-1]) if not prev_df.empty else low_p

        e_curr, e_vwap = 0.0, 0.0
        if etf50 is not None and not etf50.empty:
            e_day = etf50[etf50.index.strftime("%Y-%m-%d") == today_str]
            if not e_day.empty:
                e_curr = float(e_day['Close'].iloc[-1])
                e_vwap = float((e_day['Close'] * e_day['Volume']).sum() / max(float(e_day['Volume'].sum()), 1.0))

        # 5分K KD 交叉狀態
        low9 = t_day['Low'].rolling(9, min_periods=1).min()
        high9 = t_day['High'].rolling(9, min_periods=1).max()
        rsv = ((t_day['Close'] - low9) / (high9 - low9).replace(0, np.nan) * 100).fillna(50)
        k_val = rsv.ewm(com=2, adjust=False).mean()
        d_val = k_val.ewm(com=2, adjust=False).mean()
        kd_bull = float(k_val.iloc[-1]) > float(d_val.iloc[-1])

        signals = [
            ("加權站上開盤", curr_p > open_p),
            ("0050 站上均價", e_curr > e_vwap),
            ("加權在區間上半部", curr_p > (high_p + low_p) / 2.0),
            ("加權當日上漲", curr_p > prev_c),
            ("加權斜率向上", curr_p > float(t_day['Close'].iloc[-3]) if len(t_day) >= 3 else curr_p > open_p),
            ("5分K KD金叉偏多", kd_bull),
            ("守穩第一根低點", curr_p >= float(t_day['Low'].iloc[0])),
            ("守穩昨日低點", curr_p >= prev_low)
        ]
        score = sum(1 if ok else -1 for _, ok in signals)
        advice = "建議做多" if score >= 2 else ("建議做空" if score <= -2 else "偏弱/區間震盪")
        return {
            "score": score,
            "advice": advice,
            "curr": int(round(curr_p)),
            "chg_pct": round((curr_p - prev_c) / prev_c * 100, 2),
            "k": round(float(k_val.iloc[-1]), 1),
            "d": round(float(d_val.iloc[-1]), 1),
            "kd_status": "金叉" if kd_bull else "死叉",
            "signals": signals
        }
    except Exception:
        return {"score": 0, "advice": "讀取異常", "signals": []}


def compute_luxalgo_smc_full(
    df: pd.DataFrame,
    swing_length: int = 50,
    internal_length: int = 5,
    eq_length: int = 3,
    eq_threshold: float = 0.1,
    max_internal_ob: int = 5,
    max_swing_ob: int = 5,
    mitigation_close: bool = False
) -> dict:
    """
    完整轉換 LuxAlgo Smart Money Concepts (SMC) Pine Script 核心演算法：
    包含 Internal & Swing 的 BOS / CHoCH、ATR(200) 高波動過濾 Order Blocks、
    EQH / EQL 流動性等高/等低線、Fair Value Gaps (FVG) 與 Premium/Discount 溢折價區。
    """
    if df is None or len(df) < 10:
        return {
            'structures': [], 'internal_obs': [], 'swing_obs': [],
            'eq_levels': [], 'fvgs': [], 'pd_zones': None,
            'swing_bias': 0, 'latest_tag': '無'
        }

    high = df['High'].values.astype(float)
    low = df['Low'].values.astype(float)
    close = df['Close'].values.astype(float)
    n = len(df)

    eff_swing_len = min(swing_length, max(10, n // 3))

    # 1. 波動率過濾 (ATR 200) 與 parsedHighs / parsedLows
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    atr200 = pd.Series(tr).ewm(alpha=1 / 200, adjust=False).mean().values

    high_vol_bar = (high - low) >= (2.0 * atr200)
    parsed_high = np.where(high_vol_bar, low, high)
    parsed_low = np.where(high_vol_bar, high, low)

    # 2. 波段腿部狀態判定 leg(size): 0=BEARISH_LEG, 1=BULLISH_LEG
    def compute_legs(size: int) -> np.ndarray:
        legs = np.zeros(n, dtype=int)
        curr_leg = 0
        for i in range(size, n):
            w_high = np.max(high[i - size + 1:i + 1])
            w_low = np.min(low[i - size + 1:i + 1])
            if high[i - size] > w_high:
                curr_leg = 0
            elif low[i - size] < w_low:
                curr_leg = 1
            legs[i] = curr_leg
        return legs

    swing_legs = compute_legs(eff_swing_len)
    internal_legs = compute_legs(internal_length)
    eq_legs = compute_legs(eq_length)

    swing_high = {'level': np.nan, 'crossed': False, 'idx': 0}
    swing_low = {'level': np.nan, 'crossed': False, 'idx': 0}
    internal_high = {'level': np.nan, 'crossed': False, 'idx': 0}
    internal_low = {'level': np.nan, 'crossed': False, 'idx': 0}
    eq_high = {'level': np.nan, 'idx': 0}
    eq_low = {'level': np.nan, 'idx': 0}

    swing_bias = 0
    internal_bias = 0
    trailing_top = np.nan
    trailing_bottom = np.nan

    structures = []
    swing_obs = []
    internal_obs = []
    eq_levels = []
    fvgs = []

    def store_ob(ob_list: list, pivot_idx: int, cur_idx: int, bias: int, max_keep: int):
        if pivot_idx >= cur_idx:
            return
        if bias == 1:
            rel_idx = int(np.argmin(parsed_low[pivot_idx:cur_idx])) + pivot_idx
        else:
            rel_idx = int(np.argmax(parsed_high[pivot_idx:cur_idx])) + pivot_idx
        ob_list.insert(0, {
            'top': float(parsed_high[rel_idx]),
            'bottom': float(parsed_low[rel_idx]),
            'start_idx': rel_idx,
            'end_idx': n - 1,
            'bias': bias,
            'mitigated': False
        })
        if len(ob_list) > max_keep * 3:
            ob_list.pop()

    for i in range(1, n):
        if not np.isnan(trailing_top):
            trailing_top = max(trailing_top, high[i])
        if not np.isnan(trailing_bottom):
            trailing_bottom = min(trailing_bottom, low[i])

        # Swing Pivot
        if i >= eff_swing_len:
            diff = swing_legs[i] - swing_legs[i - 1]
            p_idx = i - eff_swing_len
            if diff == -1:
                swing_high.update({'level': high[p_idx], 'crossed': False, 'idx': p_idx})
                trailing_top = high[p_idx]
            elif diff == 1:
                swing_low.update({'level': low[p_idx], 'crossed': False, 'idx': p_idx})
                trailing_bottom = low[p_idx]

        # Internal Pivot
        if i >= internal_length:
            diff = internal_legs[i] - internal_legs[i - 1]
            p_idx = i - internal_length
            if diff == -1:
                internal_high.update({'level': high[p_idx], 'crossed': False, 'idx': p_idx})
            elif diff == 1:
                internal_low.update({'level': low[p_idx], 'crossed': False, 'idx': p_idx})

        # EQH / EQL
        if i >= eq_length:
            diff = eq_legs[i] - eq_legs[i - 1]
            p_idx = i - eq_length
            if diff == -1:
                if not np.isnan(eq_high['level']) and abs(eq_high['level'] - high[p_idx]) < eq_threshold * atr200[i]:
                    eq_levels.append({'type': 'EQH', 'price': float(high[p_idx]), 'start_idx': eq_high['idx'], 'end_idx': p_idx})
                eq_high.update({'level': high[p_idx], 'idx': p_idx})
            elif diff == 1:
                if not np.isnan(eq_low['level']) and abs(eq_low['level'] - low[p_idx]) < eq_threshold * atr200[i]:
                    eq_levels.append({'type': 'EQL', 'price': float(low[p_idx]), 'start_idx': eq_low['idx'], 'end_idx': p_idx})
                eq_low.update({'level': low[p_idx], 'idx': p_idx})

        # Internal Structure Break (BOS / CHoCH)
        if not np.isnan(internal_high['level']) and not internal_high['crossed'] and close[i] > internal_high['level']:
            tag = 'CHoCH' if internal_bias == -1 else 'BOS'
            internal_bias = 1
            internal_high['crossed'] = True
            structures.append({'level': 'Internal', 'tag': tag, 'bias': 1, 'price': float(internal_high['level']), 'start_idx': internal_high['idx'], 'end_idx': i})
            store_ob(internal_obs, internal_high['idx'], i, 1, max_internal_ob)

        if not np.isnan(internal_low['level']) and not internal_low['crossed'] and close[i] < internal_low['level']:
            tag = 'CHoCH' if internal_bias == 1 else 'BOS'
            internal_bias = -1
            internal_low['crossed'] = True
            structures.append({'level': 'Internal', 'tag': tag, 'bias': -1, 'price': float(internal_low['level']), 'start_idx': internal_low['idx'], 'end_idx': i})
            store_ob(internal_obs, internal_low['idx'], i, -1, max_internal_ob)

        # Swing Structure Break (BOS / CHoCH)
        if not np.isnan(swing_high['level']) and not swing_high['crossed'] and close[i] > swing_high['level']:
            tag = 'CHoCH' if swing_bias == -1 else 'BOS'
            swing_bias = 1
            swing_high['crossed'] = True
            structures.append({'level': 'Swing', 'tag': tag, 'bias': 1, 'price': float(swing_high['level']), 'start_idx': swing_high['idx'], 'end_idx': i})
            store_ob(swing_obs, swing_high['idx'], i, 1, max_swing_ob)

        if not np.isnan(swing_low['level']) and not swing_low['crossed'] and close[i] < swing_low['level']:
            tag = 'CHoCH' if swing_bias == 1 else 'BOS'
            swing_bias = -1
            swing_low['crossed'] = True
            structures.append({'level': 'Swing', 'tag': tag, 'bias': -1, 'price': float(swing_low['level']), 'start_idx': swing_low['idx'], 'end_idx': i})
            store_ob(swing_obs, swing_low['idx'], i, -1, max_swing_ob)

        # Order Block Mitigation
        bull_src = close[i] if mitigation_close else low[i]
        bear_src = close[i] if mitigation_close else high[i]
        for ob_list in (internal_obs, swing_obs):
            for ob in ob_list:
                if not ob['mitigated']:
                    if ob['bias'] == 1 and bull_src < ob['bottom']:
                        ob['mitigated'] = True
                        ob['end_idx'] = i
                    elif ob['bias'] == -1 and bear_src > ob['top']:
                        ob['mitigated'] = True
                        ob['end_idx'] = i

        # Fair Value Gaps (FVG)
        if i >= 2:
            if low[i] > high[i - 2] and close[i - 1] > high[i - 2]:
                fvgs.append({'bias': 1, 'top': float(low[i]), 'bottom': float(high[i - 2]), 'start_idx': i - 1, 'end_idx': min(n - 1, i + 4)})
            elif high[i] < low[i - 2] and close[i - 1] < low[i - 2]:
                fvgs.append({'bias': -1, 'top': float(low[i - 2]), 'bottom': float(high[i]), 'start_idx': i - 1, 'end_idx': min(n - 1, i + 4)})

    active_internal = [ob for ob in internal_obs if not ob['mitigated']][:max_internal_ob]
    active_swing = [ob for ob in swing_obs if not ob['mitigated']][:max_swing_ob]

    pd_zones = None
    if not np.isnan(trailing_top) and not np.isnan(trailing_bottom) and trailing_top > trailing_bottom:
        pd_zones = {
            'top': float(trailing_top),
            'premium_bottom': float(0.95 * trailing_top + 0.05 * trailing_bottom),
            'equilibrium': float((trailing_top + trailing_bottom) / 2.0),
            'discount_top': float(0.95 * trailing_bottom + 0.05 * trailing_top),
            'bottom': float(trailing_bottom)
        }

    latest_tag = "無"
    if structures:
        last_s = structures[-1]
        side_str = "多頭" if last_s['bias'] == 1 else "空頭"
        latest_tag = f"{last_s['level']} {side_str} {last_s['tag']}"

    return {
        'structures': structures[-24:],
        'internal_obs': active_internal,
        'swing_obs': active_swing,
        'eq_levels': eq_levels[-10:],
        'fvgs': fvgs[-12:],
        'pd_zones': pd_zones,
        'swing_bias': swing_bias,
        'latest_tag': latest_tag
    }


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
        smc = compute_luxalgo_smc_full(df)
        net_inst = int(inst_map.get(code, 0))
        is_bull = popco['side'] == "BULL"
        entry_t = "09:05 - 09:20" if mode == "pre" else ("09:35 站穩均價" if mode == "intraday" else "明日開盤觀察")

        smc_bonus = 5 if (is_bull and smc['swing_bias'] == 1) or (not is_bull and smc['swing_bias'] == -1) else 0
        rev_tag = meta.get('rev_tag', '無')
        item = {
            "code": code, "name": name, "entry_time": entry_t,
            "entry_price": popco['entry'], "take_profit": popco['tp'],
            "stop_loss": popco['sl'],
            "reason": f"Lv.{popco['level']} | {rev_tag} | SMC:{smc['latest_tag']} | 法人{net_inst:+d}張",
            "score": popco['level'] * 10 + smc_bonus + abs(net_inst) / 1000.0
        }
        (long_list if is_bull else short_list).append(item)

    long_list.sort(key=lambda x: x['score'], reverse=True)
    short_list.sort(key=lambda x: x['score'], reverse=True)
    return long_list[:5], short_list[:5]


def format_alert_message(title, summary, long_list, short_list):
    now_str = datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M")
    msg = f"📊 <b>【POPCO V1 × Muse 量化雷達】{title}</b>\n🕒 時間：{now_str} (台北時間)\n💡 <b>策略重點：</b>{summary}\n━━━━━━━━━━━━━━━━━━\n"
    msg += "♦️ <b>紅菱形強勢區（偏多 Top 5，含破底翻加權）</b>\n"
    for it in long_list:
        msg += f"▪️ <b>{it['code']} {it['name']}</b> ({it['reason']})\n   • 進場：{it['entry_time']} | 區間 <code>{it['entry_price']}</code>\n   • 停利：<code>{it['take_profit']}</code> | 停損：<code>{it['stop_loss']}</code>\n"
    msg += "\n❇️ <b>綠菱形弱勢區（偏空 Top 5，反彈觀察）</b>\n"
    for it in short_list:
        msg += f"▪️ <b>{it['code']} {it['name']}</b> ({it['reason']})\n   • 進場：{it['entry_time']} | 區間 <code>{it['entry_price']}</code>\n   • 停利：<code>{it['take_profit']}</code> | 停損：<code>{it['stop_loss']}</code>\n"
    return msg


def job_0830(token="", chat_id=""):
    l, s = analyze_candidates("pre")
    return send_telegram_msg(format_alert_message("08:30 盤前早報", "POPCO V1 五級菱形 + 破底翻偵測 + LuxAlgo SMC 共振", l, s), token, chat_id)


def job_0930(token="", chat_id=""):
    l, s = analyze_candidates("intraday")
    return send_telegram_msg(format_alert_message("09:30 盤中即時動能", "證交所 MIS 零延遲報價與早盤動能確認", l, s), token, chat_id)


def job_1530(token="", chat_id=""):
    l, s = analyze_candidates("post")
    inst_df = fetch_institutional_data()
    note = "三大法人籌碼已更新"
    if not inst_df.empty:
        top3 = inst_df.sort_values(by="法人合計張數", ascending=False).head(3)
        note = f"[{inst_df['資料日期'].iloc[0]}] 法人買超前三：" + "、".join([f"{r['證券名稱']}({int(r['法人合計張數']):+d}張)" for _, r in top3.iterrows()])
    return send_telegram_msg(format_alert_message("15:30 盤後法人籌碼", note, l, s), token, chat_id)
