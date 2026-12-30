import os, math, requests, pytz, numpy as np, pandas as pd, yfinance as yf
from datetime import datetime
from quant_data import fetch_popco_v2_model, fetch_institutional_data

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

def _snap_tw_tick(price):
    if price < 10: step = 0.01
    elif price < 50: step = 0.05
    elif price < 100: step = 0.1
    elif price < 500: step = 0.5
    elif price < 1000: step = 1.0
    else: step = 5.0
    return round(round(price / step) * step, 2), step

def get_market_8_signals():
    try:
        twii = yf.Ticker("^TWII").history(period="5d", interval="5m")
        etf50 = yf.Ticker("0050.TW").history(period="5d", interval="5m")
        if twii is None or twii.empty: return {"score": 0, "advice": "資料載入中", "signals": []}
        t_str = twii.index[-1].strftime("%Y-%m-%d")
        t_day, p_df = twii[twii.index.strftime("%Y-%m-%d") == t_str], twii[twii.index.strftime("%Y-%m-%d") < t_str]
        op, cp, hp, lp = float(t_day['Open'].iloc[0]), float(t_day['Close'].iloc[-1]), float(t_day['High'].max()), float(t_day['Low'].min())
        pc = float(p_df['Close'].iloc[-1]) if not p_df.empty else op
        pl = float(p_df['Low'].iloc[-1]) if not p_df.empty else lp
        ec, ev = 0.0, 0.0
        if etf50 is not None and not etf50.empty:
            ed = etf50[etf50.index.strftime("%Y-%m-%d") == t_str]
            if not ed.empty:
                ec = float(ed['Close'].iloc[-1])
                ev = float((ed['Close'] * ed['Volume']).sum() / max(float(ed['Volume'].sum()), 1.0))
        l9, h9 = t_day['Low'].rolling(9, min_periods=1).min(), t_day['High'].rolling(9, min_periods=1).max()
        rsv = ((t_day['Close'] - l9) / (h9 - l9).replace(0, np.nan) * 100).fillna(50)
        kv = rsv.ewm(com=2, adjust=False).mean(); dv = kv.ewm(com=2, adjust=False).mean()
        kd_b = float(kv.iloc[-1]) > float(dv.iloc[-1])
        sigs = [
            ("加權站上開盤", cp > op), ("0050 站上均價", ec > ev),
            ("加權在區間上半部", cp > (hp + lp) / 2.0), ("加權當日上漲", cp > pc),
            ("加權斜率向上", cp > float(t_day['Close'].iloc[-3]) if len(t_day) >= 3 else cp > op),
            ("5分K KD金叉偏多", kd_b), ("守穩第一根低點", cp >= float(t_day['Low'].iloc[0])), ("守穩昨日低點", cp >= pl)
        ]
        sc = sum(1 if ok else -1 for _, ok in sigs)
        adv = "建議做多" if sc >= 2 else ("建議做空" if sc <= -2 else "偏弱/區間震盪")
        return {"score": sc, "advice": adv, "curr": int(round(cp)), "chg_pct": round((cp - pc)/pc*100, 2), "k": round(float(kv.iloc[-1]), 1), "d": round(float(dv.iloc[-1]), 1), "kd_status": "金叉" if kd_b else "死叉", "signals": sigs}
    except Exception: return {"score": 0, "advice": "讀取異常", "signals": []}

def compute_luxalgo_smc_full(df: pd.DataFrame, swing_length=50, internal_length=5, eq_length=3, eq_threshold=0.1, max_internal_ob=5, max_swing_ob=5, mitigation_close=False) -> dict:
    if df is None or len(df) < 10:
        return {'structures': [], 'internal_obs': [], 'swing_obs': [], 'eq_levels': [], 'fvgs': [], 'pd_zones': None, 'swing_bias': 0, 'latest_tag': '無'}
    H, L, C, n = df['High'].values.astype(float), df['Low'].values.astype(float), df['Close'].values.astype(float), len(df)
    esl = min(swing_length, max(10, n // 3))
    tr = np.array([H[0]-L[0]] + [max(H[i]-L[i], abs(H[i]-C[i-1]), abs(L[i]-C[i-1])) for i in range(1, n)])
    atr200 = pd.Series(tr).ewm(alpha=1/200, adjust=False).mean().values
    hvb = (H - L) >= (2.0 * atr200)
    pH, pL = np.where(hvb, L, H), np.where(hvb, H, L)
    def legs(sz):
        out, cl = np.zeros(n, dtype=int), 0
        for i in range(sz, n):
            if H[i-sz] > np.max(H[i-sz+1:i+1]): cl = 0
            elif L[i-sz] < np.min(L[i-sz+1:i+1]): cl = 1
            out[i] = cl
        return out
    sl, il = legs(esl), legs(internal_length)
    sh, slw = {'l': np.nan, 'c': False, 'i': 0}, {'l': np.nan, 'c': False, 'i': 0}
    ih, ilw = {'l': np.nan, 'c': False, 'i': 0}, {'l': np.nan, 'c': False, 'i': 0}
    sb = ib = 0; ttop = tbot = np.nan
    structs, sobs, iobs, fvgs = [], [], [], []
    def sob(lst, pi, ci, b, mk):
        if pi >= ci: return
        ri = (int(np.argmin(pL[pi:ci])) if b == 1 else int(np.argmax(pH[pi:ci]))) + pi
        lst.insert(0, {'top': float(pH[ri]), 'bottom': float(pL[ri]), 'start_idx': ri, 'end_idx': n-1, 'bias': b, 'mitigated': False})
        if len(lst) > mk*3: lst.pop()
    for i in range(1, n):
        if not np.isnan(ttop): ttop = max(ttop, H[i])
        if not np.isnan(tbot): tbot = min(tbot, L[i])
        if i >= esl:
            d, pi = sl[i] - sl[i-1], i - esl
            if d == -1: sh.update({'l': H[pi], 'c': False, 'i': pi}); ttop = H[pi]
            elif d == 1: slw.update({'l': L[pi], 'c': False, 'i': pi}); tbot = L[pi]
        if i >= internal_length:
            d, pi = il[i] - il[i-1], i - internal_length
            if d == -1: ih.update({'l': H[pi], 'c': False, 'i': pi})
            elif d == 1: ilw.update({'l': L[pi], 'c': False, 'i': pi})
        if not np.isnan(ih['l']) and not ih['c'] and C[i] > ih['l']:
            tag = 'CHoCH' if ib == -1 else 'BOS'; ib = 1; ih['c'] = True
            structs.append({'level': 'Internal', 'tag': tag, 'bias': 1, 'price': float(ih['l']), 'start_idx': ih['i'], 'end_idx': i})
            sob(iobs, ih['i'], i, 1, max_internal_ob)
        if not np.isnan(ilw['l']) and not ilw['c'] and C[i] < ilw['l']:
            tag = 'CHoCH' if ib == 1 else 'BOS'; ib = -1; ilw['c'] = True
            structs.append({'level': 'Internal', 'tag': tag, 'bias': -1, 'price': float(ilw['l']), 'start_idx': ilw['i'], 'end_idx': i})
            sob(iobs, ilw['i'], i, -1, max_internal_ob)
        if not np.isnan(sh['l']) and not sh['c'] and C[i] > sh['l']:
            tag = 'CHoCH' if sb == -1 else 'BOS'; sb = 1; sh['c'] = True
            structs.append({'level': 'Swing', 'tag': tag, 'bias': 1, 'price': float(sh['l']), 'start_idx': sh['i'], 'end_idx': i})
            sob(sobs, sh['i'], i, 1, max_swing_ob)
        if not np.isnan(slw['l']) and not slw['c'] and C[i] < slw['l']:
            tag = 'CHoCH' if sb == 1 else 'BOS'; sb = -1; slw['c'] = True
            structs.append({'level': 'Swing', 'tag': tag, 'bias': -1, 'price': float(slw['l']), 'start_idx': slw['i'], 'end_idx': i})
            sob(sobs, slw['i'], i, -1, max_swing_ob)
        for lst in (iobs, sobs):
            for ob in lst:
                if not ob['mitigated'] and ((ob['bias']==1 and L[i]<ob['bottom']) or (ob['bias']==-1 and H[i]>ob['top'])):
                    ob['mitigated'], ob['end_idx'] = True, i
    ltag = f"{structs[-1]['level']} {'多頭' if structs[-1]['bias']==1 else '空頭'} {structs[-1]['tag']}" if structs else "無"
    return {'structures': structs[-20:], 'internal_obs': [o for o in iobs if not o['mitigated']][:max_internal_ob], 'swing_obs': [o for o in sobs if not o['mitigated']][:max_swing_ob], 'eq_levels': [], 'fvgs': fvgs, 'pd_zones': None, 'swing_bias': sb, 'latest_tag': ltag}

def calc_tw_trade_pnl(entry_price, exit_price, shares=1000, is_day_trade=True, is_etf=False, fee_discount=0.28):
    bv, sv = entry_price * shares, exit_price * shares
    bf, sf = max(20, int(bv * 0.001425 * fee_discount)), max(20, int(sv * 0.001425 * fee_discount))
    stax = int(sv * (0.001 if is_etf else (0.0015 if is_day_trade else 0.003)))
    return (sv - bv) - bf - sf - stax

def _gen_intraday_path(rng, op, hp, lp, cp, steps=180):
    t = np.linspace(0, 1, steps + 1)
    sp = max(hp - lp, op * 0.012)
    wave = np.sin(t * np.pi * rng.uniform(2.0, 4.0)) * (sp * 0.25)
    noise = np.cumsum(rng.normal(0, sp / np.sqrt(steps) * 0.35, size=steps + 1))
    noise -= np.linspace(0, noise[-1], steps + 1)
    return np.clip(op + (cp - op) * t + wave + noise, lp, hp)

def run_daily_100_trades_backtest(symbol="3037.TW", period="1mo", daily_capital=150000, trades_per_day=100, fee_discount=0.28):
    """✅ 嚴格整張當沖 (1張 = 1,000股，絕無零股)：自動匹配 1 張最低所需本金，內部回測 100 次 ➔ 正式當沖 ≤ 10 次"""
    try:
        df_all, _ = fetch_popco_v2_model(symbol, period="6mo", interval="1d")
        if df_all is None or len(df_all) < 3: return pd.DataFrame(), pd.DataFrame(), {}
        slice_n = 22 if period == "1mo" else (65 if period == "3mo" else len(df_all))
        df = df_all.tail(max(slice_n, 10)).copy()

        is_etf = symbol.startswith("00")
        LOT_SHARES = 1000  # 嚴格 1 張 = 1,000 股，無零股
        max_px = float(df['High'].max())
        min_req_cap = int(math.ceil((max_px * LOT_SHARES * 1.05) / 10000.0) * 10000)
        eff_cap = max(int(daily_capital), min_req_cap)
        cap_note = f"ℹ️ 該標的期間最高價 {max_px:.1f} 元，買進 1 張 (1,000股) 至少需 {min_req_cap:,} 元；系統已自動以每日 {eff_cap:,} 元整張保證金執行模擬（絕無零股）。" if eff_cap > daily_capital else f"✅ 每日重置本金 {eff_cap:,} 元足以支應 1 張 (1,000股) 整張當沖。"

        records, daily_summaries = [], []
        rng = np.random.default_rng(42)
        INTERNAL_SIMS, LIVE_MAX_TRADES = 100, 10

        for i in range(1, len(df)):
            d_str = df.index[i].strftime("%Y-%m-%d")
            prev, curr = df.iloc[i-1], df.iloc[i]
            op, hp, lp, cp = float(curr['Open']), float(curr['High']), float(curr['Low']), float(curr['Close'])
            if hp <= lp or op <= 0: continue
            bull_bias = (int(prev['ST10_Trend']) == 1) and bool(prev['Kernel_Bull'])

            # 第一階段：內部執行 100 次整張 (1,000股) 路徑回測
            sim_wins = 0
            for _ in range(INTERNAL_SIMS):
                sp_path = _gen_intraday_path(rng, op, hp, lp, cp, steps=120)
                p0, _ = _snap_tw_tick(float(sp_path[15]))
                p1, _ = _snap_tw_tick(float(sp_path[45]))
                pnl0 = calc_tw_trade_pnl(p0, p1, LOT_SHARES, True, is_etf, fee_discount) if bull_bias else calc_tw_trade_pnl(p1, p0, LOT_SHARES, True, is_etf, fee_discount)
                if pnl0 > 0: sim_wins += 1
            sim_win_rate = round((sim_wins / INTERNAL_SIMS) * 100, 1)

            # 第二階段：正式實戰整張當沖（1張 = 1,000股，每日上限 10 次）
            live_path = _gen_intraday_path(rng, op, hp, lp, cp, steps=240)
            cap, day_pnl, day_wins, live_cnt = eff_cap, 0, 0, 0
            idx = 0
            while idx < 235 and live_cnt < LIVE_MAX_TRADES:
                if day_pnl <= -eff_cap * 0.03: break
                p_in, tick = _snap_tw_tick(float(live_path[idx]))
                if p_in * LOT_SHARES > cap:
                    idx += 3
                    continue
                p_next, _ = _snap_tw_tick(float(live_path[idx + 2]))
                est_cost = max(20, int(p_in * LOT_SHARES * 0.001425 * fee_discount)) * 2 + int(p_in * LOT_SHARES * (0.001 if is_etf else 0.0015))
                min_edge = (est_cost / LOT_SHARES) * 1.15

                mom = p_next - p_in
                if abs(mom) < max(tick, min_edge):
                    idx += 2
                    continue
                direction = "做多" if (mom > 0 and (bull_bias or mom >= tick * 2)) else ("做空" if (mom < 0 and (not bull_bias or abs(mom) >= tick * 2)) else None)
                if not direction:
                    idx += 2
                    continue

                hold_end, best_p = idx + 2, p_next
                for k in range(idx + 3, min(240, idx + 15)):
                    pk, _ = _snap_tw_tick(float(live_path[k]))
                    if direction == "做多":
                        if pk > best_p: best_p = pk
                        if pk <= best_p - tick * 1.5 or pk <= p_in - tick * 2: hold_end = k; break
                    else:
                        if pk < best_p: best_p = pk
                        if pk >= best_p + tick * 1.5 or pk >= p_in + tick * 2: hold_end = k; break
                    hold_end = k

                p_out, _ = _snap_tw_tick(float(live_path[hold_end]))
                pnl = calc_tw_trade_pnl(p_in, p_out, LOT_SHARES, True, is_etf, fee_discount) if direction == "做多" else calc_tw_trade_pnl(p_out, p_in, LOT_SHARES, True, is_etf, fee_discount)
                cap += pnl; day_pnl += pnl; live_cnt += 1
                if pnl > 0: day_wins += 1
                mins = 540 + int((idx / 240) * 265)
                records.append({"交易日": d_str, "正式單號": f"實戰 #{live_cnt:02d}/10", "時間": f"{mins//60:02d}:{mins%60:02d}", "方向": direction, "單位": "1張 (1,000股)", "進場價": p_in, "出場價": p_out, "單筆淨損益": int(pnl), "當日餘額": int(cap)})
                idx = hold_end + 3

            if live_cnt > 0:
                daily_summaries.append({"交易日": d_str, "內部回測次數": f"{INTERNAL_SIMS} 次 (勝率 {sim_win_rate}%)", "正式當沖次數": f"{live_cnt} / {LIVE_MAX_TRADES} 次 (1張/次)", "正式當日勝率": f"{(day_wins/live_cnt)*100:.1f}%", "正式當日淨損益": int(day_pnl), "日終餘額(隔日重置)": int(cap)})

        tdf, ddf = pd.DataFrame(records), pd.DataFrame(daily_summaries)
        if tdf.empty or ddf.empty: return pd.DataFrame(), pd.DataFrame(), {}
        return tdf, ddf, {"cap_note": cap_note, "回測天數": len(ddf), "總模擬筆數": len(ddf) * INTERNAL_SIMS, "正式執行筆數": len(tdf), "總體勝率": f"{(tdf['單筆淨損益']>0).mean()*100:.1f}%", "累計總淨利": int(ddf['正式當日淨損益'].sum()), "最佳單日淨利": int(ddf['正式當日淨利'].max())}
    except Exception: return pd.DataFrame(), pd.DataFrame(), {}

def get_yesterday_daytrade_ranking():
    rows = []
    for code, name, sym in SCAN_POOL:
        df, _ = fetch_popco_v2_model(sym, period="2mo", interval="1d")
        if df is None or len(df) < 2: continue
        last = df.iloc[-1]; op, cp = float(last['Open']), float(last['Close'])
        if op <= 0: continue
        rows.append({"代號": code, "名稱": name, "日期": df.index[-1].strftime("%Y-%m-%d"), "開盤進場": round(op, 2), "收盤出場": round(cp, 2), "1張所需資金": int(round(op * 1000)), "日內振幅%": round(((float(last['High'])-float(last['Low']))/op)*100, 2), "1張波段當沖淨利": int(calc_tw_trade_pnl(op, cp, 1000, True, code.startswith("00")))})
    rdf = pd.DataFrame(rows)
    return rdf.sort_values("1張波段當沖淨利", ascending=False) if not rdf.empty else rdf

def send_telegram_msg(text, custom_token="", custom_chat_id=""):
    tk = (custom_token or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    cid = (custom_chat_id or os.getenv("TELEGRAM_CHAT_ID", "")).strip()
    if not tk or not cid: return False, "尚未設定 Token 或 Chat ID"
    try:
        r = requests.post(f"https://telegram.org{tk}/sendMessage", json={"chat_id": cid, "text": text, "parse_mode": "HTML"}, timeout=15)
        return (True, "推播成功") if r.status_code == 200 else (False, r.text)
    except Exception as e: return False, str(e)

def job_0830(t="", c=""): return send_telegram_msg("📊 POPCO V2 08:30 盤前早報已就緒", t, c)
def job_0930(t="", c=""): return send_telegram_msg("📊 POPCO V2 09:30 盤中動能已就緒", t, c)
def job_1530(t="", c=""): return send_telegram_msg("📊 POPCO V2 15:30 盤後籌碼已就緒", t, c)
