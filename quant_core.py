import math, requests
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta, timezone

import qc_market as qm
from qc_market import (
    TW_TZ, H_TWSE, H_OPEN, H_TPEX,
    clear_all_market_caches, format_sym_name, resolve_free_query,
    fetch_history_raw, fetch_twse_all_liquid, fetch_market_breadth_and_sectors,
    is_tw_trading_day, parse_float, cached_download_history_daily,
    cached_download_intraday, merge_tw_daily, patch_latest_day_from_intraday
)

@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_tw_valuation_table():
    h, val_map = {"User-Agent": "Mozilla/5.0"}, {}
    def _get_twse_bwibbu():
        m = {}
        try:
            res = requests.get(f"{H_OPEN}/exchangeReport/BWIBBU_ALL", headers=h, timeout=8, verify=False).json()
            if isinstance(res, list):
                for it in res:
                    c = str(it.get("Code", "")).strip()
                    if c:
                        m[c] = {"pe": parse_float(it.get("PEratio")), "dy": parse_float(it.get("DividendYield")), "pb": parse_float(it.get("PBratio"))}
        except Exception:
            pass
        return m

    def _get_tpex_per():
        m = {}
        try:
            res = requests.get(f"{H_TPEX}/openapi/v1/tpex_mainboard_peratio_analysis", headers=h, timeout=8, verify=False).json()
            if isinstance(res, list):
                for it in res:
                    c = str(it.get("SecuritiesCompanyCode", "")).strip()
                    if c:
                        m[c] = {"pe": parse_float(it.get("PriceEarningRatio")), "dy": parse_float(it.get("YieldRatio")), "pb": parse_float(it.get("PriceBookRatio"))}
        except Exception:
            pass
        return m

    with ThreadPoolExecutor(max_workers=2) as ex:
        val_map.update(ex.submit(_get_twse_bwibbu).result())
        val_map.update(ex.submit(_get_tpex_per).result())
    return val_map

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fundamental_quant_models(cid, is_tw=True, close_price=0.0):
    is_etf = (is_tw and cid.startswith("00")) or (not is_tw and cid.upper() in ["SPY", "QQQ", "SOXX", "CIBR", "BUG", "HACK", "ARKK"])
    res = {"applicable": not is_etf, "pe": 0.0, "dy": 0.0, "pb": 0.0, "eps_ttm": 0.0, "rev_yoy": 0.0, "earn_growth": 0.0, "peg": 0.0, "div_cash": 0.0, "river_zone": "無適用估值", "river_bands": {}, "floor_5pct": 0.0, "floor_6pct": 0.0, "davis_score": 60, "davis_tag": "ETF/指數純技術模式" if is_etf else "估值中性", "is_low_pe_river": False, "is_high_pe_warning": False, "high_pe_reason": ""}
    if is_etf:
        return res
    if is_tw:
        v = _fetch_tw_valuation_table().get(cid)
        if v:
            res["pe"], res["dy"], res["pb"] = v["pe"], v["dy"], v["pb"]
            if v["pe"] > 0 and close_price > 0:
                res["eps_ttm"] = round(close_price / v["pe"], 2)
            if v["dy"] > 0 and close_price > 0:
                res["div_cash"] = round(close_price * (v["dy"] / 100.0), 2)
    try:
        y_info = yf.Ticker(f"{cid}.TW" if is_tw else cid).info
        if y_info:
            if res["pe"] <= 0: res["pe"] = float(y_info.get("trailingPE") or y_info.get("forwardPE") or 0.0)
            if res["eps_ttm"] <= 0: res["eps_ttm"] = float(y_info.get("trailingEps") or 0.0)
            if res["dy"] <= 0 and y_info.get("dividendYield"): res["dy"] = round(float(y_info["dividendYield"]) * 100.0, 2)
            if res["div_cash"] <= 0 and y_info.get("dividendRate"): res["div_cash"] = float(y_info["dividendRate"])
            res["rev_yoy"] = round(float(y_info.get("revenueGrowth") or 0.0) * 100.0, 1)
            res["earn_growth"] = round(float(y_info.get("earningsGrowth") or 0.0) * 100.0, 1)
    except Exception:
        pass

    pe, eps = res["pe"], res["eps_ttm"]
    if eps > 0:
        res["river_bands"] = {"10x(低估底)": round(eps * 10, 1), "15x(偏低合理)": round(eps * 15, 1), "20x(中軸合理)": round(eps * 20, 1), "25x(偏高上緣)": round(eps * 25, 1), "32x(同業警戒)": round(eps * 32, 1)}
        if pe > 0:
            if pe <= 15.0:
                res["river_zone"] = "🟢 河流低檔區 (≤15x 低估)"
                res["is_low_pe_river"] = True
            elif pe <= 22.0:
                res["river_zone"] = "🔵 河流中下緣 (15~22x 合理)"
                if pe <= 18.0: res["is_low_pe_river"] = True
            elif pe <= 32.0:
                res["river_zone"] = "🟠 河流偏高區 (22~32x)"
            else:
                res["river_zone"] = "🔴 突破河流上緣 (>32x 過熱)"
                res["is_high_pe_warning"] = True
                res["high_pe_reason"] = f"目前 PE {pe:.1f}x 已超過同業平均/河流上緣(32x)"
    elif pe <= 0:
        res["river_zone"] = "⚪ 虧損轉機股 (改看營收與籌碼)"

    g_rate = max(res["earn_growth"], res["rev_yoy"])
    if pe > 0 and g_rate > 5.0: res["peg"] = round(pe / g_rate, 2)
    if res["div_cash"] > 0:
        res["floor_5pct"] = round(res["div_cash"] / 0.05, 1)
        res["floor_6pct"] = round(res["div_cash"] / 0.06, 1)

    score, tags = 55, []
    if 6.0 <= pe <= 18.0: score += 20; tags.append(f"低PE({pe:.1f}x)")
    elif 18.0 < pe <= 26.0: score += 10; tags.append(f"合理PE({pe:.1f}x)")
    elif pe > 32.0: score -= 12; tags.append(f"高估值({pe:.1f}x)")
    if res["earn_growth"] >= 20.0 or res["rev_yoy"] >= 15.0: score += 18; tags.append("獲利高成長")
    elif res["rev_yoy"] > 0 or res["earn_growth"] > 0: score += 8; tags.append("營收正成長")
    if res["dy"] >= 4.5: score += 8; tags.append(f"高殖息({res['dy']:.1f}%)")

    res["davis_score"] = int(np.clip(score, 25, 98))
    if res["davis_score"] >= 80: res["davis_tag"] = "🔥 戴維斯雙擊共振 (" + "/".join(tags[:2]) + ")"
    elif tags: res["davis_tag"] = "｜".join(tags[:2])
    return res

@st.cache_data(ttl=120, show_spinner=False)
def _get_twii_daily_pct():
    try:
        idx_df = cached_download_intraday("^TWII", "5d", "1d")
        if idx_df is not None and len(idx_df) >= 2:
            c0, c1 = float(idx_df["Close"].iloc[-2]), float(idx_df["Close"].iloc[-1])
            if c0 > 0: return (c1 - c0) / c0 * 100.0
    except Exception:
        pass
    return 0.0

def calc_epanechnikov_kernel(series, bandwidth=14):
    bw = max(2, int(bandwidth))
    w = np.array([max(0.0, 0.75 * (1.0 - ((i ** 2) / (bw ** 2)) ** 2)) for i in range(bw)])
    w /= w.sum() or 1.0
    vals = series.values
    out = pd.Series([sum((vals[idx - i] if idx - i >= 0 else vals[0]) * w[i] for i in range(bw)) for idx in range(len(vals))], index=series.index)
    return out, (out > out.shift(1))

def calc_supertrend_multi(df, periods=10, multiplier=3.0):
    hl2 = (df['High'] + df['Low']) / 2.0
    tr = pd.concat([df['High'] - df['Low'], (df['High'] - df['Close'].shift(1)).abs(), (df['Low'] - df['Close'].shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / periods, adjust=False).mean()
    up, dn, close, trend = np.array(hl2 - multiplier * atr, float), np.array(hl2 + multiplier * atr, float), np.array(df['Close'], float), np.ones(len(df), int)
    for i in range(1, len(df)):
        up[i] = max(up[i], up[i - 1]) if close[i - 1] > up[i - 1] else up[i]
        dn[i] = min(dn[i], dn[i - 1]) if close[i - 1] < dn[i - 1] else dn[i]
        trend[i] = 1 if (trend[i - 1] == -1 and close[i] > dn[i - 1]) else (-1 if (trend[i - 1] == 1 and close[i] < up[i - 1]) else trend[i - 1])
    return np.where(trend == 1, up, np.nan), np.where(trend == -1, dn, np.nan), trend

def calc_sqzmom_lb(df, length=20, lengthKC=20, multKC=1.5):
    src, ma = df['Close'], df['Close'].rolling(lengthKC, min_periods=5).mean()
    basis, dev = src.rolling(length, min_periods=5).mean(), multKC * src.rolling(length, min_periods=5).std(ddof=0)
    tr = pd.concat([df['High'] - df['Low'], (df['High'] - df['Close'].shift(1)).abs(), (df['Low'] - df['Close'].shift(1)).abs()], axis=1).max(axis=1)
    rangema = tr.rolling(lengthKC, min_periods=5).mean()
    sqzOn = ((basis - dev) > (ma - rangema * multKC)) & ((basis + dev) < (ma + rangema * multKC))
    sqzOff = ((basis - dev) < (ma - rangema * multKC)) & ((basis + dev) > (ma + rangema * multKC))
    mid = ((df['High'].rolling(lengthKC, min_periods=5).max() + df['Low'].rolling(lengthKC, min_periods=5).min()) / 2.0 + ma) / 2.0
    delta, val, x = (src - mid).fillna(0).values, np.zeros(len(df)), np.arange(lengthKC)
    for i in range(lengthKC - 1, len(df)):
        y = delta[i - lengthKC + 1 : i + 1]
        if not np.isnan(y).any():
            m, b = np.polyfit(x, y, 1)
            val[i] = m * (lengthKC - 1) + b
    vs = pd.Series(val, index=df.index)
    pvs = vs.shift(1).fillna(0)
    sqz_colors = ['#ef4444' if (v > 0 and v >= pv) else ('#991b1b' if v > 0 else ('#22c55e' if v <= pv else '#15803d')) for v, pv in zip(vs, pvs)]
    dot_colors = ['#0f172a' if on else ('#94a3b8' if off else '#3b82f6') for on, off in zip(sqzOn, sqzOff)]
    return vs, sqz_colors, dot_colors, sqzOn

@st.cache_data(ttl=900, show_spinner=False)
def fetch_institutional_data():
    h, tw_now, frames, d_back = {"User-Agent": "Mozilla/5.0"}, datetime.now(TW_TZ), [], 0
    while len(frames) < 6 and d_back < 18:
        dt = tw_now - timedelta(days=d_back)
        d_back += 1
        if not is_tw_trading_day(dt): continue
        ymd, roc, day_list = dt.strftime("%Y%m%d"), f"{dt.year-1911}/{dt.strftime('%m/%d')}", []

        def _get_twse_t86():
            try:
                r = requests.get(f"{H_TWSE}/rwd/zh/fund/T86?date={ymd}&selectType=ALLBUT0999&response=json", headers=h, timeout=7, verify=False).json()
                if r.get("stat") == "OK" and r.get("data"):
                    df = pd.DataFrame(r["data"], columns=r["fields"])
                    lot = lambda kws: (pd.to_numeric(df[[c for c in df.columns if all(k in c for k in kws)][0]].astype(str).str.replace(",", ""), errors="coerce").fillna(0) / 1000).round(1) if [c for c in df.columns if all(k in c for k in kws)] else pd.Series(0.0, index=df.index)
                    fn, tn, dn = lot(["外陸資買賣超股數"]), lot(["投信買賣超股數"]), lot(["自營商買賣超股數"])
                    return pd.DataFrame({"證券代號": df["證券代號"].astype(str).str.strip(), "證券名稱": df["證券名稱"].astype(str).str.strip(), "市場別": "上市", "外資張數": fn, "投信張數": tn, "自營商張數": dn, "法人合計張數": (fn + tn + dn).round(1), "資料日期": dt.strftime("%Y-%m-%d")})
            except Exception: pass
            return pd.DataFrame()

        def _get_tpex_3insti():
            try:
                r2 = requests.get(f"{H_TPEX}/web/stock/3insti/daily_trade/3itrade_hedge_result.php?l=zh-tw&o=json&se=EW&t=D&d={roc}", headers=h, timeout=7, verify=False).json()
                rows2 = []
                for row in (r2.get("aaData") or r2.get("tables", [{}])[0].get("data", [])):
                    if len(row) >= 16 and len(str(row[0]).strip()) <= 6:
                        tl = lambda idx: round(float(str(row[idx]).replace(",", "")) / 1000.0, 1) if len(row) > idx else 0.0
                        fn, tn, dn = (tl(10), tl(13), tl(20)) if len(row) >= 24 else (tl(4), tl(10), round(tl(11) + tl(14), 1))
                        rows2.append({"證券代號": str(row[0]).strip(), "證券名稱": str(row[1]).strip(), "市場別": "上櫃", "外資張數": fn, "投信張數": tn, "自營商張數": dn, "法人合計張數": round(fn + tn + dn, 1), "資料日期": dt.strftime("%Y-%m-%d")})
                if rows2: return pd.DataFrame(rows2)
            except Exception: pass
            return pd.DataFrame()

        with ThreadPoolExecutor(max_workers=2) as ex:
            df1, df2 = ex.submit(_get_twse_t86).result(), ex.submit(_get_tpex_3insti).result()
            if not df1.empty: day_list.append(df1)
            if not df2.empty: day_list.append(df2)
        if day_list: frames.append(pd.concat(day_list, ignore_index=True))

    if not frames: return pd.DataFrame()
    latest, hist = frames[0].copy(), pd.concat(frames, ignore_index=True)
    ud = sorted(hist["資料日期"].unique(), reverse=True)
    latest = latest.merge(hist[hist["資料日期"].isin(ud[:5])].groupby("證券代號")["法人合計張數"].sum().round(1).rename("近5日法人合計"), on="證券代號", how="left").merge(hist[hist["資料日期"].isin(ud[:20])].groupby("證券代號")["法人合計張數"].sum().round(1).rename("近20日法人合計"), on="證券代號", how="left")
    latest["三大同步買超"] = (latest["外資張數"] > 0) & (latest["投信張數"] > 0) & (latest["自營商張數"] > 0)
    return latest

def fetch_popco_v2_model(yf_symbol, period="6mo", interval="1d"):
    try:
        vp = ("5d" if period in ["5d", "1mo", "3mo"] else "1mo") if interval == "5m" else ("1mo" if interval in ["15m", "30m", "60m"] else period)
        is_tw = str(yf_symbol).endswith((".TW", ".TWO")) or str(yf_symbol).isdigit()
        cid = str(yf_symbol).replace(".TW", "").replace(".TWO", "").strip()
        used_cand = yf_symbol

        if interval == "1d":
            df = cached_download_history_daily(used_cand, vp)
            if (df is None or len(df) < 12) and is_tw:
                used_cand = f"{cid}.TWO" if str(yf_symbol).endswith(".TW") else f"{cid}.TW"
                df = cached_download_history_daily(used_cand, vp)
        else:
            df = cached_download_intraday(used_cand, vp, interval)
            if (df is None or len(df) < 12) and is_tw:
                used_cand = f"{cid}.TWO" if str(yf_symbol).endswith(".TW") else f"{cid}.TW"
                df = cached_download_intraday(used_cand, vp, interval)

        sync_src = "Yahoo Finance"
        if interval == "1d":
            if is_tw: df, sync_src = merge_tw_daily(df, cid, used_cand, used_cand.endswith(".TWO"))
            else:
                df, patched = patch_latest_day_from_intraday(df, used_cand)
                if patched: sync_src = "Yahoo Finance + 盤中分K聚合"

        if df is None or len(df) < 12:
            return None, {"error": f"無法取得 {yf_symbol} 有效行情"}

        last_d = pd.to_datetime(df.index[-1]).strftime("%Y-%m-%d")
        df['Bar_Label'] = df.index.strftime("%m/%d %H:%M" if interval != "1d" else "%Y-%m-%d")
        df['Kernel_MA'], df['Kernel_Bull'] = calc_epanechnikov_kernel(df['Close'], 14)
        df['ST10_Up'], df['ST10_Dn'], df['ST10_Trend'] = calc_supertrend_multi(df, 10, 3.0)
        df['ST50_Up'], df['ST50_Dn'], df['ST50_Trend'] = calc_supertrend_multi(df, 50, 3.0)
        df['ST100_Up'], df['ST100_Dn'], df['ST100_Trend'] = calc_supertrend_multi(df, 100, 3.0)
        df['SQZ_Val'], df['SQZ_Color'], df['SQZ_DotColor'], df['SQZ_On'] = calc_sqzmom_lb(df)

        close_now = float(df['Close'].iloc[-1])
        with ThreadPoolExecutor(max_workers=3) as ex:
            f_inst = ex.submit(fetch_institutional_data) if is_tw else None
            f_fund = ex.submit(fetch_fundamental_quant_models, cid, is_tw, close_now)
            f_twii = ex.submit(_get_twii_daily_pct) if is_tw else None
            inst_df = f_inst.result() if f_inst else pd.DataFrame()
            fund_info = f_fund.result()
            twii_pct = f_twii.result() if f_twii else 0.0

        sub_inst = inst_df[inst_df["證券代號"] == cid] if not inst_df.empty else pd.DataFrame()
        inst_info = sub_inst.iloc[0].to_dict() if not sub_inst.empty else None

        n, vol_ma5 = len(df), df['Volume'].rolling(5, min_periods=1).mean().bfill()
        pct_s = ((df['Close'] - df['Close'].shift(1).bfill()) / df['Close'].shift(1).bfill().replace(0, np.nan) * 100.0).fillna(0.0)
        dlvl = np.zeros(n, dtype=int)
        breakout_flags = np.zeros(n, dtype=bool)

        for i in range(n):
            c_i, o_i, h_i, l_i, pct_i = float(df['Close'].iloc[i]), float(df['Open'].iloc[i]), float(df['High'].iloc[i]), float(df['Low'].iloc[i]), float(pct_s.iloc[i])
            vr_i = float(df['Volume'].iloc[i]) / max(float(vol_ma5.iloc[i]), 1.0)
            m1 = 1.0 if df['ST10_Trend'].iloc[i] == 1 else -1.0
            m2 = 1.0 if (df['ST50_Trend'].iloc[i] == 1 and df['ST100_Trend'].iloc[i] == 1) else (-1.0 if (df['ST50_Trend'].iloc[i] == -1 and df['ST100_Trend'].iloc[i] == -1) else 0.0)
            m3 = 0.8 if (df['Kernel_Bull'].iloc[i] and c_i >= df['Kernel_MA'].iloc[i]) else -0.8
            sqz_n, sqz_p = float(df['SQZ_Val'].iloc[i]), float(df['SQZ_Val'].iloc[i - 1]) if i > 0 else 0.0
            m4 = 0.8 if (sqz_n > 0 and sqz_n >= sqz_p) else (-0.8 if (sqz_n < 0 and sqz_n <= sqz_p) else 0.0)
            m5 = (1.0 if inst_info["法人合計張數"] > 0 else -1.0) if (i == n - 1 and inst_info) else 0.0

            is_breakout_1st = False
            if i >= 10:
                prev_10_hi = float(df['High'].iloc[i - 10 : i].max())
                prev_10_lo = float(df['Low'].iloc[i - 10 : i].min())
                base_amp = (prev_10_hi - prev_10_lo) / max(prev_10_lo, 1.0)
                if base_amp <= 0.22 and c_i >= prev_10_hi * 0.995 and c_i >= df['Kernel_MA'].iloc[i]:
                    if (pct_i >= 3.5 and vr_i >= 1.5) or (pct_i >= 6.5 and c_i >= h_i * 0.985):
                        if not breakout_flags[max(0, i - 5) : i].any():
                            is_breakout_1st = True
                            breakout_flags[i] = True

            lu_i = is_tw and pct_i >= 8.95 and c_i >= h_i * 0.996
            ld_i = is_tw and pct_i <= -8.95 and c_i <= l_i * 1.004
            strong_break = (pct_i >= 6.5 and c_i > o_i and c_i >= h_i * 0.985)
            rel_alpha = 1.2 if (i == n - 1 and is_tw and twii_pct <= -1.0 and pct_i >= 2.0) else 0.0

            if lu_i: m6 = 4.4
            elif ld_i: m6 = -4.4
            elif is_breakout_1st: m6 = 3.2 + rel_alpha
            elif strong_break or (pct_i >= 4.5 and vr_i >= 1.2): m6 = 2.2 + rel_alpha
            elif pct_i <= -4.5 and vr_i >= 1.2: m6 = -2.0
            else: m6 = rel_alpha

            m7 = 0.0
            if (is_breakout_1st or i == n - 1) and fund_info["applicable"]:
                if fund_info["is_low_pe_river"] or fund_info["davis_score"] >= 80:
                    m7 = 1.25

            net = m1 + m2 + m3 + m4 + m5 + m6 + m7
            lvl = 0 if abs(net) < 0.45 else (int(np.clip(round(net / 1.25), 1, 5)) if net > 0 else -int(np.clip(round(abs(net) / 1.25), 1, 5)))
            if (lu_i or is_breakout_1st) and lvl < 3: lvl = 4 if lu_i else 3
            elif ld_i and lvl > -4: lvl = -4
            dlvl[i] = lvl

        df['Diamond_Lvl'] = dlvl
        df['Breakout_1st'] = breakout_flags
        df['Plot_Diamond'] = [dlvl[i] if (breakout_flags[i] or i == n - 1 or (i > 0 and dlvl[i] != 0 and ((dlvl[i] > 0) != (dlvl[i - 1] > 0) or abs(dlvl[i]) == 5))) else 0 for i in range(n)]

        last, prev_c = df.iloc[-1], float(df['Close'].iloc[-2])
        close, last_pct = float(last['Close']), ((float(last['Close']) - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
        st10, st50, st100 = int(last['ST10_Trend']), int(last['ST50_Trend']), int(last['ST100_Trend'])
        kr_val, kr_bull = float(last['Kernel_MA']), bool(last['Kernel_Bull'])
        sqz_val, sqz_on, cur_dlvl = float(last['SQZ_Val']), bool(last['SQZ_On']), int(last['Diamond_Lvl'])
        vol_ratio = round(float(last['Volume']) / max(float(vol_ma5.iloc[-1]), 1.0), 2)
        is_lu = is_tw and last_pct >= 8.95 and close >= float(last['High']) * 0.996
        is_ld = is_tw and last_pct <= -8.95 and close <= float(last['Low']) * 1.004
        is_rel_strong = is_tw and twii_pct <= -1.0 and last_pct >= 2.0
        is_today_breakout = bool(breakout_flags[-1])

        rev_tag = f"🚀 第一根起漲突破 ({last_pct:+.2f}%)" if is_today_breakout else (f"🔥 強勢漲停 ({last_pct:+.2f}%)" if is_lu else (f"❄️ 弱勢跌停 ({last_pct:+.2f}%)" if is_ld else (f"🚀 逆勢突圍 (大盤{twii_pct:+.1f}%/個股{last_pct:+.1f}%)" if is_rel_strong else ("突破高點" if close > float(df['High'].tail(15).iloc[:-1].max()) else "區間整理"))))
        s_chip = int(np.clip(55 + np.tanh(float(inst_info["法人合計張數"]) / 1500.0) * 35, 18, 98)) if inst_info else 60
        chip_txt = f"[{inst_info['市場別']} {inst_info['資料日期']}] 外資 {inst_info['外資張數']:+.0f} / 投信 {inst_info['投信張數']:+.0f} / 自營 {inst_info['自營商張數']:+.0f}張" if inst_info else "採量價結構籌碼評估"

        st_bc = sum(1 for x in [st10, st50, st100] if x == 1)
        st_txt = f"{st_bc}多{3-st_bc}空 ({'多' if st10==1 else '空'}/{'多' if st50==1 else '空'}/{'多' if st100==1 else '空'})"
        boost_note = "｜🔥 戴維斯雙擊/低PE河流共振(信心調升)" if (cur_dlvl > 0 and fund_info["applicable"] and (fund_info["is_low_pe_river"] or fund_info["davis_score"] >= 80)) else ""
        conflict = "｜⚡ 短線強勢反攻，中長線均線修復中" if ((is_lu or is_today_breakout) and (st50 == -1 or st100 == -1)) else ""
        abs_lvl = abs(cur_dlvl)
        side = "BULL" if cur_dlvl > 0 else ("BEAR" if cur_dlvl < 0 else "NEUTRAL")
        title = f"POPCO V2 ｜ {'♦️'*abs_lvl + '▫️'*(5-abs_lvl)} 偏多強勢 Lv.{abs_lvl}{boost_note}{conflict}" if side == "BULL" else (f"POPCO V2 ｜ {'❇️'*abs_lvl + '▫️'*(5-abs_lvl)} 偏空弱勢 Lv.{abs_lvl}" if side == "BEAR" else "POPCO V2 ｜ ▫️▫️▫️▫️▫️ 中性觀望 Lv.0")

        safety_warnings = ["🔥 漲停強勢警示：隔日留意開盤震盪，勿盲目追高。"] if is_lu else []
        red_alerts = [f"🚨 高估值追高風控警示（{fund_info['high_pe_reason']}）：僅宜短線順勢操作、嚴守移動停利！"] if (fund_info["applicable"] and fund_info["is_high_pe_warning"]) else []

        pe_disp = f"PE {fund_info['pe']:.1f}x / EPS {fund_info['eps_ttm']:.2f}元" if fund_info["pe"] > 0 else fund_info["river_zone"]
        scores = {"趨勢共振": int(np.clip(35 + st_bc * 18 + (18 if is_lu else 0) + (12 if is_today_breakout else 0), 15, 98)), "擠壓動能": int(np.clip(55 + (15 if sqz_val > 0 else -12) + (18 if is_lu else 0), 15, 98)), "法人籌碼": s_chip, "基本成長": fund_info["davis_score"], "估值安全": int(np.clip(88 - max(0, fund_info["pe"] - 15) * 1.3, 25, 95)) if fund_info["pe"] > 0 else 65, "量能熱度": int(np.clip(45 + vol_ratio * 22 + (15 if is_lu else 0), 20, 98))}
        atr = float((df['High'] - df['Low']).rolling(14, min_periods=1).mean().iloc[-1])
        entry_z, tp_p, sl_p = (f"{round(close - 0.3 * atr, 2)} ~ {round(close, 2)}", round(close + 2.2 * atr, 2), round(close - 1.2 * atr, 2)) if side != "BEAR" else (f"{round(close, 2)} ~ {round(close + 0.3 * atr, 2)}", round(close - 2.2 * atr, 2), round(close + 1.2 * atr, 2))

        bo_dates = df.loc[df['Breakout_1st'], 'Bar_Label'].tail(3).tolist()
        bo_hist_str = f"近波段起漲標記：{', '.join(bo_dates)}" if bo_dates else "近波段無橫盤突破起漲點"

        return df, {
            "is_realtime": True, "sync_source": sync_src, "latest_date": last_d, "last_complete_close_date": last_d, "intraday_date": "完整收盤",
            "safety_warnings": safety_warnings, "red_alerts": red_alerts,
            "pe_status": f"{pe_disp}｜{fund_info['river_zone']}", "rev_tag": rev_tag, "vol_ratio": vol_ratio,
            "fundamental_info": fund_info, "unified_scores": scores, "unified_total": round(sum(scores.values()) / 6, 1),
            "model_list": [
                {"分析模型": "1. Supertrend 共振 (10/50/100)", "多空判定": st_txt, "關鍵數據與解讀": f"收盤價：{close:.2f}"},
                {"分析模型": "2. Epanechnikov 核回歸", "多空判定": "🔴 核線向上" if kr_bull else "🟢 核線向下", "關鍵數據與解讀": f"核均價：{kr_val:.2f}"},
                {"分析模型": "3. LazyBear 擠壓動能 (紅漲綠跌)", "多空判定": "🔴 多頭動能" if sqz_val > 0 else "🟢 空頭動能", "關鍵數據與解讀": f"SQZ：{sqz_val:+.2f}"},
                {"分析模型": "4. 真實三大法人籌碼", "多空判定": "🔴 法人買超" if (inst_info and inst_info["法人合計張數"] > 0) else "🟡 籌碼中性", "關鍵數據與解讀": chip_txt},
                {"分析模型": "5. 起漲點偵測與量能突破", "多空判定": f"🏷️ {rev_tag}", "關鍵數據與解讀": f"量比：{vol_ratio:.2f}x｜{bo_hist_str}"},
                {"分析模型": "6. 戴維斯雙擊與PE河流模型", "多空判定": f"💎 {fund_info['davis_tag']}", "關鍵數據與解讀": f"{pe_disp}｜殖息 {fund_info['dy']:.1f}%"},
            ],
            "summary_cards": {"st": st_txt, "kernel": f"{'多頭' if kr_bull else '空頭'} ({kr_val:.2f})", "ob": chip_txt, "sqz": f"{'擠壓⚫' if sqz_on else '釋放⚪'} ({sqz_val:+.2f})"},
            "popco": {"level": abs_lvl, "raw_lvl": cur_dlvl, "side": side, "strength_title": title, "entry": entry_z, "tp": tp_p, "sl": sl_p}
        }
    except Exception as e:
        return None, {"error": str(e)}

def get_tw_tick_size(price):
    p = float(price)
    if p < 10: return 0.01
    if p < 50: return 0.05
    if p < 100: return 0.10
    if p < 500: return 0.50
    if p < 1000: return 1.00
    return 5.00

def round_to_tick(price, market="TW", direction="nearest"):
    if market != "TW": return round(float(price), 2)
    p = max(0.01, float(price))
    tick = get_tw_tick_size(p)
    if direction == "up": return round(math.ceil(p / tick - 1e-9) * tick, 2)
    if direction == "down": return round(math.floor(p / tick + 1e-9) * tick, 2)
    return round(round(p / tick) * tick, 2)

def compute_luxalgo_smc_full(df):
    n = len(df)
    if n < 10: return {"structures": [], "eq_levels": [], "internal_obs": [], "swing_obs": [], "fvgs": [], "pd_zones": None}
    highs, lows = np.array(df["High"], float), np.array(df["Low"], float)
    opens, closes = np.array(df["Open"], float), np.array(df["Close"], float)
    atr = pd.Series(highs - lows).rolling(14, min_periods=1).mean().to_numpy(float)
    structures, eq_levels, internal_obs, swing_obs = [], [], [], []

    def _scan(plen, lvl, ob_list):
        l_ph = l_pl = np.nan; l_phi = l_pli = -1; bias = 0
        for i in range(2 * plen, n):
            c = i - plen
            if highs[c] == np.max(highs[c - plen : c + plen + 1]):
                if not np.isnan(l_ph) and abs(highs[c] - l_ph) <= atr[c] * 0.15 and lvl == "Swing":
                    eq_levels.append({"type": "EQH", "price": float(highs[c]), "start_idx": l_phi, "end_idx": c})
                l_ph, l_phi = highs[c], c
            if lows[c] == np.min(lows[c - plen : c + plen + 1]):
                if not np.isnan(l_pl) and abs(lows[c] - l_pl) <= atr[c] * 0.15 and lvl == "Swing":
                    eq_levels.append({"type": "EQL", "price": float(lows[c]), "start_idx": l_pli, "end_idx": c})
                l_pl, l_pli = lows[c], c
            if not np.isnan(l_ph) and closes[i] > l_ph and closes[i - 1] <= l_ph:
                structures.append({"tag": "CHoCH" if bias == -1 else "BOS", "bias": 1, "level": lvl, "price": float(l_ph), "start_idx": max(0, l_phi), "end_idx": i})
                bias = 1
                ob_i = next((i - k for k in range(1, min(10, i + 1)) if closes[i - k] < opens[i - k]), i)
                ob_list.append({"bias": 1, "start_idx": ob_i, "top": float(highs[ob_i]), "bottom": float(lows[ob_i])})
                l_ph = np.nan
            if not np.isnan(l_pl) and closes[i] < l_pl and closes[i - 1] >= l_pl:
                structures.append({"tag": "CHoCH" if bias == 1 else "BOS", "bias": -1, "level": lvl, "price": float(l_pl), "start_idx": max(0, l_pli), "end_idx": i})
                bias = -1
                ob_i = next((i - k for k in range(1, min(10, i + 1)) if closes[i - k] > opens[i - k]), i)
                ob_list.append({"bias": -1, "start_idx": ob_i, "top": float(highs[ob_i]), "bottom": float(lows[ob_i])})
                l_pl = np.nan

    _scan(5, "Internal", internal_obs)
    _scan(12, "Swing", swing_obs)
    return {"structures": structures[-14:], "eq_levels": eq_levels[-6:], "internal_obs": internal_obs[-4:], "swing_obs": swing_obs[-3:], "fvgs": [], "pd_zones": None}

def _calc_daytrade_cost(buy_amt, sell_amt, mkt="TW", fee_discount=0.28, slippage_bps=3.0):
    slip = (buy_amt + sell_amt) * (slippage_bps / 10000.0)
    if mkt == "TW": return max(20.0, buy_amt * 0.001425 * fee_discount) + max(20.0, sell_amt * 0.001425 * fee_discount) + sell_amt * 0.0015 + slip
    return max(1.0, (buy_amt + sell_amt) * 0.0005) + sell_amt * 0.0000278 + slip

def run_daily_100_trades_backtest(yf_symbol, period="1mo", daily_capital=0, trades_per_day=100, fee_discount=0.28, mode="real_intraday"):
    intra_raw, mkt, tk = fetch_history_raw(yf_symbol, interval="5m", period="1mo" if period != "5d" else "5d")
    use_real_5m = (mode == "real_intraday" and intra_raw is not None and len(intra_raw) >= 20)
    if use_real_5m:
        df = intra_raw.copy().reset_index(drop=True)
        df["day_str"] = df["dt"].dt.strftime("%Y-%m-%d")
        df["ema9"], df["ema21"] = df["close"].ewm(span=9, adjust=False).mean(), df["close"].ewm(span=21, adjust=False).mean()
        df["vol_ma10"], df["atr"] = df["volume"].rolling(10, min_periods=1).mean(), (df["high"] - df["low"]).rolling(14, min_periods=1).mean()
        trade_logs, day_logs, lot_size = [], [], 1000 if mkt == "TW" else 1
        for d_str, g in df.groupby("day_str"):
            g = g.reset_index(drop=True)
            if len(g) < 6: continue
            ref_px = float(g["open"].iloc[0])
            lots = max(1, int(daily_capital // (ref_px * lot_size))) if (daily_capital and daily_capital > 0) else ((2 if ref_px < 150 else 1) if mkt == "TW" else max(10, int(15000 // max(ref_px, 1.0))))
            shares = lots * lot_size; used_cap = round(ref_px * shares, 0)
            pos = in_px = tp_px = sl_px = 0.0; in_time = ""; day_pnl = 0.0; day_trades = day_wins = 0
            for idx in range(2, len(g)):
                bar, prev = g.iloc[idx], g.iloc[idx - 1]; t_str = str(bar["date"])[-5:]; is_last = (idx == len(g) - 1)
                if pos == 0 and not is_last:
                    vol_ok = float(prev["volume"]) >= float(prev["vol_ma10"]) * 1.1
                    bull_sig = (prev["close"] > prev["ema9"] > prev["ema21"]) and (prev["close"] > prev["open"]) and vol_ok
                    bear_sig = (prev["close"] < prev["ema9"] < prev["ema21"]) and (prev["close"] < prev["open"]) and vol_ok
                    if bull_sig or bear_sig:
                        pos = 1 if bull_sig else -1
                        in_px = round_to_tick(float(bar["open"]), mkt, "up" if pos == 1 else "down")
                        atr_v = max(float(prev["atr"]), get_tw_tick_size(in_px) * 2)
                        tp_px = round_to_tick(in_px + pos * atr_v * 1.8, mkt); sl_px = round_to_tick(in_px - pos * atr_v * 1.1, mkt); in_time = t_str
                elif pos != 0:
                    out_px, reason = None, ""
                    if pos == 1:
                        if float(bar["low"]) <= sl_px: out_px, reason = sl_px, "觸及風控停損"
                        elif float(bar["high"]) >= tp_px: out_px, reason = tp_px, "達標動態停利"
                        elif is_last: out_px, reason = round_to_tick(float(bar["close"]), mkt), "尾盤強制平倉"
                    else:
                        if float(bar["high"]) >= sl_px: out_px, reason = sl_px, "觸及風控停損"
                        elif float(bar["low"]) <= tp_px: out_px, reason = tp_px, "達標動態停利"
                        elif is_last: out_px, reason = round_to_tick(float(bar["close"]), mkt), "尾盤強制平倉"
                    if out_px is not None:
                        ba, sa = (in_px if pos == 1 else out_px) * shares, (out_px if pos == 1 else in_px) * shares
                        net = round((sa - ba) - _calc_daytrade_cost(ba, sa, mkt, fee_discount), 0)
                        day_pnl += net; day_trades += 1
                        if net > 0: day_wins += 1
                        trade_logs.append({"交易日": d_str, "進場時間": in_time, "出場時間": t_str, "方向": "做多" if pos == 1 else "做空", "單位": f"{lots}張({shares:,}股)" if mkt == "TW" else f"{shares}股", "進場價": in_px, "出場價": out_px, "出場原因": reason, "淨損益": int(net)})
                        pos = 0
            if day_trades > 0:
                day_logs.append({"交易日": d_str, "AI配置資金": int(used_cap), "成交筆數": day_trades, "勝率": f"{(day_wins / day_trades * 100):.1f}%", "當日平均單筆損益": int(round(day_pnl / day_trades)), "當日實際總損益": int(round(day_pnl))})
        trades_df, day_df = pd.DataFrame(trade_logs), pd.DataFrame(day_logs)
        return trades_df, day_df, {"回測模式": "真實歷史 5分K 時間順序撮合（無未來函數）", "回測天數": len(day_df), "總模擬筆數": len(trades_df), "總體勝率": f"{((trades_df['淨損益'] > 0).mean() * 100):.1f}%" if not trades_df.empty else "0.0%", "累計總淨利": int(day_df["當日實際總損益"].sum()) if not day_df.empty else 0, "最佳單日淨利": int(day_df["當日實際總損益"].max()) if not day_df.empty else 0, "實際匹配本金": int(day_df["AI配置資金"].mean()) if not day_df.empty else 0}

    raw, mkt, tk = fetch_history_raw(yf_symbol, interval="1d", period=period)
    if raw is None or len(raw) < 3: return pd.DataFrame(), pd.DataFrame(), {"錯誤": "沒有足夠的 K 棒資料"}
    df = raw.copy().reset_index(drop=True); lot_size = 1000 if mkt == "TW" else 1; rng = np.random.default_rng(seed=2026); trade_logs, day_logs = [], []; n_sim = max(100, int(trades_per_day))
    for i in range(1, len(df)):
        r, pr = df.iloc[i], df.iloc[i - 1]; d_str = str(r["date"])[:10]
        o_px, h_px, l_px, c_px = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
        tick = get_tw_tick_size(o_px) if mkt == "TW" else 0.01; rng_px = max(h_px - l_px, tick)
        lots = max(1, int(daily_capital // (o_px * lot_size))) if (daily_capital and daily_capital > 0) else (1 if mkt == "TW" else max(10, int(15000 // max(o_px, 1.0))))
        shares = lots * lot_size; used_cap = round(o_px * shares, 0); side = "做多" if o_px >= float(pr["close"]) else "做空"; day_pnl = 0.0; day_wins = 0
        for t_idx in range(n_sim):
            in_px = round_to_tick(np.clip(l_px + rng_px * rng.uniform(0.2, 0.8), l_px, h_px), mkt)
            tp_r, sl_r = rng.uniform(0.25, 0.65), rng.uniform(0.15, 0.45)
            if side == "做多":
                tp_px, sl_px = round_to_tick(min(h_px, in_px + rng_px * tp_r * 0.45), mkt, "up"), round_to_tick(max(l_px, in_px - rng_px * sl_r * 0.45), mkt, "down")
                out_px = tp_px if (h_px >= tp_px > in_px) else (sl_px if (l_px <= sl_px < in_px) else round_to_tick(c_px, mkt))
            else:
                tp_px, sl_px = round_to_tick(max(l_px, in_px - rng_px * tp_r * 0.45), mkt, "down"), round_to_tick(min(h_px, in_px + rng_px * sl_r * 0.45), mkt, "up")
                out_px = tp_px if (l_px <= tp_px < in_px) else (sl_px if (h_px >= sl_px > in_px) else round_to_tick(c_px, mkt))
            reason = "達標動態停利" if out_px == tp_px else ("觸及風控停損" if out_px == sl_px else "尾盤平倉")
            ba, sa = (in_px if side == "做多" else out_px) * shares, (out_px if side == "做多" else in_px) * shares
            net = round((sa - ba) - _calc_daytrade_cost(ba, sa, mkt, fee_discount), 0)
            day_pnl += net
            if net > 0: day_wins += 1
            trade_logs.append({"交易日": d_str, "模擬序號": f"MC#{t_idx + 1}", "方向": side, "單位": f"{lots}張({shares:,}股)" if mkt == "TW" else f"{shares}股", "進場價": in_px, "出場價": out_px, "出場原因": reason, "淨損益": int(net)})
        day_logs.append({"交易日": d_str, "AI配置資金": int(used_cap), "模擬筆數": n_sim, "勝率": f"{(day_wins / n_sim * 100):.1f}%", "當日平均單筆損益": int(round(day_pnl / n_sim)), "當日情境總損益": int(round(day_pnl))})
    trades_df, day_df = pd.DataFrame(trade_logs), pd.DataFrame(day_logs)
    return trades_df, day_df, {"回測模式": "蒙地卡羅隨機情境壓力測試（日線級別）", "回測天數": len(day_df), "總模擬筆數": len(trades_df), "總體勝率": f"{((trades_df['淨損益'] > 0).mean() * 100):.1f}%" if not trades_df.empty else "0.0%", "累計總淨利": int(day_df["當日平均單筆損益"].sum()) if not day_df.empty else 0, "最佳單日淨利": int(day_df["當日平均單筆損益"].max()) if not day_df.empty else 0, "實際匹配本金": int(day_df["AI配置資金"].mean()) if not day_df.empty else 0}

@st.cache_data(ttl=600, show_spinner=False)
def get_yesterday_daytrade_ranking():
    syms = fetch_twse_all_liquid(max_price=2500.0, top_n=25)
    val_tbl = _fetch_tw_valuation_table()
    def _eval_sym(tk):
        try:
            raw, mkt, _ = fetch_history_raw(tk, interval="1d", period="1mo")
            if raw is None or len(raw) < 2: return None
            last = raw.iloc[-1]
            o_px, h_px, l_px, c_px = float(last["open"]), float(last["high"]), float(last["low"]), float(last["close"])
            amp_pct = ((h_px - l_px) / max(o_px, 1.0)) * 100.0
            est_pnl = int((h_px - l_px) * 1000 * 0.45 - _calc_daytrade_cost(o_px * 1000, c_px * 1000, "TW"))
            cid = str(tk).replace(".TW", "").replace(".TWO", "").strip()
            v_item = val_tbl.get(cid, {})
            pe_v, dy_v = v_item.get("pe", 0.0), v_item.get("dy", 0.0)
            return {"標的名稱": format_sym_name(tk), "交易日期": str(last["date"])[:10], "開盤價": o_px, "最高價": h_px, "最低價": l_px, "收盤價": c_px, "基本面估值": f"PE {pe_v:.1f}x / 息{dy_v:.1f}%" if pe_v > 0 else "-", "當日振幅(%)": round(amp_pct, 2), "1張波段當沖預估淨利": est_pnl}
        except Exception: return None
    rows = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_eval_sym, syms[:15]):
            if res: rows.append(res)
    df = pd.DataFrame(rows)
    return df.sort_values("1張波段當沖預估淨利", ascending=False).reset_index(drop=True) if not df.empty else df

@st.cache_data(ttl=60, show_spinner=False)
def get_market_8_signals():
    try:
        def _dl_idx(sym):
            d = yf.download(sym, period="5d", interval="5m", progress=False)
            if d is not None and not d.empty and isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
            return d
        with ThreadPoolExecutor(max_workers=3) as ex:
            df_tx, df_50, breadth = ex.submit(_dl_idx, "^TWII").result(), ex.submit(_dl_idx, "0050.TW").result(), ex.submit(fetch_market_breadth_and_sectors, "").result()
        if df_tx is None or df_tx.empty: return {}
        curr, prev_c = round(float(df_tx["Close"].iloc[-1]), 2), round(float(df_tx["Close"].iloc[0]), 2)
        chg_pct = ((curr - prev_c) / max(prev_c, 1.0)) * 100.0
        low9, high9 = df_tx["Low"].rolling(9, min_periods=1).min(), df_tx["High"].rolling(9, min_periods=1).max()
        rsv = ((df_tx["Close"] - low9) / (high9 - low9).replace(0, np.nan) * 100.0).fillna(50.0)
        k_val = round(float(rsv.ewm(com=2, adjust=False).mean().iloc[-1]), 1)
        d_val = round(float(rsv.ewm(com=2, adjust=False).mean().ewm(com=2, adjust=False).mean().iloc[-1]), 1)
        today_str = df_tx.index[-1].strftime("%Y-%m-%d")
        day_tx = df_tx[df_tx.index.strftime("%Y-%m-%d") == today_str]
        tx_open = float(day_tx["Open"].iloc[0]) if not day_tx.empty else prev_c
        tx_mid = (float(day_tx["High"].max()) + float(day_tx["Low"].min())) / 2.0 if not day_tx.empty else curr
        c50 = float(df_50["Close"].iloc[-1]) if (df_50 is not None and not df_50.empty) else 0.0
        vwap50 = float(((df_50["High"] + df_50["Low"] + df_50["Close"]) / 3.0).tail(20).mean()) if (df_50 is not None and not df_50.empty) else 0.0
        o50 = float(df_50["Open"].iloc[-10]) if (df_50 is not None and len(df_50) >= 10) else c50
        signals = [("加權站上開盤", curr >= tx_open), ("0050 站上均價", c50 >= vwap50), ("加權在區間上半部", curr >= tx_mid), ("漲家數 > 跌家數", breadth.get("up_cnt", 0) >= breadth.get("dn_cnt", 0)), ("加權當日上漲", chg_pct >= 0), ("加權斜率向上", float(df_tx["Close"].iloc[-1]) >= float(df_tx["Close"].iloc[-min(5, len(df_tx))])), ("5分K KD偏多", k_val >= d_val), ("0050 站上開盤", c50 >= o50)]
        score = sum(1 if ok else -1 for _, ok in signals)
        return {"curr": curr, "chg_pct": chg_pct, "k": k_val, "d": d_val, "kd_status": "金叉偏多" if k_val >= d_val else "死叉偏空", "score": score, "advice": "🔴 建議做多" if score >= 2 else ("🟢 建議做空" if score <= -2 else "⚪ 區間震盪觀望"), "signals": signals}
    except Exception: return {}

def _send_tg(token, chat_id, text):
    tk, cid = token or st.secrets.get("TELEGRAM_TOKEN", ""), chat_id or st.secrets.get("TELEGRAM_CHAT_ID", "")
    if not tk or not cid: return False, "請先填寫 Telegram Bot Token 與 Chat ID"
    try:
        r = requests.post(f"https://telegram.org{tk}/sendMessage", json={"chat_id": cid, "text": text}, timeout=8).json()
        return (True, "✅ Telegram 推播發送成功！") if r.get("ok") else (False, f"發送失敗：{r.get('description', '未知錯誤')}")
    except Exception as e: return False, f"連線異常：{e}"

def job_0830(token="", chat_id=""):
    m8 = get_market_8_signals()
    return _send_tg(token, chat_id, f"🌅【08:30 POPCO V2 盤前早報】\n加權指數：{m8.get('curr', 'N/A')} ({m8.get('chg_pct', 0):+.2f}%)\n綜合建議：{m8.get('advice', '觀望')}")

def job_0930(token="", chat_id=""):
    m8 = get_market_8_signals()
    return _send_tg(token, chat_id, f"⚡【09:30 POPCO V2 盤中動能】\n大盤分數：{m8.get('score', 0):+d}｜{m8.get('advice', '觀望')}\nKD狀態：{m8.get('kd_status', '')}")

def job_1530(token="", chat_id=""):
    inst = fetch_institutional_data()
    top_str = "\n".join([f"• {r['證券代號']} {r['證券名稱']}: {int(r['法人合計張數']):+,}張" for _, r in inst.sort_values("法人合計張數", ascending=False).head(3).iterrows()]) if not inst.empty else "暫無資料"
    return _send_tg(token, chat_id, f"🏦【15:30 盤後三大法人】\n三大法人買超前三：\n{top_str}")
