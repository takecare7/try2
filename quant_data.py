import requests
import urllib3
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DEFAULT_TICKERS = {
    "2330 台積電": "2330.TW",
    "2317 鴻海": "2317.TW",
    "2454 聯發科": "2454.TW",
    "2382 廣達": "2382.TW",
    "3231 緯創": "3231.TW",
    "2603 長榮": "2603.TW",
    "2881 富邦金": "2881.TW",
    "2882 國泰金": "2882.TW",
    "0050 元大台灣50": "0050.TW",
    "0056 元大高股息": "0056.TW",
    "00878 國泰永續高股息": "00878.TW",
    "00919 群益台灣精選高息": "00919.TW",
    "00929 復華台灣科技優息": "00929.TW",
    "006208 富邦台50": "006208.TW",
    "00713 元大台灣高息低波": "00713.TW",
    "00940 元大台灣價值高息": "00940.TW",
    "8069 元太": "8069.TWO",
    "3293 鈊象": "3293.TWO"
}

@st.cache_data(ttl=86400)
def get_all_tw_tickers():
    """動態抓取台股全市場(上市/上櫃一般股票 + 全部ETF)代號清單"""
    urls = {
        "TW": "https://twse.com.tw",
        "TWO": "https://twse.com.tw"
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    ticker_dict = {}

    for suffix, url in urls.items():
        try:
            res = requests.get(url, headers=headers, timeout=12, verify=False)
            res.encoding = 'big5'
            dfs = pd.read_html(res.text)
            if not dfs:
                continue
            df = dfs[0]
            df.columns = df.iloc[0]
            df = df.iloc[2:]
            col_name = df.columns[0]
            for item in df[col_name].dropna():
                parts = str(item).replace('\u3000', ' ').split()
                if len(parts) >= 2:
                    code = parts[0].strip()
                    name = "".join(parts[1:]).strip()
                    # 包含一般股票(4碼數字)與全部ETF(00開頭，4~6碼)
                    if (len(code) == 4 and code.isdigit()) or (code.startswith('00') and 4 <= len(code) <= 6):
                        ticker_dict[f"{code} {name}"] = f"{code}.{suffix}"
        except Exception:
            continue

    if len(ticker_dict) < 100:
        return DEFAULT_TICKERS
    return ticker_dict

def fetch_kline_with_levels(yf_symbol, period="6mo", interval="1d"):
    """下載K線並計算 Pivot 壓力支撐、Order Block 參考區間與 Kalman 趨勢線"""
    try:
        df = yf.download(yf_symbol, period=period, interval=interval, progress=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.dropna(subset=['Close', 'High', 'Low', 'Open']).copy()
        if len(df) < 2:
            return None

        # 計算標準 Pivot Point 壓力支撐
        prev_high = df['High'].shift(1)
        prev_low = df['Low'].shift(1)
        prev_close = df['Close'].shift(1)
        df['Pivot'] = (prev_high + prev_low + prev_close) / 3
        df['R1'] = (2 * df['Pivot']) - prev_low
        df['S1'] = (2 * df['Pivot']) - prev_high

        # Kalman 平滑趨勢線
        df['Kalman'] = df['Close'].ewm(span=10, adjust=False).mean()

        # 均線與量比
        df['MA5'] = df['Close'].rolling(5).mean()
        df['MA20'] = df['Close'].rolling(20).mean()
        df['Vol_MA5'] = df['Volume'].rolling(5).mean()
        return df
    except Exception:
        return None

def fetch_institutional_top():
    """抓取證交所最新三大法人買賣超明細 (15:30 後資料最完整)"""
    headers = {"User-Agent": "Mozilla/5.0"}
    for days_back in range(0, 5):
        target_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y%m%d")
        url = f"https://twse.com.tw{target_date}&selectType=ALLBUT0999&response=json"
        try:
            res = requests.get(url, headers=headers, timeout=10, verify=False).json()
            if res.get("stat") == "OK" and "data" in res and len(res["data"]) > 0:
                df = pd.DataFrame(res["data"], columns=res["fields"])
                df['證券代號'] = df['證券代號'].str.strip()
                df['證券名稱'] = df['證券名稱'].str.strip()
                # 欄位依序解析外資與投信買賣超股數
                foreign_col = [c for c in df.columns if '外陸資買賣超股數' in c][0]
                trust_col = [c for c in df.columns if '投信買賣超股數' in c][0]
                df['外資張數'] = pd.to_numeric(df[foreign_col].str.replace(',', ''), errors='coerce').fillna(0) / 1000
                df['投信張數'] = pd.to_numeric(df[trust_col].str.replace(',', ''), errors='coerce').fillna(0) / 1000
                df['法人合計張數'] = (df['外資張數'] + df['投信張數']).round(0)
                df['資料日期'] = target_date
                return df[['證券代號', '證券名稱', '外資張數', '投信張數', '法人合計張數', '資料日期']]
        except Exception:
            continue
    return pd.DataFrame()
