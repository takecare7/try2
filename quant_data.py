import yfinance as yf
import pandas as pd
import requests
import streamlit as st

@st.cache_data(ttl=86400)
def get_tw_all_tickers():
    tickers = []
    urls = [
        ("https://twse.com.tw", ".TW"),
        ("https://twse.com.tw", ".TWO")
    ]
    for url, suffix in urls:
        try:
            res = requests.get(url, timeout=8)
            res.encoding = 'big5'
            df = pd.read_html(res.text)[0]
            df.columns = df.iloc[0]
            for item in df.iloc[1:]['有價證券代號及名稱']:
                if isinstance(item, str) and '\u3000' in item:
                    code, name = [x.strip() for x in item.split('\u3000', 1)]
                    if (len(code) == 4 and code.isdigit()) or (code.startswith('00') and len(code) in [5, 6]):
                        tickers.append({"symbol": f"{code}{suffix}", "code": code, "name": name})
        except Exception:
            pass
    if not tickers:
        fallback = [("2330.TW","2330","台積電"),("2317.TW","2317","鴻海"),("2454.TW","2454","聯發科"),
                    ("0050.TW","0050","元大台灣50"),("0056.TW","0056","元大高股息"),("00878.TW","00878","國泰永續高股息")]
        tickers = [{"symbol": s, "code": c, "name": n} for s, c, n in fallback]
    return pd.DataFrame(tickers).drop_duplicates(subset=['code'])

@st.cache_data(ttl=1800)
def fetch_stock_data(symbol, period="6mo", interval="1d"):
    try:
        df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df
    except Exception:
        return pd.DataFrame()
