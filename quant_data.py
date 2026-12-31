import yfinance as yf
import pandas as pd
import numpy as np
import streamlit as st

# 常見台股中文對照表（可依需求持續擴充）
TW_SYMBOL_MAP = {
    "台積電": "2330.TW", "鴻海": "2317.TW", "聯發科": "2454.TW",
    "欣興": "3037.TW", "緯創": "3231.TW", "廣達": "2382.TW",
    "國巨": "2327.TW", "長榮": "2603.TW", "華城": "1519.TW",
    "藥華藥": "6446.TW", "保瑞": "6472.TW", "上銀": "2049.TW",
    "所羅門": "2359.TW", "台達電": "2308.TW", "富邦金": "2881.TW"
}

# 常見美股中文對照表
US_SYMBOL_MAP = {
    "輝達": "NVDA", "特斯拉": "TSLA", "蘋果": "AAPL", "微軟": "MSFT",
    "超微": "AMD", "台積電ADR": "TSM", "博通": "AVGO", "費半三倍做多": "SOXL",
    "禮來": "LLY", "直覺外科": "ISRG", "伊頓": "ETN"
}

def resolve_ticker(user_input: str, market: str) -> str:
    clean_input = user_input.strip().upper()
    if market == "TW":
        if clean_input in TW_SYMBOL_MAP:
            return TW_SYMBOL_MAP[clean_input]
        if clean_input.isdigit():
            return f"{clean_input}.TW"
        return clean_input
    else:
        if clean_input in US_SYMBOL_MAP:
            return US_SYMBOL_MAP[clean_input]
        return clean_input

def _calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """統一計算 POPCO V2 所需均線、Kalman 近似趨勢線與 RSI/MACD"""
    df = df.copy()
    # 均線系統
    df['MA5'] = df['Close'].rolling(5).mean()
    df['MA20'] = df['Close'].rolling(20).mean()
    df['MA60'] = df['Close'].rolling(60).mean()
    
    # 指數平滑趨勢線 (模擬 Kalman Trend)
    df['Trend_Line'] = df['Close'].ewm(span=14, adjust=False).mean()
    
    # RSI (14)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # POPCO V2 簡易多空訊號判定
    df['POPCO_Signal'] = np.where(
        (df['Close'] > df['Trend_Line']) & (df['Close'] > df['MA20']) & (df['RSI'] > 50),
        "多頭共振 (紅燈)",
        np.where((df['Close'] < df['Trend_Line']) & (df['Close'] < df['MA20']), "空方轉弱 (綠燈)", "區間震盪 (黃燈)")
    )
    return df

@st.cache_data(ttl=300)
def fetch_market_kline(symbol: str, market: str, period: str = "6mo"):
    """台美股獨立抓取並強制對齊 X 軸時間字串"""
    ticker_str = resolve_ticker(symbol, market)
    try:
        ticker = yf.Ticker(ticker_str)
        df = ticker.history(period=period, interval="1d")
        
        # 若台股 .TW 抓不到，自動嘗試上櫃 .TWO
        if df.empty and market == "TW" and ticker_str.endswith(".TW"):
            ticker_str = ticker_str.replace(".TW", ".TWO")
            ticker = yf.Ticker(ticker_str)
            df = ticker.history(period=period, interval="1d")
            
        if df.empty:
            return None, None, ticker_str

        # 【關鍵修正】抹除時區並轉為純字串日期，徹底解決 X 軸斷層與指標不對齊
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
        df = _calculate_indicators(df)
        df['DateStr'] = df.index.strftime('%Y-%m-%d')
        df = df.reset_index(drop=True)

        # 抓取精簡基本面數據
        info = ticker.info
        pe = info.get('trailingPE') or info.get('forwardPE')
        eps_growth = info.get('earningsGrowth')
        div_yield = info.get('dividendYield')
        inst_held = info.get('heldPercentInstitutions')
        short_name = info.get('shortName') or ticker_str

        fundamentals = {
            "name": short_name,
            "pe": round(pe, 2) if isinstance(pe, (int, float)) else "N/A",
            "eps_growth": f"{round(eps_growth * 100, 1)}%" if isinstance(eps_growth, (int, float)) else "N/A",
            "div_yield": f"{round(div_yield * 100, 2)}%" if isinstance(div_yield, (int, float)) else "N/A",
            "inst_held": f"{round(inst_held * 100, 1)}%" if isinstance(inst_held, (int, float)) else "N/A",
        }
        return df, fundamentals, ticker_str
    except Exception as e:
        return None, None, ticker_str
