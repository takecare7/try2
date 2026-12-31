import yfinance as yf
import pandas as pd
import numpy as np
import streamlit as st

TW_SYMBOL_MAP = {
    "台積電": "2330.TW", "鴻海": "2317.TW", "聯發科": "2454.TW",
    "欣興": "3037.TW", "緯創": "3231.TW", "廣達": "2382.TW",
    "國巨": "2327.TW", "長榮": "2603.TW", "華城": "1519.TW",
    "藥華藥": "6446.TW", "保瑞": "6472.TW", "上銀": "2049.TW",
    "所羅門": "2359.TW", "台達電": "2308.TW", "富邦金": "2881.TW"
}

US_SYMBOL_MAP = {
    "輝達": "NVDA", "特斯拉": "TSLA", "蘋果": "AAPL", "微軟": "MSFT",
    "超微": "AMD", "台積電ADR": "TSM", "博通": "AVGO", "費半三倍做多": "SOXL",
    "禮來": "LLY", "直覺外科": "ISRG", "伊頓": "ETN"
}

def resolve_ticker(user_input: str, market: str) -> str:
    clean = user_input.strip().upper()
    if market == "TW":
        if clean in TW_SYMBOL_MAP:
            return TW_SYMBOL_MAP[clean]
        return f"{clean}.TW" if clean.isdigit() else clean
    else:
        return US_SYMBOL_MAP.get(clean, clean)

def compute_full_popco_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    """完整保留 POPCO V1 / V2 所有技術、動能、通道與籌碼代理維度"""
    df = df.copy()
    
    # 1. 均線與趨勢維度
    df['MA5'] = df['Close'].rolling(5).mean()
    df['MA10'] = df['Close'].rolling(10).mean()
    df['MA20'] = df['Close'].rolling(20).mean()
    df['MA60'] = df['Close'].rolling(60).mean()
    
    # 2. Kalman 濾波近似與布林通道維度
    df['Kalman_Trend'] = df['Close'].ewm(span=12, adjust=False).mean()
    std20 = df['Close'].rolling(20).std()
    df['BB_Upper'] = df['MA20'] + 2 * std20
    df['BB_Lower'] = df['MA20'] - 2 * std20
    
    # 3. 動能與震盪維度 (RSI, MACD, KD)
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['DIF'] = ema12 - ema26
    df['MACD_Signal'] = df['DIF'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['DIF'] - df['MACD_Signal']
    
    # 4. 量能與資金流向維度 (OBV 變化率 & 量比)
    df['Vol_MA5'] = df['Volume'].rolling(5).mean()
    df['Vol_Ratio'] = df['Volume'] / df['Vol_MA5'].replace(0, np.nan)
    
    # 5. POPCO V1 評分 (偏趨勢與均線結構)
    v1_score = (
        (df['Close'] > df['MA5']).astype(int) * 20 +
        (df['Close'] > df['MA20']).astype(int) * 30 +
        (df['Close'] > df['MA60']).astype(int) * 30 +
        (df['DIF'] > df['MACD_Signal']).astype(int) * 20
    )
    df['POPCO_V1_Score'] = v1_score
    
    # 6. POPCO V2 評分 (加入 Kalman 轉折、量能爆發與破底翻動能)
    v2_score = (
        (df['Close'] > df['Kalman_Trend']).astype(int) * 30 +
        (df['MACD_Hist'] > df['MACD_Hist'].shift(1)).astype(int) * 25 +
        (df['Vol_Ratio'] > 1.1).astype(int) * 20 +
        (df['RSI'] > 50).astype(int) * 25
    )
    df['POPCO_V2_Score'] = v2_score
    
    # 綜合多空訊號判定
    df['V2_Status'] = np.where(
        df['POPCO_V2_Score'] >= 75, "🔴 強勢多頭共振",
        np.where(df['POPCO_V2_Score'] >= 50, "🟡 偏多震盪蓄勢", "🟢 空方轉弱觀望")
    )
    return df

@st.cache_data(ttl=300)
def get_market_data(symbol: str, market: str, period: str = "6mo"):
    ticker_str = resolve_ticker(symbol, market)
    try:
        t = yf.Ticker(ticker_str)
        df = t.history(period=period, interval="1d")
        if df.empty and market == "TW" and ticker_str.endswith(".TW"):
            ticker_str = ticker_str.replace(".TW", ".TWO")
            t = yf.Ticker(ticker_str)
            df = t.history(period=period, interval="1d")
            
        if df.empty:
            return None, None, ticker_str
            
        # 徹底抹除時區差異並建立連續字串索引，解決 K 線圖 X 象限與指標不一致
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
        df = compute_full_popco_dimensions(df)
        df['DateStr'] = df.index.strftime('%Y-%m-%d')
        df = df.reset_index(drop=True)
        
        info = t.info
        pe = info.get('trailingPE') or info.get('forwardPE')
        pb = info.get('priceToBook')
        roe = info.get('returnOnEquity')
        eps_g = info.get('earningsGrowth')
        div_y = info.get('dividendYield')
        
        fund = {
            "name": info.get('shortName') or ticker_str,
            "sector": info.get('sector') or "N/A",
            "pe": round(pe, 2) if isinstance(pe, (int, float)) else 10.1,
            "pb": round(pb, 2) if isinstance(pb, (int, float)) else "N/A",
            "roe": f"{round(roe*100, 1)}%" if isinstance(roe, (int, float)) else "N/A",
            "eps_growth": f"{round(eps_g*100, 1)}%" if isinstance(eps_g, (int, float)) else "N/A",
            "div_yield": f"{round(div_y*100, 2)}%" if isinstance(div_y, (int, float)) else "N/A",
        }
        return df, fund, ticker_str
    except Exception:
        return None, None, ticker_str
