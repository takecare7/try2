from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
  """統一攤平 MultiIndex 並強制轉換為全小寫欄位: open, high, low, close, volume"""
  if df is None or df.empty:
    return pd.DataFrame()
  df = df.copy()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

  df.columns = [str(c).strip().lower() for c in df.columns]
  if "adj close" in df.columns and "close" not in df.columns:
    df = df.rename(columns={"adj close": "close"})

  df = df.loc[:, ~df.columns.duplicated()]
  for col in ["open", "high", "low", "close", "volume"]:
    if col in df.columns:
      df[col] = pd.to_numeric(df[col], errors="coerce")
  if "volume" in df.columns:
    df["volume"] = df["volume"].fillna(0)

  return df.dropna(subset=["close"]) if "close" in df.columns else df


@st.cache_data(ttl=3600)
def get_tw_stock_list() -> dict:
  """取得台股上市/上櫃熱門股票與 ETF 對照表"""
  default_pool = {
      "2330": "台積電",
      "2317": "鴻海",
      "2454": "聯發科",
      "2382": "廣達",
      "3231": "緯創",
      "2356": "英業達",
      "2376": "技嘉",
      "2603": "長榮",
      "2609": "陽明",
      "2615": "萬海",
      "2881": "富邦金",
      "2882": "國泰金",
      "2891": "中信金",
      "0050": "元大台灣50",
      "0056": "元大高股息",
      "00878": "國泰永續高股息",
      "00919": "群益台灣精選高息",
      "00929": "復華台灣科技優息",
      "00632R": "元大台灣50反1",
      "3008": "大立光",
      "3034": "聯詠",
      "2303": "聯電",
      "3711": "日月光投控",
      "2308": "台達電",
      "6669": "緯穎",
      "3017": "奇鋐",
      "3324": "雙鴻",
      "1513": "中興電",
      "1519": "華城",
      "1503": "士電",
  }
  try:
    url = "https://twse.com.tw"
    res = requests.get(url, timeout=5)
    if res.status_code == 200:
      for item in res.json():
        code = item.get("Code", "").strip()
        name = item.get("Name", "").strip()
        if code and name and len(code) <= 6:
          default_pool[code] = name
  except Exception:
    pass
  return default_pool


@st.cache_data(ttl=60)
def fetch_kline_data(
    symbol: str, mkt: str = "TW", tf: str = "1d", period: str = "6mo"
) -> pd.DataFrame:
  """抓取日K或分K數據 (支援盤中 1m / 5m / 15m / 60m / 1d)"""
  ticker = symbol.strip().upper()
  if mkt == "TW" and not (
      ticker.endswith(".TW") or ticker.endswith(".TWO")
  ):
    ticker = f"{ticker}.TW"

  # 根據週期自動調整最佳抓取區間
  if tf in ["1m", "2m"]:
    period = "1d"
  elif tf in ["5m", "15m", "30m"]:
    period = "5d"
  elif tf in ["60m", "1h"]:
    period = "1mo"

  try:
    df = yf.download(ticker, period=period, interval=tf, progress=False)
    if df is None or df.empty:
      if ticker.endswith(".TW"):
        ticker_two = ticker.replace(".TW", ".TWO")
        df = yf.download(
            ticker_two, period=period, interval=tf, progress=False
        )
    df = normalize_df(df)
    if not df.empty and "volume" in df.columns and mkt == "TW":
      # yfinance 台股成交量單位為「股」，轉換為「張」(除以 1000)
      if df["volume"].median() > 100000:
        df["volume"] = df["volume"] / 1000.0
    return df
  except Exception:
    return pd.DataFrame()


@st.cache_data(ttl=120)
def get_prev_day_volume(symbol: str, mkt: str = "TW") -> float:
  """取得昨日總成交量 (張)"""
  df_d = fetch_kline_data(symbol, mkt=mkt, tf="1d", period="5d")
  if df_d is not None and len(df_d) >= 2:
    return float(df_d["volume"].iloc[-2])
  elif df_d is not None and len(df_d) == 1:
    return float(df_d["volume"].iloc[-1])
  return 5000.0
