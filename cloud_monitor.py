import os
import re
import json
import math
import requests
from datetime import datetime, timedelta, timezone

TW_TZ = timezone(timedelta(hours=8))
TWSE_MIS_URL = "https://" + "twse.com.tw/stock/api/getStockInfo.jsp"
STATE_FILE = "alert_state.json"

# ==========================================
# 1. 資金模式與 V3.1 勝率強化參數
# 預設 MAX_BUDGET_TWD = 0 代表「不限本金，每檔自動以 1 張精算損益」
# 若在 GitHub Secrets 設定 MAX_BUDGET_TWD (例如 300000)，則自動開啟額度防呆過濾
# ==========================================
DEFAULT_LOTS = 1               # 不限本金模式時，預設計算 1 張損益
BREAKOUT_PCT = 2.0             # 突破漲幅門檻 (%)
MAX_OPEN_GAP_PCT = 4.5         # 開盤跳空上限 (%)，超過視為開高過熱、略過避免接刀
MIN_VOL_LOTS = 1500            # 最小成交張數濾網
FEE_DISCOUNT = 0.28            # 券商手續費折數
MIN_FEE_TWD = 20               # 單筆最低手續費 (元)

env_budget = os.environ.get("MAX_BUDGET_TWD", "").strip()
MAX_BUDGET_TWD = float(env_budget) if env_budget.replace(".", "", 1).isdigit() else 0.0
UNLIMITED_MODE = (MAX_BUDGET_TWD <= 0)

DISCORD_WEBHOOK = os.environ.get("DISCORD_WEBHOOK", "").strip()
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

def get_realtime_tw_hot_list() -> list:
    """動態抓取盤中即時「成交量前 25 強」＋「漲幅前 25 強」（含上市 TAI 與上櫃 TWO）"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    base_y = "https://" + "yahoo.com"
    urls = [
        base_y + "volume?exchange=TAI",
        base_y + "volume?exchange=TWO",
        base_y + "change-up?exchange=TAI",
        base_y + "change-up?exchange=TWO"
    ]
    
