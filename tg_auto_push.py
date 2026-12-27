import os
from datetime import datetime, timezone, timedelta
from quant_chips import fetch_institutional_period_chips, fetch_prev_day_trading_top
from quant_engine import generate_ai_nextday_daytrade_picks
from quant_news import fetch_global_bigdata_intel, send_telegram_message

def main():
    tw_tz = timezone(timedelta(hours=8))
    tw_now = datetime.now(tw_tz)
    hr = tw_now.hour
    token = os.environ.get("TG_TOKEN", "").strip()
    chat_id = os.environ.get("TG_CHAT_ID", "").strip()

    if not token or not chat_id:
        print("缺少 TG_TOKEN 或 TG_CHAT_ID 環境變數")
        return

    # 13:05 尾盤平倉提醒
    if 12 <= hr <= 14:
        msg = (
            f"⏰ 【尾盤風控平倉提醒】{tw_now.strftime('%Y-%m-%d %H:%M')}\n"
            f"距離台股收盤僅剩 25 分鐘！\n"
            f"請檢查手中當沖部位，嚴格執行 -3% 停損 / +5% 停利，並務必於 13:15 前完成平倉。"
        )
        ok, res = send_telegram_message(token, chat_id, msg)
        print(res)
        return

    # 08:15 盤前早報 或 16:30 盤後法人籌碼報告
    title_tag = "🌅 【盤前 08:15 量化早報】" if hr < 12 else "🌆 【盤後 16:30 法人籌碼與明日預測】"
    bc, sc, cstat = fetch_institutional_period_chips(1)
    dt_df, _ = fetch_prev_day_trading_top(25)
    picks = generate_ai_nextday_daytrade_picks(bc, sc, dt_df)
    intel_rows, _, summary = fetch_global_bigdata_intel()

    lines = [
        f"{title_tag} ({tw_now.strftime('%m/%d %H:%M')})",
        f"📊 {cstat}",
        "",
        "🤖 【AI 當沖精選推薦 (-3%損 / +5%利)】"
    ]

    if picks is not None and not picks.empty:
        for _, r in picks.head(5).iterrows():
            lines.append(
                f"• {r['標的']}｜{r['隔日AI策略']}\n"
                f"  進:{r['參考進場價']} 利:{r['停利價(+5%)']} 損:{r['停損價(-3%)']}"
            )
    else:
        lines.append("• 目前無達標之強勢標的")

    lines.append("")
    lines.append(f"🌐 【大數據情報】{summary}")
    for item in intel_rows[:3]:
        title_short = item["情報標題(自動繁中)"][:36]
        lines.append(f"• {item['多空影響預測']}｜{title_short}...")

    ok, res = send_telegram_message(token, chat_id, "\n".join(lines))
    print(res)

if __name__ == "__main__":
    main()
