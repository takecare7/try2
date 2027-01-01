import streamlit as st
import pandas as pd
from replay_data_loader import (
    fetch_finmind_ticks,
    reconstruct_order_book,
    resolve_replay_stock,
    get_default_replay_date,
)
from replay_simulator import DayTradeReplaySimulator

def render_tick_replay_tab(popco_recommended_list=None):
    st.subheader("🎯 盤中五檔撮合與 Tick 級當沖回放模擬器")

    # 1. 標的選擇區：支援 POPCO V2 推薦/自選標的 + 任意台股代號或中文名稱自由輸入
    col1, col2, col3, col4 = st.columns([1.4, 1.6, 1.3, 1.2])

    with col1:
        mode = st.radio("標的來源", ["自由輸入代號/股名", "POPCO 推薦/自選"], horizontal=True)

    with col2:
        if mode == "POPCO 推薦/自選" and popco_recommended_list:
            raw_input = st.selectbox("選擇推薦當沖標的", popco_recommended_list)
        else:
            raw_input = st.text_input("輸入台股代號或名稱（如 3231、緯創、3037）", value="3231")

    stock_id, display_name = resolve_replay_stock(raw_input)

    with col3:
        target_date = st.text_input("回放交易日 (YYYY-MM-DD)", value=get_default_replay_date())

    with col4:
        init_cap = st.number_input("單日重置本金 (元)", min_value=50000, max_value=5000000, value=200000, step=50000)

    # 載入資料按鈕
    if st.button(f"📥 載入【{display_name}】歷史逐筆與五檔快照", type="primary"):
        with st.spinner(f"正在載入 {display_name} ({stock_id}) 於 {target_date} 的逐筆數據..."):
            raw_ticks = fetch_finmind_ticks(stock_id, target_date)
            if raw_ticks.empty:
                st.warning(f"查無 {display_name} 於 {target_date} 的 FinMind 逐筆資料（可能為假日或非交易日），請調整日期後重試。")
            else:
                book_df = reconstruct_order_book(raw_ticks)
                st.session_state["replay_book"] = book_df
                st.session_state["replay_stock_label"] = display_name
                st.session_state["replay_idx"] = min(25, len(book_df) - 1)
                is_etf = stock_id.strip().startswith("00")
                sim = DayTradeReplaySimulator(initial_capital=init_cap, is_etf=is_etf)
                best_cfg = sim.run_internal_strategy_scan(book_df, max_scans=100)
                st.session_state["replay_sim"] = sim
                st.session_state["replay_best_cfg"] = best_cfg
                st.success(f"載入完成！共 {len(book_df):,} 筆成交，已完成 {sim.internal_sim_count} 次內部策略參數推演。")

    # 2. 若已載入數據，顯示兩階段推演指標與五檔盤口
    if "replay_book" in st.session_state and not st.session_state["replay_book"].empty:
        book_df = st.session_state["replay_book"]
        stock_label = st.session_state.get("replay_stock_label", display_name)
        sim: DayTradeReplaySimulator = st.session_state["replay_sim"]
        best_cfg = st.session_state["replay_best_cfg"]
        idx = st.session_state["replay_idx"]
        curr = book_df.iloc[idx]

        # 頂部兩階段推演與損益摘要卡片
        m1, m2, m3, m4, m5 = st.columns(5)
        total_equity = sim.cash + (curr["bids"][0] * 1000 * sim.position_lots)
        net_pnl = int(round(total_equity - sim.initial_capital))

        m1.metric("內部累計推演", f"{sim.internal_sim_count} / 100 次")
        m2.metric("正式模擬執行", f"{sim.official_exec_count} / 10 筆")
        m3.metric("持有整張數", f"{sim.position_lots} 張 ({sim.position_lots*1000:,} 股)")
        m4.metric("可用現金", f"{sim.cash:,.0f} 元")
        m5.metric("當日淨損益 (含稅費)", f"{net_pnl:+,d} 元")

        st.divider()

        # 左側：五檔報價盤口；右側：回放進度與手動/AI 撮合控制
        left_col, right_col = st.columns([1.2, 1.8])

        with left_col:
            st.markdown(f"**📊 {stock_label} 五檔報價（時間：{curr['time']} | 成交：{curr['price']} {curr['tick_type']}）**")
            ob_rows = []
            for i in range(4, -1, -1):
                ob_rows.append({"委買張數": "", "價格": curr["asks"][i], "委賣張數": f"🟢 {curr['ask_vols'][i]}"})
            for i in range(5):
                ob_rows.append({"委買張數": f"🔴 {curr['bid_vols'][i]}", "價格": curr["bids"][i], "委賣張數": ""})
            st.dataframe(pd.DataFrame(ob_rows), use_container_width=True, hide_index=True)

        with right_col:
            st.markdown("**🎮 回放控制與整張下單撮合**")
            new_idx = st.slider("拖曳時間軸檢視盤中變化", 0, len(book_df) - 1, idx)
            if new_idx != idx:
                st.session_state["replay_idx"] = new_idx
                st.rerun()

            b1, b2, b3, b4 = st.columns(4)
            if b1.button("⏭️ 推進 50 筆", use_container_width=True):
                st.session_state["replay_idx"] = min(len(book_df) - 1, idx + 50)
                st.rerun()

            max_lots = sim.calc_max_affordable_lots(curr["asks"][0])
            if b2.button(f"🔴 市價買進 1 張 (可買{max_lots}張)", use_container_width=True):
                ok, msg = sim.execute_market_buy(curr["time"], curr["asks"][0], lots=1)
                st.toast(msg)
                st.rerun()

            if b3.button("🟢 市價全數平倉", use_container_width=True):
                ok, msg = sim.execute_market_sell(curr["time"], curr["bids"][0])
                st.toast(msg)
                st.rerun()

            if b4.button("🤖 AI 最佳策略回放", use_container_width=True):
                avg_vol = book_df["volume"].rolling(20, min_periods=1).mean()
                for step_i in range(idx, len(book_df) - 1):
                    row_i = book_df.iloc[step_i]
                    if sim.position_lots == 0 and sim.official_exec_count < 10:
                        if row_i["tick_type"] == "外盤" and row_i["volume"] > avg_vol.iloc[step_i] * best_cfg["best_vol_mult"]:
                            affordable = sim.calc_max_affordable_lots(row_i["asks"][0])
                            if affordable >= 1:
                                sim.execute_market_buy(row_i["time"], row_i["asks"][0], lots=1, reason="AI量能突破進場")
                    elif sim.position_lots > 0:
                        ret = (row_i["bids"][0] - sim.avg_cost) / sim.avg_cost
                        if ret >= best_cfg["best_tp"] or ret <= -best_cfg["best_sl"] or step_i == len(book_df) - 2:
                            sim.execute_market_sell(row_i["time"], row_i["bids"][0], reason="AI停利/停損/尾盤平倉")
                st.session_state["replay_idx"] = len(book_df) - 1
                st.rerun()

            st.caption(f"💡 階段一最佳推演參數：量能倍數 {best_cfg['best_vol_mult']}x｜停利 {best_cfg['best_tp']*100:.2f}%｜停損 {best_cfg['best_sl']*100:.2f}%｜預估勝率 {best_cfg['est_win_rate']}%")

            if sim.trade_log:
                st.markdown("**📜 正式模擬成交明細（含稅費精算）**")
                st.dataframe(pd.DataFrame(sim.trade_log), use_container_width=True, hide_index=True)
