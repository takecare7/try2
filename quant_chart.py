import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def calculate_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """計算 Supertrend (ST) 指標，回傳包含 ST_UP, ST_DN, ST_DIR 的 DataFrame"""
    df = df.copy()
    high = df['High'].values
    low = df['Low'].values
    close = df['Close'].values
    n = len(df)

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1])
        )

    atr = pd.Series(tr).ewm(alpha=1 / period, adjust=False).mean().values
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr

    upper_band = np.copy(upper_basic)
    lower_band = np.copy(lower_basic)
    direction = np.ones(n, dtype=int)  # 1: 多頭 (UP), -1: 空頭 (DN)

    for i in range(1, n):
        if lower_basic[i] > lower_band[i - 1] or close[i - 1] < lower_band[i - 1]:
            lower_band[i] = lower_basic[i]
        else:
            lower_band[i] = lower_band[i - 1]

        if upper_basic[i] < upper_band[i - 1] or close[i - 1] > upper_band[i - 1]:
            upper_band[i] = upper_basic[i]
        else:
            upper_band[i] = upper_band[i - 1]

        if direction[i - 1] == 1:
            direction[i] = -1 if close[i] < lower_band[i] else 1
        else:
            direction[i] = 1 if close[i] > upper_band[i] else -1

    df['ST_DIR'] = direction
    df['ST_UP'] = np.where(direction == 1, lower_band, np.nan)
    df['ST_DN'] = np.where(direction == -1, upper_band, np.nan)
    return df


def calculate_luxalgo_smc(
    df: pd.DataFrame,
    swing_length: int = 50,
    internal_length: int = 5,
    eq_length: int = 3,
    eq_threshold: float = 0.1,
    max_internal_ob: int = 5,
    max_swing_ob: int = 5,
    mitigation_close: bool = False
) -> dict:
    """
    完整轉換 LuxAlgo Smart Money Concepts (SMC) Pine Script 核心演算法
    包含：Swing/Internal BOS & CHoCH、Order Blocks (高波動過濾與緩解)、EQH/EQL、FVG、Premium/Discount Zones
    """
    high = df['High'].values
    low = df['Low'].values
    close = df['Close'].values
    open_ = df['Open'].values
    n = len(df)

    # 1. 波動率過濾 (ATR 200) 與 parsedHighs / parsedLows
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    atr200 = pd.Series(tr).ewm(alpha=1 / 200, adjust=False).mean().values

    high_vol_bar = (high - low) >= (2.0 * atr200)
    parsed_high = np.where(high_vol_bar, low, high)
    parsed_low = np.where(high_vol_bar, high, low)

    # 輔助函式：計算 leg 狀態 (0: BEARISH_LEG, 1: BULLISH_LEG)
    def compute_legs(size: int) -> np.ndarray:
        legs = np.zeros(n, dtype=int)
        curr_leg = 0
        for i in range(size, n):
            window_high = np.max(high[i - size + 1:i + 1])
            window_low = np.min(low[i - size + 1:i + 1])
            if high[i - size] > window_high:
                curr_leg = 0  # BEARISH_LEG (出現波段高點)
            elif low[i - size] < window_low:
                curr_leg = 1  # BULLISH_LEG (出現波段低點)
            legs[i] = curr_leg
        return legs

    swing_legs = compute_legs(swing_length)
    internal_legs = compute_legs(internal_length)
    eq_legs = compute_legs(eq_length)

    # 狀態追蹤器
    swing_high = {'level': np.nan, 'last': np.nan, 'crossed': False, 'idx': 0}
    swing_low = {'level': np.nan, 'last': np.nan, 'crossed': False, 'idx': 0}
    internal_high = {'level': np.nan, 'last': np.nan, 'crossed': False, 'idx': 0}
    internal_low = {'level': np.nan, 'last': np.nan, 'crossed': False, 'idx': 0}
    eq_high = {'level': np.nan, 'idx': 0}
    eq_low = {'level': np.nan, 'idx': 0}

    swing_bias = 0      # +1 Bullish, -1 Bearish
    internal_bias = 0

    trailing_top = np.nan
    trailing_bottom = np.nan

    structures = []       # BOS / CHoCH 標籤與連線
    swing_obs = []        # 波段訂單塊
    internal_obs = []     # 內部訂單塊
    eq_levels = []        # EQH / EQL
    fvgs = []             # Fair Value Gaps

    def store_ob(ob_list: list, pivot_idx: int, cur_idx: int, bias: int, max_keep: int):
        if pivot_idx >= cur_idx:
            return
        if bias == 1:  # Bullish OB 找區間最低點
            seg = parsed_low[pivot_idx:cur_idx]
            rel_idx = int(np.argmin(seg)) + pivot_idx
        else:          # Bearish OB 找區間最高點
            seg = parsed_high[pivot_idx:cur_idx]
            rel_idx = int(np.argmax(seg)) + pivot_idx

        ob_list.insert(0, {
            'top': parsed_high[rel_idx],
            'bottom': parsed_low[rel_idx],
            'start_idx': rel_idx,
            'end_idx': n - 1,
            'bias': bias,
            'mitigated': False
        })
        if len(ob_list) > max_keep * 3:
            ob_list.pop()

    for i in range(1, n):
        # --- 更新 Trailing Extremes ---
        if not np.isnan(trailing_top):
            trailing_top = max(trailing_top, high[i])
        if not np.isnan(trailing_bottom):
            trailing_bottom = min(trailing_bottom, low[i])

        # --- 偵測新 Swing Pivot ---
        if i >= swing_length:
            leg_diff = swing_legs[i] - swing_legs[i - 1]
            p_idx = i - swing_length
            if leg_diff == -1:  # Start of Bearish Leg -> 新 Swing High
                swing_high['last'] = swing_high['level']
                swing_high['level'] = high[p_idx]
                swing_high['crossed'] = False
                swing_high['idx'] = p_idx
                trailing_top = high[p_idx]
            elif leg_diff == 1:  # Start of Bullish Leg -> 新 Swing Low
                swing_low['last'] = swing_low['level']
                swing_low['level'] = low[p_idx]
                swing_low['crossed'] = False
                swing_low['idx'] = p_idx
                trailing_bottom = low[p_idx]

        # --- 偵測新 Internal Pivot ---
        if i >= internal_length:
            i_diff = internal_legs[i] - internal_legs[i - 1]
            p_idx = i - internal_length
            if i_diff == -1:
                internal_high['last'] = internal_high['level']
                internal_high['level'] = high[p_idx]
                internal_high['crossed'] = False
                internal_high['idx'] = p_idx
            elif i_diff == 1:
                internal_low['last'] = internal_low['level']
                internal_low['level'] = low[p_idx]
                internal_low['crossed'] = False
                internal_low['idx'] = p_idx

        # --- 偵測 EQH / EQL ---
        if i >= eq_length:
            e_diff = eq_legs[i] - eq_legs[i - 1]
            p_idx = i - eq_length
            if e_diff == -1:
                if not np.isnan(eq_high['level']) and abs(eq_high['level'] - high[p_idx]) < eq_threshold * atr200[i]:
                    eq_levels.append({
                        'type': 'EQH', 'price': high[p_idx],
                        'start_idx': eq_high['idx'], 'end_idx': p_idx
                    })
                eq_high['level'] = high[p_idx]
                eq_high['idx'] = p_idx
            elif e_diff == 1:
                if not np.isnan(eq_low['level']) and abs(eq_low['level'] - low[p_idx]) < eq_threshold * atr200[i]:
                    eq_levels.append({
                        'type': 'EQL', 'price': low[p_idx],
                        'start_idx': eq_low['idx'], 'end_idx': p_idx
                    })
                eq_low['level'] = low[p_idx]
                eq_low['idx'] = p_idx

        # --- 結構突破判定 (Internal Structure) ---
        if not np.isnan(internal_high['level']) and not internal_high['crossed'] and close[i] > internal_high['level']:
            tag = 'CHoCH' if internal_bias == -1 else 'BOS'
            internal_bias = 1
            internal_high['crossed'] = True
            structures.append({
                'level': 'Internal', 'tag': tag, 'bias': 1,
                'price': internal_high['level'], 'start_idx': internal_high['idx'], 'end_idx': i
            })
            store_ob(internal_obs, internal_high['idx'], i, 1, max_internal_ob)

        if not np.isnan(internal_low['level']) and not internal_low['crossed'] and close[i] < internal_low['level']:
            tag = 'CHoCH' if internal_bias == 1 else 'BOS'
            internal_bias = -1
            internal_low['crossed'] = True
            structures.append({
                'level': 'Internal', 'tag': tag, 'bias': -1,
                'price': internal_low['level'], 'start_idx': internal_low['idx'], 'end_idx': i
            })
            store_ob(internal_obs, internal_low['idx'], i, -1, max_internal_ob)

        # --- 結構突破判定 (Swing Structure) ---
        if not np.isnan(swing_high['level']) and not swing_high['crossed'] and close[i] > swing_high['level']:
            tag = 'CHoCH' if swing_bias == -1 else 'BOS'
            swing_bias = 1
            swing_high['crossed'] = True
            structures.append({
                'level': 'Swing', 'tag': tag, 'bias': 1,
                'price': swing_high['level'], 'start_idx': swing_high['idx'], 'end_idx': i
            })
            store_ob(swing_obs, swing_high['idx'], i, 1, max_swing_ob)

        if not np.isnan(swing_low['level']) and not swing_low['crossed'] and close[i] < swing_low['level']:
            tag = 'CHoCH' if swing_bias == 1 else 'BOS'
            swing_bias = -1
            swing_low['crossed'] = True
            structures.append({
                'level': 'Swing', 'tag': tag, 'bias': -1,
                'price': swing_low['level'], 'start_idx': swing_low['idx'], 'end_idx': i
            })
            store_ob(swing_obs, swing_low['idx'], i, -1, max_swing_ob)

        # --- 訂單塊緩解檢查 (Mitigation) ---
        bull_src = close[i] if mitigation_close else low[i]
        bear_src = close[i] if mitigation_close else high[i]

        for ob_list in (internal_obs, swing_obs):
            for ob in ob_list:
                if not ob['mitigated']:
                    if ob['bias'] == 1 and bull_src < ob['bottom']:
                        ob['mitigated'] = True
                        ob['end_idx'] = i
                    elif ob['bias'] == -1 and bear_src > ob['top']:
                        ob['mitigated'] = True
                        ob['end_idx'] = i

        # --- Fair Value Gaps (FVG) 偵測 ---
        if i >= 2:
            # Bullish FVG: low[i] > high[i-2] 且 close[i-1] > high[i-2]
            if low[i] > high[i - 2] and close[i - 1] > high[i - 2]:
                fvgs.append({
                    'bias': 1, 'top': low[i], 'bottom': high[i - 2],
                    'start_idx': i - 1, 'end_idx': min(n - 1, i + 5)
                })
            # Bearish FVG: high[i] < low[i-2] 且 close[i-1] < low[i-2]
            elif high[i] < low[i - 2] and close[i - 1] < low[i - 2]:
                fvgs.append({
                    'bias': -1, 'top': low[i - 2], 'bottom': high[i],
                    'start_idx': i - 1, 'end_idx': min(n - 1, i + 5)
                })

    # 只保留未緩解（有效）的前 N 個 Order Blocks
    active_internal_obs = [ob for ob in internal_obs if not ob['mitigated']][:max_internal_ob]
    active_swing_obs = [ob for ob in swing_obs if not ob['mitigated']][:max_swing_ob]

    # 計算溢價/折價區 (Premium / Equilibrium / Discount Zones)
    pd_zones = None
    if not np.isnan(trailing_top) and not np.isnan(trailing_bottom) and trailing_top > trailing_bottom:
        eq_mid = (trailing_top + trailing_bottom) / 2.0
        pd_zones = {
            'top': trailing_top,
            'premium_bottom': 0.95 * trailing_top + 0.05 * trailing_bottom,
            'equilibrium': eq_mid,
            'discount_top': 0.95 * trailing_bottom + 0.05 * trailing_top,
            'bottom': trailing_bottom
        }

    return {
        'structures': structures[-25:],  # 保留最近 25 個結構標籤避免畫面過於擁擠
        'internal_obs': active_internal_obs,
        'swing_obs': active_swing_obs,
        'eq_levels': eq_levels[-10:],
        'fvgs': fvgs[-12:],
        'pd_zones': pd_zones,
        'swing_bias': swing_bias
    }


def build_quant_kline_chart(
    df: pd.DataFrame,
    title: str = "量化多空結構與 K 線圖",
    tw_color: bool = True,
    show_st: bool = True,
    show_internal_smc: bool = True,
    show_swing_smc: bool = True,
    show_ob: bool = True,
    show_fvg: bool = False,
    show_pd_zones: bool = False
) -> go.Figure:
    """
    建立白底專業量化 K 線圖：
    - 修正 Supertrend (ST) 紅漲綠跌配色 (tw_color=True 時：多頭支撐線紅 #f23645、空頭壓力線綠 #089981)
    - 完整疊加 LuxAlgo Smart Money Concepts (BOS/CHoCH, Order Blocks, EQH/EQL, FVG, Premium/Discount)
    """
    df = df.copy().reset_index(drop=True)
    if 'Date' in df.columns:
        x_vals = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d %H:%M').tolist()
    else:
        x_vals = [str(i) for i in range(len(df))]

    # 計算指標
    df = calculate_supertrend(df)
    smc = calculate_luxalgo_smc(df)

    # 紅漲綠跌 vs 綠漲紅跌配色邏輯（修正 ST 線顏色）
    if tw_color:
        bull_color = '#f23645'      # 台股多頭：紅色
        bear_color = '#089981'      # 台股空頭：綠色
        bull_ob_fill = 'rgba(242, 54, 69, 0.16)'
        bear_ob_fill = 'rgba(8, 153, 129, 0.16)'
    else:
        bull_color = '#089981'      # 美股多頭：綠色
        bear_color = '#f23645'      # 美股空頭：紅色
        bull_ob_fill = 'rgba(8, 153, 129, 0.16)'
        bear_ob_fill = 'rgba(242, 54, 69, 0.16)'

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.78, 0.22]
    )

    # 1. 主圖 K 線
    fig.add_trace(
        go.Candlestick(
            x=x_vals,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            increasing_line_color=bull_color,
            increasing_fillcolor=bull_color,
            decreasing_line_color=bear_color,
            decreasing_fillcolor=bear_color,
            name='K線'
        ),
        row=1, col=1
    )

    # 2. Supertrend (ST) 趨勢線（修正紅漲綠跌顏色對應）
    if show_st:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df['ST_UP'],
                mode='lines',
                line=dict(color=bull_color, width=2),
                name='ST 多頭支撐',
                connectgaps=False
            ),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df['ST_DN'],
                mode='lines',
                line=dict(color=bear_color, width=2),
                name='ST 空頭壓力',
                connectgaps=False
            ),
            row=1, col=1
        )

    # 3. 繪製 Order Blocks (Internal & Swing)
    if show_ob:
        for ob in smc['internal_obs']:
            c_fill = bull_ob_fill if ob['bias'] == 1 else bear_ob_fill
            c_line = bull_color if ob['bias'] == 1 else bear_color
            fig.add_shape(
                type='rect',
                x0=x_vals[ob['start_idx']],
                x1=x_vals[-1],
                y0=ob['bottom'],
                y1=ob['top'],
                fillcolor=c_fill,
                line=dict(color=c_line, width=1, dash='dot'),
                layer='below',
                row=1, col=1
            )

        for ob in smc['swing_obs']:
            c_fill = bull_ob_fill if ob['bias'] == 1 else bear_ob_fill
            c_line = bull_color if ob['bias'] == 1 else bear_color
            fig.add_shape(
                type='rect',
                x0=x_vals[ob['start_idx']],
                x1=x_vals[-1],
                y0=ob['bottom'],
                y1=ob['top'],
                fillcolor=c_fill,
                line=dict(color=c_line, width=1.5),
                layer='below',
                row=1, col=1
            )

    # 4. 繪製 BOS / CHoCH 市場結構線與標籤
    for st in smc['structures']:
        if st['level'] == 'Internal' and not show_internal_smc:
            continue
        if st['level'] == 'Swing' and not show_swing_smc:
            continue

        s_color = bull_color if st['bias'] == 1 else bear_color
        dash_style = 'dash' if st['level'] == 'Internal' else 'solid'
        mid_idx = (st['start_idx'] + st['end_idx']) // 2

        fig.add_shape(
            type='line',
            x0=x_vals[st['start_idx']],
            x1=x_vals[st['end_idx']],
            y0=st['price'],
            y1=st['price'],
            line=dict(color=s_color, width=1.2, dash=dash_style),
            row=1, col=1
        )
        fig.add_annotation(
            x=x_vals[mid_idx],
            y=st['price'],
            text=st['tag'],
            showarrow=False,
            yshift=10 if st['bias'] == 1 else -10,
            font=dict(size=9 if st['level'] == 'Internal' else 11, color=s_color, family='Arial Black'),
            row=1, col=1
        )

    # 5. 繪製 EQH / EQL 流動性等高/等低線
    for eq in smc['eq_levels']:
        e_color = bear_color if eq['type'] == 'EQH' else bull_color
        fig.add_shape(
            type='line',
            x0=x_vals[eq['start_idx']],
            x1=x_vals[eq['end_idx']],
            y0=eq['price'],
            y1=eq['price'],
            line=dict(color=e_color, width=1, dash='dot'),
            row=1, col=1
        )
        fig.add_annotation(
            x=x_vals[eq['end_idx']],
            y=eq['price'],
            text=eq['type'],
            showarrow=False,
            yshift=10 if eq['type'] == 'EQH' else -10,
            font=dict(size=9, color=e_color),
            row=1, col=1
        )

    # 6. 繪製 Fair Value Gaps (FVG)
    if show_fvg:
        for fvg in smc['fvgs']:
            f_fill = 'rgba(242, 54, 69, 0.12)' if (fvg['bias'] == 1 and tw_color) or (fvg['bias'] == -1 and not tw_color) else 'rgba(8, 153, 129, 0.12)'
            fig.add_shape(
                type='rect',
                x0=x_vals[fvg['start_idx']],
                x1=x_vals[fvg['end_idx']],
                y0=fvg['bottom'],
                y1=fvg['top'],
                fillcolor=f_fill,
                line=dict(width=0),
                layer='below',
                row=1, col=1
            )

    # 7. 繪製 Premium / Equilibrium / Discount Zones
    if show_pd_zones and smc['pd_zones']:
        pdz = smc['pd_zones']
        x_start = x_vals[max(0, len(x_vals) - 40)]
        x_end = x_vals[-1]
        # 溢價區 (Premium)
        fig.add_shape(
            type='rect', x0=x_start, x1=x_end, y0=pdz['premium_bottom'], y1=pdz['top'],
            fillcolor=bear_ob_fill, line=dict(width=0), layer='below', row=1, col=1
        )
        # 折價區 (Discount)
        fig.add_shape(
            type='rect', x0=x_start, x1=x_end, y0=pdz['bottom'], y1=pdz['discount_top'],
            fillcolor=bull_ob_fill, line=dict(width=0), layer='below', row=1, col=1
        )
        # 均衡線 (Equilibrium 50%)
        fig.add_shape(
            type='line', x0=x_start, x1=x_end, y0=pdz['equilibrium'], y1=pdz['equilibrium'],
            line=dict(color='#878b94', width=1, dash='dash'), row=1, col=1
        )

    # 8. 副圖成交量 (紅漲綠跌同步)
    if 'Volume' in df.columns:
        vol_colors = [
            bull_color if df['Close'].iloc[i] >= df['Open'].iloc[i] else bear_color
            for i in range(len(df))
        ]
        fig.add_trace(
            go.Bar(
                x=x_vals,
                y=df['Volume'],
                marker_color=vol_colors,
                name='成交量',
                opacity=0.8
            ),
            row=2, col=1
        )

    # 9. 乾淨白底佈局設定
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color='#1e222d')),
        template='plotly_white',
        paper_bgcolor='#ffffff',
        plot_bgcolor='#ffffff',
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        margin=dict(l=50, r=50, t=60, b=40),
        height=720
    )

    fig.update_xaxes(showgrid=True, gridcolor='#f0f3fa', type='category', nticks=12)
    fig.update_yaxes(showgrid=True, gridcolor='#f0f3fa', side='right')

    return fig
