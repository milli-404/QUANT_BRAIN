"""
features_layer.py — Full 53-Feature Vector (Layer 3)
Spec: CLAUDE_minor.md §3

Category         Count  Features
─────────────────────────────────────────────────────────────
Price-based        6    log_return, high_low_range, close_open_range,
                         upper_shadow, lower_shadow, gap
Moving Averages    4    price_to_sma20, price_to_sma50, sma20_to_sma50, ema_12_26_spread
Momentum           5    rsi_14, stoch_k, stoch_d, williams_r, cci_20
MACD               3    macd_line_norm, macd_signal_norm, macd_hist_norm
Volatility         4    bollinger_pctb, bollinger_bw, natr_14, realized_vol_20
Volume             4    volume_ratio, obv_slope, mfi_14, ofi_proxy
Trend              3    adx_14, plus_di_norm, minus_di_norm
Structure          4    hurst_30, hurst_60, vol_regime, trend_strength_tsi
Momentum Custom    3    momentum_5, momentum_10, price_momentum_composite
Candlestick        2    candle_pattern_score, doji_flag
Weekly TF         10    rsi_w, macd_hist_w, bollinger_pctb_w, adx_w, vol_ratio_w,
                         momentum_5w, trend_strength_w, volume_ratio_w, sma_cross_w, mfi_w
Monthly TF         5    rsi_m, trend_strength_m, vol_regime_m, momentum_m, sma_cross_m
─────────────────────────────────────────────────────────────
RAW TOTAL         53    → after correlation pruning (ρ>0.95) → ~48 net
"""

import pandas as pd
import numpy as np
import ta
import config


# ── Hurst Exponent (R/S Analysis) ─────────────────────────────────────────

def _hurst_single(series: np.ndarray, n: int) -> float:
    """Compute Hurst exponent for a window of log-returns."""
    if len(series) < n or np.std(series) == 0:
        return 0.5
    s = series[-n:]
    mean_s = np.mean(s)
    devs = np.cumsum(s - mean_s)
    R = devs.max() - devs.min()
    S = np.std(s, ddof=1)
    return float(np.log(R / S) / np.log(n)) if R > 0 and S > 0 else 0.5


def _rolling_hurst(series: pd.Series, window: int) -> pd.Series:
    arr = series.fillna(0).values
    out = np.full(len(arr), 0.5)
    for i in range(window, len(arr)):
        out[i] = _hurst_single(arr[i - window: i], window)
    return pd.Series(out, index=series.index)


# ── Weekly / Monthly indicator helpers ────────────────────────────────────

def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample daily OHLCV to weekly ('W') or monthly ('ME') bars."""
    r = df[['open', 'high', 'low', 'close', 'volume']].resample(rule).agg({
        'open':   'first',
        'high':   'max',
        'low':    'min',
        'close':  'last',
        'volume': 'sum',
    }).dropna()
    return r


def _weekly_features(df_daily: pd.DataFrame) -> pd.DataFrame:
    """Compute 10 weekly-timeframe features, forward-filled back to daily index."""
    wk = _resample_ohlcv(df_daily, 'W')
    if len(wk) < 30:
        # Not enough weeks — return zeros
        return pd.DataFrame(0.0, index=df_daily.index, columns=[
            'rsi_w', 'macd_hist_w', 'bollinger_pctb_w', 'adx_w', 'vol_ratio_w',
            'momentum_5w', 'trend_strength_w', 'volume_ratio_w', 'sma_cross_w', 'mfi_w',
        ])

    wf = pd.DataFrame(index=wk.index)

    # RSI(14) on weekly closes → [0, 1]
    wf['rsi_w'] = ta.momentum.RSIIndicator(wk['close'], window=14).rsi() / 100.0

    # MACD histogram / ATR(14) on weekly
    macd_w = ta.trend.MACD(wk['close'], window_slow=26, window_fast=12, window_sign=9)
    atr_w  = ta.volatility.AverageTrueRange(wk['high'], wk['low'], wk['close'], window=14).average_true_range()
    wf['macd_hist_w'] = macd_w.macd_diff() / atr_w.replace(0, np.nan)

    # Bollinger %B on weekly
    bb_w = ta.volatility.BollingerBands(wk['close'], window=20, window_dev=2)
    wf['bollinger_pctb_w'] = bb_w.bollinger_pband()

    # ADX(14) / 100 on weekly
    adx_w = ta.trend.ADXIndicator(wk['high'], wk['low'], wk['close'], window=14)
    wf['adx_w'] = adx_w.adx() / 100.0

    # Volume ratio: current week vs 20-week SMA
    vol_ma_w = wk['volume'].rolling(20).mean()
    wf['vol_ratio_w'] = wk['volume'] / vol_ma_w.replace(0, np.nan)

    # 5-week price momentum
    wf['momentum_5w'] = wk['close'].pct_change(5)

    # Trend Strength Index on weekly (20 weeks)
    up_w   = wk['close'].diff().rolling(20).apply(lambda x: (x > 0).sum(), raw=True)
    dn_w   = wk['close'].diff().rolling(20).apply(lambda x: (x < 0).sum(), raw=True)
    wf['trend_strength_w'] = (up_w - dn_w) / 20.0

    # Volume ratio (duplicate but normalized differently — zscore proxy)
    wf['volume_ratio_w'] = (wk['volume'] - wk['volume'].rolling(20).mean()) / (wk['volume'].rolling(20).std() + 1e-9)

    # SMA cross signal: ema20 > ema50 → +1, else -1
    ema20_w = wk['close'].ewm(span=20, adjust=False).mean()
    ema50_w = wk['close'].ewm(span=50, adjust=False).mean()
    wf['sma_cross_w'] = np.where(ema20_w > ema50_w, 1.0, -1.0)

    # MFI(14) on weekly → [0, 1]
    wf['mfi_w'] = ta.volume.MFIIndicator(wk['high'], wk['low'], wk['close'], wk['volume'], window=14).money_flow_index() / 100.0

    # Forward-fill weekly values back to daily index
    wf = wf.replace([np.inf, -np.inf], np.nan)
    wf_daily = wf.reindex(df_daily.index, method='ffill')
    return wf_daily.fillna(0.0)


def _monthly_features(df_daily: pd.DataFrame) -> pd.DataFrame:
    """Compute 5 monthly-timeframe features, forward-filled back to daily index."""
    try:
        mo = _resample_ohlcv(df_daily, 'ME')
    except Exception:
        mo = _resample_ohlcv(df_daily, 'M')   # pandas <2.2 fallback

    if len(mo) < 14:
        return pd.DataFrame(0.0, index=df_daily.index, columns=[
            'rsi_m', 'trend_strength_m', 'vol_regime_m', 'momentum_m', 'sma_cross_m',
        ])

    mf = pd.DataFrame(index=mo.index)

    # RSI(14) on monthly closes → [0, 1]
    mf['rsi_m'] = ta.momentum.RSIIndicator(mo['close'], window=14).rsi() / 100.0

    # Trend Strength Index (20 months)
    up_m = mo['close'].diff().rolling(20, min_periods=5).apply(lambda x: (x > 0).sum(), raw=True)
    dn_m = mo['close'].diff().rolling(20, min_periods=5).apply(lambda x: (x < 0).sum(), raw=True)
    mf['trend_strength_m'] = (up_m - dn_m) / 20.0

    # Volatility regime on monthly returns
    log_ret_m  = np.log(mo['close'] / mo['close'].shift(1))
    vol_20m    = log_ret_m.rolling(20, min_periods=5).std()
    vol_252d_equiv = log_ret_m.rolling(60, min_periods=10).std()   # ~5yr monthly window
    ratio_m    = vol_20m / vol_252d_equiv.replace(0, np.nan)
    mf['vol_regime_m'] = np.select(
        [ratio_m < 0.5, (ratio_m >= 0.5) & (ratio_m < 1.0),
         (ratio_m >= 1.0) & (ratio_m < 1.5), ratio_m >= 1.5],
        [0.0, 0.5, 0.75, 1.0], default=0.5
    )

    # 12-month price momentum (1-year momentum)
    mf['momentum_m'] = mo['close'].pct_change(12)

    # SMA cross signal on monthly: ema6 vs ema12
    ema6_m  = mo['close'].ewm(span=6,  adjust=False).mean()
    ema12_m = mo['close'].ewm(span=12, adjust=False).mean()
    mf['sma_cross_m'] = np.where(ema6_m > ema12_m, 1.0, -1.0)

    mf = mf.replace([np.inf, -np.inf], np.nan)
    mf_daily = mf.reindex(df_daily.index, method='ffill')
    return mf_daily.fillna(0.0)


# ── Main Feature Engineering Class ────────────────────────────────────────

class FeatureEngineer:

    @staticmethod
    def generate_features(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        # ── 1. Price-based (6) ──────────────────────────────────────────
        df['log_return']      = np.log(df['close'] / df['close'].shift(1))
        df['high_low_range']  = (df['high'] - df['low']) / df['close']
        df['close_open_range']= (df['close'] - df['open']) / df['close']
        df['upper_shadow']    = (df['high'] - df[['open','close']].max(axis=1)) / df['close']
        df['lower_shadow']    = (df[['open','close']].min(axis=1) - df['low']) / df['close']
        df['gap']             = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)

        # ── 2. Moving Averages (4) ──────────────────────────────────────
        sma20 = df['close'].rolling(20).mean()
        sma50 = df['close'].rolling(50).mean()
        df['price_to_sma20']  = df['close'] / sma20 - 1
        df['price_to_sma50']  = df['close'] / sma50 - 1
        df['sma20_to_sma50']  = sma20 / sma50 - 1
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        df['ema_12_26_spread']= (ema12 - ema26) / df['close']

        # ── 3. Momentum (6) ─────────────────────────────────────────────
        df['rsi_14']   = ta.momentum.RSIIndicator(df['close'], window=config.RSI_PERIOD).rsi() / 100.0
        df['rsi_7']    = ta.momentum.RSIIndicator(df['close'], window=7).rsi() / 100.0
        stoch = ta.momentum.StochasticOscillator(df['high'], df['low'], df['close'], window=config.STOCH_PERIOD)
        df['stoch_k']  = stoch.stoch() / 100.0
        df['stoch_d']  = stoch.stoch_signal() / 100.0
        df['williams_r']= (ta.momentum.WilliamsRIndicator(df['high'], df['low'], df['close'], lbp=14).williams_r() + 100) / 100.0
        df['cci_20']   = ta.trend.CCIIndicator(df['high'], df['low'], df['close'], window=config.CCI_PERIOD).cci() / 200 + 0.5

        # ── 4. MACD (3) ─────────────────────────────────────────────────
        macd = ta.trend.MACD(df['close'], window_slow=config.MACD_SLOW, window_fast=config.MACD_FAST, window_sign=config.MACD_SIGNAL)
        atr  = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=config.ATR_PERIOD).average_true_range()
        df['macd_line_norm']  = macd.macd() / df['close'] * 100
        df['macd_signal_norm']= macd.macd_signal() / df['close'] * 100
        df['macd_hist_norm']  = macd.macd_diff() / atr.replace(0, np.nan)

        # ── 5. Volatility (4) ───────────────────────────────────────────
        bb = ta.volatility.BollingerBands(df['close'], window=config.BB_PERIOD, window_dev=config.BB_STD_DEV)
        df['bollinger_pctb']  = bb.bollinger_pband()
        df['bollinger_bw']    = bb.bollinger_wband()
        df['natr_14']         = atr / df['close'] * 100
        df['realized_vol_20'] = df['log_return'].rolling(20).std() * np.sqrt(252)

        # ── 6. Volume (4) ───────────────────────────────────────────────
        vol_ma  = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / vol_ma.replace(0, np.nan)
        obv = ta.volume.OnBalanceVolumeIndicator(df['close'], df['volume']).on_balance_volume()
        df['obv_slope'] = (obv - obv.shift(5)) / obv.shift(5).abs().replace(0, np.nan)
        df['mfi_14']    = ta.volume.MFIIndicator(df['high'], df['low'], df['close'], df['volume'], window=config.MFI_PERIOD).money_flow_index() / 100.0
        v_buy  = np.where(df['close'] > df['open'], df['volume'], 0)
        v_sell = np.where(df['close'] < df['open'], df['volume'], 0)
        df['ofi_proxy'] = (v_buy - v_sell) / (v_buy + v_sell + 1e-9)

        # ── 7. Trend (3) ───────────────────────────────────────────────
        adx_ind = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=config.ADX_PERIOD)
        df['adx_14']      = adx_ind.adx() / 100.0
        df['plus_di_norm']= adx_ind.adx_pos() / 100.0
        df['minus_di_norm']= adx_ind.adx_neg() / 100.0

        # ── 8. Structure (4) ───────────────────────────────────────────
        df['hurst_30'] = _rolling_hurst(df['log_return'].fillna(0), 30)
        df['hurst_60'] = _rolling_hurst(df['log_return'].fillna(0), 60)

        vol_ann_20  = df['realized_vol_20']
        vol_ann_252 = df['log_return'].rolling(252).std() * np.sqrt(252)
        vol_ratio_r = vol_ann_20 / vol_ann_252.replace(0, np.nan)
        df['vol_regime'] = np.select(
            [vol_ratio_r < 0.5,
             (vol_ratio_r >= 0.5) & (vol_ratio_r < 1.0),
             (vol_ratio_r >= 1.0) & (vol_ratio_r < 1.5),
             vol_ratio_r >= 1.5],
            [0.0, 0.5, 0.75, 1.0], default=0.5
        )

        up_days   = df['log_return'].rolling(20).apply(lambda x: (x > 0).sum(), raw=True)
        dn_days   = df['log_return'].rolling(20).apply(lambda x: (x < 0).sum(), raw=True)
        df['trend_strength_tsi'] = (up_days - dn_days) / 20.0

        # ── 9. Custom Momentum (3) ─────────────────────────────────────
        df['momentum_5']  = df['close'].pct_change(5)
        df['momentum_10'] = df['close'].pct_change(10)

        def rolling_minmax_norm(s, w=252):
            mn = s.rolling(w, min_periods=1).min()
            mx = s.rolling(w, min_periods=1).max()
            return (s - mn) / (mx - mn + 1e-8)

        df['price_momentum_composite'] = (
            0.40 * rolling_minmax_norm(df['momentum_5']) +
            0.35 * rolling_minmax_norm(df['momentum_10']) +
            0.25 * rolling_minmax_norm(df['close'].pct_change(20))
        )

        # ── 9.5 Advanced Spec Features (VWAP & Ichimoku) ────────────────
        tp = (df['high'] + df['low'] + df['close']) / 3
        vwap = (tp * df['volume']).rolling(20).sum() / df['volume'].rolling(20).sum()
        df['delta_vwap'] = (df['close'] - vwap) / vwap.replace(0, np.nan)

        tenkan = (df['high'].rolling(9).max() + df['low'].rolling(9).min()) / 2
        kijun = (df['high'].rolling(26).max() + df['low'].rolling(26).min()) / 2
        senkou_a = (tenkan + kijun) / 2
        senkou_b = (df['high'].rolling(52).max() + df['low'].rolling(52).min()) / 2
        
        df['ichimoku_tenkan_norm'] = (tenkan - df['close']) / df['close']
        df['ichimoku_kijun_norm']  = (kijun - df['close']) / df['close']
        df['ichimoku_senkou_a_norm'] = (senkou_a - df['close']) / df['close']
        df['ichimoku_senkou_b_norm'] = (senkou_b - df['close']) / df['close']

        # ── 10. Candlestick Patterns (2) ──────────────────────────────
        body      = (df['close'] - df['open']).abs()
        range_hl  = (df['high'] - df['low']).replace(0, np.nan)
        df['doji_flag'] = np.where(body / range_hl < 0.1, 1.0, 0.0)

        downtrend        = df['close'] < sma20
        hammer           = (df['lower_shadow'] * df['close'] > 2 * body) & (df['upper_shadow'] * df['close'] < 0.3 * body) & downtrend
        bullish_engulf   = (df['close'].shift(1) < df['open'].shift(1)) & (df['close'] > df['open']) & (df['open'] < df['close'].shift(1)) & (df['close'] > df['open'].shift(1))
        bearish_engulf   = (df['close'].shift(1) > df['open'].shift(1)) & (df['close'] < df['open']) & (df['open'] > df['close'].shift(1)) & (df['close'] < df['open'].shift(1))
        df['candle_pattern_score'] = 0.0
        df.loc[hammer | bullish_engulf, 'candle_pattern_score'] =  1.0
        df.loc[bearish_engulf,          'candle_pattern_score'] = -1.0

        # ── 11. Weekly TF (10) ─────────────────────────────────────────
        wf = _weekly_features(df)
        for col in wf.columns:
            df[col] = wf[col]

        # ── 12. Monthly TF (5) ─────────────────────────────────────────
        mf = _monthly_features(df)
        for col in mf.columns:
            df[col] = mf[col]

        # ── Keep passthrough columns + all features; clean up ──────────
        passthrough = [c for c in ['open','high','low','close','volume','adj_close','log_return','simple_return'] if c in df.columns]
        feature_cols = [c for c in MODEL_FEATURE_COLS if c in df.columns]
        keep = list(dict.fromkeys(passthrough + feature_cols))   # preserve order, dedup

        df = df[keep].copy()
        df = df.replace([np.inf, -np.inf], np.nan).bfill().ffill().fillna(0)
        return df


# ── Canonical 53-feature ordered list ─────────────────────────────────────

MODEL_FEATURE_COLS = [
    # 1. Price-based (6)
    'log_return', 'high_low_range', 'close_open_range', 'upper_shadow', 'lower_shadow', 'gap',
    # 2. Moving Averages (4)
    'price_to_sma20', 'price_to_sma50', 'sma20_to_sma50', 'ema_12_26_spread',
    # 3. Momentum (6)
    'rsi_14', 'rsi_7', 'stoch_k', 'stoch_d', 'williams_r', 'cci_20',
    # 4. MACD (3)
    'macd_line_norm', 'macd_signal_norm', 'macd_hist_norm',
    # 5. Volatility (4)
    'bollinger_pctb', 'bollinger_bw', 'natr_14', 'realized_vol_20',
    # 6. Volume (4)
    'volume_ratio', 'obv_slope', 'mfi_14', 'ofi_proxy',
    # 7. Trend (3)
    'adx_14', 'plus_di_norm', 'minus_di_norm',
    # 8. Structure (4)
    'hurst_30', 'hurst_60', 'vol_regime', 'trend_strength_tsi',
    # 9. Custom Momentum (3)
    'momentum_5', 'momentum_10', 'price_momentum_composite',
    # 9.5 Advanced
    'delta_vwap', 'ichimoku_tenkan_norm', 'ichimoku_kijun_norm', 
    'ichimoku_senkou_a_norm', 'ichimoku_senkou_b_norm',
    # 10. Candlestick (2)
    'candle_pattern_score', 'doji_flag',
    # 11. Weekly TF (10)
    'rsi_w', 'macd_hist_w', 'bollinger_pctb_w', 'adx_w', 'vol_ratio_w',
    'momentum_5w', 'trend_strength_w', 'volume_ratio_w', 'sma_cross_w', 'mfi_w',
    # 12. Monthly TF (5)
    'rsi_m', 'trend_strength_m', 'vol_regime_m', 'momentum_m', 'sma_cross_m',
]

NUM_FEATURES = len(MODEL_FEATURE_COLS)  # 53 raw → ~48 after pruning
