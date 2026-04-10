import pandas as pd, numpy as np
import ta                      # pip install ta  (NOT ta-lib)

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input:  raw OHLCV DataFrame (Date index, Open/High/Low/Close/Volume cols)
    Output: DataFrame with 48 normalized feature columns
    """
    # ── FIX: Flatten yfinance MultiIndex for single tickers ─────────────────
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    # Ensure there are no duplicate columns and force to copy
    df = df.loc[:, ~df.columns.duplicated()].copy()
    
    # Double check that core columns are 1D Series, not DataFrames
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if isinstance(df[col], pd.DataFrame):
            df[col] = df[col].iloc[:, 0]
            
    f = pd.DataFrame(index=df.index)

    # ── PRICE FEATURES (6) ────────────────────────────────────────────────────
    f['log_return']       = np.log(df['Close'] / df['Close'].shift(1))
    f['high_low_range']   = (df['High'] - df['Low']) / df['Close']
    f['close_open_range'] = (df['Close'] - df['Open']) / df['Open']
    f['upper_shadow']     = (df['High'] - df[['Open','Close']].max(axis=1)) / df['Close']
    f['lower_shadow']     = (df[['Open','Close']].min(axis=1) - df['Low']) / df['Close']
    f['gap']              = (df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1)

    # ── MOVING AVERAGES (4) ──────────────────────────────────────────────────
    sma20 = df['Close'].rolling(20).mean()
    sma50 = df['Close'].rolling(50).mean()
    f['price_to_sma20']   = df['Close'] / sma20 - 1
    f['price_to_sma50']   = df['Close'] / sma50 - 1
    f['sma20_to_sma50']   = sma20 / sma50 - 1
    ema12 = df['Close'].ewm(span=12).mean()
    ema26 = df['Close'].ewm(span=26).mean()
    f['ema_spread']       = (ema12 - ema26) / df['Close']

    # ── MOMENTUM (5) ─────────────────────────────────────────────────────────
    f['rsi_14']   = ta.momentum.RSIIndicator(df['Close'], 14).rsi() / 100
    f['rsi_7']    = ta.momentum.RSIIndicator(df['Close'], 7).rsi() / 100
    stoch = ta.momentum.StochasticOscillator(df['High'],df['Low'],df['Close'])
    f['stoch_k']  = stoch.stoch() / 100
    f['stoch_d']  = stoch.stoch_signal() / 100
    f['williams_r']= (ta.momentum.WilliamsRIndicator(df['High'],df['Low'],df['Close']).williams_r() + 100) / 100

    # ── MACD (3) ─────────────────────────────────────────────────────────────
    macd = ta.trend.MACD(df['Close'])
    atr  = ta.volatility.AverageTrueRange(df['High'],df['Low'],df['Close'],14).average_true_range()
    f['macd_line']   = macd.macd() / df['Close'] * 100
    f['macd_signal'] = macd.macd_signal() / df['Close'] * 100
    f['macd_hist']   = macd.macd_diff() / atr.replace(0,1)

    # ── VOLATILITY (4) ───────────────────────────────────────────────────────
    bb = ta.volatility.BollingerBands(df['Close'], 20, 2)
    f['bb_pctb']    = bb.bollinger_pband()
    f['bb_bw']      = bb.bollinger_wband()
    f['natr_14']    = atr / df['Close'] * 100
    f['realized_vol']= f['log_return'].rolling(20).std() * np.sqrt(252)

    # ── VOLUME (4) ───────────────────────────────────────────────────────────
    vol_sma = df['Volume'].rolling(20).mean()
    f['volume_ratio'] = df['Volume'] / vol_sma.replace(0,1)
    obv = ta.volume.OnBalanceVolumeIndicator(df['Close'],df['Volume']).on_balance_volume()
    f['obv_slope']   = (obv - obv.shift(5)) / obv.shift(5).abs().replace(0,1)
    f['mfi_14']      = ta.volume.MFIIndicator(df['High'],df['Low'],df['Close'],df['Volume'],14).money_flow_index() / 100
    f['ofi_proxy']   = np.where(df['Close']>df['Open'],1,-1) * f['volume_ratio']

    # ── TREND (3) ────────────────────────────────────────────────────────────
    adx = ta.trend.ADXIndicator(df['High'],df['Low'],df['Close'],14)
    f['adx_14']     = adx.adx() / 100
    f['plus_di']    = adx.adx_pos() / 100
    f['minus_di']   = adx.adx_neg() / 100

    # ── STRUCTURE (4) ────────────────────────────────────────────────────────
    f['hurst_30']   = f['log_return'].rolling(30).apply(_hurst, raw=True)
    f['hurst_60']   = f['log_return'].rolling(60).apply(_hurst, raw=True)
    vol_20  = f['log_return'].rolling(20).std() * np.sqrt(252)
    vol_252 = f['log_return'].rolling(252).std() * np.sqrt(252)
    ratio   = vol_20 / vol_252.replace(0,1)
    f['vol_regime'] = pd.cut(ratio,[0,.5,1,1.5,999],labels=[0,.5,.75,1]).astype(float)
    up = (f['log_return']>0).rolling(20).sum()
    f['tsi']        = (up*2 - 20) / 20

    # ── CUSTOM MOMENTUM (3) ──────────────────────────────────────────────────
    f['momentum_5']  = (df['Close'] - df['Close'].shift(5))  / df['Close'].shift(5)
    f['momentum_10'] = (df['Close'] - df['Close'].shift(10)) / df['Close'].shift(10)
    r = f['log_return']
    f['pmc'] = (.4*_norm(r,5) + .35*_norm(r,10) + .25*_norm(r,20)).fillna(0)

    # ── CANDLESTICK (2) ──────────────────────────────────────────────────────
    body  = (df['Close']-df['Open']).abs() / (df['High']-df['Low']+1e-9)
    f['doji_flag']       = (body < 0.1).astype(float)
    f['candle_score']    = np.clip(f['close_open_range'] * 5, -1, 1)

    # Note: df.fillna(method='ffill') is deprecated, using ffill() natively
    f = f.replace([np.inf,-np.inf], np.nan)
    f = f.ffill().fillna(0)
    return f

def _hurst(ts):
    ts = ts[~np.isnan(ts)]
    if len(ts) < 10: return 0.5
    lags = range(2, min(20, len(ts)//2))
    tau  = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
    reg  = np.polyfit(np.log(list(lags)), np.log(tau), 1)
    return reg[0]

def _norm(s, window):
    roll = s.rolling(window)
    return (s - roll.min()) / (roll.max() - roll.min() + 1e-9)
