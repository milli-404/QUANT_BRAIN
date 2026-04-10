import pandas as pd, numpy as np

def generate_labels(df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """
    Returns DataFrame with columns: trend_label (0/1/2), risk_label (0/1/2)
    0=DOWN/LOW   1=SIDEWAYS/MEDIUM   2=UP/HIGH
    """
    labels = pd.DataFrame(index=df.index)

    # ── TREND LABEL — 5-day forward return (adaptive threshold) ─────────────
    future_ret  = df['Close'].shift(-5) / df['Close'] - 1
    vol_rolling = features['log_return'].rolling(60).std()
    threshold   = 0.5 * vol_rolling                          # adaptive per regime

    labels['trend_label'] = 1   # default: SIDEWAYS
    labels.loc[future_ret >  threshold, 'trend_label'] = 2  # UP
    labels.loc[future_ret < -threshold, 'trend_label'] = 0  # DOWN

    # ── RISK LABEL — 10-day maximum drawdown ─────────────────────────────────
    def max_dd_10(i, prices):
        window = prices.iloc[i+1:i+11].values
        if len(window) < 2: return 0.0
        peak = np.maximum.accumulate(window)
        return float(np.max((peak - window) / (peak + 1e-9)))

    prices = df['Close']
    dd_series = pd.Series([max_dd_10(i, prices) for i in range(len(prices))],
                           index=prices.index)

    labels['risk_label'] = 0    # default: LOW
    labels.loc[dd_series >= 0.02, 'risk_label'] = 1  # MEDIUM
    labels.loc[dd_series >= 0.05, 'risk_label'] = 2  # HIGH

    labels = labels.dropna()
    return labels
