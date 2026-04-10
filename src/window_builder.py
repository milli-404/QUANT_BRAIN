import numpy as np, pandas as pd

LOOKBACK = 60     # 60 trading days

def build_windows(features: pd.DataFrame, labels: pd.DataFrame):
    """
    Returns X: (N, 60, 48) float32   y_trend: (N,)   y_risk: (N,)
    CRITICAL: chronological order preserved, no shuffle
    """
    aligned = features.join(labels, how='inner').dropna()
    feat_cols = [c for c in aligned.columns if c not in ['trend_label','risk_label']]
    feat_arr  = aligned[feat_cols].values.astype(np.float32)
    trend_arr = aligned['trend_label'].values.astype(np.int32)
    risk_arr  = aligned['risk_label'].values.astype(np.int32)

    X, y_trend, y_risk = [], [], []
    for i in range(LOOKBACK, len(feat_arr)):
        X.append(feat_arr[i-LOOKBACK:i, :])
        y_trend.append(trend_arr[i])
        y_risk.append(risk_arr[i])

    return np.array(X), np.array(y_trend), np.array(y_risk)
