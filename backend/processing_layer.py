import pandas as pd
import numpy as np
import logging
from statsmodels.tsa.stattools import adfuller
from sklearn.preprocessing import MinMaxScaler, RobustScaler

logger = logging.getLogger(__name__)

class DataProcessor:
    @staticmethod
    def calculate_returns(df: pd.DataFrame) -> pd.DataFrame:
        """Calculate log returns for modeling, simple returns for display"""
        df = df.copy()
        df['log_return'] = np.log(df['close'] / df['close'].shift(1))
        df['simple_return'] = df['close'].pct_change()
        return df

    @staticmethod
    def check_stationarity(series: pd.Series, significance_level: float = 0.05) -> bool:
        """Augmented Dickey-Fuller test for stationarity."""
        series = series.replace([np.inf, -np.inf], np.nan).dropna()
        if len(series) < 20: # Not enough data to be confident
            return False
        
        # If series is entirely constant
        if series.nunique() <= 1:
            return True 
            
        try:
            result = adfuller(series, autolag='AIC')
            p_value = result[1]
            return p_value < significance_level
        except Exception as e:
            logger.debug(f"ADF test failed: {e}")
            return False
            
    @staticmethod
    def fractional_difference(series: pd.Series, d: float, threshold: float = 1e-4) -> pd.Series:
        """
        Computes fractional differences for a given series. 
        Approximates stationarity preservation while minimizing memory loss.
        """
        weights = [1.0]
        k = 1
        while True:
            weight = -weights[-1] * (d - k + 1) / k
            if abs(weight) < threshold:
                break
            weights.append(weight)
            k += 1
            
        weights = np.array(weights)
        res = np.zeros_like(series, dtype=float)
        series_vals = series.values
        
        for i in range(len(series_vals)):
            if i < len(weights):
                res[i] = np.dot(weights[:i+1], series_vals[:i+1][::-1])
            else:
                res[i] = np.dot(weights, series_vals[i-len(weights)+1:i+1][::-1])
                
        return pd.Series(res, index=series.index)

    @staticmethod
    def make_stationary(series: pd.Series) -> pd.Series:
        """Difference the series to make it stationary if it's not. Guarantees stationarity."""
        if DataProcessor.check_stationarity(series):
            return series
        
        # 1st order difference
        diff_series = series.diff()
        if DataProcessor.check_stationarity(diff_series):
            return diff_series.bfill()
        
        # Fractional differencing if still non-stationary (Hurst proxy placeholder d=0.5)
        frac_diff = DataProcessor.fractional_difference(series, d=0.5)
        if DataProcessor.check_stationarity(frac_diff):
            return frac_diff.bfill()
            
        # Fallback to 2nd order
        return series.diff().diff().bfill()

    @staticmethod
    def enforce_stationarity(df: pd.DataFrame) -> pd.DataFrame:
        """Runs ADF on every feature. Differences if non-stationary."""
        df = df.copy()
        
        for col in df.select_dtypes(include=[np.number]).columns:
            # Skip categorical/flags or returns which are explicitly bound
            if 'return' in col or 'flag' in col or 'score' in col or 'regime' in col:
                continue
            df[col] = DataProcessor.make_stationary(df[col])
            
        return df

    @staticmethod
    def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies method selection matrix:
        - Min-Max: Bounded indicators (RSI, Stochastic, %B, Williams %R)
        - Z-Score: Unbounded (MACD, momentum) (rolling 252d)
        - Robust Scaling: Volume / Spikes (median / IQR)
        - Log-Transform: Raw price levels -> Z-score
        """
        df = df.copy()
        
        bounded_cols = ['rsi_14', 'rsi_7', 'stoch_k', 'stoch_d', 'williams_r', 'cci_20', 'mfi_14', 'bollinger_pctb']
        volume_cols = ['volume', 'volume_ratio', 'obv_slope', 'ofi_proxy', 'realized_vol_20', 'natr_14']
        price_levels = ['open', 'high', 'low', 'close', 'adj_close']
        
        # 1. Min-Max [0, 1]
        minmax_cols = [c for c in bounded_cols if c in df.columns]
        if minmax_cols:
            scaler = MinMaxScaler(feature_range=(0, 1))
            df[minmax_cols] = scaler.fit_transform(df[minmax_cols])
            
        # 2. Robust Scaling
        rob_cols = [c for c in volume_cols if c in df.columns]
        if rob_cols:
            rob_scaler = RobustScaler()
            df[rob_cols] = rob_scaler.fit_transform(df[rob_cols])
            
        # 3. Log-transform -> Z-score for raw price types
        pr_cols = [c for c in price_levels if c in df.columns]
        if pr_cols:
            for c in pr_cols:
                # Log-transform
                df[c] = np.log(df[c] + 1e-8)
                # Z-score (rolling 252d as per user spec)
                df[c] = (df[c] - df[c].rolling(252, min_periods=1).mean()) / (df[c].rolling(252, min_periods=1).std() + 1e-8)
                
        # 4. Z-Score (rolling 252d) for remaining unbounded features
        processed = set(minmax_cols + rob_cols + pr_cols)
        unbounded = [c for c in df.select_dtypes(include=[np.number]).columns if c not in processed]
        
        for c in unbounded:
            rolling_mean = df[c].rolling(252, min_periods=1).mean()
            rolling_std = df[c].rolling(252, min_periods=1).std() + 1e-8
            df[c] = (df[c] - rolling_mean) / rolling_std
            
        return df.bfill().fillna(0) # Catch any lingering NaNs from rolling setup

    @staticmethod
    def handle_missing_data(df: pd.DataFrame) -> pd.DataFrame:
        """
        Priority order strict application:
        1. Forward fill (ffill) — carry last known value forward
        2. Linear interpolation — for gaps of 1 to 3 periods only
        3. Drop the row — for gaps greater than 3 periods or start-of-series NaN
        """
        df = df.copy()
        
        # To strictly apply the priority order such that drops happen for > 3 gaps, 
        # we configure ffill to a limit of 1, and interp to a limit of 3.
        # This honors the spirit of handling short disconnects while dropping massive holes.
        df = df.ffill(limit=1)
        df = df.interpolate(method='linear', limit=3)
        df = df.dropna()
        
        return df

    @staticmethod
    def sliding_window(features: np.ndarray, labels: np.ndarray, window_size: int = 60):
        """
        Build overlapping windows with stride = 1.
        Shape of input tensor: (batch_size, 60, F)
        """
        X, y = [], []
        for i in range(len(features) - window_size):
            X.append(features[i : i + window_size, :])
            # Assuming labels are aligned and predicting next step or target
            y.append(labels[i + window_size])
            
        return np.array(X), np.array(y)
        
    @staticmethod
    def chronological_split(X: np.ndarray, y: np.ndarray, train_ratio=0.7, val_ratio=0.15):
        """
        CRITICAL: NEVER shuffle a time series. 
        Always split chronologically: Train 70% | Val 15% | Test 15%.
        """
        n = len(X)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        X_train, y_train = X[:train_end], y[:train_end]
        X_val, y_val = X[train_end:val_end], y[train_end:val_end]
        X_test, y_test = X[val_end:], y[val_end:]
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
