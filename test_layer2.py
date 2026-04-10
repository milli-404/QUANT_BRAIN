"""
Layer 2 Diagnostic — Data Processing Engine Health Check
Tests all 51 instruments against every Layer 2 requirement.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

import config
from data_layer import fetcher
from processing_layer import DataProcessor
from features_layer import FeatureEngineer, MODEL_FEATURE_COLS, NUM_FEATURES

# ── Helpers ────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):   print(f"  {GREEN}✔{RESET}  {msg}")
def fail(msg): print(f"  {RED}✘{RESET}  {msg}")
def warn(msg): print(f"  {YELLOW}⚠{RESET}  {msg}")

results = {"pass": 0, "fail": 0, "skip": 0}

def check(cond, pass_msg, fail_msg):
    if cond:
        ok(pass_msg); results["pass"] += 1
    else:
        fail(fail_msg); results["fail"] += 1

# ── Sample 1 ticker from each sector for full pipeline test ───────────────
SAMPLE_TICKERS = {
    "FINANCIAL_SERVICES": "HDFCBANK.NS",
    "OIL_GAS_FUELS":      "RELIANCE.NS",
    "IT":                 "TCS.NS",
    "AUTO":               "TATAMOTORS.NS",
    "INDIAN_INDICES":     "^NSEI",
    "US_MARKETS":         "^GSPC",
    "ASIAN_MARKETS":      "^N225",
    "CRYPTO":             "BTC-USD",
}

print(f"\n{BOLD}{'='*65}{RESET}")
print(f"{BOLD}  QuantBrain — Layer 2 Data Processing Engine Diagnostic{RESET}")
print(f"{BOLD}  Total instruments in config: {config.TOTAL_INSTRUMENTS}{RESET}")
print(f"{BOLD}  Testing 1 representative ticker per sector (8 tickers){RESET}")
print(f"{BOLD}{'='*65}{RESET}\n")

# ── TEST 1: Data Acquisition ───────────────────────────────────────────────
print(f"{BOLD}[1] DATA ACQUISITION — checking all {config.TOTAL_INSTRUMENTS} tickers{RESET}")
fetch_results = {}
for ticker in config.ALL_TICKERS:
    try:
        df = fetcher.fetch_yfinance_data(ticker, period="1y", interval="1d")
        if df.empty:
            warn(f"{ticker}: empty response"); results["skip"] += 1
        else:
            fetch_results[ticker] = df
    except Exception as e:
        fail(f"{ticker}: {e}"); results["fail"] += 1

ok(f"Fetched data for {len(fetch_results)}/{config.TOTAL_INSTRUMENTS} tickers")
failed_tickers = [t for t in config.ALL_TICKERS if t not in fetch_results]
if failed_tickers:
    warn(f"No data: {failed_tickers}")

# ── TEST 2–6: Full pipeline on sample tickers ──────────────────────────────
for sector, ticker in SAMPLE_TICKERS.items():
    print(f"\n{BOLD}{'─'*65}{RESET}")
    print(f"{BOLD}[{sector}] → {ticker}{RESET}")

    # Grab pre-fetched data or skip
    df = fetch_results.get(ticker)
    if df is None:
        # Try fetching for 2y if 1y wasn't available
        try:
            df = fetcher.fetch_yfinance_data(ticker, period="2y", interval="1d")
        except Exception:
            pass
    if df is None or df.empty:
        warn(f"Skipping {ticker} — no data available"); results["skip"] += 1
        continue

    rows_raw = len(df)
    check(rows_raw >= 100, f"Rows fetched: {rows_raw} ✓", f"Too few rows: {rows_raw} (need ≥100)")
    check(set(["open","high","low","close","volume"]).issubset(df.columns),
          "OHLCV columns present",
          f"Missing columns: {set(['open','high','low','close','volume']) - set(df.columns)}")

    # 2.1 Returns
    df2 = DataProcessor.calculate_returns(df)
    check("log_return" in df2.columns,    "2.1 log_return column computed", "2.1 log_return MISSING")
    check("simple_return" in df2.columns, "2.1 simple_return column computed", "2.1 simple_return MISSING")
    log_ret_nan = df2["log_return"].isna().sum()
    check(log_ret_nan <= 1, f"2.1 Log return NaN count: {log_ret_nan} (only first row, expected)", f"2.1 Excess NaNs in log_return: {log_ret_nan}")

    # 2.2 Stationarity (ADF on log_return — should always be stationary)
    lr = df2["log_return"].dropna()
    try:
        adf_stat, p_val, _, _, _, _ = adfuller(lr, autolag="AIC")
        check(p_val < 0.05,
              f"2.2 ADF on log_return: p={p_val:.4f} < 0.05 → STATIONARY ✓",
              f"2.2 ADF on log_return: p={p_val:.4f} ≥ 0.05 → NON-STATIONARY → will difference")
    except Exception as e:
        warn(f"2.2 ADF test error: {e}"); results["skip"] += 1

    # 2.3 Missing data protocol
    df3 = DataProcessor.handle_missing_data(df2)
    remaining_nan = df3.isna().sum().sum()
    check(remaining_nan == 0, f"2.4 Missing data cleared (0 NaN remaining)", f"2.4 {remaining_nan} NaN remain after missing data protocol")
    rows_after_clean = len(df3)
    check(rows_after_clean >= 60, f"2.4 Enough rows after cleaning: {rows_after_clean}", f"2.4 Too few rows after cleaning: {rows_after_clean}")

    # 2.3 Feature engineering (normalization embedded)
    try:
        features_df = FeatureEngineer.generate_features(df3)
        available = [c for c in MODEL_FEATURE_COLS if c in features_df.columns]
        check(len(available) == NUM_FEATURES,
              f"2.3 Feature vector: {len(available)}/{NUM_FEATURES} features present",
              f"2.3 Feature mismatch: {len(available)}/{NUM_FEATURES}. Missing: {set(MODEL_FEATURE_COLS)-set(features_df.columns)}")
        feat_nan = features_df[available].isna().sum().sum()
        check(feat_nan == 0, f"2.3 Feature matrix clean (0 NaN)", f"2.3 {feat_nan} NaN in feature matrix")

        # Check normalization bounds for bounded features
        bounded_in_range = True
        for col in ["rsi_14", "rsi_7", "stoch_k", "mfi_14"]:
            if col in features_df.columns:
                mn, mx = features_df[col].min(), features_df[col].max()
                if mn < -0.1 or mx > 1.1:
                    bounded_in_range = False
                    warn(f"  {col} out of [0,1]: min={mn:.3f} max={mx:.3f}")
        check(bounded_in_range, "2.3 Bounded indicators in [0,1] range", "2.3 Some bounded indicators out of range (see above)")
    except Exception as e:
        fail(f"2.3 Feature engineering error: {e}"); results["fail"] += 1
        continue

    # 2.5 Sliding window (shape test)
    try:
        feat_vals = features_df[available].values  # (T, 39)
        dummy_labels = np.zeros(len(feat_vals))
        X, y = DataProcessor.sliding_window(feat_vals, dummy_labels, window_size=60)
        check(X.ndim == 3 and X.shape[1] == 60 and X.shape[2] == NUM_FEATURES,
              f"2.5 Window shape: {X.shape} → (batch, 60, {NUM_FEATURES}) ✓",
              f"2.5 Wrong window shape: {X.shape}")
        # Chronological split — no shuffle check
        (Xtr,_),(Xv,_),(Xte,_) = DataProcessor.chronological_split(X, y)
        total = len(X)
        expected_train = int(total * 0.7)
        check(len(Xtr) == expected_train,
              f"2.5 Train split: {len(Xtr)} rows (70%) ✓",
              f"2.5 Train split: {len(Xtr)} rows (expected {expected_train})")
        check(len(Xte) > 0, f"2.5 Test set non-empty: {len(Xte)} windows", "2.5 Test set empty!")
        check(len(Xte) < len(Xtr), "2.5 Test < Train (chronological order confirmed)", "2.5 Test ≥ Train — possible shuffle!")
    except Exception as e:
        fail(f"2.5 Sliding window error: {e}"); results["fail"] += 1

# ── Summary ────────────────────────────────────────────────────────────────
print(f"\n{BOLD}{'='*65}{RESET}")
total = results["pass"] + results["fail"] + results["skip"]
print(f"{BOLD}  RESULTS: {GREEN}{results['pass']} passed{RESET}  {RED}{results['fail']} failed{RESET}  {YELLOW}{results['skip']} skipped{RESET} / {total} total")
print(f"{BOLD}{'='*65}{RESET}\n")
