# config.py
# Output classes
num_trend_classes = 3
num_risk_classes = 3

# LLM Integration
GEMINI_API_KEY = "AIzaSyC_tCScLo4AaaL-nkxLPIPDgUyvKBgxkdM"


# Shared constants and configurations as defined in CLAUDE.md

# ── Data ──────────────────────────────────────────
LOOKBACK_WINDOW = 60
PREDICTION_HORIZON = 5
RISK_HORIZON = 10
TRADING_DAYS_YEAR = 252

# ── Indicators ────────────────────────────────────
RSI_PERIOD = 14
RSI_SHORT_PERIOD = 7
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
BB_PERIOD = 20
BB_STD_DEV = 2
ATR_PERIOD = 14
ADX_PERIOD = 14
STOCH_PERIOD = 14
CCI_PERIOD = 20
MFI_PERIOD = 14
CORR_WINDOW = 60

# ── Model Architecture ────────────────────────────
CNN_FILTERS_1 = 64
CNN_FILTERS_2 = 128
CNN_KERNEL = 3
LSTM_UNITS_1 = 128
LSTM_UNITS_2 = 64
DENSE_UNITS_1 = 128
DENSE_UNITS_2 = 64
DROPOUT_CNN = 0.2
DROPOUT_LSTM = 0.3
DROPOUT_DENSE = 0.4
MC_DROPOUT_PASSES = 100
UNCERTAINTY_THRESHOLD = 0.15

# ── Training ──────────────────────────────────────
LEARNING_RATE = 0.001
LR_DECAY_FACTOR = 0.5
LR_DECAY_PATIENCE = 5
LR_MIN = 1e-6
EARLY_STOP_PATIENCE = 10
BATCH_SIZE = 32
MAX_EPOCHS = 100
GRADIENT_CLIP_NORM = 1.0
LAMBDA_TREND = 0.60
LAMBDA_RISK = 0.40

# ── Risk Engine ───────────────────────────────────
W_VOLATILITY = 0.20
W_VOLUME = 0.15
W_AI = 0.25
W_TECHNICAL = 0.15
W_MOMENTUM = 0.15
W_CORRELATION = 0.10
EWMA_LAMBDA = 0.94
VAR_CONFIDENCE = 0.95
KELLY_FRACTION = 0.25
KELLY_MAX_POSITION = 0.20

# ── Simulation ────────────────────────────────────
MONTE_CARLO_N = 10_000
SIM_HORIZON_DAYS = 30
GBM_DT = 1 / 252
STUDENT_T_NU_STRESS = 4
STUDENT_T_NU_BLACK_SWAN = 3
HMM_STATES = 2
BEAR_RISK_MULTIPLIER = 1.4

# ── Network ───────────────────────────────────────
CORR_THRESHOLD = 0.50
PROPAGATION_DECAY = 0.60
PROPAGATION_OWN_WEIGHT = 0.70
PROPAGATION_PEER_WEIGHT = 0.30
BEAR_PROPAGATION_OWN = 0.60
BEAR_PROPAGATION_PEER = 0.40
MAX_PROPAGATION_ITER = 5
CONVERGENCE_THRESHOLD = 2.0
SYSTEMIC_DANGER_THRESHOLD = 60

# ── Signals ───────────────────────────────────────
STRONG_BUY_THRESHOLD = +0.30
BUY_THRESHOLD = +0.10
SELL_THRESHOLD = -0.10
STRONG_SELL_THRESHOLD = -0.30
ALERT_COOLDOWN_HOURS = 4
RISK_ESCALATION_TRIGGER = 15

# ── Thresholds ────────────────────────────────────
RSI_OVERBOUGHT = 75
RSI_OVERSOLD = 25
RSI_EXTREME_HIGH = 85
RSI_EXTREME_LOW = 15
STOCH_OVERBOUGHT = 85
STOCH_OVERSOLD = 15
CCI_OVERBOUGHT = 150
CCI_OVERSOLD = -150
MFI_OVERBOUGHT = 85
MFI_OVERSOLD = 15
WILLIAMS_OVERBOUGHT = -10
WILLIAMS_OVERSOLD = -90
VOLUME_SPIKE_Z = 2.0
BB_SQUEEZE_BANDWIDTH = 0.02
ADX_TREND_THRESHOLD = 25
ADX_STRONG_THRESHOLD = 30
CORRELATION_STRESS = 0.85

# ── Indian Domestic Sectors & Global Macro Universe ───────────────────────────
SECTORS = {
    "FINANCIAL_SERVICES": [
        "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS", "AXISBANK.NS",
        "BAJFINANCE.NS", "CHOLAFIN.NS",
    ],
    "OIL_GAS_FUELS": [
        "RELIANCE.NS", "ONGC.NS", "IOC.NS", "BPCL.NS", "GAIL.NS",
        "PETRONET.NS", "IGL.NS",
    ],
    "IT": [
        "TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS",
        "LTIM.NS", "PERSISTENT.NS",
    ],
    "AUTO": [
        "TATAPOWER.NS", "M&M.NS", "MARUTI.NS", "BAJAJ-AUTO.NS",
        "HEROMOTOCO.NS", "EICHERMOT.NS", "TVSMOTOR.NS",
    ],
    "INDIAN_INDICES": [
        "^NSEI", "^BSESN", "^NSEBANK", "^CNXAUTO", "^CNXFMCG", "^CNXPHARMA",
    ],
    "US_MARKETS": [
        "^GSPC", "^IXIC", "^DJI", "DX-Y.NYB", "^TNX", "GC=F", "BZ=F",
    ],
    "ASIAN_MARKETS": [
        "000001.SS", "000300.SS", "^N225", "^HSI", "^STI", "^AXJO", "^KS11",
    ],
}

# ── Flat ticker list ordered for engine processing ─────────────────────────
ALL_TICKERS = []
for sec, tickers in SECTORS.items():
    ALL_TICKERS.extend(tickers)

# Total instruments in the universe
TOTAL_INSTRUMENTS = len(ALL_TICKERS)

