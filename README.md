# QuantBrain AI Risk Intelligence System

> **Institutional-grade, AI-powered risk monitoring terminal for Indian & Global markets.**  
> Built with a hybrid CNN-LSTM-Attention neural architecture, Monte Carlo simulation engine, and real-time Dear PyGui dashboard.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    QuantBrain AI Risk System                     │
├──────────┬──────────────┬───────────────┬───────────────────────┤
│ Layer 1  │   Layer 2    │    Layer 3    │       Layer 4         │
│ Data     │   Processing │    Features   │ CNN-LSTM-Attention    │
│ Ingestion│   Pipeline   │    (59-dim)   │ Multi-Task Model      │
├──────────┴──────────────┴───────────────┴───────────────────────┤
│ Layer 5: Risk Engine │ Layer 6: Signals │ Layer 7: Simulation   │
│ 6-Component Master   │ AI + Technical   │ GBM, Student-t, HMM  │
│ Risk Score (0-100)   │ Signal Fusion    │ Monte Carlo (10K)     │
├──────────────────────┴─────────────────┴───────────────────────┤
│ Layer 8: Contagion Network │ Layer 9: Explainability (SHAP)    │
├────────────────────────────┴───────────────────────────────────┤
│ Layer 10: Gemini LLM Commentary │ Layer 11: Dear PyGui UI      │
└─────────────────────────────────┴─────────────────────────────┘
```

## Universe Coverage

| Sector | Instruments | Market |
|--------|------------|--------|
| Financial Services | HDFCBANK, ICICIBANK, SBIN, KOTAKBANK, AXISBANK, BAJFINANCE, CHOLAFIN | NSE India |
| Oil & Gas | RELIANCE, ONGC, IOC, BPCL, GAIL, PETRONET, IGL | NSE India |
| Information Tech | TCS, INFY, WIPRO, HCLTECH, TECHM, LTIM, PERSISTENT | NSE India |
| Automobile | TATAPOWER, M&M, MARUTI, BAJAJ-AUTO, HEROMOTOCO, EICHERMOT, TVSMOTOR | NSE India |
| Indian Indices | NIFTY 50, SENSEX, BANK NIFTY, NIFTY AUTO, NIFTY FMCG, NIFTY PHARMA | NSE/BSE |
| US & Global Macro | S&P 500, NASDAQ, DOW, DXY, 10Y Treasury, Gold, Brent Crude | US/Global |
| Asian Markets | SSE Composite, CSI 300, Nikkei 225, Hang Seng, STI, ASX 200, KOSPI | Asia-Pacific |

**Total: 48 instruments across 7 sectors**

---

## AI Model Architecture

### Hybrid CNN-LSTM-Attention (Multi-Task)

```
Input (60 timesteps x 59 features)
    │
    ├── Conv1D(64, k=3) → BatchNorm → Dropout(0.2)
    ├── Conv1D(128, k=5) → BatchNorm → MaxPool(2)
    │
    ├── LSTM(128, return_sequences) → Dropout(0.3)
    ├── LSTM(64, return_sequences) → Dropout(0.3)
    │
    ├── Temporal Attention Layer → Context Vector
    │
    ├── Dense(128) → BatchNorm → Dropout(0.4)
    ├── Dense(64)
    │
    ├── Output Head 1: Trend (3-class softmax: UP / SIDEWAYS / DOWN)
    └── Output Head 2: Risk  (3-class softmax: LOW / MEDIUM / HIGH)
```

**Multi-Task Loss**: `L = 0.6 × L_trend + 0.4 × L_risk`  
**Uncertainty**: Monte Carlo Dropout (5 forward passes during inference)  
**Optimizer**: Adam (lr=0.001, gradient clip=1.0)

### 59-Dimensional Feature Vector

| Category | Count | Examples |
|----------|-------|---------|
| Price-based | 6 | log_return, high_low_range, gap |
| Moving Averages | 4 | price_to_sma20, ema_12_26_spread |
| Momentum | 6 | RSI(14), Stochastic K/D, Williams %R, CCI(20) |
| MACD | 3 | macd_line_norm, macd_hist_norm |
| Volatility | 4 | Bollinger %B, NATR(14), realized_vol_20 |
| Volume | 4 | volume_ratio, OBV slope, MFI(14), OFI proxy |
| Trend | 3 | ADX(14), +DI, -DI |
| Structure | 4 | Hurst(30), Hurst(60), vol_regime, TSI |
| Custom Momentum | 3 | momentum_5, momentum_10, composite |
| Ichimoku + VWAP | 5 | delta_vwap, tenkan, kijun, senkou_a/b |
| Candlestick | 2 | candle_pattern_score, doji_flag |
| Weekly TF | 10 | RSI_w, MACD_w, ADX_w, MFI_w, ... |
| Monthly TF | 5 | RSI_m, trend_strength_m, vol_regime_m, ... |

---

## Risk Engine (6-Component Master Score)

The Master Risk Score (0–100) is computed as a weighted sum:

| Component | Weight | Source |
|-----------|--------|--------|
| Volatility | 20% | Realized vol ratio vs. 252-day baseline |
| Volume Anomaly | 15% | Z-score of volume; amplified if price declining |
| AI Risk | 25% | Model's P(HIGH_RISK) output |
| Technical Extremes | 15% | Count of extreme oscillator readings (RSI, Stoch, CCI, MFI, Williams, BB) |
| Momentum | 15% | Short vs. medium momentum deterioration + ADX strength |
| Correlation Stress | 10% | Cross-asset correlation deviation |

### Risk Levels

| Score | Level | Color |
|-------|-------|-------|
| 0–30 | LOW | Green |
| 30–50 | MODERATE | Light Green |
| 50–65 | ELEVATED | Amber |
| 65–80 | HIGH | Orange |
| 80–100 | EXTREME | Red |

---

## Digital Twin Simulation Engine

| Method | Use Case | Parameters |
|--------|----------|------------|
| **GBM Monte Carlo** | 30-day price projection | 10,000 paths, dt=1/252 |
| **Student-t Paths** | Fat-tail stress testing | nu=4 (stress), nu=3 (black swan) |
| **HMM Regime Detection** | Bull/Bear classification | 2-state Gaussian HMM on returns + realized vol |
| **Correlated Paths** | Multi-asset simulation | Cholesky decomposition of correlation matrix |
| **Scenario Engine** | Pre-defined stress tests | MARKET_CRASH, FLASH_CRASH, RATE_HIKE, BLACK_SWAN, BULL_RUN, SECTOR_CONTAGION, LIQUIDITY_CRISIS |

---

## Dashboard (Dear PyGui)

### Layout

```
┌──────────┬──────────────────────────┬──────────┐
│ Market   │ [Price] [Radar] [Timeline]│ Master   │
│ Watch    │ [Heatmap]                 │ Risk     │
│ (48      │                           │ Score    │
│ tickers) │ Charts auto-refresh       │ Signal   │
│          │ every 30 seconds          │ SHAP     │
│ ──────── │                           │ HMM      │
│ AI       │ System Logs               │ CVaR     │
│ Analyst  │                           │ Kelly    │
│ (Gemini) │                           │ Sharpe   │
└──────────┴──────────────────────────┴──────────┘
```

### Chart Tabs

| Tab | Visualization | Renderer |
|-----|--------------|----------|
| **Price Chart** | Line chart + SMA20/SMA50 overlays | DPG native plot |
| **Sector Risk Web** | Radar/spider chart of 7 sectors | Matplotlib → DPG texture |
| **Risk Timeline** | Rolling risk scores for sector peers | Matplotlib → DPG texture |
| **Portfolio Heatmap** | Color-coded grid of all 48 instruments | Matplotlib → DPG texture |

---

## Project Structure

```
QuantBrain_AI_Risk_System/
├── app_gui.py              # Main entry point — Dear PyGui dashboard
├── run_training.py         # Offline CNN-LSTM training pipeline
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── backend/                # Core engine modules
│   ├── config.py           # All hyperparameters, tickers, thresholds
│   ├── data_layer.py       # yfinance data fetcher
│   ├── processing_layer.py # Returns, stationarity, normalization, sliding window
│   ├── features_layer.py   # 59-feature vector generator
│   ├── model_layer.py      # CNN-LSTM-Attention model (QuantModel class)
│   ├── explainability_layer.py # SHAP DeepExplainer with attention fallback
│   ├── risk_layer.py       # 6-component Master Risk Score engine
│   ├── signals_layer.py    # AI + technical signal fusion with cooldown alerts
│   ├── simulation_layer.py # GBM, Student-t, HMM, correlated paths, scenarios
│   ├── network_layer.py    # Contagion network propagation & centrality
│   └── llm_layer.py        # Gemini 2.0 Flash API commentary
│
├── src/                    # Offline training modules
│   ├── data_downloader.py  # Bulk historical data download (10yr)
│   ├── feature_engine.py   # Training-specific feature pipeline
│   ├── label_generator.py  # Adaptive trend/risk label generation
│   ├── model_definition.py # CNN-LSTM architecture for training
│   ├── viz_engine.py       # 9 chart types for analysis
│   ├── charts_panel.py     # Chart registry
│   └── window_builder.py   # Window layout builder
│
├── data/raw/               # Cached historical CSV data
├── models/                 # Trained model weights (.h5)
└── logs/                   # Training and runtime logs
```

---

## Setup & Installation

### Prerequisites

- Python 3.10 or 3.11
- Windows 10/11
- Intel or AMD CPU (GPU acceleration optional)

### Step 1: Create Virtual Environment

```bash
cd C:\Users\harsh\Downloads\QuantBrain_AI_Risk_System
python -m venv risk_env
risk_env\Scripts\activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
pip install google-genai
```

### Step 3: Configure API Key (Optional)

Edit `backend/config.py` and set your Gemini API key:
```python
GEMINI_API_KEY = "your-api-key-here"
```

### Step 4: Train the Model (Optional)

```bash
python run_training.py
```

This downloads 10 years of historical data, generates features, and trains the CNN-LSTM model. Weights are saved to `models/cnn_lstm_weights.h5`.

### Step 5: Launch Dashboard

```bash
risk_env\Scripts\activate
python app_gui.py
```

---

## How It Works

### Data Flow (Every 30-Second Cycle)

```
For each of 48 tickers:
  1. Fetch 2Y daily OHLCV from Yahoo Finance
  2. Calculate log returns, handle missing data
  3. Generate 59-dimensional feature vector
  4. Feed last 60 bars into CNN-LSTM model
  5. Run 5 MC Dropout passes → mean predictions + uncertainty
  6. Compute 6-component Master Risk Score (0-100)
  7. Generate advisory signal (STRONG BUY → STRONG SELL)
  8. Calculate VaR, CVaR, Sharpe, Sortino, Kelly criterion
  9. Run HMM regime detection (BULL/BEAR)
  10. SHAP feature attribution (top 3 risk drivers)
  11. Update all UI panels and charts
  12. Fire alerts if thresholds breached (with 4-hour cooldown)
  13. Generate Gemini AI commentary for active ticker
```

### Signal Fusion Formula

```
Raw Signal = 0.30 × AI_signal
           + 0.15 × RSI_signal
           + 0.15 × MACD_signal
           + 0.10 × Bollinger_signal
           + 0.15 × Volume_signal
           + 0.15 × Momentum_signal

Adjusted = Raw × (1 - risk_score / 200)
```

| Adjusted Score | Signal |
|---------------|--------|
| > +0.30 | STRONG BUY |
| > +0.10 | BUY |
| > -0.10 | HOLD |
| > -0.30 | SELL |
| ≤ -0.30 | STRONG SELL |

---

## Alert System

| Priority | Triggers | Cooldown |
|----------|----------|----------|
| CRITICAL | Risk > 70, Rapid escalation (>15 pts), Systemic stress | 4 hours |
| WARNING | Volume spike (Z>3), Extreme RSI (<15 or >85), Volatility squeeze | 4 hours |
| INFO | Risk normalized (<30), Strong trend (ADX>30), MACD crossover | 4 hours |

---

## Key Technologies

| Component | Technology |
|-----------|-----------|
| AI Model | TensorFlow/Keras (CNN-LSTM-Attention) |
| Features | `ta` library (40+ technical indicators) |
| Data | yfinance (Yahoo Finance API) |
| Simulation | NumPy, SciPy, hmmlearn |
| Explainability | SHAP (DeepExplainer) |
| Visualization | Matplotlib (radar, heatmap, timeline) |
| UI Framework | Dear PyGui (GPU-accelerated desktop) |
| LLM | Google Gemini 2.0 Flash |
| Risk Math | Custom VaR/CVaR, Kelly criterion, EWMA |

---

## Configuration

All hyperparameters are centralized in `backend/config.py`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| LOOKBACK_WINDOW | 60 | Input sequence length (trading days) |
| MC_DROPOUT_PASSES | 5 (live) / 100 (full) | Monte Carlo uncertainty passes |
| MONTE_CARLO_N | 10,000 | Simulation paths |
| SIM_HORIZON_DAYS | 30 | Projection horizon |
| ALERT_COOLDOWN_HOURS | 4 | Minimum time between duplicate alerts |
| KELLY_FRACTION | 0.25 | Fractional Kelly for position sizing |
| VAR_CONFIDENCE | 0.95 | Value-at-Risk confidence level |

---

## Known Limitations

- Model uses **random weights** until `run_training.py` completes successfully
- Some index tickers (e.g., `^CNXAUTO`) may fail to download on certain days
- Gemini API has rate limits (429 errors when quota exceeded)
- HMM convergence warnings are informational, not errors
- CPU-only inference (~2-3 seconds per ticker per cycle)

---

## License

This project is for **educational and research purposes only**. Not financial advice. Do not use for live trading without extensive backtesting and risk management.

---

*Built with QuantBrain AI Risk Intelligence Engine v2.0*
