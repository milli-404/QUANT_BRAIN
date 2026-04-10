import os
# Must occur before dearpygui & tensorflow imports
os.environ["MESA_GL_VERSION_OVERRIDE"] = "4.5"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import threading
import time
import datetime
import warnings
import numpy as np
import tensorflow as tf
import dearpygui.dearpygui as dpg
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import io
import pandas as pd

# Force CPU context for Intel Iris Xe compatibility
tf.config.set_visible_devices([], 'GPU')

import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))

import config
from data_layer import fetcher
from processing_layer import DataProcessor
from features_layer import FeatureEngineer, MODEL_FEATURE_COLS, NUM_FEATURES
from model_layer import QuantModel
from explainability_layer import Explainer
from risk_layer import RiskEngine
from signals_layer import SignalGenerator
from simulation_layer import SimulationEngine
import llm_layer

# =============================================================================
# AI ENGINE INITIALIZATION
# =============================================================================
print(f"[INIT] QuantBrain AI Risk Intelligence")
print(f"[INIT] Feature vector: {NUM_FEATURES} dimensions")
print(f"[INIT] Universe: {config.TOTAL_INSTRUMENTS} instruments across {len(config.SECTORS)} sectors")

quant_model = None
explainer = None
try:
    quant_model = QuantModel(seq_len=60)
    dummy_background = np.random.randn(10, 60, NUM_FEATURES)
    explainer = Explainer(quant_model.model, dummy_background)
    print("[INIT] Model and Explainer ready.")
except Exception as e:
    print(f"[INIT] Model init error: {e}")

TICKERS = config.ALL_TICKERS
risk_history = {t: [] for t in TICKERS}
sector_risk_cache = {s: 0.0 for s in config.SECTORS}

active_ticker = {"value": TICKERS[0]}
ticker_cache = {}

# Track DPG item IDs for dynamic chart updates (avoid alias bugs)
_chart_item_ids = {
    "primary_line": None,
    "sma20_line": None,
    "sma50_line": None,
    "rsi_line": None,
    "rsi_7_line": None,
    "macd_line": None,
    "macd_sig_line": None,
    "vol_bars": None,
}

# Matplotlib texture dimensions
TIMELINE_W, TIMELINE_H = 560, 400
HEATMAP_W, HEATMAP_H = 560, 400

# =============================================================================
# HELPERS
# =============================================================================
def safe_color(score):
    if score < 30:    return (0, 230, 118)
    elif score < 50:  return (102, 187, 106)
    elif score < 65:  return (255, 183, 77)
    elif score < 80:  return (255, 112, 67)
    else:             return (244, 67, 54)

def risk_label(score):
    if score < 30:   return "LOW"
    elif score < 50: return "MODERATE"
    elif score < 65: return "ELEVATED"
    elif score < 80: return "HIGH"
    else:            return "EXTREME"

def format_price(ticker, price):
    if ".NS" in ticker:
        return f"Rs.{price:,.2f}"
    elif ticker.startswith("^") or "000" in ticker or "=" in ticker:
        return f"{price:,.2f}"
    else:
        return f"${price:,.2f}"

def log_msg(msg):
    try:
        current = dpg.get_value("sys_log")
        lines = current.split('\n')
        if len(lines) > 30:
            lines = lines[:30]
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        dpg.set_value("sys_log", f"[{ts}] {msg}\n" + "\n".join(lines))
    except Exception:
        pass

def safe_tag(ticker):
    return ticker.replace(".", "_").replace("-", "_").replace("&", "n").replace("^", "idx_").replace("=", "eq")

# =============================================================================
# MATPLOTLIB RADAR CHART → DPG TEXTURE
# =============================================================================
RADAR_TEX_TAG = "radar_texture"
RADAR_TEX_ID = None
RADAR_W, RADAR_H = 560, 400

def _render_radar_chart():
    """Render a sector radar/web chart using matplotlib, return as flat RGBA float list."""
    sectors = list(config.SECTORS.keys())
    labels = [SECTOR_LABELS.get(s, s) for s in sectors]
    values = [sector_risk_cache.get(s, 0.0) for s in sectors]
    colors_rgb = [tuple(c/255 for c in SECTOR_COLORS.get(s, (150,150,150))) for s in sectors]

    N = len(sectors)
    if N < 3:
        return None

    # Close the polygon
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    values_closed = values + values[:1]

    fig, ax = plt.subplots(figsize=(5.6, 4.0), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#141821')

    # Grid styling
    ax.spines['polar'].set_color('#2a2f3c')
    ax.tick_params(colors='#888899')
    ax.set_rlabel_position(30)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20', '40', '60', '80', '100'],
                        color='#667788', fontsize=7)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels,
                       color='#aabbcc', fontsize=8)

    # Grid lines
    for spine in ax.spines.values():
        spine.set_color('#2a2f3c')
    ax.grid(color='#2a2f3c', linewidth=0.5)

    # Risk zone fills
    theta_fill = np.linspace(0, 2*np.pi, 100)
    ax.fill_between(theta_fill, 0, 30, alpha=0.08, color='#00e676')
    ax.fill_between(theta_fill, 30, 60, alpha=0.06, color='#ffb74d')
    ax.fill_between(theta_fill, 60, 100, alpha=0.08, color='#f44336')

    # Main polygon
    ax.plot(angles, values_closed, 'o-', linewidth=2, color='#64b5f6',
            markersize=6, markerfacecolor='#42a5f5', markeredgecolor='white',
            markeredgewidth=0.5)
    ax.fill(angles, values_closed, alpha=0.2, color='#64b5f6')

    # Individual colored dots for each sector
    for i in range(N):
        dot_color = safe_color(values[i])
        dot_color_norm = tuple(c/255 for c in dot_color)
        ax.plot(angles[i], values[i], 'o', color=dot_color_norm,
                markersize=10, zorder=5)

    ax.set_title("SECTOR RISK WEB", pad=15, color='#aabbcc',
                  fontsize=11, fontweight='bold')

    # Render to numpy
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='raw', dpi=100,
                facecolor=fig.get_facecolor(), edgecolor='none')
    buf.seek(0)
    w, h = int(fig.get_figwidth() * 100), int(fig.get_figheight() * 100)
    img = np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(h, w, 4)
    plt.close(fig)

    # Convert to float32 [0,1] for DPG
    img_float = img.astype(np.float32) / 255.0
    return img_float.flatten().tolist(), w, h

# =============================================================================
# GUI SETUP
# =============================================================================
dpg.create_context()

SECTOR_COLORS = {
    "FINANCIAL_SERVICES": (100, 180, 255),
    "OIL_GAS_FUELS":      (255, 180, 80),
    "IT":                 (100, 255, 160),
    "AUTO":               (255, 110, 110),
    "INDIAN_INDICES":     (200, 180, 255),
    "US_MARKETS":         (255, 215, 64),
    "ASIAN_MARKETS":      (255, 140, 200),
}

SECTOR_LABELS = {
    "FINANCIAL_SERVICES": "FINANCIALS",
    "OIL_GAS_FUELS":      "OIL & GAS",
    "IT":                 "INFO TECH",
    "AUTO":               "AUTO",
    "INDIAN_INDICES":     "INDICES IN",
    "US_MARKETS":         "US MACRO",
    "ASIAN_MARKETS":      "ASIA",
}

# =============================================================================
# TICKER SELECTION
# =============================================================================
def select_ticker(ticker_name):
    print(f"[SELECT] >>> select_ticker CALLED with: '{ticker_name}' <<<", flush=True)
    if not ticker_name:
        print("[SELECT] ticker_name is falsy, returning", flush=True)
        return
    log_msg(f"Selected: {ticker_name}")
    active_ticker["value"] = ticker_name
    try:
        dpg.set_value("chart_title", f"LIVE ANALYSIS  --  {ticker_name}")
        dpg.set_value("llm_active_ticker", ticker_name)
    except Exception as e:
        print(f"[SELECT] DPG title error: {e}", flush=True)

    # Highlight active button
    for t in TICKERS:
        btn_tag = f"btn_{safe_tag(t)}"
        try:
            if t == ticker_name:
                dpg.configure_item(btn_tag, label=f">> {t}")
            else:
                dpg.configure_item(btn_tag, label=t)
        except Exception:
            pass

    cached_tickers = list(ticker_cache.keys())
    print(f"[SELECT] Cached tickers ({len(cached_tickers)}): {cached_tickers[:5]}...", flush=True)

    # If data is already cached, show it instantly
    if ticker_name in ticker_cache:
        print(f"[SELECT] Cache HIT for {ticker_name} - calling _update_right_panel and _update_price_chart", flush=True)
        try:
            _update_right_panel(ticker_name, ticker_cache[ticker_name])
            print(f"[SELECT] _update_right_panel done", flush=True)
        except Exception as e:
            print(f"[SELECT] _update_right_panel ERROR: {e}", flush=True)
            import traceback; traceback.print_exc()
        try:
            _update_price_chart(ticker_name, ticker_cache[ticker_name])
            print(f"[SELECT] _update_price_chart done", flush=True)
        except Exception as e:
            print(f"[SELECT] _update_price_chart ERROR: {e}", flush=True)
            import traceback; traceback.print_exc()
    else:
        print(f"[SELECT] Cache MISS for {ticker_name} - starting background fetch", flush=True)
        log_msg(f"Cache miss: {ticker_name} — fetching...")
        dpg.set_value("chart_title", f"LIVE ANALYSIS  --  {ticker_name}  (Loading...)")
        _clear_price_chart()
        _clear_right_panel()
        threading.Thread(target=_on_demand_fetch, args=(ticker_name,), daemon=True).start()

# =============================================================================
# EMPTY STATES / CLEAR UI
# =============================================================================
def _clear_price_chart():
    for key in _chart_item_ids:
        series_id = _chart_item_ids[key]
        if series_id:
            try:
                dpg.set_value(series_id, [[], []])
            except Exception:
                pass
    # Also reset chart legend labels so old ticker names don't persist
    try:
        if _chart_item_ids["primary_line"]:
            dpg.configure_item(_chart_item_ids["primary_line"], label="Price")
    except Exception:
        pass

def _clear_right_panel():
    try:
        dpg.set_value("main_risk_score", "--/100")
        dpg.configure_item("main_risk_score", color=(255, 255, 255))
        dpg.set_value("main_risk_level", "LEVEL: --")
        dpg.configure_item("main_risk_level", color=(120, 120, 130))

        dpg.set_value("comp_vol", "Volatility:   --")
        dpg.set_value("comp_volume", "Volume:       --")
        dpg.set_value("comp_ai", "AI Risk:      --")
        dpg.set_value("comp_tech", "Technical:    --")
        dpg.set_value("comp_mom", "Momentum:     --")
        dpg.set_value("comp_corr", "Correlation:  --")

        dpg.set_value("model_signal", "--")
        dpg.configure_item("model_signal", color=(255, 255, 255))
        dpg.set_value("model_conf", "Confidence: --")
        dpg.set_value("model_uncert", "Uncertainty: --")

        dpg.set_value("shap_exp_1", "  1. --")
        dpg.set_value("shap_exp_2", "  2. --")
        dpg.set_value("shap_exp_3", "  3. --")

        dpg.set_value("regime_txt", "HMM Regime: --")
        dpg.configure_item("regime_txt", color=(200, 200, 210))
        dpg.set_value("mc_paths", "MC 30D Worst 5%: --")

        dpg.set_value("metric_cvar", "CVaR (95%):    --")
        dpg.set_value("metric_var", "VaR (95%):     --")
        dpg.set_value("metric_kelly", "Kelly Size:    --")
        dpg.set_value("metric_sharpe", "Sharpe Ratio:  --")
        dpg.set_value("metric_sortino", "Sortino Ratio: --")
    except Exception:
        pass

# =============================================================================
# MAIN WINDOW LAYOUT
# =============================================================================
with dpg.window(label="QuantBrain", width=1440, height=900, no_collapse=True,
                no_close=True, no_title_bar=True, tag="MainWindow"):

    # ── TOP STATUS BAR ─────────────────────────────────────────────────────
    with dpg.group(horizontal=True):
        dpg.add_text("QUANTBRAIN AI RISK INTELLIGENCE", color=(100, 180, 255))
        dpg.add_spacer(width=20)
        dpg.add_text("|", color=(60, 60, 70))
        dpg.add_spacer(width=10)
        dpg.add_text(f"{config.TOTAL_INSTRUMENTS} Instruments", color=(150, 150, 160))
        dpg.add_spacer(width=10)
        dpg.add_text("|", color=(60, 60, 70))
        dpg.add_spacer(width=10)
        dpg.add_text("", tag="status_clock", color=(150, 150, 160))
        dpg.add_spacer(width=10)
        dpg.add_text("|", color=(60, 60, 70))
        dpg.add_spacer(width=10)
        dpg.add_text("ENGINE: STARTING", tag="engine_status", color=(255, 183, 77))
    dpg.add_separator()
    dpg.add_spacer(height=3)

    with dpg.group(horizontal=True):

        # =================================================================
        # LEFT PANEL ── Market Watch + AI Commentary
        # =================================================================
        with dpg.group():
            with dpg.child_window(width=260, height=500, border=True):
                dpg.add_text("MARKET WATCH", color=(100, 180, 255))
                dpg.add_separator()
                dpg.add_spacer(height=2)

                for sector_key, tickers in config.SECTORS.items():
                    sector_color = SECTOR_COLORS.get(sector_key, (180, 180, 180))
                    sector_label = SECTOR_LABELS.get(sector_key, sector_key)
                    dpg.add_text(f"> {sector_label}", color=sector_color)

                    for t in tickers:
                        st = safe_tag(t)
                        with dpg.group(horizontal=True):
                            dpg.add_button(label=t, width=145,
                                           callback=lambda s, a, u=t: select_ticker(u),
                                           tag=f"btn_{st}")
                            dpg.add_text("--", tag=f"risk_{st}", color=(120, 120, 130))
                        dpg.add_text(" --", tag=f"price_{st}", color=(90, 90, 100))
                    dpg.add_spacer(height=3)

            with dpg.child_window(width=260, height=360, border=True):
                dpg.add_text("AI ANALYST", color=(100, 180, 255))
                dpg.add_separator()
                dpg.add_spacer(height=4)
                dpg.add_text("Active:", color=(120, 120, 130))
                dpg.add_text(TICKERS[0], tag="llm_active_ticker", color=(255, 215, 64))
                dpg.add_separator()
                dpg.add_spacer(height=4)
                dpg.add_text("Waiting for data...",
                             tag="llm_commentary", wrap=240, color=(160, 180, 220))

        # =================================================================
        # CENTER PANEL ── Tabbed charts + System Logs
        # =================================================================
        with dpg.child_window(width=820, height=870, border=False):
            dpg.add_text(f"LIVE ANALYSIS  --  {TICKERS[0]}", tag="chart_title",
                         color=(255, 255, 255))
            dpg.add_spacer(height=2)

            with dpg.tab_bar(tag="chart_tabs"):

                # ── TAB 1: Price Chart & Indicators ──────────────────────
                with dpg.tab(label="Price & Indicators"):
                    with dpg.group(horizontal=True):
                        # Panel 1: Price
                        with dpg.plot(label="Price Action", height=380, width=390, tag="plot_price", anti_aliased=True):
                            dpg.add_plot_legend()
                            dpg.add_plot_axis(dpg.mvXAxis, label="Bars", tag="x_axis_1")
                            dpg.add_plot_axis(dpg.mvYAxis, label="Price", tag="y_axis_price")
                            _chart_item_ids["primary_line"] = dpg.add_line_series([], [], parent="y_axis_price", label="Price")
                            _chart_item_ids["sma20_line"] = dpg.add_line_series([], [], parent="y_axis_price", label="SMA 20")
                            _chart_item_ids["sma50_line"] = dpg.add_line_series([], [], parent="y_axis_price", label="SMA 50")

                        # Panel 2: RSI
                        with dpg.plot(label="Momemtum (RSI)", height=380, width=390, tag="plot_rsi", anti_aliased=True):
                            dpg.add_plot_legend()
                            dpg.add_plot_axis(dpg.mvXAxis, label="Bars", tag="x_axis_2")
                            dpg.add_plot_axis(dpg.mvYAxis, label="RSI (%)", tag="y_axis_rsi")
                            dpg.set_axis_limits("y_axis_rsi", 0, 100)
                            _chart_item_ids["rsi_line"] = dpg.add_line_series([], [], parent="y_axis_rsi", label="RSI 14")
                            _chart_item_ids["rsi_7_line"] = dpg.add_line_series([], [], parent="y_axis_rsi", label="RSI 7")

                    dpg.add_spacer(height=5)
                    with dpg.group(horizontal=True):
                        # Panel 3: MACD
                        with dpg.plot(label="Trend (MACD)", height=250, width=390, tag="plot_macd", anti_aliased=True):
                            dpg.add_plot_legend()
                            dpg.add_plot_axis(dpg.mvXAxis, label="Bars", tag="x_axis_3")
                            dpg.add_plot_axis(dpg.mvYAxis, label="Value", tag="y_axis_macd")
                            _chart_item_ids["macd_line"] = dpg.add_line_series([], [], parent="y_axis_macd", label="MACD")
                            _chart_item_ids["macd_sig_line"] = dpg.add_line_series([], [], parent="y_axis_macd", label="Signal")

                        # Panel 4: Volume
                        with dpg.plot(label="Volume Profile", height=250, width=390, tag="plot_vol", anti_aliased=True):
                            dpg.add_plot_axis(dpg.mvXAxis, label="Bars", tag="x_axis_4")
                            dpg.add_plot_axis(dpg.mvYAxis, label="Volume", tag="y_axis_vol")
                            _chart_item_ids["vol_bars"] = dpg.add_bar_series([], [], parent="y_axis_vol", label="Volume", weight=1.0)

                # ── TAB 2: Sector Risk Web (Radar Chart) ───────────────
                with dpg.tab(label="Sector Risk Web"):
                    # Placeholder texture — will be replaced when data arrives
                    with dpg.texture_registry():
                        initial_data = [0.08, 0.09, 0.12, 1.0] * (RADAR_W * RADAR_H)
                        dpg.add_dynamic_texture(RADAR_W, RADAR_H, initial_data,
                                                tag=RADAR_TEX_TAG)
                    dpg.add_image(RADAR_TEX_TAG, width=RADAR_W, height=RADAR_H,
                                  tag="radar_image")

                # ── TAB 3: Risk Timeline ───────────────────────────────
                with dpg.tab(label="Risk Timeline"):
                    with dpg.texture_registry():
                        tl_init = [0.08, 0.09, 0.12, 1.0] * (TIMELINE_W * TIMELINE_H)
                        dpg.add_dynamic_texture(TIMELINE_W, TIMELINE_H, tl_init,
                                                tag="timeline_texture")
                    dpg.add_image("timeline_texture", width=TIMELINE_W,
                                  height=TIMELINE_H, tag="timeline_image")

                # ── TAB 4: Portfolio Heatmap ───────────────────────────
                with dpg.tab(label="Portfolio Heatmap"):
                    with dpg.texture_registry():
                        hm_init = [0.08, 0.09, 0.12, 1.0] * (HEATMAP_W * HEATMAP_H)
                        dpg.add_dynamic_texture(HEATMAP_W, HEATMAP_H, hm_init,
                                                tag="heatmap_texture")
                    dpg.add_image("heatmap_texture", width=HEATMAP_W,
                                  height=HEATMAP_H, tag="heatmap_image")

            dpg.add_spacer(height=8)
            dpg.add_text("SYSTEM LOGS", color=(100, 100, 110))
            dpg.add_separator()
            with dpg.child_window(height=-1, width=-1, border=True):
                dpg.add_text("System initialized...\n",
                             tag="sys_log", wrap=-1, color=(140, 140, 150))

        # =================================================================
        # RIGHT PANEL ── Risk Intelligence
        # =================================================================
        with dpg.child_window(width=330, height=870, border=True):
            dpg.add_text("AI RISK INTELLIGENCE", color=(100, 180, 255))
            dpg.add_separator()
            dpg.add_spacer(height=8)

            dpg.add_text("MASTER RISK SCORE", color=(120, 120, 130))
            dpg.add_text("--/100", tag="main_risk_score", color=(255, 255, 255))
            dpg.add_text("LEVEL: --", tag="main_risk_level", color=(120, 120, 130))
            dpg.add_spacer(height=5)
            dpg.add_separator()
            dpg.add_spacer(height=8)

            dpg.add_text("RISK COMPONENTS", color=(120, 120, 130))
            dpg.add_text("Volatility:   --", tag="comp_vol", color=(180, 180, 190))
            dpg.add_text("Volume:       --", tag="comp_volume", color=(180, 180, 190))
            dpg.add_text("AI Risk:      --", tag="comp_ai", color=(180, 180, 190))
            dpg.add_text("Technical:    --", tag="comp_tech", color=(180, 180, 190))
            dpg.add_text("Momentum:     --", tag="comp_mom", color=(180, 180, 190))
            dpg.add_text("Correlation:  --", tag="comp_corr", color=(180, 180, 190))
            dpg.add_spacer(height=5)
            dpg.add_separator()
            dpg.add_spacer(height=8)

            dpg.add_text("ADVISORY SIGNAL", color=(120, 120, 130))
            dpg.add_text("--", tag="model_signal", color=(255, 255, 255))
            dpg.add_text("Confidence: --", tag="model_conf", color=(160, 160, 170))
            dpg.add_text("Uncertainty: --", tag="model_uncert", color=(160, 160, 170))
            dpg.add_spacer(height=5)
            dpg.add_separator()
            dpg.add_spacer(height=8)

            dpg.add_text("RISK DRIVERS (AI BRAIN)", color=(120, 120, 130))
            dpg.add_text("  1. --", tag="shap_exp_1", color=(180, 200, 240))
            dpg.add_text("  2. --", tag="shap_exp_2", color=(180, 200, 240))
            dpg.add_text("  3. --", tag="shap_exp_3", color=(180, 200, 240))
            dpg.add_spacer(height=5)
            dpg.add_separator()
            dpg.add_spacer(height=8)

            dpg.add_text("DIGITAL TWIN", color=(120, 120, 130))
            dpg.add_text("HMM Regime: --", tag="regime_txt", color=(200, 200, 210))
            dpg.add_text("MC 30D Worst 5%: --", tag="mc_paths", color=(180, 180, 190))
            dpg.add_spacer(height=5)
            dpg.add_separator()
            dpg.add_spacer(height=8)

            dpg.add_text("QUANT METRICS", color=(120, 120, 130))
            dpg.add_text("CVaR (95%):    --", tag="metric_cvar", color=(180, 180, 190))
            dpg.add_text("VaR (95%):     --", tag="metric_var", color=(180, 180, 190))
            dpg.add_text("Kelly Size:    --", tag="metric_kelly", color=(180, 180, 190))
            dpg.add_text("Sharpe Ratio:  --", tag="metric_sharpe", color=(180, 180, 190))
            dpg.add_text("Sortino Ratio: --", tag="metric_sortino", color=(180, 180, 190))

# =============================================================================
# UPDATE FUNCTIONS
# =============================================================================
def _update_watchlist_card(ticker, price, score):
    st = safe_tag(ticker)
    color = safe_color(score)
    try:
        dpg.set_value(f"price_{st}", f" {format_price(ticker, price)}")
        dpg.set_value(f"risk_{st}", f"{score:.0f}")
        dpg.configure_item(f"risk_{st}", color=color)
    except Exception:
        pass

def _update_price_chart(ticker, cache_entry):
    """Update the price chart & indicators by setting data on pre-created series."""
    df = cache_entry["df"]
    fdf = cache_entry.get("features_df", None)
    print(f"[CHART] _update_price_chart called for {ticker}, df rows={len(df)}, fdf={'None' if fdf is None else len(fdf)}")
    try:
        n = min(200, len(df))
        prices = df['close'].iloc[-n:].values.astype(float)
        x_vals = list(range(n))

        # Update Price & SMAs
        dpg.set_value(_chart_item_ids["primary_line"], [x_vals, prices.tolist()])
        dpg.configure_item(_chart_item_ids["primary_line"], label=ticker)

        if n > 20:
            sma20 = np.convolve(prices, np.ones(20)/20, mode='valid')
            x20 = list(range(n - len(sma20), n))
            dpg.set_value(_chart_item_ids["sma20_line"], [x20, sma20.tolist()])
        else:
            dpg.set_value(_chart_item_ids["sma20_line"], [[], []])

        if n > 50:
            sma50 = np.convolve(prices, np.ones(50)/50, mode='valid')
            x50 = list(range(n - len(sma50), n))
            dpg.set_value(_chart_item_ids["sma50_line"], [x50, sma50.tolist()])
        else:
            dpg.set_value(_chart_item_ids["sma50_line"], [[], []])
            
        # Update Indicators if features_df is available
        if fdf is not None:
            nf = min(200, len(fdf))
            f_slice = fdf.iloc[-nf:]
            xf = list(range(nf))
            
            # RSI Panel
            if "rsi_14" in f_slice.columns:
                rsi_vals = (f_slice["rsi_14"].values.astype(float) * 100).tolist()
                dpg.set_value(_chart_item_ids["rsi_line"], [xf, rsi_vals])
            else:
                dpg.set_value(_chart_item_ids["rsi_line"], [[], []])
                
            if "rsi_7" in f_slice.columns:
                rsi7_vals = (f_slice["rsi_7"].values.astype(float) * 100).tolist()
                dpg.set_value(_chart_item_ids["rsi_7_line"], [xf, rsi7_vals])
            else:
                dpg.set_value(_chart_item_ids["rsi_7_line"], [[], []])
                
            # MACD Panel
            if "macd_line_norm" in f_slice.columns and "macd_signal_norm" in f_slice.columns:
                macd_vals = f_slice["macd_line_norm"].values.astype(float).tolist()
                sig_vals = f_slice["macd_signal_norm"].values.astype(float).tolist()
                dpg.set_value(_chart_item_ids["macd_line"], [xf, macd_vals])
                dpg.set_value(_chart_item_ids["macd_sig_line"], [xf, sig_vals])
            else:
                dpg.set_value(_chart_item_ids["macd_line"], [[], []])
                dpg.set_value(_chart_item_ids["macd_sig_line"], [[], []])
                
            # Volume Panel
            if "volume" in f_slice.columns:
                vol_vals = f_slice["volume"].values.astype(float).tolist()
                # Find maximum string length workaround for dpg scales (use auto instead below)
                dpg.set_value(_chart_item_ids["vol_bars"], [xf, vol_vals])
            else:
                dpg.set_value(_chart_item_ids["vol_bars"], [[], []])

        # Auto-fit all axes
        for axis_tag in ["x_axis_1", "y_axis_price", "x_axis_2", "x_axis_3", "y_axis_macd", "x_axis_4", "y_axis_vol"]:
            try:
                dpg.fit_axis_data(axis_tag)
                dpg.set_axis_limits_auto(axis_tag)
            except Exception:
                pass

    except Exception as e:
        print(f"[CHART ERROR] {ticker}: {e}", flush=True)
        import traceback; traceback.print_exc()
        log_msg(f"Chart error: {e}")

def _update_radar_chart():
    """Render sector radar chart via matplotlib and push to DPG texture."""
    try:
        result = _render_radar_chart()
        if result is None:
            return
        img_data, w, h = result
        dpg.set_value(RADAR_TEX_TAG, img_data)
    except Exception as e:
        log_msg(f"Radar chart error: {e}")

def _update_risk_timeline():
    """Render risk timeline via matplotlib and push to DPG texture."""
    try:
        active = active_ticker["value"]
        show_tickers = [active]
        for sector, tlist in config.SECTORS.items():
            if active in tlist:
                show_tickers = tlist[:7]
                break

        fig, ax = plt.subplots(figsize=(5.6, 4.0))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#141821')

        # Risk zone backgrounds
        ax.axhspan(0, 30, alpha=0.08, color='#00e676')
        ax.axhspan(30, 60, alpha=0.06, color='#ffb74d')
        ax.axhspan(60, 100, alpha=0.08, color='#f44336')

        line_colors = ['#64b5f6', '#ffb74d', '#ef5350', '#66bb6a',
                        '#ab47bc', '#26c6da', '#ffa726']
        has_data = False
        for i, t in enumerate(show_tickers):
            hist = risk_history.get(t, [])
            if len(hist) > 0:
                has_data = True
                short = t.replace('.NS','').replace('^','')[:10]
                c = line_colors[i % len(line_colors)]
                ax.plot(range(len(hist)), hist, '-o', color=c,
                        markersize=3, linewidth=1.5, label=short)

        if not has_data:
            ax.text(0.5, 0.5, 'Collecting data...', transform=ax.transAxes,
                    ha='center', va='center', color='#667788', fontsize=12)

        ax.set_ylim(0, 100)
        ax.set_ylabel('Risk Score', color='#8899aa', fontsize=9)
        ax.set_xlabel('Updates', color='#8899aa', fontsize=9)
        ax.set_title('RISK SCORE TIMELINE', color='#aabbcc',
                      fontsize=11, fontweight='bold', pad=10)
        ax.tick_params(colors='#667788', labelsize=8)
        ax.spines['bottom'].set_color('#2a2f3c')
        ax.spines['left'].set_color('#2a2f3c')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', color='#2a2f3c', linewidth=0.5)
        if has_data:
            ax.legend(fontsize=7, loc='upper left',
                       facecolor='#1a1e2a', edgecolor='#2a2f3c',
                       labelcolor='#aabbcc')

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='raw', dpi=100,
                    facecolor=fig.get_facecolor(), edgecolor='none')
        buf.seek(0)
        w, h = int(fig.get_figwidth()*100), int(fig.get_figheight()*100)
        img = np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(h, w, 4)
        plt.close(fig)
        dpg.set_value("timeline_texture", (img.astype(np.float32)/255.0).flatten().tolist())
    except Exception as e:
        log_msg(f"Timeline error: {e}")

def _update_heatmap():
    """Render portfolio heatmap via matplotlib and push to DPG texture."""
    try:
        sectors = list(config.SECTORS.keys())
        max_per_sector = max(len(v) for v in config.SECTORS.values())

        fig, ax = plt.subplots(figsize=(5.6, 4.0))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#141821')

        for row_idx, sector_key in enumerate(sectors):
            tickers = config.SECTORS[sector_key]
            for col_idx, t in enumerate(tickers):
                if t in ticker_cache:
                    score = ticker_cache[t]['master_score']
                    rgb = safe_color(score)
                    color = tuple(c/255 for c in rgb)
                else:
                    score = -1
                    color = (0.15, 0.17, 0.22)

                rect = plt.Rectangle((col_idx, len(sectors)-1-row_idx),
                                      0.92, 0.85, facecolor=color,
                                      edgecolor='#2a2f3c', linewidth=0.5)
                ax.add_patch(rect)

                short = t.replace('.NS','').replace('^','').replace('=','')[:6]
                txt_color = 'white' if score >= 0 else '#667788'
                label_str = f"{short}\n{score:.0f}" if score >= 0 else f"{short}\n--"
                ax.text(col_idx + 0.46, len(sectors)-1-row_idx + 0.42,
                        label_str, ha='center', va='center',
                        color=txt_color, fontsize=6.5, fontweight='bold')

        # Sector labels on left
        for row_idx, sector_key in enumerate(sectors):
            sl = SECTOR_LABELS.get(sector_key, sector_key)
            ax.text(-0.3, len(sectors)-1-row_idx + 0.42, sl,
                    ha='right', va='center',
                    color='#8899aa', fontsize=7)

        ax.set_xlim(-0.4, max_per_sector + 0.1)
        ax.set_ylim(-0.1, len(sectors) + 0.1)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title('PORTFOLIO RISK HEATMAP', color='#aabbcc',
                      fontsize=11, fontweight='bold', pad=8)

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='raw', dpi=100,
                    facecolor=fig.get_facecolor(), edgecolor='none')
        buf.seek(0)
        w, h = int(fig.get_figwidth()*100), int(fig.get_figheight()*100)
        img = np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(h, w, 4)
        plt.close(fig)
        dpg.set_value("heatmap_texture", (img.astype(np.float32)/255.0).flatten().tolist())
    except Exception as e:
        log_msg(f"Heatmap error: {e}")

def _update_right_panel(ticker, cache_entry):
    """Update all right-panel intelligence displays."""
    ms = cache_entry["master_score"]
    sig = cache_entry["adv_signal"]
    mt = cache_entry["mean_trend"]
    feats = cache_entry["top_3_feats"]
    cvar = cache_entry["cvar95"]
    kelly = cache_entry["kelly"]
    regime = cache_entry.get("global_regime", "BULL")
    comps = cache_entry.get("components", {})
    var95 = cache_entry.get("var95", 0.0)
    sharpe = cache_entry.get("sharpe", 0.0)
    sortino = cache_entry.get("sortino", 0.0)
    uncert = cache_entry.get("uncertainty", 0.0)

    color = safe_color(ms)
    dpg.set_value("main_risk_score", f"{ms:.1f}/100")
    dpg.configure_item("main_risk_score", color=color)
    dpg.set_value("main_risk_level", f"LEVEL: {risk_label(ms)}")
    dpg.configure_item("main_risk_level", color=color)

    dpg.set_value("comp_vol",    f"Volatility:   {comps.get('volatility',0):.1f}")
    dpg.set_value("comp_volume", f"Volume:       {comps.get('volume',0):.1f}")
    dpg.set_value("comp_ai",     f"AI Risk:      {comps.get('ai_risk',0):.1f}")
    dpg.set_value("comp_tech",   f"Technical:    {comps.get('technical',0):.1f}")
    dpg.set_value("comp_mom",    f"Momentum:     {comps.get('momentum',0):.1f}")
    dpg.set_value("comp_corr",   f"Correlation:  {comps.get('correlation',0):.1f}")

    sc = (0,230,118) if "BUY" in sig else (244,67,54) if "SELL" in sig else (255,215,64)
    dpg.set_value("model_signal", sig)
    dpg.configure_item("model_signal", color=sc)
    dpg.set_value("model_conf", f"Confidence: {int(np.max(mt[0])*100)}%")
    dpg.set_value("model_uncert", f"Uncertainty: {uncert:.4f}")

    dpg.set_value("shap_exp_1", f"  1. {feats[0] if len(feats)>0 else '--'}")
    dpg.set_value("shap_exp_2", f"  2. {feats[1] if len(feats)>1 else '--'}")
    dpg.set_value("shap_exp_3", f"  3. {feats[2] if len(feats)>2 else '--'}")

    dpg.set_value("metric_cvar",    f"CVaR (95%):    {cvar*100:.2f}%")
    dpg.set_value("metric_var",     f"VaR (95%):     {var95*100:.2f}%")
    dpg.set_value("metric_kelly",   f"Kelly Size:    {kelly*100:.1f}%")
    dpg.set_value("metric_sharpe",  f"Sharpe Ratio:  {sharpe:.2f}")
    dpg.set_value("metric_sortino", f"Sortino Ratio: {sortino:.2f}")

    rc = (0,230,118) if regime == "BULL" else (244,67,54)
    dpg.set_value("regime_txt", f"HMM Regime: {regime}")
    dpg.configure_item("regime_txt", color=rc)

# =============================================================================
# SINGLE TICKER PROCESSING (reusable)
# =============================================================================
def _process_single_ticker(ticker):
    """Process one ticker through the full pipeline. Returns True on success."""
    try:
        df = fetcher.fetch_yfinance_data(ticker, period="2y", interval="1d")
        if df.empty or len(df) < 100:
            log_msg(f"Skip {ticker}: insufficient data")
            return False

        df = DataProcessor.calculate_returns(df)
        df = DataProcessor.handle_missing_data(df)
        features_df = FeatureEngineer.generate_features(df)
        if len(features_df) < 60:
            return False

        available_cols = [c for c in MODEL_FEATURE_COLS if c in features_df.columns]
        model_input_df = features_df[available_cols].iloc[-60:]
        if model_input_df.shape[1] < NUM_FEATURES:
            pad = np.zeros((60, NUM_FEATURES - model_input_df.shape[1]))
            X_raw = np.concatenate([model_input_df.values, pad], axis=1)
        else:
            X_raw = model_input_df.values[:, :NUM_FEATURES]
        X_input = np.expand_dims(X_raw, axis=0)

        if quant_model is None:
            return False

        mean_trend, mean_risk, mean_att, trend_uncertainty = \
            quant_model.mc_dropout_predict(X_input, passes=5)
        p_up, p_down, p_sideways = mean_trend[0]
        p_low, p_med, p_high = mean_risk[0]

        ai_bullish_score = float(p_up - p_down)
        risk_score_ai = float(p_high + p_med*0.5)

        latest = features_df.iloc[-1].to_dict()
        mapped = {
            'vol_ratio':      float(latest.get('vol_regime', 0.5)),
            'volume_zscore':  float((latest.get('volume_ratio', 1.0) - 1.0) * 2.0),
            'price_down':     bool(latest.get('log_return', 0) < 0),
            'rsi':            float(latest.get('rsi_14', 0.5) * 100),
            'stoch':          float(latest.get('stoch_k', 0.5) * 100),
            'cci':            float((latest.get('cci_20', 0.5) - 0.5) * 200),
            'mfi':            float(latest.get('mfi_14', 0.5) * 100),
            'williams_r':     float((latest.get('williams_r', 0.5) * 100) - 100),
            'bollinger_pctb': float(latest.get('bollinger_pctb', 0.5)),
            'adx':            float(latest.get('adx_14', 0.2) * 100),
            'corr_dev':       0.0,
        }

        master_score, components = RiskEngine.calculate_master_score(mapped, risk_score_ai)

        adv_signal, _ = SignalGenerator.generate_signal(
            ai_bullish_score, mapped['rsi'],
            float(latest.get('macd_hist_norm', 0)),
            float(latest.get('natr_14', 0)),
            mapped['bollinger_pctb'],
            float(latest.get('volume_ratio', 1.0)),
            float(latest.get('log_return', 0)),
            master_score)

        returns = df['log_return'].dropna().values
        var95, cvar95, kelly_f, sharpe, sortino = 0,0,0,0,0
        if len(returns) > 10:
            v, c = RiskEngine.calculate_var_cvar(returns)
            var95 = 0.0 if np.isnan(v) else float(v)
            cvar95 = 0.0 if np.isnan(c) else float(c)
            mw = float(np.mean(returns[returns>0])) if len(returns[returns>0])>0 else 0.01
            ml = float(np.mean(returns[returns<0])) if len(returns[returns<0])>0 else -0.01
            kelly_f = RiskEngine.kelly_criterion(p_up, mw, ml)
            kelly_f = 0.0 if np.isnan(kelly_f) else float(kelly_f)
            sh, so = RiskEngine.calculate_sharpe_sortino(returns)
            sharpe = 0.0 if np.isnan(sh) else float(sh)
            sortino = 0.0 if np.isnan(so) else float(so)

        global_regime = "BULL"
        try:
            rv = df['log_return'].rolling(20).std().dropna().values
            if len(returns) > 50 and len(rv) > 0:
                global_regime = SimulationEngine.hmm_regime_detect(
                    returns[-len(rv):], rv)
        except Exception:
            pass

        top_3_feats = ["Volatility", "Momentum", "Trend"]
        try:
            if explainer is not None:
                pc = int(np.argmax(mean_risk[0]))
                si = explainer.explain(X_input, pc, is_trend=False)
                top_3_feats = si["top_features"][:3]
        except Exception:
            pass

        ticker_cache[ticker] = {
            "df": df,
            "features_df": features_df,
            "master_score": float(master_score),
            "adv_signal": adv_signal,
            "mean_trend": mean_trend,
            "top_3_feats": top_3_feats,
            "cvar95": cvar95, "var95": var95,
            "kelly": kelly_f,
            "sharpe": sharpe, "sortino": sortino,
            "global_regime": global_regime,
            "components": components,
            "uncertainty": float(trend_uncertainty[0]) if len(trend_uncertainty)>0 else 0,
        }

        risk_history[ticker].append(float(master_score))
        if len(risk_history[ticker]) > 100:
            risk_history[ticker] = risk_history[ticker][-100:]

        for sk, tl in config.SECTORS.items():
            scores_in = [ticker_cache[t]["master_score"] for t in tl if t in ticker_cache]
            if scores_in:
                sector_risk_cache[sk] = np.mean(scores_in)

        _update_watchlist_card(ticker, float(df['close'].iloc[-1]), float(master_score))
        return True

    except Exception as e:
        log_msg(f"Error [{ticker}]: {e}")
        return False


def _on_demand_fetch(ticker):
    """Simple background fetch — no locks, no complexity."""
    print(f"[FETCH] _on_demand_fetch started for {ticker}")
    try:
        # If already cached by engine loop, just update UI
        if ticker in ticker_cache:
            print(f"[FETCH] {ticker} found in cache, updating UI")
            if active_ticker["value"] == ticker:
                _update_right_panel(ticker, ticker_cache[ticker])
                _update_price_chart(ticker, ticker_cache[ticker])
                dpg.set_value("chart_title", f"LIVE ANALYSIS  --  {ticker}")
                log_msg(f"Loaded {ticker} from cache")
            return

        log_msg(f"Fetching {ticker} from Yahoo...")
        print(f"[FETCH] Calling _process_single_ticker({ticker})...")
        success = _process_single_ticker(ticker)
        print(f"[FETCH] _process_single_ticker({ticker}) returned: {success}")

        # Only update UI if user is still looking at this ticker
        if active_ticker["value"] != ticker:
            log_msg(f"User switched away from {ticker}, skipping UI update")
            return

        if success:
            _update_right_panel(ticker, ticker_cache[ticker])
            _update_price_chart(ticker, ticker_cache[ticker])
            dpg.set_value("chart_title", f"LIVE ANALYSIS  --  {ticker}")
            log_msg(f"Loaded {ticker} successfully")
            # MC simulation
            try:
                df = ticker_cache[ticker]["df"]
                returns = df['log_return'].dropna().values
                S0 = float(df['close'].iloc[-1])
                mu = float(np.mean(returns))
                sigma = float(np.std(returns))
                paths = SimulationEngine.gbm_paths_single(S0, mu, sigma, N=50, T=30)
                exp_loss = float(np.percentile(paths[-1,:], 5))
                dpg.set_value("mc_paths",
                              f"MC 30D Worst 5%: {format_price(ticker, exp_loss)}")
            except Exception:
                pass
            # LLM commentary
            try:
                ce = ticker_cache[ticker]
                def _llm(t=ticker, rs=ce["master_score"], sig=ce["adv_signal"],
                         feats=ce["top_3_feats"][:], reg=ce.get("global_regime","BULL")):
                    try:
                        comm = llm_layer.get_market_commentary(t,rs,reg,sig,feats)
                        dpg.set_value("llm_commentary", comm)
                    except Exception:
                        pass
                threading.Thread(target=_llm, daemon=True).start()
            except Exception:
                pass
        else:
            dpg.set_value("chart_title", f"LIVE ANALYSIS  --  {ticker}  (No Data)")
            log_msg(f"Failed to fetch {ticker}")
    except Exception as e:
        log_msg(f"Fetch error [{ticker}]: {e}")


# =============================================================================
# MAIN AI ENGINE LOOP
# =============================================================================
def risk_engine_loop():
    time.sleep(2)
    log_msg(f"AI Engine started -- {len(TICKERS)} instruments")
    try:
        dpg.set_value("engine_status", "ENGINE: RUNNING")
        dpg.configure_item("engine_status", color=(0, 230, 118))
    except Exception:
        pass
    cycle_count = 0

    while True:
        cycle_count += 1
        log_msg(f"--- Cycle {cycle_count} ---")
        try:
            dpg.set_value("status_clock",
                          datetime.datetime.now().strftime("%d-%b-%Y  %H:%M:%S IST"))
        except Exception:
            pass

        # Build processing order: active ticker FIRST, then the rest
        current_active = active_ticker["value"]
        ordered_tickers = [current_active] + [t for t in TICKERS if t != current_active]

        for ticker in ordered_tickers:
            try:
                log_msg(f"Processing {ticker}...")
                print(f"[ENGINE] Processing {ticker}...")
                success = _process_single_ticker(ticker)
                print(f"[ENGINE] {ticker} result: {success}")
                if not success:
                    continue

                # Update active ticker's detailed panels
                if ticker == active_ticker["value"] and ticker in ticker_cache:
                    _update_right_panel(ticker, ticker_cache[ticker])
                    _update_price_chart(ticker, ticker_cache[ticker])
                    try:
                        df = ticker_cache[ticker]["df"]
                        returns = df['log_return'].dropna().values
                        S0 = float(df['close'].iloc[-1])
                        mu = float(np.mean(returns))
                        sigma = float(np.std(returns))
                        paths = SimulationEngine.gbm_paths_single(S0, mu, sigma, N=50, T=30)
                        exp_loss = float(np.percentile(paths[-1,:], 5))
                        dpg.set_value("mc_paths",
                                      f"MC 30D Worst 5%: {format_price(ticker, exp_loss)}")
                    except Exception:
                        pass

                prev = float(risk_history[ticker][-2]) if len(risk_history[ticker])>1 else ticker_cache[ticker]["master_score"]
                vel = ticker_cache[ticker]["master_score"] - prev
                feats_df = ticker_cache[ticker].get("features_df", None)
                if feats_df is not None and len(feats_df) > 0:
                    lat = feats_df.iloc[-1]
                    vol_zscore = float((lat.get('volume_ratio', 1.0) - 1.0) * 2.0)
                    rsi_val = float(lat.get('rsi_14', 0.5) * 100)
                    bb_val = float(lat.get('bollinger_pctb', 0.5))
                    adx_val = float(lat.get('adx_14', 0.2) * 100)
                else:
                    vol_zscore, rsi_val, bb_val, adx_val = 0, 50, 0.5, 20

                alerts = SignalGenerator.check_alerts(
                    ticker, ticker_cache[ticker]["master_score"], vel,
                    vol_zscore, rsi_val, bb_val, adx_val,
                    False, 0, 0)
                for a in alerts:
                    log_msg(f"[{a['priority']}] {ticker}: {a['msg']}")

                if ticker == active_ticker["value"]:
                    ce = ticker_cache[ticker]
                    def _llm(t=ticker, rs=ce["master_score"], sig=ce["adv_signal"],
                             feats=ce["top_3_feats"][:], reg=ce.get("global_regime","BULL")):
                        try:
                            comm = llm_layer.get_market_commentary(t,rs,reg,sig,feats)
                            dpg.set_value("llm_commentary", comm)
                        except Exception:
                            pass
                    threading.Thread(target=_llm, daemon=True).start()

            except Exception as e:
                log_msg(f"Error [{ticker}]: {e}")

        # End-of-cycle: update analytical charts
        try:
            _update_radar_chart()
            _update_risk_timeline()
            _update_heatmap()
        except Exception as e:
            log_msg(f"Chart update error: {e}")

        log_msg(f"Cycle {cycle_count} complete. Next in 30s...")
        time.sleep(30)

# =============================================================================
# LAUNCH
# =============================================================================
threading.Thread(target=risk_engine_loop, daemon=True).start()

dpg.create_viewport(
    title=f"QuantBrain AI Risk Intelligence | {config.TOTAL_INSTRUMENTS} Instruments",
    width=1440, height=900, vsync=True)
dpg.setup_dearpygui()
dpg.show_viewport()
dpg.set_primary_window("MainWindow", True)

# ── Professional Dark Theme ──────────────────────────────────────────────────
with dpg.theme() as global_theme:
    with dpg.theme_component(dpg.mvAll):
        dpg.add_theme_color(dpg.mvThemeCol_WindowBg,      (14, 17, 23),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_ChildBg,        (20, 24, 33),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_Text,           (210, 215, 225), category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_Button,         (30, 35, 48),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,  (45, 52, 70),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonActive,   (55, 65, 88),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_FrameBg,        (25, 30, 42),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (35, 42, 58),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_Tab,            (30, 35, 48),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_TabHovered,     (50, 60, 82),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_TabActive,      (40, 80, 140), category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_Separator,      (40, 45, 58),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_Border,         (35, 40, 55),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_ScrollbarBg,    (18, 22, 30),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_ScrollbarGrab,  (50, 55, 70),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_PopupBg,        (22, 26, 36),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_Header,         (35, 42, 58),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered,  (45, 55, 75),  category=dpg.mvThemeCat_Core)
        dpg.add_theme_style(dpg.mvStyleVar_FrameRounding,  3, category=dpg.mvThemeCat_Core)
        dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 0, category=dpg.mvThemeCat_Core)
        dpg.add_theme_style(dpg.mvStyleVar_FramePadding,   6, 4, category=dpg.mvThemeCat_Core)
        dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing,    6, 3, category=dpg.mvThemeCat_Core)
dpg.bind_theme(global_theme)

dpg.start_dearpygui()
dpg.destroy_context()
