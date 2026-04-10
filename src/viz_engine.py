import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import seaborn as sns
import mplfinance as mpf
from matplotlib.backends.backend_agg import FigureCanvasAgg
import dearpygui.dearpygui as dpg

SECTOR_COLORS = {
    'Financial': '#1B4F8A',  'Oil_Gas': '#7A3500',  'IT':    '#3D1A6B',
    'Auto':      '#0E6B6B',  'Indices': '#1A5C2E',  'US':    '#8B1A1A',
    'Asia':      '#B8860B',
}

SECTOR_MAP = {
    'HDFCBANK.NS':'Financial','ICICIBANK.NS':'Financial','SBIN.NS':'Financial',
    'KOTAKBANK.NS':'Financial','AXISBANK.NS':'Financial',
    'BAJFINANCE.NS':'Financial','CHOLAFIN.NS':'Financial',
    'RELIANCE.NS':'Oil_Gas','ONGC.NS':'Oil_Gas','IOC.NS':'Oil_Gas',
    'BPCL.NS':'Oil_Gas','GAIL.NS':'Oil_Gas','PETRONET.NS':'Oil_Gas','IGL.NS':'Oil_Gas',
    'TCS.NS':'IT','INFY.NS':'IT','WIPRO.NS':'IT','HCLTECH.NS':'IT',
    'TECHM.NS':'IT','LTIM.NS':'IT','PERSISTENT.NS':'IT',
    'TATAMOTORS.NS':'Auto','M&M.NS':'Auto','MARUTI.NS':'Auto',
    'BAJAJ-AUTO.NS':'Auto','HEROMOTOCO.NS':'Auto','EICHERMOT.NS':'Auto','TVSMOTOR.NS':'Auto',
    '^NSEI':'Indices','^BSESN':'Indices','^NSEBANK':'Indices',
    '^NSEIT':'Indices','^CNXAUTO':'Indices','^CNXFMCG':'Indices','^CNXPHARMA':'Indices',
    '^GSPC':'US','^IXIC':'US','^DJI':'US','DX-Y.NYB':'US','^TNX':'US','GC=F':'US','BZ=F':'US',
    '000001.SS':'Asia','000300.SS':'Asia','^N225':'Asia',
    '^HSI':'Asia','^STI':'Asia','^AXJO':'Asia','^KS11':'Asia',
}

def risk_to_color(score: float) -> str:
    """Map 0-100 risk score to hex color"""
    if score < 40:  return '#27AE60'   # green
    if score < 70:  return '#F39C12'   # amber
    return '#E74C3C'                   # red

# ── Shared utility used by ALL chart functions ───────────────────────────────
def _fig_to_rgba(fig) -> np.ndarray:
    """Convert matplotlib figure to (H, W, 4) uint8 RGBA array for Dear PyGui"""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = canvas.buffer_rgba()
    w, h = canvas.get_width_height()
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
    plt.close(fig)
    return arr

def display_chart_in_dpg(img_array: np.ndarray, tag: str):
    """Load numpy array as a Dear PyGui texture and display it"""
    h, w, _ = img_array.shape
    flat = img_array.flatten().astype(float) / 255.0
    if dpg.does_alias_exist(tag):
        dpg.delete_item(tag)
    with dpg.texture_registry():
        dpg.add_raw_texture(width=w, height=h, default_value=flat, tag=tag, format=dpg.mvFormat_Float_rgba)
    dpg.add_image(tag)

# ── Chart 1: Dynamic Network Contagion Web ──────────────────────────────────────
def render_network_web(risk_scores: dict, corr_matrix: pd.DataFrame) -> np.ndarray:
    G = nx.Graph()

    # Add nodes
    for ticker, score in risk_scores.items():
        G.add_node(ticker,
            color  = risk_to_color(score),
            sector = SECTOR_MAP.get(ticker, 'Other'),
            score  = score)

    # Add edges — only where correlation > 0.5
    tickers = list(risk_scores.keys())
    for i in range(len(tickers)):
        for j in range(i+1, len(tickers)):
            t1, t2 = tickers[i], tickers[j]
            if t1 in corr_matrix.index and t2 in corr_matrix.columns:
                rho = corr_matrix.loc[t1, t2]
                if rho > 0.5:
                    G.add_edge(t1, t2, weight=rho)

    # Layout — sector-clustered spring layout
    pos = nx.spring_layout(G, k=2.5, seed=42, weight='weight')

    # Draw
    fig, ax = plt.subplots(figsize=(14, 10), facecolor='#0D1F3C')
    ax.set_facecolor('#0D1F3C')

    node_colors  = [G.nodes[n]['color'] for n in G.nodes]
    edge_widths  = [G[u][v]['weight'] * 3 for u,v in G.edges]
    node_labels  = {n: f"{n.replace('.NS','')}\n{G.nodes[n]['score']:.0f}" for n in G.nodes}

    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.4,
        width=edge_widths, edge_color='#4A90D9')
    nx.draw_networkx_nodes(G, pos, ax=ax,
        node_color=node_colors, node_size=600, alpha=0.95)
    nx.draw_networkx_labels(G, pos, labels=node_labels, ax=ax,
        font_size=7, font_color='white', font_weight='bold')

    # Sector legend
    patches = [mpatches.Patch(color=v, label=k) for k,v in SECTOR_COLORS.items()]
    ax.legend(handles=patches, loc='lower left',
              facecolor='#1C2533', labelcolor='white', fontsize=8)
    ax.set_title('Live Contagion Network', color='white', fontsize=14)
    plt.tight_layout()
    return _fig_to_rgba(fig)

# ── Chart 2: Live Risk Score Timeline ──────────────────────────────────────────
HISTORY_LEN = 180   # 180 data points = 30 min at 10-second updates
risk_history = {} # Will be populated dynamically by the application

def render_risk_timeline(sector_tickers: list):
    # Setup history buffer if not exists
    for t in sector_tickers:
        if t not in risk_history:
            risk_history[t] = [50.0]*HISTORY_LEN
            
    with dpg.plot(label='Risk Score Timeline', height=400, width=-1):
        dpg.add_plot_axis(dpg.mvXAxis, label='Time (last 30 min)')
        with dpg.plot_axis(dpg.mvYAxis, label='Risk Score', tag='risk_yax'):
            dpg.set_axis_limits('risk_yax', 0, 100)

            # Colored zone bands (background shading)
            dpg.add_shade_series([0,HISTORY_LEN],[40,40],[0,0],   # green zone
                label='Low', tag='zone_low')
            dpg.add_shade_series([0,HISTORY_LEN],[70,70],[40,40], # amber zone
                label='Moderate', tag='zone_mid')
            dpg.add_shade_series([0,HISTORY_LEN],[100,100],[70,70],# red zone
                label='High', tag='zone_high')

            # One line per ticker in the sector
            for ticker in sector_tickers:
                dpg.add_line_series(
                    list(range(HISTORY_LEN)),
                    risk_history[ticker],
                    label=ticker.replace('.NS',''),
                    tag=f'risk_line_{ticker}')

# ── Chart 3: Sector Heatmap ──────────────────────────────────────────────────
def render_sector_heatmap(risk_scores: dict) -> np.ndarray:
    sectors = {
        'Financial': ['HDFCBANK','ICICIBANK','SBIN','KOTAKBANK','AXISBANK','BAJFINANCE','CHOLAFIN'],
        'Oil & Gas':  ['RELIANCE','ONGC','IOC','BPCL','GAIL','PETRONET','IGL'],
        'IT':         ['TCS','INFY','WIPRO','HCLTECH','TECHM','LTIM','PERSISTENT'],
        'Auto':       ['TATAMOTORS','M&M','MARUTI','BAJAJ-AUTO','HEROMOTOCO','EICHERMOT','TVSMOTOR'],
        'Indices':    ['NSEI','BSESN','NSEBANK','NSEIT','CNXAUTO','CNXFMCG','CNXPHARMA'],
        'US Macro':   ['GSPC','IXIC','DJI','DXY','TNX','GOLD','OIL'],
        'Asia':       ['SHANGHAI','CSI300','NIKKEI','HSI','STI','ASX200','KOSPI'],
    }
    grid  = []
    ylabels = list(sectors.keys())
    xlabels = list(sectors.values())[0]   # assume same width
    for sec, tickers in sectors.items():
        # yfinance tickers might have suffix .NS missing from dict keys here, need robust get
        row = []
        for t in tickers:
            score = risk_scores.get(t, risk_scores.get(f"{t}.NS", 50))
            row.append(score)
        grid.append(row)

    cmap = mcolors.LinearSegmentedColormap.from_list('risk',
        ['#27AE60','#F39C12','#E74C3C'])

    fig, ax = plt.subplots(figsize=(12, 6), facecolor='#0D1F3C')
    ax.set_facecolor('#0D1F3C')
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect='auto')
    ax.set_xticks(range(7));  ax.set_xticklabels(xlabels, color='white', rotation=30, fontsize=8)
    ax.set_yticks(range(7));  ax.set_yticklabels(ylabels, color='white', fontsize=9)
    # Add score text inside each cell
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f'{grid[i][j]:.0f}', ha='center', va='center',
                    color='white', fontsize=8, fontweight='bold')
    ax.set_title('Sector Risk Heatmap', color='white', fontsize=13)
    plt.colorbar(im, ax=ax, label='Risk Score')
    plt.tight_layout()
    return _fig_to_rgba(fig)

# ── Chart 4: Rolling Correlation Matrix ──────────────────────────────────────
def render_correlation_matrix(returns_df: pd.DataFrame, title: str) -> np.ndarray:
    corr = returns_df.rolling(60).corr().iloc[-len(returns_df.columns):]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # upper triangle only

    fig, ax = plt.subplots(figsize=(10, 8), facecolor='#0D1F3C')
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                vmin=-1, vmax=1, ax=ax, linewidths=0.5,
                annot_kws={'size': 8, 'color': 'white'})
    ax.set_title(f'60d Rolling Correlation — {title}', color='white')
    ax.tick_params(colors='white')
    plt.tight_layout()
    return _fig_to_rgba(fig)

# ── Chart 5: SHAP Feature Importance Bar Chart ──────────────────────────────
def render_shap_bar(shap_values: np.ndarray, feature_names: list,
                    predicted_class: str) -> np.ndarray:
    importance = np.mean(np.abs(shap_values), axis=0)
    direction  = np.sign(np.mean(shap_values, axis=0))
    top15_idx  = np.argsort(importance)[::-1][:15]

    fig, ax = plt.subplots(figsize=(10, 7), facecolor='#0D1F3C')
    ax.set_facecolor('#1C2533')
    colors = ['#E74C3C' if direction[i]>0 else '#27AE60' for i in top15_idx]
    bars   = ax.barh([feature_names[i] for i in top15_idx],
                     [importance[i]*direction[i] for i in top15_idx],
                     color=colors, height=0.7)
    ax.axvline(0, color='white', linewidth=0.8)
    ax.set_xlabel('SHAP Impact', color='white')
    ax.set_title(f'Feature Attribution — Prediction: {predicted_class}', color='white')
    ax.tick_params(colors='white')
    plt.tight_layout()
    return _fig_to_rgba(fig)

# ── Chart 6: Monte Carlo Simulation Cone ──────────────────────────────────────
def render_monte_carlo(hist_prices: np.ndarray, sim_paths: np.ndarray,
                       ticker: str, scenario: str) -> np.ndarray:
    median = np.percentile(sim_paths, 50, axis=0)
    lo5    = np.percentile(sim_paths, 5,  axis=0)
    hi95   = np.percentile(sim_paths, 95, axis=0)
    lo25   = np.percentile(sim_paths, 25, axis=0)
    hi75   = np.percentile(sim_paths, 75, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14,6),
                                   facecolor='#0D1F3C', gridspec_kw={'width_ratios':[3,1]})
    for ax in [ax1, ax2]: ax.set_facecolor('#1C2533')

    # ── Left: Price cone ───────────────────────────────────────────────────
    hist_x = np.arange(-len(hist_prices), 0)
    sim_x  = np.arange(0, len(median))
    ax1.plot(hist_x, hist_prices, color='#4A90D9', linewidth=1.5, label='Historical')
    ax1.fill_between(sim_x, lo5, hi95, alpha=0.2, color='#E74C3C', label='5%-95%')
    ax1.fill_between(sim_x, lo25, hi75, alpha=0.3, color='#F39C12', label='25%-75%')
    ax1.plot(sim_x, median, color='white', linewidth=1.5, label='Median path')
    ax1.axvline(0, color='yellow', linewidth=1, linestyle='--', label='Today')
    ax1.set_title(f'{ticker} — {scenario}  (N={sim_paths.shape[0]} paths)', color='white')
    ax1.tick_params(colors='white', labelcolor='white')
    # Use legend facecolor manually due to older matplotlib support in some environments
    leg = ax1.legend(loc='upper left', fontsize=8)
    leg.get_frame().set_facecolor('#1C2533')

    # ── Right: Return distribution ─────────────────────────────────────────
    final_returns = (sim_paths[:,-1] - sim_paths[:,0]) / sim_paths[:,0]
    ax2.hist(final_returns, bins=60, orientation='horizontal',
             color='#4A90D9', alpha=0.8, edgecolor='none')
    var95 = np.percentile(final_returns, 5)
    ax2.axhline(var95, color='#E74C3C', linewidth=1.5,
                label=f'VaR95: {var95:.1%}')
    ax2.set_title('30d Return Dist.', color='white', fontsize=10)
    ax2.tick_params(colors='white', labelcolor='white')
    leg2 = ax2.legend(loc='lower left', fontsize=8)
    leg2.get_frame().set_facecolor('#1C2533')
    
    plt.tight_layout()
    return _fig_to_rgba(fig)

# ── Chart 7: Model Training History ───────────────────────────────────────────
def render_training_history(history_dict: dict) -> np.ndarray:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor='#0D1F3C')
    plots = [
        ('loss',         'Combined Loss'),
        ('trend_accuracy','Trend Accuracy'),
        ('risk_accuracy', 'Risk Accuracy'),
        ('lr',           'Learning Rate'),
    ]
    for ax, (key, title) in zip(axes.flat, plots):
        ax.set_facecolor('#1C2533')
        if key in history_dict:
            ax.plot(history_dict[key],         color='#4A90D9', label='Train')
        val_key = f'val_{key}'
        if val_key in history_dict:
            ax.plot(history_dict[val_key], color='#F39C12', label='Val', linestyle='--')
        ax.set_title(title, color='white', fontsize=10)
        ax.tick_params(colors='white')
        ax.legend(facecolor='#1C2533', labelcolor='white', fontsize=8)
        ax.grid(True, alpha=0.15)
    fig.suptitle('CNN-LSTM Training History', color='white', fontsize=13)
    plt.tight_layout()
    return _fig_to_rgba(fig)

# ── Chart 8: RSI / MACD Divergence Chart ──────────────────────────────────────
def render_divergence_chart(df: pd.DataFrame, features: pd.DataFrame, ticker: str) -> np.ndarray:
    last90 = df.tail(90).copy()
    feat90 = features.tail(90)

    rsi  = feat90['rsi_14'] * 100
    macd = feat90['macd_hist']

    apds = [
        mpf.make_addplot(rsi, panel=1, color='#4A90D9', ylabel='RSI'),
        mpf.make_addplot([70]*len(last90), panel=1, color='#E74C3C', linestyle='--'),
        mpf.make_addplot([30]*len(last90), panel=1, color='#27AE60', linestyle='--'),
        mpf.make_addplot(macd, panel=2, type='bar', color='#F39C12', ylabel='MACD Hist'),
    ]
    
    # We must intercept mpf inside our own figure to extract RGB
    fig, axes = mpf.plot(last90, type='candle', addplot=apds, returnfig=True,
        style='nightclouds', title=f'{ticker} — RSI / MACD Divergence',
        figsize=(12,9), panel_ratios=(3,1,1))
    return _fig_to_rgba(fig)

# ── Chart 9: Sector Risk Comparison Bar ──────────────────────────────────────
def render_sector_comparison(risk_scores: dict) -> np.ndarray:
    sector_data = {}
    for ticker, score in risk_scores.items():
        sec = SECTOR_MAP.get(ticker, 'Other')
        sector_data.setdefault(sec, []).append((ticker, score))

    fig, ax = plt.subplots(figsize=(12, 7), facecolor='#0D1F3C')
    ax.set_facecolor('#1C2533')

    sectors = list(sector_data.keys())
    avg_scores = [np.mean([s for _,s in sector_data[sec]]) for sec in sectors]
    colors = [risk_to_color(s) for s in avg_scores]

    bars = ax.barh(sectors, avg_scores, color=colors, height=0.5, alpha=0.8)

    # Overlay individual stock dots
    for yi, sec in enumerate(sectors):
        for ticker, score in sector_data[sec]:
            ax.scatter(score, yi, color='white', s=30, zorder=5, alpha=0.7)
            ax.annotate(ticker.replace('.NS',''), (score, yi),
                        xytext=(2,3), textcoords='offset points',
                        fontsize=6, color='white')

    ax.axvline(40, color='#27AE60', linewidth=1, linestyle=':', alpha=0.7)
    ax.axvline(70, color='#E74C3C', linewidth=1, linestyle=':', alpha=0.7)
    ax.set_xlabel('Risk Score (0-100)', color='white')
    ax.set_title('Sector Risk Comparison', color='white', fontsize=13)
    ax.tick_params(colors='white')
    ax.set_xlim(0, 100)
    plt.tight_layout()
    return _fig_to_rgba(fig)
