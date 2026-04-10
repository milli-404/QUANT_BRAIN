from viz_engine import (
    render_network_web,
    render_risk_timeline,
    render_sector_heatmap,
    render_correlation_matrix,
    render_shap_bar,
    render_monte_carlo,
    render_training_history,
    render_divergence_chart,
    render_sector_comparison
)

CHART_TYPES = {
    # ── DYNAMIC (live-updating) ──────────────────────────────────────────────
    'Network Contagion Web':     render_network_web,
    'Live Risk Score Timeline':  render_risk_timeline,
    'Sector Heatmap':            render_sector_heatmap,
    # ── STATIC ANALYSIS (on-demand) ─────────────────────────────────────────
    'Correlation Matrix':        render_correlation_matrix,
    'SHAP Feature Importance':   render_shap_bar,
    'Monte Carlo Cone':          render_monte_carlo,
    'Model Training History':    render_training_history,
    'RSI / MACD Divergence':     render_divergence_chart,
    # ── MULTI-SECTOR ─────────────────────────────────────────────────────────
    'Sector Risk Comparison':    render_sector_comparison,
}
