import numpy as np
import logging
import config

class RiskEngine:
    @staticmethod
    def calculate_master_score(features_dict, risk_score_ai):
        """
        Calculates the master risk score 0-100 based on the 6 components.
        features_dict contains current snapshot of required indicators.
        """
        components = {}
        
        # 1. Volatility
        vol_ratio = features_dict.get('vol_ratio', 1.0)
        vol_score = 0
        if vol_ratio >= 1.5:
            vol_score = 100
        elif vol_ratio >= 1.0:
            vol_score = 50 + (vol_ratio - 1.0) * 100 # map 1.0->50, 1.5->100
        elif vol_ratio >= 0.5:
            vol_score = (vol_ratio - 0.5) * 100 # map 0.5->0, 1.0->50
            
        components['volatility'] = min(max(vol_score, 0), 100)
        
        # 2. Volume Anomaly
        vol_z = features_dict.get('volume_zscore', 0)
        vol_anom_score = 0
        if vol_z >= 3:
            vol_anom_score = 100
        elif vol_z >= 2:
            vol_anom_score = 50 + (vol_z - 2) * 30
        elif vol_z >= 1:
            vol_anom_score = 20 + (vol_z - 1) * 30
            
        # condition: if price down and vol_z > 2, mult by 1.5
        if features_dict.get('price_down', False) and vol_z > 2:
            vol_anom_score *= 1.5
            
        components['volume'] = min(max(vol_anom_score, 0), 100)
        
        # 3. AI Risk
        components['ai_risk'] = risk_score_ai * 100
        
        # 4. Technical Extremes
        rsi = features_dict.get('rsi', 50)
        stoch = features_dict.get('stoch', 50)
        cci = features_dict.get('cci', 0)
        mfi = features_dict.get('mfi', 50)
        williams = features_dict.get('williams_r', -50)
        bb_pct = features_dict.get('bollinger_pctb', 0.5)
        
        flags = 0
        if rsi > 75 or rsi < 25: flags += 1
        if stoch > 85 or stoch < 15: flags += 1
        if cci > 150 or cci < -150: flags += 1
        if mfi > 85 or mfi < 15: flags += 1
        if williams > -10 or williams < -90: flags += 1
        if bb_pct > 1.0 or bb_pct < 0.0: flags += 1
        
        tech_score = (flags / 6.0) * 100
        components['technical'] = min(tech_score, 100)
        
        # 5. Momentum Deterioration
        adx = features_dict.get('adx', 20)
        mom_5 = features_dict.get('momentum_5', 0)
        mom_10 = features_dict.get('momentum_10', 0)
        
        # Compare short vs medium momentum
        mom_score = 50 # Base
        if mom_5 < mom_10 and mom_5 < 0:
            mom_score = 75 # Bearish momentum
        elif mom_5 < mom_10:
            mom_score = 60 # Deteriorating
        elif mom_5 > mom_10 and mom_5 > 0:
            mom_score = 25 # Bullish momentum
            
        if adx > 30:
            mom_score *= 1.2
            
        components['momentum'] = min(mom_score, 100)
        
        # 6. Correlation Stress
        corr_dev = features_dict.get('corr_dev', 0)
        corr_score = corr_dev * 25 + 50
        components['correlation'] = min(max(corr_score, 0), 100)
        
        # Total
        master_score = (
            config.W_VOLATILITY * components['volatility'] +
            config.W_VOLUME * components['volume'] +
            config.W_AI * components['ai_risk'] +
            config.W_TECHNICAL * components['technical'] +
            config.W_MOMENTUM * components['momentum'] +
            config.W_CORRELATION * components['correlation']
        )
        
        return min(max(master_score, 0), 100), components

    @staticmethod
    def calculate_var_cvar(returns, confidence=0.95):
        """Historical VaR and CVaR"""
        alpha = 1.0 - confidence
        var = -np.percentile(returns, alpha * 100)
        cvar = -np.mean(returns[returns < -var])
        return var, cvar

    @staticmethod
    def calculate_parametric_var(returns):
        """Parametric VaR (fastest, assumes normality)"""
        mu = np.mean(returns)
        sigma = np.std(returns)
        var_95 = -(mu - 1.645 * sigma)
        var_99 = -(mu - 2.326 * sigma)
        return var_95, var_99

    @staticmethod
    def calculate_sharpe_sortino(returns, risk_free_rate_annual=0.065):
        """Sharpe & Sortino Ratios (Live)"""
        rf_daily = risk_free_rate_annual / 252.0
        excess_returns = returns - rf_daily
        mean_adj_return = np.mean(excess_returns)
        
        # Sharpe
        std_dev = np.std(returns)
        sharpe = (mean_adj_return / std_dev) * np.sqrt(252) if std_dev > 0 else 0
        
        # Sortino
        downside_returns = excess_returns[excess_returns < 0]
        downside_dev = np.std(downside_returns) if len(downside_returns) > 0 else 1e-9
        sortino = (mean_adj_return / downside_dev) * np.sqrt(252)
        
        return sharpe, sortino

    @staticmethod
    def ewma_volatility(returns, lambda_val=0.94):
        """RiskMetrics EWMA Volatility"""
        variance = np.var(returns)
        for r in returns:
            variance = lambda_val * variance + (1 - lambda_val) * (r ** 2)
        return np.sqrt(variance)

    @staticmethod
    def kelly_criterion(prob_win, mean_win, mean_loss):
        if mean_loss == 0:
            return 0
        b = mean_win / abs(mean_loss)
        q = 1.0 - prob_win
        f_star = (prob_win * b - q) / b
        f_actual = f_star / 4.0 # Fractional kelly
        return max(min(f_actual, config.KELLY_MAX_POSITION), 0.0)

