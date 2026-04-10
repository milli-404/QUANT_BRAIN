import numpy as np
import time
import config

class SignalGenerator:
    _alert_history = {} # Class-level state: (ticker, msg) -> timestamp
    @staticmethod
    def generate_signal(ai_signal, rsi, macd_hist, atr, bb_pct, volume_ratio, momentum_5, risk_score):
        """
        Combines AI trend prediction and technical flags to generate final advisory.
        """
        rsi_signal = (50 - rsi) / 50.0
        macd_signal = np.sign(macd_hist) * min(1.0, abs(macd_hist) / (atr + 1e-9))
        bb_signal = 0.5 - bb_pct
        volume_signal = np.sign(momentum_5) * min(1.0, volume_ratio / 3.0) 
        mom_signal = np.tanh(momentum_5 * 20)
        
        raw_signal = (0.30 * ai_signal + 
                      0.15 * rsi_signal + 
                      0.15 * macd_signal + 
                      0.10 * bb_signal + 
                      0.15 * volume_signal + 
                      0.15 * mom_signal)
                      
        risk_multiplier = 1.0 - (risk_score / 200.0)
        adjusted_signal = raw_signal * risk_multiplier
        
        if adjusted_signal > config.STRONG_BUY_THRESHOLD:
            return "STRONG BUY", adjusted_signal
        elif adjusted_signal > config.BUY_THRESHOLD:
            return "BUY", adjusted_signal
        elif adjusted_signal > config.SELL_THRESHOLD:
            return "HOLD", adjusted_signal
        elif adjusted_signal > config.STRONG_SELL_THRESHOLD:
            return "SELL", adjusted_signal
        else:
            return "STRONG SELL", adjusted_signal

    @staticmethod
    def check_alerts(ticker, risk_score, risk_velocity, vol_zscore, rsi, bb_bw, adx=0, macd_crossover=False, sector_risk=0, avg_corr=0):
        current_time = time.time()
        cooldown_seconds = config.ALERT_COOLDOWN_HOURS * 3600
        alerts = []
        raw_alerts = []
        
        if risk_score > 70:
            raw_alerts.append({"priority": "CRITICAL", "msg": "HIGH RISK ALERT — reduce exposure"})
        if risk_velocity > config.RISK_ESCALATION_TRIGGER:
            raw_alerts.append({"priority": "CRITICAL", "msg": "RAPID RISK ESCALATION"})
        if sector_risk > 75 or avg_corr > 0.85:
            raw_alerts.append({"priority": "CRITICAL", "msg": "SYSTEMIC STRESS DETECTED"})
        
        if vol_zscore > 3.0:
            raw_alerts.append({"priority": "WARNING", "msg": "EXTREME VOLUME SPIKE"})
        if rsi > 85 or rsi < 15:
            raw_alerts.append({"priority": "WARNING", "msg": "EXTREME OVERBOUGHT/OVERSOLD"})
        if bb_bw < 0.02:
            raw_alerts.append({"priority": "WARNING", "msg": "VOLATILITY SQUEEZE — BREAKOUT IMMINENT"})
            
        if risk_score < 30:
            raw_alerts.append({"priority": "INFO", "msg": "RISK NORMALIZED — conditions improving"})
        if adx > 30:
            raw_alerts.append({"priority": "INFO", "msg": "STRONG TREND EMERGING"})
        if macd_crossover:
            raw_alerts.append({"priority": "INFO", "msg": "TREND REVERSAL SIGNAL"})
            
        for alert in raw_alerts:
            msg = alert["msg"]
            key = (ticker, msg)
            last_time = SignalGenerator._alert_history.get(key, 0)
            if current_time - last_time > cooldown_seconds:
                SignalGenerator._alert_history[key] = current_time
                alerts.append(alert)
                
        return alerts
