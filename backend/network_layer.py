import numpy as np
import config

class ContagionNetwork:
    @staticmethod
    def construct_adjacency(correlation_matrix):
        """
        A[i][j] = max(0, corr)
        """
        A = np.maximum(0, correlation_matrix)
        np.fill_diagonal(A, 0)
        A_thresh = np.where(A > config.CORR_THRESHOLD, A, 0)
        return A, A_thresh
        
    @staticmethod
    def propagate_risk(A, initial_risk, is_bear_regime=False):
        """
        Iterative risk propagation.
        """
        N = len(initial_risk)
        systemic_risk = np.array(initial_risk, dtype=float)
        
        own_weight = config.BEAR_PROPAGATION_OWN if is_bear_regime else config.PROPAGATION_OWN_WEIGHT
        peer_weight = config.BEAR_PROPAGATION_PEER if is_bear_regime else config.PROPAGATION_PEER_WEIGHT
        
        for iteration in range(config.MAX_PROPAGATION_ITER):
            delta = 0
            new_sys_risk = np.copy(systemic_risk)
            for j in range(N):
                incoming = 0
                connections = 0
                for i in range(N):
                    if A[i][j] > 0:
                        incoming += A[i][j] * systemic_risk[i] * config.PROPAGATION_DECAY
                        connections += 1
                        
                propagated = incoming / connections if connections > 0 else 0
                new_risk = own_weight * initial_risk[j] + peer_weight * propagated
                new_risk = min(100, max(0, new_risk))
                
                delta = max(delta, abs(new_risk - systemic_risk[j]))
                new_sys_risk[j] = new_risk
                
            systemic_risk = new_sys_risk
            if delta < config.CONVERGENCE_THRESHOLD:
                break
                
        return systemic_risk

    @staticmethod
    def network_centrality(A, A_thresh, risk_scores):
        N = len(risk_scores)
        if N <= 1:
            return np.zeros(N), np.zeros(N), np.zeros(N)
            
        DC = np.sum(A_thresh, axis=1) / (N - 1)
        WC = np.sum(A, axis=1) / (N - 1)
        
        RWC = np.zeros(N)
        for i in range(N):
            denom = np.sum(A[i])
            RWC[i] = np.sum(A[i] * risk_scores) / denom if denom > 0 else 0
            
        return DC, WC, RWC

    @staticmethod
    def sector_aggregation(systemic_risks, all_tickers, market_caps=None):
        sector_risks = {}
        sector_contagion = {}
        
        # Determine the index for each ticker
        ticker_to_idx = {t: i for i, t in enumerate(all_tickers)}
        
        for sector, tickers in config.SECTORS.items():
            valid_indices = [ticker_to_idx[t] for t in tickers if t in ticker_to_idx]
            if not valid_indices:
                continue
                
            sec_risks = systemic_risks[valid_indices]
            
            if market_caps is not None:
                sec_caps = market_caps[valid_indices]
                total_cap = np.sum(sec_caps)
                if total_cap > 0:
                    weights = sec_caps / total_cap
                    avg_risk = np.sum(sec_risks * weights)
                else:
                    avg_risk = np.mean(sec_risks)
            else:
                avg_risk = np.mean(sec_risks)
                
            sector_risks[sector] = avg_risk
            sector_contagion[sector] = np.max(sec_risks) - np.min(sec_risks)
            
        return sector_risks, sector_contagion
