import numpy as np
import scipy.stats as stats
from hmmlearn import hmm
import config
import logging

# Suppress hmmlearn non-convergence warnings
logging.getLogger("hmmlearn").setLevel(logging.ERROR)


class SimulationEngine:
    @staticmethod
    def gbm_paths_single(S0, mu, sigma, N=config.MONTE_CARLO_N, T=config.SIM_HORIZON_DAYS, dt=config.GBM_DT):
        paths = np.zeros((T + 1, N))
        paths[0] = S0
        for t in range(1, T + 1):
            Z = np.random.standard_normal(N)
            paths[t] = paths[t - 1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
        return paths

    @staticmethod
    def student_t_paths_single(S0, mu, sigma, nu=config.STUDENT_T_NU_STRESS, N=config.MONTE_CARLO_N, T=config.SIM_HORIZON_DAYS, dt=config.GBM_DT):
        paths = np.zeros((T + 1, N))
        paths[0] = S0
        for t in range(1, T + 1):
            t_rv = stats.t.rvs(df=nu, size=N)
            paths[t] = paths[t - 1] * np.exp(mu * dt + sigma * np.sqrt(dt) * t_rv)
        return paths

    @staticmethod
    def hmm_regime_detect(returns, realized_vol):
        if len(returns) < 50:
            return "BULL"
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = hmm.GaussianHMM(
                    n_components=config.HMM_STATES,
                    covariance_type="full",
                    n_iter=100,
                    random_state=42,
                    verbose=False)
                X = np.column_stack([returns[-200:], realized_vol[-200:]])
                model.fit(X)
                hidden_states = model.predict(X)
            
            means = model.means_
            state0_bear = (means[0][0] < means[1][0]) and (means[0][1] > means[1][1])
            
            current_state = hidden_states[-1]
            if (state0_bear and current_state == 0) or (not state0_bear and current_state == 1):
                return "BEAR"
            return "BULL"
        except Exception:
            return "BULL"

    @staticmethod
    def correlated_paths(S0_arr, mu_arr, sigma_arr, corr_matrix, N=config.MONTE_CARLO_N, T=config.SIM_HORIZON_DAYS, dt=config.GBM_DT, use_student_t=False, nu=4):
        num_assets = len(S0_arr)
        # Ensure corr_matrix is semi-positive definite
        L = np.linalg.cholesky(corr_matrix)
        paths = np.zeros((T + 1, N, num_assets))
        paths[0] = S0_arr
        
        for t in range(1, T + 1):
            if use_student_t:
                Z_indep = stats.t.rvs(df=nu, size=(num_assets, N))
            else:
                Z_indep = np.random.standard_normal((num_assets, N))
                
            Z_corr = L @ Z_indep  # shape: (num_assets, N)
            
            for i in range(num_assets):
                if use_student_t:
                    paths[t, :, i] = paths[t - 1, :, i] * np.exp(mu_arr[i] * dt + sigma_arr[i] * np.sqrt(dt) * Z_corr[i])
                else:
                    paths[t, :, i] = paths[t - 1, :, i] * np.exp((mu_arr[i] - 0.5 * sigma_arr[i]**2) * dt + sigma_arr[i] * np.sqrt(dt) * Z_corr[i])
        return paths

    @staticmethod
    def run_multi_asset_scenario(scenario_name, S0_arr, mu_arr, sigma_arr, corr_matrix, tickers, N=config.MONTE_CARLO_N, T=config.SIM_HORIZON_DAYS, dt=config.GBM_DT):
        num_assets = len(S0_arr)
        price_shock = np.zeros(num_assets)
        vol_mult = np.ones(num_assets)
        use_student_t = False
        nu = 4
        
        adj_corr_matrix = np.copy(corr_matrix)
        
        if scenario_name == 'MARKET_CRASH':
            price_shock += -0.20
            vol_mult *= 2.5
            use_student_t = True
            adj_corr_matrix = np.full((num_assets, num_assets), 0.85)
            np.fill_diagonal(adj_corr_matrix, 1.0)
            
        elif scenario_name == 'FLASH_CRASH':
            price_shock += -0.10
            vol_mult *= 5.0
            
        elif scenario_name == 'RATE_HIKE':
            for i, t in enumerate(tickers):
                if t in config.SECTORS.get("Banking", []):
                    price_shock[i] = -0.05
                elif t in config.SECTORS.get("IT", []):
                    price_shock[i] = -0.03
                elif t in config.SECTORS.get("FMCG", []):
                    price_shock[i] = -0.01
                    
        elif scenario_name == 'LIQUIDITY_CRISIS':
            vol_mult *= 2.0
            
        elif scenario_name == 'BLACK_SWAN':
            price_shock += -0.30
            vol_mult *= 3.0
            use_student_t = True
            nu = 3
            adj_corr_matrix = np.full((num_assets, num_assets), 0.95)
            np.fill_diagonal(adj_corr_matrix, 1.0)
            
        elif scenario_name == 'BULL_RUN':
            price_shock += 0.15
            vol_mult *= 0.70
            
        elif scenario_name == 'SECTOR_CONTAGION':
            for i, t in enumerate(tickers):
                if t in config.SECTORS.get("Banking", []):
                    price_shock[i] = -0.15
                    
        # Apply shocks
        S0_adj = S0_arr * (1 + price_shock)
        sigma_adj = sigma_arr * vol_mult
        
        # Route to correlated paths
        paths = SimulationEngine.correlated_paths(S0_adj, mu_arr, sigma_adj, adj_corr_matrix, N=N, T=T, dt=dt, use_student_t=use_student_t, nu=nu)
            
        return SimulationEngine.aggregate_results(paths, S0_adj)

    @staticmethod
    def aggregate_results(paths, S0_arr):
        # paths: (T+1, N, num_assets)
        # S0_arr: (num_assets,)
        final_prices = paths[-1, :, :] # (N, num_assets)
        returns = (final_prices - S0_arr) / S0_arr # (N, num_assets)
        
        var_95 = -np.percentile(returns, 5, axis=0) # (num_assets,)
        cvar_95 = np.zeros_like(var_95)
        p_loss = np.zeros_like(var_95)
        
        for i in range(len(S0_arr)):
            asset_ret = returns[:, i]
            cvar_returns = asset_ret[asset_ret <= -var_95[i]]
            if len(cvar_returns) > 0:
                cvar_95[i] = -np.mean(cvar_returns)
            else:
                cvar_95[i] = var_95[i]
            p_loss[i] = np.sum(asset_ret < 0) / len(asset_ret)
            
        median_path = np.percentile(paths, 50, axis=1) # (T+1, num_assets)
        lower_5_path = np.percentile(paths, 5, axis=1)
        upper_95_path = np.percentile(paths, 95, axis=1)
        
        return {
            "median_path": median_path,
            "cone_lower": lower_5_path,
            "cone_upper": upper_95_path,
            "var_95": var_95,
            "cvar_95": cvar_95,
            "p_loss": p_loss
        }
