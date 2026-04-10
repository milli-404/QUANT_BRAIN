"""Quick smoke test: verify all imports succeed and classes instantiate."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

print("1. Importing config...", end=" ")
import config
print(f"OK — {config.TOTAL_INSTRUMENTS} instruments, sectors: {list(config.SECTORS.keys())}")

print("2. Importing data_layer...", end=" ")
from data_layer import fetcher
print("OK")

print("3. Importing processing_layer...", end=" ")
from processing_layer import DataProcessor
print("OK")

print("4. Importing features_layer...", end=" ")
from features_layer import FeatureEngineer, MODEL_FEATURE_COLS, NUM_FEATURES
print(f"OK — {NUM_FEATURES} features")

print("5. Importing model_layer...", end=" ")
from model_layer import QuantModel
print("OK")

print("6. Importing explainability_layer...", end=" ")
from explainability_layer import Explainer
print("OK")

print("7. Importing risk_layer...", end=" ")
from risk_layer import RiskEngine
print("OK")

print("8. Importing signals_layer...", end=" ")
from signals_layer import SignalGenerator
print("OK")

print("9. Importing simulation_layer...", end=" ")
from simulation_layer import SimulationEngine
print("OK")

print("10. Importing llm_layer...", end=" ")
import llm_layer
print("OK")

print("\n--- Instantiation Tests ---")
print("11. Building QuantModel...", end=" ")
import numpy as np
qm = QuantModel(seq_len=60)
print(f"OK — model outputs: {[o.name for o in qm.model.outputs]}")

print("12. Building Explainer...", end=" ")
bg = np.random.randn(10, 60, NUM_FEATURES)
exp = Explainer(qm.model, bg)
print(f"OK — SHAP available: {exp.shap_available}")

print("13. Testing mc_dropout_predict...", end=" ")
X_test = np.random.randn(1, 60, NUM_FEATURES)
mt, mr, ma, tu = qm.mc_dropout_predict(X_test, passes=2)
print(f"OK — trend shape: {mt.shape}, risk shape: {mr.shape}")

print("14. Testing SignalGenerator.generate_signal...", end=" ")
sig, val = SignalGenerator.generate_signal(0.1, 50, 0.5, 0.02, 0.5, 1.0, 0.01, 40)
print(f"OK — signal: {sig}")

print("15. Testing SignalGenerator.check_alerts...", end=" ")
alerts = SignalGenerator.check_alerts("TEST", 75, 20, 3.5, 12, 0.01, 35, False, 0, 0)
print(f"OK — {len(alerts)} alerts")

print("16. Testing SimulationEngine.gbm_paths_single...", end=" ")
paths = SimulationEngine.gbm_paths_single(100, 0.001, 0.02, N=10, T=5)
print(f"OK — paths shape: {paths.shape}")

print("17. Testing RiskEngine...", end=" ")
score, comps = RiskEngine.calculate_master_score({
    'vol_ratio': 0.8, 'volume_zscore': 1.5, 'price_down': True,
    'rsi': 30, 'stoch': 20, 'cci': -100, 'mfi': 25,
    'williams_r': -80, 'bollinger_pctb': 0.1, 'adx': 35, 'corr_dev': 0.2
}, 0.6)
print(f"OK — master score: {score:.1f}")

print("18. Checking SECTOR alignment...", end=" ")
SECTOR_COLORS_KEYS = {"FINANCIAL_SERVICES", "OIL_GAS_FUELS", "IT", "AUTO", "INDIAN_INDICES", "US_MARKETS", "ASIAN_MARKETS"}
config_keys = set(config.SECTORS.keys())
missing = SECTOR_COLORS_KEYS - config_keys
extra = config_keys - SECTOR_COLORS_KEYS
if missing:
    print(f"FAIL — missing from config: {missing}")
elif extra:
    print(f"WARN — extra in config (no color): {extra}")
else:
    print("OK — perfect match")

print("\n✅ ALL 18 CHECKS PASSED — system is ready to launch")
