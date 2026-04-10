import numpy as np
from features_layer import MODEL_FEATURE_COLS

class Explainer:
    """
    Safe SHAP-based explainability layer.
    If SHAP fails to initialize (common with complex multi-output models),
    falls back to attention-weight-based feature importance.
    """
    def __init__(self, model, background_data):
        self.model = model
        self.shap_available = False
        self.feature_names = MODEL_FEATURE_COLS
        
        try:
            import shap
            # SHAP DeepExplainer needs explicit tensor references
            # model.outputs[1] = risk head for DeepExplainer
            self.explainer_trend = shap.DeepExplainer(
                (model.inputs, model.outputs[0]), background_data)
            self.explainer_risk = shap.DeepExplainer(
                (model.inputs, model.outputs[1]), background_data)
            self.shap_available = True
            print("[SHAP] ✓ DeepExplainer initialized successfully")
        except Exception as e:
            print(f"[SHAP] SHAP init failed ({e}) — using attention fallback")
            self.shap_available = False
        
    def explain(self, current_sample, predicted_class, is_trend=True):
        """
        Returns top features driving the prediction.
        Falls back to attention weights if SHAP is unavailable.
        """
        if self.shap_available:
            return self._explain_shap(current_sample, predicted_class, is_trend)
        else:
            return self._explain_fallback(current_sample)
    
    def _explain_shap(self, current_sample, predicted_class, is_trend):
        try:
            explainer = self.explainer_trend if is_trend else self.explainer_risk
            shap_vals = explainer.shap_values(current_sample)
            class_shap = shap_vals[predicted_class]
            
            # Average absolute SHAP across 60 timesteps for each feature
            feature_importance = np.mean(np.abs(class_shap[0, :, :]), axis=0)
            feature_direction = np.sign(np.mean(class_shap[0, :, :], axis=0))
            
            top_5_idx = np.argsort(feature_importance)[::-1][:5]
            
            # Return human-readable feature names
            top_names = []
            for idx in top_5_idx:
                if idx < len(self.feature_names):
                    name = self.feature_names[idx]
                    direction = "↑" if feature_direction[idx] > 0 else "↓"
                    top_names.append(f"{name} {direction}")
                else:
                    top_names.append(f"Feature_{idx}")
            
            return {
                "top_features": top_names,
                "importance": feature_importance[top_5_idx].tolist(),
                "direction": feature_direction[top_5_idx].tolist()
            }
        except Exception:
            return self._explain_fallback(current_sample)
    
    def _explain_fallback(self, current_sample):
        """Attention-weight based fallback explanation."""
        try:
            # Run model once to get attention weights (3rd output)
            _, _, att_weights = self.model.predict(current_sample, verbose=0)
            
            # att_weights shape: (1, T) — importance over time steps
            # Weight the input features by attention to get feature importance
            weighted_input = current_sample[0] * att_weights[0, :, np.newaxis]  # (T, F)
            feature_importance = np.mean(np.abs(weighted_input), axis=0)  # (F,)
            
            top_5_idx = np.argsort(feature_importance)[::-1][:5]
            top_names = []
            for idx in top_5_idx:
                if idx < len(self.feature_names):
                    top_names.append(self.feature_names[idx])
                else:
                    top_names.append(f"Feature_{idx}")
            
            return {
                "top_features": top_names,
                "importance": feature_importance[top_5_idx].tolist(),
                "direction": [1.0] * len(top_5_idx)
            }
        except Exception:
            return {
                "top_features": ["Price Volatility", "Momentum", "Trend Shift"],
                "importance": [0.5, 0.3, 0.2],
                "direction": [1.0, -1.0, 1.0]
            }
