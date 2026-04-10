import asyncio
import json
import logging
import os
import traceback
import numpy as np

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

import config
from data_layer import fetcher
from processing_layer import DataProcessor
from features_layer import FeatureEngineer, NUM_FEATURES
from model_layer import QuantModel
from explainability_layer import Explainer
from risk_layer import RiskEngine
from signals_layer import SignalGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Quant Brain Risk Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
os.makedirs(os.path.join(FRONTEND_DIR, "css"), exist_ok=True)
os.makedirs(os.path.join(FRONTEND_DIR, "js"), exist_ok=True)

app.mount("/css", StaticFiles(directory=os.path.join(FRONTEND_DIR, "css")), name="css")
app.mount("/js", StaticFiles(directory=os.path.join(FRONTEND_DIR, "js")), name="js")

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception as e:
                logger.error(f"Error sending message: {e}")

manager = ConnectionManager()

# Global setup
logger.info(f"Instantiating AI Models... ({NUM_FEATURES} features)")
try:
    quant_model = QuantModel(seq_len=60, num_features=NUM_FEATURES)
    # Mock background data for SHAP Explainer
    dummy_background = np.random.randn(10, 60, NUM_FEATURES)
    explainer = Explainer(quant_model.model, dummy_background)
except Exception as e:
    logger.error(f"Model initialization failed: {e}")

TICKERS = config.ALL_TICKERS
risk_history = {t: [] for t in TICKERS}

@app.get("/")
async def get_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            logger.info(f"Received from UI: {data}")
    except WebSocketDisconnect:
        manager.disconnect(websocket)

async def risk_engine_loop():
    logger.info("Starting System Master Loop...")
    while True:
        for ticker in TICKERS:
            try:
                logger.info(f"Processing {ticker}...")
                df = fetcher.fetch_yfinance_data(ticker, period="1y", interval="1d")
                if df.empty or len(df) < 100:
                    logger.warning(f"Not enough data for {ticker}")
                    continue
                
                df = DataProcessor.calculate_returns(df)
                df = DataProcessor.handle_missing_data(df)
                features_df = FeatureEngineer.generate_features(df)
                
                if len(features_df) < 60:
                    continue
                    
                recent_60 = features_df.iloc[-60:].values
                X_input = np.expand_dims(recent_60, axis=0) # (1, 60, 48)
                
                # Model Inference
                mean_trend, mean_risk, mean_att, trend_uncertainty = quant_model.mc_dropout_predict(X_input, passes=5)
                p_up, p_down, p_sideways = mean_trend[0]
                p_low, p_med, p_high = mean_risk[0]
                
                ai_bullish_score = float(p_up - p_down)
                risk_score_ai = float(p_high*1.0 + p_med*0.5 + p_low*0.0)
                
                # Feature Mapping
                latest = features_df.iloc[-1].to_dict()
                mapped = {
                    'vol_ratio': latest.get('vol_ratio', 1.0),
                    'volume_zscore': (latest.get('volume_ratio', 1.0) - 1.0) * 2.0,
                    'price_down': latest.get('log_return', 0) < 0,
                    'rsi': latest.get('rsi_14', 0.5) * 100,
                    'stoch': latest.get('stoch_k', 0.5) * 100,
                    'cci': (latest.get('cci_20', 0.5) - 0.5) * 200,
                    'mfi': latest.get('mfi_14', 0.5) * 100,
                    'williams_r': (latest.get('williams_r', 0.5) * 100) - 100,
                    'bollinger_pctb': latest.get('bollinger_pctb', 0.5),
                    'adx': latest.get('adx_14', 0.2) * 100,
                    'corr_dev': 0
                }
                
                # Engine
                master_score, _ = RiskEngine.calculate_master_score(mapped, risk_score_ai)
                
                # Signal
                adv_signal, _ = SignalGenerator.generate_signal(
                    ai_bullish_score, mapped['rsi'], latest.get('macd_hist_norm', 0),
                    latest.get('natr_14', 0), mapped['bollinger_pctb'],
                    latest.get('volume_ratio', 1.0), latest.get('log_return', 0), master_score
                )
                
                # Quant Stats
                returns = df['log_return'].dropna().values
                if len(returns) > 10:
                    var95, cvar95 = RiskEngine.calculate_var_cvar(returns)
                    mean_win = np.mean(returns[returns > 0]) if len(returns[returns > 0]) > 0 else 0.01
                    mean_loss = np.mean(returns[returns < 0]) if len(returns[returns < 0]) > 0 else -0.01
                    kelly = RiskEngine.kelly_criterion(p_up, mean_win, mean_loss)
                else:
                    cvar95 = 0; kelly = 0
                    
                chart_data = [{"time": idx.strftime('%Y-%m-%d'), "value": float(row['close'])} for idx, row in df.iloc[-60:].iterrows()]
                
                # Alerts
                prev_score = float(risk_history[ticker][-1]) if len(risk_history[ticker]) > 0 else float(master_score)
                velocity = float(master_score) - prev_score
                risk_history[ticker].append(float(master_score))
                
                # Wait for SHAP to compute (can be slow so limiting strictly)
                pred_class = int(np.argmax(mean_risk[0]))
                try:
                    shap_info = explainer.explain(X_input, pred_class, is_trend=False)
                except Exception as shape:
                    logger.error(f"SHAP explanation bypassed: {shape}")
                
                # Send to UI
                payload = {
                    "type": "update",
                    "ticker": str(ticker),
                    "chartData": chart_data,
                    "riskScore": float(master_score),
                    "signal": str(adv_signal),
                    "confidence": int(np.max(mean_trend[0]) * 100),
                    "cvar": float(round(float(cvar95) * 100, 2)) if not np.isnan(cvar95) else 0.0,
                    "kelly": float(round(float(kelly) * 100, 2)) if not np.isnan(kelly) else 0.0
                }
                await manager.broadcast(json.dumps(payload))
                
                alerts = SignalGenerator.check_alerts(master_score, velocity, mapped['volume_zscore'], mapped['rsi'], mapped['bollinger_pctb'])
                for alert in alerts:
                    await manager.broadcast(json.dumps({
                        "type": "alert", 
                        "priority": alert['priority'], 
                        "message": f"{ticker}: {alert['msg']}"
                    }))
                    
            except Exception as e:
                logger.error(f"Error on {ticker}: {e}")
                traceback.print_exc()
                
        # Wait 30 seconds before next poll cycle
        await asyncio.sleep(30)

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(risk_engine_loop())

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
