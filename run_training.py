import os, sys, numpy as np, pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

# Add src to pythonpath so imports match user spec seamlessly
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_downloader   import download_all, ALL_TICKERS, RAW_DIR
from feature_engine    import compute_features
from label_generator   import generate_labels
from window_builder    import build_windows
from model_definition  import build_cnn_lstm

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.config.set_visible_devices([], 'GPU')      # CPU training on your i7

SAVE_PATH   = 'models/cnn_lstm_weights.h5'
EPOCHS      = 100
BATCH_SIZE  = 32
os.makedirs('models', exist_ok=True)

# ── 1. Download data (skips if cached) ────────────────────────────────────
print('=== STEP 1: Downloading data ===')
download_all()

# ── 2. Build combined dataset across all tickers ─────────────────────────
print('=== STEP 2: Building features ===')
all_X, all_y_trend, all_y_risk = [], [], []

for ticker in ALL_TICKERS:
    safe = ticker.replace('^','IDX_').replace('.','_')
    path = f'{RAW_DIR}/{safe}.parquet'
    if not os.path.exists(path): continue

    df = pd.read_parquet(path)
    if len(df) < 200: continue

    feats  = compute_features(df)
    labels = generate_labels(df, feats)
    X, yt, yr = build_windows(feats, labels)

    if len(X) > 0:
        all_X.append(X)
        all_y_trend.append(yt)
        all_y_risk.append(yr)
        print(f'  {ticker}: {len(X)} windows')

if not all_X:
    print("FATAL: No data windows built. Have you downloaded the data?")
    sys.exit(1)

X       = np.concatenate(all_X,       axis=0)
y_trend = np.concatenate(all_y_trend, axis=0)
y_risk  = np.concatenate(all_y_risk,  axis=0)
print(f'Total windows: {len(X):,}  Shape: {X.shape}')

# ── 3. Chronological train/val split ──────────────────────────────────────
n = len(X)
train_end = int(n * 0.70)
val_end   = int(n * 0.85)

# Safety check for small datasets testing
if train_end == 0 or val_end == train_end:
    print("WARNING: Dataset too small for 70/15/15 split. Proceeding with single split.")
    X_tr, X_va, X_te = X, X, X
    yt_tr, yt_va, yt_te = y_trend, y_trend, y_trend
    yr_tr, yr_va, yr_te = y_risk, y_risk, y_risk
else:
    X_tr, X_va, X_te  = X[:train_end],       X[train_end:val_end],       X[val_end:]
    yt_tr,yt_va,yt_te = y_trend[:train_end], y_trend[train_end:val_end], y_trend[val_end:]
    yr_tr,yr_va,yr_te = y_risk[:train_end],  y_risk[train_end:val_end],  y_risk[val_end:]

# ── 4. Class weights (handle imbalance) ───────────────────────────────────
def get_cw(y):
    classes = np.unique(y)
    if len(classes) == 0: return {0: 1.0, 1: 1.0, 2: 1.0}
    weights = compute_class_weight('balanced', classes=classes, y=y)
    return dict(zip(classes.astype(int), weights))

cw_trend = get_cw(yt_tr)
cw_risk  = get_cw(yr_tr)

# Convert class weights to per-sample weights since Keras multi-output models don't support class_weight dicts
sw_trend_tr = np.array([cw_trend[y] for y in yt_tr])
sw_risk_tr  = np.array([cw_risk[y]  for y in yr_tr])
sw_trend_va = np.array([cw_trend.get(y, 1.0) for y in yt_va])
sw_risk_va  = np.array([cw_risk.get(y, 1.0)  for y in yr_va])

print(f'Class weights trend: {cw_trend}  risk: {cw_risk}')

# ── 5. Build and compile model ────────────────────────────────────────────
print('=== STEP 3: Building model ===')
model = build_cnn_lstm(input_shape=(60, X.shape[2]))
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0),
    loss={'trend': 'sparse_categorical_crossentropy',
          'risk':  'sparse_categorical_crossentropy'},
    loss_weights={'trend': 0.60, 'risk': 0.40},
    metrics={'trend': 'accuracy', 'risk': 'accuracy'}
)
model.summary()

# ── 6. Callbacks ──────────────────────────────────────────────────────────
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6),
    tf.keras.callbacks.ModelCheckpoint(
        SAVE_PATH, monitor='val_loss', save_best_only=True, verbose=1)
]

# ── 7. Train ──────────────────────────────────────────────────────────────
print('=== STEP 4: Training (this takes 20-40 min on i7) ===')
history = model.fit(
    X_tr, {'trend': yt_tr, 'risk': yr_tr},
    sample_weight={'trend': sw_trend_tr, 'risk': sw_risk_tr},
    validation_data=(X_va, {'trend': yt_va, 'risk': yr_va}, {'trend': sw_trend_va, 'risk': sw_risk_va}),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# ── 8. Evaluate on test set ───────────────────────────────────────────────
print('=== STEP 5: Test set evaluation ===')
results = model.evaluate(X_te, {'trend': yt_te, 'risk': yr_te}, verbose=0)
print(f'Test combined loss: {results[0]:.3f}')
print(f'Test trend loss: {results[1]:.3f}')
print(f'Test risk loss: {results[2]:.3f}')
print(f'Test trend accuracy: {results[3]:.3f}')
print(f'Test risk  accuracy: {results[4]:.3f}')
print(f'Model saved to: {SAVE_PATH}')
