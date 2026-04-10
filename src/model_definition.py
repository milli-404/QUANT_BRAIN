import tensorflow as tf
from tensorflow.keras import layers, Model

def build_cnn_lstm(input_shape=(60,48), n_classes=3):
    inp = tf.keras.Input(shape=input_shape, name='input')

    # ── CNN Block ─────────────────────────────────────────────────────────────
    x = layers.Conv1D(64,  3, padding='same', activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.2)(x)

    # ── LSTM Block ────────────────────────────────────────────────────────────
    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.LSTM(64,  return_sequences=True)(x)
    x = layers.Dropout(0.3)(x)

    # ── Attention Layer ──────────────────────────────────────────────────────
    attn_scores = layers.Dense(1, activation='tanh')(x)         # (batch, T, 1)
    attn_weights = layers.Softmax(axis=1)(attn_scores)           # (batch, T, 1)
    context = layers.Multiply()([x, attn_weights])               # weighted
    context = layers.Lambda(lambda z: tf.reduce_sum(z,axis=1))(context)  # sum

    # ── Dense Block ──────────────────────────────────────────────────────────
    x = layers.Dense(128, activation='relu')(context)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    # ── Dual Output Heads ────────────────────────────────────────────────────
    out_trend = layers.Dense(n_classes, activation='softmax', name='trend')(x)
    out_risk  = layers.Dense(n_classes, activation='softmax', name='risk')(x)

    model = Model(inputs=inp, outputs={'trend': out_trend, 'risk': out_risk})
    return model
