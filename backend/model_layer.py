import os
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, MaxPooling1D, Dropout, LSTM, Dense, Layer
import tensorflow.keras.backend as K
import numpy as np
from features_layer import NUM_FEATURES

class TemporalAttention(Layer):
    def __init__(self, **kwargs):
        super(TemporalAttention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight', shape=(input_shape[-1], input_shape[-1]), initializer='glorot_uniform', trainable=True)
        self.b = self.add_weight(name='attention_bias', shape=(input_shape[-1],), initializer='zeros', trainable=True)
        self.v = self.add_weight(name='attention_v', shape=(input_shape[-1], 1), initializer='glorot_uniform', trainable=True)
        super(TemporalAttention, self).build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        e = K.dot(e, self.v)
        e = K.squeeze(e, axis=-1)
        alpha = K.softmax(e)
        
        alpha_expanded = K.expand_dims(alpha, axis=-1)
        context = K.sum(x * alpha_expanded, axis=1)
        return context, alpha

class QuantModel:
    def __init__(self, seq_len=60, num_features=None):
        self.seq_len = seq_len
        self.num_features = num_features if num_features is not None else NUM_FEATURES
        self.model = self.build_model()
        self._try_load_trained_weights()
        
    def build_model(self):
        inputs = Input(shape=(self.seq_len, self.num_features))
        
        # CNN Block
        x = Conv1D(64, kernel_size=3, padding='same', activation='relu')(inputs)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x, training=True)
        
        x = Conv1D(128, kernel_size=5, padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        x = MaxPooling1D(pool_size=2)(x)
        
        # LSTM Block
        x = LSTM(128, return_sequences=True)(x)
        x = Dropout(0.3)(x, training=True)
        x = LSTM(64, return_sequences=True)(x)
        x = Dropout(0.3)(x, training=True)
        
        # Attention Layer
        context_vector, attention_weights = TemporalAttention()(x)
        
        # Dense Block
        d = Dense(128, activation='relu')(context_vector)
        d = BatchNormalization()(d)
        d = Dropout(0.4)(d, training=True)
        d = Dense(64, activation='relu')(d)
        
        # Output Heads — names match training model for weight compatibility
        trend_out = Dense(3, activation='softmax', name='trend')(d)
        risk_out = Dense(3, activation='softmax', name='risk')(d)
        
        # The model returns multiple outputs
        model = tf.keras.Model(inputs=inputs, outputs=[trend_out, risk_out, attention_weights])
        return model

    def _try_load_trained_weights(self):
        """Attempt to load pre-trained weights from models/cnn_lstm_weights.h5"""
        weights_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'models', 'cnn_lstm_weights.h5'
        )
        if os.path.exists(weights_path):
            try:
                self.model.load_weights(weights_path, by_name=True, skip_mismatch=True)
                print(f'[MODEL] ✓ Loaded trained weights from {weights_path}')
            except Exception as e:
                print(f'[MODEL] Could not load weights: {e}')
                print('[MODEL] Using random weights — run run_training.py to train.')
        else:
            print('[MODEL] No trained weights found at:', weights_path)
            print('[MODEL] Using random weights — run run_training.py to train.')

    def compile_model(self):
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8, clipnorm=1.0
        )
        self.model.compile(
            optimizer=optimizer,
            loss={'trend': 'sparse_categorical_crossentropy', 'risk': 'sparse_categorical_crossentropy'},
            loss_weights={'trend': 0.6, 'risk': 0.4},
            metrics=['accuracy']
        )
        
    def mc_dropout_predict(self, X, passes=100):
        """
        Runs T forward passes with dropout active to quantify uncertainty.
        X shape: (batch, seq_len, features)
        """
        trend_preds = []
        risk_preds = []
        att_weights = []
        
        for _ in range(passes):
            t_out, r_out, a_out = self.model.predict(X, verbose=0)
            trend_preds.append(t_out)
            risk_preds.append(r_out)
            att_weights.append(a_out)
            
        trend_preds = np.array(trend_preds)
        risk_preds = np.array(risk_preds)
        
        mean_trend = np.mean(trend_preds, axis=0) # shape (batch, 3)
        mean_risk = np.mean(risk_preds, axis=0)   # shape (batch, 3)
        mean_att = np.mean(att_weights, axis=0)
        
        trend_uncertainty = np.var(trend_preds, axis=0).mean(axis=-1)
        
        return mean_trend, mean_risk, mean_att, trend_uncertainty

