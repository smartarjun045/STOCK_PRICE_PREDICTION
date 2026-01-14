"""
Machine Learning utilities for stock prediction
"""
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU, Bidirectional
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
except ImportError:
    import utils.mocks
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU, Bidirectional
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import logging
from typing import Tuple, Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class StockPredictor:
    """Advanced Stock Price Prediction Model"""
    
    def __init__(self, sequence_length: int = 60, model_type: str = 'lstm'):
        self.sequence_length = sequence_length
        self.model_type = model_type.lower()
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.is_trained = False
        self.feature_columns = ['Close', 'Volume', 'High', 'Low', 'Open']
        
    def prepare_data(self, data: pd.DataFrame, features: list = None) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for training/prediction"""
        if features is None:
            features = self.feature_columns[:1]  # Use only Close price by default
            
        # Select and scale features
        feature_data = data[features].values
        scaled_data = self.scaler.fit_transform(feature_data)
        
        # Create sequences
        X, y = [], []
        for i in range(len(scaled_data) - self.sequence_length):
            X.append(scaled_data[i:i + self.sequence_length])
            y.append(scaled_data[i + self.sequence_length, 0])  # Predict Close price
        
        return np.array(X), np.array(y)
    
    def create_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """Create neural network model based on type"""
        model = Sequential()
        
        if self.model_type == 'lstm':
            model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
            model.add(Dropout(0.2))
            model.add(LSTM(50, return_sequences=True))
            model.add(Dropout(0.2))
            model.add(LSTM(50))
            model.add(Dropout(0.2))
            
        elif self.model_type == 'gru':
            model.add(GRU(50, return_sequences=True, input_shape=input_shape))
            model.add(Dropout(0.2))
            model.add(GRU(50, return_sequences=True))
            model.add(Dropout(0.2))
            model.add(GRU(50))
            model.add(Dropout(0.2))
            
        elif self.model_type == 'bidirectional_lstm':
            model.add(Bidirectional(LSTM(50, return_sequences=True), input_shape=input_shape))
            model.add(Dropout(0.3))
            model.add(Bidirectional(LSTM(50, return_sequences=True)))
            model.add(Dropout(0.3))
            model.add(Bidirectional(LSTM(50)))
            model.add(Dropout(0.3))
        
        # Output layers
        model.add(Dense(25, activation='relu'))
        model.add(Dense(1))
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='huber',  # More robust to outliers than MSE
            metrics=['mae']
        )
        
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray, y_val: np.ndarray, 
              epochs: int = 100, batch_size: int = 32) -> Dict[str, Any]:
        """Train the model with validation"""
        
        # Create model
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model = self.create_model(input_shape)
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss', 
                patience=15, 
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.5, 
                patience=10, 
                min_lr=0.0001,
                verbose=1
            )
        ]
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.is_trained = True
        logger.info(f"Model training completed. Best val_loss: {min(history.history['val_loss'])}")
        
        return {
            'history': history.history,
            'final_loss': history.history['loss'][-1],
            'final_val_loss': history.history['val_loss'][-1]
        }
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before making predictions")
            
        predictions = self.model.predict(X_test)
        
        # Inverse transform predictions
        # Create dummy array for inverse transform
        dummy_array = np.zeros((len(predictions), len(self.feature_columns)))
        dummy_array[:, 0] = predictions.flatten()
        
        inverse_predictions = self.scaler.inverse_transform(dummy_array)[:, 0]
        
        return inverse_predictions
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance"""
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        return {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'r2_score': r2,
            'mape': mape
        }
    
    def save_model(self, filepath: str) -> None:
        """Save trained model and scaler"""
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before saving")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model
        model_path = f"{filepath}_model.h5"
        self.model.save(model_path)
        
        # Save scaler
        scaler_path = f"{filepath}_scaler.pkl"
        joblib.dump(self.scaler, scaler_path)
        
        # Save configuration
        config = {
            'sequence_length': self.sequence_length,
            'model_type': self.model_type,
            'feature_columns': self.feature_columns,
            'is_trained': self.is_trained
        }
        config_path = f"{filepath}_config.pkl"
        joblib.dump(config, config_path)
        
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load trained model and scaler"""
        try:
            # Load configuration
            config_path = f"{filepath}_config.pkl"
            config = joblib.load(config_path)
            
            self.sequence_length = config['sequence_length']
            self.model_type = config['model_type']
            self.feature_columns = config['feature_columns']
            self.is_trained = config['is_trained']
            
            # Load model
            model_path = f"{filepath}_model.h5"
            self.model = load_model(model_path)
            
            # Load scaler
            scaler_path = f"{filepath}_scaler.pkl"
            self.scaler = joblib.load(scaler_path)
            
            logger.info(f"Model loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def predict_future(self, data: pd.DataFrame, days_ahead: int = 5) -> np.ndarray:
        """Predict future prices"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Prepare the last sequence for prediction
        feature_data = data[self.feature_columns[:1]].values
        scaled_data = self.scaler.transform(feature_data)
        
        # Get the last sequence
        last_sequence = scaled_data[-self.sequence_length:]
        
        future_predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(days_ahead):
            # Reshape for prediction
            pred_input = current_sequence.reshape(1, self.sequence_length, -1)
            
            # Make prediction
            next_pred = self.model.predict(pred_input, verbose=0)[0, 0]
            future_predictions.append(next_pred)
            
            # Update sequence for next prediction
            current_sequence = np.roll(current_sequence, -1, axis=0)
            current_sequence[-1, 0] = next_pred
        
        # Inverse transform predictions
        dummy_array = np.zeros((len(future_predictions), len(self.feature_columns)))
        dummy_array[:, 0] = future_predictions
        
        future_prices = self.scaler.inverse_transform(dummy_array)[:, 0]
        
        return future_prices

class EnsemblePredictor:
    """Ensemble of multiple models for better predictions"""
    
    def __init__(self, models: list = None):
        if models is None:
            models = ['lstm', 'gru', 'bidirectional_lstm']
        
        self.models = {}
        for model_type in models:
            self.models[model_type] = StockPredictor(model_type=model_type)
        
        self.weights = None
    
    def train_all(self, X_train, y_train, X_val, y_val, **kwargs):
        """Train all models in the ensemble"""
        results = {}
        
        for name, model in self.models.items():
            logger.info(f"Training {name} model...")
            result = model.train(X_train, y_train, X_val, y_val, **kwargs)
            results[name] = result
        
        return results
    
    def predict_ensemble(self, X_test, method='average'):
        """Make ensemble predictions"""
        predictions = {}
        
        for name, model in self.models.items():
            predictions[name] = model.predict(X_test)
        
        if method == 'average':
            # Simple average
            ensemble_pred = np.mean(list(predictions.values()), axis=0)
        elif method == 'weighted' and self.weights:
            # Weighted average
            weighted_preds = []
            for name, pred in predictions.items():
                weighted_preds.append(pred * self.weights.get(name, 1.0))
            ensemble_pred = np.sum(weighted_preds, axis=0) / sum(self.weights.values())
        else:
            ensemble_pred = np.mean(list(predictions.values()), axis=0)
        
        return ensemble_pred, predictions
