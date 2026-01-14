"""
Advanced Stock Price Prediction System
Main module for training models and making predictions
"""
import os
import sys
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Tuple, Any
import numpy as np
import pandas as pd

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import get_config
from utils.ml_utils import StockPredictor, EnsemblePredictor
from utils.data_utils import MarketDataAggregator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class StockPredictionSystem:
    """Main system for stock prediction with advanced ML pipeline"""
    
    def __init__(self, config=None):
        self.config = config or get_config()
        self.data_aggregator = MarketDataAggregator(self.config.__dict__)
        
        # Initialize model storage
        os.makedirs(self.config.MODEL_SAVE_PATH, exist_ok=True)
        
        # Model cache
        self.models = {}
        self.ensemble_models = {}
    
    def get_or_create_model(self, ticker: str, model_type: str = 'lstm', 
                           use_ensemble: bool = False) -> Any:
        """Get existing model or create new one"""
        model_key = f"{ticker}_{model_type}_{use_ensemble}"
        
        if model_key not in self.models:
            if use_ensemble:
                self.models[model_key] = EnsemblePredictor()
            else:
                self.models[model_key] = StockPredictor(
                    sequence_length=self.config.SEQUENCE_LENGTH,
                    model_type=model_type
                )
        
        return self.models[model_key]
    
    def train_model(self, ticker: str, start_date: str = None, 
                   model_type: str = 'lstm', use_ensemble: bool = False,
                   save_model: bool = True) -> Dict[str, Any]:
        """Train a model for a specific ticker"""
        
        logger.info(f"Starting training for {ticker} with {model_type} model")
        
        try:
            # Set default start date
            if start_date is None:
                start_date = self.config.DEFAULT_START_DATE
            
            # Fetch comprehensive data
            analysis_data = self.data_aggregator.get_complete_stock_analysis(
                ticker, start_date
            )
            stock_data = analysis_data['stock_data']
            
            # Get or create model
            model = self.get_or_create_model(ticker, model_type, use_ensemble)
            
            if use_ensemble:
                # Prepare data for ensemble
                X, y = model.models['lstm'].prepare_data(stock_data)
            else:
                # Prepare data for single model
                X, y = model.prepare_data(stock_data)
            
            # Split data
            split_idx = int(len(X) * self.config.TRAIN_TEST_SPLIT)
            val_split_idx = int(split_idx * 0.9)  # 90% for training, 10% for validation
            
            X_train, X_val, X_test = X[:val_split_idx], X[val_split_idx:split_idx], X[split_idx:]
            y_train, y_val, y_test = y[:val_split_idx], y[val_split_idx:split_idx], y[split_idx:]
            
            logger.info(f"Training data shape: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")
            
            # Train model
            if use_ensemble:
                training_results = model.train_all(
                    X_train, y_train, X_val, y_val,
                    epochs=self.config.EPOCHS,
                    batch_size=self.config.BATCH_SIZE
                )
            else:
                training_results = model.train(
                    X_train, y_train, X_val, y_val,
                    epochs=self.config.EPOCHS,
                    batch_size=self.config.BATCH_SIZE
                )
            
            # Evaluate model
            if use_ensemble:
                predictions, individual_preds = model.predict_ensemble(X_test)
            else:
                predictions = model.predict(X_test)
            
            # Calculate actual test values (inverse transform)
            if use_ensemble:
                actual_values = model.models['lstm'].scaler.inverse_transform(
                    np.concatenate([y_test.reshape(-1, 1), np.zeros((len(y_test), 4))], axis=1)
                )[:, 0]
            else:
                actual_values = model.scaler.inverse_transform(
                    np.concatenate([y_test.reshape(-1, 1), np.zeros((len(y_test), 4))], axis=1)
                )[:, 0]
            
            # Evaluate performance
            if use_ensemble:
                evaluation = model.models['lstm'].evaluate_model(actual_values, predictions)
            else:
                evaluation = model.evaluate_model(actual_values, predictions)
            
            logger.info(f"Model evaluation - RMSE: {evaluation['rmse']:.2f}, R2: {evaluation['r2_score']:.4f}")
            
            # Save model if requested
            if save_model:
                model_path = os.path.join(
                    self.config.MODEL_SAVE_PATH, 
                    f"{ticker}_{model_type}_{'ensemble' if use_ensemble else 'single'}"
                )
                
                if use_ensemble:
                    # Save all models in ensemble
                    for name, individual_model in model.models.items():
                        individual_model.save_model(f"{model_path}_{name}")
                else:
                    model.save_model(model_path)
                
                logger.info(f"Model saved to {model_path}")
            
            return {
                'success': True,
                'ticker': ticker,
                'model_type': model_type,
                'use_ensemble': use_ensemble,
                'training_results': training_results,
                'evaluation': evaluation,
                'predictions': predictions.tolist(),
                'actual_values': actual_values.tolist(),
                'analysis_data': analysis_data
            }
            
        except Exception as e:
            logger.error(f"Error training model for {ticker}: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'ticker': ticker,
                'model_type': model_type
            }
    
    def predict_stock_price(self, ticker: str, model_type: str = 'lstm',
                           use_ensemble: bool = False, days_ahead: int = 5) -> Dict[str, Any]:
        """Make predictions for a stock"""
        
        logger.info(f"Making prediction for {ticker} using {model_type} model")
        
        try:
            # Try to load existing model
            model_path = os.path.join(
                self.config.MODEL_SAVE_PATH,
                f"{ticker}_{model_type}_{'ensemble' if use_ensemble else 'single'}"
            )
            
            model = self.get_or_create_model(ticker, model_type, use_ensemble)
            
            # Check if model files exist
            if use_ensemble:
                model_exists = any(
                    os.path.exists(f"{model_path}_{name}_model.h5")
                    for name in ['lstm', 'gru', 'bidirectional_lstm']
                )
            else:
                model_exists = os.path.exists(f"{model_path}_model.h5")
            
            if model_exists:
                logger.info(f"Loading existing model for {ticker}")
                if use_ensemble:
                    # Load ensemble models
                    for name, individual_model in model.models.items():
                        try:
                            individual_model.load_model(f"{model_path}_{name}")
                        except Exception as e:
                            logger.warning(f"Could not load {name} model: {str(e)}")
                else:
                    model.load_model(model_path)
            else:
                logger.info(f"No existing model found for {ticker}, training new model")
                training_result = self.train_model(
                    ticker, model_type=model_type, use_ensemble=use_ensemble
                )
                if not training_result['success']:
                    return training_result
            
            # Fetch recent data for prediction
            analysis_data = self.data_aggregator.get_complete_stock_analysis(
                ticker, self.config.DEFAULT_START_DATE
            )
            stock_data = analysis_data['stock_data']
            
            # Make predictions
            if use_ensemble:
                current_predictions, _ = model.predict_ensemble(
                    model.models['lstm'].prepare_data(stock_data.tail(100))[0][-1:]
                )
                future_predictions = []
                for name, individual_model in model.models.items():
                    if individual_model.is_trained:
                        future_pred = individual_model.predict_future(stock_data, days_ahead)
                        future_predictions.append(future_pred)
                
                if future_predictions:
                    future_predictions = np.mean(future_predictions, axis=0)
                else:
                    future_predictions = np.array([analysis_data['metrics']['latest_price']] * days_ahead)
            else:
                # Prepare data for single model prediction
                X_recent, _ = model.prepare_data(stock_data.tail(100))
                current_predictions = model.predict(X_recent[-1:])
                future_predictions = model.predict_future(stock_data, days_ahead)
            
            # Generate future dates
            last_date = stock_data.index[-1]
            future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=days_ahead)
            
            return {
                'success': True,
                'ticker': ticker.upper(),
                'current_price': analysis_data['metrics']['latest_price'],
                'predicted_current': float(current_predictions[0]) if len(current_predictions) > 0 else None,
                'future_predictions': {
                    'dates': [d.strftime('%Y-%m-%d') for d in future_dates],
                    'prices': future_predictions.tolist()
                },
                'analysis_data': analysis_data,
                'model_info': {
                    'type': model_type,
                    'ensemble': use_ensemble,
                    'sequence_length': self.config.SEQUENCE_LENGTH
                }
            }
            
        except Exception as e:
            logger.error(f"Error making prediction for {ticker}: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'ticker': ticker
            }
    
    def get_model_performance(self, ticker: str, model_type: str = 'lstm',
                             use_ensemble: bool = False) -> Dict[str, Any]:
        """Get performance metrics for a trained model"""
        
        try:
            # This would typically load the model and run evaluation
            # For now, return placeholder metrics
            return {
                'success': True,
                'ticker': ticker,
                'model_type': model_type,
                'ensemble': use_ensemble,
                'metrics': {
                    'rmse': 0.0,
                    'mae': 0.0,
                    'r2_score': 0.0,
                    'mape': 0.0
                }
            }
        except Exception as e:
            logger.error(f"Error getting performance for {ticker}: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }

# Legacy functions for backward compatibility
def fetch_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Legacy function for backward compatibility"""
    system = StockPredictionSystem()
    return system.data_aggregator.stock_fetcher.fetch_yahoo_finance_data(
        ticker, start_date, end_date
    )

def fetch_news_sentiment(ticker: str) -> float:
    """Legacy function for backward compatibility"""
    system = StockPredictionSystem()
    sentiment_data = system.data_aggregator.news_analyzer.get_comprehensive_sentiment(ticker)
    return sentiment_data.get('compound', 0.0)

def predict_stock_price(ticker: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Legacy function for backward compatibility"""
    system = StockPredictionSystem()
    result = system.predict_stock_price(ticker)
    
    if result['success']:
        # Return predictions and some dummy actual values for compatibility
        predictions = np.array(result['future_predictions']['prices'])
        actual = np.array([result['current_price']] * len(predictions))
        return predictions, actual
    else:
        return None, None

if __name__ == "__main__":
    # Example usage
    system = StockPredictionSystem()
    
    # Train a model
    logger.info("Training LSTM model for AAPL...")
    training_result = system.train_model('AAPL', model_type='lstm')
    
    if training_result['success']:
        logger.info("Training completed successfully")
        
        # Make predictions
        prediction_result = system.predict_stock_price('AAPL')
        if prediction_result['success']:
            logger.info(f"Current price: ${prediction_result['current_price']:.2f}")
            logger.info(f"Future predictions: {prediction_result['future_predictions']['prices']}")
        else:
            logger.error(f"Prediction failed: {prediction_result['error']}")
    else:
        logger.error(f"Training failed: {training_result['error']}")
