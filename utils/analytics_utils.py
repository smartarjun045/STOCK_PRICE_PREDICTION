"""
Advanced Analytics Utilities
Performance metrics, comparisons, and advanced visualizations
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import io
import base64
from typing import Dict, List, Tuple, Any, Optional
import logging
from datetime import datetime, timedelta
from scipy.stats import pearsonr
import json

logger = logging.getLogger(__name__)

class PerformanceAnalyzer:
    """Advanced performance analysis and comparison utilities"""
    
    def __init__(self):
        self.metrics_history = {}
        
    def calculate_comprehensive_metrics(self, actual: np.ndarray, predicted: np.ndarray, 
                                      ticker: str = None) -> Dict[str, float]:
        """Calculate comprehensive performance metrics"""
        try:
            # Remove NaN values
            mask = ~(np.isnan(actual) | np.isnan(predicted))
            actual_clean = actual[mask]
            predicted_clean = predicted[mask]
            
            if len(actual_clean) == 0:
                return self._empty_metrics()
            
            # Basic metrics
            mae = np.mean(np.abs(actual_clean - predicted_clean))
            mse = np.mean((actual_clean - predicted_clean) ** 2)
            rmse = np.sqrt(mse)
            
            # MAPE - handle division by zero
            mape = np.mean(np.abs((actual_clean - predicted_clean) / np.where(actual_clean != 0, actual_clean, 1e-8))) * 100
            
            # R-squared
            ss_res = np.sum((actual_clean - predicted_clean) ** 2)
            ss_tot = np.sum((actual_clean - np.mean(actual_clean)) ** 2)
            r2 = 1 - (ss_res / (ss_tot + 1e-8))
            
            # Additional metrics
            correlation, _ = pearsonr(actual_clean, predicted_clean)
            
            # Direction accuracy (how often the prediction got the direction right)
            actual_direction = np.sign(np.diff(actual_clean))
            predicted_direction = np.sign(np.diff(predicted_clean))
            direction_accuracy = np.mean(actual_direction == predicted_direction) * 100
            
            # Maximum error
            max_error = np.max(np.abs(actual_clean - predicted_clean))
            
            # Mean bias (systematic over/under prediction)
            mean_bias = np.mean(predicted_clean - actual_clean)
            
            metrics = {
                'mae': float(mae),
                'mse': float(mse),
                'rmse': float(rmse),
                'mape': float(mape),
                'r2_score': float(r2),
                'correlation': float(correlation) if not np.isnan(correlation) else 0.0,
                'direction_accuracy': float(direction_accuracy) if not np.isnan(direction_accuracy) else 50.0,
                'max_error': float(max_error),
                'mean_bias': float(mean_bias),
                'sample_size': int(len(actual_clean)),
                'ticker': ticker or 'Unknown'
            }
            
            # Store for comparison
            if ticker:
                self.metrics_history[ticker] = {
                    **metrics,
                    'timestamp': datetime.now().isoformat()
                }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {str(e)}")
            return self._empty_metrics()
    
    def _empty_metrics(self) -> Dict[str, float]:
        """Return empty metrics dict with default values"""
        return {
            'mae': 0.0,
            'mse': 0.0,
            'rmse': 0.0,
            'mape': 0.0,
            'r2_score': 0.0,
            'correlation': 0.0,
            'direction_accuracy': 50.0,
            'max_error': 0.0,
            'mean_bias': 0.0,
            'sample_size': 0,
            'ticker': 'Unknown'
        }
    
    def create_metrics_comparison_table(self, metrics_list: List[Dict]) -> go.Figure:
        """Create a comparison table of metrics across different models/tickers"""
        if not metrics_list:
            return go.Figure()
        
        # Prepare data for table
        headers = ['Ticker/Model', 'RMSE', 'MAE', 'MAPE (%)', 'R²', 'Correlation', 
                   'Direction Accuracy (%)', 'Max Error', 'Sample Size']
        
        table_data = []
        for metrics in metrics_list:
            row = [
                metrics.get('ticker', 'Unknown'),
                f"{metrics.get('rmse', 0):.4f}",
                f"{metrics.get('mae', 0):.4f}",
                f"{metrics.get('mape', 0):.2f}%",
                f"{metrics.get('r2_score', 0):.4f}",
                f"{metrics.get('correlation', 0):.4f}",
                f"{metrics.get('direction_accuracy', 0):.1f}%",
                f"{metrics.get('max_error', 0):.4f}",
                str(metrics.get('sample_size', 0))
            ]
            table_data.append(row)
        
        # Color coding based on performance
        colors = []
        for i, metrics in enumerate(metrics_list):
            # Color based on R² score (green for good, red for poor)
            r2 = metrics.get('r2_score', 0)
            if r2 >= 0.8:
                color = 'lightgreen'
            elif r2 >= 0.6:
                color = 'lightyellow'
            else:
                color = 'lightcoral'
            colors.append(['white'] + [color] * (len(headers) - 1))
        
        fig = go.Figure(data=[go.Table(
            header=dict(
                values=headers,
                fill_color='darkblue',
                font_color='white',
                font_size=12,
                align='left'
            ),
            cells=dict(
                values=list(zip(*table_data)),
                fill_color=list(zip(*colors)),
                align='left',
                font_size=11
            )
        )])
        
        fig.update_layout(
            title="Model Performance Comparison",
            height=300 + len(metrics_list) * 30
        )
        
        return fig

class ComparisonAnalyzer:
    """Multi-ticker comparison and correlation analysis"""
    
    def __init__(self):
        self.comparison_data = {}
    
    def create_multi_ticker_comparison(self, ticker_data: Dict[str, Dict]) -> Dict[str, Any]:
        """Create comprehensive multi-ticker comparison"""
        
        comparison_results = {
            'tickers': list(ticker_data.keys()),
            'summary_metrics': {},
            'price_comparison': {},
            'volatility_comparison': {},
            'returns_comparison': {}
        }
        
        # Collect price data and metrics
        price_data = {}
        metrics_data = {}
        
        for ticker, data in ticker_data.items():
            if 'stock_data' in data:
                stock_df = data['stock_data']
                price_data[ticker] = stock_df['Close']
                
                # Calculate additional metrics
                returns = stock_df['Close'].pct_change().dropna()
                volatility = returns.std() * np.sqrt(252)  # Annualized volatility
                
                metrics_data[ticker] = {
                    'current_price': float(stock_df['Close'].iloc[-1]),
                    'price_change_30d': float((stock_df['Close'].iloc[-1] / stock_df['Close'].iloc[-31] - 1) * 100) if len(stock_df) > 30 else 0,
                    'volatility': float(volatility),
                    'avg_volume': float(stock_df['Volume'].mean()),
                    'max_price_52w': float(stock_df['Close'].max()),
                    'min_price_52w': float(stock_df['Close'].min())
                }
        
        comparison_results['summary_metrics'] = metrics_data
        
        
        return comparison_results
    
    
    def create_combined_prediction_chart(self, predictions_data: Dict[str, Dict]) -> go.Figure:
        """Create combined chart with multiple ticker predictions"""
        fig = go.Figure()
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        
        for i, (ticker, data) in enumerate(predictions_data.items()):
            color = colors[i % len(colors)]
            
            # Historical prices
            if 'stock_data' in data:
                stock_df = data['stock_data']
                fig.add_trace(go.Scatter(
                    x=stock_df.index,
                    y=stock_df['Close'],
                    mode='lines',
                    name=f'{ticker} Historical',
                    line=dict(color=color, width=1.5)
                ))
            
            # Future predictions
            if 'future_predictions' in data:
                future_dates = pd.to_datetime(data['future_predictions']['dates'])
                future_prices = data['future_predictions']['prices']
                
                fig.add_trace(go.Scatter(
                    x=future_dates,
                    y=future_prices,
                    mode='lines+markers',
                    name=f'{ticker} Prediction',
                    line=dict(color=color, width=2, dash='dash'),
                    marker=dict(size=6)
                ))
        
        fig.update_layout(
            title='Multi-Stock Price Predictions Comparison',
            xaxis_title='Date',
            yaxis_title='Price ($)',
            hovermode='x unified',
            template='plotly_white',
            height=600,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        
        return fig

class SentimentVisualizer:
    """Advanced sentiment analysis visualizations"""
    
    def create_wordcloud(self, headlines: List[str], ticker: str = "Stock") -> str:
        """Create word cloud from headlines and return as base64 string"""
        try:
            if not headlines:
                return ""
            
            # Combine all headlines
            text = ' '.join(headlines)
            
            # Clean text for word cloud
            # Remove common stock market words that don't add value
            stopwords = set(['stock', 'stocks', 'price', 'prices', 'market', 'markets', 
                            'trading', 'trade', 'investor', 'investors', 'analyst', 'analysts',
                            'report', 'reports', 'news', 'today', 'yesterday', 'says', 'said'])
            
            # Create word cloud
            wordcloud = WordCloud(
                width=800,
                height=400,
                background_color='white',
                colormap='viridis',
                max_words=100,
                stopwords=stopwords,
                relative_scaling=0.5,
                random_state=42
            ).generate(text)
            
            # Convert to base64 string
            img_buffer = io.BytesIO()
            wordcloud.to_image().save(img_buffer, format='PNG')
            img_buffer.seek(0)
            img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
            
            return img_base64
            
        except Exception as e:
            logger.error(f"Error creating word cloud: {str(e)}")
            return ""
    
    def create_sentiment_distribution_chart(self, sentiment_data: Dict) -> go.Figure:
        """Create sentiment distribution visualization"""
        if 'sentiment_distribution' not in sentiment_data:
            return go.Figure()
        
        distribution = sentiment_data['sentiment_distribution']
        
        labels = ['Very Negative', 'Negative', 'Neutral', 'Positive', 'Very Positive']
        values = [
            distribution.get('very_negative', 0),
            distribution.get('negative', 0),
            distribution.get('neutral', 0),
            distribution.get('positive', 0),
            distribution.get('very_positive', 0)
        ]
        colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4', '#9467bd']
        
        fig = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            marker_colors=colors,
            hole=0.4,
            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
        )])
        
        fig.update_layout(
            title='News Sentiment Distribution',
            height=400,
            showlegend=True
        )
        
        return fig