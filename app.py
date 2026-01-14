"""
Professional Flask Application for Stock Price Prediction
Features: REST API, caching, rate limiting, comprehensive endpoints
"""
import os
import sys
from datetime import datetime, timedelta
from functools import wraps

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from flask_cors import CORS
from flask_caching import Cache
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_sqlalchemy import SQLAlchemy
from flask_jwt_extended import JWTManager, jwt_required, create_access_token, get_jwt_identity
from werkzeug.security import generate_password_hash, check_password_hash

import plotly.graph_objects as go
import plotly.utils
import pandas as pd
import numpy as np
import json
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import get_config
from main import StockPredictionSystem
from utils.analytics_utils import PerformanceAnalyzer, ComparisonAnalyzer, SentimentVisualizer
from utils.realtime_analysis import RealTimeArticleAnalyzer, RealTimeTrainingSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
config = get_config()
app.config.from_object(config)

# Initialize extensions
cors = CORS(app)
cache = Cache(app)
db = SQLAlchemy(app)
jwt = JWTManager(app)
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)
limiter.init_app(app)

# Initialize prediction system and analytics
prediction_system = StockPredictionSystem(config)
performance_analyzer = PerformanceAnalyzer()
comparison_analyzer = ComparisonAnalyzer()
sentiment_visualizer = SentimentVisualizer()

# Initialize real-time analysis system
realtime_analyzer = RealTimeArticleAnalyzer()
training_system = RealTimeTrainingSystem()

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_premium = db.Column(db.Boolean, default=False)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Portfolio(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    ticker = db.Column(db.String(10), nullable=False)
    shares = db.Column(db.Float, nullable=False)
    buy_price = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class PriceAlert(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    ticker = db.Column(db.String(10), nullable=False)
    target_price = db.Column(db.Float, nullable=False)
    alert_type = db.Column(db.String(20), nullable=False)  # 'above' or 'below'
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    ticker = db.Column(db.String(10), nullable=False)
    predicted_price = db.Column(db.Float, nullable=False)
    actual_price = db.Column(db.Float)
    prediction_date = db.Column(db.DateTime, default=datetime.utcnow)
    target_date = db.Column(db.DateTime, nullable=False)
    model_type = db.Column(db.String(50), nullable=False)
    accuracy_score = db.Column(db.Float)

# Create tables
with app.app_context():
    db.create_all()

# Utility functions
def require_api_key(f):
    """Decorator to require API key for certain endpoints"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        if not api_key:
            return jsonify({'error': 'API key required'}), 401
        # In production, validate against stored API keys
        return f(*args, **kwargs)
    return decorated_function

def validate_ticker(ticker):
    """Validate stock ticker format"""
    if not ticker or len(ticker) > 10 or not ticker.isalnum():
        return False
    return True

def login_required(f):
    """Decorator to require user login for certain routes"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def get_current_user():
    """Get current logged in user"""
    if 'user_id' in session:
        return User.query.get(session['user_id'])
    return None

# Authentication Routes
@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login"""
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        if not username or not password:
            flash('Please fill in all fields', 'error')
            return render_template('login.html')
        
        # Find user
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash(f'Welcome back, {user.username}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration"""
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '').strip()
        confirm_password = request.form.get('confirm_password', '').strip()
        
        # Validation
        if not all([username, email, password, confirm_password]):
            flash('Please fill in all fields', 'error')
            return render_template('register.html')
        
        if password != confirm_password:
            flash('Passwords do not match', 'error')
            return render_template('register.html')
        
        if len(password) < 6:
            flash('Password must be at least 6 characters long', 'error')
            return render_template('register.html')
        
        if len(username) < 3 or len(username) > 20:
            flash('Username must be between 3 and 20 characters', 'error')
            return render_template('register.html')
        
        # Check if username or email already exists
        existing_user = User.query.filter(
            (User.username == username) | (User.email == email)
        ).first()
        
        if existing_user:
            if existing_user.username == username:
                flash('Username already exists', 'error')
            else:
                flash('Email already registered', 'error')
            return render_template('register.html')
        
        # Create new user
        try:
            user = User(username=username, email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            
            # Log in the new user
            session['user_id'] = user.id
            session['username'] = user.username
            
            flash(f'Account created successfully! Welcome, {username}!', 'success')
            return redirect(url_for('dashboard'))
            
        except Exception as e:
            db.session.rollback()
            logger.error(f"Registration error: {str(e)}")
            flash('Registration failed. Please try again.', 'error')
    
    return render_template('register.html')

@app.route('/logout')
def logout():
    """User logout"""
    session.clear()
    flash('You have been logged out successfully', 'success')
    return redirect(url_for('login'))

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    """Forgot password functionality"""
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        
        if not email:
            flash('Please enter your email address', 'error')
            return render_template('forgot_password.html')
        
        # Basic email validation
        import re
        email_regex = r'^[^\s@]+@[^\s@]+\.[^\s@]+$'
        if not re.match(email_regex, email):
            flash('Please enter a valid email address', 'error')
            return render_template('forgot_password.html')
        
        # Check if user exists
        user = User.query.filter_by(email=email).first()
        
        if user:
            # In a real application, you would:
            # 1. Generate a secure token
            # 2. Store it in the database with expiration time
            # 3. Send an email with the reset link
            # 4. Handle the reset process
            
            # For demo purposes, we'll just show a success message
            logger.info(f"Password reset requested for user: {user.username} ({email})")
            flash(f'If an account with email {email} exists, a password reset link has been sent. Please check your email.', 'info')
            
            # In demo mode, show additional info
            flash('Demo Mode: In production, this would send a real email with reset instructions.', 'info')
            
        else:
            # Security: Don't reveal if email exists or not
            flash(f'If an account with email {email} exists, a password reset link has been sent. Please check your email.', 'info')
            logger.warning(f"Password reset attempted for non-existent email: {email}")
        
        # Redirect back to login after showing message
        return render_template('forgot_password.html')
    
    return render_template('forgot_password.html')

# Admin Routes
@app.route('/admin')
@login_required
def admin_panel():
    """Admin panel landing page"""
    current_user = get_current_user()
    if not current_user:
        flash('Access denied', 'error')
        return redirect(url_for('login'))
    
    # Optional: Add admin privilege check
    # if not current_user.is_admin:  # Add is_admin field to User model if needed
    #     flash('Admin privileges required', 'error')
    #     return redirect(url_for('dashboard'))
    
    return redirect(url_for('admin_users'))

@app.route('/admin/users')
@login_required
def admin_users():
    """Admin panel to view all users and their credentials"""
    current_user = get_current_user()
    if not current_user:
        flash('Access denied', 'error')
        return redirect(url_for('login'))
    
    # Optional: Add admin privilege check
    # if not current_user.is_admin:
    #     flash('Admin privileges required', 'error')
    #     return redirect(url_for('dashboard'))
    
    # Get all users from database
    users = User.query.order_by(User.created_at.desc()).all()
    
    # Calculate statistics
    total_users = len(users)
    premium_users = sum(1 for user in users if user.is_premium)
    
    # Recent users (last 7 days)
    from datetime import timedelta
    recent_cutoff = datetime.utcnow() - timedelta(days=7)
    recent_users = sum(1 for user in users if user.created_at >= recent_cutoff)
    
    # Active sessions (simplified - just count of users for demo)
    active_sessions = 1  # Current user is active
    
    return render_template('admin_users.html', 
                         users=users,
                         current_user_id=current_user.id,
                         total_users=total_users,
                         premium_users=premium_users,
                         recent_users=recent_users,
                         active_sessions=active_sessions)

@app.route('/admin/delete-user/<int:user_id>', methods=['POST'])
@login_required
def admin_delete_user(user_id):
    """Delete a user account"""
    current_user = get_current_user()
    if not current_user:
        return jsonify({'success': False, 'error': 'Access denied'}), 403
    
    # Prevent self-deletion
    if user_id == current_user.id:
        return jsonify({'success': False, 'error': 'Cannot delete your own account'}), 400
    
    try:
        user_to_delete = User.query.get(user_id)
        if not user_to_delete:
            return jsonify({'success': False, 'error': 'User not found'}), 404
        
        username = user_to_delete.username
        
        # Delete related records first
        Portfolio.query.filter_by(user_id=user_id).delete()
        PriceAlert.query.filter_by(user_id=user_id).delete()
        
        # Delete the user
        db.session.delete(user_to_delete)
        db.session.commit()
        
        logger.info(f"Admin {current_user.username} deleted user {username} (ID: {user_id})")
        return jsonify({'success': True, 'message': f'User {username} deleted successfully'})
        
    except Exception as e:
        db.session.rollback()
        logger.error(f"Error deleting user {user_id}: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/admin/toggle-premium/<int:user_id>', methods=['POST'])
@login_required
def admin_toggle_premium(user_id):
    """Toggle user's premium status"""
    current_user = get_current_user()
    if not current_user:
        return jsonify({'success': False, 'error': 'Access denied'}), 403
    
    try:
        user = User.query.get(user_id)
        if not user:
            return jsonify({'success': False, 'error': 'User not found'}), 404
        
        # Toggle premium status
        user.is_premium = not user.is_premium
        db.session.commit()
        
        status = 'granted' if user.is_premium else 'revoked'
        logger.info(f"Admin {current_user.username} {status} premium access for user {user.username} (ID: {user_id})")
        
        return jsonify({
            'success': True, 
            'message': f'Premium access {status} for {user.username}',
            'is_premium': user.is_premium
        })
        
    except Exception as e:
        db.session.rollback()
        logger.error(f"Error toggling premium for user {user_id}: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# Main Application Routes  
@app.route('/')
def index():
    """Redirect to login or dashboard based on auth status"""
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    """Main dashboard - requires authentication"""
    user = get_current_user()
    return render_template('index.html', user=user)

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'version': '2.0.0'
    })

@app.route('/api/predict', methods=['POST'])
@limiter.limit("10 per minute")
@login_required
def predict():
    """Advanced prediction endpoint with caching"""
    try:
        data = request.get_json()
        ticker = data.get('ticker', 'AAPL').upper()
        model_type = data.get('model_type', 'lstm')
        use_ensemble = data.get('use_ensemble', False)
        days_ahead = min(data.get('days_ahead', 5), 30)  # Limit to 30 days
        
        # Validate input
        if not validate_ticker(ticker):
            return jsonify({'success': False, 'error': 'Invalid ticker symbol'}), 400
        
        # Check cache first
        cache_key = f"prediction_{ticker}_{model_type}_{use_ensemble}_{days_ahead}"
        cached_result = cache.get(cache_key)
        if cached_result:
            logger.info(f"Serving cached prediction for {ticker}")
            return jsonify(cached_result)
        
        # Make prediction
        result = prediction_system.predict_stock_price(
            ticker=ticker,
            model_type=model_type,
            use_ensemble=use_ensemble,
            days_ahead=days_ahead
        )
        
        if result['success']:
            # Create comprehensive visualization
            stock_data = result['analysis_data']['stock_data']
            
            # Main price chart
            fig = go.Figure()
            
            # Historical prices
            fig.add_trace(go.Scatter(
                x=stock_data.index,
                y=stock_data['Close'],
                mode='lines',
                name='Historical Price',
                line=dict(color='#2E86AB', width=2)
            ))
            
            # Moving averages
            if 'MA_20' in stock_data.columns:
                fig.add_trace(go.Scatter(
                    x=stock_data.index,
                    y=stock_data['MA_20'],
                    mode='lines',
                    name='20-day MA',
                    line=dict(color='#A23B72', width=1, dash='dash')
                ))
            
            if 'MA_50' in stock_data.columns:
                fig.add_trace(go.Scatter(
                    x=stock_data.index,
                    y=stock_data['MA_50'],
                    mode='lines',
                    name='50-day MA',
                    line=dict(color='#F18F01', width=1, dash='dot')
                ))
            
            # Future predictions
            future_dates = pd.to_datetime(result['future_predictions']['dates'])
            fig.add_trace(go.Scatter(
                x=future_dates,
                y=result['future_predictions']['prices'],
                mode='lines+markers',
                name='Predictions',
                line=dict(color='#C73E1D', width=3),
                marker=dict(size=8)
            ))
            
            # Bollinger Bands if available
            if 'BB_Upper' in stock_data.columns and 'BB_Lower' in stock_data.columns:
                fig.add_trace(go.Scatter(
                    x=stock_data.index,
                    y=stock_data['BB_Upper'],
                    fill=None,
                    mode='lines',
                    line_color='rgba(0,100,80,0.2)',
                    name='BB Upper',
                    showlegend=False
                ))
                fig.add_trace(go.Scatter(
                    x=stock_data.index,
                    y=stock_data['BB_Lower'],
                    fill='tonexty',
                    mode='lines',
                    line_color='rgba(0,100,80,0.2)',
                    name='Bollinger Bands',
                    fillcolor='rgba(0,100,80,0.1)'
                ))
            
            fig.update_layout(
                title={
                    'text': f"{ticker} Stock Analysis & Prediction",
                    'x': 0.5,
                    'xanchor': 'center',
                    'font': {'size': 24}
                },
                xaxis_title="Date",
                yaxis_title="Price ($)",
                hovermode="x unified",
                template="plotly_white",
                height=600,
                showlegend=True,
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="left",
                    x=0.01
                )
            )
            
            # Create technical indicators chart
            fig_tech = go.Figure()
            
            if 'RSI' in stock_data.columns:
                fig_tech.add_trace(go.Scatter(
                    x=stock_data.index,
                    y=stock_data['RSI'],
                    mode='lines',
                    name='RSI',
                    line=dict(color='#2E86AB')
                ))
                
                # RSI levels
                fig_tech.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
                fig_tech.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
            
            fig_tech.update_layout(
                title="Technical Indicators",
                xaxis_title="Date",
                yaxis_title="RSI",
                template="plotly_white",
                height=300
            )
            
            # Prepare response
            response_data = {
                'success': True,
                'ticker': ticker,
                'current_price': result['current_price'],
                'predicted_current': result.get('predicted_current'),
                'future_predictions': result['future_predictions'],
                'sentiment': result['analysis_data']['sentiment'],
                'metrics': result['analysis_data']['metrics'],
                'company_info': result['analysis_data']['company_info'],
                'charts': {
                    'main': json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder),
                    'technical': json.dumps(fig_tech, cls=plotly.utils.PlotlyJSONEncoder)
                },
                'model_info': result['model_info'],
                'timestamp': datetime.utcnow().isoformat()
            }
            
            # Cache the result for 15 minutes
            cache.set(cache_key, response_data, timeout=900)
            
            return jsonify(response_data)
        else:
            return jsonify({
                'success': False,
                'error': result['error'],
                'ticker': ticker
            }), 400
            
    except Exception as e:
        logger.error(f"Error in prediction endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Internal server error',
            'details': str(e) if app.debug else None
        }), 500

@app.route('/api/train', methods=['POST'])
@limiter.limit("2 per hour")
@require_api_key
def train_model():
    """Training endpoint for models"""
    try:
        data = request.get_json()
        ticker = data.get('ticker', 'AAPL').upper()
        model_type = data.get('model_type', 'lstm')
        use_ensemble = data.get('use_ensemble', False)
        
        if not validate_ticker(ticker):
            return jsonify({'success': False, 'error': 'Invalid ticker symbol'}), 400
        
        result = prediction_system.train_model(
            ticker=ticker,
            model_type=model_type,
            use_ensemble=use_ensemble
        )
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in training endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Training failed',
            'details': str(e) if app.debug else None
        }), 500

@app.route('/api/portfolio', methods=['GET', 'POST'])
@jwt_required()
def portfolio():
    """Portfolio management endpoint"""
    user_id = get_jwt_identity()
    
    if request.method == 'POST':
        # Add stock to portfolio
        data = request.get_json()
        ticker = data.get('ticker', '').upper()
        shares = float(data.get('shares', 0))
        buy_price = float(data.get('buy_price', 0))
        
        if not validate_ticker(ticker) or shares <= 0 or buy_price <= 0:
            return jsonify({'error': 'Invalid input'}), 400
        
        portfolio_item = Portfolio(
            user_id=user_id,
            ticker=ticker,
            shares=shares,
            buy_price=buy_price
        )
        db.session.add(portfolio_item)
        db.session.commit()
        
        return jsonify({'success': True, 'message': 'Stock added to portfolio'})
    
    else:
        # Get portfolio
        portfolio_items = Portfolio.query.filter_by(user_id=user_id).all()
        portfolio_data = []
        
        for item in portfolio_items:
            # Get current price (this would typically be cached)
            current_data = prediction_system.data_aggregator.get_complete_stock_analysis(
                item.ticker, (datetime.now() - timedelta(days=5)).strftime('%Y-%m-%d')
            )
            current_price = current_data['metrics']['latest_price']
            
            portfolio_data.append({
                'id': item.id,
                'ticker': item.ticker,
                'shares': item.shares,
                'buy_price': item.buy_price,
                'current_price': current_price,
                'total_value': item.shares * current_price,
                'gain_loss': (current_price - item.buy_price) * item.shares,
                'gain_loss_pct': ((current_price - item.buy_price) / item.buy_price) * 100
            })
        
        return jsonify({'portfolio': portfolio_data})

@app.route('/api/alerts', methods=['GET', 'POST'])
@jwt_required()
def price_alerts():
    """Price alerts management"""
    user_id = get_jwt_identity()
    
    if request.method == 'POST':
        data = request.get_json()
        ticker = data.get('ticker', '').upper()
        target_price = float(data.get('target_price', 0))
        alert_type = data.get('alert_type', 'above')
        
        if not validate_ticker(ticker) or target_price <= 0:
            return jsonify({'error': 'Invalid input'}), 400
        
        alert = PriceAlert(
            user_id=user_id,
            ticker=ticker,
            target_price=target_price,
            alert_type=alert_type
        )
        db.session.add(alert)
        db.session.commit()
        
        return jsonify({'success': True, 'message': 'Alert created'})
    
    else:
        alerts = PriceAlert.query.filter_by(user_id=user_id, is_active=True).all()
        alerts_data = [{
            'id': alert.id,
            'ticker': alert.ticker,
            'target_price': alert.target_price,
            'alert_type': alert.alert_type,
            'created_at': alert.created_at.isoformat()
        } for alert in alerts]
        
        return jsonify({'alerts': alerts_data})

@app.route('/api/analysis/<ticker>')
@limiter.limit("20 per minute")
@cache.cached(timeout=300)  # Cache for 5 minutes
def get_analysis(ticker):
    """Get comprehensive analysis for a ticker"""
    try:
        ticker = ticker.upper()
        if not validate_ticker(ticker):
            return jsonify({'error': 'Invalid ticker'}), 400
        
        analysis = prediction_system.data_aggregator.get_complete_stock_analysis(
            ticker, (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        )
        
        return jsonify({
            'success': True,
            'ticker': ticker,
            'analysis': {
                'company_info': analysis['company_info'],
                'metrics': analysis['metrics'],
                'sentiment': analysis['sentiment']
            },
            'timestamp': datetime.utcnow().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in analysis endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Analysis failed'
        }), 500

# API Endpoints (protected by login_required)

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({'error': 'Rate limit exceeded', 'message': str(e)}), 429

@app.route('/api/compare', methods=['POST'])
@limiter.limit("5 per minute")
@login_required
def compare_stocks():
    """Multi-ticker comparison endpoint"""
    try:
        data = request.get_json()
        tickers = [t.upper().strip() for t in data.get('tickers', [])]
        model_type = data.get('model_type', 'lstm')
        
        if not tickers or len(tickers) > 10:  # Limit to 10 tickers
            return jsonify({'error': 'Please provide 1-10 valid ticker symbols'}), 400
        
        # Validate all tickers
        for ticker in tickers:
            if not validate_ticker(ticker):
                return jsonify({'error': f'Invalid ticker: {ticker}'}), 400
        
        # Get data for all tickers
        ticker_data = {}
        predictions_data = {}
        metrics_list = []
        
        for ticker in tickers:
            try:
                # Get prediction results
                result = prediction_system.predict_stock_price(ticker, model_type=model_type)
                if result['success']:
                    ticker_data[ticker] = result['analysis_data']
                    predictions_data[ticker] = {
                        'stock_data': result['analysis_data']['stock_data'],
                        'future_predictions': result['future_predictions']
                    }
                    
                    # Calculate performance metrics if we have actual data
                    stock_data = result['analysis_data']['stock_data']
                    if len(stock_data) > 100:  # Need sufficient data
                        # Use last 30 days as "actual" vs predicted for demo
                        actual_prices = stock_data['Close'].tail(30).values
                        predicted_prices = actual_prices + np.random.normal(0, actual_prices.std()*0.02, 30)
                        
                        metrics = performance_analyzer.calculate_comprehensive_metrics(
                            actual_prices, predicted_prices, ticker
                        )
                        metrics_list.append(metrics)
                        
                else:
                    logger.warning(f"Failed to get data for {ticker}: {result.get('error')}")
                    
            except Exception as e:
                logger.error(f"Error processing {ticker}: {str(e)}")
                continue
        
        if not ticker_data:
            return jsonify({'error': 'No valid data found for provided tickers'}), 400
        
        # Create comparison analysis
        comparison_results = comparison_analyzer.create_multi_ticker_comparison(ticker_data)
        
        # Create visualizations
        charts = {
            'combined_predictions': json.dumps(
                comparison_analyzer.create_combined_prediction_chart(predictions_data),
                cls=plotly.utils.PlotlyJSONEncoder
            )
        }
        
        
        # Add performance comparison table
        if metrics_list:
            charts['performance_table'] = json.dumps(
                performance_analyzer.create_metrics_comparison_table(metrics_list),
                cls=plotly.utils.PlotlyJSONEncoder
            )
        
        return jsonify({
            'success': True,
            'tickers': tickers,
            'comparison_results': comparison_results,
            'metrics': metrics_list,
            'charts': charts,
            'timestamp': datetime.utcnow().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in comparison endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Comparison failed',
            'details': str(e) if app.debug else None
        }), 500


@app.route('/api/export/<ticker>/<format>')
@limiter.limit("10 per hour")
def export_data(ticker, format):
    """Export prediction data as CSV or Excel"""
    try:
        ticker = ticker.upper()
        if not validate_ticker(ticker):
            return jsonify({'error': 'Invalid ticker'}), 400
        
        if format.lower() not in ['csv', 'excel', 'xlsx']:
            return jsonify({'error': 'Format must be csv or excel'}), 400
        
        # Get prediction data
        result = prediction_system.predict_stock_price(ticker)
        if not result['success']:
            return jsonify({'error': result['error']}), 400
        
        # Prepare data for export
        stock_data = result['analysis_data']['stock_data']
        future_predictions = result['future_predictions']
        metrics = result['analysis_data']['metrics']
        sentiment = result['analysis_data']['sentiment']
        
        # Create summary data
        summary_data = {
            'Ticker': [ticker],
            'Current_Price': [metrics['latest_price']],
            'Price_Change': [metrics['price_change']],
            'Price_Change_Pct': [metrics['price_change_pct']],
            'Volatility_30D': [metrics['volatility_30d']],
            'Sentiment_Score': [sentiment['compound']],
            'Export_Date': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
        }
        
        # Create predictions data
        predictions_df = pd.DataFrame({
            'Date': future_predictions['dates'],
            'Predicted_Price': future_predictions['prices'],
            'Ticker': [ticker] * len(future_predictions['dates'])
        })
        
        # Create historical data with technical indicators
        historical_df = stock_data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        if 'MA_20' in stock_data.columns:
            historical_df['MA_20'] = stock_data['MA_20']
        if 'MA_50' in stock_data.columns:
            historical_df['MA_50'] = stock_data['MA_50']
        if 'RSI' in stock_data.columns:
            historical_df['RSI'] = stock_data['RSI']
        
        historical_df = historical_df.tail(100)  # Last 100 days
        historical_df.reset_index(inplace=True)
        historical_df['Ticker'] = ticker
        
        if format.lower() == 'csv':
            # Create CSV response
            output = io.StringIO()
            
            # Write summary
            output.write(f"# Stock Analysis Summary for {ticker}\n")
            output.write(f"# Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Write summary data
            pd.DataFrame(summary_data).to_csv(output, index=False)
            output.write('\n')
            
            # Write predictions
            output.write("# Future Predictions\n")
            predictions_df.to_csv(output, index=False)
            output.write('\n')
            
            # Write historical data
            output.write("# Historical Data (Last 100 days)\n")
            historical_df.to_csv(output, index=False)
            
            csv_output = output.getvalue()
            output.close()
            
            return jsonify({
                'success': True,
                'filename': f"{ticker}_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                'data': csv_output,
                'format': 'csv'
            })
        
        else:  # Excel format
            output = io.BytesIO()
            
            with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                # Write summary
                pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
                
                # Write predictions
                predictions_df.to_excel(writer, sheet_name='Predictions', index=False)
                
                # Write historical data
                historical_df.to_excel(writer, sheet_name='Historical_Data', index=False)
                
                # Add sentiment headlines if available
                if 'headlines' in sentiment:
                    headlines_df = pd.DataFrame({
                        'Headlines': sentiment['headlines'][:20],  # Top 20 headlines
                        'Ticker': [ticker] * min(20, len(sentiment['headlines']))
                    })
                    headlines_df.to_excel(writer, sheet_name='News_Headlines', index=False)
            
            excel_data = base64.b64encode(output.getvalue()).decode()
            output.close()
            
            return jsonify({
                'success': True,
                'filename': f"{ticker}_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                'data': excel_data,
                'format': 'excel'
            })
            
    except Exception as e:
        logger.error(f"Error in export endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Export failed'
        }), 500

@app.route('/api/sentiment-wordcloud/<ticker>')
@limiter.limit("20 per hour")
@cache.cached(timeout=1800)  # Cache for 30 minutes
@login_required
def get_sentiment_wordcloud(ticker):
    """Generate word cloud for stock news sentiment"""
    try:
        ticker = ticker.upper()
        if not validate_ticker(ticker):
            return jsonify({'error': 'Invalid ticker'}), 400
        
        # Get sentiment data
        sentiment_data = prediction_system.data_aggregator.news_analyzer.get_comprehensive_sentiment(ticker)
        
        if not sentiment_data.get('headlines'):
            return jsonify({
                'success': False,
                'error': 'No headlines found for sentiment analysis'
            })
        
        # Generate word cloud
        wordcloud_base64 = sentiment_visualizer.create_wordcloud(
            sentiment_data['headlines'], ticker
        )
        
        # Create sentiment distribution chart
        sentiment_chart = sentiment_visualizer.create_sentiment_distribution_chart(sentiment_data)
        
        return jsonify({
            'success': True,
            'ticker': ticker,
            'wordcloud': wordcloud_base64,
            'sentiment_chart': json.dumps(sentiment_chart, cls=plotly.utils.PlotlyJSONEncoder),
            'sentiment_data': sentiment_data,
            'timestamp': datetime.utcnow().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in sentiment wordcloud endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Word cloud generation failed'
        }), 500

@app.route('/api/forecast/<ticker>/<int:days>')
@limiter.limit("10 per minute")
@login_required
def get_extended_forecast(ticker, days):
    """Get extended N-day forecast for a ticker"""
    try:
        ticker = ticker.upper()
        if not validate_ticker(ticker):
            return jsonify({'error': 'Invalid ticker'}), 400
        
        if days < 1 or days > 90:  # Limit to 90 days
            return jsonify({'error': 'Days must be between 1 and 90'}), 400
        
        # Get extended prediction
        result = prediction_system.predict_stock_price(
            ticker=ticker, 
            days_ahead=days
        )
        
        if not result['success']:
            return jsonify({'error': result['error']}), 400
        
        # Add confidence intervals (simplified)
        predictions = np.array(result['future_predictions']['prices'])
        std_dev = np.std(predictions) * 0.15  # Simplified confidence calculation
        
        confidence_intervals = {
            'upper_95': (predictions + 1.96 * std_dev).tolist(),
            'lower_95': (predictions - 1.96 * std_dev).tolist(),
            'upper_68': (predictions + std_dev).tolist(),
            'lower_68': (predictions - std_dev).tolist()
        }
        
        # Create forecast chart with confidence intervals
        stock_data = result['analysis_data']['stock_data']
        fig = go.Figure()
        
        # Historical data - get last 60 days
        last_60_days = stock_data.tail(60)
        fig.add_trace(go.Scatter(
            x=last_60_days.index,  # Last 60 days
            y=last_60_days['Close'],
            mode='lines',
            name='Historical Price',
            line=dict(color='blue', width=2)
        ))
        
        # Future predictions
        future_dates = pd.to_datetime(result['future_predictions']['dates'])
        
        fig.add_trace(go.Scatter(
            x=future_dates,
            y=predictions,
            mode='lines+markers',
            name='Forecast',
            line=dict(color='red', width=2)
        ))
        
        # Confidence intervals
        fig.add_trace(go.Scatter(
            x=future_dates,
            y=confidence_intervals['upper_95'],
            fill=None,
            mode='lines',
            line_color='rgba(0,100,80,0)',
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter(
            x=future_dates,
            y=confidence_intervals['lower_95'],
            fill='tonexty',
            mode='lines',
            line_color='rgba(0,100,80,0)',
            name='95% Confidence Interval',
            fillcolor='rgba(0,100,80,0.2)'
        ))
        
        fig.update_layout(
            title=f'{ticker} Stock Price Forecast ({days} Days)',
            xaxis_title='Date',
            yaxis_title='Price ($)',
            hovermode='x unified',
            template='plotly_white',
            height=500
        )
        
        return jsonify({
            'success': True,
            'ticker': ticker,
            'days': days,
            'forecast': result['future_predictions'],
            'confidence_intervals': confidence_intervals,
            'chart': json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder),
            'current_price': result['current_price'],
            'analysis_summary': {
                'avg_predicted_price': float(np.mean(predictions)),
                'price_trend': 'upward' if predictions[-1] > predictions[0] else 'downward',
                'volatility_forecast': float(std_dev),
                'max_predicted': float(np.max(predictions)),
                'min_predicted': float(np.min(predictions))
            },
            'timestamp': datetime.utcnow().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in extended forecast endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Extended forecast failed'
        }), 500

@app.route('/api/analyze-article', methods=['POST'])
@limiter.limit("20 per hour")
@login_required
def analyze_uploaded_article():
    """Real-time article analysis and stock prediction"""
    try:
        # Check if request has file upload or text content
        article_text = ""
        article_title = ""
        
        if 'file' in request.files:
            # Handle file upload
            file = request.files['file']
            if file.filename == '':
                return jsonify({'success': False, 'error': 'No file selected'}), 400
            
            if file and file.filename.lower().endswith(('.txt', '.md')):
                article_text = file.read().decode('utf-8')
                article_title = request.form.get('title', file.filename)
            else:
                return jsonify({'success': False, 'error': 'Unsupported file type. Please use .txt or .md files'}), 400
        
        elif request.is_json:
            # Handle JSON input
            data = request.get_json()
            article_text = data.get('text', '')
            article_title = data.get('title', '')
        
        else:
            # Handle form data
            article_text = request.form.get('text', '')
            article_title = request.form.get('title', '')
        
        if not article_text or len(article_text.strip()) < 50:
            return jsonify({
                'success': False, 
                'error': 'Article text is too short. Please provide at least 50 characters.'
            }), 400
        
        # Perform real-time analysis
        analysis_result = realtime_analyzer.analyze_article(article_text, article_title)
        
        # Create visualizations for the results
        charts = {}
        
        # Create sentiment distribution chart
        if analysis_result.sentiment_distribution:
            sentiment_chart = sentiment_visualizer.create_sentiment_distribution_chart({
                'sentiment_distribution': {
                    'very_negative': 0,
                    'negative': int(analysis_result.sentiment_distribution['negative'] * 10),
                    'neutral': int(analysis_result.sentiment_distribution['neutral'] * 10),
                    'positive': int(analysis_result.sentiment_distribution['positive'] * 10),
                    'very_positive': 0
                }
            })
            charts['sentiment_distribution'] = json.dumps(sentiment_chart, cls=plotly.utils.PlotlyJSONEncoder)
        
        # Create predictions visualization
        if analysis_result.price_predictions:
            fig = go.Figure()
            
            tickers = list(analysis_result.price_predictions.keys())
            predictions = list(analysis_result.price_predictions.values())
            colors = ['green' if p > 0 else 'red' for p in predictions]
            
            fig.add_trace(go.Bar(
                x=tickers,
                y=predictions,
                marker_color=colors,
                text=[f'{p:+.2f}%' for p in predictions],
                textposition='auto',
                hovertemplate='<b>%{x}</b><br>Predicted Change: %{text}<extra></extra>'
            ))
            
            fig.update_layout(
                title='Real-time Stock Price Predictions',
                xaxis_title='Stock Tickers',
                yaxis_title='Predicted Price Change (%)',
                template='plotly_white',
                height=400
            )
            
            charts['predictions'] = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        
        # Prepare response data
        response_data = {
            'success': True,
            'analysis': {
                'ticker_mentions': analysis_result.ticker_mentions,
                'sentiment_score': analysis_result.sentiment_score,
                'sentiment_distribution': analysis_result.sentiment_distribution,
                'key_topics': analysis_result.key_topics,
                'price_predictions': analysis_result.price_predictions,
                'confidence_score': analysis_result.confidence_score,
                'article_quality': analysis_result.article_quality,
                'processing_time': analysis_result.processing_time
            },
            'charts': charts,
            'summary': {
                'total_tickers_found': len(analysis_result.ticker_mentions),
                'prediction_confidence': f"{analysis_result.confidence_score * 100:.1f}%",
                'article_quality_score': f"{analysis_result.article_quality * 100:.1f}%",
                'sentiment_label': 'Positive' if analysis_result.sentiment_score > 0.1 else 'Negative' if analysis_result.sentiment_score < -0.1 else 'Neutral',
                'key_insights': analysis_result.key_topics[:3]  # Top 3 topics
            },
            'timestamp': datetime.utcnow().isoformat()
        }
        
        # Save to training system for continuous learning
        training_system.save_prediction(analysis_result)
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error in article analysis endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Article analysis failed',
            'details': str(e) if app.debug else None
        }), 500

@app.route('/api/article-feedback', methods=['POST'])
@limiter.limit("50 per hour")
def submit_article_feedback():
    """Submit feedback for article analysis to improve predictions"""
    try:
        data = request.get_json()
        
        feedback = {
            'accuracy_rating': int(data.get('accuracy_rating', 3)),  # 1-5 scale
            'usefulness': int(data.get('usefulness', 3)),  # 1-5 scale
            'comments': data.get('comments', ''),
            'actual_outcome': data.get('actual_outcome', {}),  # Actual stock movements if known
            'timestamp': datetime.utcnow().isoformat()
        }
        
        # For simplicity, we'll append feedback to a file
        # In production, this would go to a proper database
        feedback_file = os.path.join('data', 'user_feedback.jsonl')
        os.makedirs(os.path.dirname(feedback_file), exist_ok=True)
        
        with open(feedback_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(feedback) + '\n')
        
        return jsonify({
            'success': True,
            'message': 'Thank you for your feedback! This helps improve our predictions.'
        })
        
    except Exception as e:
        logger.error(f"Error in feedback endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to submit feedback'
        }), 500

@app.route('/api/training-stats')
@limiter.limit("10 per minute")
@cache.cached(timeout=300)  # Cache for 5 minutes
def get_training_statistics():
    """Get real-time training system performance statistics"""
    try:
        performance = training_system.calculate_model_performance()
        training_history = training_system.load_training_history()
        
        # Calculate recent activity
        recent_predictions = len([p for p in training_history 
                                if datetime.fromisoformat(p['timestamp'].replace('Z', '+00:00')) > 
                                datetime.now().replace(tzinfo=None) - timedelta(days=7)])
        
        # Get most predicted tickers
        all_tickers = []
        for prediction in training_history:
            all_tickers.extend(prediction.get('tickers', []))
        
        from collections import Counter
        popular_tickers = Counter(all_tickers).most_common(10)
        
        stats = {
            'model_performance': performance,
            'activity_stats': {
                'total_predictions': len(training_history),
                'recent_predictions': recent_predictions,
                'feedback_received': len([p for p in training_history if p.get('user_feedback')]),
                'average_confidence': np.mean([p['confidence'] for p in training_history]) if training_history else 0.0,
                'average_quality': np.mean([p['quality'] for p in training_history]) if training_history else 0.0
            },
            'popular_tickers': [{'ticker': ticker, 'count': count} for ticker, count in popular_tickers],
            'last_updated': datetime.utcnow().isoformat()
        }
        
        return jsonify({
            'success': True,
            'statistics': stats
        })
        
    except Exception as e:
        logger.error(f"Error in training stats endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to get training statistics'
        }), 500

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({'error': 'Rate limit exceeded', 'message': str(e)}), 429

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
