"""
Vercel-optimized Flask application for Stock Price Prediction Platform
"""
import os
import json
import logging
from datetime import datetime
from flask import Flask, jsonify, request, render_template_string

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key')

# Simple HTML templates as strings (to avoid template folder issues)
LOGIN_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Stock Prediction App - Login</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; max-width: 400px; margin: 50px auto; padding: 20px; }
        .form-group { margin-bottom: 15px; position: relative; }
        label { display: block; margin-bottom: 5px; font-weight: bold; }
        input[type="text"], input[type="password"], input[type="email"] {
            width: 100%; padding: 10px 40px 10px 10px; border: 1px solid #ddd; border-radius: 4px; box-sizing: border-box;
        }
        button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; width: 100%; }
        button:hover { background: #0056b3; }
        .error { color: red; margin-top: 10px; }
        .success { color: green; margin-top: 10px; }
        .link { text-align: center; margin-top: 15px; }
        .link a { color: #007bff; text-decoration: none; }
        .header { text-align: center; margin-bottom: 30px; }
        .password-toggle { position: absolute; right: 10px; top: 50%; transform: translateY(-50%); cursor: pointer; color: #aaa; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🚀 Stock Prediction Platform</h1>
        <p>Login to access advanced analytics</p>
    </div>
    
    <form method="POST" action="/login">
        <div class="form-group">
            <label for="username">Username:</label>
            <input type="text" id="username" name="username" required>
        </div>
        <div class="form-group" style="position: relative;">
            <label for="password">Password:</label>
            <input type="password" id="password" name="password" required style="padding-right: 40px;">
            <span class="password-toggle" id="togglePassword" style="position: absolute; right: 10px; top: 35px;">👁️</span>
        </div>
        <button type="submit">Login</button>
    </form>
    
    <div class="link">
        <p>Don't have an account? <a href="/register">Register here</a></p>
        <p><a href="/forgot-password">Forgot Password?</a></p>
    </div>
    
    <script>
        document.getElementById('togglePassword').addEventListener('click', function() {
            const passwordField = document.getElementById('password');
            const type = passwordField.getAttribute('type') === 'password' ? 'text' : 'password';
            passwordField.setAttribute('type', type);
            this.textContent = type === 'password' ? '👁️' : '🙈';
        });
    </script>
</body>
</html>
"""

DASHBOARD_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Stock Prediction Dashboard</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 30px; color: #333; }
        .card { background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }
        button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
        button:hover { background: #0056b3; }
        input[type="text"], textarea { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 4px; margin: 5px 0; }
        .result { background: #e9ecef; padding: 15px; border-radius: 4px; margin-top: 15px; }
        .logout { float: right; background: #dc3545; }
        .logout:hover { background: #c82333; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 Stock Prediction Dashboard</h1>
            <p>Advanced Analytics Platform</p>
            <button class="logout" onclick="logout()">Logout</button>
        </div>
        
        <div class="grid">
            <div class="card">
                <h3>🔮 Stock Prediction</h3>
                <p>Get AI-powered predictions for stock prices</p>
                <input type="text" id="ticker" placeholder="Enter stock ticker (e.g., AAPL)" value="AAPL">
                <br><button onclick="predictStock()">Predict Stock</button>
                <div id="prediction-result" class="result" style="display: none;"></div>
            </div>
            
            <div class="card">
                <h3>📰 Article Analysis</h3>
                <p>Analyze news articles for market sentiment</p>
                <textarea id="article" placeholder="Paste article text here..." rows="4"></textarea>
                <br><button onclick="analyzeArticle()">Analyze Article</button>
                <div id="analysis-result" class="result" style="display: none;"></div>
            </div>
            
            <div class="card">
                <h3>📈 Market Status</h3>
                <p>Real-time market information</p>
                <button onclick="getMarketStatus()">Get Market Status</button>
                <div id="market-result" class="result" style="display: none;"></div>
            </div>
        </div>
    </div>

    <script>
        async function predictStock() {
            const ticker = document.getElementById('ticker').value.toUpperCase();
            const resultDiv = document.getElementById('prediction-result');
            
            if (!ticker) {
                alert('Please enter a stock ticker');
                return;
            }
            
            resultDiv.style.display = 'block';
            resultDiv.innerHTML = '⏳ Loading prediction...';
            
            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ ticker: ticker })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    resultDiv.innerHTML = `
                        <h4>📊 ${data.ticker} Prediction</h4>
                        <p><strong>Company:</strong> ${data.company_name}</p>
                        <p><strong>Current Price:</strong> $${data.current_price.toFixed(2)}</p>
                        <p><strong>Change:</strong> ${data.price_change > 0 ? '+' : ''}${data.price_change.toFixed(2)} (${data.price_change_pct.toFixed(2)}%)</p>
                        <p><strong>Trend:</strong> ${data.trend}</p>
                        <p><strong>Prediction:</strong> ${data.prediction || 'Analysis complete'}</p>
                    `;
                } else {
                    resultDiv.innerHTML = `❌ Error: ${data.error}`;
                }
            } catch (error) {
                resultDiv.innerHTML = `❌ Error: ${error.message}`;
            }
        }
        
        async function analyzeArticle() {
            const article = document.getElementById('article').value;
            const resultDiv = document.getElementById('analysis-result');
            
            if (!article || article.length < 50) {
                alert('Please enter at least 50 characters of article text');
                return;
            }
            
            resultDiv.style.display = 'block';
            resultDiv.innerHTML = '⏳ Analyzing article...';
            
            try {
                const response = await fetch('/api/analyze-article', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text: article })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    const analysis = data.analysis;
                    resultDiv.innerHTML = `
                        <h4>📰 Article Analysis Results</h4>
                        <p><strong>Sentiment:</strong> ${analysis.sentiment_label} (${analysis.sentiment_score.toFixed(2)})</p>
                        <p><strong>Detected Tickers:</strong> ${analysis.detected_tickers.join(', ') || 'None'}</p>
                        <p><strong>Confidence:</strong> ${(analysis.confidence_score * 100).toFixed(1)}%</p>
                    `;
                } else {
                    resultDiv.innerHTML = `❌ Error: ${data.error}`;
                }
            } catch (error) {
                resultDiv.innerHTML = `❌ Error: ${error.message}`;
            }
        }
        
        async function getMarketStatus() {
            const resultDiv = document.getElementById('market-result');
            resultDiv.style.display = 'block';
            resultDiv.innerHTML = '⏳ Getting market status...';
            
            try {
                const response = await fetch('/api/market-status');
                const data = await response.json();
                
                resultDiv.innerHTML = `
                    <h4>📈 Market Status</h4>
                    <p><strong>Status:</strong> ${data.status}</p>
                    <p><strong>Time:</strong> ${new Date(data.timestamp).toLocaleString()}</p>
                    <p><strong>Server:</strong> ${data.server_info}</p>
                `;
            } catch (error) {
                resultDiv.innerHTML = `❌ Error: ${error.message}`;
            }
        }
        
        function logout() {
            if (confirm('Are you sure you want to logout?')) {
                window.location.href = '/logout';
            }
        }
    </script>
</body>
</html>
"""

# Routes
@app.route('/')
def index():
    """Landing page"""
    return jsonify({
        'message': '🚀 Stock Prediction Platform API',
        'version': '2.0.0',
        'status': 'active',
        'endpoints': [
            '/dashboard - Main application dashboard',
            '/api/health - Health check',
            '/api/predict - Stock predictions', 
            '/api/analyze-article - Article sentiment analysis',
            '/api/market-status - Market information'
        ],
        'timestamp': datetime.utcnow().isoformat()
    })

@app.route('/dashboard')
def dashboard():
    """Main dashboard"""
    return render_template_string(DASHBOARD_TEMPLATE)

@app.route('/login')
def login():
    """Login page"""
    return render_template_string(LOGIN_TEMPLATE)

@app.route('/register')
def register():
    """Register page"""
    return jsonify({
        'message': 'Registration temporarily disabled in demo mode',
        'demo_login': 'Use any credentials to access dashboard',
        'redirect': '/dashboard'
    })

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    """Forgot password page"""
    if request.method == 'POST':
        data = request.get_json() or {}
        email = data.get('email', request.form.get('email', '')).strip().lower()
        
        if not email:
            return jsonify({
                'success': False,
                'message': 'Please enter your email address'
            }), 400
        
        # Basic email validation
        import re
        email_regex = r'^[^\s@]+@[^\s@]+\.[^\s@]+$'
        if not re.match(email_regex, email):
            return jsonify({
                'success': False,
                'message': 'Please enter a valid email address'
            }), 400
        
        # Simulate password reset process
        logger.info(f"Password reset requested for email: {email}")
        
        return jsonify({
            'success': True,
            'message': f'If an account with email {email} exists, a password reset link has been sent.',
            'demo_note': 'Demo Mode: In production, this would send a real email with reset instructions.'
        })
    
    # Return simple forgot password form
    forgot_template = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Forgot Password - Stock Prediction App</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body { font-family: Arial, sans-serif; max-width: 400px; margin: 50px auto; padding: 20px; }
            .form-group { margin-bottom: 15px; }
            label { display: block; margin-bottom: 5px; font-weight: bold; }
            input[type="email"] { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 4px; box-sizing: border-box; }
            button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; width: 100%; }
            button:hover { background: #0056b3; }
            .link { text-align: center; margin-top: 15px; }
            .link a { color: #007bff; text-decoration: none; }
            .header { text-align: center; margin-bottom: 30px; }
            .message { padding: 10px; margin: 10px 0; border-radius: 4px; }
            .success { background: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
            .error { background: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🔑 Reset Password</h1>
            <p>Enter your email to reset your password</p>
        </div>
        
        <div id="message"></div>
        
        <form id="forgotForm">
            <div class="form-group">
                <label for="email">Email Address:</label>
                <input type="email" id="email" name="email" required placeholder="Enter your registered email">
            </div>
            <button type="submit">Send Reset Link</button>
        </form>
        
        <div class="link">
            <p>Remember your password? <a href="/login">Sign in here</a></p>
            <p>Don't have an account? <a href="/register">Register here</a></p>
        </div>
        
        <script>
            document.getElementById('forgotForm').addEventListener('submit', async function(e) {
                e.preventDefault();
                const email = document.getElementById('email').value;
                const messageDiv = document.getElementById('message');
                
                try {
                    const response = await fetch('/forgot-password', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ email: email })
                    });
                    
                    const data = await response.json();
                    
                    if (data.success) {
                        messageDiv.innerHTML = `
                            <div class="message success">
                                ✅ ${data.message}<br>
                                <small>${data.demo_note}</small>
                            </div>
                        `;
                        document.getElementById('forgotForm').reset();
                    } else {
                        messageDiv.innerHTML = `<div class="message error">❌ ${data.message}</div>`;
                    }
                } catch (error) {
                    messageDiv.innerHTML = `<div class="message error">❌ Error: ${error.message}</div>`;
                }
            });
        </script>
    </body>
    </html>
    """
    
    return forgot_template

@app.route('/logout')
def logout():
    """Logout"""
    return jsonify({
        'message': 'Logged out successfully',
        'redirect': '/login'
    })

# API Routes
@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Stock Prediction Platform',
        'version': '2.0.0',
        'timestamp': datetime.utcnow().isoformat(),
        'server': 'Vercel Serverless'
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Basic stock prediction endpoint"""
    try:
        data = request.get_json() or {}
        ticker = data.get('ticker', 'AAPL').upper()
        
        # Validate ticker
        if not ticker or len(ticker) > 10 or not ticker.replace('.', '').isalnum():
            return jsonify({
                'success': False,
                'error': 'Invalid ticker symbol'
            }), 400
        
        # Mock stock data (replace with real API in production)
        import random
        current_price = round(random.uniform(100, 300), 2)
        price_change = round(random.uniform(-5, 5), 2)
        price_change_pct = round((price_change / current_price) * 100, 2)
        
        # Simple trend analysis
        trend = "upward" if price_change > 0 else "downward" if price_change < 0 else "neutral"
        
        response_data = {
            'success': True,
            'ticker': ticker,
            'current_price': current_price,
            'price_change': price_change,
            'price_change_pct': price_change_pct,
            'company_name': f"{ticker} Corporation",
            'trend': trend,
            'prediction': f"Based on analysis, {ticker} shows {trend} momentum",
            'timestamp': datetime.utcnow().isoformat(),
            'note': 'Demo mode - using simulated data'
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error in prediction endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Prediction failed',
            'details': str(e)
        }), 500

@app.route('/api/analyze-article', methods=['POST'])
def analyze_article():
    """Basic article analysis"""
    try:
        data = request.get_json() or {}
        article_text = data.get('text', '')
        
        if len(article_text) < 50:
            return jsonify({
                'success': False,
                'error': 'Article text too short (minimum 50 characters)'
            }), 400
        
        # Simple sentiment analysis (replace with real NLP in production)
        positive_words = ['good', 'great', 'excellent', 'positive', 'up', 'gain', 'profit', 'bullish', 'strong']
        negative_words = ['bad', 'terrible', 'poor', 'negative', 'down', 'loss', 'decline', 'bearish', 'weak']
        
        text_lower = article_text.lower()
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        sentiment_score = (positive_count - negative_count) / max(len(article_text.split()) / 10, 1)
        sentiment_score = max(-1, min(1, sentiment_score))  # Clamp between -1 and 1
        
        if sentiment_score > 0.1:
            sentiment_label = 'Positive'
        elif sentiment_score < -0.1:
            sentiment_label = 'Negative'
        else:
            sentiment_label = 'Neutral'
        
        # Simple ticker detection
        import re
        ticker_pattern = r'\b[A-Z]{2,5}\b'
        potential_tickers = re.findall(ticker_pattern, article_text.upper())
        
        # Filter common words
        common_words = {'THE', 'AND', 'OR', 'BUT', 'IN', 'ON', 'AT', 'TO', 'FOR', 'OF', 'WITH', 'BY'}
        tickers = [t for t in potential_tickers if t not in common_words][:5]
        
        response_data = {
            'success': True,
            'analysis': {
                'sentiment_score': sentiment_score,
                'sentiment_label': sentiment_label,
                'detected_tickers': tickers,
                'confidence_score': 0.75,
                'processing_time': 0.1,
                'word_count': len(article_text.split())
            },
            'note': 'Demo mode - using simplified analysis'
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error in article analysis: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Article analysis failed'
        }), 500

@app.route('/api/market-status')
def market_status():
    """Get market status"""
    try:
        # Mock market status
        import random
        
        statuses = ['Open', 'Closed', 'Pre-market', 'After-hours']
        current_status = random.choice(statuses)
        
        return jsonify({
            'status': current_status,
            'timestamp': datetime.utcnow().isoformat(),
            'server_info': 'Vercel Serverless Function',
            'uptime': 'Available',
            'note': 'Demo mode - simulated market data'
        })
        
    except Exception as e:
        logger.error(f"Error getting market status: {str(e)}")
        return jsonify({
            'error': 'Failed to get market status'
        }), 500

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'error': 'Endpoint not found',
        'available_endpoints': ['/', '/dashboard', '/api/health', '/api/predict', '/api/analyze-article', '/api/market-status']
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'error': 'Internal server error',
        'message': 'Something went wrong on our end'
    }), 500

# Main handler for Vercel
def handler(request, response):
    return app(request, response)

# For local development
if __name__ == "__main__":
    app.run(debug=False)