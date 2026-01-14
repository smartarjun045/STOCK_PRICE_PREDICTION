# 🚀 Advanced Stock Price Prediction Platform

A comprehensive Flask-based financial analytics dashboard featuring multi-ticker price predictions, real-time news sentiment analysis, user authentication, portfolio tracking, and interactive visualizations.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![Flask](https://img.shields.io/badge/flask-v2.3+-green.svg)
![TensorFlow](https://img.shields.io/badge/tensorflow-v2.13+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## 🌟 Features

### 📊 Stock Price Prediction
- **Individual Stock Analysis**: LSTM-based neural network predictions for any stock ticker
- **Multi-Ticker Comparison**: Side-by-side performance analysis and predictions
- **Advanced ML Models**: Support for LSTM, GRU, and ensemble models
- **Interactive Charts**: Real-time price charts with prediction overlays

### 📰 News Sentiment Analysis
- **Real-Time Article Analysis**: NLP-powered sentiment analysis of financial news
- **Entity Recognition**: Automatic detection of stock tickers and company names
- **Sentiment Impact Prediction**: Predict stock movements based on news sentiment
- **WordCloud Visualizations**: Visual representation of key topics and sentiment

### 🔐 User Management
- **Secure Authentication**: Login, registration, and password reset functionality
- **User Sessions**: Persistent login sessions with secure cookie management
- **Admin Panel**: User management dashboard for administrators
- **Profile Management**: Individual user profiles and preferences

### 📈 Analytics Dashboard
- **Performance Metrics**: Comprehensive stock performance indicators
- **Portfolio Tracking**: Monitor and analyze investment portfolios
- **Data Export**: Download predictions and analytics as CSV/Excel files
- **Responsive Design**: Mobile-friendly interface for all devices

### 🎯 Advanced Features
- **Technical Indicators**: RSI, MACD, Bollinger Bands, and more
- **Risk Assessment**: Volatility analysis and risk metrics
- **Historical Data**: Access to extensive historical stock data

## 🛠️ Technology Stack

- **Backend**: Flask, SQLAlchemy, TensorFlow/Keras
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap
- **Database**: SQLite (development), PostgreSQL (production)
- **ML/AI**: LSTM Neural Networks, NLP with NLTK/spaCy
- **APIs**: Yahoo Finance, Alpha Vantage, News APIs
- **Deployment**: Vercel-ready with serverless configuration

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Git (for cloning and version control)

## 🚀 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/stock-price-prediction.git
cd stock-price-prediction
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data
```python
import nltk
nltk.download('vader_lexicon')
nltk.download('punkt')
nltk.download('stopwords')
```

### 5. Initialize Database
```bash
python create_test_users.py
```

### 6. Run the Application
```bash
python app.py
```

The application will be available at `http://localhost:5000`

## 🔑 Default Login Credentials

- **Admin**: `admin` / `admin123`
- **Demo User**: `demo_user` / `demo123`
- **Test User**: `johndoe` / `password123`

## 📁 Project Structure

```
STOCK_PRICE_PREDICTION/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── vercel.json           # Vercel deployment config
├── .gitignore            # Git ignore rules
├── README.md             # Project documentation
├── create_test_users.py  # Database initialization script
├── config/
│   └── config.py         # Configuration settings
├── templates/
│   ├── index.html        # Main dashboard
│   ├── login.html        # Login page
│   ├── register.html     # Registration page
│   ├── forgot_password.html
│   └── admin_users.html  # Admin panel
├── utils/
│   ├── data_utils.py     # Data fetching and processing
│   ├── ml_utils.py       # Machine learning models
│   ├── analytics_utils.py # Analytics and visualization
│   └── realtime_analysis.py # News analysis
├── models/
│   └── saved_models/     # Trained ML models
├── data/
│   ├── sample_article.txt
│   └── stock_data/       # Cached stock data
├── logs/
│   └── app.log          # Application logs
└── instance/
    └── stock_prediction.db # SQLite database
```

## 🔧 Configuration

### Environment Variables
Create a `.env` file in the root directory:

```env
FLASK_APP=app.py
FLASK_ENV=development
SECRET_KEY=your_secret_key_here
DATABASE_URL=sqlite:///stock_prediction.db
ALPHA_VANTAGE_API_KEY=your_api_key
NEWS_API_KEY=your_news_api_key
```

### API Keys (Optional)
- **Alpha Vantage**: For enhanced stock data (free tier available)
- **News API**: For real-time news sentiment analysis
- **Yahoo Finance**: Free API used as primary data source

## 📊 Usage Examples

### Individual Stock Prediction
```python
# Predict Apple stock for next 7 days
ticker = "AAPL"
days = 7
predictions = predict_stock_price(ticker, days)
```

### Batch Analysis
```python
# Compare multiple stocks
tickers = ["AAPL", "GOOGL", "MSFT", "TSLA"]
comparison_data = compare_multiple_stocks(tickers)
```

### News Sentiment Analysis
```python
# Analyze article sentiment
article_text = "Your news article content here..."
sentiment_score = analyze_article_sentiment(article_text)
```

## 🧪 Testing

Run the test suite:
```bash
# Test article analysis
python test_article_analysis.py

# Test deployment
python test_deployment.py
```

## 🚀 Deployment

### Vercel Deployment
1. Install Vercel CLI: `npm i -g vercel`
2. Login: `vercel login`
3. Deploy: `vercel --prod`

### Traditional Hosting
```bash
# Using Gunicorn
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

## 📈 Performance Optimization

- **Caching**: Redis integration for API response caching
- **Database**: SQLite for development, PostgreSQL for production
- **ML Models**: Pre-trained models for faster predictions
- **Static Files**: CDN integration for static assets

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Your Name** - *Initial work* - [@yourusername](https://github.com/yourusername)

## 🙏 Acknowledgments

- Yahoo Finance for free stock data API
- NLTK team for natural language processing tools
- Flask community for the excellent web framework
- TensorFlow team for machine learning capabilities

## 📞 Support

If you have any questions or need help with setup:

- 📧 Email: your.email@example.com
- 💬 Issues: [GitHub Issues](https://github.com/yourusername/stock-price-prediction/issues)
- 📖 Documentation: [Wiki](https://github.com/yourusername/stock-price-prediction/wiki)

## 🔄 Version History

- **v2.0.0** - Advanced NLP integration, user authentication, admin panel
- **v1.5.0** - Multi-ticker comparison, correlation analysis
- **v1.0.0** - Initial release with basic stock prediction

---

⭐ **Star this repo if you find it helpful!** ⭐