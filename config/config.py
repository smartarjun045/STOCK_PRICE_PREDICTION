"""
Configuration management for Stock Price Prediction Application
"""
import os
from datetime import timedelta
from typing import Dict, Any

class Config:
    """Base configuration class"""
    
    # Flask Configuration
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    
    # Database Configuration
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or 'sqlite:///stock_prediction.db'
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Redis Configuration for Caching
    REDIS_URL = os.environ.get('REDIS_URL') or 'redis://localhost:6379/0'
    CACHE_TYPE = 'SimpleCache'  # Use simple cache for development
    CACHE_DEFAULT_TIMEOUT = 300  # 5 minutes
    
    # Rate Limiting
    RATELIMIT_STORAGE_URL = None  # Use in-memory storage
    RATELIMIT_DEFAULT = "100 per hour"
    
    # ML Model Configuration
    MODEL_SAVE_PATH = os.path.join(os.getcwd(), 'models', 'saved_models')
    SEQUENCE_LENGTH = 60
    TRAIN_TEST_SPLIT = 0.8
    EPOCHS = 50
    BATCH_SIZE = 32
    
    # Stock Data Configuration
    DEFAULT_START_DATE = '2018-01-01'
    MAX_STOCKS_PER_REQUEST = 10
    CACHE_STOCK_DATA_MINUTES = 15
    
    # News Sentiment Configuration
    NEWS_SOURCES = [
        'https://www.marketwatch.com/investing/stock/',
        'https://finance.yahoo.com/quote/',
        'https://www.reuters.com/markets/companies/'
    ]
    SENTIMENT_CACHE_MINUTES = 30
    
    # Logging Configuration
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
    LOG_FILE = os.path.join(os.getcwd(), 'logs', 'app.log')
    LOG_MAX_BYTES = 10485760  # 10MB
    LOG_BACKUP_COUNT = 5
    
    # Security Configuration
    CORS_ORIGINS = os.environ.get('CORS_ORIGINS', '*').split(',')
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=1)
    JWT_REFRESH_TOKEN_EXPIRES = timedelta(days=30)
    
    # Email Configuration (for alerts)
    MAIL_SERVER = os.environ.get('MAIL_SERVER', 'localhost')
    MAIL_PORT = int(os.environ.get('MAIL_PORT', 587))
    MAIL_USE_TLS = os.environ.get('MAIL_USE_TLS', 'true').lower() in ['true', 'on', '1']
    MAIL_USERNAME = os.environ.get('MAIL_USERNAME')
    MAIL_PASSWORD = os.environ.get('MAIL_PASSWORD')
    
    # External API Keys
    ALPHA_VANTAGE_API_KEY = os.environ.get('ALPHA_VANTAGE_API_KEY')
    FINNHUB_API_KEY = os.environ.get('FINNHUB_API_KEY')
    NEWS_API_KEY = os.environ.get('NEWS_API_KEY')

class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    TESTING = False
    LOG_LEVEL = 'DEBUG'
    
class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    TESTING = False
    
    # Production security settings
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    
    # Use environment variables for sensitive data
    SECRET_KEY = os.environ.get('SECRET_KEY', 'fallback-secret-key-for-dev')

class TestingConfig(Config):
    """Testing configuration"""
    TESTING = True
    SQLALCHEMY_DATABASE_URI = 'sqlite:///:memory:'
    WTF_CSRF_ENABLED = False
    CACHE_TYPE = 'simple'

# Configuration dictionary
config: Dict[str, Any] = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}

def get_config() -> Config:
    """Get configuration based on environment"""
    return config[os.environ.get('FLASK_ENV', 'default')]