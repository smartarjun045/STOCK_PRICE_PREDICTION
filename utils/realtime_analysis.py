"""
Real-time News Article Analysis System
Advanced NLP processing for uploaded articles with stock prediction capabilities
"""
import os
import re
import json
import logging
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from dataclasses import dataclass

# NLP and ML imports
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.tag import pos_tag
from nltk.chunk import ne_chunk
from nltk.tree import Tree

# Try to import advanced NLP libraries (optional)
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    import spacy
    from spacy import displacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

from fuzzywuzzy import fuzz, process
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

@dataclass
class ArticleAnalysis:
    """Data class for storing article analysis results"""
    ticker_mentions: List[Dict[str, Any]]
    sentiment_score: float
    sentiment_distribution: Dict[str, float]
    key_topics: List[str]
    entity_mentions: List[Dict[str, Any]]
    price_predictions: Dict[str, float]
    confidence_score: float
    article_quality: float
    processing_time: float
    timestamp: str

class StockEntityRecognizer:
    """Advanced entity recognition for stock tickers and companies"""
    
    def __init__(self):
        self.company_ticker_map = self._load_company_ticker_mapping()
        self.financial_keywords = self._load_financial_keywords()
        
    def _load_company_ticker_mapping(self) -> Dict[str, str]:
        """Load comprehensive company to ticker mapping"""
        # Extended mapping of companies to their tickers
        return {
            # Tech companies
            'apple': 'AAPL', 'apple inc': 'AAPL', 'apple computer': 'AAPL',
            'microsoft': 'MSFT', 'microsoft corp': 'MSFT', 'microsoft corporation': 'MSFT',
            'google': 'GOOGL', 'alphabet': 'GOOGL', 'alphabet inc': 'GOOGL',
            'amazon': 'AMZN', 'amazon.com': 'AMZN', 'amazon inc': 'AMZN',
            'tesla': 'TSLA', 'tesla inc': 'TSLA', 'tesla motors': 'TSLA',
            'meta': 'META', 'facebook': 'META', 'meta platforms': 'META',
            'netflix': 'NFLX', 'netflix inc': 'NFLX',
            'nvidia': 'NVDA', 'nvidia corp': 'NVDA', 'nvidia corporation': 'NVDA',
            
            # Financial
            'jpmorgan': 'JPM', 'jp morgan': 'JPM', 'jpmorgan chase': 'JPM',
            'goldman sachs': 'GS', 'goldman': 'GS',
            'morgan stanley': 'MS',
            'bank of america': 'BAC', 'bofa': 'BAC',
            'wells fargo': 'WFC',
            'citigroup': 'C', 'citi': 'C',
            
            # Others
            'walmart': 'WMT', 'wal-mart': 'WMT',
            'coca-cola': 'KO', 'coca cola': 'KO', 'coke': 'KO',
            'disney': 'DIS', 'walt disney': 'DIS',
            'johnson & johnson': 'JNJ', 'j&j': 'JNJ',
            'procter & gamble': 'PG', 'p&g': 'PG',
        }
    
    def _load_financial_keywords(self) -> List[str]:
        """Load financial keywords for context analysis"""
        return [
            'earnings', 'revenue', 'profit', 'loss', 'quarter', 'quarterly',
            'stock', 'shares', 'price', 'market', 'trading', 'investor',
            'dividend', 'merger', 'acquisition', 'ipo', 'buyback',
            'growth', 'decline', 'surge', 'plunge', 'rally', 'correction',
            'bullish', 'bearish', 'volatility', 'volume', 'liquidity',
            'analyst', 'upgrade', 'downgrade', 'target price', 'recommendation'
        ]
    
    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract stock-related entities from text"""
        entities = []
        text_lower = text.lower()
        
        # Find direct ticker mentions (e.g., AAPL, $AAPL)
        ticker_pattern = r'\b(?:\$)?([A-Z]{2,5})\b'
        ticker_matches = re.findall(ticker_pattern, text)
        
        for ticker in ticker_matches:
            if len(ticker) >= 2 and ticker.isalpha():
                confidence = 0.9 if ticker in ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA'] else 0.7
                entities.append({
                    'ticker': ticker,
                    'entity_type': 'ticker',
                    'confidence': confidence,
                    'context': self._extract_context(text, ticker)
                })
        
        # Find company name mentions
        for company, ticker in self.company_ticker_map.items():
            if company in text_lower:
                # Calculate confidence based on context
                context = self._extract_context(text, company)
                financial_context = any(keyword in context.lower() for keyword in self.financial_keywords)
                
                confidence = 0.8 if financial_context else 0.6
                entities.append({
                    'ticker': ticker,
                    'company_name': company.title(),
                    'entity_type': 'company',
                    'confidence': confidence,
                    'context': context
                })
        
        # Remove duplicates and sort by confidence
        unique_entities = {}
        for entity in entities:
            ticker = entity['ticker']
            if ticker not in unique_entities or entity['confidence'] > unique_entities[ticker]['confidence']:
                unique_entities[ticker] = entity
        
        return list(unique_entities.values())
    
    def _extract_context(self, text: str, entity: str, window: int = 50) -> str:
        """Extract context around entity mention"""
        text_lower = text.lower()
        entity_lower = entity.lower()
        
        start = text_lower.find(entity_lower)
        if start == -1:
            return ""
        
        context_start = max(0, start - window)
        context_end = min(len(text), start + len(entity) + window)
        
        return text[context_start:context_end].strip()

class AdvancedSentimentAnalyzer:
    """Advanced sentiment analysis using multiple models"""
    
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
        self.financial_sentiment_pipeline = None
        
        # Try to load financial sentiment model
        if TRANSFORMERS_AVAILABLE:
            try:
                self.financial_sentiment_pipeline = pipeline(
                    "sentiment-analysis",
                    model="ProsusAI/finbert",
                    tokenizer="ProsusAI/finbert"
                )
                logger.info("Loaded FinBERT model for financial sentiment analysis")
            except Exception as e:
                logger.warning(f"Could not load FinBERT model: {e}")
                # Fallback to general sentiment model
                try:
                    self.financial_sentiment_pipeline = pipeline(
                        "sentiment-analysis",
                        model="cardiffnlp/twitter-roberta-base-sentiment-latest"
                    )
                    logger.info("Loaded RoBERTa model for sentiment analysis")
                except Exception as e2:
                    logger.warning(f"Could not load RoBERTa model: {e2}")
    
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Comprehensive sentiment analysis"""
        # NLTK VADER sentiment
        vader_scores = self.sia.polarity_scores(text)
        
        result = {
            'compound': vader_scores['compound'],
            'positive': vader_scores['pos'],
            'negative': vader_scores['neg'],
            'neutral': vader_scores['neu'],
            'confidence': abs(vader_scores['compound'])
        }
        
        # Advanced transformer-based sentiment if available
        if self.financial_sentiment_pipeline:
            try:
                # Split text into chunks to avoid token limits
                chunks = self._split_text(text, max_length=500)
                transformer_scores = []
                
                for chunk in chunks:
                    if len(chunk.strip()) > 10:  # Only process meaningful chunks
                        pred = self.financial_sentiment_pipeline(chunk)
                        if isinstance(pred, list) and len(pred) > 0:
                            transformer_scores.append(pred[0])
                
                if transformer_scores:
                    # Aggregate transformer results
                    avg_score = self._aggregate_transformer_scores(transformer_scores)
                    result['transformer_sentiment'] = avg_score
                    result['model_agreement'] = self._calculate_agreement(result)
                    
            except Exception as e:
                logger.error(f"Error in transformer sentiment analysis: {e}")
        
        return result
    
    def _split_text(self, text: str, max_length: int = 500) -> List[str]:
        """Split text into chunks for processing"""
        sentences = sent_tokenize(text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < max_length:
                current_chunk += " " + sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _aggregate_transformer_scores(self, scores: List[Dict]) -> Dict[str, float]:
        """Aggregate multiple transformer sentiment scores"""
        if not scores:
            return {'label': 'NEUTRAL', 'score': 0.5}
        
        # Map labels to numeric values
        label_mapping = {
            'POSITIVE': 1.0, 'BULLISH': 1.0,
            'NEGATIVE': -1.0, 'BEARISH': -1.0,
            'NEUTRAL': 0.0
        }
        
        weighted_scores = []
        total_confidence = 0
        
        for score in scores:
            label = score.get('label', 'NEUTRAL').upper()
            confidence = score.get('score', 0.5)
            
            numeric_score = label_mapping.get(label, 0.0)
            weighted_scores.append(numeric_score * confidence)
            total_confidence += confidence
        
        if total_confidence > 0:
            avg_score = sum(weighted_scores) / total_confidence
        else:
            avg_score = 0.0
        
        return {
            'score': avg_score,
            'confidence': total_confidence / len(scores),
            'num_predictions': len(scores)
        }
    
    def _calculate_agreement(self, sentiment_results: Dict) -> float:
        """Calculate agreement between different sentiment models"""
        vader_sentiment = sentiment_results.get('compound', 0)
        transformer_sentiment = sentiment_results.get('transformer_sentiment', {}).get('score', 0)
        
        # Normalize VADER score to match transformer range
        vader_normalized = np.tanh(vader_sentiment * 2)  # Map to [-1, 1] range
        
        # Calculate agreement as inverse of absolute difference
        difference = abs(vader_normalized - transformer_sentiment)
        agreement = 1 - (difference / 2)  # Scale to [0, 1]
        
        return max(0, agreement)

class RealTimeArticleAnalyzer:
    """Main class for real-time article analysis and stock prediction"""
    
    def __init__(self):
        self.entity_recognizer = StockEntityRecognizer()
        self.sentiment_analyzer = AdvancedSentimentAnalyzer()
        
        # Initialize NLTK components
        self._initialize_nltk()
        
        # Load pre-trained topic model if available
        self.topic_keywords = self._load_topic_keywords()
    
    def _initialize_nltk(self):
        """Download required NLTK data"""
        required_data = [
            'punkt', 'stopwords', 'averaged_perceptron_tagger',
            'maxent_ne_chunker', 'words', 'vader_lexicon'
        ]
        
        for data in required_data:
            try:
                nltk.data.find(f'tokenizers/{data}')
            except LookupError:
                try:
                    nltk.download(data, quiet=True)
                except:
                    pass  # Skip if download fails
    
    def _load_topic_keywords(self) -> Dict[str, List[str]]:
        """Load topic classification keywords"""
        return {
            'earnings': ['earnings', 'revenue', 'profit', 'quarter', 'eps', 'guidance'],
            'merger_acquisition': ['merger', 'acquisition', 'buyout', 'takeover', 'deal'],
            'product_launch': ['launch', 'release', 'product', 'service', 'innovation'],
            'regulatory': ['fda', 'sec', 'regulation', 'compliance', 'lawsuit', 'settlement'],
            'executive': ['ceo', 'cfo', 'executive', 'leadership', 'management'],
            'market_trend': ['market', 'trend', 'sector', 'industry', 'competition']
        }
    
    def analyze_article(self, text: str, title: str = "") -> ArticleAnalysis:
        """Comprehensive article analysis for stock prediction"""
        start_time = datetime.now()
        
        # Combine title and text for analysis
        full_text = f"{title}. {text}" if title else text
        
        # Extract entities and tickers
        entities = self.entity_recognizer.extract_entities(full_text)
        
        # Perform sentiment analysis
        sentiment = self.sentiment_analyzer.analyze_sentiment(full_text)
        
        # Extract key topics
        topics = self._extract_topics(full_text)
        
        # Calculate article quality metrics
        quality_score = self._calculate_article_quality(full_text, entities)
        
        # Generate stock predictions
        predictions = self._generate_stock_predictions(entities, sentiment, topics, quality_score)
        
        # Calculate overall confidence
        confidence = self._calculate_confidence(sentiment, entities, quality_score)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return ArticleAnalysis(
            ticker_mentions=entities,
            sentiment_score=sentiment['compound'],
            sentiment_distribution={
                'positive': sentiment['positive'],
                'negative': sentiment['negative'],
                'neutral': sentiment['neutral']
            },
            key_topics=topics,
            entity_mentions=entities,
            price_predictions=predictions,
            confidence_score=confidence,
            article_quality=quality_score,
            processing_time=processing_time,
            timestamp=datetime.now().isoformat()
        )
    
    def _extract_topics(self, text: str) -> List[str]:
        """Extract key topics from the article"""
        topics = []
        text_lower = text.lower()
        
        for topic, keywords in self.topic_keywords.items():
            matches = sum(1 for keyword in keywords if keyword in text_lower)
            if matches >= 2:  # Require at least 2 keyword matches
                topics.append(topic)
        
        # Add custom topic extraction based on word frequency
        words = word_tokenize(text_lower)
        stop_words = set(stopwords.words('english'))
        filtered_words = [w for w in words if w.isalpha() and w not in stop_words and len(w) > 3]
        
        from collections import Counter
        word_freq = Counter(filtered_words)
        
        # Add most frequent relevant words as topics
        for word, freq in word_freq.most_common(5):
            if freq >= 3 and word in self.entity_recognizer.financial_keywords:
                if word not in [topic.replace('_', ' ') for topic in topics]:
                    topics.append(word)
        
        return topics[:10]  # Return top 10 topics
    
    def _calculate_article_quality(self, text: str, entities: List[Dict]) -> float:
        """Calculate article quality score"""
        score = 0.0
        
        # Length score (optimal range: 500-2000 characters)
        length = len(text)
        if 500 <= length <= 2000:
            score += 0.3
        elif 200 <= length < 500 or 2000 < length <= 5000:
            score += 0.2
        elif length > 100:
            score += 0.1
        
        # Entity relevance score
        high_confidence_entities = [e for e in entities if e['confidence'] > 0.7]
        if high_confidence_entities:
            score += 0.3
        elif entities:
            score += 0.2
        
        # Financial keyword density
        financial_words = len([w for w in word_tokenize(text.lower()) 
                             if w in self.entity_recognizer.financial_keywords])
        total_words = len(word_tokenize(text))
        if total_words > 0:
            density = financial_words / total_words
            score += min(0.2, density * 10)  # Cap at 0.2
        
        # Sentence structure (not too short, not too long)
        sentences = sent_tokenize(text)
        if sentences:
            avg_sentence_length = sum(len(word_tokenize(s)) for s in sentences) / len(sentences)
            if 10 <= avg_sentence_length <= 30:
                score += 0.2
            elif 5 <= avg_sentence_length < 10 or 30 < avg_sentence_length <= 50:
                score += 0.1
        
        return min(1.0, score)
    
    def _generate_stock_predictions(self, entities: List[Dict], sentiment: Dict, 
                                   topics: List[str], quality: float) -> Dict[str, float]:
        """Generate stock price movement predictions"""
        predictions = {}
        
        for entity in entities:
            ticker = entity['ticker']
            
            # Base prediction from sentiment
            base_prediction = sentiment['compound'] * 100  # Convert to percentage
            
            # Adjust based on topic relevance
            topic_multiplier = 1.0
            if 'earnings' in topics:
                topic_multiplier *= 1.5  # Earnings news has higher impact
            if 'merger_acquisition' in topics:
                topic_multiplier *= 1.3
            if 'regulatory' in topics:
                topic_multiplier *= 1.2
            
            # Adjust based on entity confidence
            confidence_multiplier = entity['confidence']
            
            # Adjust based on article quality
            quality_multiplier = 0.5 + (quality * 0.5)  # Scale from 0.5 to 1.0
            
            # Calculate final prediction
            prediction = base_prediction * topic_multiplier * confidence_multiplier * quality_multiplier
            
            # Cap predictions at reasonable levels
            prediction = max(-50, min(50, prediction))  # Cap at ±50%
            
            predictions[ticker] = round(prediction, 2)
        
        return predictions
    
    def _calculate_confidence(self, sentiment: Dict, entities: List[Dict], quality: float) -> float:
        """Calculate overall prediction confidence"""
        # Sentiment confidence
        sentiment_confidence = sentiment.get('confidence', abs(sentiment['compound']))
        
        # Entity confidence (average of all entities)
        if entities:
            entity_confidence = np.mean([e['confidence'] for e in entities])
        else:
            entity_confidence = 0.0
        
        # Model agreement (if available)
        agreement = sentiment.get('model_agreement', 0.5)
        
        # Combine all factors
        confidence = (
            sentiment_confidence * 0.4 +
            entity_confidence * 0.3 +
            quality * 0.2 +
            agreement * 0.1
        )
        
        return min(1.0, confidence)

class RealTimeTrainingSystem:
    """System to continuously learn from uploaded articles and outcomes"""
    
    def __init__(self, data_path: str = "data/realtime_training"):
        self.data_path = data_path
        os.makedirs(data_path, exist_ok=True)
        
        self.training_data_file = os.path.join(data_path, "article_predictions.jsonl")
        self.model_performance_file = os.path.join(data_path, "model_performance.json")
    
    def save_prediction(self, analysis: ArticleAnalysis, user_feedback: Optional[Dict] = None):
        """Save article analysis and prediction for training"""
        training_record = {
            'timestamp': analysis.timestamp,
            'tickers': [e['ticker'] for e in analysis.ticker_mentions],
            'sentiment_score': analysis.sentiment_score,
            'topics': analysis.key_topics,
            'predictions': analysis.price_predictions,
            'confidence': analysis.confidence_score,
            'quality': analysis.article_quality,
            'user_feedback': user_feedback,
            'processing_time': analysis.processing_time
        }
        
        # Append to training data file
        with open(self.training_data_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(training_record) + '\n')
    
    def load_training_history(self) -> List[Dict]:
        """Load historical training data"""
        if not os.path.exists(self.training_data_file):
            return []
        
        training_data = []
        with open(self.training_data_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    training_data.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue
        
        return training_data
    
    def calculate_model_performance(self) -> Dict[str, float]:
        """Calculate current model performance metrics"""
        training_data = self.load_training_history()
        
        if not training_data:
            return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0}
        
        # Simple performance calculation based on user feedback
        feedback_data = [d for d in training_data if d.get('user_feedback')]
        
        if not feedback_data:
            return {'accuracy': 0.5, 'precision': 0.5, 'recall': 0.5}
        
        correct_predictions = sum(1 for d in feedback_data 
                                if d['user_feedback'].get('accuracy_rating', 0) >= 3)
        
        accuracy = correct_predictions / len(feedback_data)
        
        # Calculate average confidence for correct vs incorrect predictions
        correct_confidence = np.mean([d['confidence'] for d in feedback_data 
                                    if d['user_feedback'].get('accuracy_rating', 0) >= 3])
        
        performance = {
            'accuracy': accuracy,
            'precision': correct_confidence if not np.isnan(correct_confidence) else 0.5,
            'recall': accuracy,  # Simplified for now
            'total_predictions': len(training_data),
            'feedback_count': len(feedback_data)
        }
        
        # Save performance metrics
        with open(self.model_performance_file, 'w') as f:
            json.dump(performance, f, indent=2)
        
        return performance