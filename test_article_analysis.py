#!/usr/bin/env python3
"""
Test script to demonstrate the real-time article analysis functionality
"""

import os
import json
from utils.realtime_analysis import RealTimeArticleAnalyzer, RealTimeTrainingSystem

def test_article_analysis():
    """Test the article analysis system with sample data"""
    print("🚀 Testing Real-time Article Analysis System...")
    print("=" * 60)
    
    # Initialize components
    analyzer = RealTimeArticleAnalyzer()
    training_system = RealTimeTrainingSystem()
    
    # Read sample article
    sample_file = "data/sample_article.txt"
    if os.path.exists(sample_file):
        with open(sample_file, 'r', encoding='utf-8') as f:
            article_text = f.read()
        article_title = "Apple Reports Strong Q4 Earnings"
    else:
        # Fallback sample text
        article_text = """
        Apple Inc. (AAPL) reported outstanding quarterly results today, with iPhone sales exceeding Wall Street expectations. 
        The tech giant's revenue reached $89.5 billion, driven by strong performance across all product categories.
        CEO Tim Cook highlighted continued innovation in AI and the successful iPhone 15 launch.
        Analysts from Goldman Sachs raised their price target to $200, citing strong fundamentals.
        Microsoft (MSFT) and Tesla (TSLA) are also performing well in the tech sector.
        """
        article_title = "Sample Tech News Article"
    
    print(f"📄 Analyzing article: '{article_title}'")
    print(f"📝 Article length: {len(article_text)} characters")
    print()
    
    # Perform analysis
    try:
        result = analyzer.analyze_article(article_text, article_title)
        
        print("✅ Analysis Results:")
        print("-" * 40)
        print(f"🎯 Detected Tickers: {len(result.ticker_mentions)}")
        for ticker_info in result.ticker_mentions:
            print(f"   • {ticker_info['ticker']} (confidence: {ticker_info['confidence']:.1%})")
        
        print(f"\n💭 Sentiment Score: {result.sentiment_score:.4f}")
        if result.sentiment_score > 0.1:
            sentiment_label = "Positive 😊"
        elif result.sentiment_score < -0.1:
            sentiment_label = "Negative 😟"
        else:
            sentiment_label = "Neutral 😐"
        print(f"📊 Sentiment: {sentiment_label}")
        
        print(f"\n📈 Stock Price Predictions:")
        if result.price_predictions:
            for ticker, prediction in result.price_predictions.items():
                direction = "📈" if prediction > 0 else "📉"
                print(f"   • {ticker}: {prediction:+.2f}% {direction}")
        else:
            print("   • No specific predictions generated")
        
        print(f"\n🔑 Key Topics:")
        for i, topic in enumerate(result.key_topics[:5], 1):
            print(f"   {i}. {topic}")
        
        print(f"\n⚡ Processing Time: {result.processing_time:.3f} seconds")
        print(f"🎯 Confidence Score: {result.confidence_score:.1%}")
        print(f"📊 Article Quality: {result.article_quality:.1%}")
        
        # Save to training system
        print(f"\n💾 Saving to training system...")
        training_system.save_prediction(result)
        print("✅ Training data saved successfully!")
        
        # Get training stats
        history = training_system.load_training_history()
        print(f"📚 Total training examples: {len(history)}")
        
        if len(history) >= 2:
            performance = training_system.calculate_model_performance()
            print(f"🎯 Model Performance: {json.dumps(performance, indent=2)}")
        
        print("\n🎉 Article analysis test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_article_analysis()
    if success:
        print("\n✨ All tests passed! The article analysis system is ready to use.")
    else:
        print("\n⚠️  Tests failed. Please check the error messages above.")