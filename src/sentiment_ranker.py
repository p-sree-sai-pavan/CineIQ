import pandas as pd
import os
import hashlib
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv

load_dotenv()

# Global index to store movie sentiments
MOVIE_SENTIMENTS = {}

_hasher = None
_vader = None
_distilbert = None
_model_type = os.getenv("SENTIMENT_MODEL", "vader").lower()

def build_sentiment_index(imdb_reviews_df, model_type="vader"):
    print(f"Initializing sentiment engine using {model_type}...")
    
    analyzer = None
    distilbert_pipeline = None
    
    if model_type == "distilbert":
        from transformers import pipeline
        # Use a lightweight sentiment model for speed
        distilbert_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", device=-1)
    else:
        analyzer = SentimentIntensityAnalyzer()
        
    def hash_movie_to_review(movie_id):
        # Deterministically assign an IMDB review index to a movie_id to simulate per-movie reviews
        if imdb_reviews_df.empty: return "Good movie."
        idx = int(hashlib.sha256(str(movie_id).encode()).hexdigest(), 16) % len(imdb_reviews_df)
        return imdb_reviews_df.iloc[idx]['review']
        
    return hash_movie_to_review, analyzer, distilbert_pipeline

def init_sentiment_engine(imdb_reviews_df):
    global _hasher, _vader, _distilbert, _model_type
    _hasher, _vader, _distilbert = build_sentiment_index(imdb_reviews_df, _model_type)

def get_sentiment_score(movie_id: int) -> float:
    global _hasher, _vader, _distilbert, _model_type
    
    if movie_id in MOVIE_SENTIMENTS:
        return MOVIE_SENTIMENTS[movie_id]
        
    if _hasher is None:
        return 0.0

    review_text = _hasher(movie_id)
    # Truncate review to 512 chars for speed and model limits
    review_text = (review_text[:509] + '...') if len(review_text) > 512 else review_text
    
    if _model_type == "distilbert" and _distilbert:
        try:
            res = _distilbert(review_text)[0]
            # Convert to -1 to 1 scale
            score = res['score'] if res['label'] == 'POSITIVE' else -res['score']
        except:
            score = 0.0
    else: # VADER default
        score = _vader.polarity_scores(review_text)["compound"]
        
    MOVIE_SENTIMENTS[movie_id] = score
    return score

def rerank(df: pd.DataFrame, sentiment_weight=0.2) -> pd.DataFrame:
    df = df.copy()
    df["sentiment_score"] = df["movieId"].apply(get_sentiment_score)
    df["final_score"] = ((1 - sentiment_weight) * df["hybrid_score"]) + (sentiment_weight * df["sentiment_score"])
    return df.sort_values("final_score", ascending=False)