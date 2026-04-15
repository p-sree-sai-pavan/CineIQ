from src.data_loader import load_data
from src.preprocess import preprocess
from src.content_recommender import ContentRecommender
from src.svd_recommender import SVDRecommender
from src.hybrid_recommender import HybridRecommender
from src.sentiment_ranker import rerank
from src.explainer import explain, lime_explain
from src.model_cache import cache_is_fresh, save_models, load_models
import src.mlflow_tracker as mlflow_tracker

movies, ratings, links, tmdb_movies, tmdb_credits, imdb_reviews = load_data()
movies_final, ratings_filtered = preprocess(movies, ratings, links, tmdb_movies, tmdb_credits)

content_weight = 0.4
svd_weight = 0.6
hybrid = HybridRecommender(content_weight=content_weight, svd_weight=svd_weight)

if cache_is_fresh():
    content_rec, svd_rec = load_models()
else:
    print("\n" + "="*80)
    print("🚨 CRITICAL OOM PROTECTION TRIGGERED 🚨")
    print("The ML-25M dataset is too large to train cleanly on a standard laptop.")
    print("Please run the `scripts/colab_train.py` script online (e.g. Google Colab free tier).")
    print("Download the resulting `content_rec.pkl` and `svd_rec.pkl` files,")
    print("and place them into this computer's `models/` directory to continue.")
    print("="*80 + "\n")
    raise RuntimeError("Missing pre-trained models. See console instructions above.")

def get_recommendations(user_id: int, seed_movie_id: int = None, n=10, explain_type="rule"):
    seen = ratings_filtered[ratings_filtered["userId"] == user_id]["movieId"].tolist()
    seed = seed_movie_id or (seen[-1] if seen else movies_final["movieId"].iloc[0])

    content_df = content_rec.recommend(seed, n=20)
    svd_list   = svd_rec.recommend(user_id, seen, n=20)
    
    result = hybrid.combine(content_df, svd_list, movies_final)
    result = rerank(result)
    
    if explain_type == "lime":
        result["explanation"] = result.apply(lambda row: lime_explain(row["movieId"], user_id, content_rec, movies_final), axis=1)
    else:
        result["explanation"] = result.apply(explain, axis=1)
        
    return result[["movieId", "title", "final_score", "explanation"]].head(n).to_dict("records")

def get_similar(movie_id: int, n=10):
    return content_rec.recommend(movie_id, n=n).to_dict("records")