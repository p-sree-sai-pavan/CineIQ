"""
Copy this script to Google Colab to train your CineIQ models online on the 25M dataset!

Steps for Colab:
1. !pip install pandas scikit-learn scikit-surprise
2. Upload or download your ml-25m and tmdb datasets to the colab filesystem
3. Run this script
4. Download the generated `content_rec.pkl` and `svd_rec.pkl`
5. Place them locally inside your laptop's `CineIQ/cineiq/models/` directory
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split
import joblib
import ast
import os

print("1. Loading Data...")
# Update these paths in Colab if needed
movies = pd.read_csv("data/ml-25m/movies.csv")
ratings = pd.read_csv("data/ml-25m/ratings.csv")
links = pd.read_csv("data/ml-25m/links.csv")

try:
    tmdb_movies = pd.read_csv("data/tmdb/tmdb_5000_movies.csv")
    tmdb_credits = pd.read_csv("data/tmdb/tmdb_5000_credits.csv")
except:
    tmdb_movies, tmdb_credits = pd.DataFrame(), pd.DataFrame()

print("2. Preprocessing Data...")
movies_linked = pd.merge(movies, links, on="movieId", how="left")

# TMDB Processing
def get_director(crew_str):
    try:
        crew = ast.literal_eval(crew_str)
        for i in crew:
            if i['job'] == 'Director': return i['name']
    except: pass
    return ""

def get_top_cast(cast_str):
    try:
        cast = ast.literal_eval(cast_str)
        return " ".join([i['name'] for i in cast[:3]])
    except: return ""

def get_keywords(keyword_str):
    try:
        keywords = ast.literal_eval(keyword_str)
        return " ".join([i['name'] for i in keywords])
    except: return ""

if not tmdb_credits.empty:
    tmdb_credits['director'] = tmdb_credits['crew'].apply(get_director)
    tmdb_credits['top_cast'] = tmdb_credits['cast'].apply(get_top_cast)
    tmdb_movies['keyword_list'] = tmdb_movies['keywords'].apply(get_keywords)
    
    tmdb_merged = pd.merge(tmdb_movies[['id', 'keyword_list']], 
                           tmdb_credits[['movie_id', 'director', 'top_cast']], 
                           left_on='id', right_on='movie_id', how='inner')
    movies_enriched = pd.merge(movies_linked, tmdb_merged, left_on='tmdbId', right_on='id', how='left')
else:
    movies_enriched = movies_linked.copy()
    movies_enriched['director'] = ""
    movies_enriched['top_cast'] = ""
    movies_enriched['keyword_list'] = ""

for col in ['director', 'top_cast', 'keyword_list', 'genres']:
    movies_enriched[col] = movies_enriched[col].fillna("")

movies_enriched["genres_clean"] = movies_enriched["genres"].str.replace("|", " ", regex=False)
movies_enriched["soup"] = (
    movies_enriched["title"] + " " + movies_enriched["genres_clean"] + " " + 
    movies_enriched["director"] + " " + movies_enriched["top_cast"] + " " + 
    movies_enriched["keyword_list"]
).str.replace("  ", " ").str.lower()

movies_final = movies_enriched[['movieId', 'title', 'genres', 'soup']].copy()

print("Filtering ratings...")
movie_counts = ratings["movieId"].value_counts()
ratings_filtered = ratings[ratings["movieId"].isin(movie_counts[movie_counts >= 20].index)]

print("3. Training Content Recommender...")
class ContentRecommender:
    def __init__(self):
        self.tfidf = TfidfVectorizer(stop_words="english", max_features=10000)
        self.tfidf_matrix = None
        self.movies = None

    def fit(self, movies_df: pd.DataFrame):
        self.movies = movies_df.reset_index(drop=True)
        self.tfidf_matrix = self.tfidf.fit_transform(self.movies["soup"])

content_rec = ContentRecommender()
content_rec.fit(movies_final)

print("4. Training SVD Recommender...")
class SVDRecommender:
    def __init__(self, n_factors=100, n_epochs=20):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.model = SVD(n_factors=self.n_factors, n_epochs=self.n_epochs)
        self.all_movie_ids = []

    def fit(self, ratings_df: pd.DataFrame):
        self.all_movie_ids = ratings_df["movieId"].unique().tolist()
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(ratings_df[["userId", "movieId", "rating"]], reader)
        trainset = data.build_full_trainset()
        self.model.fit(trainset)

svd_rec = SVDRecommender()
svd_rec.fit(ratings_filtered)

print("5. Saving Models...")
os.makedirs("models", exist_ok=True)
joblib.dump(content_rec, "models/content_rec.pkl")
joblib.dump(svd_rec, "models/svd_rec.pkl")
print("Done! Download the files from models/ and place them in your local CineIQ/cineiq/models/ directory.")
