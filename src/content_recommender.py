from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

class ContentRecommender:
    def __init__(self):
        self.tfidf = TfidfVectorizer(stop_words="english", max_features=10000)
        self.tfidf_matrix = None
        self.movies = None

    def fit(self, movies: pd.DataFrame):
        self.movies = movies.reset_index(drop=True)
        # Store the sparse matrix instead of computing N x N combinations.
        self.tfidf_matrix = self.tfidf.fit_transform(self.movies["soup"])

    def recommend(self, movie_id: int, n=10):
        idx = self.movies.index[self.movies["movieId"] == movie_id]
        if len(idx) == 0:
            return pd.DataFrame()
        idx = idx[0]
        
        # Calculate similarity dynamically (1 x N instead of N x N)
        # This prevents 32GB RAM exhaustion.
        query_vector = self.tfidf_matrix[idx]
        sim_scores = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        scores = list(enumerate(sim_scores))
        # Sort and exclude the first item (itself)
        scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:n+1]
        
        indices = [i[0] for i in scores]
        result = self.movies.iloc[indices][["movieId", "title"]].copy()
        result["content_score"] = [s[1] for s in scores]
        return result