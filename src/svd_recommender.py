from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import train_test_split
import pandas as pd
from src.mlflow_tracker import log_metrics

class SVDRecommender:
    def __init__(self, n_factors=100, n_epochs=20):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.model = SVD(n_factors=self.n_factors, n_epochs=self.n_epochs)
        self.all_movie_ids = []

    def fit(self, ratings: pd.DataFrame):
        self.all_movie_ids = ratings["movieId"].unique().tolist()
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(ratings[["userId", "movieId", "rating"]], reader)
        
        # Split is used for evaluation
        print("Splitting dataset for evaluation...")
        trainset, testset = train_test_split(data, test_size=0.1)
        
        print("Training SVD model...")
        self.model.fit(trainset)
        
        print("Evaluating SVD model...")
        predictions = self.model.test(testset)
        rmse_val = accuracy.rmse(predictions, verbose=False)
        mae_val = accuracy.mae(predictions, verbose=False)
        
        print(f"SVD RMSE: {rmse_val:.4f}, MAE: {mae_val:.4f}")
        try:
            log_metrics({"rmse": rmse_val, "mae": mae_val})
        except Exception as e:
            print(f"MLflow logging failed: {e}")

    def recommend(self, user_id: int, movies_seen: list, n=10):
        unseen = [m for m in self.all_movie_ids if m not in movies_seen]
        preds = [(m, self.model.predict(user_id, m).est) for m in unseen]
        preds.sort(key=lambda x: x[1], reverse=True)
        return [{"movieId": m, "svd_score": s} for m, s in preds[:n]]