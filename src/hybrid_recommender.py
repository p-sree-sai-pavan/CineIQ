import pandas as pd

class HybridRecommender:
    def __init__(self, content_weight=0.4, svd_weight=0.6):
        self.cw = content_weight
        self.sw = svd_weight

    def combine(self, content_df: pd.DataFrame, svd_list: list, movies: pd.DataFrame):
        svd_df = pd.DataFrame(svd_list)

        # Drop 'title' from content_df to avoid title_x / title_y collision on merge
        content_scores = content_df.drop(columns=["title"], errors="ignore")

        merged = pd.merge(content_scores, svd_df, on="movieId", how="outer")

        # Fill only numeric score columns — not every column
        for col in ["content_score", "svd_score"]:
            merged[col] = merged[col].fillna(0)

        # Normalize scores to [0,1]
        for col in ["content_score", "svd_score"]:
            if merged[col].max() > 0:
                merged[col] = merged[col] / merged[col].max()

        merged["hybrid_score"] = (self.cw * merged["content_score"] +
                                   self.sw * merged["svd_score"])

        # Join title once from the movies master table
        merged = merged.merge(movies[["movieId", "title"]], on="movieId", how="left")
        return merged.sort_values("hybrid_score", ascending=False).head(10)