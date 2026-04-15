import numpy as np
from lime.lime_text import LimeTextExplainer
from sklearn.metrics.pairwise import cosine_similarity

def explain(row) -> str:
    parts = []
    if row.get("content_score", 0) > 0.3:
        parts.append("similar genre/style to your input movie")
    if row.get("svd_score", 0) > 0.3:
        parts.append("highly rated by users with similar taste")
    if row.get("sentiment_score", 0) > 0.2:
        parts.append("positively reviewed by audiences")
    if not parts:
        parts.append("matched by our hybrid ranking model")
    return "Recommended because: " + ", ".join(parts) + "."

def lime_explain(movie_id: int, user_id: int, content_rec, movies_final) -> str:
    try:
        idx = content_rec.movies.index[content_rec.movies["movieId"] == movie_id].tolist()
        if not idx: 
            return "Movie not found."
        idx = idx[0]
        
        text = content_rec.movies.iloc[idx]["soup"]
        
        # Predict function for LIME: Takes perturbed texts, returns similarity probabilities
        def predict_fn(texts):
            X = content_rec.tfidf.transform(texts)
            orig_vec = content_rec.tfidf_matrix[idx]
            sims = cosine_similarity(X, orig_vec).flatten()
            # Normalize to 0-1 range roughly, and return [1-sim, sim]
            sims = np.clip(sims, 0, 1)
            return np.vstack((1-sims, sims)).T

        explainer = LimeTextExplainer(class_names=['Low Match', 'High Match'])
        # Small sample size for rapid API response
        exp = explainer.explain_instance(text, predict_fn, num_features=3, num_samples=50) 
        
        factors = exp.as_list()
        reasons = [f"{word} ({weight:.2f})" for word, weight in factors if weight > 0]
        
        if not reasons:
            return "LIME: Matches base profile."
        return "LIME highlights: " + ", ".join(reasons)
    except Exception as e:
        return f"LIME error: {e}"