from fastapi import FastAPI, HTTPException
from src.recommendation_service import get_recommendations, get_similar
from typing import Optional

app = FastAPI(title="CINEIQ API")

@app.get("/recommend")
def recommend(user_id: int, seed_movie_id: Optional[int] = None, n: int = 10, explain: str = "rule"):
    try:
        return {"user_id": user_id, "recommendations": get_recommendations(user_id, seed_movie_id, n, explain)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/similar")
def similar(movie_id: int, n: int = 10):
    try:
        return {"movie_id": movie_id, "similar": get_similar(movie_id, n)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))