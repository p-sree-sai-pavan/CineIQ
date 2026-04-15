import joblib
import os
from pathlib import Path
from dotenv import load_dotenv
import time

load_dotenv()
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODEL_DIR = Path(os.getenv("MODEL_CACHE_DIR", _PROJECT_ROOT / "models"))
_MODEL_DIR.mkdir(parents=True, exist_ok=True)

CONTENT_CACHE = _MODEL_DIR / "content_rec.pkl"
SVD_CACHE = _MODEL_DIR / "svd_rec.pkl"

def cache_is_fresh(max_age_days=7):
    if not (CONTENT_CACHE.exists() and SVD_CACHE.exists()):
        return False
    
    # Check age
    file_age = time.time() - CONTENT_CACHE.stat().st_mtime
    age_days = file_age / (24 * 3600)
    return age_days < max_age_days

def save_models(content_rec, svd_rec):
    print("Saving models to cache...")
    joblib.dump(content_rec, CONTENT_CACHE)
    joblib.dump(svd_rec, SVD_CACHE)
    print("Models saved.")

def load_models():
    print("Loading models from cache...")
    content_rec = joblib.load(CONTENT_CACHE)
    svd_rec = joblib.load(SVD_CACHE)
    return content_rec, svd_rec
