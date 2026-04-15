import pandas as pd
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# Resolve path relative to the project root (one level up from src/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = Path(os.getenv("DATA_DIR", _PROJECT_ROOT / "data"))

def load_data():
    ml_dir = _DATA_DIR / "ml-25m"
    tmdb_dir = _DATA_DIR / "tmdb"
    imdb_dir = _DATA_DIR / "imdb"
    
    print("Loading MovieLens 25M data...")
    movies = pd.read_csv(ml_dir / "movies.csv")
    ratings = pd.read_csv(ml_dir / "ratings.csv")
    links = pd.read_csv(ml_dir / "links.csv")
    
    print("Loading TMDB 5000 metadata...")
    tmdb_movies = pd.read_csv(tmdb_dir / "tmdb_5000_movies.csv")
    tmdb_credits = pd.read_csv(tmdb_dir / "tmdb_5000_credits.csv")
    
    print("Loading IMDB 50K Reviews data...")
    imdb_reviews = pd.read_csv(imdb_dir / "IMDB Dataset.csv")
    
    return movies, ratings, links, tmdb_movies, tmdb_credits, imdb_reviews