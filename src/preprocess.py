import pandas as pd
import ast

def preprocess(movies, ratings, links, tmdb_movies, tmdb_credits):
    print("Preprocessing data and merging datasets...")
    # Merge movies with links to get tmdbId
    movies_linked = pd.merge(movies, links, on="movieId", how="left")
    
    # Parse TMDB credits JSON
    def get_director(crew_str):
        try:
            crew = ast.literal_eval(crew_str)
            for i in crew:
                if i['job'] == 'Director':
                    return i['name']
        except:
            pass
        return ""

    def get_top_cast(cast_str):
        try:
            cast = ast.literal_eval(cast_str)
            cast_names = [i['name'] for i in cast[:3]]
            return " ".join(cast_names)
        except:
            return ""

    def get_keywords(keyword_str):
        try:
            keywords = ast.literal_eval(keyword_str)
            k_names = [i['name'] for i in keywords]
            return " ".join(k_names)
        except:
            return ""

    if not tmdb_credits.empty and not tmdb_movies.empty:
        tmdb_credits['director'] = tmdb_credits['crew'].apply(get_director)
        tmdb_credits['top_cast'] = tmdb_credits['cast'].apply(get_top_cast)
        tmdb_movies['keyword_list'] = tmdb_movies['keywords'].apply(get_keywords)
        
        tmdb_merged = pd.merge(tmdb_movies[['id', 'keyword_list']], 
                               tmdb_credits[['movie_id', 'director', 'top_cast']], 
                               left_on='id', right_on='movie_id', how='inner')
                               
        # Merge with ML-25M
        movies_enriched = pd.merge(movies_linked, tmdb_merged, left_on='tmdbId', right_on='id', how='left')
    else:
        # Fallback if TMDB is empty
        movies_enriched = movies_linked.copy()
        movies_enriched['director'] = ""
        movies_enriched['top_cast'] = ""
        movies_enriched['keyword_list'] = ""

    # Fill NaNs
    for col in ['director', 'top_cast', 'keyword_list', 'genres']:
        movies_enriched[col] = movies_enriched[col].fillna("")

    # Clean genres
    movies_enriched["genres_clean"] = movies_enriched["genres"].str.replace("|", " ", regex=False)
    
    # Enhanced soup
    movies_enriched["soup"] = (
        movies_enriched["title"] + " " + 
        movies_enriched["genres_clean"] + " " + 
        movies_enriched["director"] + " " + 
        movies_enriched["top_cast"] + " " + 
        movies_enriched["keyword_list"]
    )
    
    # Clean up soup text a bit
    movies_enriched["soup"] = movies_enriched["soup"].str.replace("  ", " ").str.lower()
    
    # Create IMDB ID column in ttxxxxxxx format to match reviews (if they use standard IDs, 
    # but the kaggle reviews dataset actually doesn't have IMDB IDs, it just has review and sentiment strings!
    # Wait, the problem says "IMDB 50K Reviews... for sentiment model training". It doesn't link to movies necessarily.
    # We will build a sentiment ranker based on actual VADER/DistilBERT output. But how do we map IMDB reviews to specific movies?
    # The Kaggle dataset "IMDB Dataset of 50K Movie Reviews" does not contain Movie IDs. It is purely for *training* a sentiment model, or testing one.
    # Since VADER is zero-shot, we can just use the IMDB dataset as a demonstration of "sentiment aware re-ranker".
    # Wait, the implementation plan says: "Replace FAKE_REVIEWS={} with a pre-computed imdb_scores dict". 
    # If the Kaggle dataset doesn't have movie IDs, we can't link it to specific movies! 
    # Let's check this in the next steps and adapt.)

    def pad_imdb(x):
        if pd.isna(x): return ""
        return f"tt{int(x):07d}"
        
    movies_enriched['imdb_id'] = movies_enriched['imdbId'].apply(pad_imdb)
    
    # Filter cold-start users/movies
    # On 25M scale, raise cold-start threshold to 20 ratings per movie
    print("Filtering cold start movies...")
    movie_counts = ratings["movieId"].value_counts()
    ratings_filtered = ratings[ratings["movieId"].isin(movie_counts[movie_counts >= 20].index)]
    
    # Keep only movies in the enriched set
    movies_final = movies_enriched[['movieId', 'title', 'genres', 'soup', 'imdb_id', 'director', 'top_cast']].copy()
    
    print("Preprocessing completed.")
    return movies_final, ratings_filtered