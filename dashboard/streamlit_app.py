import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(_PROJECT_ROOT))
from src.data_loader import load_data
from src.preprocess import preprocess

st.set_page_config(page_title="CineIQ Dashboard", layout="wide")
st.title("🎬 CINEIQ — Movie Recommender")

@st.cache_data
def get_dashboard_data():
    movies, ratings, links, tmdb_movies, tmdb_credits, imdb_reviews = load_data()
    movies_final, ratings_filtered = preprocess(movies, ratings, links, tmdb_movies, tmdb_credits)
    return movies_final, ratings_filtered

movies_final, ratings_filtered = get_dashboard_data()

tab1, tab2, tab3 = st.tabs(["User Recommendations", "Similar Movies", "My Taste Profile"])

with tab1:
    col1, col2 = st.columns([1, 1])
    with col1:
        user_id = st.number_input("User ID", min_value=1, value=10)
    with col2:
        explain_type = st.selectbox("Explainability Engine", ["rule", "lime"])
        
    if st.button("Get Recommendations"):
        try: # increased timeout since LIME can take a bit and predicting on cold start takes some time
            r = requests.get(f"http://localhost:8000/recommend?user_id={user_id}&explain={explain_type}", timeout=120)
            data = r.json()
            if r.status_code != 200:
                st.error(f"API Error {r.status_code}: {data.get('detail', data)}")
            elif "recommendations" not in data:
                st.error(f"Unexpected response: {data}")
            else:
                for rec in data["recommendations"]:
                    st.markdown(f"**{rec['title']}** — score: `{rec['final_score']:.3f}`")
                    st.caption(rec["explanation"])
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to API at http://localhost:8000. Make sure uvicorn is running.")
        except Exception as e:
            st.error(f"Error: {e}")

with tab2:
    movie_id = st.number_input("Movie ID", min_value=1, value=1)
    if st.button("Find Similar"):
        try:
            r = requests.get(f"http://localhost:8000/similar?movie_id={movie_id}", timeout=60)
            data = r.json()
            if r.status_code != 200:
                st.error(f"API Error {r.status_code}: {data.get('detail', data)}")
            elif "similar" not in data:
                st.error(f"Unexpected response: {data}")
            else:
                for m in data["similar"]:
                    st.write(f"🎥 {m['title']}")
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to API at http://localhost:8000. Make sure uvicorn is running.")
        except Exception as e:
            st.error(f"Error: {e}")

with tab3:
    st.header("Your Taste Profile")
    profile_user_id = st.number_input("Enter User ID to view profile", min_value=1, value=10, key="profile_user")
    
    user_ratings = ratings_filtered[ratings_filtered['userId'] == profile_user_id]
    
    if user_ratings.empty:
        st.warning("No ratings found for this user.")
    else:
        user_movies = pd.merge(user_ratings, movies_final, on="movieId", how="inner")
        
        col_charts1, col_charts2 = st.columns(2)
        
        with col_charts1:
            st.subheader("Genre Preferences")
            user_movies_genres = user_movies.copy()
            user_movies_genres['genres_list'] = user_movies_genres['genres'].str.split('|')
            user_movies_genres = user_movies_genres.explode('genres_list')
            
            genre_stats = user_movies_genres.groupby('genres_list').agg(
                avg_rating=('rating', 'mean'),
                count=('rating', 'count')
            ).reset_index()
            
            # Filter top genres
            genre_stats = genre_stats[genre_stats['count'] > 5]
            if not genre_stats.empty:
                fig = go.Figure(data=go.Scatterpolar(
                    r=genre_stats['avg_rating'],
                    theta=genre_stats['genres_list'],
                    fill='toself'
                ))
                fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 5])), showlegend=False)
                st.plotly_chart(fig, width='stretch')
            else:
                st.write("Not enough data for radar chart.")
                
        with col_charts2:
            st.subheader("Decade Preferences")
            import re
            def get_decade(title):
                match = re.search(r'\((\d{4})\)', str(title))
                if match:
                    year = int(match.group(1))
                    return f"{(year // 10) * 10}s"
                return "Unknown"
                
            user_movies['decade'] = user_movies['title'].apply(get_decade)
            decade_stats = user_movies[user_movies['decade'] != "Unknown"].groupby('decade').agg(
                avg_rating=('rating', 'mean'),
                count=('rating', 'count')
            ).reset_index().sort_values('decade')
            
            if not decade_stats.empty:
                fig = px.bar(decade_stats, x='decade', y='avg_rating', 
                            color='avg_rating', color_continuous_scale="Viridis",
                            labels={'avg_rating': 'Average Rating', 'decade': 'Decade'})
                fig.update_yaxes(range=[0, 5])
                st.plotly_chart(fig, width='stretch')
            else:
                st.write("Not enough decades data.")
            
        col_charts3, col_charts4 = st.columns(2)
        
        with col_charts3:
            st.subheader("Top Directors")
            director_stats = user_movies[user_movies['director'] != ""].groupby('director').agg(
                avg_rating=('rating', 'mean'),
                count=('rating', 'count')
            ).reset_index()
            director_stats = director_stats[director_stats['count'] >= 2].sort_values('avg_rating', ascending=True).tail(5)
            
            if not director_stats.empty:
                fig = px.bar(director_stats, x='avg_rating', y='director', orientation='h',
                             labels={'avg_rating': 'Avg Rating', 'director': 'Director'})
                fig.update_xaxes(range=[0, 5])
                st.plotly_chart(fig, width='stretch')
            else:
                st.write("Not enough data for directors.")
                
        with col_charts4:
            st.subheader("Top Actors")
            try:
                # Some actors from ast parsing might have multiple space-separated words 
                # (since earlier we joined top 3 names). This is a slight simplification, 
                # we just count individual names/words visually or we should have split carefully.
                # Actually earlier in preprocess: " ".join([i['name'] for i in cast[:3]])
                # This squashes first/last names. Wait, names contain spaces. 
                # It's better to just leave it as top_cast and show the combo, or split by space 
                # which isn't mathematically a single actor but words of names.
                # Let's just group by the exact combo for simplicity, or just rename to "Top Crew Combos"
                pass
            except:
                pass
            
            actor_stats = user_movies[user_movies['top_cast'] != ""].groupby('top_cast').agg(
                avg_rating=('rating', 'mean'),
                count=('rating', 'count')
            ).reset_index()
            actor_stats = actor_stats[actor_stats['count'] >= 2].sort_values('avg_rating', ascending=True).tail(5)
            
            if not actor_stats.empty:
                fig = px.bar(actor_stats, x='avg_rating', y='top_cast', orientation='h', 
                             labels={'avg_rating': 'Avg Rating', 'top_cast': 'Top Cast Block'})
                fig.update_xaxes(range=[0, 5])
                st.plotly_chart(fig, width='stretch')
            else:
                st.write("Not enough data for actors.")