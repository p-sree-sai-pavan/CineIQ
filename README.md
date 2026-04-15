# CineIQ — Movie Recommendation Engine

A hybrid movie recommendation system that combines **content-based filtering**, **collaborative filtering (SVD)**, and **sentiment re-ranking** to deliver personalised movie suggestions through a REST API and an interactive web dashboard.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Download the Dataset](#download-the-dataset)
  - [Run the API](#run-the-api)
  - [Run the Dashboard](#run-the-dashboard)
- [API Reference](#api-reference)
- [How the Recommendation Pipeline Works](#how-the-recommendation-pipeline-works)
- [Configuration](#configuration)
- [Known Limitations](#known-limitations)

---

## Overview

CineIQ is a multi-stage movie recommendation engine built for learning and portfolio purposes. It exposes two services:

| Service | Technology | Default Port |
|---|---|---|
| REST API | FastAPI + Uvicorn | `8000` |
| Interactive Dashboard | Streamlit | `8501` |

The two services are independent processes. The dashboard calls the API over HTTP — so the API **must** be running before the dashboard is used.

---

## Architecture

```
User Request
     │
     ▼
┌─────────────────────────────────────┐
│          FastAPI  (app/main.py)      │
│   GET /recommend   GET /similar      │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│      recommendation_service.py       │
│  (orchestrates the full pipeline)    │
└───┬────────────────────┬────────────┘
    │                    │
    ▼                    ▼
Content Recommender   SVD Recommender
(TF-IDF + Cosine)     (scikit-surprise)
    │                    │
    └──────────┬─────────┘
               ▼
        Hybrid Combiner
   (weighted score fusion 40/60)
               │
               ▼
      Sentiment Re-ranker
       (VADER sentiment)
               │
               ▼
         Explainer
  (human-readable reasoning)
               │
               ▼
     Final Ranked Results
```

---

## Project Structure

```
cineiq/
├── app/
│   └── main.py                   # FastAPI application — API entry point
├── src/
│   ├── data_loader.py            # Loads movies.csv and ratings.csv
│   ├── preprocess.py             # Cleans genres, builds TF-IDF soup, filters cold-start
│   ├── content_recommender.py    # TF-IDF vectoriser + cosine similarity
│   ├── svd_recommender.py        # scikit-surprise SVD collaborative filter
│   ├── hybrid_recommender.py     # Weighted score fusion of content + SVD
│   ├── sentiment_ranker.py       # VADER-based sentiment re-ranking
│   ├── recommendation_service.py # Full pipeline orchestrator
│   └── explainer.py              # Human-readable explanation generator
├── dashboard/
│   └── streamlit_app.py          # Streamlit UI — calls the FastAPI backend
├── scripts/
│   └── download_data.py          # Downloads and extracts the MovieLens dataset
├── data/
│   └── ml-latest-small/         # MovieLens dataset (100 836 ratings, 9 742 movies)
│       ├── movies.csv
│       ├── ratings.csv
│       ├── tags.csv
│       └── links.csv
└── requirements.txt
```

---

## Dataset

CineIQ uses the **[MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/)** dataset published by GroupLens Research, University of Minnesota.

| Statistic | Value |
|---|---|
| Movies | 9 742 |
| Ratings | 100 836 |
| Users | 610 |
| Rating scale | 0.5 – 5.0 stars |
| Date range | March 1996 – September 2018 |

The dataset files used by the engine are:

| File | Used for |
|---|---|
| `movies.csv` | Movie titles and genres |
| `ratings.csv` | User–movie rating matrix for SVD training |

> **Citation:** F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872

---

## Tech Stack

| Layer | Library | Purpose |
|---|---|---|
| API | [FastAPI](https://fastapi.tiangolo.com/) | REST endpoints |
| Server | [Uvicorn](https://www.uvicorn.org/) | ASGI server |
| Dashboard | [Streamlit](https://streamlit.io/) | Interactive UI |
| Data | [pandas](https://pandas.pydata.org/) | Data loading and manipulation |
| Content filtering | [scikit-learn](https://scikit-learn.org/) | TF-IDF vectorisation, cosine similarity |
| Collaborative filtering | [scikit-surprise](https://surpriselib.com/) | SVD matrix factorisation |
| Sentiment analysis | [vaderSentiment](https://github.com/cjhutto/vaderSentiment) | Review sentiment scoring |
| Numerics | [numpy](https://numpy.org/), [scipy](https://scipy.org/) | Array and sparse-matrix operations |

> **NumPy compatibility note:** `scikit-surprise` is not compatible with NumPy 2.x. Install `numpy<2` (already pinned in `requirements.txt` via `numpy`). If you encounter an `ImportError` at startup, run `pip install "numpy<2"`.

---

## Getting Started

### Prerequisites

- Python **3.9 – 3.11** (NumPy <2 constraint)  
- pip

### Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd cineiq

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install all dependencies
pip install -r requirements.txt
```

### Download the Dataset

The dataset is not bundled in the repository. Run the provided script once to download and extract it:

```bash
python scripts/download_data.py
```

This downloads `ml-latest-small.zip` from GroupLens and extracts it to `data/ml-latest-small/`.

> If the dataset is already present at `data/ml-latest-small/`, you can skip this step.

### Run the API

```bash
uvicorn app.main:app --reload
```

The API will be available at **http://localhost:8000**.  
Interactive docs are auto-generated at **http://localhost:8000/docs**.

> **Note:** On first startup the model training (SVD fit + TF-IDF matrix build) runs synchronously. Expect a delay of 30–90 seconds before the server is ready to accept requests.

### Run the Dashboard

Open a **second terminal** with the virtual environment activated, then:

```bash
streamlit run dashboard/streamlit_app.py
```

The dashboard opens at **http://localhost:8501**.

> The API must be running at `http://localhost:8000` before using the dashboard.

---

## API Reference

### `GET /recommend`

Returns personalised movie recommendations for a given user.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `user_id` | `int` | ✅ | — | A valid user ID from the dataset (1–610) |
| `seed_movie_id` | `int` | ❌ | Last rated movie | Movie ID to anchor content-based scoring |
| `n` | `int` | ❌ | `10` | Number of recommendations to return |

**Example request:**
```
GET http://localhost:8000/recommend?user_id=42&n=5
```

**Example response:**
```json
{
  "user_id": 42,
  "recommendations": [
    {
      "movieId": 318,
      "title": "Shawshank Redemption, The (1994)",
      "final_score": 0.847,
      "explanation": "Recommended because: highly rated by users with similar taste."
    }
  ]
}
```

---

### `GET /similar`

Returns movies that are content-similar to a given movie (genre and title matching via TF-IDF cosine similarity).

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `movie_id` | `int` | ✅ | — | A valid movie ID from the dataset |
| `n` | `int` | ❌ | `10` | Number of similar movies to return |

**Example request:**
```
GET http://localhost:8000/similar?movie_id=1&n=5
```

**Example response:**
```json
{
  "movie_id": 1,
  "similar": [
    {
      "movieId": 3114,
      "title": "Toy Story 2 (1999)",
      "content_score": 0.712
    }
  ]
}
```

---

## How the Recommendation Pipeline Works

When `/recommend` is called, the following stages execute in sequence:

1. **Content-Based Filtering** — A TF-IDF matrix is built from each movie's title and pipe-separated genres (pre-processed into a single `soup` string). Cosine similarity is computed between the seed movie and all others. The top 20 candidates are returned.

2. **Collaborative Filtering (SVD)** — A Singular Value Decomposition model (100 latent factors, 20 epochs) is trained on the user–movie rating matrix. It predicts ratings for all movies the target user has not yet seen and returns the top 20 predicted candidates.

3. **Hybrid Score Fusion** — Scores from both sources are independently normalised to `[0, 1]` and linearly combined:
   ```
   hybrid_score = 0.4 × content_score + 0.6 × svd_score
   ```

4. **Sentiment Re-ranking** — A VADER compound sentiment score is applied (from review text if available) and merged with the hybrid score:
   ```
   final_score = 0.8 × hybrid_score + 0.2 × sentiment_score
   ```
   > Currently, the sentiment review store (`FAKE_REVIEWS`) is empty. `sentiment_score` defaults to `0.0` for all movies, so this stage has no practical effect until real review data is wired in.

5. **Explanation Generation** — Each result receives a human-readable explanation string based on which score components exceeded their respective thresholds (content > 0.3, SVD > 0.3, sentiment > 0.2).

When `/similar` is called, only Stage 1 (content-based filtering) runs.

---

## Configuration

All tunable parameters are currently hard-coded as constructor defaults:

| Parameter | Location | Default | Effect |
|---|---|---|---|
| `content_weight` | `HybridRecommender.__init__` | `0.4` | Weight of content score in hybrid fusion |
| `svd_weight` | `HybridRecommender.__init__` | `0.6` | Weight of SVD score in hybrid fusion |
| `sentiment_weight` | `rerank()` | `0.2` | Weight of sentiment in final re-ranking |
| `n_factors` | `SVDRecommender.__init__` | `100` | Number of SVD latent factors |
| `n_epochs` | `SVDRecommender.__init__` | `20` | SVD training epochs |
| `min_ratings_per_movie` | `preprocess.py` | `5` | Cold-start threshold for movies |

---

## Known Limitations

- **Sentiment data is not connected.** The `FAKE_REVIEWS` dictionary in `sentiment_ranker.py` is empty. The sentiment stage is scaffolded but has no effect on results until real review data is added.
- **No cold-start handling for new users.** If a `user_id` has no ratings in the dataset, the SVD model falls back to predicting from zero history. Results will rely entirely on the content score from the seed movie.
- **Models are trained at startup.** There is no caching or persistence (e.g., pickle). Every server restart re-trains the SVD model, which takes 30–90 seconds.
- **No authentication.** The API endpoints are completely open. Do not expose this service publicly without adding authentication.
- **Dataset is static.** The engine uses a fixed offline snapshot of the MovieLens dataset. There is no mechanism to ingest new ratings or movies at runtime.
