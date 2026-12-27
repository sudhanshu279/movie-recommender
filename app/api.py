"""FastAPI serving layer for the Two-Stage Movie Recommendation System."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from src.data import load_movielens
from src.features import FEATURE_COLUMNS, build_features
from src.ranking import MovieRanker
from src.retrieval import CandidateRetriever, find_movies_by_title


def create_app(
    retriever: CandidateRetriever,
    ranker: MovieRanker,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
) -> FastAPI:
    """Create a FastAPI app wired to the provided models and catalog data."""
    app = FastAPI(title="Two-Stage Movie Recommender API", version="1.0.0")
    movie_lookup = movies.set_index("movie_id")[["title", "genres"]].to_dict("index")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/recommend/{user_id}")
    def recommend(
        user_id: int,
        k: int = Query(default=10, ge=1, le=50),
        fallback: bool = Query(default=True),
    ) -> dict:
        if user_id <= 0:
            raise HTTPException(status_code=404, detail=f"User {user_id} not found.")

        is_cold_start = user_id not in retriever._user_to_idx
        if is_cold_start and not fallback:
            raise HTTPException(status_code=404, detail=f"User {user_id} not found.")

        # Stage 1: Fast candidate generation (retrieve at least 50 or k)
        n_cands = max(50, k)
        candidates = retriever.retrieve(user_id, k=n_cands, exclude_seen=True)
        if not candidates:
            return {
                "user_id": user_id,
                "cold_start": is_cold_start,
                "recommendations": [],
            }

        # Stage 2: Feature engineering & LightGBM re-ranking
        cand_df = pd.DataFrame(
            [
                {
                    "user_id": int(user_id),
                    "movie_id": int(mid),
                    "retrieval_score": float(score),
                }
                for mid, score in candidates
            ]
        )
        feats = build_features(cand_df, ratings, movies)
        stage2_scores = ranker.predict(feats[FEATURE_COLUMNS])

        order = np.argsort(-stage2_scores)[:k]
        recommendations = []
        for idx in order:
            mid = int(cand_df.loc[idx, "movie_id"])
            meta = movie_lookup.get(mid, {"title": f"Movie {mid}", "genres": ""})
            recommendations.append(
                {
                    "movie_id": mid,
                    "title": meta["title"],
                    "genres": meta["genres"],
                    "stage1_score": round(float(cand_df.loc[idx, "retrieval_score"]), 4),
                    "stage2_score": round(float(stage2_scores[idx]), 4),
                }
            )

        return {
            "user_id": user_id,
            "cold_start": is_cold_start,
            "recommendations": recommendations,
        }

    @app.get("/similar")
    def similar(
        title: str = Query(..., min_length=1),
        k: int = Query(default=10, ge=1, le=50),
    ) -> dict:
        matches = find_movies_by_title(title, movies, limit=1)
        if matches.empty:
            raise HTTPException(
                status_code=404, detail=f"No movie found matching '{title}'."
            )

        query_row = matches.iloc[0]
        query_id = int(query_row["movie_id"])
        sim_items = retriever.similar_movies(query_id, k=k)

        similar_movies = []
        for mid, score in sim_items:
            meta = movie_lookup.get(mid, {"title": f"Movie {mid}", "genres": ""})
            similar_movies.append(
                {
                    "movie_id": mid,
                    "title": meta["title"],
                    "genres": meta["genres"],
                    "similarity": round(float(score), 4),
                }
            )

        return {
            "query_movie": {
                "movie_id": query_id,
                "title": query_row["title"],
                "genres": query_row["genres"],
            },
            "similar_movies": similar_movies,
        }

    return app


def load_default_app() -> FastAPI:
    """Load saved artifacts and MovieLens 1M to construct the production app."""
    artifacts = Path("artifacts")
    with open(artifacts / "retriever.pkl", "rb") as f:
        retriever = pickle.load(f)
    with open(artifacts / "ranker.pkl", "rb") as f:
        ranker = pickle.load(f)
    ratings, movies = load_movielens("data/ml-1m")
    return create_app(retriever=retriever, ranker=ranker, ratings=ratings, movies=movies)


app = None
if Path("artifacts/retriever.pkl").exists() and Path("artifacts/ranker.pkl").exists():
    app = load_default_app()
