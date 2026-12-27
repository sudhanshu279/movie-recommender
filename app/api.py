"""FastAPI serving layer for the Two-Stage Movie Recommendation System.

Preserves existing SVD + FAISS candidate retrieval and LightGBM re-ranking while
adding:
- Real-time session tracking & dynamic top-K recommendations
- PostgreSQL persistence via ``DatabaseRepository`` (optional when unset)
- Redis caching with invalidation on session activity
- Monitoring metrics distinguishing ``real`` vs ``simulated`` traffic
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
import time
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from src.cache import InMemoryCache, SessionCache, build_cache_from_env
from src.data import load_movielens
from src.db import DatabaseRepository, get_database_url
from src.features import FEATURE_COLUMNS, build_features
from src.monitoring import MonitoringTracker
from src.ranking import MovieRanker
from src.retrieval import CandidateRetriever, find_movies_by_title
from src.session import (
    SessionEvent,
    SessionRecommender,
    SessionState,
    normalize_traffic_source,
)


class CreateSessionRequest(BaseModel):
    user_id: int | None = None
    traffic_source: Literal["real", "simulated"] = "real"


class SessionEventRequest(BaseModel):
    event_type: Literal["click", "search", "like", "watch"]
    movie_id: int | None = None
    query: str | None = None
    watch_duration_sec: float = Field(default=0.0, ge=0.0)
    traffic_source: Literal["real", "simulated"] = "real"


def create_app(
    retriever: CandidateRetriever,
    ranker: MovieRanker,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    db: DatabaseRepository | None = None,
    cache: SessionCache | None = None,
    monitor: MonitoringTracker | None = None,
    model_version: str = "svd_faiss_lgbm_v1",
) -> FastAPI:
    """Create a FastAPI app wired to models, storage, cache, and monitoring."""
    app = FastAPI(title="Two-Stage Movie Recommender API", version="2.0.0")
    movie_lookup = movies.set_index("movie_id")[["title", "genres"]].to_dict("index")
    session_recommender = SessionRecommender(
        retriever=retriever, ranker=ranker, ratings=ratings, movies=movies
    )
    active_cache = cache if cache is not None else SessionCache(backend=InMemoryCache())
    active_monitor = (
        monitor if monitor is not None else MonitoringTracker(catalog_size=len(movies))
    )
    in_memory_sessions: dict[str, SessionState] = {}

    def _get_traffic_source(request: Request, fallback: str = "real") -> str:
        header_val = request.headers.get("X-Traffic-Source")
        query_val = request.query_params.get("traffic_source")
        return normalize_traffic_source(header_val or query_val or fallback)

    def _load_session(session_id: str) -> SessionState | None:
        cached = active_cache.get_session(session_id)
        if cached is not None:
            return SessionState.from_dict(cached)
        if db is not None:
            state = db.get_session(session_id)
            if state is not None:
                active_cache.set_session(session_id, state.to_dict())
                return state
        return in_memory_sessions.get(session_id)

    def _save_session(state: SessionState) -> None:
        in_memory_sessions[state.session_id] = state
        if db is not None:
            db.upsert_session(state)
        active_cache.set_session(state.session_id, state.to_dict())

    @app.middleware("http")
    async def monitor_requests(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        source = _get_traffic_source(request)
        active_monitor.record_request(
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=latency_ms,
            traffic_source=source,
        )
        if db is not None and request.url.path != "/health":
            try:
                db.log_api_request(
                    method=request.method,
                    path=request.url.path,
                    status_code=response.status_code,
                    latency_ms=latency_ms,
                    traffic_source=source,
                )
            except Exception:
                pass
        response.headers["X-Response-Time-Ms"] = f"{latency_ms:.2f}"
        response.headers["X-Traffic-Source"] = source
        return response

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "db_enabled": db is not None,
            "cache_ping": active_cache.backend.ping(),
        }

    @app.get("/recommend/{user_id}")
    def recommend(
        request: Request,
        user_id: int,
        k: int = Query(default=10, ge=1, le=50),
        fallback: bool = Query(default=True),
    ) -> dict:
        t0 = time.perf_counter()
        source = _get_traffic_source(request)

        if user_id <= 0:
            raise HTTPException(status_code=404, detail=f"User {user_id} not found.")

        is_cold_start = user_id not in retriever._user_to_idx
        if is_cold_start and not fallback:
            raise HTTPException(status_code=404, detail=f"User {user_id} not found.")

        cached = active_cache.get_user_recs(user_id, k)
        if cached is not None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            rec_ids = [int(r["movie_id"]) for r in cached.get("recommendations", [])]
            active_monitor.record_recommendation(
                rec_ids, cache_hit=True, traffic_source=source
            )
            if db is not None:
                db.log_recommendation(
                    endpoint="/recommend",
                    recommended_movie_ids=rec_ids,
                    latency_ms=latency_ms,
                    traffic_source=source,
                    user_id=user_id,
                    model_version=model_version,
                    cache_hit=True,
                )
            return {**cached, "cache_hit": True}

        # Stage 1: Fast candidate generation (retrieve at least 50 or k)
        n_cands = max(50, k)
        candidates = retriever.retrieve(user_id, k=n_cands, exclude_seen=True)
        if not candidates:
            return {
                "user_id": user_id,
                "cold_start": is_cold_start,
                "cache_hit": False,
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
        rec_ids: list[int] = []
        for idx in order:
            mid = int(cand_df.loc[idx, "movie_id"])
            rec_ids.append(mid)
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

        payload = {
            "user_id": user_id,
            "cold_start": is_cold_start,
            "cache_hit": False,
            "recommendations": recommendations,
        }
        active_cache.set_user_recs(user_id, k, payload)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        active_monitor.record_recommendation(
            rec_ids, cache_hit=False, traffic_source=source
        )
        if db is not None:
            db.log_recommendation(
                endpoint="/recommend",
                recommended_movie_ids=rec_ids,
                latency_ms=latency_ms,
                traffic_source=source,
                user_id=user_id,
                model_version=model_version,
                cache_hit=False,
            )
        return payload

    @app.get("/similar")
    def similar(
        request: Request,
        title: str = Query(..., min_length=1),
        k: int = Query(default=10, ge=1, le=50),
    ) -> dict:
        source = _get_traffic_source(request)
        matches = find_movies_by_title(title, movies, limit=1)
        if matches.empty:
            raise HTTPException(
                status_code=404, detail=f"No movie found matching '{title}'."
            )

        query_row = matches.iloc[0]
        query_id = int(query_row["movie_id"])
        sim_items = retriever.similar_movies(query_id, k=k)

        similar_movies = []
        rec_ids: list[int] = []
        for mid, score in sim_items:
            rec_ids.append(int(mid))
            meta = movie_lookup.get(mid, {"title": f"Movie {mid}", "genres": ""})
            similar_movies.append(
                {
                    "movie_id": mid,
                    "title": meta["title"],
                    "genres": meta["genres"],
                    "similarity": round(float(score), 4),
                }
            )
        active_monitor.record_recommendation(
            rec_ids, cache_hit=False, traffic_source=source
        )
        return {
            "query_movie": {
                "movie_id": query_id,
                "title": query_row["title"],
                "genres": query_row["genres"],
            },
            "similar_movies": similar_movies,
        }

    @app.post("/sessions")
    def create_session(request: Request, body: CreateSessionRequest) -> dict:
        source = normalize_traffic_source(
            request.headers.get("X-Traffic-Source") or body.traffic_source
        )
        state = SessionState(user_id=body.user_id, traffic_source=source)
        _save_session(state)
        return state.to_dict()

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str) -> dict:
        state = _load_session(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return state.to_dict()

    @app.post("/sessions/{session_id}/events")
    def record_session_event(
        request: Request, session_id: str, body: SessionEventRequest
    ) -> dict:
        state = _load_session(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

        source = normalize_traffic_source(
            request.headers.get("X-Traffic-Source") or body.traffic_source
        )
        event = SessionEvent(
            event_type=body.event_type,
            movie_id=body.movie_id,
            query=body.query,
            watch_duration_sec=body.watch_duration_sec,
            traffic_source=source,
        )
        state.add_event(event)
        in_memory_sessions[session_id] = state
        if db is not None:
            db.log_event(session_id=session_id, event=event, user_id=state.user_id)

        # Invalidate stale cached session state & recs, then store updated state
        invalidated_keys = active_cache.invalidate_session(session_id)
        active_cache.set_session(session_id, state.to_dict())

        if event.event_type == "click":
            active_monitor.record_click(traffic_source=source)

        return {
            "session_id": session_id,
            "event_count": len(state.events),
            "cache_invalidated": True,
            "invalidated_rec_keys": invalidated_keys,
            "event": event.to_dict(),
        }

    @app.get("/sessions/{session_id}/recommendations")
    def session_recommendations(
        request: Request,
        session_id: str,
        k: int = Query(default=10, ge=1, le=50),
    ) -> dict:
        t0 = time.perf_counter()
        state = _load_session(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

        source = _get_traffic_source(request, fallback=state.traffic_source)
        cached = active_cache.get_session_recs(session_id, k)
        if cached is not None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            rec_ids = [int(r["movie_id"]) for r in cached.get("recommendations", [])]
            active_monitor.record_recommendation(
                rec_ids, cache_hit=True, traffic_source=source
            )
            if db is not None:
                db.log_recommendation(
                    endpoint="/sessions/recommendations",
                    recommended_movie_ids=rec_ids,
                    latency_ms=latency_ms,
                    traffic_source=source,
                    session_id=session_id,
                    user_id=state.user_id,
                    model_version=model_version,
                    cache_hit=True,
                )
            return {**cached, "cache_hit": True}

        scored = session_recommender.recommend(state, k=k)
        recommendations = []
        rec_ids = []
        for item in scored:
            mid = int(item["movie_id"])
            rec_ids.append(mid)
            meta = movie_lookup.get(mid, {"title": f"Movie {mid}", "genres": ""})
            recommendations.append(
                {
                    **item,
                    "title": meta["title"],
                    "genres": meta["genres"],
                }
            )

        payload = {
            "session_id": session_id,
            "user_id": state.user_id,
            "event_count": len(state.events),
            "traffic_source": source,
            "cache_hit": False,
            "recommendations": recommendations,
        }
        active_cache.set_session_recs(session_id, k, payload)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        active_monitor.record_recommendation(
            rec_ids, cache_hit=False, traffic_source=source
        )
        if db is not None:
            db.log_recommendation(
                endpoint="/sessions/recommendations",
                recommended_movie_ids=rec_ids,
                latency_ms=latency_ms,
                traffic_source=source,
                session_id=session_id,
                user_id=state.user_id,
                model_version=model_version,
                cache_hit=False,
            )
        return payload

    @app.get("/sessions")
    def list_sessions(limit: int = Query(default=20, ge=1, le=100)) -> dict:
        if db is not None:
            return {"source": "postgres", "sessions": db.list_recent_sessions(limit=limit)}
        recent = sorted(
            in_memory_sessions.values(),
            key=lambda s: s.updated_at,
            reverse=True,
        )[:limit]
        return {
            "source": "memory",
            "sessions": [
                {
                    "session_id": s.session_id,
                    "user_id": s.user_id,
                    "traffic_source": s.traffic_source,
                    "event_count": len(s.events),
                    "created_at": s.created_at,
                    "updated_at": s.updated_at,
                }
                for s in recent
            ],
        }

    @app.get("/db/stats")
    def db_stats() -> dict:
        if db is None:
            return {"enabled": False, "stats": None}
        return {"enabled": True, "stats": db.get_stats()}

    @app.get("/metrics/summary")
    def metrics_summary() -> dict:
        return active_monitor.summary()

    @app.get("/benchmark")
    def benchmark_results() -> dict:
        path = Path("artifacts/benchmark_results.json")
        if not path.exists():
            return {"results": []}
        return {"results": json.loads(path.read_text(encoding="utf-8"))}

    return app


def load_default_app() -> FastAPI:
    """Load saved artifacts, MovieLens 1M, optional PostgreSQL & Redis."""
    artifacts = Path("artifacts")
    with open(artifacts / "retriever.pkl", "rb") as f:
        retriever = pickle.load(f)
    with open(artifacts / "ranker.pkl", "rb") as f:
        ranker = pickle.load(f)
    ratings, movies = load_movielens("data/ml-1m")

    db: DatabaseRepository | None = None
    db_url = get_database_url()
    if db_url:
        try:
            db = DatabaseRepository(db_url)
            if os.getenv("AUTO_CREATE_TABLES", "false").lower() in {"1", "true"}:
                db.create_tables()
            db.seed_movies(movies)
        except Exception:
            db = None

    cache = build_cache_from_env()
    return create_app(
        retriever=retriever,
        ranker=ranker,
        ratings=ratings,
        movies=movies,
        db=db,
        cache=cache,
    )


app = None
if Path("artifacts/retriever.pkl").exists() and Path("artifacts/ranker.pkl").exists():
    app = load_default_app()
