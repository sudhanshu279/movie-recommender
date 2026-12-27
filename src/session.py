"""Real-time session tracking and session-aware recommendations.

Extends the existing SVD + FAISS ``CandidateRetriever`` and LightGBM
``MovieRanker`` without replacing either model:

- Tracks session events: ``click``, ``search``, ``like``, and ``watch`` (with
  ``watch_duration_sec``).
- Computes a recency-weighted session preference vector in the learned SVD
  item-embedding space.
- Blends session-driven candidates with warm-user Stage 1 candidates (when a
  ``user_id`` is known), excludes already-interacted movies, and re-ranks with
  the existing LightGBM ``MovieRanker``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
import uuid

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS, build_features
from src.ranking import MovieRanker
from src.retrieval import CandidateRetriever, find_movies_by_title

EventType = Literal["click", "search", "like", "watch"]
TrafficSource = Literal["real", "simulated"]

VALID_EVENT_TYPES = {"click", "search", "like", "watch"}
VALID_TRAFFIC_SOURCES = {"real", "simulated"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_traffic_source(value: str | None) -> TrafficSource:
    """Normalize traffic source labels to ``'real'`` or ``'simulated'``."""
    if value and value.strip().lower() == "simulated":
        return "simulated"
    return "real"


def compute_event_weight(event_type: str, watch_duration_sec: float = 0.0) -> float:
    """Map an interaction event to a positive affinity weight."""
    if event_type == "like":
        return 3.0
    if event_type == "watch":
        duration = max(0.0, float(watch_duration_sec or 0.0))
        # Reward longer watches up to +2.5 extra weight (25+ min)
        return 1.0 + min(duration / 600.0, 2.5)
    if event_type == "click":
        return 1.5
    if event_type == "search":
        return 0.8
    return 0.5


@dataclass
class SessionEvent:
    event_type: EventType
    movie_id: int | None = None
    query: str | None = None
    watch_duration_sec: float = 0.0
    traffic_source: TrafficSource = "real"
    timestamp: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionEvent":
        return cls(
            event_type=data["event_type"],
            movie_id=data.get("movie_id"),
            query=data.get("query"),
            watch_duration_sec=float(data.get("watch_duration_sec") or 0.0),
            traffic_source=normalize_traffic_source(data.get("traffic_source")),
            timestamp=data.get("timestamp") or _utc_now_iso(),
        )


@dataclass
class SessionState:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    user_id: int | None = None
    traffic_source: TrafficSource = "real"
    events: list[SessionEvent] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)

    def add_event(self, event: SessionEvent) -> None:
        if event.event_type not in VALID_EVENT_TYPES:
            raise ValueError(
                f"Unsupported event_type '{event.event_type}'. "
                f"Expected one of {sorted(VALID_EVENT_TYPES)}."
            )
        self.events.append(event)
        self.updated_at = event.timestamp

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "traffic_source": self.traffic_source,
            "events": [ev.to_dict() for ev in self.events],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionState":
        return cls(
            session_id=data["session_id"],
            user_id=data.get("user_id"),
            traffic_source=normalize_traffic_source(data.get("traffic_source")),
            events=[SessionEvent.from_dict(ev) for ev in data.get("events", [])],
            created_at=data.get("created_at") or _utc_now_iso(),
            updated_at=data.get("updated_at") or _utc_now_iso(),
        )


class SessionRecommender:
    """Generates dynamically updated top-K recommendations for active sessions."""

    def __init__(
        self,
        retriever: CandidateRetriever,
        ranker: MovieRanker,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        recency_decay: float = 0.9,
    ) -> None:
        self.retriever = retriever
        self.ranker = ranker
        self.ratings = ratings
        self.movies = movies
        self.recency_decay = recency_decay
        self._movie_id_to_idx: dict[int, int] = {
            int(mid): idx for idx, mid in enumerate(retriever._idx_to_movie)
        }
        self._item_norms: np.ndarray = np.zeros(0, dtype=np.float32)
        if retriever._item_factors is not None:
            norms = np.linalg.norm(retriever._item_factors, axis=1)
            self._item_norms = np.where(norms == 0.0, 1.0, norms).astype(np.float32)

    def _resolve_event_movies(self, event: SessionEvent) -> list[int]:
        """Resolve a session event to one or more catalog movie IDs."""
        if event.movie_id is not None:
            return [int(event.movie_id)]
        if event.event_type == "search" and event.query:
            matches = find_movies_by_title(event.query, self.movies, limit=3)
            return [int(mid) for mid in matches["movie_id"].tolist()]
        return []

    def _session_vector(
        self, session: SessionState
    ) -> tuple[np.ndarray | None, set[int]]:
        """Build a normalized, recency-weighted SVD preference vector for the session."""
        if self.retriever._item_factors is None or not session.events:
            return None, set()

        item_vecs = self.retriever._item_factors
        weighted_sum = np.zeros(item_vecs.shape[1], dtype=np.float32)
        total_weight = 0.0
        interacted_movies: set[int] = set()

        n_events = len(session.events)
        for idx, event in enumerate(session.events):
            recency = self.recency_decay ** (n_events - 1 - idx)
            base_weight = compute_event_weight(event.event_type, event.watch_duration_sec)
            movie_ids = self._resolve_event_movies(event)
            if not movie_ids:
                continue

            per_movie_weight = (base_weight * recency) / len(movie_ids)
            for mid in movie_ids:
                if event.event_type in {"click", "like", "watch"}:
                    interacted_movies.add(mid)
                vec_idx = self._movie_id_to_idx.get(mid)
                if vec_idx is None:
                    continue
                weighted_sum += per_movie_weight * (
                    item_vecs[vec_idx] / self._item_norms[vec_idx]
                )
                total_weight += per_movie_weight

        if total_weight == 0.0:
            return None, interacted_movies

        norm = float(np.linalg.norm(weighted_sum))
        if norm == 0.0:
            return None, interacted_movies
        return (weighted_sum / norm).astype(np.float32), interacted_movies

    def recommend(
        self, session: SessionState, k: int = 10, pool_size: int = 60
    ) -> list[dict[str, Any]]:
        """Return updated top-``k`` movie recommendations for the given session."""
        if k <= 0:
            return []

        session_vec, interacted = self._session_vector(session)
        candidate_scores: dict[int, float] = {}

        # 1. Session-embedding candidates (cosine similarity in SVD item space)
        session_sims: dict[int, float] = {}
        if session_vec is not None and self.retriever._item_factors is not None:
            raw_dots = self.retriever._item_factors @ session_vec
            cos_sims = raw_dots / self._item_norms
            top_n = min(len(cos_sims), max(pool_size, k) + len(interacted))
            top_indices = np.argsort(-cos_sims)[:top_n]
            for idx in top_indices:
                mid = int(self.retriever._idx_to_movie[idx])
                if mid in interacted:
                    continue
                sim = float(cos_sims[idx])
                session_sims[mid] = sim
                candidate_scores[mid] = max(candidate_scores.get(mid, 0.0), sim)

        # 2. Warm-user (or cold-start popular) Stage 1 candidates
        base_user_id = int(session.user_id) if session.user_id and session.user_id > 0 else -1
        base_cands = self.retriever.retrieve(
            base_user_id, k=max(pool_size, k) + len(interacted), exclude_seen=True
        )
        for mid, score in base_cands:
            if mid in interacted:
                continue
            # Keep Stage 1 retrieval score alongside session similarity
            if mid not in candidate_scores:
                candidate_scores[mid] = float(score)

        if not candidate_scores:
            return []

        cand_rows = [
            {
                "user_id": base_user_id,
                "movie_id": int(mid),
                "retrieval_score": float(score),
            }
            for mid, score in candidate_scores.items()
        ]
        cand_df = pd.DataFrame(cand_rows)
        feats = build_features(cand_df, self.ratings, self.movies)
        stage2_scores = self.ranker.predict(feats[FEATURE_COLUMNS])

        # Blend LightGBM re-ranker score with real-time session affinity
        if session_vec is not None:
            # Normalize Stage 2 scores to [0, 1] for stable blending
            s2_min = float(stage2_scores.min())
            s2_max = float(stage2_scores.max())
            s2_norm = (
                (stage2_scores - s2_min) / (s2_max - s2_min)
                if s2_max > s2_min
                else np.zeros_like(stage2_scores)
            )
            sess_arr = np.array(
                [session_sims.get(int(mid), 0.0) for mid in cand_df["movie_id"]],
                dtype=float,
            )
            # 70% real-time session signal + 30% Stage 2 LightGBM ranking
            final_scores = 0.70 * sess_arr + 0.30 * s2_norm
        else:
            final_scores = stage2_scores

        order = np.argsort(-final_scores)[:k]
        results: list[dict[str, Any]] = []
        for idx in order:
            mid = int(cand_df.loc[idx, "movie_id"])
            results.append(
                {
                    "movie_id": mid,
                    "stage1_score": round(float(cand_df.loc[idx, "retrieval_score"]), 4),
                    "stage2_score": round(float(stage2_scores[idx]), 4),
                    "session_score": round(float(session_sims.get(mid, 0.0)), 4),
                    "final_score": round(float(final_scores[idx]), 4),
                }
            )
        return results
