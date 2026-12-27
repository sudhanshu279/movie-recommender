import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS, build_features
from src.ranking import MovieRanker
from src.retrieval import CandidateRetriever
from src.session import (
    SessionEvent,
    SessionRecommender,
    SessionState,
    compute_event_weight,
)


def _fixtures():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
            "movie_id": [10, 11, 12, 10, 11, 13, 12, 13, 14, 10, 14, 15],
            "rating": [5, 5, 1, 5, 4, 2, 1, 5, 5, 4, 5, 5],
            "timestamp": list(range(12)),
        }
    )
    movies = pd.DataFrame(
        {
            "movie_id": [10, 11, 12, 13, 14, 15],
            "title": [
                "Toy Story (1995)",
                "Bug's Life (1998)",
                "Matrix (1999)",
                "Terminator (1991)",
                "Alien (1979)",
                "Blade Runner (1982)",
            ],
            "genres": [
                "Animation|Comedy",
                "Animation|Comedy",
                "Action|Sci-Fi",
                "Action|Sci-Fi",
                "Sci-Fi|Thriller",
                "Sci-Fi|Thriller",
            ],
        }
    )
    retriever = CandidateRetriever(use_faiss=False).fit(ratings, n_factors=2)
    rows = []
    for uid in [1, 2, 3, 4]:
        for mid, sc in retriever.retrieve(uid, k=3):
            rows.append({"user_id": uid, "movie_id": mid, "retrieval_score": sc})
    cand_df = pd.DataFrame(rows)
    feats = build_features(cand_df, ratings, movies)
    y = np.array([1, 0, 0] * 4)
    ranker = MovieRanker(n_estimators=5).fit(feats[FEATURE_COLUMNS], y, group=[3] * 4)
    return SessionRecommender(retriever, ranker, ratings, movies)


def test_event_weights_prioritize_likes_and_long_watches():
    assert compute_event_weight("like") > compute_event_weight("click")
    assert compute_event_weight("watch", 1200) > compute_event_weight("watch", 60)
    assert compute_event_weight("click") > compute_event_weight("search")


def test_session_recommendations_update_and_exclude_interacted():
    sess_rec = _fixtures()
    state = SessionState(user_id=None, traffic_source="simulated")
    initial = sess_rec.recommend(state, k=5)
    assert len(initial) == 5

    # Track click, search, like, and long watch duration
    state.add_event(SessionEvent(event_type="click", movie_id=12))
    state.add_event(SessionEvent(event_type="search", query="alien"))
    state.add_event(SessionEvent(event_type="like", movie_id=15))
    state.add_event(
        SessionEvent(event_type="watch", movie_id=14, watch_duration_sec=1800)
    )

    updated = sess_rec.recommend(state, k=5)
    updated_ids = [r["movie_id"] for r in updated]
    assert len(updated_ids) > 0
    # Clicked/liked/watched movies are excluded from fresh recs
    assert {12, 14, 15}.isdisjoint(updated_ids)
    # Scores are sorted descending
    finals = [r["final_score"] for r in updated]
    assert finals == sorted(finals, reverse=True)


def test_session_state_roundtrip_dict():
    state = SessionState(user_id=42, traffic_source="simulated")
    state.add_event(SessionEvent(event_type="like", movie_id=10, traffic_source="simulated"))

    restored = SessionState.from_dict(state.to_dict())
    assert restored.session_id == state.session_id
    assert restored.user_id == 42
    assert restored.traffic_source == "simulated"
    assert len(restored.events) == 1
    assert restored.events[0].movie_id == 10
