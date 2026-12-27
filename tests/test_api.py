import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.api import create_app
from src.features import FEATURE_COLUMNS, build_features
from src.ranking import MovieRanker
from src.retrieval import CandidateRetriever


def _build_test_client() -> TestClient:
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "movie_id": [10, 11, 12, 10, 13, 14, 11, 12, 14],
            "rating": [5, 4, 5, 4, 5, 3, 5, 4, 5],
            "timestamp": list(range(9)),
        }
    )
    movies = pd.DataFrame(
        {
            "movie_id": [10, 11, 12, 13, 14],
            "title": [
                "Alpha (1995)",
                "Beta (1996)",
                "Gamma (1997)",
                "Delta (1998)",
                "Epsilon (1999)",
            ],
            "genres": ["Action", "Drama", "Action|Sci-Fi", "Comedy", "Drama|Sci-Fi"],
        }
    )
    retriever = CandidateRetriever().fit(ratings, n_factors=2)

    rows = []
    for uid in [1, 2, 3]:
        for mid, score in retriever.retrieve(uid, k=2):
            rows.append({"user_id": uid, "movie_id": mid, "retrieval_score": score})
    cand_df = pd.DataFrame(rows)
    feats = build_features(cand_df, ratings, movies)
    y = np.array([1, 0] * 3)
    ranker = MovieRanker(n_estimators=5).fit(feats[FEATURE_COLUMNS], y, group=[2, 2, 2])

    app = create_app(
        retriever=retriever, ranker=ranker, ratings=ratings, movies=movies
    )
    return TestClient(app)


def test_health_endpoint():
    client = _build_test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_recommend_known_user_returns_top_k():
    client = _build_test_client()
    resp = client.get("/recommend/1?k=2")
    assert resp.status_code == 200
    data = resp.json()
    assert data["user_id"] == 1
    assert data["cold_start"] is False
    assert len(data["recommendations"]) == 2
    first = data["recommendations"][0]
    assert {"movie_id", "title", "genres", "stage1_score", "stage2_score"} <= set(
        first.keys()
    )


def test_recommend_invalid_user_returns_404():
    client = _build_test_client()
    resp = client.get("/recommend/9999?k=2&fallback=false")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_recommend_cold_start_user_with_fallback():
    client = _build_test_client()
    resp = client.get("/recommend/9999?k=2&fallback=true")
    assert resp.status_code == 200
    data = resp.json()
    assert data["cold_start"] is True
    assert len(data["recommendations"]) == 2


def test_similar_movies_endpoint():
    client = _build_test_client()
    resp = client.get("/similar?title=alpha&k=2")
    assert resp.status_code == 200
    data = resp.json()
    assert data["query_movie"]["movie_id"] == 10
    assert len(data["similar_movies"]) == 2
    assert all(m["movie_id"] != 10 for m in data["similar_movies"])
    assert {"movie_id", "title", "genres", "similarity"} <= set(
        data["similar_movies"][0].keys()
    )


def test_similar_movies_not_found():
    client = _build_test_client()
    resp = client.get("/similar?title=nonexistent_xyz&k=2")
    assert resp.status_code == 404


def test_session_lifecycle_cache_invalidation_and_monitoring():
    client = _build_test_client()

    # Create simulated session
    create = client.post(
        "/sessions",
        json={"user_id": 1, "traffic_source": "simulated"},
    )
    assert create.status_code == 200
    sid = create.json()["session_id"]

    # First recommendation call is a cache miss; second is a cache hit
    r1 = client.get(f"/sessions/{sid}/recommendations?k=2")
    assert r1.status_code == 200
    assert r1.json()["cache_hit"] is False

    r2 = client.get(f"/sessions/{sid}/recommendations?k=2")
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True

    # Recording a click event invalidates the session cache
    ev = client.post(
        f"/sessions/{sid}/events",
        json={"event_type": "click", "movie_id": 13, "traffic_source": "simulated"},
    )
    assert ev.status_code == 200
    assert ev.json()["cache_invalidated"] is True
    assert ev.json()["invalidated_rec_keys"] >= 1

    # Next recommendation call recomputes (cache miss)
    r3 = client.get(f"/sessions/{sid}/recommendations?k=2")
    assert r3.status_code == 200
    assert r3.json()["cache_hit"] is False

    # Real traffic request is tracked separately from simulated
    real_rec = client.get("/recommend/1?k=2", headers={"X-Traffic-Source": "real"})
    assert real_rec.status_code == 200

    metrics = client.get("/metrics/summary").json()
    assert metrics["simulated"]["recommendation_clicks"] == 1
    assert metrics["real"]["recommendation_clicks"] == 0
    assert metrics["real"]["recommendation_impressions"] == 1


