import pandas as pd
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from src.cache import InMemoryCache, SessionCache
from src.db import DatabaseRepository
from src.session import SessionEvent, SessionState


def test_alembic_migration_creates_expected_tables(tmp_path):
    db_file = tmp_path / "test_migrated.db"
    db_url = f"sqlite:///{db_file}"
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")

    repo = DatabaseRepository(db_url)
    tables = set(inspect(repo.engine).get_table_names())
    assert {
        "movies",
        "sessions",
        "user_events",
        "recommendation_logs",
        "api_request_logs",
    } <= tables
    repo.close()


def test_db_repository_persists_movies_sessions_events_and_logs(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'repo.db'}"
    repo = DatabaseRepository(db_url)
    repo.create_tables()

    movies = pd.DataFrame(
        {
            "movie_id": [1, 2],
            "title": ["Toy Story (1995)", "Matrix, The (1999)"],
            "genres": ["Animation|Comedy", "Action|Sci-Fi"],
        }
    )
    assert repo.seed_movies(movies) == 2
    assert repo.seed_movies(movies) == 0  # idempotent

    state = SessionState(user_id=7, traffic_source="simulated")
    repo.upsert_session(state)
    repo.log_event(
        session_id=state.session_id,
        event=SessionEvent(
            event_type="watch",
            movie_id=2,
            watch_duration_sec=900,
            traffic_source="simulated",
        ),
        user_id=7,
    )
    repo.log_recommendation(
        endpoint="/sessions/recommendations",
        recommended_movie_ids=[1, 2],
        latency_ms=4.2,
        traffic_source="simulated",
        session_id=state.session_id,
        user_id=7,
        cache_hit=False,
    )
    repo.log_api_request(
        method="GET",
        path="/sessions/abc/recommendations",
        status_code=200,
        latency_ms=5.1,
        traffic_source="simulated",
    )

    loaded = repo.get_session(state.session_id)
    assert loaded is not None
    assert loaded.user_id == 7
    assert loaded.traffic_source == "simulated"
    assert len(loaded.events) == 1
    assert loaded.events[0].event_type == "watch"
    assert loaded.events[0].watch_duration_sec == 900.0

    stats = repo.get_stats()
    assert stats["movies"] == 2
    assert stats["sessions"] == 1
    assert stats["user_events"] == 1
    assert stats["simulated_events"] == 1
    assert stats["real_events"] == 0
    assert stats["recommendation_logs"] == 1
    assert stats["api_request_logs"] == 1

    recent = repo.list_recent_sessions(limit=5)
    assert len(recent) == 1
    assert recent[0]["session_id"] == state.session_id
    assert recent[0]["event_count"] == 1
    repo.close()


def test_session_cache_set_get_and_invalidate():
    cache = SessionCache(backend=InMemoryCache())
    cache.set_session("s1", {"session_id": "s1", "events": []})
    cache.set_session_recs("s1", 10, {"recommendations": [{"movie_id": 1}]})
    cache.set_session_recs("s1", 5, {"recommendations": [{"movie_id": 2}]})
    cache.set_session_recs("s2", 10, {"recommendations": [{"movie_id": 3}]})

    assert cache.get_session("s1") is not None
    assert cache.get_session_recs("s1", 10) is not None

    deleted = cache.invalidate_session("s1")
    assert deleted == 2
    assert cache.get_session("s1") is None
    assert cache.get_session_recs("s1", 10) is None
    assert cache.get_session_recs("s1", 5) is None
    # Unrelated session stays cached
    assert cache.get_session_recs("s2", 10) is not None
