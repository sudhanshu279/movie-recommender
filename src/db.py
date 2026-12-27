"""PostgreSQL persistence layer using SQLAlchemy 2.0 (with SQLite test compatibility)."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from typing import Any

import pandas as pd
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    create_engine,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from src.session import SessionEvent, SessionState, normalize_traffic_source


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class MovieRecord(Base):
    __tablename__ = "movies"

    movie_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    genres: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    release_year: Mapped[int | None] = mapped_column(Integer, nullable=True)


class SessionRecord(Base):
    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    traffic_source: Mapped[str] = mapped_column(
        String(16), nullable=False, default="real", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class UserEventRecord(Base):
    __tablename__ = "user_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    movie_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    query: Mapped[str | None] = mapped_column(String(256), nullable=True)
    watch_duration_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    traffic_source: Mapped[str] = mapped_column(
        String(16), nullable=False, default="real", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class RecommendationLogRecord(Base):
    __tablename__ = "recommendation_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    endpoint: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(
        String(64), nullable=False, default="svd_faiss_lgbm_v1"
    )
    recommended_movie_ids: Mapped[list[int]] = mapped_column(JSON, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cache_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    traffic_source: Mapped[str] = mapped_column(
        String(16), nullable=False, default="real", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class ApiRequestLogRecord(Base):
    __tablename__ = "api_request_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    method: Mapped[str] = mapped_column(String(16), nullable=False)
    path: Mapped[str] = mapped_column(String(256), nullable=False, index=True)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    traffic_source: Mapped[str] = mapped_column(
        String(16), nullable=False, default="real", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


def get_database_url(default: str | None = None) -> str | None:
    return os.getenv("DATABASE_URL", default)


def create_db_engine(database_url: str) -> Engine:
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(database_url, **kwargs)


class DatabaseRepository:
    """High-level persistence helper for movies, sessions, events, and logs."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.engine = create_db_engine(database_url)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def create_tables(self) -> None:
        """Create tables directly (used by unit tests; prod uses Alembic)."""
        Base.metadata.create_all(self.engine)

    def seed_movies(self, movies: pd.DataFrame) -> int:
        """Idempotently seed movie metadata into the ``movies`` table."""
        if movies.empty:
            return 0
        years = (
            movies["title"]
            .astype(str)
            .str.extract(r"\((\d{4})\)\s*$", expand=False)
        )
        inserted = 0
        with self.SessionLocal() as db:
            existing_ids = set(db.scalars(select(MovieRecord.movie_id)).all())
            to_add: list[MovieRecord] = []
            for idx, row in movies.iterrows():
                mid = int(row["movie_id"])
                if mid in existing_ids:
                    continue
                year_val = years.loc[idx]
                year_int = int(year_val) if pd.notna(year_val) else None
                to_add.append(
                    MovieRecord(
                        movie_id=mid,
                        title=str(row["title"]),
                        genres=str(row.get("genres") or ""),
                        release_year=year_int,
                    )
                )
            if to_add:
                db.add_all(to_add)
                db.commit()
                inserted = len(to_add)
        return inserted

    def upsert_session(self, state: SessionState) -> None:
        with self.SessionLocal() as db:
            record = db.get(SessionRecord, state.session_id)
            if record is None:
                record = SessionRecord(
                    session_id=state.session_id,
                    user_id=state.user_id,
                    traffic_source=normalize_traffic_source(state.traffic_source),
                    created_at=datetime.fromisoformat(state.created_at),
                    updated_at=datetime.fromisoformat(state.updated_at),
                )
                db.add(record)
            else:
                record.user_id = state.user_id
                record.updated_at = datetime.fromisoformat(state.updated_at)
            db.commit()

    def get_session(self, session_id: str) -> SessionState | None:
        with self.SessionLocal() as db:
            record = db.get(SessionRecord, session_id)
            if record is None:
                return None
            events = db.scalars(
                select(UserEventRecord)
                .where(UserEventRecord.session_id == session_id)
                .order_by(UserEventRecord.id.asc())
            ).all()
            return SessionState(
                session_id=record.session_id,
                user_id=record.user_id,
                traffic_source=normalize_traffic_source(record.traffic_source),
                events=[
                    SessionEvent(
                        event_type=ev.event_type,  # type: ignore[arg-type]
                        movie_id=ev.movie_id,
                        query=ev.query,
                        watch_duration_sec=ev.watch_duration_sec,
                        traffic_source=normalize_traffic_source(ev.traffic_source),
                        timestamp=ev.created_at.isoformat(),
                    )
                    for ev in events
                ],
                created_at=record.created_at.isoformat(),
                updated_at=record.updated_at.isoformat(),
            )

    def log_event(
        self,
        session_id: str,
        event: SessionEvent,
        user_id: int | None = None,
    ) -> None:
        with self.SessionLocal() as db:
            if db.get(SessionRecord, session_id) is None:
                db.add(
                    SessionRecord(
                        session_id=session_id,
                        user_id=user_id,
                        traffic_source=normalize_traffic_source(event.traffic_source),
                        created_at=datetime.fromisoformat(event.timestamp),
                        updated_at=datetime.fromisoformat(event.timestamp),
                    )
                )
            else:
                rec = db.get(SessionRecord, session_id)
                if rec is not None:
                    rec.updated_at = datetime.fromisoformat(event.timestamp)
            db.add(
                UserEventRecord(
                    session_id=session_id,
                    user_id=user_id,
                    event_type=event.event_type,
                    movie_id=event.movie_id,
                    query=event.query,
                    watch_duration_sec=float(event.watch_duration_sec or 0.0),
                    traffic_source=normalize_traffic_source(event.traffic_source),
                    created_at=datetime.fromisoformat(event.timestamp),
                )
            )
            db.commit()

    def log_recommendation(
        self,
        endpoint: str,
        recommended_movie_ids: list[int],
        latency_ms: float,
        traffic_source: str = "real",
        session_id: str | None = None,
        user_id: int | None = None,
        model_version: str = "svd_faiss_lgbm_v1",
        cache_hit: bool = False,
    ) -> None:
        with self.SessionLocal() as db:
            db.add(
                RecommendationLogRecord(
                    session_id=session_id,
                    user_id=user_id,
                    endpoint=endpoint,
                    model_version=model_version,
                    recommended_movie_ids=[int(mid) for mid in recommended_movie_ids],
                    latency_ms=float(latency_ms),
                    cache_hit=bool(cache_hit),
                    traffic_source=normalize_traffic_source(traffic_source),
                )
            )
            db.commit()

    def log_api_request(
        self,
        method: str,
        path: str,
        status_code: int,
        latency_ms: float,
        traffic_source: str = "real",
    ) -> None:
        with self.SessionLocal() as db:
            db.add(
                ApiRequestLogRecord(
                    method=method,
                    path=path,
                    status_code=int(status_code),
                    latency_ms=float(latency_ms),
                    traffic_source=normalize_traffic_source(traffic_source),
                )
            )
            db.commit()

    def list_recent_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recently updated sessions with event counts."""
        from sqlalchemy import func

        with self.SessionLocal() as db:
            stmt = (
                select(
                    SessionRecord,
                    func.count(UserEventRecord.id).label("event_count"),
                )
                .outerjoin(
                    UserEventRecord,
                    UserEventRecord.session_id == SessionRecord.session_id,
                )
                .group_by(SessionRecord.session_id)
                .order_by(SessionRecord.updated_at.desc())
                .limit(limit)
            )
            rows = db.execute(stmt).all()
            return [
                {
                    "session_id": rec.session_id,
                    "user_id": rec.user_id,
                    "traffic_source": rec.traffic_source,
                    "event_count": int(ev_count),
                    "created_at": rec.created_at.isoformat(),
                    "updated_at": rec.updated_at.isoformat(),
                }
                for rec, ev_count in rows
            ]

    def get_stats(self) -> dict[str, Any]:
        """Return row counts across all persisted tables."""
        from sqlalchemy import func

        with self.SessionLocal() as db:
            def _count(model: Any) -> int:
                return int(db.scalar(select(func.count()).select_from(model)) or 0)

            real_events = int(
                db.scalar(
                    select(func.count())
                    .select_from(UserEventRecord)
                    .where(UserEventRecord.traffic_source == "real")
                )
                or 0
            )
            sim_events = int(
                db.scalar(
                    select(func.count())
                    .select_from(UserEventRecord)
                    .where(UserEventRecord.traffic_source == "simulated")
                )
                or 0
            )
            return {
                "movies": _count(MovieRecord),
                "sessions": _count(SessionRecord),
                "user_events": _count(UserEventRecord),
                "real_events": real_events,
                "simulated_events": sim_events,
                "recommendation_logs": _count(RecommendationLogRecord),
                "api_request_logs": _count(ApiRequestLogRecord),
            }

    def close(self) -> None:
        self.engine.dispose()
