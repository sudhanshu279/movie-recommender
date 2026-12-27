"""Initial schema: movies, sessions, user_events, recommendation_logs, api_request_logs.

Revision ID: 0001_initial_schema
Revises: None
Create Date: 2026-12-27
"""

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "movies",
        sa.Column("movie_id", sa.Integer(), primary_key=True),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("genres", sa.String(length=256), nullable=False, server_default=""),
        sa.Column("release_year", sa.Integer(), nullable=True),
    )

    op.create_table(
        "sessions",
        sa.Column("session_id", sa.String(length=64), primary_key=True),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column(
            "traffic_source",
            sa.String(length=16),
            nullable=False,
            server_default="real",
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_sessions_user_id", "sessions", ["user_id"])
    op.create_index("ix_sessions_traffic_source", "sessions", ["traffic_source"])

    op.create_table(
        "user_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "session_id",
            sa.String(length=64),
            sa.ForeignKey("sessions.session_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column("event_type", sa.String(length=32), nullable=False),
        sa.Column("movie_id", sa.Integer(), nullable=True),
        sa.Column("query", sa.String(length=256), nullable=True),
        sa.Column(
            "watch_duration_sec", sa.Float(), nullable=False, server_default="0"
        ),
        sa.Column(
            "traffic_source",
            sa.String(length=16),
            nullable=False,
            server_default="real",
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_user_events_session_id", "user_events", ["session_id"])
    op.create_index("ix_user_events_user_id", "user_events", ["user_id"])
    op.create_index("ix_user_events_event_type", "user_events", ["event_type"])
    op.create_index("ix_user_events_movie_id", "user_events", ["movie_id"])
    op.create_index("ix_user_events_traffic_source", "user_events", ["traffic_source"])

    op.create_table(
        "recommendation_logs",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.String(length=64), nullable=True),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column("endpoint", sa.String(length=128), nullable=False),
        sa.Column(
            "model_version",
            sa.String(length=64),
            nullable=False,
            server_default="svd_faiss_lgbm_v1",
        ),
        sa.Column("recommended_movie_ids", sa.JSON(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("cache_hit", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column(
            "traffic_source",
            sa.String(length=16),
            nullable=False,
            server_default="real",
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_recommendation_logs_session_id", "recommendation_logs", ["session_id"]
    )
    op.create_index(
        "ix_recommendation_logs_user_id", "recommendation_logs", ["user_id"]
    )
    op.create_index(
        "ix_recommendation_logs_endpoint", "recommendation_logs", ["endpoint"]
    )
    op.create_index(
        "ix_recommendation_logs_traffic_source",
        "recommendation_logs",
        ["traffic_source"],
    )

    op.create_table(
        "api_request_logs",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("method", sa.String(length=16), nullable=False),
        sa.Column("path", sa.String(length=256), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column(
            "traffic_source",
            sa.String(length=16),
            nullable=False,
            server_default="real",
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_api_request_logs_path", "api_request_logs", ["path"])
    op.create_index(
        "ix_api_request_logs_status_code", "api_request_logs", ["status_code"]
    )
    op.create_index(
        "ix_api_request_logs_traffic_source", "api_request_logs", ["traffic_source"]
    )


def downgrade() -> None:
    op.drop_table("api_request_logs")
    op.drop_table("recommendation_logs")
    op.drop_table("user_events")
    op.drop_table("sessions")
    op.drop_table("movies")
