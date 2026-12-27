"""Interactive Streamlit demo UI for the Two-Stage Movie Recommender."""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import requests
import streamlit as st

from src.data import load_movielens
from src.features import FEATURE_COLUMNS, build_features
from src.session import SessionEvent, SessionRecommender, SessionState

API_BASE_URL = os.getenv("API_BASE_URL", "").rstrip("/")

st.set_page_config(page_title="Two-Stage Movie Recommender", layout="wide")
st.title("🎬 Two-Stage Movie Recommender")


@st.cache_resource
def load_assets():
    artifacts = Path("artifacts")
    with open(artifacts / "retriever.pkl", "rb") as f:
        retriever = pickle.load(f)
    with open(artifacts / "ranker.pkl", "rb") as f:
        ranker = pickle.load(f)
    metrics = {}
    if (artifacts / "metrics.json").exists():
        metrics = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    benchmarks = []
    if (artifacts / "benchmark_results.json").exists():
        benchmarks = json.loads(
            (artifacts / "benchmark_results.json").read_text(encoding="utf-8")
        )
    ratings, movies = load_movielens("data/ml-1m")
    sess_rec = SessionRecommender(retriever, ranker, ratings, movies)
    return retriever, ranker, metrics, benchmarks, ratings, movies, sess_rec


retriever, ranker, metrics, benchmarks, ratings, movies, sess_rec = load_assets()

if metrics:
    col1, col2, col3 = st.columns(3)
    col1.metric("Stage 1 Recall@50", f"{metrics['stage1_recall_at_50']:.4f}")
    col2.metric("Stage 1 NDCG@10", f"{metrics['stage1_ndcg_at_10']:.4f}")
    delta = metrics["stage2_ndcg_at_10"] - metrics["stage1_ndcg_at_10"]
    col3.metric(
        "Stage 2 NDCG@10",
        f"{metrics['stage2_ndcg_at_10']:.4f}",
        delta=f"{delta:+.4f}",
    )

traffic_source = st.sidebar.selectbox(
    "Traffic source tag",
    ["real", "simulated"],
    help="Distinguish simulated demo traffic from real user traffic in monitoring.",
)

tab_similar, tab_session, tab_user, tab_bench, tab_monitor = st.tabs(
    [
        "🔎 Find Similar Movies",
        "⚡ Real-Time Session",
        "👤 Personalized (By User ID)",
        "📊 Model Comparison",
        "📡 Monitoring",
    ]
)

with tab_similar:
    st.subheader("Type a movie you liked to find similar movies")
    movie_options = movies.sort_values("title").reset_index(drop=True)
    options = {
        f"{row['title']} ({row['genres']})": int(row["movie_id"])
        for _, row in movie_options.iterrows()
    }
    labels = list(options.keys())
    default_idx = next(
        (i for i, label in enumerate(labels) if label.startswith("Toy Story (1995)")),
        0,
    )

    ctrl1, ctrl2 = st.columns([2, 1])
    with ctrl1:
        selected_label = st.selectbox(
            "Search movie (start typing for live suggestions)",
            labels,
            index=default_idx,
            placeholder="Start typing a movie title, e.g. Matrix, Godfather, Titanic...",
        )
    with ctrl2:
        sim_k = st.slider(
            "Number of similar movies", min_value=5, max_value=20, value=10, key="sim_k"
        )

    if selected_label:
        selected_id = options[selected_label]
        sim_results = retriever.similar_movies(selected_id, k=sim_k)
        if not sim_results:
            st.info(
                "This movie has no training interactions in the SVD embeddings yet."
            )
        else:
            sim_df = pd.DataFrame(sim_results, columns=["movie_id", "similarity"])
            sim_df = sim_df.merge(movies, on="movie_id", how="left")
            sim_df["similarity"] = sim_df["similarity"].round(4)
            st.dataframe(
                sim_df[["title", "genres", "similarity"]],
                use_container_width=True,
                hide_index=True,
            )

with tab_session:
    st.subheader("Real-Time Session Recommendations")
    st.caption(
        "Record clicks, searches, likes, and watch duration to watch the Top 10 update immediately."
    )

    if "active_session" not in st.session_state:
        st.session_state.active_session = SessionState(traffic_source=traffic_source)
    state: SessionState = st.session_state.active_session

    def _record_event(ev: SessionEvent) -> None:
        state.add_event(ev)
        if API_BASE_URL:
            try:
                if "api_session_id" not in st.session_state:
                    r = requests.post(
                        f"{API_BASE_URL}/sessions",
                        json={"traffic_source": traffic_source},
                        timeout=3,
                    )
                    if r.ok:
                        st.session_state.api_session_id = r.json()["session_id"]
                if "api_session_id" in st.session_state:
                    requests.post(
                        f"{API_BASE_URL}/sessions/{st.session_state.api_session_id}/events",
                        json=ev.to_dict(),
                        headers={"X-Traffic-Source": traffic_source},
                        timeout=3,
                    )
            except Exception:
                pass

    movie_options = movies.sort_values("title").reset_index(drop=True)
    sess_options = {
        f"{row['title']}": int(row["movie_id"]) for _, row in movie_options.iterrows()
    }

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        sess_movie_label = st.selectbox(
            "Movie", list(sess_options.keys()), key="sess_movie"
        )
    with c2:
        sess_event_type = st.selectbox(
            "Event", ["click", "like", "watch", "search"], key="sess_event_type"
        )
    with c3:
        watch_sec = st.number_input(
            "Watch sec", min_value=0, max_value=18000, value=600, step=60
        )
    with c4:
        search_q = st.text_input("Search query (optional)", value="")

    b1, b2 = st.columns([1, 4])
    with b1:
        if st.button("Add Event", type="primary"):
            ev = SessionEvent(
                event_type=sess_event_type,
                movie_id=None
                if (sess_event_type == "search" and search_q.strip())
                else sess_options[sess_movie_label],
                query=search_q.strip() or None,
                watch_duration_sec=float(watch_sec) if sess_event_type == "watch" else 0.0,
                traffic_source=traffic_source,
            )
            _record_event(ev)
    with b2:
        if st.button("Reset Session"):
            st.session_state.active_session = SessionState(traffic_source=traffic_source)
            st.session_state.pop("api_session_id", None)
            state = st.session_state.active_session

    # Fetch recs through FastAPI (exercises Redis cache + Postgres logs) when available
    cache_badge = "local in-process"
    recs = None
    if API_BASE_URL and "api_session_id" in st.session_state:
        try:
            r_rec = requests.get(
                f"{API_BASE_URL}/sessions/{st.session_state.api_session_id}/recommendations",
                params={"k": 10},
                headers={"X-Traffic-Source": traffic_source},
                timeout=3,
            )
            if r_rec.ok:
                payload = r_rec.json()
                recs = payload.get("recommendations", [])
                cache_badge = "Redis HIT" if payload.get("cache_hit") else "Redis MISS (recomputed)"
        except Exception:
            recs = None

    if recs is None:
        raw_recs = sess_rec.recommend(state, k=10)
        recs = pd.DataFrame(raw_recs).merge(movies, on="movie_id", how="left").to_dict("records")

    left_s, right_s = st.columns([1, 2])
    with left_s:
        st.markdown(f"**Session Events ({len(state.events)})** · `{cache_badge}`")
        if state.events:
            ev_rows = []
            title_map = dict(zip(movies["movie_id"], movies["title"]))
            for ev in reversed(state.events):
                ev_rows.append(
                    {
                        "event": ev.event_type,
                        "movie/query": title_map.get(ev.movie_id, ev.query or ""),
                        "watch_s": int(ev.watch_duration_sec),
                        "source": ev.traffic_source,
                    }
                )
            st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Add a click, like, watch, or search event to personalize this session.")
    with right_s:
        st.markdown("**Updated Top 10 Recommendations (quick actions update instantly)**")
        for rank, item in enumerate(recs[:10], start=1):
            mid = int(item["movie_id"])
            row_c1, row_c2, row_c3, row_c4 = st.columns([5, 1, 1, 1.3])
            with row_c1:
                st.markdown(
                    f"**{rank}. {item['title']}**  \n"
                    f"`{item['genres']}` · session `{item['session_score']:.3f}` · "
                    f"lgbm `{item['stage2_score']:.3f}` · final `{item['final_score']:.3f}`"
                )
            with row_c2:
                if st.button("Click", key=f"s_click_{rank}_{mid}"):
                    _record_event(SessionEvent(event_type="click", movie_id=mid, traffic_source=traffic_source))
                    st.rerun()
            with row_c3:
                if st.button("Like", key=f"s_like_{rank}_{mid}"):
                    _record_event(SessionEvent(event_type="like", movie_id=mid, traffic_source=traffic_source))
                    st.rerun()
            with row_c4:
                if st.button("Watch 15m", key=f"s_watch_{rank}_{mid}"):
                    _record_event(
                        SessionEvent(
                            event_type="watch",
                            movie_id=mid,
                            watch_duration_sec=900.0,
                            traffic_source=traffic_source,
                        )
                    )
                    st.rerun()

with tab_user:
    st.subheader("Compare Stage 1 Retrieval vs. Stage 2 Re-Ranking")
    sample_users = sorted(list(retriever._user_to_idx.keys()))[:200]
    ctrl1, ctrl2 = st.columns([1, 1])
    with ctrl1:
        user_id = st.number_input(
            "User ID", min_value=1, max_value=10000, value=int(sample_users[0])
        )
    with ctrl2:
        top_k = st.slider(
            "Top-K recommendations", min_value=5, max_value=20, value=10, key="user_k"
        )

    user_history = (
        ratings[ratings["user_id"] == user_id]
        .merge(movies, on="movie_id", how="left")
        .sort_values(["rating", "timestamp"], ascending=[False, False])
        .head(10)
    )

    st.markdown(f"**User {user_id} — Top Rated Watch History**")
    if user_history.empty:
        st.info("Cold-start user: no history found. Falling back to popular movies.")
    else:
        st.dataframe(
            user_history[["title", "genres", "rating"]],
            use_container_width=True,
            hide_index=True,
        )

    candidates = retriever.retrieve(int(user_id), k=max(50, top_k), exclude_seen=True)
    cand_df = pd.DataFrame(
        [
            {"user_id": int(user_id), "movie_id": int(mid), "retrieval_score": float(sc)}
            for mid, sc in candidates
        ]
    )
    feats = build_features(cand_df, ratings, movies)
    stage2_scores = ranker.predict(feats[FEATURE_COLUMNS])

    cand_view = cand_df.merge(movies, on="movie_id", how="left")
    cand_view["stage2_score"] = stage2_scores

    left, right = st.columns(2)
    with left:
        st.markdown("**Stage 1 — SVD Retrieval Candidates**")
        st.dataframe(
            cand_view[["title", "genres", "retrieval_score"]].head(top_k),
            use_container_width=True,
            hide_index=True,
        )

    with right:
        st.markdown("**Stage 2 — LightGBM Re-Ranked**")
        reranked = cand_view.sort_values("stage2_score", ascending=False).head(top_k)
        st.dataframe(
            reranked[["title", "genres", "stage2_score", "retrieval_score"]],
            use_container_width=True,
            hide_index=True,
        )

with tab_bench:
    st.subheader("5-Model Chronological Split Comparison")
    if not benchmarks:
        st.info(
            "Run `python -m src.benchmark` to generate `artifacts/benchmark_results.json`."
        )
    else:
        bdf = pd.DataFrame(benchmarks)
        st.dataframe(bdf, use_container_width=True, hide_index=True)
        metric_cols = [c for c in ["recall_at_10", "ndcg_at_10", "mrr_at_10"] if c in bdf.columns]
        if metric_cols:
            st.bar_chart(bdf.set_index("model")[metric_cols])

with tab_monitor:
    st.subheader("Live API Monitoring (Real vs. Simulated Traffic)")
    if not API_BASE_URL:
        st.info(
            "Set `API_BASE_URL=http://api:8000` (configured automatically in Docker Compose) "
            "to inspect live FastAPI latency, request counts, coverage, and CTR."
        )
    else:
        try:
            resp = requests.get(f"{API_BASE_URL}/metrics/summary", timeout=3)
            resp.raise_for_status()
            summary = resp.json()
            c_all, c_real, c_sim = st.columns(3)
            for col, label, key in [
                (c_all, "Overall", "overall"),
                (c_real, "Real Traffic", "real"),
                (c_sim, "Simulated Demo", "simulated"),
            ]:
                data = summary.get(key, {})
                with col:
                    st.markdown(f"**{label}**")
                    st.metric("Requests", data.get("request_count", 0))
                    st.metric("Avg Latency (ms)", f"{data.get('avg_latency_ms', 0):.2f}")
                    st.metric("Coverage", f"{data.get('coverage', 0):.4f}")
                    st.metric("CTR", f"{data.get('ctr', 0):.4f}")

            db_resp = requests.get(f"{API_BASE_URL}/db/stats", timeout=3)
            if db_resp.ok:
                db_data = db_resp.json()
                st.divider()
                st.markdown("**PostgreSQL Persistence**")
                if db_data.get("enabled") and db_data.get("stats"):
                    s = db_data["stats"]
                    d1, d2, d3, d4, d5 = st.columns(5)
                    d1.metric("Movies", s.get("movies", 0))
                    d2.metric("Sessions", s.get("sessions", 0))
                    d3.metric("Events", s.get("user_events", 0))
                    d4.metric("Rec Logs", s.get("recommendation_logs", 0))
                    d5.metric("API Logs", s.get("api_request_logs", 0))
                else:
                    st.info("PostgreSQL is not configured (set `DATABASE_URL` to enable).")
        except Exception as exc:
            st.warning(f"Could not reach API monitoring endpoint: {exc}")
