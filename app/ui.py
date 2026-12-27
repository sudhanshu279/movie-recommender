"""Interactive Streamlit demo UI for the Two-Stage Movie Recommender."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from src.data import load_movielens
from src.features import FEATURE_COLUMNS, build_features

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
    ratings, movies = load_movielens("data/ml-1m")
    return retriever, ranker, metrics, ratings, movies


retriever, ranker, metrics, ratings, movies = load_assets()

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

tab_similar, tab_user = st.tabs(
    ["🔎 Find Similar Movies", "👤 Personalized (By User ID)"]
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
