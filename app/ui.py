"""Interactive Streamlit demo UI for the Two-Stage Movie Recommender."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st

from src.data import load_movielens
from src.features import FEATURE_COLUMNS, build_features

st.set_page_config(page_title="Two-Stage Movie Recommender", layout="wide")
st.title("🎬 Two-Stage Movie Recommender (SVD + FAISS → LightGBM)")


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

st.sidebar.header("Controls")
sample_users = sorted(list(retriever._user_to_idx.keys()))[:200]
user_id = st.sidebar.number_input(
    "User ID", min_value=1, max_value=10000, value=int(sample_users[0])
)
top_k = st.sidebar.slider("Top-K recommendations", min_value=5, max_value=20, value=10)

user_history = (
    ratings[ratings["user_id"] == user_id]
    .merge(movies, on="movie_id", how="left")
    .sort_values(["rating", "timestamp"], ascending=[False, False])
    .head(10)
)

st.subheader(f"User {user_id} — Top Rated Watch History")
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
    st.subheader("Stage 1 — SVD + FAISS Candidates")
    st.dataframe(
        cand_view[["title", "genres", "retrieval_score"]].head(top_k),
        use_container_width=True,
        hide_index=True,
    )

with right:
    st.subheader("Stage 2 — LightGBM Re-Ranked")
    reranked = cand_view.sort_values("stage2_score", ascending=False).head(top_k)
    st.dataframe(
        reranked[["title", "genres", "stage2_score", "retrieval_score"]],
        use_container_width=True,
        hide_index=True,
    )
