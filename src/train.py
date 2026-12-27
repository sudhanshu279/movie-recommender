"""End-to-end training, offline evaluation, and artifact export script."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import download_movielens, load_movielens, time_split
from src.evaluate import mrr_at_k, ndcg_at_k, recall_at_k
from src.features import FEATURE_COLUMNS, build_features
from src.ranking import MovieRanker
from src.retrieval import CandidateRetriever
from src.tracking import log_training_run


def _build_ranking_dataset(
    retriever: CandidateRetriever,
    train_ratings: pd.DataFrame,
    eval_ratings: pd.DataFrame,
    movies: pd.DataFrame,
    n_candidates: int = 50,
    max_users: int = 500,
    relevant_threshold: float = 4.0,
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    """Build grouped (user, candidate movie) training data for LightGBM Ranker."""
    pos_by_user = (
        eval_ratings[eval_ratings["rating"] >= relevant_threshold]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )
    user_ids = [
        uid for uid in pos_by_user.keys() if uid in retriever._user_to_idx
    ][:max_users]

    rows: list[dict] = []
    labels: list[int] = []
    groups: list[int] = []

    for uid in user_ids:
        relevant = pos_by_user[uid]
        cands = retriever.retrieve(uid, k=n_candidates, exclude_seen=True)
        if not cands:
            continue

        group_labels = [1 if mid in relevant else 0 for mid, _ in cands]
        # Skip users with no positive hits in the candidate pool (zero gradient)
        if sum(group_labels) == 0:
            continue

        for (mid, score), label in zip(cands, group_labels):
            rows.append(
                {"user_id": int(uid), "movie_id": int(mid), "retrieval_score": float(score)}
            )
            labels.append(label)
        groups.append(len(cands))

    cand_df = pd.DataFrame(rows)
    feats = build_features(cand_df, train_ratings, movies)
    return feats, np.array(labels, dtype=np.int32), groups


def train_and_evaluate(
    data_dir: str = "data",
    artifacts_dir: str = "artifacts",
    n_factors: int = 64,
    n_candidates: int = 50,
    max_eval_users: int = 400,
    n_estimators: int = 100,
    learning_rate: float = 0.05,
    log_mlflow: bool = True,
) -> dict:
    """Run full two-stage training, evaluate Stage 1 vs Stage 1+2, and save artifacts."""
    dataset_dir = download_movielens(data_dir)
    ratings, movies = load_movielens(str(dataset_dir))

    # Chronological split: 70% train_base, 15% val (ranker train), 15% test (final eval)
    train_full, test = time_split(ratings, test_ratio=0.15)
    train_base, val = time_split(train_full, test_ratio=0.18)

    # 1. Fit Stage 1 retriever on train_base to train Stage 2 ranker cleanly
    val_retriever = CandidateRetriever().fit(train_base, n_factors=n_factors)
    X_val, y_val, group_val = _build_ranking_dataset(
        val_retriever,
        train_base,
        val,
        movies,
        n_candidates=n_candidates,
        max_users=max_eval_users,
    )
    ranker = MovieRanker(n_estimators=n_estimators, learning_rate=learning_rate).fit(
        X_val[FEATURE_COLUMNS], y_val, group=group_val
    )

    # 2. Refit Stage 1 on full train set for final evaluation and serving
    retriever = CandidateRetriever().fit(train_full, n_factors=n_factors)

    # 3. Evaluate Stage 1 vs Stage 1 + Stage 2 on held-out test split
    test_pos = (
        test[test["rating"] >= 4.0]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )
    eval_users = [
        uid for uid in test_pos.keys() if uid in retriever._user_to_idx
    ][:max_eval_users]

    recalls_50: list[float] = []
    stage1_ndcg_10: list[float] = []
    stage1_mrr_10: list[float] = []
    stage2_ndcg_10: list[float] = []
    stage2_mrr_10: list[float] = []

    test_rows: list[dict] = []
    for uid in eval_users:
        relevant = test_pos[uid]
        cands = retriever.retrieve(uid, k=n_candidates, exclude_seen=True)
        if not cands:
            continue

        stage1_ids = [mid for mid, _ in cands]
        recalls_50.append(recall_at_k(stage1_ids, relevant, k=n_candidates))
        stage1_ndcg_10.append(ndcg_at_k(stage1_ids, relevant, k=10))
        stage1_mrr_10.append(mrr_at_k(stage1_ids, relevant, k=10))

        for mid, sc in cands:
            test_rows.append(
                {"user_id": int(uid), "movie_id": int(mid), "retrieval_score": float(sc)}
            )

    if test_rows:
        all_test_cands = pd.DataFrame(test_rows)
        all_test_feats = build_features(all_test_cands, train_full, movies)
        all_test_feats["stage2_score"] = ranker.predict(all_test_feats[FEATURE_COLUMNS])

        for uid, group in all_test_feats.groupby("user_id", sort=False):
            reranked = group.sort_values("stage2_score", ascending=False)
            stage2_ids = [int(mid) for mid in reranked["movie_id"]]
            stage2_ndcg_10.append(ndcg_at_k(stage2_ids, test_pos[int(uid)], k=10))
            stage2_mrr_10.append(mrr_at_k(stage2_ids, test_pos[int(uid)], k=10))

    metrics = {
        "n_eval_users": len(stage1_ndcg_10),
        "stage1_recall_at_50": float(np.mean(recalls_50)) if recalls_50 else 0.0,
        "stage1_ndcg_at_10": float(np.mean(stage1_ndcg_10)) if stage1_ndcg_10 else 0.0,
        "stage1_mrr_at_10": float(np.mean(stage1_mrr_10)) if stage1_mrr_10 else 0.0,
        "stage2_ndcg_at_10": float(np.mean(stage2_ndcg_10)) if stage2_ndcg_10 else 0.0,
        "stage2_mrr_at_10": float(np.mean(stage2_mrr_10)) if stage2_mrr_10 else 0.0,
    }

    out = Path(artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    retriever_path = out / "retriever.pkl"
    ranker_path = out / "ranker.pkl"
    metrics_path = out / "metrics.json"
    with open(retriever_path, "wb") as f:
        pickle.dump(retriever, f)
    with open(ranker_path, "wb") as f:
        pickle.dump(ranker, f)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if log_mlflow:
        log_training_run(
            params={
                "n_factors": n_factors,
                "n_candidates": n_candidates,
                "max_eval_users": max_eval_users,
                "n_estimators": n_estimators,
                "learning_rate": learning_rate,
            },
            metrics=metrics,
            artifact_paths=[str(retriever_path), str(ranker_path), str(metrics_path)],
        )

    return metrics


if __name__ == "__main__":
    results = train_and_evaluate()
    print(json.dumps(results, indent=2))
