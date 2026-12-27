"""Compare Popularity, Item-KNN, SVD, SVD + LightGBM, and GRU4Rec on the same split."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from src.baselines import (
    GRU4RecRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
)
from src.data import download_movielens, load_movielens, time_split
from src.evaluate import mrr_at_k, ndcg_at_k, recall_at_k
from src.features import FEATURE_COLUMNS, build_features
from src.ranking import MovieRanker
from src.retrieval import CandidateRetriever
from src.train import _build_ranking_dataset


def _score_recommendations(
    recs_by_user: dict[int, list[int]],
    test_pos: dict[int, set[int]],
    k: int = 10,
) -> dict[str, float]:
    recalls, ndcgs, mrrs = [], [], []
    for uid, rec_ids in recs_by_user.items():
        relevant = test_pos[uid]
        recalls.append(recall_at_k(rec_ids, relevant, k=k))
        ndcgs.append(ndcg_at_k(rec_ids, relevant, k=k))
        mrrs.append(mrr_at_k(rec_ids, relevant, k=k))
    return {
        f"recall_at_{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg_at_{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"mrr_at_{k}": float(np.mean(mrrs)) if mrrs else 0.0,
    }


def run_benchmark(
    data_dir: str = "data",
    artifacts_dir: str = "artifacts",
    n_factors: int = 64,
    n_candidates: int = 50,
    max_eval_users: int = 300,
    k: int = 10,
    gru_epochs: int = 3,
    log_mlflow: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate all 5 models on the identical chronological train/test split."""
    dataset_dir = download_movielens(data_dir)
    ratings, movies = load_movielens(str(dataset_dir))

    train_full, test = time_split(ratings, test_ratio=0.15)
    train_base, val = time_split(train_full, test_ratio=0.18)

    test_pos = (
        test[test["rating"] >= 4.0]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )
    train_users = set(train_full["user_id"].unique())
    eval_users = [int(uid) for uid in test_pos.keys() if uid in train_users][
        :max_eval_users
    ]

    results: list[dict[str, Any]] = []

    def eval_simple(name: str, recommend_fn) -> None:
        recs: dict[int, list[int]] = {}
        latencies_ms: list[float] = []
        for uid in eval_users:
            t0 = time.perf_counter()
            items = recommend_fn(uid, k)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            recs[uid] = [int(mid) for mid, _ in items]
        scores = _score_recommendations(recs, test_pos, k=k)
        results.append(
            {
                "model": name,
                **scores,
                "avg_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
                "n_eval_users": len(eval_users),
            }
        )

    # 1. Popularity
    pop = PopularityRecommender().fit(train_full)
    eval_simple("popularity", lambda uid, kk: pop.recommend(uid, k=kk))

    # 2. Item-KNN
    knn = ItemKNNRecommender().fit(train_full)
    eval_simple("item_knn", lambda uid, kk: knn.recommend(uid, k=kk))

    # 3. SVD (existing CandidateRetriever)
    retriever = CandidateRetriever().fit(train_full, n_factors=n_factors)
    eval_simple("svd", lambda uid, kk: retriever.retrieve(uid, k=kk, exclude_seen=True))

    # 4. SVD + LightGBM (existing two-stage pipeline)
    val_retriever = CandidateRetriever().fit(train_base, n_factors=n_factors)
    X_val, y_val, group_val = _build_ranking_dataset(
        val_retriever,
        train_base,
        val,
        movies,
        n_candidates=n_candidates,
        max_users=max_eval_users,
    )
    ranker = MovieRanker(n_estimators=100, learning_rate=0.05).fit(
        X_val[FEATURE_COLUMNS], y_val, group=group_val
    )

    t0 = time.perf_counter()
    test_rows: list[dict] = []
    for uid in eval_users:
        for mid, sc in retriever.retrieve(uid, k=n_candidates, exclude_seen=True):
            test_rows.append(
                {"user_id": uid, "movie_id": int(mid), "retrieval_score": float(sc)}
            )
    lgbm_recs: dict[int, list[int]] = {}
    if test_rows:
        all_cands = pd.DataFrame(test_rows)
        all_feats = build_features(all_cands, train_full, movies)
        all_feats["stage2_score"] = ranker.predict(all_feats[FEATURE_COLUMNS])
        for uid, group in all_feats.groupby("user_id", sort=False):
            reranked = group.sort_values("stage2_score", ascending=False).head(k)
            lgbm_recs[int(uid)] = [int(mid) for mid in reranked["movie_id"]]
    lgbm_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    lgbm_scores = _score_recommendations(lgbm_recs, test_pos, k=k)
    results.append(
        {
            "model": "svd_lightgbm",
            **lgbm_scores,
            "avg_latency_ms": lgbm_elapsed_ms / max(len(eval_users), 1),
            "n_eval_users": len(eval_users),
        }
    )

    # 5. GRU4Rec (PyTorch sequential recommender)
    gru = GRU4RecRecommender(epochs=gru_epochs).fit(train_full)
    eval_simple("gru4rec", lambda uid, kk: gru.recommend(uid, k=kk))

    out = Path(artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if log_mlflow:
        from src.tracking import log_benchmark_run

        log_benchmark_run(
            results=results,
            params={
                "n_factors": n_factors,
                "n_candidates": n_candidates,
                "max_eval_users": max_eval_users,
                "k": k,
                "gru_epochs": gru_epochs,
            },
            artifact_paths=[str(out_path)],
        )

    return results


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
