"""MLflow experiment tracking helper for reproducible training and benchmarks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def _mlflow_enabled() -> bool:
    flag = os.getenv("MLFLOW_ENABLED", "true").strip().lower()
    return flag not in {"0", "false", "no"}


def _resolve_tracking_uri() -> str:
    uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
    if uri.startswith("sqlite:///"):
        db_path = Path(uri.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    return uri


def log_training_run(
    params: dict[str, Any],
    metrics: dict[str, float],
    artifact_paths: list[str] | None = None,
    experiment_name: str = "movie-recommender",
    run_name: str = "svd_faiss_lgbm_train",
) -> str | None:
    """Log training parameters, metrics, and model artifacts to MLflow."""
    if not _mlflow_enabled():
        return None
    try:
        import mlflow
    except ImportError:
        return None

    mlflow.set_tracking_uri(_resolve_tracking_uri())
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(key, float(value))
        for path in artifact_paths or []:
            if Path(path).exists():
                mlflow.log_artifact(path)
        return run.info.run_id


def log_benchmark_run(
    results: list[dict[str, Any]],
    params: dict[str, Any],
    artifact_paths: list[str] | None = None,
    experiment_name: str = "movie-recommender-benchmark",
) -> list[str]:
    """Log each model from the 5-model benchmark as its own MLflow run."""
    if not _mlflow_enabled():
        return []
    try:
        import mlflow
    except ImportError:
        return []

    mlflow.set_tracking_uri(_resolve_tracking_uri())
    mlflow.set_experiment(experiment_name)

    run_ids: list[str] = []
    for row in results:
        model_name = str(row["model"])
        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_params({**params, "model": model_name})
            for key, value in row.items():
                if key != "model" and isinstance(value, (int, float)):
                    mlflow.log_metric(key, float(value))
            for path in artifact_paths or []:
                if Path(path).exists():
                    mlflow.log_artifact(path)
            run_ids.append(run.info.run_id)
    return run_ids
