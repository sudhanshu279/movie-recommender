"""Stage 2 re-ranking using LightGBM LambdaRank."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS


class MovieRanker:
    """Gradient-boosted ranking model that re-orders Stage 1 candidates.

    Uses ``lambdarank`` objective, which directly optimizes ranking quality
    (NDCG) within each user's candidate list (defined by ``group``).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        random_state: int = 42,
    ) -> None:
        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=random_state,
            verbose=-1,
        )
        self._is_fit = False

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        group: list[int] | np.ndarray,
    ) -> "MovieRanker":
        """Train the ranker on grouped user candidate lists."""
        features = X[FEATURE_COLUMNS] if isinstance(X, pd.DataFrame) else X
        self.model.fit(features, y, group=group)
        self._is_fit = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict relevance scores for candidate rows."""
        if not self._is_fit:
            raise RuntimeError("MovieRanker must be fit before calling predict().")
        features = X[FEATURE_COLUMNS] if isinstance(X, pd.DataFrame) else X
        return np.asarray(self.model.predict(features), dtype=float)
