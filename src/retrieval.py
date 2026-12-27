"""Stage 1 candidate generation using Matrix Factorization (SVD) and FAISS."""

from __future__ import annotations

import os
import platform

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


class CandidateRetriever:
    """Fast top-K movie retriever backed by TruncatedSVD embeddings.

    How it works:
    1. Build a sparse (users x movies) rating matrix.
    2. Factorize it with SVD so every user and movie gets a dense vector
       (embedding) of size ``n_factors``.
    3. Score movies via inner product (FAISS ``IndexFlatIP`` when enabled,
       or exact NumPy dot product as a zero-OpenMP-conflict fallback on macOS).
    4. Fall back to the most popular movies for cold-start users who were
       not seen during training.
    """

    def __init__(self, random_state: int = 42, use_faiss: bool | None = None) -> None:
        self.random_state = random_state
        if use_faiss is None:
            env_flag = os.getenv("USE_FAISS")
            if env_flag is not None:
                self.use_faiss = env_flag.lower() in {"1", "true", "yes"}
            else:
                # Default off on macOS to avoid faiss/lightgbm libomp segfaults
                self.use_faiss = platform.system() != "Darwin"
        else:
            self.use_faiss = use_faiss
        self._user_to_idx: dict[int, int] = {}
        self._idx_to_movie: np.ndarray = np.array([], dtype=np.int64)
        self._user_factors: np.ndarray | None = None
        self._item_factors: np.ndarray | None = None
        self._index = None
        self._user_seen: dict[int, set[int]] = {}
        self._popular_movies: list[tuple[int, float]] = []

    def fit(self, ratings: pd.DataFrame, n_factors: int = 64) -> "CandidateRetriever":
        """Fit SVD embeddings and build the search index from training ratings."""
        if ratings.empty:
            raise ValueError("Cannot fit CandidateRetriever on empty ratings.")

        user_ids = np.sort(ratings["user_id"].unique())
        movie_ids = np.sort(ratings["movie_id"].unique())

        self._user_to_idx = {int(uid): idx for idx, uid in enumerate(user_ids)}
        movie_to_idx = {int(mid): idx for idx, mid in enumerate(movie_ids)}
        self._idx_to_movie = movie_ids.astype(np.int64)

        rows = ratings["user_id"].map(self._user_to_idx).to_numpy()
        cols = ratings["movie_id"].map(movie_to_idx).to_numpy()
        values = ratings["rating"].to_numpy(dtype=np.float32)

        matrix = csr_matrix(
            (values, (rows, cols)), shape=(len(user_ids), len(movie_ids))
        )

        # Record movies each user has already interacted with
        self._user_seen = (
            ratings.groupby("user_id")["movie_id"]
            .apply(lambda s: set(int(x) for x in s))
            .to_dict()
        )

        # Popularity fallback for cold-start users (sorted by rating count, then mean)
        pop_stats = (
            ratings.groupby("movie_id")["rating"]
            .agg(count="count", mean="mean")
            .sort_values(["count", "mean"], ascending=False)
        )
        max_count = float(pop_stats["count"].max())
        self._popular_movies = [
            (int(mid), float(row["count"] / max_count))
            for mid, row in pop_stats.iterrows()
        ]

        # Clamp n_factors for small matrices (e.g., unit tests)
        effective_factors = max(1, min(n_factors, min(matrix.shape) - 1))
        svd = TruncatedSVD(
            n_components=effective_factors, random_state=self.random_state
        )
        # U * Sigma represents users in latent space; V^T.T represents movies
        user_vecs = svd.fit_transform(matrix).astype(np.float32)
        item_vecs = svd.components_.T.astype(np.float32)

        self._user_factors = np.ascontiguousarray(user_vecs)
        self._item_factors = np.ascontiguousarray(item_vecs)

        self._index = None
        if self.use_faiss:
            try:
                import faiss  # Lazy import avoids macOS OpenMP conflict with LightGBM

                index = faiss.IndexFlatIP(effective_factors)
                index.add(self._item_factors)
                self._index = index
            except ImportError:
                self._index = None
        return self

    def retrieve(
        self, user_id: int, k: int = 50, exclude_seen: bool = True
    ) -> list[tuple[int, float]]:
        """Retrieve up to ``k`` candidate ``(movie_id, score)`` pairs for a user."""
        if self._item_factors is None or self._user_factors is None:
            raise RuntimeError("CandidateRetriever must be fit before calling retrieve().")
        if k <= 0:
            return []

        user_id = int(user_id)
        if user_id not in self._user_to_idx:
            return self._popular_movies[:k]

        user_idx = self._user_to_idx[user_id]
        query = np.ascontiguousarray(self._user_factors[user_idx : user_idx + 1])
        seen = self._user_seen.get(user_id, set()) if exclude_seen else set()

        n_items = len(self._idx_to_movie)
        n_fetch = min(n_items, k + len(seen))

        if self._index is not None:
            scores, indices = self._index.search(query, n_fetch)
            top_scores, top_indices = scores[0], indices[0]
        else:
            all_scores = self._item_factors @ query[0]
            top_indices = np.argsort(-all_scores)[:n_fetch]
            top_scores = all_scores[top_indices]

        results: list[tuple[int, float]] = []
        for idx, score in zip(top_indices, top_scores):
            if idx < 0:
                continue
            movie_id = int(self._idx_to_movie[idx])
            if movie_id in seen:
                continue
            results.append((movie_id, float(score)))
            if len(results) == k:
                break
        return results

    def similar_movies(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        """Return up to ``k`` movies most similar to ``movie_id`` by cosine similarity.

        Uses the learned SVD item embeddings (pure NumPy, so it is fast and
        safe on macOS without triggering FAISS/OpenMP conflicts).
        """
        if self._item_factors is None:
            raise RuntimeError(
                "CandidateRetriever must be fit before calling similar_movies()."
            )
        if k <= 0:
            return []

        movie_id = int(movie_id)
        matches = np.where(self._idx_to_movie == movie_id)[0]
        if len(matches) == 0:
            return []
        target_idx = int(matches[0])

        item_vecs = self._item_factors
        norms = np.linalg.norm(item_vecs, axis=1)
        target_norm = norms[target_idx]
        if target_norm == 0.0:
            return []

        safe_norms = np.where(norms == 0.0, 1.0, norms)
        sims = (item_vecs @ item_vecs[target_idx]) / (safe_norms * target_norm)
        sims[target_idx] = -np.inf  # Never recommend the movie itself

        top_k = min(k, len(self._idx_to_movie) - 1)
        if top_k <= 0:
            return []

        top_indices = np.argsort(-sims)[:top_k]
        return [
            (int(self._idx_to_movie[idx]), float(sims[idx]))
            for idx in top_indices
            if np.isfinite(sims[idx])
        ]


def find_movies_by_title(
    query: str, movies: pd.DataFrame, limit: int = 10
) -> pd.DataFrame:
    """Case-insensitive substring search over MovieLens titles."""
    cleaned = query.strip()
    if not cleaned or movies.empty:
        return movies.iloc[0:0]
    mask = movies["title"].astype(str).str.contains(cleaned, case=False, regex=False)
    return movies.loc[mask].head(limit).reset_index(drop=True)

