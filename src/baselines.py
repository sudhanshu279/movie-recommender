"""Baseline and sequential recommender models for fair benchmarking.

Implements:
- ``PopularityRecommender``: global popularity baseline (most-rated, then mean rating)
- ``ItemKNNRecommender``: sparse item-item cosine collaborative filtering
- ``GRU4RecRecommender``: PyTorch GRU session/sequence next-item recommender
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


class PopularityRecommender:
    """Non-personalized baseline recommending the most popular unseen movies."""

    def __init__(self) -> None:
        self._ranked_movies: list[tuple[int, float]] = []
        self._user_seen: dict[int, set[int]] = {}

    def fit(self, ratings: pd.DataFrame) -> "PopularityRecommender":
        if ratings.empty:
            raise ValueError("Cannot fit PopularityRecommender on empty ratings.")
        pop = (
            ratings.groupby("movie_id")["rating"]
            .agg(count="count", mean="mean")
            .sort_values(["count", "mean"], ascending=False)
        )
        max_count = float(pop["count"].max())
        self._ranked_movies = [
            (int(mid), float(row["count"] / max_count)) for mid, row in pop.iterrows()
        ]
        self._user_seen = (
            ratings.groupby("user_id")["movie_id"]
            .apply(lambda s: set(int(x) for x in s))
            .to_dict()
        )
        return self

    def recommend(
        self, user_id: int, k: int = 10, exclude_seen: bool = True
    ) -> list[tuple[int, float]]:
        seen = self._user_seen.get(int(user_id), set()) if exclude_seen else set()
        results: list[tuple[int, float]] = []
        for mid, score in self._ranked_movies:
            if mid in seen:
                continue
            results.append((mid, score))
            if len(results) == k:
                break
        return results


class ItemKNNRecommender:
    """Item-item cosine similarity collaborative filtering baseline."""

    def __init__(self) -> None:
        self._user_to_idx: dict[int, int] = {}
        self._idx_to_movie: np.ndarray = np.array([], dtype=np.int64)
        self._user_item_norm: csr_matrix | None = None
        self._item_norms_matrix: csr_matrix | None = None
        self._user_seen: dict[int, set[int]] = {}
        self._popular: list[tuple[int, float]] = []

    def fit(self, ratings: pd.DataFrame) -> "ItemKNNRecommender":
        if ratings.empty:
            raise ValueError("Cannot fit ItemKNNRecommender on empty ratings.")
        user_ids = np.sort(ratings["user_id"].unique())
        movie_ids = np.sort(ratings["movie_id"].unique())
        self._user_to_idx = {int(uid): idx for idx, uid in enumerate(user_ids)}
        movie_to_idx = {int(mid): idx for idx, mid in enumerate(movie_ids)}
        self._idx_to_movie = movie_ids.astype(np.int64)

        rows = ratings["user_id"].map(self._user_to_idx).to_numpy()
        cols = ratings["movie_id"].map(movie_to_idx).to_numpy()
        vals = ratings["rating"].to_numpy(dtype=np.float32)

        mat = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(movie_ids)))
        self._user_item_norm = mat
        # Column-normalized item vectors enable fast on-demand cosine similarity
        self._item_norms_matrix = normalize(mat.T, norm="l2", axis=1).tocsr()

        self._user_seen = (
            ratings.groupby("user_id")["movie_id"]
            .apply(lambda s: set(int(x) for x in s))
            .to_dict()
        )
        pop = (
            ratings.groupby("movie_id")["rating"]
            .agg(count="count", mean="mean")
            .sort_values(["count", "mean"], ascending=False)
        )
        max_count = float(pop["count"].max())
        self._popular = [
            (int(mid), float(row["count"] / max_count)) for mid, row in pop.iterrows()
        ]
        return self

    def recommend(
        self, user_id: int, k: int = 10, exclude_seen: bool = True
    ) -> list[tuple[int, float]]:
        if self._user_item_norm is None or self._item_norms_matrix is None:
            raise RuntimeError("ItemKNNRecommender must be fit before recommend().")
        user_id = int(user_id)
        if user_id not in self._user_to_idx:
            return self._popular[:k]

        uidx = self._user_to_idx[user_id]
        user_row = self._user_item_norm.getrow(uidx)
        # user_row: (1, n_items), _item_norms_matrix: (n_items, n_users)
        user_profile = user_row @ self._item_norms_matrix
        scores = np.asarray((user_profile @ self._item_norms_matrix.T).todense()).ravel()

        seen = self._user_seen.get(user_id, set()) if exclude_seen else set()
        n_fetch = min(len(scores), k + len(seen))
        top_indices = np.argsort(-scores)[:n_fetch]

        results: list[tuple[int, float]] = []
        for idx in top_indices:
            mid = int(self._idx_to_movie[idx])
            if mid in seen:
                continue
            results.append((mid, float(scores[idx])))
            if len(results) == k:
                break
        return results


class GRU4RecRecommender:
    """Sequential next-item recommender powered by a PyTorch GRU network."""

    def __init__(
        self,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        max_seq_len: int = 20,
        epochs: int = 3,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        max_train_samples: int = 40000,
        random_state: int = 42,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_train_samples = max_train_samples
        self.random_state = random_state

        self._movie_to_idx: dict[int, int] = {}
        self._idx_to_movie: np.ndarray = np.array([], dtype=np.int64)
        self._user_seqs: dict[int, list[int]] = {}
        self._user_seen: dict[int, set[int]] = {}
        self._popular: list[tuple[int, float]] = []
        self._model = None

    def fit(self, ratings: pd.DataFrame, positive_threshold: float = 4.0) -> "GRU4RecRecommender":
        import torch
        import torch.nn as nn

        if ratings.empty:
            raise ValueError("Cannot fit GRU4RecRecommender on empty ratings.")

        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        movie_ids = np.sort(ratings["movie_id"].unique())
        # Reserve index 0 for padding
        self._movie_to_idx = {int(mid): i + 1 for i, mid in enumerate(movie_ids)}
        self._idx_to_movie = movie_ids.astype(np.int64)
        vocab_size = len(movie_ids) + 1

        self._user_seen = (
            ratings.groupby("user_id")["movie_id"]
            .apply(lambda s: set(int(x) for x in s))
            .to_dict()
        )
        pop = (
            ratings.groupby("movie_id")["rating"]
            .agg(count="count", mean="mean")
            .sort_values(["count", "mean"], ascending=False)
        )
        max_count = float(pop["count"].max())
        self._popular = [
            (int(mid), float(row["count"] / max_count)) for mid, row in pop.iterrows()
        ]

        # Build chronological positive sequences per user
        pos = ratings[ratings["rating"] >= positive_threshold].sort_values("timestamp")
        if pos.empty:
            pos = ratings.sort_values("timestamp")

        inputs: list[list[int]] = []
        targets: list[int] = []
        self._user_seqs = {}
        for uid, group in pos.groupby("user_id"):
            seq = [self._movie_to_idx[int(mid)] for mid in group["movie_id"]]
            self._user_seqs[int(uid)] = seq[-self.max_seq_len :]
            for pos_idx in range(1, len(seq)):
                prefix = seq[max(0, pos_idx - self.max_seq_len) : pos_idx]
                padded = [0] * (self.max_seq_len - len(prefix)) + prefix
                inputs.append(padded)
                targets.append(seq[pos_idx])

        class _GRUNet(nn.Module):
            def __init__(self, n_items: int, emb_dim: int, hid_dim: int) -> None:
                super().__init__()
                self.emb = nn.Embedding(n_items, emb_dim, padding_idx=0)
                self.gru = nn.GRU(emb_dim, hid_dim, batch_first=True)
                self.out = nn.Linear(hid_dim, n_items)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                emb = self.emb(x)
                _, h = self.gru(emb)
                return self.out(h.squeeze(0))

        model = _GRUNet(vocab_size, self.embedding_dim, self.hidden_dim)
        if inputs:
            if len(inputs) > self.max_train_samples:
                chosen = rng.choice(len(inputs), size=self.max_train_samples, replace=False)
                X_arr = np.array([inputs[i] for i in chosen], dtype=np.int64)
                y_arr = np.array([targets[i] for i in chosen], dtype=np.int64)
            else:
                X_arr = np.array(inputs, dtype=np.int64)
                y_arr = np.array(targets, dtype=np.int64)

            X_t = torch.from_numpy(X_arr)
            y_t = torch.from_numpy(y_arr)
            optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
            criterion = nn.CrossEntropyLoss(ignore_index=0)

            model.train()
            n_samples = len(X_t)
            for _ in range(self.epochs):
                perm = torch.randperm(n_samples)
                for start in range(0, n_samples, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    optimizer.zero_grad()
                    logits = model(X_t[idx])
                    loss = criterion(logits, y_t[idx])
                    loss.backward()
                    optimizer.step()

        model.eval()
        self._model = model
        return self

    def recommend(
        self, user_id: int, k: int = 10, exclude_seen: bool = True
    ) -> list[tuple[int, float]]:
        import torch

        if self._model is None:
            raise RuntimeError("GRU4RecRecommender must be fit before recommend().")
        user_id = int(user_id)
        seq = self._user_seqs.get(user_id)
        if not seq:
            return self._popular[:k]

        padded = [0] * (self.max_seq_len - len(seq)) + seq[-self.max_seq_len :]
        x = torch.tensor([padded], dtype=torch.long)
        with torch.no_grad():
            logits = self._model(x)[0].numpy()

        # Ignore padding index 0
        scores = logits[1:]
        seen = self._user_seen.get(user_id, set()) if exclude_seen else set()
        n_fetch = min(len(scores), k + len(seen))
        top_indices = np.argsort(-scores)[:n_fetch]

        results: list[tuple[int, float]] = []
        for idx in top_indices:
            mid = int(self._idx_to_movie[idx])
            if mid in seen:
                continue
            results.append((mid, float(scores[idx])))
            if len(results) == k:
                break
        return results
