"""Offline evaluation metrics for two-stage recommendation systems."""

from __future__ import annotations

import math


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of relevant items that appear in the top-``k`` recommendations."""
    if k <= 0 or not recommended or not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at rank ``k`` (binary relevance).

    Rewards putting relevant items near the top of the list (rank 1 > rank 10)
    using logarithmic discounting: ``1 / log2(rank + 1)``.
    """
    if k <= 0 or not recommended or not relevant:
        return 0.0

    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def mrr_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Mean Reciprocal Rank at ``k`` (1 / rank of the first relevant item)."""
    if k <= 0 or not recommended or not relevant:
        return 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0

