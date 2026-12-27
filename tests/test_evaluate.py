import math

from src.evaluate import ndcg_at_k, recall_at_k


def test_recall_at_k_known_values():
    recommended = [10, 20, 30, 40, 50]
    relevant = {20, 40, 60, 80}

    assert recall_at_k(recommended, relevant, k=1) == 0.0
    assert recall_at_k(recommended, relevant, k=2) == 0.25
    assert recall_at_k(recommended, relevant, k=4) == 0.5
    assert recall_at_k(recommended, relevant, k=5) == 0.5


def test_recall_at_k_edge_cases():
    assert recall_at_k([], {1, 2}, k=5) == 0.0
    assert recall_at_k([1, 2], set(), k=5) == 0.0
    assert recall_at_k([1, 2], {1}, k=0) == 0.0


def test_ndcg_at_k_perfect_and_partial_ranking():
    relevant = {1, 2}

    # Perfect ranking: both relevant items at ranks 1 and 2
    assert math.isclose(ndcg_at_k([1, 2, 3, 4], relevant, k=2), 1.0)
    assert math.isclose(ndcg_at_k([1, 2, 3, 4], relevant, k=4), 1.0)

    # Imperfect ranking: one hit at rank 2 (index 1)
    expected_dcg = 1.0 / math.log2(3)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert math.isclose(
        ndcg_at_k([3, 1, 4, 5], relevant, k=4),
        expected_dcg / expected_idcg,
        rel_tol=1e-6,
    )


def test_ndcg_at_k_edge_cases():
    assert ndcg_at_k([], {1, 2}, k=5) == 0.0
    assert ndcg_at_k([1, 2], set(), k=5) == 0.0
    assert ndcg_at_k([3, 4], {1, 2}, k=2) == 0.0
    assert ndcg_at_k([1, 2], {1}, k=0) == 0.0
