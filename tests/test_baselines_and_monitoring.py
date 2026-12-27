import math
import pandas as pd

from src.baselines import (
    GRU4RecRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
)
from src.evaluate import mrr_at_k
from src.monitoring import MonitoringTracker


def _sample_ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
            "movie_id": [10, 11, 12, 10, 11, 13, 12, 13, 14, 10, 14, 15],
            "rating": [5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 5],
            "timestamp": list(range(12)),
        }
    )


def test_mrr_at_k_known_values():
    assert math.isclose(mrr_at_k([10, 20, 30], {10}, k=3), 1.0)
    assert math.isclose(mrr_at_k([10, 20, 30], {20}, k=3), 0.5)
    assert math.isclose(mrr_at_k([10, 20, 30], {30}, k=2), 0.0)
    assert mrr_at_k([], {10}, k=5) == 0.0


def test_popularity_and_itemknn_recommend_unseen():
    ratings = _sample_ratings()

    pop = PopularityRecommender().fit(ratings)
    pop_ids = [mid for mid, _ in pop.recommend(user_id=1, k=2)]
    assert len(pop_ids) == 2
    assert {10, 11, 12}.isdisjoint(pop_ids)

    knn = ItemKNNRecommender().fit(ratings)
    knn_ids = [mid for mid, _ in knn.recommend(user_id=1, k=2)]
    assert len(knn_ids) == 2
    assert {10, 11, 12}.isdisjoint(knn_ids)


def test_gru4rec_recommends_unseen():
    import pytest

    pytest.importorskip("torch")
    ratings = _sample_ratings()
    gru = GRU4RecRecommender(embedding_dim=8, hidden_dim=16, epochs=1).fit(ratings)
    gru_ids = [mid for mid, _ in gru.recommend(user_id=1, k=2)]
    assert len(gru_ids) == 2
    assert {10, 11, 12}.isdisjoint(gru_ids)


def test_monitoring_separates_real_and_simulated_traffic():
    mon = MonitoringTracker(catalog_size=10)
    mon.record_request("/recommend/1", 200, 12.0, traffic_source="real")
    mon.record_recommendation([1, 2], cache_hit=False, traffic_source="real")
    mon.record_click(traffic_source="real")

    mon.record_request("/recommend/2", 200, 4.0, traffic_source="simulated")
    mon.record_recommendation([2, 3, 4], cache_hit=True, traffic_source="simulated")

    snap = mon.summary()
    assert snap["real"]["request_count"] == 1
    assert snap["real"]["ctr"] == 1.0
    assert snap["real"]["coverage"] == 0.2

    assert snap["simulated"]["request_count"] == 1
    assert snap["simulated"]["ctr"] == 0.0
    assert snap["simulated"]["coverage"] == 0.3
    assert snap["simulated"]["cache_hit_rate"] == 1.0

    assert snap["overall"]["request_count"] == 2
    assert snap["overall"]["unique_recommended_movies"] == 4
    assert snap["overall"]["coverage"] == 0.4
