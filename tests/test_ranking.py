import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS, build_features
from src.ranking import MovieRanker


def _sample_data():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 2],
            "movie_id": [10, 11, 12, 10, 12, 13],
            "rating": [5, 4, 2, 4, 5, 3],
            "timestamp": [1, 2, 3, 4, 5, 6],
        }
    )
    movies = pd.DataFrame(
        {
            "movie_id": [10, 11, 12, 13, 99],
            "title": [
                "Alpha (1995)",
                "Beta (1998)",
                "Gamma (2000)",
                "Delta (1992)",
                "Cold Start Movie (2001)",
            ],
            "genres": [
                "Action|Sci-Fi",
                "Action",
                "Drama",
                "Comedy|Drama",
                "Sci-Fi|Thriller",
            ],
        }
    )
    return ratings, movies


def test_build_features_expected_columns_and_no_nulls():
    ratings, movies = _sample_data()
    candidates = pd.DataFrame(
        {
            "user_id": [1, 1, 999],
            "movie_id": [13, 99, 10],
            "retrieval_score": [2.5, 1.2, 0.8],
        }
    )

    feats = build_features(candidates, ratings, movies)

    assert len(feats) == 3
    for col in FEATURE_COLUMNS:
        assert col in feats.columns
    assert not feats[FEATURE_COLUMNS].isna().any().any()


def test_build_features_handles_cold_start_movie():
    ratings, movies = _sample_data()
    candidates = pd.DataFrame(
        {
            "user_id": [1],
            "movie_id": [99],  # 0 training interactions
            "retrieval_score": [0.5],
        }
    )

    feats = build_features(candidates, ratings, movies)

    assert feats.loc[0, "movie_rating_count"] == 0
    assert feats.loc[0, "release_year"] == 2001
    assert feats.loc[0, "num_genres"] == 2
    # User 1 gave Action|Sci-Fi movie 10 a rating of 5 -> affinity should be high
    assert feats.loc[0, "user_genre_affinity"] > 4.0


def test_movie_ranker_fit_and_predict_shape():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        rng.normal(size=(12, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    # 2 users (groups), 6 candidate movies each
    y = np.array([2, 1, 0, 0, 1, 2, 1, 2, 0, 0, 1, 0])
    group = [6, 6]

    ranker = MovieRanker(n_estimators=10).fit(X, y, group)
    preds = ranker.predict(X)

    assert preds.shape == (12,)
    assert np.isfinite(preds).all()
