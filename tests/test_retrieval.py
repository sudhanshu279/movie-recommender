import pandas as pd

from src.retrieval import CandidateRetriever


def _sample_ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
            "movie_id": [10, 11, 12, 10, 11, 13, 12, 13, 14, 10, 14, 15],
            "rating": [5, 4, 5, 4, 5, 3, 5, 4, 5, 3, 4, 5],
            "timestamp": list(range(12)),
        }
    )


def test_retrieve_returns_top_k_unseen_movies():
    ratings = _sample_ratings()
    retriever = CandidateRetriever().fit(ratings, n_factors=2)

    results = retriever.retrieve(user_id=1, k=3, exclude_seen=True)

    assert len(results) == 3
    seen_by_user_1 = {10, 11, 12}
    returned_ids = [movie_id for movie_id, _ in results]
    assert seen_by_user_1.isdisjoint(returned_ids)
    assert len(set(returned_ids)) == len(returned_ids)
    # Scores should be sorted descending
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_retrieve_cold_start_user_falls_back_to_popular():
    ratings = _sample_ratings()
    retriever = CandidateRetriever().fit(ratings, n_factors=2)

    results = retriever.retrieve(user_id=9999, k=2, exclude_seen=True)

    assert len(results) == 2
    # Movie 10 has the most ratings (3) in _sample_ratings
    assert results[0][0] == 10


def test_retrieve_handles_k_larger_than_catalog():
    ratings = _sample_ratings()
    retriever = CandidateRetriever().fit(ratings, n_factors=2)

    results = retriever.retrieve(user_id=1, k=50, exclude_seen=True)

    # 6 total movies - 3 seen by user 1 = 3 remaining
    assert len(results) == 3
    assert all(isinstance(mid, int) and isinstance(score, float) for mid, score in results)


def test_retrieve_can_include_seen_items():
    ratings = _sample_ratings()
    retriever = CandidateRetriever().fit(ratings, n_factors=2)

    results = retriever.retrieve(user_id=1, k=6, exclude_seen=False)

    assert len(results) == 6


def test_retrieve_numpy_matches_faiss():
    ratings = _sample_ratings()
    faiss_ret = CandidateRetriever(use_faiss=True).fit(ratings, n_factors=2)
    numpy_ret = CandidateRetriever(use_faiss=False).fit(ratings, n_factors=2)

    assert numpy_ret._index is None
    f_res = faiss_ret.retrieve(user_id=1, k=3, exclude_seen=True)
    n_res = numpy_ret.retrieve(user_id=1, k=3, exclude_seen=True)

    assert [mid for mid, _ in f_res] == [mid for mid, _ in n_res]
    for (_, fs), (_, ns) in zip(f_res, n_res):
        assert abs(fs - ns) < 1e-5


def test_similar_movies_excludes_self_and_sorts_desc():
    ratings = _sample_ratings()
    retriever = CandidateRetriever(use_faiss=False).fit(ratings, n_factors=2)

    results = retriever.similar_movies(movie_id=10, k=3)

    assert len(results) == 3
    ids = [mid for mid, _ in results]
    assert 10 not in ids
    scores = [sc for _, sc in results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.01 <= sc <= 1.01 for sc in scores)


def test_similar_movies_unknown_movie_returns_empty():
    ratings = _sample_ratings()
    retriever = CandidateRetriever(use_faiss=False).fit(ratings, n_factors=2)

    assert retriever.similar_movies(movie_id=99999, k=5) == []


def test_find_movies_by_title_case_insensitive():
    from src.retrieval import find_movies_by_title

    movies = pd.DataFrame(
        {
            "movie_id": [1, 2, 3],
            "title": ["Toy Story (1995)", "Toy Story 2 (1999)", "The Matrix (1999)"],
            "genres": ["Animation|Comedy", "Animation|Comedy", "Action|Sci-Fi"],
        }
    )

    matches = find_movies_by_title("toy story", movies, limit=5)
    assert list(matches["movie_id"]) == [1, 2]
    assert find_movies_by_title("", movies).empty

