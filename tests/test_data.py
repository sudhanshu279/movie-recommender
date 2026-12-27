import pandas as pd
import pytest

from src.data import load_movielens, time_split


def test_time_split_no_timestamp_leakage():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "movie_id": [10, 11, 12, 13, 10, 14, 15, 16],
            "rating": [5, 4, 3, 5, 4, 2, 5, 3],
            "timestamp": [100, 200, 300, 400, 150, 250, 350, 450],
        }
    )

    train, test = time_split(ratings, test_ratio=0.25)

    assert len(train) + len(test) == len(ratings)
    assert len(train) == 6
    assert len(test) == 2
    assert train["timestamp"].max() <= test["timestamp"].min()


def test_time_split_invalid_ratio():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 2],
            "movie_id": [10, 11],
            "rating": [5, 4],
            "timestamp": [100, 200],
        }
    )

    with pytest.raises(ValueError, match="test_ratio"):
        time_split(ratings, test_ratio=0.0)


def test_load_movielens_parses_dat_files(tmp_path):
    ratings_file = tmp_path / "ratings.dat"
    ratings_file.write_text(
        "1::1193::5::978300760\n1::661::3::978302109\n2::1193::4::978298413\n",
        encoding="latin-1",
    )
    movies_file = tmp_path / "movies.dat"
    movies_file.write_text(
        "1193::One Flew Over the Cuckoo's Nest (1975)::Drama\n"
        "661::James and the Giant Peach (1996)::Animation|Children's|Musical\n",
        encoding="latin-1",
    )

    ratings, movies = load_movielens(str(tmp_path))

    assert list(ratings.columns) == ["user_id", "movie_id", "rating", "timestamp"]
    assert len(ratings) == 3
    assert list(movies.columns) == ["movie_id", "title", "genres"]
    assert len(movies) == 2
    assert movies.loc[movies["movie_id"] == 661, "title"].iloc[0] == (
        "James and the Giant Peach (1996)"
    )
