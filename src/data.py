"""Dataset downloading, loading, and leakage-free splitting utilities."""

from pathlib import Path
import urllib.request
import zipfile

import pandas as pd

MOVIELENS_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_movielens(data_dir: str = "data") -> Path:
    """Download and extract MovieLens 1M into ``data_dir/ml-1m`` if missing."""
    data_path = Path(data_dir)
    dataset_dir = data_path / "ml-1m"
    if (dataset_dir / "ratings.dat").exists() and (dataset_dir / "movies.dat").exists():
        return dataset_dir

    data_path.mkdir(parents=True, exist_ok=True)
    zip_path = data_path / "ml-1m.zip"
    urllib.request.urlretrieve(MOVIELENS_1M_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_path)

    zip_path.unlink(missing_ok=True)
    return dataset_dir


def load_movielens(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load MovieLens 1M ``ratings.dat`` and ``movies.dat`` into DataFrames.

    Parameters
    ----------
    data_dir:
        Directory containing ``ratings.dat`` and ``movies.dat``.
    """
    base = Path(data_dir)
    ratings = pd.read_csv(
        base / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1",
    )
    movies = pd.read_csv(
        base / "movies.dat",
        sep="::",
        engine="python",
        names=["movie_id", "title", "genres"],
        encoding="latin-1",
    )
    return ratings, movies


def time_split(
    ratings: pd.DataFrame, test_ratio: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ratings chronologically to prevent future-data leakage.

    All training interactions occur at or before the split point, and all test
    interactions occur at or after it.
    """
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio must be between 0 and 1, got {test_ratio}")

    sorted_ratings = ratings.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(sorted_ratings) * (1.0 - test_ratio))
    train = sorted_ratings.iloc[:split_idx].reset_index(drop=True)
    test = sorted_ratings.iloc[split_idx:].reset_index(drop=True)
    return train, test
