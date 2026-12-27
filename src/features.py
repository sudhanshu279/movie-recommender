"""Stage 2 feature engineering for user-movie ranking."""

from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "retrieval_score",
    "user_avg_rating",
    "user_rating_count",
    "movie_avg_rating",
    "movie_rating_count",
    "release_year",
    "num_genres",
    "user_genre_affinity",
]


def _extract_year(titles: pd.Series) -> pd.Series:
    """Parse 4-digit release year from MovieLens titles like 'Toy Story (1995)'."""
    years = titles.astype(str).str.extract(r"\((\d{4})\)\s*$", expand=False)
    years = pd.to_numeric(years, errors="coerce")
    median_year = years.median()
    fallback = float(median_year) if pd.notna(median_year) else 1995.0
    return years.fillna(fallback).astype(float)


def build_features(
    candidates: pd.DataFrame, ratings: pd.DataFrame, movies: pd.DataFrame
) -> pd.DataFrame:
    """Build Stage 2 ranking features for ``(user_id, movie_id)`` candidates.

    All historical statistics (user averages, movie popularity, user genre
    affinity) are computed strictly from ``ratings`` (the training split) to
    avoid target leakage. Cold-start movies still receive ``release_year``,
    ``num_genres``, and ``user_genre_affinity``.
    """
    df = candidates[["user_id", "movie_id"]].copy()
    if "retrieval_score" in candidates.columns:
        df["retrieval_score"] = candidates["retrieval_score"].astype(float).to_numpy()
    else:
        df["retrieval_score"] = 0.0

    global_mean = float(ratings["rating"].mean()) if not ratings.empty else 3.0

    # User historical stats
    user_stats = (
        ratings.groupby("user_id")["rating"]
        .agg(user_avg_rating="mean", user_rating_count="count")
        .reset_index()
    )
    df = df.merge(user_stats, on="user_id", how="left")
    df["user_avg_rating"] = df["user_avg_rating"].fillna(global_mean)
    df["user_rating_count"] = df["user_rating_count"].fillna(0).astype(float)

    # Movie historical stats
    movie_stats = (
        ratings.groupby("movie_id")["rating"]
        .agg(movie_avg_rating="mean", movie_rating_count="count")
        .reset_index()
    )
    df = df.merge(movie_stats, on="movie_id", how="left")
    df["movie_avg_rating"] = df["movie_avg_rating"].fillna(global_mean)
    df["movie_rating_count"] = df["movie_rating_count"].fillna(0).astype(float)

    # Movie metadata features (available even for cold-start movies)
    movie_meta = movies[["movie_id", "title", "genres"]].copy()
    movie_meta["release_year"] = _extract_year(movie_meta["title"])
    movie_meta["genre_list"] = movie_meta["genres"].fillna("").str.split("|")
    movie_meta["num_genres"] = movie_meta["genre_list"].apply(
        lambda gs: len([g for g in gs if g and g != "(no genres listed)"])
    )
    df = df.merge(
        movie_meta[["movie_id", "release_year", "num_genres", "genre_list"]],
        on="movie_id",
        how="left",
    )
    median_year = float(movie_meta["release_year"].median()) if not movie_meta.empty else 1995.0
    df["release_year"] = df["release_year"].fillna(median_year)
    df["num_genres"] = df["num_genres"].fillna(0).astype(float)

    # User-genre affinity: average of user's past rating for each genre of the movie
    ratings_with_genres = ratings[["user_id", "movie_id", "rating"]].merge(
        movie_meta[["movie_id", "genre_list"]], on="movie_id", how="left"
    )
    exploded = ratings_with_genres.explode("genre_list").dropna(subset=["genre_list"])
    user_genre_mean = (
        exploded.groupby(["user_id", "genre_list"])["rating"].mean().to_dict()
    )

    affinities: list[float] = []
    for uid, genres, u_avg in zip(
        df["user_id"], df["genre_list"], df["user_avg_rating"]
    ):
        if not isinstance(genres, list) or not genres:
            affinities.append(float(u_avg))
            continue
        vals = [
            user_genre_mean[(uid, g)]
            for g in genres
            if (uid, g) in user_genre_mean
        ]
        affinities.append(float(sum(vals) / len(vals)) if vals else float(u_avg))

    df["user_genre_affinity"] = affinities
    return df[["user_id", "movie_id", *FEATURE_COLUMNS]]
