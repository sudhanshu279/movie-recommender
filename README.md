# Two-Stage Movie Recommendation System

An end-to-end, production-style **two-stage recommender system** built on **MovieLens 1M** using **SVD + FAISS** for fast candidate retrieval and **LightGBM (`lambdarank`)** for re-ranking, served through **FastAPI** and an interactive **Streamlit** demo UI.

## Architecture

```text
User Request
     │
     ▼
Stage 1: Candidate Generation (src/retrieval.py)
  • TruncatedSVD (64-dim user/movie embeddings)
  • FAISS IndexFlatIP inner-product search (~0.8 ms/user)
  • Cold-start user fallback → popular movies
  • Output: Top 50 unseen candidate movies
     │
     ▼
Stage 2: Re-Ranking (src/features.py + src/ranking.py)
  • Features: retrieval_score, user/movie stats, release_year,
    num_genres, user_genre_affinity (cold-start movie safe)
  • LightGBM LGBMRanker (objective="lambdarank")
  • Output: Top 10 re-ranked movie recommendations
     │
     ▼
Serving (app/api.py + app/ui.py)
  • FastAPI: GET /recommend/{user_id}?k=10
  • Streamlit UI: Watch history vs. Stage 1 vs. Stage 2 side-by-side
```

## Benchmark Results (MovieLens 1M)

Evaluated chronologically (no future-data leakage) across **400 held-out test users**:

| Stage | Metric | Score |
| :--- | :--- | ---: |
| Stage 1 (SVD + FAISS) | `Recall@50` | **0.1851** |
| Stage 1 (SVD + FAISS) | `NDCG@10` | **0.2345** |
| Stage 1 + Stage 2 (LightGBM Ranker) | `NDCG@10` | **0.2443** (+4.2% lift) |

## Project Structure

```text
movie-recommender/
├── app/
│   ├── api.py          # FastAPI recommendation service
│   └── ui.py           # Streamlit interactive demo
├── src/
│   ├── data.py         # MovieLens 1M download, loader & time-based split
│   ├── retrieval.py    # Stage 1: TruncatedSVD + FAISS IndexFlatIP
│   ├── features.py     # Stage 2: Leak-free user/movie/genre features
│   ├── ranking.py      # Stage 2: LightGBM LambdaRank
│   ├── evaluate.py     # Recall@K & NDCG@K metrics
│   └── train.py        # End-to-end train, eval & artifact export
├── tests/              # pytest unit tests (18 tests)
├── artifacts/          # Saved models & metrics.json (gitignored)
├── data/               # MovieLens 1M dataset (gitignored)
└── requirements.txt
```

## Quickstart

```bash
# 1. Install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Run unit tests
.venv/bin/pytest -v

# 3. Download MovieLens 1M, train both stages, and export artifacts
.venv/bin/python -m src.train

# 4. Run the FastAPI server
.venv/bin/uvicorn app.api:app --reload

# 5. Launch the Streamlit demo UI
.venv/bin/streamlit run app/ui.py
```

## API Example

```bash
curl "http://localhost:8000/recommend/1?k=5"
```

Returns JSON with `user_id`, `cold_start`, and the top-K `recommendations` including `movie_id`, `title`, `genres`, `stage1_score`, and `stage2_score`.
