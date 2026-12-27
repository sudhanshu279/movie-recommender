# Two-Stage Movie Recommendation System

An end-to-end, production-style **two-stage recommender system** built on **MovieLens 1M** using **SVD + FAISS** for fast candidate retrieval and **LightGBM (`lambdarank`)** for re-ranking—extended with **real-time session recommendations, PostgreSQL + Alembic migrations, Redis caching, 5-model benchmarking, MLflow tracking, monitoring, Docker Compose, AWS EC2 deployment, and GitHub Actions CI/CD**.

## Architecture

```text
Streamlit UI (app/ui.py)
   │  • Find Similar Movies (live autocomplete)
   │  • Real-Time Session Recommendations (click / search / like / watch)
   │  • Personalized Two-Stage View (Stage 1 vs. Stage 2)
   │  • 5-Model Comparison & Live Monitoring
   ▼
FastAPI Service (app/api.py)
   ├── Redis Cache (src/cache.py)      ── active sessions & recs + invalidation on events
   ├── PostgreSQL (src/db.py + alembic/)── movies, sessions, user_events, rec & API logs
   ├── Monitoring (src/monitoring.py)  ── latency, RPS, coverage, CTR (real vs. simulated)
   └── ML Core (preserved)
         ├── Stage 1: TruncatedSVD + FAISS (src/retrieval.py)
         ├── Stage 2: Feature engineering + LightGBM Ranker (src/features.py, src/ranking.py)
         └── Real-Time Session Blending (src/session.py)
```

## 5-Model Benchmark (MovieLens 1M, Chronological Split)

Evaluated identically across **300 held-out test users** (`python -m src.benchmark`, tracked in MLflow):

| Model | `Recall@10` | `NDCG@10` | `MRR@10` | Avg Latency |
| :--- | ---: | ---: | ---: | ---: |
| `popularity` | 0.0470 | 0.2329 | 0.3806 | 0.01 ms |
| `item_knn` | 0.0603 | **0.2588** | 0.4072 | 7.63 ms |
| `svd` (Stage 1) | **0.0636** | 0.2319 | **0.4162** | **0.11 ms** |
| `svd_lightgbm` (Stage 1 + 2) | 0.0634 | 0.2339 | 0.3936 | 5.45 ms |
| `gru4rec` (PyTorch GRU) | 0.0497 | 0.2194 | 0.3598 | 0.51 ms |

## Key Components

1. **Real-Time Session Recommendations (`src/session.py`)** — tracks `click`, `search`, `like`, and `watch` (with `watch_duration_sec`), computes a recency-weighted SVD preference vector, excludes already-interacted movies, and blends with LightGBM re-ranking.
2. **PostgreSQL & Alembic (`src/db.py`, `alembic/`)** — persists `movies`, `sessions`, `user_events`, `recommendation_logs`, and `api_request_logs` with versioned migrations.
3. **Redis Caching (`src/cache.py`)** — caches active session state and recommendation lists; invalidates `session:{id}:*` automatically when new session events arrive.
4. **Model Comparison (`src/baselines.py`, `src/benchmark.py`)** — compares Popularity, Item-KNN, SVD, SVD + LightGBM, and PyTorch GRU4Rec on `Recall@10`, `NDCG@10`, `MRR@10`, and latency.
5. **MLflow (`src/tracking.py`)** — tracks parameters, metrics, and model artifacts to `sqlite:///mlruns/mlflow.db` (configurable via `MLFLOW_TRACKING_URI`).
6. **Monitoring (`src/monitoring.py`)** — tracks latency (avg/p50/p95), request counts, recommendation coverage, cache hit rate, and CTR—strictly separating `real` and `simulated` traffic via `X-Traffic-Source`.
7. **Docker & AWS EC2 (`docker-compose.yml`, `deploy/ec2/`)** — runs PostgreSQL, Redis, FastAPI, and Streamlit on one start/stop EC2 instance for interviews.
8. **CI/CD (`.github/workflows/ci-cd.yml`)** — runs `pytest` and builds Docker images on every push; EC2 deployment is gated behind a manually approved `production` GitHub Environment.

## Quickstart (Local)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest -v
python -m src.train
python -m src.benchmark

# View MLflow experiments
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

# Run API and UI
uvicorn app.api:app --reload
streamlit run app/ui.py
```

## Quickstart (Docker Compose)

```bash
cp .env.example .env
docker compose up -d --build
```

- Streamlit UI: `http://localhost:8501`
- FastAPI Docs: `http://localhost:8000/docs`
- Monitoring Summary: `http://localhost:8000/metrics/summary`

See [deploy/ec2/README.md](deploy/ec2/README.md) for the single-instance AWS EC2 start/stop interview deployment guide.
