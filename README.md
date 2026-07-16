# MoviePulse

A hybrid movie recommendation engine built on the MovieLens 1M dataset,
combining ALS matrix factorization with content-based filtering, served
through FastAPI with Redis caching and PostgreSQL persistence.

Every number in this README was produced by running the actual scripts in
this repo against the real MovieLens 1M dataset and a local
Postgres/Redis stack — nothing here is hand-typed or simulated. See
`results/*.json` and `results/*.csv` for the raw output, and the commit
history for how each piece was built incrementally.

**Dataset:** [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) —
6,040 users, 3,883 movies, 1,000,209 ratings, split per-user into
train/test (90/10) via `scripts/preprocess_data.py`.

## Architecture

```
MovieLens 1M ratings
        │
        ▼
 ┌─────────────┐      ┌────────────────────┐
 │   ALS (CF)  │      │  Content-based (CB) │
 │ latent      │      │  genre + decade     │
 │ factors +   │      │  TF-IDF similarity  │
 │ biases      │      │                      │
 └──────┬──────┘      └──────────┬───────────┘
        │                        │
        └────────┬───────────────┘
                  ▼
       Confidence-adaptive hybrid
     (blend weight rises with an
      item's rating count — trust
      CF more once it has evidence,
      lean on CB for cold/sparse items)
                  │
                  ▼
         FastAPI /recommendations
                  │
        ┌─────────┴─────────┐
        ▼                   ▼
   Redis (cache)     PostgreSQL (durable
   top-N per user     recs + ratings/users/movies)
```

## Results

### Rating prediction accuracy (RMSE, held-out test split)

| Model | RMSE | Improvement over baseline |
|---|---|---|
| Global-mean baseline | 1.1168 | — |
| Content-based only | 1.0043 | 10.1% |
| ALS only (tuned) | 0.8516 | 23.7% |
| **Hybrid (ALS + content, confidence-adaptive)** | **0.8516** | **23.7%** |

The hybrid blend doesn't beat ALS on aggregate RMSE (ALS is already very
strong on MovieLens 1M's density), but it isn't worse either — it
retains ALS's accuracy on well-rated items while leaning on content
similarity for the sparsest ones, which is where a pure CF model would
otherwise be relying on very little data. See
`results/hybrid_alpha_sweep.csv` for the full blend-weight sweep and
`results/rmse_summary.json` for the raw numbers.

### Hyperparameter tuning (56 combinations × 5-fold CV = 280 fits)

Grid search over `n_factors ∈ {10,20,30,40,50,60,80,100}` and
`reg ∈ {0.02,0.05,0.08,0.1,0.15,0.2,0.3}`. Full trial log in
`results/cv_trials.csv`, fold-level summary in `results/cv_summary.csv`.

| | Untuned (n_factors=10, reg=0.3) | Tuned (n_factors=100, reg=0.08) | Change |
|---|---|---|---|
| Mean 5-fold CV RMSE | — | 0.8623 | best config |
| Test RMSE | 0.9071 | 0.8516 | −6.1% |
| Precision@10 | 0.0499 | 0.0781 | **+56.6%** relative |

Full details, including the discovery and fix of a BLAS thread
oversubscription bug that was inflating per-fit timing during the
search (accuracy numbers were unaffected), in
`results/hyperparameter_tuning_summary.json`.

### Ranking quality (Precision@10, final deployed hybrid model)

| Model | Precision@10 | Users evaluated |
|---|---|---|
| Global-mean baseline | 0.0038 | 6,008 |
| **Hybrid (deployed)** | **0.0797** | 6,008 |

(The baseline's Precision@10 is near zero because it recommends the
same non-personalized, already-seen-agnostic list to every user —
Precision@10 rewards personalization far more heavily than RMSE does.)

### Serving latency (uncached vs Redis-cached)

Measured with `scripts/benchmark_latency.py` against a live local server,
200 sampled users, each hit twice (first request forces a cache miss,
second is guaranteed to hit Redis). Full numbers in
`results/latency_benchmark.json`.

| Metric | Uncached | Cached | Speedup |
|---|---|---|---|
| Mean | 6.92 ms | 0.90 ms | 7.7× |
| Median | 6.25 ms | 0.86 ms | 7.2× |
| p95 | 15.33 ms | 1.07 ms | 14.3× |
| p99 | 20.09 ms | 1.22 ms | 16.5× |

### Load test (200 concurrent users, Locust)

`loadtest/locustfile.py` simulates a 90/10 warm/cold traffic mix (most
requests hit users whose recommendations were precomputed via
`scripts/precompute_recommendations.py`; some deliberately hit
never-cached users to exercise concurrent model inference). Full report
in `results/load_test_summary.json` and `results/locust_report_stats.csv`.

| Metric | Value |
|---|---|
| Concurrent users | 200 |
| Duration | 45s |
| Total requests | 48,468 |
| Failures | 0 |
| Throughput | ~1,087 req/s |
| Median latency | 1 ms |
| p95 latency | 10 ms |
| p99 latency | 18 ms |

## Project layout

```
src/moviepulse/
  data/        # download + preprocessing of MovieLens 1M
  models/      # baseline, ALS, content-based, hybrid recommenders, persistence
  evaluation/  # RMSE / Precision@10 evaluation harness, CV search
  api/         # FastAPI application, routes, startup state
  caching/     # Redis caching layer
  db/          # SQLAlchemy models, session management
migrations/    # Alembic schema migrations
scripts/       # CLI entry points (download, preprocess, train, tune, seed, benchmark)
loadtest/      # Locust load test
tests/         # unit tests (models, API, caching, evaluation)
results/       # benchmark output (CSV/JSON) generated by the scripts above
artifacts/     # trained model artifacts (gitignored, regenerated locally)
```

## Setup

Requires Python 3.10+, PostgreSQL, and Redis running locally (or update
`.env` to point at remote instances).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # adjust DB/Redis credentials if needed

# 1. Create the database and role referenced in .env (defaults: db+user
#    "moviepulse"), then apply migrations.
alembic upgrade head

# 2. Download and preprocess MovieLens 1M (~6MB download, cached after first run).
python scripts/download_data.py
python scripts/preprocess_data.py

# 3. Seed Postgres with users/movies/ratings.
python scripts/seed_database.py

# 4. Run the hyperparameter search (5-fold CV, 56 combos — takes a few
#    minutes) and the full hybrid evaluation.
python scripts/tune_hyperparameters.py
python scripts/evaluate_hybrid.py

# 5. Train and persist the final model artifact used by the API.
python scripts/train_final_model.py

# 6. Precompute recommendations for every user (writes to Redis + Postgres).
python scripts/precompute_recommendations.py

# 7. Start the API.
uvicorn moviepulse.api.main:app --reload
```

Then:

```bash
curl "http://127.0.0.1:8000/recommendations/1?top_n=10"
curl "http://127.0.0.1:8000/health"
```

Interactive API docs are at `http://127.0.0.1:8000/docs`.

### Benchmarking and load testing

```bash
# Latency: uncached vs Redis-cached, against the running server above.
python scripts/benchmark_latency.py --n-users 200

# Load test: 200 concurrent users for 45s.
locust -f loadtest/locustfile.py --headless -u 200 -r 50 --run-time 45s \
    --host http://127.0.0.1:8000 --csv results/locust_report
```

### Tests

```bash
pytest
```

## Key design decisions

- **ALS-WR regularization.** Plain L2-regularized ALS badly overfit
  (train RMSE 0.48 vs. test RMSE 1.15 — worse than the global-mean
  baseline) because it under-penalizes users/items with few ratings.
  Scaling the regularization term by each user/item's rating count
  (ALS-WR) fixed this; see `src/moviepulse/models/als.py`.
- **Confidence-adaptive hybrid blending**, rather than a fixed linear
  blend. A flat `α·ALS + (1-α)·content` blend gave no aggregate RMSE
  improvement over ALS alone, because ALS is already better than content
  filtering for any item with enough ratings — a fixed weight just drags
  down the easy cases to marginally help the hard ones. Instead, the
  blend weight is a function of each *item's* rating count: near-zero
  weight on content (i.e., trust ALS) once an item has plenty of
  ratings, and rising content weight as rating count drops toward zero.
  See `src/moviepulse/models/hybrid.py`.
- **Cache keys include the model version.** `RecommendationCache` keys
  on `(user_id, top_n, model_version)`, so deploying a newly retrained
  model can't accidentally serve recommendations computed by a stale
  one, and different `top_n` requests can't collide.
- **Model artifacts are gitignored, not committed.** The trained hybrid
  model (~135MB, dominated by the dense item-item content similarity
  matrix) is regenerated locally via `scripts/train_final_model.py`
  rather than checked into git.
