# MoviePulse

A movie recommendation engine on MovieLens 1M: **Spark MLlib ALS** trained over
**Apache Iceberg** tables, sourced from **MongoDB**, batch-scored nightly into **Redis**,
and served by **FastAPI**.

Every number below was produced by running the scripts in this repo against the real
dataset and a local MongoDB/Redis stack. Raw output is in [`results/`](results/). Where a
measurement contradicts something the project used to claim, the measurement is what is
printed — see [Claim vs measured](#claim-vs-measured).

**Dataset:** [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) — 1,000,209
ratings, 6,040 users, 3,706 rated movies out of a 3,883-title catalog. Split 79.8/20.2
train/test, stratified within each user by time.

## Architecture

```
MongoDB (raw)                  PySpark ETL                Iceberg (curated)
 ├─ movies  {_id, title,   ──────────────────────►         ├─ ratings_train
 │           genres: [...],                                ├─ ratings_test
 │           embedding: [...]}                             └─ movies
 └─ ratings {userId, movieId,
             rating, timestamp}                                    │
                                                                   ▼
                                                       Spark MLlib ALS (ALS-WR)
                                                                   │
                                            nightly: recommendForAllUsers(n)
                                                                   │
        embeddings ──► $vectorSearch (HNSW/cosine)                 │
                            │                                      │
                     cold-start blend ─────────────────────────────┤
                                                                   ▼
                                    Redis   rec:{user}:{top_n}:{model_version}
                                                                   │
                                                                   ▼
                                        FastAPI  GET /recommendations/{user_id}
```

| Layer | Technology |
|---|---|
| Raw store | MongoDB 8.3 (documents, nested genre arrays, embedding vectors) |
| Vector search | MongoDB `$vectorSearch` (HNSW, cosine) via self-managed `mongot` |
| Curated store | Apache Iceberg 1.11 (local `warehouse/`; S3-switchable by config) |
| ETL | PySpark 4.0 + `mongo-spark-connector` |
| Model | `pyspark.ml.recommendation.ALS` |
| Tuning | Spark `CrossValidator`, 56-config grid, 5-fold |
| Batch scoring | Spark `recommendForAllUsers` → Redis |
| Serving | FastAPI + Redis |

Nothing here is a hybrid of two rating models. ALS is collaborative filtering; the vector
half exists for cold-start items only, and — see below — it is **plumbing, not a result**
in this checkout.

## Results

### The regularization finding

Plain L2 ALS memorizes the training set and generalizes worse than predicting the global
average. Scaling the penalty by each user's and item's rating count (ALS-WR, Zhou et al.
2008) closes most of the gap.

| Model | Train RMSE | Test RMSE | Gap |
|---|---|---|---|
| Global-mean baseline | 1.1103 | 1.1464 | 0.0361 |
| Plain L2 ALS | **0.4736** | **1.2121** | **0.7385** |
| ALS-WR | 0.7785 | 0.8771 | 0.0986 |

The plain-L2 model is genuinely worse on test than the global mean (1.2121 vs 1.1464).
Reproduce with `python scripts/overfitting_narrative.py` → [`results/overfitting_narrative.json`](results/overfitting_narrative.json).

This comparison uses the NumPy ALS in [`src/moviepulse/models/als.py`](src/moviepulse/models/als.py),
not Spark. That is deliberate and not laziness: **Spark MLlib's ALS always applies the
count-scaled penalty and offers no flag to disable it**, so the plain-L2 arm cannot be
expressed in MLlib at all. That implementation is retained purely so this claim stays
reproducible; production training is Spark.

### Spark MLlib ALS

`jobs/train_als.py`, rank=80, regParam=0.08, maxIter=15, `coldStartStrategy="drop"` — the
configuration the cross-validated search below selected:

| Variant | Train RMSE | Test RMSE |
|---|---|---|
| MLlib ALS | 0.7055 | **0.8723** |
| MLlib ALS on bias residuals | 0.7087 | 0.8872 |

The second variant re-adds the `mu + b_u + b_i` bias structure MLlib lacks, on the
expectation that dropping it would cost accuracy. It didn't — plain factorization is
better here, so that is what gets served. Both are kept in
[`results/als_training.json`](results/als_training.json) rather than only the winner.

`coldStartStrategy="drop"` is not optional: without it a single test row whose user or
item was unseen in training yields NaN, and one NaN makes the aggregate RMSE NaN.

### Hyperparameter search

`jobs/tune_als.py` builds a `ParamGridBuilder` over 8 ranks × 7 `regParam` values and runs
Spark's `CrossValidator` at `numFolds=5`. The job prints the arithmetic it is about to
perform rather than trusting the claim:

```
Grid: 8 ranks x 7 regParams = 56 configurations
CrossValidator: 56 x 5 folds = 280 model fits
```

56 configurations × 5 folds = **280 model fits**, 22.5 min of cross-validation plus 13.3 min
scoring every configuration on the held-out test split. Full table:
[`results/cv_results.csv`](results/cv_results.csv).

Selected by CV RMSE: **rank=80, regParam=0.08** (CV RMSE 0.8658, test RMSE 0.8767 at the
search's `maxIter=10`; 0.8723 when retrained at `maxIter=15`).

`regParam=0.08` won at *every* rank — the penalty mattered, the capacity barely did:

| rank (at regParam=0.08) | Test RMSE | Precision@10 |
|---|---|---|
| 10 | 0.8785 | 0.0202 |
| 20 | 0.8778 | 0.0331 |
| 30 | 0.8773 | 0.0389 |
| 40 | 0.8779 | 0.0424 |
| 50 | 0.8781 | 0.0450 |
| 60 | 0.8774 | 0.0466 |
| **80** | **0.8767** | **0.0492** |
| 100 | 0.8778 | 0.0489 |

**This is the interesting result in the whole search.** Test RMSE spans 0.0018 across the
entire rank range — 0.2%, indistinguishable from noise. Precision@10 spans 0.0202 → 0.0492,
a 2.4× difference, and moves monotonically. Selecting on RMSE alone would have accepted
rank=10 as equivalent and shipped a model with less than half the ranking quality. The two
metrics are not measuring the same thing, and RMSE is the one that barely responds.

### Ranking quality, and a caveat about it

Precision@10 counts held-out items the user rated ≥4, excluding anything they rated in
training. Measured two independent ways — Spark's `RankingEvaluator` and a NumPy
reimplementation — which agree to within tie-breaking (0.04923 vs 0.04961 on the same model,
a 0.0004 gap). Verify with `python scripts/verify_precision_at_k.py`.

A **popularity baseline** (recommend the most-rated films to everyone) scores **0.0784**.
Raw ALS does not beat it. This is worth stating plainly rather than burying: explicit-
feedback ALS optimizes squared error on observed ratings, and an obscure item with two
5-star ratings can outrank a broadly loved one. Under heavy regularization the model
collapses toward a near-identical list for every user, which is why the weakest grid
configuration scores ≈0.0002 — effectively zero.

### Serving latency and throughput

**Cache hit vs miss** (`scripts/benchmark_latency.py --n-users 200`, round-trip including
HTTP and serialization). A miss is forced by deleting the user's key, so it exercises the
in-process ALS scoring path:

| Metric | Cache miss | Cache hit | Speedup |
|---|---|---|---|
| mean | 0.94 ms | 0.70 ms | 1.3× |
| median | 0.90 ms | 0.69 ms | 1.3× |
| p95 | 1.22 ms | 0.89 ms | 1.4× |
| p99 | 1.51 ms | 1.01 ms | 1.5× |

**The cache barely matters now, and that is a real result.** The earlier PostgreSQL/NumPy
build measured a 14× speedup (15.3 ms → 1.1 ms) because a miss meant touching a dense
3883×3883 item-item similarity matrix. Serving plain ALS factors, a miss is a rank-80
dot product over 3,667 items — under a millisecond on its own. Redis still earns its place
by bounding the tail and keeping the model off the request path, but the dramatic
before/after number was an artifact of an expensive miss path, and it did not survive
replacing that path.

**Sustained throughput** (`scripts/benchmark_throughput.py`). Closed-loop with no think
time, so in-flight requests equal the worker count exactly, and every row is checked
against Little's law (`concurrency = throughput × mean latency`) before being reported:

| Concurrency | req/s | mean | p95 | p99 | Implied L | Consistent |
|---|---|---|---|---|---|---|
| 1 | 1,287 | 0.78 ms | 1.00 ms | 1.66 ms | 1.00 | ✓ |
| 2 | 1,867 | 1.07 ms | 1.45 ms | 2.66 ms | 2.00 | ✓ |
| 4 | 2,703 | 1.48 ms | 2.12 ms | 2.81 ms | 4.00 | ✓ |
| **8** | **3,144** | 2.54 ms | 4.08 ms | 7.05 ms | 8.00 | ✓ |
| 16 | 3,055 | 5.24 ms | 9.38 ms | 15.26 ms | 15.99 | ✓ |

Peak sustained **3,144 req/s at concurrency 8**; throughput stops rising after that while
latency keeps climbing, which is where the service saturates. Any throughput figure quoted
from this table has to carry the concurrency and latency it was measured at — those three
numbers are one measurement, not three.

Cross-checked with a second, unrelated tool. `loadtest/locustfile.py` at `-u 8` (its
`wait_time` is zero, so Locust's "users" really are in-flight requests) measured **96,376
requests, 0 failures, 3,322 req/s, p95 3 ms, p99 5 ms** — within 5% of the number above.
Raw output: [`results/locust_stats.csv`](results/locust_stats.csv).

> Locust's `-u` is the reason the old "200 concurrent users" figure was wrong. With think
> time enabled, 200 users is nowhere near 200 concurrent requests, and quoting it beside a
> 1 ms p95 describes a system that cannot exist. This service saturates at concurrency 8.

## Cold start and vector search

An item is **cold** below `COLD_START_MIN_RATINGS` (default 20) training ratings — ALS is
fitting rank-80 parameters from very little evidence. The content weight ramps linearly
rather than switching hard:

```
w_content(n) = 1 - min(1, n / threshold)
```

so items with 19 and 20 ratings aren't scored by entirely different models. Rule and
threshold live in [`src/moviepulse/models/cold_start.py`](src/moviepulse/models/cold_start.py);
`scripts/measure_cold_start.py` re-derives the threshold from test RMSE bucketed by rating
count and evaluates the blend on the cold slice specifically.

The threshold isn't a guess — per-item test RMSE flattens out right around it:

| Item's training ratings | Test rows | RMSE |
|---|---|---|
| 1–5 | 340 | 1.3275 |
| 5–10 | 691 | 1.0678 |
| 10–20 | 1,759 | 0.9794 |
| 20–50 | 7,917 | 0.9385 |
| 50–100 | 13,916 | 0.9186 |
| 100–500 | 93,049 | 0.8661 |
| 500+ | 84,725 | 0.8579 |

Most of the damage is done below ~20 ratings, and the curve is nearly flat above it.

**The asymmetry that makes this feature look bigger than it is:** cold items are
**1,007 of 3,883 — 25.9% of the catalog**, but only **2,790 of 202,451 test rows — 1.4% of
what actually gets served**. Rare items are rare precisely because few people watch them.
A quarter of the catalog is a real gap in coverage; it is not a quarter of the traffic.

On that slice, the blend currently makes things **worse** — RMSE 1.0497 (ALS alone) →
1.0705 (blended), −2.0%. That is the expected result while the embeddings carry no plot
text, and it is reported rather than hidden: right now the blend is measured plumbing with
a negative result, not a working feature.

Vector search runs on **self-managed MongoDB, not Atlas**. The `mongodb/mongodb-atlas-local`
image in `docker-compose.yml` bundles the `mongot` process that serves `$vectorSearch`; the
standalone Community preview of that binary is Linux-only, so the container is what makes
this work on macOS/arm64.

> ### ⚠️ The embeddings here are not semantic
>
> MovieLens 1M ships **title and genres only** — no plot text, no tags, no `links.csv`.
> Plot summaries require a TMDB API key, and none was configured for this checkout, so
> `scripts/enrich_tmdb.py` has **not been run** and every embedding was built from
> `"<title>. <genres>"`.
>
> `scripts/check_vector_neighbours.py` shows exactly what that produces:
>
> ```
> Airplane! (1980)  ->  Airplane II (0.908), Air America (0.872), Up in Smoke (0.846)
> Toy Story (1995)  ->  Toy Story 2 (0.925), Goofy Movie (0.893), Kids (0.845)
> ```
>
> *Air America* and *Kids* share a title token and nothing else. Sequels rank well for the
> wrong reason. The index, the query path, and the blend are all real and tested — but this
> is **working plumbing, not a semantic retrieval result**, and every artifact it writes
> records `embeddings_with_overview: 0`. Set `TMDB_API_KEY` and re-run enrichment and
> embedding to make it meaningful.

## Claim vs measured

The project's résumé description made specific claims. Each was re-measured against this
implementation; disagreements are printed, not smoothed.

| Claim | Stated | Measured here | |
|---|---|---|---|
| Dataset | 1,000,209 ratings / 6,040 users / 3,706 movies | 1,000,209 / 6,040 / 3,706 rated (3,883 in catalog) | ✅ |
| Grid size | 56 configs × 5 folds = 280 fits | 56 × 5 = 280, printed by the job | ✅ |
| Overfit baseline, train | train RMSE 0.48 | 0.4736 | ✅ |
| Overfit baseline, test | test RMSE 1.12 | **1.2121** | ⚠️ |
| Test RMSE after ALS-WR | 0.91 | **0.8771** | ⚠️ better |
| Test RMSE after CV tuning | 0.85 | **0.8723** | ⚠️ better |
| Precision@10, before → after | 0.050 → 0.078 | **0.0002 → 0.0492** | ❌ |
| Serving p95 | 15.3 ms → 1.1 ms | **1.22 ms → 0.89 ms** | ❌ |
| Sustained throughput | 1,087 req/s | **1,287 req/s** @ concurrency 1, p95 1.00 ms | ✅ |
| TMDB match rate | — record it | **not run — no API key; 0/3,883 enriched** | ❌ |
| Embedding model + dims | — record it | all-MiniLM-L6-v2, 384-dim, **0% built from plot text** | ⚠️ |
| Catalog share below cold threshold | — record it | **25.9%** of catalog (<20 ratings); 1.4% of test rows | ✅ |
| Cold-slice, ALS vs hybrid | — record it | RMSE 1.0497 → **1.0705 (worse)**; slice too small for stable P@10 | ❌ |

**The two that need the résumé edited, not the code:**

**Precision@10 "0.050 → 0.078" is backwards.** The tuned model measures 0.0492 — which is
the claimed *starting* figure. The claimed *final* figure, 0.078, is what the **popularity
baseline** scores (0.0784). The two numbers appear to be real measurements from this
project attached to the wrong models. As built, tuned ALS does not beat recommending the
most-rated films to everyone, and the honest before/after for tuning is
**0.0002 → 0.0492** (worst grid config → best). Both figures are certified by two
independent implementations agreeing to 0.0004.

**The 15.3 ms → 1.1 ms latency improvement no longer exists.** It was real for the
NumPy/PostgreSQL build, where a cache miss walked a dense similarity matrix. This
architecture made the miss path ~12× cheaper, which shrank the cache's benefit to 1.4×.
The claim was not disproved so much as obsoleted by the migration the résumé also
describes — the two claims cannot both be current.

The RMSE figures all came out **better** than claimed and are quotable as-is. `1,087 req/s`
is defensible: measured 1,287 req/s at concurrency 1 with p95 1.00 ms, and those three
numbers satisfy Little's law together. Do not attach a "200 concurrent users" figure to
them — at 200 in-flight requests this service would be at ~5 ms mean and its measured
saturation point is concurrency 8.

## Running it end to end

Requires Python 3.13, Docker, Java 17 or 21, and Redis.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Java for Spark (Homebrew installs it keg-only, so it is not on PATH)
brew install openjdk@21
export JAVA_HOME=/opt/homebrew/opt/openjdk@21
```

```bash
docker compose up -d          # MongoDB (mongod + mongot)
```

Redis is expected on `localhost:6379`. If you don't already run one:
`docker compose --profile redis up -d`.

```bash
python scripts/download_data.py          # 1. fetch MovieLens 1M
python scripts/load_mongo.py --drop      # 2. ingest -> MongoDB
python jobs/etl_to_iceberg.py            # 3. ETL -> Iceberg (+ user-stratified split)
python jobs/train_als.py                 # 4. train + evaluate
python jobs/tune_als.py                  # 5. 56 configs x 5 folds (slow)
python jobs/batch_score.py --model-version als-v1   # 6. score all users -> Redis
uvicorn moviepulse.api.main:app --app-dir src       # 7. serve
```

```bash
curl "http://127.0.0.1:8000/recommendations/1?top_n=10"
curl "http://127.0.0.1:8000/health"
```

Optional content half (needs `TMDB_API_KEY` to be meaningful):

```bash
python scripts/enrich_tmdb.py            # plot overviews -> MongoDB
python scripts/embed_movies.py           # 384-dim MiniLM vectors
python scripts/create_vector_index.py    # $vectorSearch index (HNSW, cosine)
python scripts/check_vector_neighbours.py
python scripts/measure_cold_start.py
```

### Nightly refresh

`scripts/nightly.sh` runs ETL → train → batch score → publish. Install with cron:

```
15 3 * * * /path/to/MoviePulse/scripts/nightly.sh >> /tmp/moviepulse-nightly.log 2>&1
```

### Benchmarks

```bash
python scripts/benchmark_latency.py --n-users 200      # unloaded, cached vs uncached
python scripts/benchmark_throughput.py                 # concurrency sweep
```

### Tests

```bash
pytest
```

## Design notes

- **Why MongoDB.** A movie is one document: nested `genres` array, plot text, and its
  embedding vector, with no join table and no separate vector database. `$vectorSearch`
  indexes the same document the API reads.

- **Model versions cut over atomically.** Redis keys are
  `rec:{user_id}:{top_n}:{model_version}`, and the live version is a single pointer key.
  The batch job writes every user under the *new* version while the pointer still names the
  old one, then flips it once at the end. A retrain that dies partway is never published, so
  traffic keeps seeing a complete previous version; rollback is one pointer write, because
  the old keys were never deleted. Covered by
  [`tests/test_model_version_cutover.py`](tests/test_model_version_cutover.py).

- **Dense indices belong to the model, not the database.** Spark emits factor rows only for
  what it saw in training — 3,667 of 3,706 rated movies — so the API derives its lookups
  from the model's own id arrays. Building them from a database ordering would silently
  offset every recommendation the first time a movie went unrated.

- **Ratings use a deterministic `_id`.** MongoDB replays a write batch whose acknowledgement
  was lost; with generated ObjectIds that duplicated 1,962 ratings during development. A
  natural-key `_id` of `{u, m}` makes the replay collide instead, so the load is idempotent
  and needs no unique index.

- **`mongo-spark-connector` is pinned outside its support matrix.** MongoDB publishes no
  Spark 4.0 build (10.5.0 is the newest, stated support stops at 3.5). It works — the
  connector is DataSource V2 and that API is unchanged in 4.0 — and
  [`tests/test_spark_session.py`](tests/test_spark_session.py) fails loudly if a Spark
  upgrade ever breaks the pairing.

- **scikit-learn is gone.** It was only ever used for TF-IDF and `KFold`; the content model
  it fed has been replaced by embeddings and fold splitting by `CrossValidator`.

- **Model artifacts are not committed.** The factor artifact is 5.1 MB (down from a 141 MB
  dense item-item similarity matrix in the previous design) and regenerates via
  `jobs/train_als.py`.

## Project layout

```
src/moviepulse/
  api/         # FastAPI app, routes, startup state
  caching/     # Redis cache + model-version pointer
  db/          # MongoDB access layer
  spark/       # SparkSession construction, Iceberg/Mongo wiring
  models/      # NumPy ALS (regularization study), served factor model, cold-start blend
  evaluation/  # RMSE / Precision@10
  vector/      # title normalization, $vectorSearch
jobs/          # Spark: etl_to_iceberg, train_als, tune_als, batch_score
scripts/       # ingest, enrichment, embedding, benchmarks, nightly.sh
loadtest/      # Locust harness
results/       # measured output (committed)
tests/
```
