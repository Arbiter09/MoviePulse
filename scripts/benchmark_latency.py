#!/usr/bin/env python
"""Benchmark recommendation endpoint latency, uncached vs cached.

Requires a running API server (see README) and a Redis instance the
server is connected to. For each sampled user:
  1. Ensure that user's cache entry is cleared.
  2. Time the first request (cold — the server scores the full catalog
     from the ALS factor matrices and writes the result to Redis).
  3. Time a second, identical request (warm — served straight from
     Redis).

Both phases are sequential, one request at a time, so these are
unloaded-latency figures. Throughput under concurrency is a separate
measurement: scripts/benchmark_throughput.py.

Reports mean/median/p95/p99 for both phases and writes them to
results/latency_benchmark.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import redis
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.api.state import MODEL_VERSION  # noqa: E402
from moviepulse.caching.recommendation_cache import RecommendationCache, rec_key  # noqa: E402
from moviepulse.config import get_settings  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    idx = min(len(values) - 1, int(round(pct / 100 * (len(values) - 1))))
    return values[idx]


def _summarize(name: str, latencies_ms: list[float]) -> dict:
    return {
        "phase": name,
        "n": len(latencies_ms),
        "mean_ms": round(statistics.mean(latencies_ms), 3),
        "median_ms": round(statistics.median(latencies_ms), 3),
        "p95_ms": round(_percentile(latencies_ms, 95), 3),
        "p99_ms": round(_percentile(latencies_ms, 99), 3),
        "min_ms": round(min(latencies_ms), 3),
        "max_ms": round(max(latencies_ms), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--n-users", type=int, default=200)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--user-id-start", type=int, default=1)
    args = parser.parse_args()

    settings = get_settings()
    redis_client = redis.Redis.from_url(settings.redis_connection_url, decode_responses=True)

    user_ids = list(range(args.user_id_start, args.user_id_start + args.n_users))

    # Clear the version the server is actually reading, which is whatever
    # the pointer names — not necessarily the compiled-in default.
    live_version = RecommendationCache(redis_client).current_version() or MODEL_VERSION
    print(f"Clearing cache entries for {len(user_ids)} sample users (version={live_version})...")
    for uid in user_ids:
        redis_client.delete(rec_key(uid, args.top_n, live_version))

    session = requests.Session()

    print("Warming up connection (not measured)...")
    session.get(f"{args.base_url}/health", timeout=10)

    uncached_ms: list[float] = []
    cached_ms: list[float] = []
    errors = 0

    print(f"Benchmarking {len(user_ids)} users against {args.base_url} ...")
    for uid in user_ids:
        url = f"{args.base_url}/recommendations/{uid}?top_n={args.top_n}"

        t0 = time.perf_counter()
        resp1 = session.get(url, timeout=10)
        elapsed1 = (time.perf_counter() - t0) * 1000
        if resp1.status_code != 200:
            errors += 1
            continue
        assert resp1.json()["cached"] is False, f"user {uid} was already cached before the benchmark started"
        uncached_ms.append(elapsed1)

        t0 = time.perf_counter()
        resp2 = session.get(url, timeout=10)
        elapsed2 = (time.perf_counter() - t0) * 1000
        if resp2.status_code != 200:
            errors += 1
            continue
        assert resp2.json()["cached"] is True, f"user {uid}'s second request was not served from cache"
        cached_ms.append(elapsed2)

    if errors:
        print(f"WARNING: {errors} requests failed and were excluded from results.")

    uncached_summary = _summarize("uncached", uncached_ms)
    cached_summary = _summarize("cached", cached_ms)

    print("\n=== Latency benchmark (round-trip, including HTTP + serialization) ===")
    print(f"{'Metric':<12}{'Uncached':>12}{'Cached':>12}{'Speedup':>12}")
    for key, label in [("mean_ms", "mean"), ("median_ms", "median"), ("p95_ms", "p95"), ("p99_ms", "p99")]:
        speedup = uncached_summary[key] / cached_summary[key] if cached_summary[key] else float("nan")
        print(f"{label:<12}{uncached_summary[key]:>12.2f}{cached_summary[key]:>12.2f}{speedup:>11.1f}x")

    RESULTS_DIR.mkdir(exist_ok=True)
    result = {"uncached": uncached_summary, "cached": cached_summary, "n_errors": errors}
    with open(RESULTS_DIR / "latency_benchmark.json", "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nWrote {RESULTS_DIR / 'latency_benchmark.json'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
