#!/usr/bin/env python
"""Measure sustained throughput and latency at controlled concurrency.

Closed-loop: `--concurrency` workers each issue requests back to back with
**no think time**, so the number of in-flight requests is exactly the
worker count. That property is what makes the reported numbers
self-consistent, and it is why this exists alongside the Locust harness —
Locust users sleep between tasks, so "200 users" there is not 200
concurrent requests and cannot be quoted as one.

Every result is checked against Little's law:

    concurrency = throughput x mean_latency

A run whose measured concurrency disagrees with the worker count by more
than a few percent is reported as INCONSISTENT rather than published.

Sweeping concurrency shows where the service saturates, so a throughput
figure can be quoted next to the latency it was achieved at instead of
next to a latency measured under different conditions.

Usage:
    python scripts/benchmark_throughput.py                    # sweep 1,2,4,8,16
    python scripts/benchmark_throughput.py --concurrency 4 --duration 20
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

RESULTS_DIR = REPO_ROOT / "results"
LITTLES_LAW_TOLERANCE = 0.05


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def run_phase(base_url: str, concurrency: int, duration: float, n_users: int, top_n: int) -> dict:
    latencies: list[float] = []
    errors = 0
    lock = threading.Lock()
    stop_at = time.perf_counter() + duration

    def worker() -> None:
        nonlocal errors
        session = requests.Session()
        local: list[float] = []
        local_errors = 0
        while time.perf_counter() < stop_at:
            user_id = random.randint(1, n_users)
            t0 = time.perf_counter()
            try:
                response = session.get(f"{base_url}/recommendations/{user_id}?top_n={top_n}", timeout=10)
                elapsed = (time.perf_counter() - t0) * 1000
                if response.status_code == 200:
                    local.append(elapsed)
                else:
                    local_errors += 1
            except requests.RequestException:
                local_errors += 1
        with lock:
            latencies.extend(local)
            errors += local_errors

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for _ in range(concurrency):
            pool.submit(worker)
    wall = time.perf_counter() - started

    if not latencies:
        return {"concurrency": concurrency, "error": "no successful requests", "errors": errors}

    mean_ms = statistics.mean(latencies)
    throughput = len(latencies) / wall

    # Little's law: L = lambda * W. Solving for L from measured values
    # should return the worker count, since workers never idle.
    implied_concurrency = throughput * (mean_ms / 1000.0)
    drift = abs(implied_concurrency - concurrency) / concurrency

    return {
        "concurrency": concurrency,
        "duration_s": round(wall, 2),
        "requests": len(latencies),
        "errors": errors,
        "throughput_rps": round(throughput, 1),
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(statistics.median(latencies), 3),
        "p95_ms": round(percentile(latencies, 95), 3),
        "p99_ms": round(percentile(latencies, 99), 3),
        "implied_concurrency": round(implied_concurrency, 2),
        "littles_law_drift_pct": round(drift * 100, 1),
        "consistent": drift <= LITTLES_LAW_TOLERANCE,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=None, help="single level; omit to sweep")
    parser.add_argument("--duration", type=float, default=15.0, help="seconds per level")
    parser.add_argument("--n-users", type=int, default=6040)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--warmup", type=float, default=3.0)
    args = parser.parse_args()

    levels = [args.concurrency] if args.concurrency else [1, 2, 4, 8, 16]

    try:
        requests.get(f"{args.base_url}/health", timeout=10).raise_for_status()
    except requests.RequestException as exc:
        print(f"API not reachable at {args.base_url}: {exc}", file=sys.stderr)
        return 1

    print(f"Warming up for {args.warmup}s (populates the cache; not measured)...")
    run_phase(args.base_url, 4, args.warmup, args.n_users, args.top_n)

    results = []
    print(f"\n{'conc':>5}{'req/s':>10}{'mean ms':>10}{'p95 ms':>9}{'p99 ms':>9}{'implied L':>11}{'ok':>5}")
    print("-" * 59)
    for level in levels:
        result = run_phase(args.base_url, level, args.duration, args.n_users, args.top_n)
        results.append(result)
        if "error" in result:
            print(f"{level:>5}  {result['error']}")
            continue
        print(
            f"{result['concurrency']:>5}{result['throughput_rps']:>10.1f}{result['mean_ms']:>10.3f}"
            f"{result['p95_ms']:>9.3f}{result['p99_ms']:>9.3f}{result['implied_concurrency']:>11.2f}"
            f"{'yes' if result['consistent'] else 'NO':>5}"
        )

    usable = [r for r in results if r.get("consistent")]
    best = max(usable, key=lambda r: r["throughput_rps"]) if usable else None

    summary = {
        "base_url": args.base_url,
        "duration_per_level_s": args.duration,
        "note": (
            "Closed-loop with no think time, so in-flight concurrency equals the worker "
            "count. Throughput and latency in a single row were measured together and "
            "may be quoted together; rows may not be mixed."
        ),
        "levels": results,
        "peak_consistent": best,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "throughput_benchmark.json").write_text(json.dumps(summary, indent=2))

    if best:
        print(
            f"\nPeak sustained: {best['throughput_rps']:,.0f} req/s at concurrency "
            f"{best['concurrency']} (p95 {best['p95_ms']:.2f} ms, mean {best['mean_ms']:.2f} ms)"
        )
    print(f"Wrote {RESULTS_DIR / 'throughput_benchmark.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
