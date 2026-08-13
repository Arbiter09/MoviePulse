"""Locust load test for the recommendation endpoint.

    locust -f loadtest/locustfile.py --headless \\
        -u 8 -r 8 --run-time 30s \\
        --host http://127.0.0.1:8000 \\
        --csv results/locust_report

Read the `-u` number carefully. Locust's "users" are not concurrent
requests: a user issues a request, waits `wait_time`, then issues another.
With think time, `-u 200` might mean only a handful of requests are ever
in flight, and quoting "200 concurrent users" next to a 1 ms p95 describes
a system that cannot exist — Little's law puts 1,000 req/s at 1 ms latency
at roughly one in-flight request, not two hundred.

So `wait_time` here is zero. Each Locust user issues requests back to
back, making `-u` equal to the in-flight concurrency and letting
throughput and latency be quoted together. scripts/benchmark_throughput.py
measures the same thing with an explicit Little's law check and is the
harness the committed numbers come from; this file exists because Locust
is the more familiar tool and gives a second, independent reading.
"""

from __future__ import annotations

import random

from locust import HttpUser, constant, task

N_USERS = 6040


class RecommendationUser(HttpUser):
    # No think time: in-flight concurrency == the -u value.
    wait_time = constant(0)

    @task(10)
    def get_recommendations(self) -> None:
        user_id = random.randint(1, N_USERS)
        self.client.get(f"/recommendations/{user_id}?top_n=10", name="/recommendations/[id]")

    @task(1)
    def get_health(self) -> None:
        self.client.get("/health")
