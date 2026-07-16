"""Locust load test for the recommendation endpoint.

Run against a live server (see README for exact invocation), e.g.:

    locust -f loadtest/locustfile.py --headless \\
        -u 200 -r 50 --run-time 60s \\
        --host http://127.0.0.1:8000 \\
        --csv results/locust_report

Simulates realistic traffic: most requests hit users whose
recommendations are already precomputed/cached (via
scripts/precompute_recommendations.py), with a smaller fraction of
requests for "cold" users to also exercise uncached model inference
under concurrent load.
"""

from __future__ import annotations

import random

from locust import HttpUser, between, task

N_USERS = 6040
# A slice of the user_id space deliberately excluded from precomputation,
# so requests for these ids are guaranteed to be uncached even under load.
COLD_USER_ID_START = 5900


class RecommendationUser(HttpUser):
    wait_time = between(0.05, 0.3)

    @task(9)
    def get_recommendations_warm(self) -> None:
        user_id = random.randint(1, COLD_USER_ID_START - 1)
        self.client.get(f"/recommendations/{user_id}?top_n=10")

    @task(1)
    def get_recommendations_cold(self) -> None:
        user_id = random.randint(COLD_USER_ID_START, N_USERS)
        self.client.get(f"/recommendations/{user_id}?top_n=10")

    @task(1)
    def get_health(self) -> None:
        self.client.get("/health")
