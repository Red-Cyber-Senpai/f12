"""Locust load test for F12 /api/v1 endpoints (B3.4)."""

from __future__ import annotations

from locust import HttpUser, between, task


class F12ApiUser(HttpUser):
    wait_time = between(0.1, 0.5)
    series_id = "1__GROCERY I"

    @task(1)
    def health(self) -> None:
        self.client.get("/api/v1/health")

    @task(2)
    def series(self) -> None:
        self.client.get("/api/v1/series")

    @task(5)
    def forecast(self) -> None:
        self.client.get(f"/api/v1/forecast/{self.series_id}?run_id=latest&history_days=90")

    @task(3)
    def explain_local(self) -> None:
        self.client.get(f"/api/v1/explain/{self.series_id}")

    @task(1)
    def models(self) -> None:
        self.client.get("/api/v1/models")

    @task(1)
    def drift(self) -> None:
        self.client.get("/api/v1/monitoring/drift")

    @task(2)
    def signals(self) -> None:
        self.client.get(f"/api/v1/signals/{self.series_id}?days=90")
