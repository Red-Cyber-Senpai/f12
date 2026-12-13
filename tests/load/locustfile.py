"""Locust load test for F12 v3 multi-dataset /api/v1 endpoints (B6.10)."""

from __future__ import annotations

from locust import HttpUser, between, task


class F12ApiUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(1)
    def health_and_datasets(self) -> None:
        self.client.get("/api/v1/health")
        self.client.get("/api/v1/datasets")

    @task(2)
    def series_list(self) -> None:
        self.client.get("/api/v1/series?dataset=favorita")
        self.client.get("/api/v1/series?dataset=walmart")

    @task(4)
    def forecast_multi(self) -> None:
        self.client.get("/api/v1/forecast/1__GROCERY%20I?dataset=favorita&run_id=latest&history_days=90")
        self.client.get("/api/v1/forecast/1__1?dataset=walmart&run_id=latest&history_days=90")

    @task(2)
    def monitoring_and_tiers(self) -> None:
        self.client.get("/api/v1/monitoring/errors?dataset=favorita")
        self.client.get("/api/v1/monitoring/errors/by-tier?dataset=favorita")

    @task(2)
    def explain_and_inventory(self) -> None:
        self.client.get("/api/v1/explain/1__GROCERY%20I?dataset=favorita")
        self.client.get("/api/v1/inventory/summary?dataset=favorita")

    @task(1)
    def signals_compare(self) -> None:
        self.client.get("/api/v1/signals/compare")
