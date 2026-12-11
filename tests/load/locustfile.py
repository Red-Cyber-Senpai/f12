import os
from locust import HttpUser, between, task


class RetailForecastingUser(HttpUser):
    wait_time = between(0.2, 0.8)

    def on_start(self):
        self.api_key = os.environ.get("F12_API_KEY", "")
        self.headers = {"X-API-Key": self.api_key} if self.api_key else {}

    @task(2)
    def health(self):
        self.client.get("/health")

    @task(2)
    def catalog(self):
        self.client.get("/api/v1/dataset/catalog")

    @task(4)
    def forecast_lightgbm(self):
        self.client.get(
            "/api/v1/forecast/predict?store_nbr=1&family=AUTOMOTIVE&forecast_date=2017-08-16&horizon=7&model=lightgbm"
        )

    @task(3)
    def inventory_recommendation(self):
        self.client.get(
            "/api/v1/inventory/recommendation?store_nbr=1&family=LIQUOR,WINE,BEER"
        )

    @task(2)
    def monitoring_summary(self):
        self.client.get("/api/v1/monitoring/summary")

    @task(1)
    def explain_local(self):
        self.client.get(
            "/api/v1/explainability/predict?store_nbr=49&family=DAIRY&forecast_date=2017-08-16&model=lightgbm"
        )

    @task(1)
    def adaptation_status(self):
        self.client.get("/api/v1/adaptation/status")
