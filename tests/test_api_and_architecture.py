import os
from pathlib import Path
import sys
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.api.main import app

client = TestClient(app)


def test_health_and_system_status():
    r1 = client.get("/health")
    assert r1.status_code == 200
    assert r1.json()["status"] == "healthy"

    r2 = client.get("/api/v1/system/status")
    assert r2.status_code == 200
    assert r2.json()["status"] == "operational"


def test_dataset_catalog_and_signals():
    r = client.get("/api/v1/dataset/catalog")
    assert r.status_code == 200
    body = r.json()
    assert body["total_series"] == 1729
    assert len(body["stores"]) == 54
    assert len(body["families"]) == 33

    sig = client.get("/api/v1/dataset/signals?days=14")
    assert sig.status_code == 200
    assert "metadata" in sig.json()


def test_forecast_quantiles_and_validation():
    r_ok = client.get(
        "/api/v1/forecast/predict?store_nbr=1&family=AUTOMOTIVE&forecast_date=2017-08-16&onpromotion=0&horizon=7&model=lightgbm"
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["horizon"] == 7
    assert len(body["forecasts"]) == 7
    assert body["q10"] <= body["q50"] <= body["q90"]

    r_bad_promo = client.get(
        "/api/v1/forecast/predict?store_nbr=1&family=AUTOMOTIVE&forecast_date=2017-08-16&onpromotion=-1"
    )
    assert r_bad_promo.status_code == 422

    r_not_found = client.get(
        "/api/v1/forecast/predict?store_nbr=999&family=UNKNOWN&forecast_date=2017-08-16"
    )
    assert r_not_found.status_code == 404


def test_inventory_zero_false_404_and_custom_post():
    cat = client.get("/api/v1/dataset/catalog").json()["series"]
    fallback_pair = next((s for s in cat if not s["active_90d"]), None)
    assert fallback_pair is not None

    # Previously returned 404 due to 90-day cutoff; now succeeds with low_activity_fallback
    r_fb = client.get(
        f"/api/v1/inventory/recommendation?store_nbr={fallback_pair['store_nbr']}&family={fallback_pair['family']}"
    )
    assert r_fb.status_code == 200
    assert r_fb.json()["activity_status"] == "low_activity_fallback"

    r_custom = client.post(
        "/api/v1/inventory/recommendation",
        json={
            "store_nbr": 1,
            "family": "LIQUOR,WINE,BEER",
            "stock_on_hand": 10.0,
            "lead_time_days": 5,
            "holding_cost_per_unit": 0.8,
            "stockout_cost_per_unit": 6.0,
            "forecast_model": "lightgbm",
        },
    )
    assert r_custom.status_code == 200
    assert r_custom.json()["stock_source"] == "user_supplied"


def test_explainability_and_monitoring():
    r_local = client.get(
        "/api/v1/explainability/predict?store_nbr=49&family=DAIRY&forecast_date=2017-08-16&model=lightgbm"
    )
    assert r_local.status_code == 200
    assert r_local.json()["prediction"] >= 0.0

    r_global = client.get("/api/v1/explainability/global")
    assert r_global.status_code == 200
    assert "regime_shift" in r_global.json()

    r_mon = client.get("/api/v1/monitoring/summary")
    assert r_mon.status_code == 200
    assert r_mon.json()["monitoring_period"]["days"] == 16


def test_api_key_protection_when_strict(monkeypatch):
    monkeypatch.setenv("F12_REQUIRE_API_KEY", "true")
    monkeypatch.setenv("F12_API_KEY", "secret-test-key")

    r_unauth = client.patch("/api/v1/adaptation/config", json={"auto_adapt_enabled": True})
    assert r_unauth.status_code == 401

    r_auth = client.patch(
        "/api/v1/adaptation/config",
        json={"auto_adapt_enabled": True},
        headers={"X-API-Key": "secret-test-key"},
    )
    assert r_auth.status_code == 200
