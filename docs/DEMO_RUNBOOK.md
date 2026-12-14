# F12 Demo Runbook & Operations Guide

## 1. Architecture & Storage Boundary (`f12://` C1–C8)

F12 decouples **Track A** (M1 Pro, PyTorch/MPS training & foundation model inference) from **Track B** (Intel Mac, data engineering, evaluation, FastAPI serving, React dashboard) via a shared artifact store (`$F12_DATA_ROOT` or `tests/fixtures/` when `F12_OFFLINE=1`):

- **C1 (`processed/panel/v1/panel.parquet`)**: Unified daily panel (`series_id`, `date`, `sales`, calendar, `oil_price`, `transactions`, `temp_max_c`, `precip_mm`, `search_index`).
- **C3 (`predictions/LATEST.json` → `forecasts.parquet`)**: Probabilistic forecasts (`q10`, `q50`, `q90`, `mean`).
- **C4 (`registry/model_registry.json`)**: Champion/challenger/retired model registry.
- **C5 (`monitoring/errors/{as_of}.parquet`)**: Realized error frame (`y`, `wql`, `ae`, `covered_80`).
- **C6 (`monitoring/drift/{as_of}.json`, `registry/decisions.jsonl`)**: Drift reports and adaptation decisions.
- **C7 (`explanations/{run_id}/local.parquet`, `global.json`)**: Local & global feature attributions.
- **C8 (`/api/v1/...`)**: FastAPI Pydantic v2 contracts (zero `torch` imports).

## 2. Local Quickstart

### Offline Mode (`F12_OFFLINE=1`)
```bash
# Terminal 1: API
F12_OFFLINE=1 PYTHONPATH=. .venv/bin/uvicorn src.api.main:app --port 8000

# Terminal 2: Dashboard
cd dashboard/frontend && npm run dev
```
Open `http://localhost:5173`.

### Live Shared-Store Mode (`$F12_DATA_ROOT`)
```bash
export F12_DATA_ROOT=/Volumes/project/SelfDemand/f12_store
PYTHONPATH=. .venv/bin/uvicorn src.api.main:app --port 8000
```

## 3. Docker Compose Startup
```bash
# Offline fixtures (default)
docker compose up --build

# Or with live shared storage mounted read-only
F12_OFFLINE=0 F12_DATA_ROOT=/Volumes/project/SelfDemand/f12_store docker compose up --build
```
Verify:
```bash
curl -s http://127.0.0.1:8000/api/v1/health
```

## 4. Live Demo Walkthrough (5 Dashboard Tabs)

1. **Forecast Explorer**: Select a `series_id`, inspect the 90-day actuals line, `q50` forecast, `q10–q90` confidence band, and `Cutoff` marker.
2. **Explainability**: Review global signal-source importance shares and local positive/negative driver attributions for the selected series.
3. **Signals**: Inspect per-source coverage/freshness (`stale` flag) and 90-day plots for `temp_max_c`, `precip_mm`, `search_index`, and `oil_price`.
4. **Model Registry**: Inspect the active `champion` badge, challenger models, `wql`, `coverage_80`, and `train_end`.
5. **Drift & Adaptation**: Review the latest drift trigger status, realized `mean_wql` / `coverage_80`, and the adaptation decision timeline.

## 5. Track A → Track B Refresh & Verification Flow

```bash
# 1. Score latest predictions against realized actuals (C5)
PYTHONPATH=. .venv/bin/python scripts/track_b/score_latest.py

# 2. Validate all C1–C7 artifacts on the active store
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/pytest tests/contracts/test_artifact_contracts.py

# 3. Run full non-ML test suite
OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/pytest -m "not ml" tests/api/ tests/common/ tests/contracts/ tests/data/ tests/evaluation/ tests/signals/ tests/e2e/ tests/track_a/

# 4. Locust load smoke test (with API running on :8000)
.venv/bin/locust -f tests/load/locustfile.py --headless -u 10 -r 2 -t 15s --host http://127.0.0.1:8000
```

## 4. Multi-Dataset Locust Load Test (v3)
```bash
.venv/bin/locust -f tests/load/locustfile.py --headless -u 15 -r 5 -t 20s --host http://127.0.0.1:8000
```
- Exercises `favorita` (`D`, 28d) and `walmart` (`W-FRI`, 13w) across `/datasets`, `/series`, `/forecast`, `/monitoring/errors`, `/monitoring/errors/by-tier`, `/explain`, `/inventory/summary`, and `/signals/compare`.


## v4 Release Notes & Verification

- **Shared Chart Layer:** `ForecastChart` / `ChartFrame` / `TimeSeriesTooltip` with single hover cursor, single cutoff `ReferenceLine` + forecast-zone `ReferenceArea`, and frequency-aware (`D` vs `W-FRI`) formatting.
- **Metric & Availability Envelopes:** `MetricPayload` (`status`: `ok | unavailable | not_applicable`, explicit `reason`) and `AvailabilityEnvelope` on `/api/v1/monitoring/errors`, `/api/v1/models`, and `/api/v1/signals/ablation`.
- **Weekly Inventory:** `/api/v1/inventory/*` supports `lead_time_periods` (alongside backwards-compatible `lead_time_days`).
- **Shareable URLs:** `?dataset=<favorita|walmart>&tab=<tab>&series=<series_id>` and `?view=ui-kit`.
- **Verification Commands:**
  - `PATH="$PWD/.venv/bin:$PATH" F12_OFFLINE=1 make audit`
  - `PATH="$PWD/.venv/bin:$PATH" F12_OFFLINE=1 make qa`
  - `gitleaks detect --source . --redact --no-banner`
