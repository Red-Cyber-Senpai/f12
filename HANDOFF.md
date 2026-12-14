# Session Handoff Note

**Repository:** `/Volumes/project/SelfDemand/MAIN`  
**Updated:** 2026-12-10

---

## 1. Key File Paths

### Created in Repo (This Session)
- `README.md` — Startup, local macOS/SMB setup, Docker Compose instructions, env vars, and endpoints
- `HANDOFF.md` — This session handoff note

### Core Project Paths (Verified)
- **Forecasting Pipeline (`src/forecasting/`):**
  - `src/forecasting/timesfm_forecaster.py` (`TimesFMForecaster`, `google/timesfm-2.5-200m-pytorch`)
  - `src/forecasting/chronos_forecaster.py` (`ChronosForecaster`, `amazon/chronos-bolt-small`)
  - `src/forecasting/lgbm_quantile_forecaster.py` (`LGBMQuantileForecaster`)
  - `src/forecasting/residual_adapter.py` (`CovariateResidualAdapter`)
  - `src/forecasting/conformal_calibrator.py` (`ConformalCalibrator`)
  - `src/forecasting/ensemble_router.py` (`EnsembleRouter`)
- **Continual Adaptation (`src/adaptation/`):**
  - `src/adaptation/drift_detector.py` (`MultiSignalDriftDetector`)
  - `src/adaptation/adaptation_engine.py` (`AdaptationEngine`)
  - `models/registry/model_registry.json` (active model: `lgbm_quantile_adapted_20261209_205525`)
  - `models/registry/adaptation_state.json`
- **External Signals (`src/signals/`):**
  - `src/signals/external_signals_pipeline.py` (`build_lagged_external_features`)
  - `src/signals/providers.py`
  - `data/processed/external_signals_daily.parquet`
  - `data/processed/external_signals_metadata.json`
- **Explainability, Inventory & Persistence:**
  - `src/explainability/explainability_engine.py`
  - `src/inventory/inventory_engine.py`
  - `src/db/config.py` (defaults to local SSD SQLite `$TMPDIR/f12_state/f12_runtime.db` when `DATABASE_URL` is unset)
- **API & Frontend:**
  - `src/api/main.py`
  - `src/api/services/forecast_service.py`
  - `src/api/services/dataset_service.py`
  - `src/api/services/explainability_service.py`
  - `src/api/services/inventory_service.py`
  - `src/api/services/monitoring_service.py`
  - `dashboard/frontend/src/App.jsx`
  - `dashboard/frontend/dist/` (prebuilt production bundle, built after `App.jsx`)
- **Tests & Docs:**
  - `tests/test_adaptation_and_quantiles.py`
  - `tests/test_api_and_architecture.py`
  - `tests/test_explainability_engine.py`
  - `tests/test_inventory_engine.py`
  - `ProjectOverview/F12_Project_Status_and_Gap_Analysis.md`
  - `docker-compose.yml`, `Dockerfile`, `.env.example`, `requirements.txt`

---

## 2. Decisions Made

1. **Local SSD Python 3.12 Virtualenv (`~/.cache/f12_venv`):**
   - `/Volumes/project/SelfDemand/MAIN` is mounted over Tailscale SMB (`//devshare@100.70.79.64/project`). Installing `requirements.txt` onto SMB stalled for >300s, so the venv was created on the local APFS SSD at `/Users/saketcharanchauhansmac/.cache/f12_venv` using `/opt/homebrew/bin/python3.12` and `uv`.
2. **macOS Runtime & HuggingFace Cache Flags:**
   - `OMP_NUM_THREADS=1` and `KMP_DUPLICATE_LIB_OK=TRUE` are required on macOS arm64 to avoid a `libomp` deadlock when `lightgbm` and `torch` are loaded together.
   - `HF_HUB_DISABLE_XET=1` was required during initial download because `hf_xet` (`rustls_platform_verifier`) failed TLS verification behind the local proxy (`127.0.0.1:55042`). Both `google/timesfm-2.5-200m-pytorch` and `amazon/chronos-bolt-small` are now cached in `~/.cache/huggingface/hub`.
3. **Frontend Served from Prebuilt `dist/` via Node HTTP + API Proxy:**
   - Rather than modifying `dashboard/frontend/node_modules` over SMB, the prebuilt `dashboard/frontend/dist/` bundle is served on `http://127.0.0.1:5173` via a Node `http` server that proxies `/api/*` and `/health` to `http://127.0.0.1:8000` (matching `vite.config.js` / `nginx.conf`).
4. **Live Daemons Running:**
   - Backend (`uvicorn src.api.main:app --host 127.0.0.1 --port 8000`) with `HF_HUB_OFFLINE=1`
   - Frontend (`http://127.0.0.1:5173`) and opened at `http://localhost:5173`

---

## 3. Test Results & Failing / Blocked Checks

### Passing
- **`~/.cache/f12_venv/bin/pytest tests -v`** (with `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE HF_HUB_DISABLE_XET=1`): **15 passed, 1 warning in 24.14s** across all 4 test files.
- **Live HTTP Verification (`http://127.0.0.1:5173` with `NO_PROXY=127.0.0.1,localhost`):** All 14 checked endpoints/assets returned `HTTP 200` (including `/`, JS/CSS assets, `/health`, `/api/v1/system/status`, `/api/v1/forecast/status`, `/api/v1/dataset/catalog`, `/api/v1/dataset/signals?days=7`, `/api/v1/monitoring/summary`, `/api/v1/adaptation/status`, `/api/v1/adaptation/comparison`, `/api/v1/forecast/predict` ensemble, `/api/v1/explainability/predict`, and `/api/v1/inventory/summary`).

### Failing / Blocked in Default Host & Container Environments
- **Docker Compose (`docker compose build`):** Failed (`exit 1`) pulling base images (`python:3.12-slim`, `node:22-alpine`, `nginx:1.27-alpine`) due to TLS cert verification error: `x509: "auth.docker.io" certificate is not trusted`.
- **Host Default Python (`pyenv` 3.10.12):** Missing `shap`, `river`, `torch`, `accelerate`, `timesfm`, `chronos`, `lightgbm`, `pyarrow`, `psycopg2`, `numba`, `pytrends`, `locust` — running `pytest` with the default pyenv shim fails collection/runtime (`2` collection errors, `1` test failure). Always use `~/.cache/f12_venv/bin/pytest tests -v`.
- **Host Frontend Toolchain (`dashboard/frontend`):** `node_modules` contains `darwin-x64` native bindings while host Node is `darwin arm64` (`v26.14.0`), and `node_modules/.bin` symlinks are missing on the SMB share, so `npm run lint` (`oxlint`) and `npm run build`/`vite` fail on host without running `npm ci` for `arm64`.
- **Unquoted `pytest` Discovery:** Running `pytest` without `tests` traverses `node_modules/` and `data/` over SMB and stalls; pass `pytest tests -v`.
- **Known Architectural Caveats (from `ProjectOverview/F12_Project_Status_and_Gap_Analysis.md`):**
  - `CovariateResidualAdapter` fits raw-unit residuals across mixed-volume families (can over-adjust low-volume series such as `AUTOMOTIVE`).
  - GDELT news ingestion previously hit HTTP `429` (`0` rows), and `F12_SOCIAL_SIGNAL_URL` is unconfigured (`not_configured`).
  - `monitoring_service.py` reads static `monitoring/daily_monitoring_metrics.csv`.
  - Adaptation cycles are triggered via API (`/api/v1/adaptation/run` or `/replay`) rather than a background scheduler.

## v3 Final QA Status
- `F12_OFFLINE=1 make qa` (contracts + API + E2E + frontend Vite build): **Green**.


## v4 Final QA Status (Track B)

- **Tag Trail:** `v4-baseline` → `v4-p1` → `contracts-v4` → `v4-p2` → `v4-p3` → `v4-p4`
- **Verification Counts:**
  - `PATH="$PWD/.venv/bin:$PATH" F12_OFFLINE=1 make qa`: **55 passed** (contracts, API, E2E) + Vite build (`642 modules transformed`, 0 errors).
  - `PATH="$PWD/.venv/bin:$PATH" F12_OFFLINE=1 make audit`: **18 rows** in `reports/v4_artifact_matrix.csv` (`ok=6/18` offline, explicit `unavailable`/`not_applicable` reasons).
  - `gitleaks`: **0** findings.
- **§8 Acceptance Checklist (Track B):**
  - [x] Shared chart layer (`ForecastChart` / `ChartFrame` / `TimeSeriesTooltip`) with zero `FanChart`/`syncId` remnants.
  - [x] `MetricRegistry` + `MetricPayload` + `AvailabilityEnvelope` (zero hardcoded report literals in API/UI).
  - [x] Design tokens (`tokens.css`), UI primitives, and `?view=ui-kit` + `docs/UI_REVIEW.md`.
  - [x] Code-split routes (`React.lazy` + `Suspense`) reducing initial JS bundle by ~67%.
  - [ ] `J7.5` Joint sign-off with Dev A (`A7.5`/`A7.6`).
