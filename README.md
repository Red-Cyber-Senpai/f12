# F12 — Self-Evolving Retail Demand Forecasting with Foundation Models

F12 is a probabilistic retail demand forecasting system combining foundation time-series models (Chronos, TimesFM), LightGBM quantile adapters, multi-source external signals, drift-triggered adaptation, and an explainability dashboard.

## Architecture

- **Track A (`src/forecasting/`, `src/training/`, `src/adaptation/`, `src/explainability/`, `src/registry/`)**: Foundation model training/inference (PyTorch/MPS), conformal calibration, drift detection, and SHAP/saliency explanations. Publishes Parquet/JSON artifacts to `$F12_DATA_ROOT`.
- **Track B (`src/data/`, `src/signals/`, `src/evaluation/`, `src/api/`, `dashboard/frontend/`)**: Favorita panel ingestion, Open-Meteo weather & Google Trends signals, realized error scoring & signal ablation, storage-backed FastAPI (`/api/v1`, zero `torch`), and React/Vite dashboard.

See [`docs/STORAGE.md`](docs/STORAGE.md) for central storage layout and [`docs/DEMO_RUNBOOK.md`](docs/DEMO_RUNBOOK.md) for the full operations & demo guide.

## Quickstart (Offline Mode)

```bash
# 1. Install base dependencies (no torch required)
pip install -r requirements-base.txt

# 2. Run tests
OMP_NUM_THREADS=1 PYTHONPATH=. pytest -m "not ml" tests/api/ tests/common/ tests/contracts/ tests/data/ tests/evaluation/ tests/signals/ tests/e2e/ tests/track_a/

# 3. Start API + Dashboard
F12_OFFLINE=1 PYTHONPATH=. uvicorn src.api.main:app --port 8000
cd dashboard/frontend && npm install && npm run dev
```

## Docker Compose

```bash
docker compose up --build
```
- Dashboard: `http://localhost:5173`
- API Health: `http://localhost:8000/api/v1/health`
