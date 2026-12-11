# Self-Evolving Retail Demand Forecasting with Foundation Models (F12)

A self-evolving retail demand forecasting platform that combines foundation time-series models (`TimesFM 2.5 200M` and `Chronos-Bolt Small`), a `LightGBM Quantile V3` model (`Q10`/`Q50`/`Q90`), strictly causal (`t - 1`) external demand signals, continual drift detection & shadow adaptation, and an interactive 6-tab React explainability dashboard.

---

## Key Components

- **Foundation Forecasting Model Pipeline (`src/forecasting/`)**:
  - `timesfm_forecaster.py` — Google `TimesFM 2.5 (200M)` probabilistic wrapper
  - `chronos_forecaster.py` — Amazon `Chronos-Bolt (Small)` probabilistic wrapper
  - `lgbm_quantile_forecaster.py` — `LightGBM Quantile V3` (`Q10`/`Q50`/`Q90`)
  - `residual_adapter.py` & `conformal_calibrator.py` — `CovariateResidualAdapter` and `ConformalCalibrator`
  - `ensemble_router.py` — Unified `EnsembleRouter` blending foundation + tabular quantiles
- **Continual Adaptation Learning Framework (`src/adaptation/`)**:
  - `drift_detector.py` — `MultiSignalDriftDetector` (`ADWIN`, `Page-Hinkley`, `PSI`, `KS`)
  - `adaptation_engine.py` — `AdaptationEngine` for recency-weighted challenger retraining, shadow champion-challenger gating, auto-promotion, and rollback (`models/registry/model_registry.json`)
- **Multi-Source Demand Signal Integration (`src/signals/`)**:
  - `external_signals_pipeline.py` & `providers.py` — Strictly causal `t - 1` lagged weather (Open-Meteo), search trends (Google Trends), news/macro (GDELT), and optional social webhook (`F12_SOCIAL_SIGNAL_URL`)
- **Explainability & Inventory Intelligence (`src/explainability/`, `src/inventory/`)**:
  - `explainability_engine.py` — TreeSHAP explanations for LightGBM + context/covariate occlusion attribution for foundation models
  - `inventory_engine.py` — Quantile-based safety stock, reorder point, and replenishment recommendations
- **Backend API & Dashboard (`src/api/`, `dashboard/frontend/`)**:
  - FastAPI service (`src/api/main.py`) with dataset, forecasting, inventory, explainability, monitoring, and adaptation endpoints
  - React + Vite + Tailwind + Recharts UI (`dashboard/frontend/src/App.jsx`) with 6 tabs: `Overview`, `Forecasting`, `Inventory`, `Explainability`, `Monitoring`, and `Adaptation`
- **Dataset (`data/`)**:
  - Favorita Grocery Sales dataset (`data/raw/` CSVs) and processed dataset (`data/processed/f12_retail_demand_dataset.parquet`, `1,729` store × family series across `54` stores and `33` families)

---

## Prerequisites

- **Python 3.12** (recommended) and [`uv`](https://docs.astral.sh/uv/) (or `pip`)
- **Node.js 20+** (for building/serving the frontend)
- **Docker & Docker Compose** (optional, for containerized Postgres + API + Nginx deployment)

---

## Option 1: Local Startup & Setup (Recommended on macOS)

### 1. Create a Python 3.12 Virtual Environment & Install Dependencies

If the project folder lives on a network/SMB mount (e.g. `/Volumes/project/...`), create the virtual environment on your **local SSD** (such as `~/.cache/f12_venv`) so package installation and imports run at native speed:

```bash
uv venv ~/.cache/f12_venv --python python3.12
uv pip install --python ~/.cache/f12_venv/bin/python -r requirements.txt
```

*(Without `uv`, you can run `python3.12 -m venv ~/.cache/f12_venv && ~/.cache/f12_venv/bin/pip install -r requirements.txt`.)*

### 2. First-Run Model Cache & macOS Runtime Flags

On the first forecast/test invocation, `TimesFM 2.5` (`google/timesfm-2.5-200m-pytorch`) and `Chronos-Bolt` (`amazon/chronos-bolt-small`) download from HuggingFace Hub into `~/.cache/huggingface/hub`.

On macOS (Apple Silicon), set these environment variables when running `pytest` or `uvicorn`:

- `OMP_NUM_THREADS=1` and `KMP_DUPLICATE_LIB_OK=TRUE` — prevents an OpenMP barrier deadlock when `lightgbm` and `torch` are loaded in the same process.
- `HF_HUB_DISABLE_XET=1` — bypasses `hf_xet` TLS verification issues behind local/corporate proxies during initial HuggingFace downloads. Once cached, you can optionally add `HF_HUB_OFFLINE=1` for instant offline startup.

### 3. Run the Test Suite

Pass `tests` explicitly so `pytest` does not traverse `node_modules/` or `data/`:

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE HF_HUB_DISABLE_XET=1 \
  ~/.cache/f12_venv/bin/pytest tests -v
```

Expected result: `15 passed`.

### 4. Start the FastAPI Backend (Terminal 1)

From the `MAIN` directory:

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE HF_HUB_DISABLE_XET=1 \
  ~/.cache/f12_venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Wait until you see `Uvicorn running on http://127.0.0.1:8000`.
Verify health:

```bash
curl -s http://127.0.0.1:8000/health
```

### 5. Start the Frontend Dashboard (Terminal 2)

#### Option 5A: Standard Vite Dev Server (when `node_modules` matches your OS/CPU)

```bash
cd dashboard/frontend
npm ci
npm run dev
```

Open **http://localhost:5173** in your browser. Vite automatically proxies `/api/*` and `/health` to `http://127.0.0.1:8000`.

#### Option 5B: Serve the Prebuilt `dist/` Bundle Directly (zero `npm install` needed)

If `dashboard/frontend/dist/` is already built (or if `node_modules` has binaries from another architecture), you can serve `dist/` and proxy `/api/*` and `/health` to `:8000` with Node's built-in `http` module:

```bash
node -e '
const http = require("http");
const fs = require("fs");
const path = require("path");
const DIST = path.resolve("dashboard/frontend/dist");
const MIME = { ".html": "text/html", ".js": "application/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".json": "application/json", ".png": "image/png", ".ico": "image/x-icon" };
http.createServer((req, res) => {
  if (req.url.startsWith("/api/") || req.url === "/health") {
    const proxy = http.request({ hostname: "127.0.0.1", port: 8000, path: req.url, method: req.method, headers: req.headers }, pRes => {
      res.writeHead(pRes.statusCode, pRes.headers);
      pRes.pipe(res, { end: true });
    });
    proxy.on("error", err => { res.writeHead(502); res.end(JSON.stringify({ detail: err.message })); });
    req.pipe(proxy, { end: true });
    return;
  }
  const cleanPath = req.url.split("?")[0];
  let filePath = path.join(DIST, cleanPath === "/" ? "index.html" : cleanPath);
  if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) filePath = path.join(DIST, "index.html");
  const ext = path.extname(filePath);
  res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
  fs.createReadStream(filePath).pipe(res);
}).listen(5173, "127.0.0.1", () => console.log("Dashboard running at http://localhost:5173"));
'
```

Then open **http://localhost:5173**.

---

## Option 2: Docker Compose Startup (Postgres + API + Nginx)

If your Docker daemon has registry network access:

```bash
cp .env.example .env
docker compose up --build -d
```

Services started by `docker-compose.yml`:
- **Frontend (Nginx):** http://localhost:3000
- **Backend API (FastAPI):** http://localhost:8000 (Swagger docs at http://localhost:8000/docs)
- **Database:** `postgres:16-alpine` (persisted in Docker volume `f12_pgdata`)

To stop the stack:

```bash
docker compose down
```

---

## Configuration & Environment Variables

See `.env.example` for defaults:

| Variable | Default | Purpose |
|---|---|---|
| `F12_PROJECT_ROOT` | Repo root | Base path for `data/`, `models/`, and `monitoring/` |
| `DATABASE_URL` | Local SSD SQLite fallback (`$TMPDIR/f12_state/f12_runtime.db`) | SQLAlchemy database URL (e.g., PostgreSQL in Docker) |
| `F12_LOCAL_STATE_DIR` | `$TMPDIR/f12_state` | Local SSD directory for runtime SQLite DB |
| `F12_API_KEY` | *(empty)* | API key required on `POST` adaptation/inventory actions when strict auth is enabled |
| `F12_REQUIRE_API_KEY` | `false` | Set `true` to enforce `X-API-Key` header |
| `F12_RATE_LIMIT_RPM` | `240` | Sliding-window API rate limit per client |
| `F12_CORS_ORIGINS` | `http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173` | Allowed frontend CORS origins |
| `F12_SOCIAL_SIGNAL_URL` | *(empty)* | Optional external REST endpoint for live social signals |

---

## Useful Endpoints

- **Dashboard UI:** `http://localhost:5173` (local) or `http://localhost:3000` (Docker)
- **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health Check:** `GET /health`
- **Dataset Catalog:** `GET /api/v1/dataset/catalog`
- **External Signals:** `GET /api/v1/dataset/signals?days=14`
- **Forecast Prediction:** `GET /api/v1/forecast/predict?store_nbr=1&family=GROCERY%20I&forecast_date=2017-08-16&horizon=7&model=ensemble`
- **Local Explainability:** `GET /api/v1/explainability/predict?store_nbr=49&family=DAIRY&forecast_date=2017-08-16&model=lightgbm`
- **Global Explainability:** `GET /api/v1/explainability/global`
- **Inventory Summary:** `GET /api/v1/inventory/summary`
- **Monitoring Summary:** `GET /api/v1/monitoring/summary`
- **Adaptation Status:** `GET /api/v1/adaptation/status`
