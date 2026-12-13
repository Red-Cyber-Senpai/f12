# F12 — Self-Evolving Retail Demand Forecasting with Foundation Models

F12 is a probabilistic retail demand forecasting system combining foundation time-series models (Chronos, TimesFM 2.5), LightGBM quantile adapters, multi-source external signals, two-tier drift-triggered adaptation, probabilistic inventory optimization, and an explainability dashboard.

## Final Sealed Holdout Results

| Dataset | Champion Model | Cutoff | WQL | WAPE | MAE | Cov80 | 5x Holiday WMAE |
|---|---|---|---|---|---|---|---|
| **Favorita** (`D`, 28d) | `ensemble-v1` | `2017-07-18` | `0.04652` | `13.75%` | `66.56` | `80.12%` | — |
| **Walmart** (`W-FRI`, 13w) | `timesfm-2.5-200m-zs` | `2012-07-27` | `0.02562` | `7.75%` | `$1,077.30` | `86.97%` | `$1,127.08` |

## Quickstart

```bash
# 1. Run QA (contracts + non-ML tests + frontend build)
make qa

# 2. Start API + Dashboard via Docker Compose
docker compose up --build
```
- Dashboard: `http://localhost:5173`
- API Health: `http://localhost:8000/api/v1/health`

See [`docs/DEMO_RUNBOOK.md`](docs/DEMO_RUNBOOK.md), [`docs/DATASETS.md`](docs/DATASETS.md), and [`reports/F12_Comprehensive_Project_Report.md`](reports/F12_Comprehensive_Project_Report.md).
