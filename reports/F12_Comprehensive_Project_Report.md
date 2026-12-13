# F12 — Comprehensive Project Report

## 1. Executive Summary
F12 is a probabilistic, self-evolving retail demand forecasting system built around a **serve-from-artifacts** architecture:
- **Track A (M1 Pro / PyTorch MPS)**: Foundation model inference & fine-tuning (Chronos-Bolt, TimesFM 2.5), LightGBM quantile residual adapters, conformal calibration, two-tier drift-triggered adaptation, and SHAP/context-saliency explanations.
- **Track B (Intel Mac / Zero-Torch)**: Multi-dataset ingestion (`favorita` daily `D`, `walmart` weekly `W-FRI`), external signals (Open-Meteo weather + 33-family Spanish Google Trends + known-future closed-day calendar), paired block-bootstrap ablation, vectorized probabilistic inventory optimization, storage-backed FastAPI (`/api/v1`), and a 6-tab React/Vite dashboard.

## 2. Final Sealed Holdout Results (`experiments/p6_final_holdout.csv`)

| Dataset | Champion Model | Cutoff | WQL | WAPE | MAE | RMSE | Cov80 | 5x Holiday WMAE |
|---|---|---|---|---|---|---|---|---|
| **Favorita** (`D`, 28d) | `ensemble-v1` | `2017-07-18` | `0.04652` | `13.75%` | `66.56` | `238.85` | `80.12%` | — |
| **Walmart** (`W-FRI`, 13w) | `timesfm-2.5-200m-zs` | `2012-07-27` | `0.02562` | `7.75%` | `$1,077.30` | `$2,394.39` | `86.97%` | `$1,127.08` |

## 3. Metric Reconciliation & December Closed-Day Fix
- Raw MAE is volume-dependent (Poisson lower bound `mean_i(0.8 * sqrt(mu_i))` is ~17.6 MAE at ~484 mean daily units/series), so **WAPE**, canonical **WQL**, **MASE**, and **80% coverage** are the primary accuracy targets (`docs/ACCURACY_TARGETS.md`).
- The `2016-12-06` fold (covering Dec 25 & Jan 1) is explicitly flagged (`is_december_fold == True`) in `reports/results_truth_table.csv` and separated from non-December folds.

## 4. Limitations
- Weather forecast-proxy columns (`temp_max_c_fc`, `precip_mm_fc`) use a deterministic `seeded_noise_proxy` rather than a live NWP forecast archive.
- Walmart exogenous signals (`Temperature`, `Fuel_Price`, `CPI`, `Unemployment`) are strictly `past_observed` to prevent competition leakage.
- Inventory recommendations use a what-if default days-of-cover assumption when live `on_hand` balances are absent.
- `m5_subset` is defined as a `DatasetSpec` stretch target only.
