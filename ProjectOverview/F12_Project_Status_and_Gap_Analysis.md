# F12 Self-Evolving Retail Demand Forecasting — Status, Root-Cause Issues & Resolution Plan

**Problem Statement #12:** *"Develop a self-evolving retail forecasting architecture that continuously adapts to changing market trends using foundation time-series models."*

---

## 1. Plain-English Summary of What Exists Right Now

| Component | Current Status | Evidence / Observed Metrics |
|---|---|---|
| **Favorita Dataset & Clean SQLite DB** | **Complete** | All 7 Kaggle Favorita CSVs verified in `data/raw/`. Reconstructed `2,436,459` rows (31 cols, `2013-01-01` to `2017-08-15`, 54 stores × 33 families = `1,729` valid pairs) synced into `data/processed/aggregation.db` with native `INTEGER` types (zero `BLOB`s). |
| **External Signals (`t - 1` lagged)** | **Partial** | **Weather (Open-Meteo):** `37,136` real rows (`22/22` Ecuador cities). **Google Trends (`pytrends`):** `1,683` real rows (`2013–2017`). **News (GDELT):** failed with `429` burst limit (`0` rows). **Social:** `not_configured` (`0` rows). |
| **Foundation Models + Quantiles** | **Operational (with scaling caveat below)** | `TimesFM 2.5 (200M)`, `Chronos-Bolt (Small)`, `LightGBM Quantile V3` (`Q10/Q50/Q90`), `CovariateResidualAdapter`, `ConformalCalibrator`, and `EnsembleRouter` all run live. |
| **Autonomous Adaptation Loop** | **Operational (Manual/API Triggered)** | `ADWIN` + `Page-Hinkley` + `PSI/KS` + recency-weighted challenger retraining + shadow gate + auto-promote + auto-rollback. Auto-promoted `lgbm_quantile_adapted_20261209_205525` (`16.43%` WAPE vs `20.38%` baseline, `+19.36%`, `78.78%` 80% coverage). |
| **Zero-404 APIs & Inventory** | **Operational (Latency caveat below)** | `GET /api/v1/dataset/catalog` exposes all `1,729` valid pairs; `inventory_service.py` adds `low_activity_fallback` for the `31` pairs dropped by the 90-day cutoff. |
| **Explainability (XAI)** | **Operational (Adapter scaling caveat below)** | Full-feature LightGBM SHAP + `TimesFM`/`Chronos` context-occlusion + pre/post-drift global SHAP shift. |
| **Persistence, Security & UI** | **Operational locally (Docker Compose config valid, containers not yet booted)** | SQLAlchemy ORM (`PostgreSQL` + local SSD SQLite fallback), `X-API-Key` auth + rate limiting, React UI rebuilt (`oxlint` 0 errors, `vite build` 1.55s), `15/15` `pytest` passed, `40/40` `Locust` HTTP requests `0` errors. |

---

## 2. Exact Answers to Your Questions

### A. What Information Is Needed for GDELT & `F12_SOCIAL_SIGNAL_URL`?
1. **GDELT News/Macro (`status: unavailable` due to `429`):**
   - **Why it failed:** Our script sent two back-to-back GDELT requests (`TimelineVolRaw` + `TimelineTone`) covering `2017-01-01..2017-08-15`, which triggered GDELT's rate limit (`429`). We just verified a spaced single GDELT call returns **HTTP 200**, and **World Bank Ecuador macro indicators** (`2013–2017`, `HTTP 200`) + **Wikimedia Spanish Wikipedia daily public attention** (`2015–2017`, `777` days, `HTTP 200`) also work with **zero API keys**.
   - **What we need from you:** Nothing if you want us to use **spaced GDELT (2017) + World Bank Ecuador macro (2013–2017) + Wikimedia Ecuador attention (2015–2017)**; if you have a commercial News API key (e.g., NewsAPI / AlphaVantage), provide the API key/provider choice.
2. **Social Signal Provider (`F12_SOCIAL_SIGNAL_URL` `not_configured`):**
   - **Why it is unconfigured:** Twitter/X, Instagram, TikTok, and Reddit do not offer free public 2013–2017 historical Ecuador retail sentiment archives. We intentionally avoided fabricating fake social numbers.
   - **What we need from you (choose one):**
     1. A live webhook/REST endpoint (`F12_SOCIAL_SIGNAL_URL` + auth header) returning `[{"date": "YYYY-MM-DD", "social_sentiment": float, "social_mentions": int}]`, **OR**
     2. A public Kaggle/CSV social dataset for Ecuador consumer/social trends, **OR**
     3. Approve using **Wikimedia Ecuador daily public attention** (`es.wikipedia` pageviews for Ecuador, Quito, Guayaquil, Supermaxi, 2016 Earthquake) as a real, verifiable public-interest/social-attention proxy (or keep `SocialSignalProvider` as a clean optional live plug-in).

### B. Kaggle Dataset & Browser Tool Status
- **Favorita CSVs are already on disk** in `data/raw/` (`train.csv`, `test.csv`, `stores.csv`, `items.csv`, `transactions.csv`, `holidays_events.csv`, `oil.csv`).
- **Why Kaggle approval was mentioned:** On this Mac, `~/.kaggle/kaggle.json` and `KAGGLE_USERNAME` are not configured (`False`). If you ever want `kagglehub` to download fresh competition files or *new* Kaggle datasets automatically, Kaggle requires a `kaggle.json` API token + accepting competition rules in your Kaggle account.
- **Browser Subagent Note:** When we invoked the `browser` subagent to check Kaggle directly, it reported that the `chrome_devtools` MCP server / Chrome remote-debugging tools are not connected in this session, so live browser clicks could not be performed automatically.

---

## 3. Current Errors, Restrictions & Cons Blocking 100% Problem-Statement Satisfaction

1. **Critical Bug — Scale-Mismatched `CovariateResidualAdapter` Poisoning Foundation Forecasts & XAI:**
   - *Where:* `src/adaptation/adaptation_engine.py` trains a single global `Ridge` adapter on raw unit residuals (`unit_sales - rolling_mean_7`) across both high-volume (`GROCERY I`: ~4,000 units/day) and low-volume (`AUTOMOTIVE`: ~4 units/day) series.
   - *Observed Error:* On `Store 1 / AUTOMOTIVE` (`2017-08-16`), raw `TimesFM` predicts `4.32` and `Chronos` predicts `4.10`, but the adapter adds **`-53.9` (`is_weekend`) / `-37.6` (`search_interest`)**, clamping both foundation models down to **`0.0`** and pulling the `Ensemble` down to **`1.53`**! It also distorts `TimesFM` XAI attributions (`-53.9` on a `4`-unit item).
   - *Ideation / Fix:* Replace raw-unit residuals with **scale-normalized / log-ratio or per-series percentage residuals** (`log1p(y) - log1p(y_hat)` or `(y - y_hat) / max(1.0, rolling_mean_28)`), trained against **actual `TimesFM`/`Chronos` out-of-sample residuals** rather than a `rolling_mean_7` proxy!

2. **No Unified 4-Model Benchmark (`TimesFM 2.5` vs `Chronos-Bolt` vs `LightGBM V3` vs `Ensemble`):**
   - *Restriction:* Each model runs live individually, and LightGBM V3 was shadow-tested (`16.43%` WAPE), but we do not yet have a controlled head-to-head table over the exact same `2017-08-01..15` window comparing `WAPE`, `MAE`, `Pinball Loss`, and `80% Coverage` across all 4 models.
   - *Ideation / Fix:* Run a unified evaluation script over a representative stratified sample (e.g., 50–100 series across all 33 families) and persist real metrics to `reports/final_model_performance_comparison.csv` and the `ModelVersion` DB table.

3. **Inventory Endpoint Latency (`13.2s` in Locust Load Test):**
   - *Restriction:* `inventory_service.py` defaults to `forecast_model="ensemble"`, running both 200M+ foundation models synchronously on CPU for every `/inventory/recommendation` call.
   - *Ideation / Fix:* Pre-compute/cache 7-day `Q50/Q90` forecasts per `(store_nbr, family)` in the DB/memory cache (`forecast_predictions` table) or default synchronous inventory lookups to fast cached `ensemble` / `lightgbm` with optional live re-inference flag, dropping `/inventory/recommendation` latency from `13.2s` to `< 50 ms`.

4. **ADWIN Sensitivity & Background Autonomous Scheduling:**
   - *Restriction:* `ADWIN(delta=0.002)` on only 32 aggregate daily WAPE scalars did not fire (`adwin_triggered: false`, though `Page-Hinkley` and `rolling_wape` fired). Also, `AdaptationEngine` currently requires an API call (`/run` or `/replay`) rather than running on an automatic background schedule.
   - *Ideation / Fix:* Tune `ADWIN(delta=0.05)` and feed per-series / per-family error streams into ADWIN; add an optional FastAPI background scheduler (`asyncio` periodic worker configurable via `F12_AUTO_LOOP_INTERVAL_SEC`) that continuously ingests new actuals, updates `MonitoringMetric` in DB, and triggers adaptation automatically.

5. **PostgreSQL & Docker Runtime Not Yet Live-Verified:**
   - *Restriction:* `docker-compose config` passed syntax validation, and SQLite fallback passed tests, but `docker-compose up --build` (actual `postgres:16` + `api` + `frontend` containers) has not yet been executed and tested end-to-end, nor has `monitoring_service.py` been switched from reading the static `2017-07` CSV to serving live `MonitoringMetric` DB records.

6. **Frontend Compiler Warnings & Unverified Live UI Tabs:**
   - *Restriction:* `oxlint` passed with `0` errors but `6` `react(set-state-in-effect)` warnings, and the live browser UI hasn't been visually inspected across all 6 tabs yet.
