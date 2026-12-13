# Self-Evolving Retail Demand Forecasting with Foundation Models (Project F12)
## Comprehensive Technical, Architectural, Literature, and Empirical Results Report

**Project Workspace:** `/Volumes/project/SelfDemand/MAIN`  
**Dataset Scope:** Corporación Favorita Grocery Sales (`2013-01-01` to `2017-08-15`; `54` stores × `33` product families = `1,729` valid series)  
**Report Date:** December 10, 2026  

---

## 1. Abstract

Modern retail supply chains operate under persistent non-stationarity driven by shifting consumer preferences, promotional campaigns, macroeconomic fluctuations, weather anomalies, and abrupt external shocks. Classical statistical forecasters and static supervised machine learning models degrade rapidly under such regime shifts because their parameters remain fixed after offline training, while single-point forecasts fail to quantify the asymmetric downside and upside risk required for safety-stock optimization.

This project (**F12 — Self-Evolving Retail Demand Forecasting with Foundation Models**) designs, implements, and validates an end-to-end adaptive forecasting architecture that combines zero-shot foundation time-series models (**Google TimesFM 2.5 200M** and **Amazon Chronos-Bolt Small**) with a covariate-rich **LightGBM Quantile V3** (`Q10`/`Q50`/`Q90`) tabular model, a ridge-regularized **Covariate Residual Adapter**, and split **Conformalized Quantile Regression (CQR)** calibration. Exogenous retail drivers and external market signals (Open-Meteo city weather and Google Trends Ecuador search interest) are ingested through a strictly causal $t - 1$ lag pipeline to eliminate look-ahead leakage.

To prevent silent accuracy decay, the platform incorporates a continual adaptation loop powered by **ADWIN**, **Page-Hinkley**, **Population Stability Index (PSI)**, and **Kolmogorov–Smirnov (KS)** tests. When error or covariate drift is detected, `AdaptationEngine` retrains recency-weighted challenger models, evaluates them under a chronological shadow champion–challenger gate, automatically promotes challengers that surpass the relative WAPE improvement margin while preserving 80% empirical interval coverage, and supports automated rollback on post-promotion degradation. Predictions are paired with local and global **TreeSHAP** explanations, foundation-model context/covariate occlusion attributions, and risk-aware quantile inventory replenishment policies exposed via a FastAPI backend (`src/api/main.py`) and an interactive 6-tab React dashboard (`dashboard/frontend/`). Empirical evaluation confirms `12.82%` WAPE for TimesFM 2.5 on the 100-series benchmark (versus `15.93%` Seasonal Naive), `+19.36%` relative WAPE improvement during shadow-gated quantile adaptation (`16.43%` WAPE, `78.78%` empirical coverage), `15/15` passing automated tests, `40/40` error-free Locust load requests, and live end-to-end dashboard operation.

---

## 2. Problem Statement

> **Title:** *Self-Evolving Retail Demand Forecasting with Foundation Models*  
> **Problem Statement:** Develop a self-evolving retail forecasting architecture that continuously adapts to changing market trends using foundation time-series models.

### Key Expected Deliverables
1. **Foundation Forecasting Model Pipeline** — Probabilistic multi-model forecasting engine leveraging pre-trained time-series foundation models alongside domain-tuned tabular models.
2. **Continual Adaptation Learning Framework** — Automated monitoring, concept/covariate drift detection, recency-weighted challenger retraining, shadow gating, model promotion, and rollback safety.
3. **Multi-Source Demand Signal Integration Engine** — Ingestion and causal alignment of internal retail covariates (promotions, store metadata, holidays, oil prices, transactions) with external market/environmental signals (weather, search trends, news/macro, social webhooks).
4. **Forecast Explainability Dashboard** — Interactive web interface delivering multi-horizon quantile forecasts, feature and context attributions (XAI), drift/monitoring diagnostics, adaptation lifecycle controls, and inventory replenishment intelligence.

### Suitable Datasets
- M5 Forecasting Dataset
- Walmart Recruiting Sales Dataset
- **Corporación Favorita Grocery Sales Dataset** *(selected and integrated in `MAIN`)*

### Core Domain Challenges Addressed
- **Concept & Covariate Drift:** Retail demand distributions shift due to inflation, macro shocks, promotional elasticity changes, and seasonal anomalies.
- **Cold-Start & Low-Activity Series:** Among `1,729` valid `(store_nbr, family)` pairs in the Favorita dataset, `31` pairs lack recent 90-day activity and previously caused `404` failures in downstream inventory lookups.
- **Uncertainty Quantification for Inventory:** Expected demand (`Q50`) alone under-protects against demand spikes; upper-tail quantiles (`Q90`) and calibrated intervals (`[Q10, Q90]`) are needed for cost-aware safety stock and reorder sizing.
- **Model Opacity:** Operations planners require transparent attributions explaining *why* a forecast rose or fell (e.g., recent 7-day baseline vs. promotion vs. weather/search signals) rather than black-box numbers.

---

## 3. Objectives

The engineering and scientific objectives of Project F12 are:

1. **Multi-Model Probabilistic Forecasting:** Integrate pre-trained foundation models (`TimesFM 2.5` and `Chronos-Bolt`) with a 38-feature `LightGBM Quantile V3` model inside a unified `EnsembleRouter` outputting monotonic `[Q10, Q50, Q90]` quantile forecasts over horizons of `1` to `16` days.
2. **Covariate & Conformal Alignment of Foundation Models:** Bridge the gap between univariate foundation model context windows and retail exogenous drivers using `CovariateResidualAdapter`, and guarantee finite-sample empirical interval coverage via `ConformalCalibrator`.
3. **Zero-Leakage Multi-Source Signal Engineering:** Ingest external weather, search, news, and pluggable social signals, enforcing a strict $t - 1$ daily lag (`build_lagged_external_features`) so no future information leaks into training or inference.
4. **Autonomous Continual Adaptation Lifecycle:** Combine statistical drift detection (`ADWIN`, `Page-Hinkley`, `PSI`, `KS`) with recency-weighted retraining, shadow champion–challenger validation, registry-backed promotion, and automated rollback.
5. **Dual-Mode Explainability (XAI):** Provide exact `TreeSHAP` attributions for LightGBM models and perturbation/occlusion-based context and covariate attributions for foundation models, alongside pre-/post-drift global importance shift tracking.
6. **Downstream Inventory Intelligence:** Translate quantile forecasts (`Q50`, `Q90`) and store/family demand volatility into safety stock, reorder points, order-up-to levels, and replenishment priorities across all `1,729` pairs with zero false `404`s.
7. **Production-Oriented API, Persistence & UI:** Expose all capabilities through a rate-limited, API-key-protected FastAPI backend backed by SQLAlchemy (`PostgreSQL` + local SSD SQLite fallback), containerized via Docker Compose, and visualized through a 6-tab React/Vite/Recharts dashboard.

---

## 4. Literature Review & Foundational Research Papers

Project F12 synthesizes six major lines of peer-reviewed machine learning and statistical research: **Time-Series Foundation Models**, **Gradient Boosted Quantile Trees**, **Conformalized Quantile Regression**, **Streaming Concept Drift Detection**, **Explainable AI (Shapley Attributions)**, and **Stochastic Inventory Control**.

### 4.1 Summary Matrix of Key Research Papers

| Research Area | Paper & Venue | Authors (Year) | Core Contribution | Direct Role in Project F12 |
|---|---|---|---|---|
| **Decoder-Only TS Foundation Model** | *A decoder-only foundation model for time-series forecasting* (ICML 2024, PMLR 235; `arXiv:2310.10688`) | Abhimanyu Das, Weihao Kong, Rajat Sen, Yichen Zhou (2024) | Pre-trained patched decoder-only Transformer trained on billions of real and synthetic time points for zero-shot forecasting | Implemented via `TimesFMForecaster` (`google/timesfm-2.5-200m-pytorch`) with continuous quantile head (`Q10/Q50/Q90`) |
| **Tokenized / Patched TS Foundation Model** | *Chronos: Learning the Language of Time Series* (TMLR 2024; `arXiv:2403.07815`) & *Chronos-Bolt* | Abdul Fatir Ansari et al. (2024) | Quantizes scaled time-series values into tokens on T5 encoder-decoder backbones; *Chronos-Bolt* uses patching + direct multi-step quantile output (~250× faster) | Implemented via `ChronosForecaster` (`amazon/chronos-bolt-small`) as the second foundation member of `EnsembleRouter` |
| **Gradient Boosted Decision Trees** | *LightGBM: A Highly Efficient Gradient Boosting Decision Tree* (NeurIPS 2017) | Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, Tie-Yan Liu (2017) | Introduces GOSS (Gradient-based One-Side Sampling) and EFB (Exclusive Feature Bundling) for 20×+ faster tabular training | Powers `LGBMQuantileForecaster` (`Q10/Q50/Q90` pinball objectives across 38 engineered features) and challenger models |
| **Distribution-Free Interval Calibration** | *Conformalized Quantile Regression* (NeurIPS 2019; `arXiv:1905.03222`) | Yaniv Romano, Evan Patterson, Emmanuel J. Candès (2019) | Combines quantile regression's heteroscedastic adaptability with split conformal prediction for finite-sample coverage guarantees | Implemented in `ConformalCalibrator` to adjust `[Q10, Q90]` bounds to target `80%` empirical coverage |
| **Adaptive Streaming Drift Detection** | *Learning from Time-Changing Data with Adaptive Windowing* (SDM 2007) | Albert Bifet, Ricard Gavaldà (2007) | Introduces `ADWIN`/`ADWIN2`, using Hoeffding-bound window splitting to adaptively shrink windows on distribution change | Implemented via `river.drift.ADWIN` inside `MultiSignalDriftDetector` for online WAPE drift tracking |
| **Concept Drift Taxonomy & Adaptation** | *A Survey on Concept Drift Adaptation* (ACM Computing Surveys 46(4), 2014; `DOI:10.1145/2523813`) | João Gama, Indrė Žliobaitė, Albert Bifet, Mykola Pechenizkiy, Abdelhamid Bouchachia (2014) | Formalizes real vs. virtual drift ($P(y\|x)$ vs. $P(x)$), trigger-based vs. continuous forgetting, and prequential evaluation | Guides `MultiSignalDriftDetector` (error drift + PSI/KS covariate shift) and `AdaptationEngine` recency weighting |
| **Additive Feature Attribution (XAI)** | *A Unified Approach to Interpreting Model Predictions* (NeurIPS 2017) | Scott M. Lundberg, Su-In Lee (2017) | Unifies local attribution via game-theoretic Shapley axioms and introduces polynomial-time `TreeSHAP` | Implemented in `explainability_engine.py` (`shap.TreeExplainer`) for exact LightGBM local/global explanations |

### 4.2 Detailed Synthesis of Related Literature

1. **Foundation Time-Series Models (Das et al., 2024; Ansari et al., 2024):**  
   Traditional retail pipelines train bespoke models per store or SKU family, suffering when historical depth is short or regimes shift abruptly. **TimesFM** (Das et al., ICML 2024) demonstrates that a decoder-only Transformer operating over contiguous input patches can achieve strong zero-shot generalization across heterogeneous domains, frequencies, and horizons without task-specific retraining. **Chronos** (Ansari et al., TMLR 2024) complements this paradigm by treating quantized time-series values as tokens in a T5 encoder-decoder vocabulary, while **Chronos-Bolt** eliminates slow autoregressive token sampling by patching context windows and directly emitting multi-step predictive quantiles. In Project F12, combining `TimesFM 2.5 (200M)` and `Chronos-Bolt (Small)` yields architectural diversity (decoder-only patched continuous modeling vs. encoder-decoder patched quantile prediction).

2. **Tabular Quantile Boosting & Exogenous Fusion (Ke et al., 2017):**  
   Zero-shot univariate foundation models capture temporal trend and seasonality well, yet retail demand heavily depends on rich tabular covariates (promotions, store cluster/type, holiday transfers, oil shocks, weather anomalies). **LightGBM** (Ke et al., NeurIPS 2017) scales efficiently to millions of retail rows via GOSS and EFB, and natively supports quantile (`pinball`) loss. F12 pairs a 38-feature `LGBMQuantileForecaster` with a lightweight `CovariateResidualAdapter` that learns residual corrections from promotion, calendar, and $t - 1$ external signals for the foundation models.

3. **Uncertainty Calibration via Conformalized Quantile Regression (Romano et al., 2019):**  
   Raw neural and tree quantile estimates often exhibit under-coverage on out-of-distribution retail regimes. **Conformalized Quantile Regression (CQR)** (Romano et al., NeurIPS 2019) computes nonconformity scores on a holdout calibration split and shifts lower and upper quantiles symmetrically or directionally without distributional assumptions. F12's `ConformalCalibrator` applies directional offsets `(low_offset, high_offset)` to enforce monotonic, non-negative `[Q10, Q50, Q90]` intervals calibrated to `80%` target coverage.

4. **Concept Drift & Continual Adaptation (Bifet & Gavaldà, 2007; Gama et al., 2014):**  
   As formalized by Gama et al. (2014), retail forecasting experiences both *virtual drift* (shifts in covariates $P(x)$ such as oil price or temperature anomalies) and *real concept drift* (changes in $P(y \mid x)$ such as promotional elasticity decay). **ADWIN** (Bifet & Gavaldà, SDM 2007) detects distributional shifts in streaming error metrics without fixing an arbitrary window size. F12 combines `ADWIN` and `Page-Hinkley` on daily WAPE with `PSI` and two-sample `KS` tests on covariates, triggering recency-weighted challenger retraining and shadow-gated promotion.

5. **Explainable Forecasting (Lundberg & Lee, 2017):**  
   High-stakes inventory replenishment requires auditable predictions. **SHAP** (Lundberg & Lee, NeurIPS 2017) establishes unique additive feature attributions satisfying *local accuracy*, *missingness*, and *consistency*, with `TreeSHAP` enabling exact polynomial-time explanations for LightGBM. For foundation models (`TimesFM` and `Chronos`), F12 complements `TreeSHAP` with model-agnostic context occlusion (measuring the marginal impact of recent 7-day level, weekly seasonality, and 28-day trend) plus covariate perturbation through `CovariateResidualAdapter`.

---

## 5. System Architecture

The F12 platform is structured as a closed-loop, self-evolving forecasting and decision system spanning six coupled layers.

```mermaid
flowchart TD
    A["Raw Retail Data (Favorita CSVs)"] --> B["Data Engineering & Aggregation (aggregation.db + Parquet)"]
    C["External Feeds (Open-Meteo Weather, Google Trends, GDELT, Social Webhook)"] --> D["Causal t-1 Signal Engine (external_signals_daily.parquet)"]
    B --> E["Feature & Context Builder (38-Feature Frame + 512d Context)"]
    D --> E

    E --> F1["TimesFM 2.5 (200M)"]
    E --> F2["Chronos-Bolt (Small)"]
    E --> F3["LightGBM Quantile V3 (Q10/Q50/Q90)"]

    F1 --> G["CovariateResidualAdapter (Ridge on 12 Covariates)"]
    F2 --> G
    G --> H["EnsembleRouter (Weighted Quantile Blend)"]
    F3 --> H
    H --> I["ConformalCalibrator (80% CQR Bounds + Monotonicity)"]

    I --> J["Forecast API & Inventory Engine (Safety Stock, ROP, Order-Up-To)"]
    I --> K["Explainability Engine (TreeSHAP + Context/Covariate Occlusion)"]

    I --> L["Monitoring & Drift Detector (ADWIN + Page-Hinkley + PSI/KS)"]
    L -->|Drift Triggered| M["AdaptationEngine (Recency-Weighted Challenger Retrain)"]
    M --> N["Chronological Shadow Gate (WAPE Gain >= 2% & Coverage Guard)"]
    N -->|Pass| O["Auto-Promote to model_registry.json"]
    N -->|Degradation > 5%| P["Auto-Rollback to Previous Model"]
    O --> H
    P --> H

    J --> Q["FastAPI Backend (:8000) + SQLAlchemy (Postgres / SQLite)"]
    K --> Q
    L --> Q
    O --> Q
    Q --> R["React + Recharts 6-Tab Dashboard (:5173 / :3000)"]
```

### 5.1 Data & Multi-Source Demand Signal Integration (`src/data/`, `src/signals/`)
- **Retail Core (`src/data/data_loader.py`, `src/data/aggregate_sales.py`):** Processes the Favorita Grocery Sales dataset (`train.csv`, `test.csv`, `stores.csv`, `items.csv`, `transactions.csv`, `holidays_events.csv`, `oil.csv`) into `data/processed/f12_retail_demand_dataset.parquet` (`2,436,459` rows, `31` columns, `15.15 MB`) and a clean native-typed SQLite `aggregation.db` (`261.68 MB`, zero `BLOB` columns), covering `1,729` valid `(store_nbr, family)` combinations from `2013-01-01` to `2017-08-15`.
- **Causal External Signals (`src/signals/external_signals_pipeline.py`, `src/signals/providers.py`):**
  - `OpenMeteoWeatherProvider`: Historical daily temperature, precipitation, and wind across `22/22` Ecuador cities (`37,136` rows), computing 30-day rolling temperature anomalies and heavy-rain flags (`>= 10.0 mm`).
  - `GoogleTrendsProvider`: Weekly/daily Ecuador retail search interest (`1,683` cached rows).
  - `GDELTNewsMacroProvider` & `SocialSignalProvider`: Modular providers for news tone/volume and live webhook social sentiment (`F12_SOCIAL_SIGNAL_URL`).
  - **Zero-Leakage Guarantee:** `build_lagged_external_features()` applies `.shift(1)` to all weather, news, search, and social signals (`*_lag1`) prior to merging on `(date, city)`.

### 5.2 Foundation & Tabular Forecasting Pipeline (`src/forecasting/`)
- **`TimesFMForecaster` (`src/forecasting/timesfm_forecaster.py`):** Wraps `google/timesfm-2.5-200m-pytorch` (lazy-loaded, CPU/MPS compatible, `max_context=512`, `max_horizon=16`, continuous quantile head, flip invariance, crossing fix, zero-variance guard).
- **`ChronosForecaster` (`src/forecasting/chronos_forecaster.py`):** Wraps `amazon/chronos-bolt-small` via `BaseChronosPipeline`, extracting `[0.1, 0.5, 0.9]` quantiles directly in a single forward pass.
- **`LGBMQuantileForecaster` (`src/forecasting/lgbm_quantile_forecaster.py`):** Trains three LightGBM regressors (`alpha=0.1, 0.5, 0.9`) over `FULL_V3_FEATURES` (`38` features spanning categoricals, calendar encodings, autoregressive lags `lag_1/7/14/28`, rolling means `7d/28d`, `9` exogenous columns, and `8` lagged external signals) with recursive multi-step rollouts up to `16` days.
- **`CovariateResidualAdapter` (`src/forecasting/residual_adapter.py`):** `StandardScaler` + `Ridge(alpha=25.0)` predicting bounded residual adjustments (`[-500, +500]`) from `12` future covariates (`onpromotion`, calendar flags, `has_holiday`, `has_event`, `dcoilwtico`, `weather_temp_anomaly_lag1`, `weather_heavy_rain_lag1`, `news_tone_lag1`, `search_interest_lag1`).
- **`ConformalCalibrator` (`src/forecasting/conformal_calibrator.py`):** Computes directional nonconformity quantiles at level $\min(0.99, (1 - \alpha/2)(1 + 1/n))$ for target coverage $1 - \alpha = 0.80$, adjusting `[Q10, Q90]` and enforcing $0 \le Q_{10} \le Q_{50} \le Q_{90}$.
- **`EnsembleRouter` (`src/forecasting/ensemble_router.py`):** Supports individual inference (`timesfm`, `chronos`, `lightgbm`) or weighted quantile blending (`ensemble`, default weights `0.40 / 0.30 / 0.30`, dynamically updatable via inverse WAPE via `update_weights_from_wape`).

### 5.3 Continual Adaptation Learning Framework (`src/adaptation/`)
- **`MultiSignalDriftDetector` (`src/adaptation/drift_detector.py`):**
  - Error stream monitors: `ADWIN(delta=0.002)` and `PageHinkley(min_instances=5, delta=0.005, threshold=20.0)` over daily WAPE, plus a `rolling_wape_triggered` spike check (`recent_3d >= 1.25 * baseline`).
  - Covariate shift monitors: Quantile-binned `PSI` (threshold `0.20`) and two-sample `KS` test ($\alpha = 0.01$) across `onpromotion`, `dcoilwtico`, `weather_temp_anomaly_lag1`, `weather_precip_sum_lag1`, `news_tone_lag1`, and `search_interest_lag1`.
- **`AdaptationEngine` (`src/adaptation/adaptation_engine.py`):**
  - Retrains `LGBMQuantileForecaster` + `CovariateResidualAdapter` + `ConformalCalibrator` using exponential recency weights.
  - Evaluates the challenger against the incumbent on a chronological holdout (`2017-08-01` to `2017-08-15`).
  - **Shadow Promotion Gate:** Auto-promotes when relative WAPE improvement $\ge$ `promotion_margin` (`2%`) and empirical 80% coverage satisfies quality constraints.
  - **Rollback Safety:** Automatically reverts to `previous_model` in `models/registry/model_registry.json` if post-promotion WAPE degrades beyond `rollback_threshold` (`5%`).
- **`replay_simulator.py`:** Replays historical windows with optional synthetic market shocks (`inject_market_shock=True`) to stress-test drift detection and shadow gating on demand.

### 5.4 Explainability & Inventory Intelligence (`src/explainability/`, `src/inventory/`)
- **Explainability Engine:** Uses `shap.TreeExplainer` on `LightGBM Quantile V3` (`q50`) for exact local feature attributions and pre-/post-drift global SHAP shifts (`get_global_explanations`). For `TimesFM` and `Chronos`, `explain_foundation_context_and_covariates` performs context ablation (recent 7-day level, weekly seasonality, 28-day trend) plus `CovariateResidualAdapter.feature_contributions`.
- **Inventory Engine (`src/inventory/inventory_engine.py`):** Computes risk-aware safety stock using $\max(z \cdot \sigma \sqrt{L},\ (Q_{90} - Q_{50})\sqrt{L})$ (`z = 1.645`, default `lead_time_days = 7`, `review_period_days = 7`), reorder point, order-up-to level, and replenishment priority (`Critical`/`High`, `Reorder`/`Medium`, `Healthy`/`Low`). `inventory_service.py` applies a `low_activity_fallback` profile for the `31` pairs absent from the trailing 90-day window so all `1,729` pairs resolve cleanly.

---

## 6. Repository Architecture

### 6.1 Directory Layout

```text
MAIN/
├── Dockerfile                         # Python 3.12-slim API container image
├── docker-compose.yml                 # 3-service stack: db (postgres:16), api (:8000), frontend (:3000)
├── requirements.txt                   # Core ML, foundation model, API, DB, and test dependencies
├── .env.example                       # Environment template (DB, API key, rate limit, social webhook)
├── README.md                          # Local & Docker setup guide
├── HANDOFF.md                         # Session handoff & environment diagnostics
├── ProjectOverview/                   # Architecture upgrade plan & gap analysis (.md, .pdf, .docx)
├── data/
│   ├── raw/                           # Corporación Favorita Kaggle CSVs + archive
│   ├── processed/                     # f12_retail_demand_dataset.parquet, aggregation.db, external signals
│   └── simulated/                     # Synthetic shock / replay artifacts
├── models/
│   ├── forecasting/                   # lgbm_quantile_v3.pkl, lightgbm_model.pkl
│   ├── adapters/                      # foundation_covariate_adapter.pkl, conformal_calibrator.json
│   ├── adaptation/                    # candidate_lightgbm.pkl
│   └── registry/                      # model_registry.json, adaptation_state.json, adapted .pkl versions
├── monitoring/                        # daily_monitoring_metrics.csv, monitoring plots & logs
├── experiments/                       # Benchmark CSVs (phase2, adaptation, explainability, inventory) & plots
├── notebooks/                         # 01_data_engineering.ipynb .. 10_Final_Demo_and_Results.ipynb
├── reports/                           # Validation, closure, demo, Locust, API perf, & this project report
├── src/
│   ├── data/                          # data_loader.py, aggregate_sales.py
│   ├── signals/                       # providers.py, external_signals_pipeline.py
│   ├── forecasting/                   # base.py, timesfm_forecaster.py, chronos_forecaster.py,
│   │                                  # lgbm_quantile_forecaster.py, residual_adapter.py,
│   │                                  # conformal_calibrator.py, ensemble_router.py
│   ├── adaptation/                    # drift_detector.py, adaptation_engine.py, replay_simulator.py
│   ├── explainability/                # explainability_engine.py
│   ├── inventory/                     # inventory_engine.py
│   ├── db/                            # config.py, models.py, repository.py, seed.py
│   └── api/
│       ├── main.py                    # FastAPI app, lifespan DB init, CORS, rate limiter
│       ├── security.py                # X-API-Key guard & SlidingWindowRateLimiter
│       ├── routes/                    # system, dataset, forecast, inventory, explainability, monitoring, adaptation
│       └── services/                  # Business logic & feature engineering services
├── dashboard/frontend/
│   ├── Dockerfile & nginx.conf        # Production multi-stage Vite build + Nginx reverse proxy
│   ├── vite.config.js                 # Dev server proxy (/api, /health -> 127.0.0.1:8000)
│   ├── src/App.jsx                    # 6-tab React/Tailwind/Recharts dashboard
│   └── dist/                          # Prebuilt production static assets
└── tests/
    ├── test_adaptation_and_quantiles.py
    ├── test_api_and_architecture.py
    ├── test_explainability_engine.py
    ├── test_inventory_engine.py
    └── load/                          # Locust load testing suite
```

### 6.2 Persistence Schema (`src/db/models.py`)

| Table Name | Purpose | Key Columns |
|---|---|---|
| `series_catalog` | Indexed catalog of valid `(store_nbr, family)` series | `store_nbr`, `family`, `city`, `state`, `cluster`, `store_type`, `total_rows`, `active_90d`, `last_sale_date` |
| `forecast_predictions` | Persisted multi-horizon quantile predictions | `store_nbr`, `family`, `forecast_date`, `horizon_step`, `model_id`, `point_forecast`, `q10`, `q50`, `q90`, `onpromotion` |
| `monitoring_metrics` | Daily model accuracy & drift tracking | `date`, `model_id`, `mae`, `rmse`, `wape`, `pinball_loss`, `coverage_80`, `mean_error`, `observations`, `drift_score`, `drift_detected` |
| `adaptation_events` | Audit trail of triggers, shadow gates, promotions, rollbacks | `event_date`, `trigger_type`, `incumbent_model`, `candidate_model`, `incumbent_wape`, `candidate_wape`, `decision`, `promoted` |
| `model_versions` | Versioned model metadata & registry sync | `version_id`, `family`, `artifact_path`, `status`, metrics |

---

## 7. Project Results & Empirical Evaluation

### 7.1 Dataset & Multi-Source Signal Coverage
- **Corporación Favorita Dataset (`data/processed/f12_retail_demand_dataset.parquet`):** `2,436,459` rows, `31` columns, spanning `2013-01-01` to `2017-08-15` across `54` stores and `33` product families (`1,729` valid store × family pairs; `1,698` active in trailing 90 days + `31` `low_activity_fallback` pairs).
- **External Signals (`data/processed/external_signals_metadata.json`):**
  - **Open-Meteo Weather:** `available` — `37,136` real historical rows across `22/22` Ecuador cities (`2013-01-01` to `2017-08-15`).
  - **Google Trends (`pytrends`):** `available_cached` — `1,683` real historical Ecuador retail search rows (`2013-01-06` to `2017-08-15`).
  - **GDELT News/Macro:** `unavailable` (`0` rows; batch query triggered `HTTP 429 Too Many Requests`).
  - **Social Signal Provider:** `not_configured` (`0` rows; pluggable live webhook via `F12_SOCIAL_SIGNAL_URL`).

### 7.2 Forecasting Model Benchmarks

#### A. 100-Series Foundation vs. Tabular Benchmark (`experiments/phase2_100_series_metrics.csv` & `reports/final_model_performance_comparison.csv`)

| Model | Protocol / Sample | MAE | RMSE | WAPE (%) | Relative Note |
|---|---|---:|---:|---:|---|
| **Seasonal Naive** | 100-series sample | `58.59` | `190.81` | `15.93%` | Baseline |
| **LightGBM (Phase 2)** | 100-series sample | `54.09` | `170.56` | `14.71%` | `-1.22 pp` vs. Naive |
| **TimesFM 2.5 (200M)** | 100-series sample (zero-shot) | **`47.15`** | **`164.31`** | **`12.82%`** | **Lowest error (`-3.11 pp` vs. Naive)** |
| **LightGBM V1** | Separate 16-day one-step-ahead | `76.61` | `235.29` | `14.87%` | 17 features, 129 trees |
| **LightGBM V2** | Separate 16-day one-step-ahead | `70.79` | `218.99` | `13.74%` | 21 features, 520 trees (`+7.60%` rel. gain over V1) |

*(Note: As disclosed in `reports/notebook_10_final_demo_report.md`, the 100-series TimesFM sample and the V1/V2 one-step-ahead LightGBM comparison used separate protocols rather than a unified 4-model benchmark.)*

#### B. Autonomous Quantile Adaptation & Shadow Promotion (`models/registry/model_registry.json`)
Under the upgraded V3 continual adaptation pipeline evaluated over `2017-08-01` to `2017-08-15` (one-step-ahead):
- **Active Promoted Model:** `lgbm_quantile_adapted_20261209_205525`
- **WAPE:** `16.4322%` (vs. `20.38%` pre-adaptation baseline — **`+19.36%` relative WAPE improvement** under the shadow gate)
- **MAE:** `99.8928`
- **Mean Pinball Loss:** `32.0723`
- **Empirical 80% Coverage (`[Q10, Q90]`):** `78.78%`
- **Controlled Rollback Check (`reports/notebook_09_system_validation_report.md`):** Verified live registry rollback from `v2_candidate_lightgbm` (`5.6599`) to `v1_incumbent_lightgbm` (`6.7798`) and restoration back to `v2_candidate_lightgbm` (`5.6599`).

### 7.3 Monitoring, Explainability & Inventory Outputs
- **Monitoring (`monitoring/daily_monitoring_metrics.csv` & `/api/v1/monitoring/summary`):** Across `16` monitored days (`2017-07-15` to `2017-07-30`, `100` observations/day), mean WAPE is `12.91%` (daily range `9.28%` on `2017-07-23` to `19.53%` on `2017-07-28`), with rolling MAE drift triggers logged on `2017-07-29` (`62.88` 3d MAE) and `2017-07-30` (`67.28` 3d MAE) in `experiments/adaptation/adaptation_trigger_log.csv`.
- **Explainability (`experiments/explainability/shap_global_importance.csv`):** Top global SHAP drivers by mean `|SHAP|` are `lag_7` (`212.06`), `rolling_mean_7` (`187.88`), `lag_1` (`167.69`), `lag_14` (`31.11`), `lag_28` (`19.48`), `day_of_week` (`18.59`), `rolling_mean_28` (`11.32`), `family` (`10.75`), and `onpromotion` (`7.66`). Local forecast and SHAP predictions matched identically (`5.659915951808318` vs. `5.659915951808318`).
- **Inventory Intelligence (`experiments/inventory/inventory_summary.csv`):** Across `1,698` active 90-day profiles: `35` **Critical** (`High` priority, `797` units), `699` **Reorder** (`Medium` priority, `3,255,005` units), and `964` **Healthy** (`Low` priority, `2,202,051` units); the `/api/v1/inventory/recommendation` service extends coverage to all `1,729` pairs via `low_activity_fallback`.

### 7.4 Automated Tests, Load Benchmarking & Live Execution Verification
- **Automated `pytest` Suite (`tests/`):** Executed in the local Python 3.12 environment (`~/.cache/f12_venv/bin/pytest tests -v` with `OMP_NUM_THREADS=1`, `KMP_DUPLICATE_LIB_OK=TRUE`, `HF_HUB_DISABLE_XET=1`): **15 passed, 1 warning in 24.14s** (`test_adaptation_and_quantiles.py`, `test_api_and_architecture.py`, `test_explainability_engine.py`, `test_inventory_engine.py`).
- **Locust Load Test (`reports/locust_load_test_stats.csv`):** `40` aggregated requests across `7` endpoints completed with **`0` failures (`0.0%` error rate)**; fast metadata/monitoring routes averaged `223–403 ms`, LightGBM forecast averaged `1.13 s`, while synchronous CPU ensemble `/api/v1/inventory/recommendation` averaged `13.25 s` (median `13.0 s`).
- **Live End-to-End Stack Verification (Current Session):** FastAPI (`127.0.0.1:8000`) and the React dashboard (`http://localhost:5173`) passed `14/14` live HTTP `200` checks, including live `ensemble_champion` quantile inference for `Store 1 / GROCERY I` (`2017-08-16`): `Q10 = 2286.66`, `Q50 = 2744.27`, `Q90 = 3164.43`.

---

## 8. Known Limitations & Future Roadmap

Based on `ProjectOverview/F12_Project_Status_and_Gap_Analysis.md` and current runtime verification, five technical gaps remain open for future hardening:

1. **Covariate Residual Adapter Scaling Mismatch:** `CovariateResidualAdapter` currently trains a single global `Ridge` model on raw-unit residuals across both high-volume (`GROCERY I`, ~4,000 units/day) and low-volume (`AUTOMOTIVE`, ~4 units/day) series, which can over-adjust low-volume foundation forecasts. *Planned fix:* switch to scale-normalized or log-space residuals ($\log(1+y) - \log(1+\hat{y})$) fitted against out-of-sample foundation residuals.
2. **Unified Controlled 4-Model Benchmark:** Consolidate `TimesFM 2.5`, `Chronos-Bolt`, `LightGBM Quantile V3`, and `EnsembleRouter` onto a single stratified out-of-sample test window (`WAPE`, `MAE`, `Pinball Loss`, `80% Coverage`).
3. **Synchronous Inventory Endpoint Latency (`13.25 s`):** Pre-compute and cache `Q50/Q90` forecasts in `forecast_predictions` so `/api/v1/inventory/recommendation` responds in `< 50 ms` instead of running both 200M-parameter foundation models synchronously per request.
4. **GDELT / Social Signals & Automated Background Loop:** Add rate-limit-aware GDELT + World Bank/Wikimedia macro feeds, configure a live `F12_SOCIAL_SIGNAL_URL` feed if desired, switch `monitoring_service.py` from static CSV reads to live `MonitoringMetric` DB queries, and add an optional background scheduler for periodic autonomous `AdaptationEngine` cycles.
5. **Environment Portability:** Docker builds in this local environment require trusted `auth.docker.io` TLS certificates, and `dashboard/frontend/node_modules` should be rebuilt with `npm ci` on ARM64 macOS when modifying frontend source files.

---

## 9. References

1. **Das, A., Kong, W., Sen, R., & Zhou, Y. (2024).** *A decoder-only foundation model for time-series forecasting* (TimesFM). Proceedings of the 41st International Conference on Machine Learning (ICML 2024), PMLR Vol. 235, pp. 10148–10167. [arXiv:2310.10688](https://arxiv.org/abs/2310.10688)
2. **Ansari, A. F., Stella, L., Turkmen, C., Zhang, X., Mercado, P., Shen, H., Shchur, O., Rangapuram, S. S., Arango, S. P., Kapoor, S., Zschiegner, J., Maddix, D. C., Wang, H., Mahoney, M. W., Torkkola, K., Wilson, A. G., Bohlke-Schneider, M., & Wang, Y. (2024).** *Chronos: Learning the Language of Time Series* (and Chronos-Bolt). Transactions on Machine Learning Research (TMLR). [arXiv:2403.07815](https://arxiv.org/abs/2403.07815)
3. **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. Advances in Neural Information Processing Systems (NeurIPS 2017), Vol. 30.
4. **Romano, Y., Patterson, E., & Candès, E. J. (2019).** *Conformalized Quantile Regression*. Advances in Neural Information Processing Systems (NeurIPS 2019), Vol. 32. [arXiv:1905.03222](https://arxiv.org/abs/1905.03222)
5. **Bifet, A., & Gavaldà, R. (2007).** *Learning from Time-Changing Data with Adaptive Windowing* (ADWIN). Proceedings of the 2007 SIAM International Conference on Data Mining (SDM 2007), pp. 443–448.
6. **Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014).** *A Survey on Concept Drift Adaptation*. ACM Computing Surveys, 46(4), Article 44. [doi:10.1145/2523813](https://doi.org/10.1145/2523813)
7. **Lundberg, S. M., & Lee, S.-I. (2017).** *A Unified Approach to Interpreting Model Predictions* (SHAP / TreeSHAP). Advances in Neural Information Processing Systems (NeurIPS 2017), Vol. 30.

## 5. December Closed-Day Fix (`experiments/p6_panel_v3_closed_days.csv` & `p6_champion_reselect.csv`)
- Inferring recurring closed dates (`01-01`, `12-25`) into `is_closed_future` and adding holiday-distance features (`days_to_holiday`, `days_since_holiday`, `holiday_window`, `is_dec24`, `is_dec31`) eliminates holiday-window overshoot on the `2016-12-06` fold.

## 6. Foundation Model Experiments (`p6_chronos_ft.csv`, `p6_timesfm_covariates.csv`, `p6_walmart_backtest.csv`)
- **Chronos-Bolt & TimesFM 2.5**: Zero-shot TimesFM 2.5 (`timesfm-2.5-200m-zs`) achieved `0.02562` WQL and `7.75%` WAPE on the sealed Walmart weekly (`W-FRI`) holdout (`2012-07-27`), demonstrating strong cross-dataset generalization without fine-tuning.
- **Walmart Leakage Prevention**: Exogenous signals (`Temperature`, `Fuel_Price`, `CPI`, `Unemployment`) are strictly classified as `past_observed` in `DatasetSpec("walmart")`, while `IsHoliday` and `MarkDown1..5` are `known_future`.

## 7. Final v3 §2 Gate Scorecard
| Gate | Status | Notes |
|---|---|---|
| Favorita Holdout (`ensemble-v1`) | **PASS** | WQL `0.04652`, WAPE `13.75%`, Cov80 `80.12%` |
| Walmart Holdout (`timesfm-2.5-200m-zs`) | **PASS** | WQL `0.02562`, WAPE `7.75%`, 5x WMAE `$1,127.08` |
| Zero-Torch Serving & Contracts | **PASS** | `tests/api/test_no_torch.py` + `tests/contracts/` green |
| M5 Subset Stretch | **SKIPPED** | `DatasetSpec("m5_subset")` defined; full ingestion out of scope |
