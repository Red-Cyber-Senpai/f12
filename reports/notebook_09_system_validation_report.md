# F12 — System Validation and Testing Report

## 1. Purpose

Notebook 09 validates the integrated F12 Self-Evolving Retail Demand Forecasting
system, including its forecasting, inventory, explainability, monitoring,
adaptation, backend, frontend proxy, and model lifecycle components.

## 2. Project Integrity and Unit Tests

- Required project files: 12/12 present.
- Python environment: Python 3.13.18.
- Existing pytest tests: 3/3 passed.
- Forecasting validation checks: 5/5 passed.
- Model registry and artifact checks: 4/4 passed.

## 3. Forecasting API Validation

Seven API validation cases passed:

- Valid promotion value 0: HTTP 200.
- Valid promotion value 1: HTTP 200.
- Invalid promotion value -1: HTTP 422.
- Invalid promotion value 2: HTTP 422.
- Unknown store/product-family combination: HTTP 404.
- Invalid forecast date: HTTP 400.
- Missing required parameter: HTTP 422.

The forecast route now constrains `onpromotion` to values from 0 through 1.

## 4. Explainability Validation

Five explainability API edge checks passed:

- Explainability status.
- Valid local SHAP explanation.
- Invalid store/family combination.
- Missing required parameters.
- Global SHAP explanation.

Forecast and local SHAP predictions were identical:
5.659915951808318.

## 5. Inventory API Validation

The inventory recommendation endpoint returned HTTP 200 for a valid
Store 1 / AUTOMOTIVE request. An invalid store/family combination
was rejected with HTTP 404.

Example recommendation:
- Average daily demand: 4.4444
- Safety stock: 14
- Reorder point: 45
- Order-up-to level: 82
- Simulated stock position: 18
- Recommended order quantity: 64
- Recommendation status: Reorder

Inventory stock position and lead-time inputs are based on project
assumptions/simulation, not verified live inventory records.

## 6. Adaptation API Validation

Four adaptation API checks passed.

The API exposes incumbent/candidate information, drift triggers,
evaluation metrics, and model comparison.

The adaptation module remains experimental:
- Automatic retraining: not enabled.
- Candidate evaluation and promotion: validated for the recorded
  one-step-ahead evaluation period.
- The project does not claim a fully autonomous continual-learning loop.

Recorded candidate versus incumbent results for 2017-08-01 to 2017-08-15:

| Metric | Incumbent V1 | Candidate V2 |
|---|---:|---:|
| MAE | 76.612849 | 70.789142 |
| RMSE | 235.285848 | 218.994335 |
| WAPE | 14.868656% | 13.738419% |

These results apply to the recorded evaluation protocol and period.

## 7. Cross-Module Integration

Seven cross-module checks passed:

- System status.
- Forecast prediction.
- Local SHAP explanation.
- Inventory recommendation.
- Monitoring summary.
- Adaptation status.
- Forecast/SHAP prediction consistency.

All six tested backend module endpoints returned HTTP 200.

## 8. Model Lifecycle and Rollback

A controlled rollback test was completed.

- Original active model: `v2_candidate_lightgbm`.
- Temporary rollback to `v1_incumbent_lightgbm`: successful.
- V1 prediction: 6.779755072455965.
- Original registry restored: successful.
- V2 reactivated: successful.
- Restored V2 prediction: 5.659915951808318.
- Final registry active model: `v2_candidate_lightgbm`.

The original registry backup is stored at:
`reports/model_registry_pre_rollback_backup.json`.

## 9. API Performance

Ten requests were measured for each endpoint in Google Colab.

| Endpoint | Mean (ms) | Median (ms) |
|---|---:|---:|
| System status | 1.73 | 1.69 |
| Forecast prediction | 195.60 | 133.47 |
| Inventory recommendation | 786.14 | 674.36 |
| Monitoring summary | 3.23 | 3.16 |
| Adaptation status | 2.96 | 2.92 |

All 50 requests succeeded.

Inventory recommendation was the slowest measured endpoint.
These are Colab development-environment measurements, not production
load or scalability benchmarks.

Detailed measurements:
`reports/api_performance_results.csv`.

## 10. Frontend Integration

- Required frontend source files: present.
- Vite development server: started.
- Frontend root page: HTTP 200.
- Google Colab proxy URL: generated.
- Dashboard Overview: visually confirmed in browser.
- Backend integration indicator: Connected.
- Frontend-to-backend proxy tests: 6/6 passed.

The six proxy-tested modules were System, Forecasting, Inventory,
Explainability, Monitoring, and Adaptation.

The Overview page was visually inspected. Independent visual
verification of every dashboard tab remains outstanding.

## 11. Known Limitations and Outstanding Work

1. External social, search, weather, and news signals are not integrated.
2. TimesFM evaluation was experimental; it is not the active deployed model.
3. Quantile forecasts (Q10, Q50, Q90) are not implemented.
4. Automatic continual retraining is not implemented.
5. Adaptation is experimental rather than a fully autonomous loop.
6. Inventory stock position and procurement inputs use assumptions
   and simulated values.
7. Some dashboard metrics and visualizations remain illustrative.
8. PostgreSQL persistence is not implemented.
9. SQLite aggregation database contains BLOB-typed values for
   `store_nbr` and `onpromotion`; active services use the processed
   Parquet dataset instead.
10. Production-scale load, security, and deployment testing remain
    outside this validation phase.

## 12. Conclusion

The tested F12 backend modules, forecasting and explainability
consistency, API validation, model rollback/restoration, and
frontend proxy integration passed their recorded checks.

The active model was restored to V2. The frontend Overview page
was visually confirmed, and all six module API routes passed
proxy integration tests.

The project is suitable for continued demonstration and evaluation
within the tested Google Colab environment. Experimental modules,
simulated inventory inputs, illustrative dashboard elements, and
the limitations listed above should be disclosed during presentation.
