
# F12 — Final Demonstration Results

Generated: 2026-12-08 17:37

## 1. Forecasting Model Comparison

| Model          |     MAE |    RMSE |   WAPE (%) |
|:---------------|--------:|--------:|-----------:|
| Seasonal Naive | 58.5892 | 190.812 |    15.9337 |
| LightGBM V1    | 76.6128 | 235.286 |    14.8687 |
| LightGBM V2    | 70.7891 | 218.994 |    13.7384 |
| TimesFM 2.5    | 47.1457 | 164.306 |    12.8216 |

TimesFM 2.5 recorded the lowest MAE and WAPE in the
previously conducted experimental evaluation.

LightGBM V2 improved WAPE by approximately 7.60%
compared with LightGBM V1 in the adaptation evaluation.

Note: TimesFM was evaluated on a 100-series sample.
The LightGBM V1/V2 comparison used a separate
one-step-ahead evaluation. These are not a perfectly
controlled four-model benchmark.

## 2. Adaptation Demonstration

- Adaptation status: Experimental
- Drift triggers recorded: 2
- Automatic retraining: Disabled
- Candidate evaluation: Completed
- Candidate decision: Accepted experimentally
- Candidate WAPE: 13.7384%
- Incumbent WAPE: 14.8687%
- Relative WAPE improvement: Approximately 7.60%

## 3. Forecast Demonstration

- Store: 1
- Product family: AUTOMOTIVE
- Forecast date: 2017-08-16
- Predicted demand: 5.6599

## 4. Inventory Demonstration

- Safety stock: 14
- Reorder point: 45
- Order-up-to level: 82
- Simulated stock on hand: 18
- Recommended order quantity: 64
- Inventory status: Reorder

Inventory values use the project's configured assumptions
and simulated stock position.

## 5. Explainability Demonstration

- Local SHAP explanation: Completed
- Global feature importance: Retrieved
- Forecast and explanation prediction consistency: Verified

## 6. Implementation Limitations

- Automatic model retraining is not implemented.
- External social, search, weather and news signals are absent.
- Quantile forecasting is not implemented.
- TimesFM remains experimentally evaluated, not deployed
  as the active forecasting model.
- Some dashboard visualizations and metrics remain illustrative.
- Inventory recommendations rely on assumed lead times,
  service levels and simulated stock positions.
