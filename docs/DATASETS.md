# F12 Multi-Dataset Guide (`docs/DATASETS.md`)

Datasets are kept **strictly separate** (never merged into one panel) and addressed via `DatasetSpec` (`src/contracts/dataset.py`) and per-dataset `f12://` paths.

| Dataset | Role | Frequency | Horizon | Seasonality | Primary Signals |
|---|---|---|---|---|---|
| `favorita` | Primary | Daily (`D`) | 28 days | 7 | Calendar, closed-day, promo, oil, transactions, weather, 33-family trends |
| `walmart` | Secondary | Weekly (`W-FRI`) | 13 weeks | 52 | Holiday (5x WMAE weight), MarkDown1–5, temp, fuel, CPI, unemployment |
| `m5_subset` | Stretch | Daily (`D`) | 28 days | 7 | Calendar, SNAP, sell_price (no WRMSSE/leaderboard claims) |

## Leakage Prevention (Walmart)

- `Temperature`, `Fuel_Price`, `CPI`, and `Unemployment` are classified as `past_observed` (never `known_future`) so future macro/weather values never leak into forecasts.
- Negative `Weekly_Sales` returns are clipped to `0.0` (matching Favorita).
