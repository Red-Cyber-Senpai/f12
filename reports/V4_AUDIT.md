# V4 Phase 0 Audit Report (`reports/V4_AUDIT.md`)

**Branch:** `b/b7-0-phase0-audit`  
**Scope:** Read-only Phase 0 audit (`B7.0a`, `B7.0b`, `B7.0c`, `B7.0d`) — no app/API/chart/contract implementation code modified.

---

## 1. B7.0a — Chart Forensics

### Chart Library & Version
- **Library:** `recharts` `^3.11.3` (`dashboard/frontend/package.json:17`)

### Chart Components Inventory
| Component | File | Recharts Primitives | Tooltip / Cursor / ReferenceLine / Overlay |
|---|---|---|---|
| `FanChart` | `dashboard/frontend/src/components/FanChart.jsx:14-88` | `ComposedChart`, `Area`, `Line`, `ReferenceLine`, `ResponsiveContainer`, `Tooltip`, `XAxis`, `YAxis` | `<Tooltip contentStyle={...} />` (`FanChart.jsx:44-51`); `<ReferenceLine x={cutoff} ... />` (`FanChart.jsx:52-59`); 3 series (`band` Area, `actual` Line, `q50` Line) each with default `activeDot` |
| `SignalChart` | `dashboard/frontend/src/pages/SignalsPage.jsx:19-45` | `LineChart`, `Line`, `ResponsiveContainer`, `Tooltip`, `XAxis`, `YAxis` | `<Tooltip contentStyle={...} />` (`SignalsPage.jsx:31-38`); 1 `Line` series |

*(No other files in `dashboard/frontend/src/` import `recharts`.)*

### Hypothesis Evaluation (H-A1 through H-A6)
| ID | Hypothesis | Verdict | Evidence (`file:line`) |
|---|---|---|---|
| H-A1 | Built-in tooltip cursor + hand-added custom crosshair/connector | **REFUTED** | Only Recharts `<Tooltip>` is used (`FanChart.jsx:44`, `SignalsPage.jsx:31`). No custom crosshair or connector exists. |
| H-A2 | Multiple series per chart each render active dots/hover guides + separate connector `Line` | **PARTIALLY VERIFIED** (active dots) / **REFUTED** (connector) | `FanChart.jsx:60-83` renders 3 series (`Area`, `Line`, `Line`) without `activeDot={false}`, so hovering renders multiple active dots. `grep` for `connector\|boundary\|annotation` in `dashboard/frontend/src/` returned 0 hits. |
| H-A3 | `ReferenceLine`/`ReferenceArea` + custom SVG overlay (`Customized` / `position: absolute`) leaking mouse events | **REFUTED** | `FanChart.jsx:52-59` has one `<ReferenceLine x={cutoff} />`. No `ReferenceArea`, `Customized`, or `position: absolute` overlay exists. |
| H-A4 | Shared `syncId` between charts | **REFUTED** | `grep` for `syncId` in `dashboard/frontend/src/` returned 0 hits. |
| H-A5 | Global CSS overrides `.recharts-*` or `svg line` | **REFUTED** | `grep` for `recharts\|svg` in `dashboard/frontend/src/*.css` returned 0 hits. |
| H-A6 | Weekly data (Walmart) fed through daily-tuned logic | **VERIFIED** | `ForecastExplorer.jsx:30` hard-codes `history_days: 90`; `ForecastExplorer.jsx:88` hard-codes `{data.forecast.length}d` (shows `13d` for Walmart's 13-week horizon); `FanChart.jsx:15-27` concatenates `history` and `forecast` with no shared join point (`actual` vs `q50` gap at cutoff) and `ReferenceLine x={cutoff}` requires exact string match. |

### Verified Root Causes of Hover & Cutoff Artifacts
1. **Multi-series default `activeDot`** in `FanChart.jsx:60-83` (3 series each render hover dots).
2. **Disjoint `history` / `forecast` arrays** in `FanChart.jsx:15-27` (no shared cutoff point or `connectNulls`, creating a visual gap).
3. **Daily-tuned UI assumptions** in `ForecastExplorer.jsx:30,88` (`history_days: 90`, `{data.forecast.length}d`).

---

## 2. B7.0b — Pipeline & Artifact Trace

### Environment & Audit Script
- Created `scripts/track_b/audit_artifacts.py` supporting both live `F12_DATA_ROOT` and `F12_OFFLINE=1`.
- In this environment `F12_DATA_ROOT` is unset (no external volume mounted); `F12_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/track_b/audit_artifacts.py` wrote **18 rows** to `reports/v4_artifact_matrix.csv` (`ok=6/18`).

### Key Artifact & Schema Findings
1. **C5 Error Parquet Columns** (verified on offline fixtures):
   - Favorita (`tests/fixtures/monitoring/errors/2017-07-18.parquet`, 168 rows): `['series_id', 'cutoff', 'date', 'horizon_step', 'model_name', 'model_version', 'q10', 'q50', 'q90', 'mean', 'y', 'ae', 'wql', 'abs_y', 'pinball_mean', 'smape_term', 'covered_80', 'dataset_id', 'weight']`.
   - Walmart (`tests/fixtures/monitoring/errors/walmart/2012-07-27.parquet`, 39 rows): identical 19 columns.
2. **Model Registry (`registry/model_registry.json`)**:
   - Offline fixture `tests/fixtures/registry/model_registry.json` has 2 models, both missing `dataset_id` (defaulting to `"favorita"` in `src/api/services/storage_reader.py:129,383`).
   - Consequently, `/api/v1/models?dataset=walmart` returns `empty_for_dataset`.
3. **Pipeline Manifest (`monitoring/pipeline/last_run.json`)**:
   - `src/api/services/storage_reader.py:145,547` reads `f12://monitoring/pipeline/last_run.json` (not dataset-scoped). Walmart has no `monitoring/pipeline/walmart/last_run.json`.
4. **Signal Ablation (`experiments/ablation/`)**:
   - `src/api/services/storage_reader.py:579` expects `signal_ablation_walmart.csv` for Walmart vs `signal_ablation_v2.csv` for Favorita; neither is present in offline fixtures.

### Metric Availability Matrix (`dataset x metric x scope x page`)
| Dataset | Metric | Scope | Page | Status | Gap Layer |
|---|---|---|---|---|---|
| `favorita` | MAE, WAPE, WQL | `latest_run` / `selection` | ForecastExplorer, Monitoring | `ok` (live) | — |
| `favorita` | sMAPE, Coverage 80%, Bias | `latest_run` | Monitoring | `ok` (live) | — |
| `favorita` | WMAE | `latest_run` | Monitoring | `not_applicable` | Evaluation (Walmart-only metric) |
| `walmart` | MAE, WAPE, WQL, sMAPE, Coverage 80% | `latest_run` | Monitoring | `ok` (columns present in C5) | — |
| `walmart` | WMAE | `latest_run` | Monitoring | `partial` | Evaluation / API contract (weight column exists; explicit status envelope missing) |
| `walmart` | MASE | `latest_run` / `backtest_mean` | Monitoring | `unavailable` | Evaluation / Artifact generation (`scale` column absent from C5 parquet) |
| `walmart` | Registry metrics | `registry` | Models | `unavailable` | Artifact generation (A) + API filter (B) |
| `walmart` | Pipeline manifest | `latest_run` | Monitoring | `unavailable` | Contract / Artifact path (`last_run.json` not dataset-scoped) |
| `walmart` | Signal ablation | `ablation` | Signals | `unavailable` | Artifact generation (`signal_ablation_walmart.csv` missing) |

---

## 3. B7.0c — Hard-Code Scan (`28`, `90`, `2017-07`, `favorita`)

Representative hits from `grep -rnE "28|90|2017-07|favorita" src/api/ dashboard/frontend/src/`:
- `src/api/routes/v1.py:32,44,57,71,82,95,126,134,143,174,191` — `dataset: str = Query(default="favorita")`
- `src/api/routes/v1.py:56,206` — `history_days: int = Query(default=90, ...)` / `days: int = Query(default=90, ...)`
- `src/api/routes/inventory.py:17,35` — `lead_time_days: int = Query(default=7, ge=1, le=28)` (daily lead time assumption)
- `src/api/routes/inventory.py:19,36` — `dataset: str = Query(default="favorita")`
- `src/api/services/feature_engineering.py:65,98,101` — `len(history) < 28`, `lag_28`, `rolling_mean_28`
- `src/api/services/forecast_service.py:88` — `tail(28)`
- `src/api/services/explainability_service.py:55` — `len(history) < 28`
- `src/api/services/storage_reader.py:129,134,383,387` — `m.get("dataset_id", "favorita") == dataset`
- `dashboard/frontend/src/pages/ForecastExplorer.jsx:12,30,88` — `dataset = "favorita"`, `history_days: 90`, `{data.forecast.length}d`
- `dashboard/frontend/src/pages/SignalsPage.jsx:47,61` — `dataset = "favorita"`, `getSeriesSignals(selectedSeries, 90, dataset)`
- `dashboard/frontend/src/pages/InventoryPage.jsx:11,12` — `dataset = "favorita"`, `maxLead = datasetSpec?.horizon || 28`
- `dashboard/frontend/src/pages/ExplainabilityPage.jsx:7`, `MonitoringPage.jsx:21`, `ModelsPage.jsx:4` — `dataset = "favorita"`

---

## 4. B7.0d — Gitleaks Summary

- Checked `/tmp/gitleaks_v4.json` (3 bytes: `[]`).
- **Finding count:** **0** secrets detected.
- **Triage:** Clean; no secrets to rotate or allowlist.
