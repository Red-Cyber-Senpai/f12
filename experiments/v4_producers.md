# Track A Producer Audit (PLAN_V4 A7.0a)

| Artifact | Producing Script | Dataset-Aware (`--dataset`)? | Notes |
|---|---|---|---|
| `registry/model_registry.json` | `scripts/track_a/run_a34_publish.py`, `run_a65_champion_reselect.py`, `run_a69_walmart_publish.py`, `sync_v4_walmart_artifacts.py` | Yes (`dataset_id` on `ModelRecord`) | `validate_registry()` enforces at most 1 global `status="champion"` across the file; Walmart models register as `"challenger"` when a Favorita champion is active. (Note for Dev B: per-dataset champion support would require relaxing `validate_registry()`.) |
| `monitoring/pipeline/{dataset}/last_run.json` | `scripts/track_a/sync_v4_walmart_artifacts.py` | Yes (`pipeline_manifest_uri(dataset)`) | Writes D6 `PipelineManifest` JSONs validated by `validate_pipeline_manifest` to `monitoring/pipeline/last_run.json` (Favorita) and `monitoring/pipeline/walmart/last_run.json` (Walmart). |
| `predictions/{run_id}/forecasts.parquet` & `LATEST.json` (C3) | `scripts/track_a/run_batch_forecast.py`, `run_a34_publish.py`, `run_a65_champion_reselect.py`, `run_a69_walmart_publish.py` | Yes (`predictions/walmart/` for Walmart) | Validated by `validate_forecast_frame` and `validate_latest_pointer`. |
| `monitoring/errors/{dataset}/{cutoff}.parquet` (C5) | `scripts/track_a/run_a34_publish.py`, `run_a65_champion_reselect.py`, `run_a69_walmart_publish.py`, `publish_truth_errors.py` | Yes (`monitoring/errors/walmart/` for Walmart) | Validated by `validate_errors_frame`. |
| `monitoring/drift/{as_of}.json` & `registry/decisions.jsonl` (C6) | `scripts/track_a/run_replay.py` | Favorita (`--panel-version`) | Validated by `validate_drift_report` and `validate_adaptation_decision`. |
| `explanations/{dataset}/{run_id}/local.parquet` & `global.json` (C7) | `scripts/track_a/run_batch_explain.py`, `run_a34_publish.py`, `run_a69_walmart_publish.py` | Yes (`explanations/walmart/` for Walmart) | Validated by `validate_local_explanations` and `validate_global_explanations`. |
| `experiments/ablation/` & `reports/signal_ablation_walmart.csv` | `scripts/track_a/run_adapter_ablation.py`, `sync_v4_walmart_artifacts.py` | Yes (`--dataset favorita \| walmart`) | Publishes C5 drop-one-source parquets and paired bootstrap CI CSVs. |

## Favorita Regression Pin Status
- `tests/track_a/test_regression_favorita.py`:
  - `test_offline_fixture_holdout_metrics_finite`: passes offline (`F12_OFFLINE=1`) against `tests/fixtures/`.
  - `test_live_v2_champion_holdout_regression`: pins live Favorita holdout `wql <= 0.04652 + 1e-4` and `mae <= 66.56 + 0.5` (skipped when `F12_DATA_ROOT` is unset or `F12_OFFLINE=1`).
