# V4 Regression Report (`reports/V4_REGRESSION.md`)

**Task:** `B7.14` (Phase 4)  
**Comparison:** `v4-baseline` → current `HEAD`

## Track B Summary (Phases 0–3)
- **Phase 0 (`B7.0a`–`B7.0d`):** Completed read-only chart forensics, artifact/metric audit (`scripts/track_b/audit_artifacts.py`, `reports/v4_artifact_matrix.csv`), hard-code scan, and gitleaks check (`0` findings) in `reports/V4_AUDIT.md`.
- **Phase 1 (`B7.1`–`B7.3`):** Built shared chart layer (`ChartFrame`, `chartTheme`, `TimeSeriesTooltip`, `ForecastChart`, `normalizeForecastResponse`), migrated `ForecastExplorer`, `InventoryPage`, and `SignalsPage`, deleted `FanChart.jsx`, and fixed weekly horizon/history assumptions.
- **Phase 2 (`J7.2`, `B7.4`–`B7.7`):** Added additive v4 contracts (`MetricEntry`, `MetricPayload`, `AvailabilityEnvelope`, `pipeline_manifest_uri`), canonical `src/evaluation/metric_registry.py`, API availability envelopes, `lead_time_periods`, and `make audit`.
- **Phase 3 (`B7.8`–`B7.13`, `J7.3`):** Added `tokens.css`, base UI primitives (`AppShell`, `DatasetSwitch`, `FilterBar`, `StatusBadge`, `DataTable`, `StateViews`, `MetricCard`, `MetricStrip`), `?view=ui-kit`, URL state persistence, page migrations, and `docs/UI_REVIEW.md`.

## Track B Verification
- `tests/e2e/test_v4_cross_dataset.py`: verifies `favorita` & `walmart` route parity, `wmae` `not_applicable` on `favorita`, `unavailable` envelope on `walmart` models, and zero hardcoded report literals (`0.04652`, `66.56`, `1077.30`).
- `tests/api/test_no_torch.py`: zero `torch`/`timesfm`/`chronos` imports in API.
- **Open Track B regressions:** **0**.

## Dev A Sign-Off (`A7.5` / `A7.6` Placeholder)
- [ ] `A7.5` — Live `F12_DATA_ROOT` multi-dataset artifact parity verified.
- [ ] `A7.6` — Playwright UI hover & visual regression suite (`tests/ui/charts.spec.ts`) green.
