# F12 Handoff & Sign-Off (`HANDOFF.md`)

## Track B Status: Complete (v3 Final Lock)

- **Contracts**: `src/contracts/` locked (D1–D7, `DatasetSpec`, `PipelineManifest`, `MonitoringErrorsByTierResponse`, `MonitoringErrorsByLevelResponse`).
- **Final Sealed Holdout**:
  - **Favorita** (`ensemble-v1`, `2017-07-18`): WQL `0.04652`, WAPE `13.75%`, MAE `66.56`, Cov80 `80.12%`.
  - **Walmart** (`timesfm-2.5-200m-zs`, `2012-07-27`): WQL `0.02562`, WAPE `7.75%`, MAE `$1,077.30`, Cov80 `86.97%`, 5x Holiday WMAE `$1,127.08`.
- **API & Dashboard**: Zero-torch FastAPI `/api/v1/*` with `(path, mtime_ns, size)` caching, `?dataset=` switching, 6-tab React/Vite dashboard, Docker/Compose packaging, E2E demo tests, and Locust load test.

## Verification
```bash
make qa
```
