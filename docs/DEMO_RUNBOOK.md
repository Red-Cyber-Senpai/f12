# F12 v3 Demo Runbook & Operations Guide

## 1. Docker Compose Startup
```bash
# Offline fixtures (default)
docker compose up --build

# Or with live shared storage mounted read-only
F12_OFFLINE=0 F12_DATA_ROOT=/Volumes/project/SelfDemand/f12_store docker compose up --build
```
Verify: `curl -s http://127.0.0.1:8000/api/v1/health`

## 2. Live 6-Tab Demo Walkthrough (`http://localhost:5173`)
1. **Header `DatasetSelector`**: Switch between `favorita` (`D` · 28-day horizon) and `walmart` (`W-FRI` · 13-week horizon).
2. **Forecast Explorer**: Inspect 90-day/week history, `q50` forecast, `q10–q90` band, `Cutoff` marker, `WAPE` + `volume_class` badge.
3. **Explainability**: Inspect additive `Waterfall` (with 0.1% client-side additivity guard), `attribution_space`, and 8-week FM `SaliencyStrip`.
4. **Signals**: Inspect 33-family search trends coverage, `seeded_noise_proxy` badge, and **Cross-Dataset Signal Evidence (Favorita vs. Walmart)** (ablation CIs + SHAP source shares).
5. **Model Registry**: Inspect champion/challenger metrics and **Pipeline Manifest Status (D6)**.
6. **Drift & Adaptation**: Inspect `WQL`, `WAPE`, `sMAPE`, `80% Coverage`, `TierBreakdown` (including `2016-12-06` **Dec Holiday / Closure Fold**), Tier-1 vs Tier-2 badges, `rollback_of`, and replay comparison.
7. **Inventory**: Adjust `service_level` (90%/95%/99%) and `lead_time_days` (1–28) to inspect `reorder_point`, `safety_stock`, and `FanChart` for top at-risk series.

## 3. Headless Locust Load Test
```bash
.venv/bin/locust -f tests/load/locustfile.py --headless -u 10 -r 2 -t 15s --host http://127.0.0.1:8000
```
