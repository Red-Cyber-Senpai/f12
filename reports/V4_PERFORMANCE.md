# V4 Frontend Performance Report (`reports/V4_PERFORMANCE.md`)

**Task:** `B7.15` (Phase 5)

## Bundle Splitting (`React.lazy` + `Suspense`)
- Split all 6 tab pages (`ForecastExplorer`, `ExplainabilityPage`, `SignalsPage`, `ModelsPage`, `MonitoringPage`, `InventoryPage`) and `UiKitPage` in `dashboard/frontend/src/App.jsx`.
- **Before:** single `index-*.js` bundle `698.87 kB` (`202.19 kB` gzip).
- **After:** initial `index-B119-KRA.js` **`232.30 kB` (`72.77 kB` gzip)** (−66.8% initial JS), with per-route chunks (`1.87 kB`–`7.94 kB`) and shared chart chunk (`TimeSeriesTooltip-B0LocNvU.js` `416.17 kB`).

## Lighthouse Verification Command
Run against a local `vite preview` server when Chromium is available:
```bash
cd dashboard/frontend && npx vite preview --port 4173 &
npx lighthouse http://localhost:4173 --only-categories=performance,accessibility,best-practices --output=json --output-path=../../reports/lighthouse_v4.json
```
