# Project F12 — UI QA & Release Verification Guide

## 1. Starting the API + Frontend

### Offline Fixture Mode (`F12_OFFLINE=1`)
```bash
# Terminal 1: FastAPI backend
F12_OFFLINE=1 PYTHONPATH=. .venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Vite frontend
cd dashboard/frontend && npm run dev -- --host 127.0.0.1 --port 5173
```

### Live Data Store Mode (`$F12_DATA_ROOT`)
```bash
# Terminal 1: FastAPI backend
F12_DATA_ROOT=/path/to/f12_data PYTHONPATH=. .venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Vite frontend
cd dashboard/frontend && npm run dev -- --host 127.0.0.1 --port 5173
```

## 2. Running Playwright UI Tests

```bash
cd tests/ui
npm install
npx playwright install chromium
npm test
```

Override the target URL with `F12_UI_URL=http://127.0.0.1:5173 npm test`.

## 3. Visual Diff Mode & Updating Baselines

- **Normal mode** (`npm test`): Saves full-page reference PNGs to `tests/ui/__screenshots__/v4/` without failing on cross-machine font/anti-aliasing diffs.
- **Visual diff mode**:
  ```bash
  cd tests/ui && F12_VISUAL_DIFF=1 npm test
  ```
- **Update baseline snapshots**:
  ```bash
  cd tests/ui && F12_VISUAL_DIFF=1 npx playwright test --update-snapshots
  ```
- **Inspect Playwright & Axe reports**:
  ```bash
  cd tests/ui && npx playwright show-report
  ```

## 4. PLAN_V4 Acceptance Criteria Summary

- **A7.1 (`charts.spec.ts`)**: Single `.recharts-tooltip-cursor` and `.recharts-active-dot` on hover, single `Cutoff` reference line, `[data-testid="chart-tooltip"]` shows non-empty date/value/units with `q10 <= q50 <= q90`, tooltip hides on mouse-out, and `[data-testid="chart-root"]` supports keyboard focus with non-empty `aria-label`.
- **A7.4 (`smoke_and_a11y.spec.ts`)**: Zero uncaught console/page errors, no literal `NaN`/`undefined`, no horizontal overflow at desktop (`1440x900`) or mobile (`390x844`) across all 6 tabs × 2 datasets, dataset switcher updates `?dataset=walmart`, mocked unavailable ablation renders cleanly, and 0 critical/serious `@axe-core/playwright` violations.
- **A7.5**: Keyboard navigation, focus visibility, and ARIA landmarks/labels across all 6 tabs.
- **A7.6 (`smoke_and_a11y.spec.ts` + `docs/UI_QA.md`)**: Full-page visual baselines for both datasets × 6 pages at desktop (`1440x900`) plus `forecast` at tablet (`768x1024`) and mobile (`390x844`).
- **A7.7**: Release sign-off with green backend/Track A suites and green Playwright UI QA suite.
