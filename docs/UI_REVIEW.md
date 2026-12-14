# F12 v4 UI & Accessibility Review (`docs/UI_REVIEW.md`)

**Task:** `J7.3` — `web-design-guidelines` + `unslop` audit over `dashboard/frontend/src/`

## Triaged Findings

| # | Source | Location (`file:line`) | Finding | Triage | Action |
|---|---|---|---|---|---|
| 1 | `web-design-guidelines` | `dashboard/frontend/src/components/ui/DataTable.jsx:36-46` | Sortable `<th>` headers lack `scope="col"`, `aria-sort`, and keyboard-focusable `<button>` | **Accepted** | Added `scope="col"`, `aria-sort`, and `<button>` with `focus-visible:ring-2` |
| 2 | `web-design-guidelines` | `dashboard/frontend/src/components/ui/ChartFrame.jsx:50-55` | `tabIndex={0}` + `role="region"` + `aria-label` present | **Verified OK** | No change needed |
| 3 | `web-design-guidelines` | `dashboard/frontend/src/styles/tokens.css:54-61` | `prefers-reduced-motion: reduce` rule present | **Verified OK** | No change needed |
| 4 | `unslop` | `dashboard/frontend/src/` | `grep` for `bg-gradient`, `shadow-glow`, `animate-pulse`, `animate-bounce` | **Verified Clean** | 0 hits |
| 5 | `unslop` | `dashboard/frontend/src/components/ui/MetricCard.jsx:29-39` | `tabular-nums` + explicit `unavailable`/`not_applicable` muted state | **Verified Clean** | No `undefined`/`NaN` |
