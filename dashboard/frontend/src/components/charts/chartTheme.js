/**
 * Single source of truth for chart colours, strokes, grid, and frequency-aware
 * date/tick formatters (`D` daily vs `W-FRI` weekly).
 */

export const CHART_COLORS = {
  actual: "#e2e8f0",
  forecast: "#38bdf8",
  bandFill: "#38bdf8",
  bandOpacity: 0.2,
  cutoff: "#f59e0b",
  forecastZoneFill: "#38bdf8",
  forecastZoneOpacity: 0.05,
  grid: "#1e293b",
  axisTick: "#94a3b8",
  cursor: "#475569",
  tooltipBg: "#0f172a",
  tooltipBorder: "#334155",
  tooltipText: "#f8fafc",
};

export const CHART_STROKES = {
  actualWidth: 2,
  forecastWidth: 2,
  cutoffDash: "4 4",
  gridDash: "3 3",
  cursorDash: "3 3",
};

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/**
 * Format an ISO date string (`YYYY-MM-DD`) for axis ticks or tooltips.
 * Weekly (`W-FRI`) shows `MMM DD, YYYY` on tooltips and `MMM DD` on ticks.
 * Daily (`D`) shows `YYYY-MM-DD` on tooltips and `MM-DD` on ticks.
 */
export function formatDateByFreq(dateStr, freq = "D", { compact = false } = {}) {
  if (!dateStr) return "";
  const parts = String(dateStr).slice(0, 10).split("-");
  if (parts.length !== 3) return String(dateStr);
  const [y, m, d] = parts;
  const monthIdx = Number(m) - 1;
  const monthName = MONTHS[monthIdx] || m;

  if (freq === "W-FRI" || freq === "W") {
    return compact ? `${monthName} ${Number(d)}` : `${monthName} ${Number(d)}, ${y} (wk)`;
  }
  return compact ? `${m}-${d}` : `${y}-${m}-${d}`;
}

export function formatHorizonLabel(count, freq = "D") {
  if (count == null) return "";
  const unit = freq === "W-FRI" || freq === "W" ? "w" : "d";
  return `${count}${unit}`;
}
