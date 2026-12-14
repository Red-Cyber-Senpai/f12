/**
 * Single source of truth for chart colours, strokes, grid, and frequency-aware
 * date/tick formatters (`D` daily vs `W-FRI` weekly).
 */

export const CHART_COLORS = {
  actual: "#FAFAFA",
  forecast: "#F59E0B",
  bandFill: "#F59E0B",
  bandOpacity: 0.22,
  cutoff: "#A1A1AA",
  forecastZoneFill: "#F59E0B",
  forecastZoneOpacity: 0.05,
  grid: "rgba(255, 255, 255, 0.07)",
  axisTick: "#A1A1AA",
  cursor: "#A1A1AA",
  tooltipBg: "rgba(17, 17, 19, 0.94)",
  tooltipBorder: "rgba(255, 255, 255, 0.14)",
  tooltipText: "#FAFAFA",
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
