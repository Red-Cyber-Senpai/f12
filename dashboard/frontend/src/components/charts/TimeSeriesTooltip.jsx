import React from "react";
import { CHART_COLORS, formatDateByFreq } from "./chartTheme";

function fmtNum(val) {
  if (val == null || Number.isNaN(Number(val))) return "—";
  return Number(val).toLocaleString(undefined, { maximumFractionDigits: 2 });
}

/**
 * The ONLY tooltip component across all dashboard charts.
 * Returns null when no payload is present.
 */
export default function TimeSeriesTooltip({ active, payload, label, freq = "D", unit = "units" }) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  const point = payload[0]?.payload || {};
  const displayDate = formatDateByFreq(label || point.date, freq, { compact: false });
  const hasActual = point.actual != null;
  const hasForecast = point.q50 != null;
  const hasBand = point.q10 != null && point.q90 != null;

  return (
    <div
      data-testid="chart-tooltip"
      style={{
        backgroundColor: CHART_COLORS.tooltipBg,
        borderColor: CHART_COLORS.tooltipBorder,
        color: CHART_COLORS.tooltipText,
      }}
      className="rounded-xl border px-3.5 py-2.5 text-xs shadow-2xl backdrop-blur-md tabular-nums"
    >
      <div className="mb-1 font-semibold text-zinc-100">{displayDate}</div>
      {hasActual && (
        <div className="flex items-center justify-between gap-4">
          <span className="text-zinc-400">Actual:</span>
          <span className="font-mono text-zinc-100">
            {fmtNum(point.actual)} {unit}
          </span>
        </div>
      )}
      {hasForecast && (
        <div className="flex items-center justify-between gap-4">
          <span className="text-amber-400">Forecast (P50):</span>
          <span className="font-mono text-amber-300">
            {fmtNum(point.q50)} {unit}
          </span>
        </div>
      )}
      {hasBand && (
        <div className="flex items-center justify-between gap-4">
          <span className="text-zinc-400">Interval [P10–P90]:</span>
          <span className="font-mono text-zinc-300">
            [{fmtNum(point.q10)} – {fmtNum(point.q90)}] {unit}
          </span>
        </div>
      )}
      {!hasActual && !hasForecast &&
        payload.map((entry) => (
          <div key={entry.dataKey} className="flex items-center justify-between gap-4">
            <span className="text-zinc-400">{entry.name || entry.dataKey}:</span>
            <span className="font-mono text-zinc-100">
              {fmtNum(entry.value)} {unit}
            </span>
          </div>
        ))}
    </div>
  );
}
