import React from "react";
import { ResponsiveContainer } from "recharts";

/**
 * Shared chart container with responsive sizing, loading/empty/error slots,
 * accessible title + aria-label summary, and keyboard-focusable wrapper.
 */
export default function ChartFrame({
  title,
  summary,
  loading = false,
  error = null,
  empty = false,
  emptyMessage = "No chart data available.",
  heightClass = "h-80",
  children,
}) {
  if (loading) {
    return (
      <div
        data-testid="chart-root"
        className={`flex ${heightClass} w-full items-center justify-center rounded-lg border border-slate-800 bg-slate-900/50 p-4 text-sm text-slate-400`}
      >
        Loading chart...
      </div>
    );
  }

  if (error) {
    return (
      <div
        data-testid="chart-root"
        className={`flex ${heightClass} w-full items-center justify-center rounded-lg border border-amber-800/60 bg-amber-950/30 p-4 text-sm text-amber-300`}
      >
        {error}
      </div>
    );
  }

  if (empty) {
    return (
      <div
        data-testid="chart-root"
        className={`flex ${heightClass} w-full items-center justify-center rounded-lg border border-slate-800 bg-slate-900/50 p-4 text-sm text-slate-400`}
      >
        {emptyMessage}
      </div>
    );
  }

  return (
    <div
      data-testid="chart-root"
      tabIndex={0}
      role="region"
      aria-label={summary || title || "Time series chart"}
      className={`${heightClass} min-w-0 max-w-full overflow-hidden w-full rounded-lg border border-slate-800 bg-slate-900/50 p-4 focus:outline-none focus:ring-2 focus:ring-sky-500/60`}
    >
      {title && (
        <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
          {title}
        </h4>
      )}
      <ResponsiveContainer width="100%" height={title ? "90%" : "100%"}>
        {children}
      </ResponsiveContainer>
    </div>
  );
}
