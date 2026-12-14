import React from "react";
import StatusBadge from "./StatusBadge";

function formatMetricValue(value, unit) {
  if (value == null || Number.isNaN(Number(value))) return "—";
  const num = Number(value);
  if (unit === "%") return `${(num * 100).toFixed(1)}%`;
  if (unit === "ratio") return num.toFixed(4);
  return num.toLocaleString(undefined, { maximumFractionDigits: 2 });
}

export default function MetricCard({
  label,
  entry,
  scope,
  formula,
}) {
  const status = entry?.status || "unavailable";
  const isOk = status === "ok";
  const unit = entry?.unit || "";

  return (
    <div
      title={formula || undefined}
      className={`rounded-lg border p-3.5 ${
        isOk
          ? "border-slate-800 bg-slate-900/60"
          : "border-slate-800/70 bg-slate-900/30 opacity-80"
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-slate-400">{label}</span>
        {scope && (
          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
            {scope}
          </span>
        )}
      </div>

      <div className="mt-2 flex items-baseline justify-between gap-2">
        {isOk ? (
          <div className="tabular-nums text-xl font-semibold text-slate-100">
            {formatMetricValue(entry.value, unit)}
            {unit && unit !== "%" && unit !== "ratio" && (
              <span className="ml-1 text-xs font-normal text-slate-400">{unit}</span>
            )}
          </div>
        ) : (
          <div className="text-xs text-slate-400">
            {entry?.reason || (status === "not_applicable" ? "Not applicable" : "Unavailable")}
          </div>
        )}
        <StatusBadge status={status} />
      </div>
    </div>
  );
}
