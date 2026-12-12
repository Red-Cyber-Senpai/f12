import React from "react";

export default function Waterfall({
  baseValue = 0,
  prediction = 0,
  contributions = [],
  attributionSpace = "unit",
  date,
}) {
  const sumContrib = contributions.reduce((acc, c) => acc + Number(c.contribution || 0), 0);
  const reconstructed = Number(baseValue) + sumContrib;
  const relErr = Math.abs(reconstructed - Number(prediction)) / Math.max(Math.abs(Number(prediction)), 1e-6);
  const additivityFailed = relErr > 0.001;

  const maxAbs = Math.max(
    1e-6,
    ...contributions.map((c) => Math.abs(Number(c.contribution || 0)))
  );

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-200">
          Additive Waterfall {date ? `(${date})` : ""}
        </h3>
        <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-slate-300">
          space: {attributionSpace}
        </span>
      </div>

      {additivityFailed ? (
        <div className="rounded border border-rose-800 bg-rose-950/40 p-3 text-xs text-rose-200">
          Additivity check failed: base ({Number(baseValue).toFixed(2)}) + sum(contributions) (
          {sumContrib.toFixed(2)}) = {reconstructed.toFixed(2)} vs prediction{" "}
          {Number(prediction).toFixed(2)} (relative error {(relErr * 100).toFixed(2)}% &gt; 0.1%).
        </div>
      ) : (
        <div className="space-y-2">
          <div className="flex justify-between border-b border-slate-800 pb-2 text-xs text-slate-400">
            <span>Base: {Number(baseValue).toFixed(2)}</span>
            <span>Prediction: {Number(prediction).toFixed(2)}</span>
          </div>
          {contributions.map((c, idx) => {
            const val = Number(c.contribution || 0);
            const widthPct = Math.min(100, (Math.abs(val) / maxAbs) * 100);
            return (
              <div key={`${c.feature}-${idx}`} className="space-y-1 text-xs">
                <div className="flex justify-between">
                  <span className="text-slate-300">
                    {c.feature} <span className="text-slate-500">({c.signal_source})</span>
                  </span>
                  <span className={`font-mono ${val >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                    {val >= 0 ? "+" : ""}
                    {val.toFixed(2)}
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded bg-slate-800">
                  <div
                    className={`h-full ${val >= 0 ? "bg-emerald-500" : "bg-rose-500"}`}
                    style={{ width: `${widthPct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
