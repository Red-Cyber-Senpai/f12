import React from "react";

export default function StockoutGauge({ serviceLevel = 0.95 }) {
  const riskPct = Math.max(0, Math.min(100, (1 - serviceLevel) * 100));
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span>Target Stockout Budget</span>
        <span className="font-mono text-sky-300">{riskPct.toFixed(1)}%</span>
      </div>
      <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className="h-full rounded-full bg-sky-400 transition-all"
          style={{ width: `${Math.min(100, serviceLevel * 100)}%` }}
        />
      </div>
      <p className="mt-1.5 text-[11px] text-slate-500">
        Service level {(serviceLevel * 100).toFixed(1)}%
      </p>
    </div>
  );
}
