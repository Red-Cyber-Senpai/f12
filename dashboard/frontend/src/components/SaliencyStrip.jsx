import React from "react";

export default function SaliencyStrip({ saliency = [] }) {
  if (!saliency || saliency.length === 0) {
    return (
      <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-4 text-xs text-zinc-400">
        No foundation-model context saliency rows available for this artifact (v1).
      </div>
    );
  }

  const maxAbs = Math.max(1e-6, ...saliency.map((s) => Math.abs(Number(s.contribution || 0))));

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-zinc-200">
          8-Week Foundation Model Context Saliency
        </h3>
        <span className="text-[11px] text-zinc-400">
          Signed Δ mean-q50 when context week is occluded
        </span>
      </div>
      <div className="grid grid-cols-4 gap-2 sm:grid-cols-8">
        {saliency.map((s) => {
          const val = Number(s.contribution || 0);
          const intensity = Math.min(1, Math.abs(val) / maxAbs);
          const bg =
            val >= 0
              ? `rgba(16, 185, 129, ${0.15 + 0.55 * intensity})`
              : `rgba(244, 63, 94, ${0.15 + 0.55 * intensity})`;
          return (
            <div
              key={s.feature}
              style={{ backgroundColor: bg }}
              className="rounded border border-zinc-700/60 p-2 text-center text-xs"
            >
              <div className="font-mono text-[10px] text-zinc-300">
                {s.feature.replace("context_week_", "W")}
              </div>
              <div className="mt-1 font-mono font-semibold text-white">
                {val >= 0 ? "+" : ""}
                {val.toFixed(2)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
