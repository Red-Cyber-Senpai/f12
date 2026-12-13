import React from "react";

export default function TierBreakdown({ byTier, byLevel, byFold }) {
  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-200">Volume-Tier Breakdown</h3>
          <span className="text-[11px] text-amber-300">
            Note: MAE is volume-dependent; use WAPE &amp; canonical WQL across tiers.
          </span>
        </div>
        {!byTier?.tiers?.length ? (
          <p className="text-xs text-slate-400">No volume-tier breakdown available.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Tier</th>
                  <th className="py-2 pr-4">Series</th>
                  <th className="py-2 pr-4">WQL</th>
                  <th className="py-2 pr-4">WAPE</th>
                  <th className="py-2">Coverage 80%</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {byTier.tiers.map((t) => (
                  <tr key={t.tier}>
                    <td className="py-2 pr-4 font-medium capitalize text-slate-100">{t.tier}</td>
                    <td className="py-2 pr-4 font-mono">{t.n_series}</td>
                    <td className="py-2 pr-4 font-mono text-sky-300">{t.wql.toFixed(4)}</td>
                    <td className="py-2 pr-4 font-mono">{(t.wape * 100).toFixed(1)}%</td>
                    <td className="py-2 font-mono">{(t.coverage_80 * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
        <h3 className="mb-3 text-sm font-semibold text-slate-200">
          Hierarchy Point-Forecast Accuracy (4 Levels)
        </h3>
        {!byLevel?.levels?.length ? (
          <p className="text-xs text-slate-400">No hierarchy breakdown available.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Level</th>
                  <th className="py-2">WAPE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {byLevel.levels.map((lv) => (
                  <tr key={lv.level}>
                    <td className="py-2 pr-4 font-mono text-slate-100">{lv.level}</td>
                    <td className="py-2 font-mono text-sky-300">{(lv.wape * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {byFold?.available && (
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Per-Fold Backtest ({byFold.model})
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Cutoff</th>
                  <th className="py-2 pr-4">WQL</th>
                  <th className="py-2 pr-4">WAPE</th>
                  <th className="py-2 pr-4">MAE</th>
                  <th className="py-2">Coverage 80%</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {(byFold.rows || []).map((r) => (
                  <tr
                    key={r.cutoff}
                    className={r.is_december_fold ? "bg-amber-950/25" : ""}
                  >
                    <td className="py-2 pr-4 font-mono text-slate-100">
                      {r.cutoff}{" "}
                      {r.is_december_fold && (
                        <span className="ml-1 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                          Dec Holiday / Closure Fold
                        </span>
                      )}
                    </td>
                    <td className="py-2 pr-4 font-mono">{Number(r.wql).toFixed(4)}</td>
                    <td className="py-2 pr-4 font-mono">{(Number(r.wape) * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-4 font-mono">{Number(r.mae).toFixed(2)}</td>
                    <td className="py-2 font-mono">{(Number(r.coverage_80) * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
