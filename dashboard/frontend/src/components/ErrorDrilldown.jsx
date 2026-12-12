import React, { useState } from "react";

const BADGE_STYLE = {
  low: "bg-slate-700 text-slate-200",
  medium: "bg-sky-500/20 text-sky-300",
  high: "bg-emerald-500/20 text-emerald-300",
};

export default function ErrorDrilldown({ rows = [] }) {
  const [sortKey, setSortKey] = useState("wql");
  const [asc, setAsc] = useState(false);

  const sorted = [...rows].sort((a, b) => {
    const va = a[sortKey];
    const vb = b[sortKey];
    if (typeof va === "string") return asc ? va.localeCompare(vb) : vb.localeCompare(va);
    return asc ? va - vb : vb - va;
  });

  const toggleSort = (key) => {
    if (sortKey === key) setAsc(!asc);
    else {
      setSortKey(key);
      setAsc(false);
    }
  };

  if (rows.length === 0) {
    return (
      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4 text-xs text-slate-400">
        No per-series error rows available.
      </div>
    );
  }

  return (
    <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-900/50">
      <div className="border-b border-slate-800 px-4 py-3 text-sm font-semibold text-slate-200">
        Worst-N Series Error Drilldown
      </div>
      <table className="w-full text-left text-xs text-slate-300">
        <thead className="border-b border-slate-800 bg-slate-900 text-slate-400">
          <tr>
            <th className="cursor-pointer px-4 py-2.5" onClick={() => toggleSort("series_id")}>
              Series ID
            </th>
            <th className="px-4 py-2.5">Volume</th>
            <th className="cursor-pointer px-4 py-2.5" onClick={() => toggleSort("wql")}>
              WQL
            </th>
            <th className="cursor-pointer px-4 py-2.5" onClick={() => toggleSort("wape")}>
              WAPE
            </th>
            <th className="cursor-pointer px-4 py-2.5" onClick={() => toggleSort("smape")}>
              sMAPE
            </th>
            <th className="cursor-pointer px-4 py-2.5" onClick={() => toggleSort("mae")}>
              MAE
            </th>
            <th className="cursor-pointer px-4 py-2.5" onClick={() => toggleSort("coverage_80")}>
              Cov 80%
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-800">
          {sorted.map((r) => (
            <tr key={r.series_id} className="hover:bg-slate-800/40">
              <td className="px-4 py-2 font-mono text-slate-100">{r.series_id}</td>
              <td className="px-4 py-2">
                <span
                  className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                    BADGE_STYLE[r.volume_class] || BADGE_STYLE.low
                  }`}
                >
                  {r.volume_class}
                </span>
              </td>
              <td className="px-4 py-2 font-mono text-sky-300">{r.wql.toFixed(4)}</td>
              <td className="px-4 py-2 font-mono">{(r.wape * 100).toFixed(1)}%</td>
              <td className="px-4 py-2 font-mono">{(r.smape * 100).toFixed(1)}%</td>
              <td className="px-4 py-2 font-mono">{r.mae.toFixed(2)}</td>
              <td className="px-4 py-2 font-mono">{(r.coverage_80 * 100).toFixed(1)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
