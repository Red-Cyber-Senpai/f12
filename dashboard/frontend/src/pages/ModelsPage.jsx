import React, { useEffect, useState } from "react";
import { getModels } from "../api/client";

export default function ModelsPage() {
  const [registry, setRegistry] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getModels()
      .then(setRegistry)
      .catch((err) => setError(err.message || "Failed to load model registry."));
  }, []);

  if (error) {
    return (
      <div className="rounded-lg border border-amber-800/60 bg-amber-950/30 p-4 text-sm text-amber-300">
        {error}
      </div>
    );
  }
  if (!registry) {
    return <p className="text-sm text-slate-400">Loading model registry...</p>;
  }

  return (
    <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-900/50">
      <table className="w-full text-left text-xs text-slate-300">
        <thead className="border-b border-slate-800 bg-slate-900 text-slate-400">
          <tr>
            <th className="px-4 py-3">Version</th>
            <th className="px-4 py-3">Type</th>
            <th className="px-4 py-3">Status</th>
            <th className="px-4 py-3">WQL</th>
            <th className="px-4 py-3">Coverage 80%</th>
            <th className="px-4 py-3">Train End</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-800">
          {(registry.models || []).map((m) => (
            <tr key={m.version} className="hover:bg-slate-800/40">
              <td className="px-4 py-2.5 font-mono text-slate-100">{m.version}</td>
              <td className="px-4 py-2.5">{m.model_type}</td>
              <td className="px-4 py-2.5">
                <span
                  className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                    m.status === "champion"
                      ? "bg-emerald-500/20 text-emerald-300"
                      : "bg-slate-700 text-slate-300"
                  }`}
                >
                  {m.status}
                </span>
              </td>
              <td className="px-4 py-2.5 font-mono">
                {m.metrics?.wql !== undefined ? Number(m.metrics.wql).toFixed(3) : "—"}
              </td>
              <td className="px-4 py-2.5 font-mono">
                {m.metrics?.coverage_80 !== undefined
                  ? `${(Number(m.metrics.coverage_80) * 100).toFixed(1)}%`
                  : "—"}
              </td>
              <td className="px-4 py-2.5">{m.train_end}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
