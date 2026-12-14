import React, { useEffect, useState } from "react";
import { getModels, getPipelineStatus } from "../api/client";

export default function ModelsPage({ dataset = "favorita" }) {
  const [registry, setRegistry] = useState(null);
  const [pipeline, setPipeline] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getModels(dataset)
      .then(setRegistry)
      .catch((err) => setError(err.message || "Failed to load model registry."));
    getPipelineStatus().then(setPipeline).catch(() => setPipeline(null));
  }, [dataset]);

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
    <div className="space-y-6">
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

      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-200">Pipeline Manifest Status (D6)</h3>
          {pipeline?.available && (
            <span
              className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                pipeline.ok ? "bg-emerald-500/20 text-emerald-300" : "bg-rose-500/20 text-rose-300"
              }`}
            >
              {pipeline.ok ? "OK" : "FAILED"} · {pipeline.run_id}
            </span>
          )}
        </div>
        {!pipeline?.available ? (
          <p className="text-xs text-slate-400">Awaiting pipeline manifest artifact.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Stage</th>
                  <th className="py-2 pr-4">Status</th>
                  <th className="py-2 pr-4">Return Code</th>
                  <th className="py-2 pr-4">Duration (s)</th>
                  <th className="py-2">Retries</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {(pipeline.stages || []).map((st) => (
                  <tr key={st.name}>
                    <td className="py-2 pr-4 font-mono text-slate-100">{st.name}</td>
                    <td className="py-2 pr-4">{st.status}</td>
                    <td className="py-2 pr-4 font-mono">{st.returncode}</td>
                    <td className="py-2 pr-4 font-mono">{Number(st.duration_s).toFixed(1)}</td>
                    <td className="py-2 font-mono">{st.retries}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
