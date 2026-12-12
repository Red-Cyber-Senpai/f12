import React, { useEffect, useState } from "react";
import { getAdaptationEvents, getDriftReport, getErrorSummary } from "../api/client";

export default function MonitoringPage() {
  const [drift, setDrift] = useState(null);
  const [errors, setErrors] = useState(null);
  const [events, setEvents] = useState([]);

  useEffect(() => {
    getDriftReport().then(setDrift).catch(() => setDrift(null));
    getErrorSummary().then(setErrors).catch(() => setErrors(null));
    getAdaptationEvents(50).then(setEvents).catch(() => setEvents([]));
  }, []);

  return (
    <div className="space-y-6">
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <h3 className="mb-2 text-sm font-semibold text-slate-200">Latest Drift Report</h3>
          {!drift ? (
            <p className="text-xs text-slate-400">No drift report available.</p>
          ) : (
            <div className="space-y-1 text-xs text-slate-300">
              <p>As of: <strong className="text-slate-100">{drift.as_of}</strong></p>
              <p>
                Trigger:{" "}
                <strong className={drift.trigger ? "text-amber-400" : "text-emerald-400"}>
                  {drift.trigger ? `YES (${drift.trigger_reason})` : "No"}
                </strong>
              </p>
              <p>Share drifting: {(Number(drift.share_series_drifting) * 100).toFixed(1)}%</p>
            </div>
          )}
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <h3 className="mb-2 text-sm font-semibold text-slate-200">Realized Error Summary</h3>
          {!errors ? (
            <p className="text-xs text-slate-400">No realized error summary available.</p>
          ) : (
            <div className="space-y-1 text-xs text-slate-300">
              <p>As of: <strong className="text-slate-100">{errors.as_of}</strong></p>
              <p>Mean WQL: <strong className="font-mono text-sky-400">{errors.mean_wql.toFixed(4)}</strong></p>
              <p>Mean AE: <strong className="font-mono">{errors.mean_ae.toFixed(2)}</strong></p>
              <p>Coverage 80%: <strong className="font-mono">{(errors.coverage_80 * 100).toFixed(1)}%</strong></p>
            </div>
          )}
        </div>
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
        <h3 className="mb-3 text-sm font-semibold text-slate-200">Adaptation Decisions</h3>
        {events.length === 0 ? (
          <p className="text-xs text-slate-400">No adaptation decisions recorded.</p>
        ) : (
          <div className="space-y-2">
            {events.map((ev) => (
              <div
                key={ev.decision_id}
                className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs"
              >
                <div>
                  <span className="font-mono text-slate-200">{ev.decision_id}</span>{" "}
                  <span className="text-slate-400">({ev.as_of} · {ev.strategy})</span>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-slate-400">{ev.reason}</span>
                  <span
                    className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                      ev.promoted
                        ? "bg-emerald-500/20 text-emerald-300"
                        : "bg-slate-700 text-slate-300"
                    }`}
                  >
                    {ev.promoted ? "promoted" : "rejected"}
                  </span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
