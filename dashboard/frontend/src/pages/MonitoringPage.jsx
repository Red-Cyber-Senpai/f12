import React, { useEffect, useState } from "react";
import {
  getAdaptationEvents,
  getDriftReport,
  getErrorSummary,
  getWorstSeriesErrors,
} from "../api/client";
import ErrorDrilldown from "../components/ErrorDrilldown";

export default function MonitoringPage() {
  const [drift, setDrift] = useState(null);
  const [errors, setErrors] = useState(null);
  const [worst, setWorst] = useState([]);
  const [events, setEvents] = useState([]);

  useEffect(() => {
    getDriftReport().then(setDrift).catch(() => setDrift(null));
    getErrorSummary().then(setErrors).catch(() => setErrors(null));
    getWorstSeriesErrors(15).then(setWorst).catch(() => setWorst([]));
    getAdaptationEvents(50).then(setEvents).catch(() => setEvents([]));
  }, []);

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 md:grid-cols-4">
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <p className="text-xs text-slate-400">WQL</p>
          <p className="mt-1 font-mono text-xl font-semibold text-sky-400">
            {errors ? errors.mean_wql.toFixed(4) : "—"}
          </p>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <p className="text-xs text-slate-400">WAPE</p>
          <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
            {errors?.wape !== null && errors?.wape !== undefined
              ? `${(errors.wape * 100).toFixed(1)}%`
              : "—"}
          </p>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <p className="text-xs text-slate-400">sMAPE</p>
          <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
            {errors?.smape !== null && errors?.smape !== undefined
              ? `${(errors.smape * 100).toFixed(1)}%`
              : "—"}
          </p>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <p className="text-xs text-slate-400">80% Coverage</p>
          <p className="mt-1 font-mono text-xl font-semibold text-emerald-300">
            {errors ? `${(errors.coverage_80 * 100).toFixed(1)}%` : "—"}
          </p>
        </div>
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
        <h3 className="mb-2 text-sm font-semibold text-slate-200">Latest Drift Report</h3>
        {!drift ? (
          <p className="text-xs text-slate-400">No drift report available.</p>
        ) : (
          <div className="flex flex-wrap gap-6 text-xs text-slate-300">
            <span>As of: <strong className="text-slate-100">{drift.as_of}</strong></span>
            <span>
              Trigger:{" "}
              <strong className={drift.trigger ? "text-amber-400" : "text-emerald-400"}>
                {drift.trigger ? `YES (${drift.trigger_reason})` : "No"}
              </strong>
            </span>
            <span>Share drifting: {(Number(drift.share_series_drifting) * 100).toFixed(1)}%</span>
          </div>
        )}
      </div>

      <ErrorDrilldown rows={worst} />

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
