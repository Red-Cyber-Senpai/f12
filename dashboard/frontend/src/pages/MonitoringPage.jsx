import React, { useEffect, useState } from "react";
import {
  getAdaptationEvents,
  getDriftReport,
  getErrorSummary,
  getErrorsByFold,
  getErrorsByLevel,
  getErrorsByTier,
  getReplaySummary,
  getWorstSeriesErrors,
} from "../api/client";
import ErrorDrilldown from "../components/ErrorDrilldown";
import TierBreakdown from "../components/TierBreakdown";

const SHOCK_BADGE = {
  none: "bg-slate-700 text-slate-300",
  transient: "bg-amber-500/20 text-amber-300",
  persistent: "bg-rose-500/20 text-rose-300",
};

export default function MonitoringPage({ dataset = "favorita" }) {
  const [drift, setDrift] = useState(null);
  const [errors, setErrors] = useState(null);
  const [worst, setWorst] = useState([]);
  const [events, setEvents] = useState([]);
  const [replay, setReplay] = useState(null);
  const [byTier, setByTier] = useState(null);
  const [byLevel, setByLevel] = useState(null);
  const [byFold, setByFold] = useState(null);

  useEffect(() => {
    getDriftReport(undefined, dataset).then(setDrift).catch(() => setDrift(null));
    getErrorSummary(undefined, dataset).then(setErrors).catch(() => setErrors(null));
    getWorstSeriesErrors(15, dataset).then(setWorst).catch(() => setWorst([]));
    getAdaptationEvents(50, dataset).then(setEvents).catch(() => setEvents([]));
    getReplaySummary(dataset).then(setReplay).catch(() => setReplay(null));
    getErrorsByTier(dataset).then(setByTier).catch(() => setByTier(null));
    getErrorsByLevel(dataset).then(setByLevel).catch(() => setByLevel(null));
    getErrorsByFold(dataset).then(setByFold).catch(() => setByFold(null));
  }, [dataset]);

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
          <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
            <span>As of: <strong className="text-slate-100">{drift.as_of}</strong></span>
            <span>
              Trigger:{" "}
              <strong className={drift.trigger ? "text-amber-400" : "text-emerald-400"}>
                {drift.trigger ? `YES (${drift.trigger_reason})` : "No"}
              </strong>
            </span>
            <span>Share drifting: {(Number(drift.share_series_drifting) * 100).toFixed(1)}%</span>
            <span
              className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                SHOCK_BADGE[drift.shock_class || "none"] || SHOCK_BADGE.none
              }`}
            >
              shock: {drift.shock_class || "none"}
            </span>
            <span className="text-slate-400">
              Persistence windows: <strong className="text-slate-200">{drift.persistence_windows ?? 0}</strong>
            </span>
          </div>
        )}
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
        <h3 className="mb-3 text-sm font-semibold text-slate-200">
          Static vs Tier-1 vs Two-Tier Replay Comparison
        </h3>
        {!replay?.available ? (
          <p className="text-xs text-slate-400">Awaiting replay summary artifact.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Policy</th>
                  <th className="py-2 pr-4">Overall WQL</th>
                  <th className="py-2 pr-4">Post-Earthquake WQL</th>
                  <th className="py-2">Coverage 80%</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {(replay.rows || []).map((r, i) => (
                  <tr key={r.policy || i}>
                    <td className="py-2 pr-4 font-mono text-slate-100">{r.policy}</td>
                    <td className="py-2 pr-4 font-mono">{Number(r.overall_wql ?? r.mean_wql ?? 0).toFixed(4)}</td>
                    <td className="py-2 pr-4 font-mono">{Number(r.post_eq_wql ?? 0).toFixed(4)}</td>
                    <td className="py-2 font-mono">{(Number(r.coverage_80 ?? 0) * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <ErrorDrilldown rows={worst} />

      <TierBreakdown byTier={byTier} byLevel={byLevel} byFold={byFold} />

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
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-slate-200">{ev.decision_id}</span>
                  <span className="text-slate-400">({ev.as_of} · {ev.strategy})</span>
                  {ev.tier && (
                    <span
                      className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                        ev.tier === 1
                          ? "bg-sky-500/20 text-sky-300"
                          : "bg-purple-500/20 text-purple-300"
                      }`}
                    >
                      Tier {ev.tier} · {ev.action || ev.strategy}
                    </span>
                  )}
                  {ev.rollback_of && (
                    <span className="rounded bg-rose-500/20 px-2 py-0.5 font-mono text-[10px] text-rose-300">
                      rollback_of: {ev.rollback_of}
                    </span>
                  )}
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
