import React, { useEffect, useState } from "react";
import {
  getAdaptationEvents,
  getDriftReport,
  getErrorSummary,
  getWorstSeriesErrors,
} from "../api/client";
import DataTable from "../components/ui/DataTable";
import MetricStrip from "../components/ui/MetricStrip";
import { EmptyState, ErrorState, Skeleton } from "../components/ui/StateViews";
import StatusBadge from "../components/ui/StatusBadge";

export default function MonitoringPage({ dataset = "favorita" }) {
  const [drift, setDrift] = useState(null);
  const [errors, setErrors] = useState(null);
  const [worst, setWorst] = useState([]);
  const [events, setEvents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    Promise.all([
      getErrorSummary(undefined, dataset).catch(() => null),
      getDriftReport(undefined, dataset).catch(() => null),
      getWorstSeriesErrors(15, dataset).catch(() => []),
      getAdaptationEvents(50, dataset).catch(() => []),
    ])
      .then(([errRes, driftRes, worstRes, evRes]) => {
        if (cancelled) return;
        setErrors(errRes);
        setDrift(driftRes);
        setWorst(worstRes || []);
        setEvents(evRes || []);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || "Failed to load monitoring data.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [dataset, reloadTick]);

  if (loading) {
    return (
      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-6">
        <Skeleton rows={5} />
      </div>
    );
  }

  if (error) {
    return <ErrorState detail={error} onRetry={() => setReloadTick((t) => t + 1)} />;
  }

  return (
    <div className="space-y-6">
      {errors?.metric_payload ? (
        <MetricStrip metricPayload={errors.metric_payload} />
      ) : (
        <EmptyState title="No monitoring metrics" reason={`No error summary available for ${dataset}.`} />
      )}

      <div className="grid min-w-0 gap-4 lg:grid-cols-2">
        <div className="min-w-0 overflow-hidden rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-200">Latest Drift Report</h3>
            {drift?.shock_regime && (
              <StatusBadge
                status={drift.shock_regime === "none" ? "ok" : drift.shock_regime === "transient" ? "stale" : "rejected"}
                label={drift.shock_regime}
              />
            )}
          </div>
          {drift ? (
            <div className="space-y-1 text-xs text-slate-300 tabular-nums">
              <div>As-of: <strong className="text-slate-100">{drift.as_of}</strong></div>
              <div>Alert: <strong className="text-slate-100">{String(drift.alert ?? drift.alert_level ?? "none")}</strong></div>
              {drift.psi != null && <div>PSI: <strong className="text-slate-100">{Number(drift.psi).toFixed(4)}</strong></div>}
            </div>
          ) : (
            <EmptyState title="No drift report" reason={`No drift report found for ${dataset}.`} />
          )}
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">Adaptation Events</h3>
          {events.length === 0 ? (
            <EmptyState title="No adaptation events" reason="No decisions recorded yet." />
          ) : (
            <div
              tabIndex={0}
              role="region"
              aria-label="Adaptation events timeline"
              className="max-h-56 space-y-2 overflow-y-auto text-xs focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500/60"
            >
              {events.slice(0, 10).map((ev) => (
                <div key={ev.decision_id} className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800/80 bg-slate-950/40 px-3 py-2">
                  <div className="min-w-0">
                    <div className="font-medium text-slate-200 break-all">{ev.strategy}</div>
                    <div className="text-[11px] text-slate-400 break-all">{ev.as_of} · {ev.reason}</div>
                  </div>
                  <StatusBadge status={ev.promoted ? "promoted" : "rejected"} label={ev.promoted ? "promoted" : "rejected"} />
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="space-y-2">
        <h3 className="text-sm font-semibold text-slate-200">Worst-N Series Error Drilldown</h3>
        {worst.length === 0 ? (
          <EmptyState title="No series error drilldown" reason={`No series errors available for ${dataset}.`} />
        ) : (
          <DataTable
            initialSortKey="wql"
            columns={[
              { key: "series_id", label: "Series" },
              { key: "wql", label: "WQL", align: "right", render: (v) => Number(v).toFixed(4) },
              { key: "mae", label: "MAE", align: "right", render: (v) => Number(v).toFixed(2) },
              { key: "coverage_80", label: "Cov80", align: "right", render: (v) => `${(Number(v) * 100).toFixed(1)}%` },
            ]}
            rows={worst.map((r) => ({ ...r, id: r.series_id }))}
          />
        )}
      </div>
    </div>
  );
}
