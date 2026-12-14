import React, { useState } from "react";
import DataTable from "./DataTable";
import DatasetSwitch from "./DatasetSwitch";
import FilterBar from "./FilterBar";
import MetricStrip from "./MetricStrip";
import { EmptyState, ErrorState, Skeleton } from "./StateViews";
import StatusBadge from "./StatusBadge";

const SAMPLE_PAYLOAD = {
  scope: "latest_run",
  dataset: "walmart",
  run_id: "20120727T0000-lgbm",
  n_series: 3331,
  n_rows: 12345,
  metrics: {
    mae: { value: 1234.5, unit: "units", status: "ok" },
    wape: { value: 0.084, unit: "%", status: "ok" },
    wql: { value: 0.0465, unit: "ratio", status: "ok" },
    wmae: { value: null, unit: "units", status: "not_applicable", reason: "undefined_for_dataset" },
    mase: { value: null, unit: "ratio", status: "unavailable", reason: "missing_columns:scale" },
  },
};

export default function UiKitPage() {
  const [ds, setDs] = useState("favorita");

  return (
    <div className="space-y-6 p-6">
      <h1 className="text-xl font-semibold text-slate-100">F12 v4 UI Kit</h1>

      <FilterBar>
        <DatasetSwitch dataset={ds} onChange={setDs} />
        <StatusBadge status="ok" />
        <StatusBadge status="unavailable" />
        <StatusBadge status="not_applicable" />
        <StatusBadge status="promoted" />
        <StatusBadge status="stale" />
        <StatusBadge status="rejected" />
      </FilterBar>

      <MetricStrip metricPayload={SAMPLE_PAYLOAD} />

      <DataTable
        initialSortKey="wape"
        columns={[
          { key: "series_id", label: "Series" },
          { key: "wape", label: "WAPE", align: "right", render: (v) => `${(v * 100).toFixed(1)}%` },
          { key: "status", label: "Status", render: (v) => <StatusBadge status={v} /> },
        ]}
        rows={[
          { id: "1", series_id: "store_1_dept_1", wape: 0.072, status: "ok" },
          { id: "2", series_id: "store_2_dept_5", wape: 0.118, status: "stale" },
        ]}
      />

      <div className="grid gap-4 md:grid-cols-3">
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <Skeleton rows={3} />
        </div>
        <EmptyState title="No ablation" reason="Run ablation script" actionLabel="Refresh" onAction={() => {}} />
        <ErrorState detail="HTTP 503: F12_DATA_ROOT not mounted" onRetry={() => {}} />
      </div>
    </div>
  );
}
