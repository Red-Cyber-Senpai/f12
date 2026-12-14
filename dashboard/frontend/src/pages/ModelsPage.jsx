import React, { useEffect, useState } from "react";
import { getModels, getPipelineStatus } from "../api/client";
import DataTable from "../components/ui/DataTable";
import { EmptyState, ErrorState, Skeleton } from "../components/ui/StateViews";
import StatusBadge from "../components/ui/StatusBadge";

export default function ModelsPage({ dataset = "favorita" }) {
  const [data, setData] = useState(null);
  const [pipeline, setPipeline] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    getModels(dataset)
      .then(setData)
      .catch((err) => setError(err.message || "Failed to load models"))
      .finally(() => setLoading(false));
    getPipelineStatus(dataset).then(setPipeline).catch(() => setPipeline(null));
  }, [dataset]);

  if (loading) {
    return (
      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-6">
        <Skeleton rows={4} />
      </div>
    );
  }

  if (error) {
    return <ErrorState detail={error} />;
  }

  const models = data?.items || data?.models || [];
  const isUnavailable = data?.status === "unavailable" || models.length === 0;

  return (
    <div className="space-y-4">
      {pipeline && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-900/50 px-4 py-3 text-xs">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-slate-200">Pipeline Manifest ({dataset})</span>
            <StatusBadge status={pipeline.ok ? "ok" : "unavailable"} label={pipeline.ok ? "OK" : "Unavailable"} />
          </div>
          <span className="font-mono text-slate-400">{pipeline.run_id || "—"}</span>
        </div>
      )}

      {isUnavailable ? (
        <EmptyState
          title={`No models registered for dataset "${dataset}"`}
          reason={data?.reason || "empty_for_dataset"}
        />
      ) : (
        <DataTable
          initialSortKey="version"
          columns={[
            { key: "version", label: "Version" },
            { key: "model_type", label: "Type" },
            {
              key: "status",
              label: "Status",
              render: (v) => <StatusBadge status={v === "champion" ? "promoted" : v || "ok"} label={v} />,
            },
            { key: "dataset_id", label: "Dataset", render: (v) => v || dataset },
            {
              key: "val_wql",
              label: "WQL",
              align: "right",
              render: (v, row) => {
                const val = v ?? row.metrics?.wql;
                return val != null ? Number(val).toFixed(4) : "—";
              },
            },
            {
              key: "cov80",
              label: "Cov80",
              align: "right",
              render: (v, row) => {
                const val = v ?? row.metrics?.coverage_80;
                return val != null ? `${(Number(val) * 100).toFixed(1)}%` : "—";
              },
            },
            { key: "train_end", label: "Train End" },
          ]}
          rows={models.map((m) => ({ ...m, id: m.version }))}
        />
      )}
    </div>
  );
}
