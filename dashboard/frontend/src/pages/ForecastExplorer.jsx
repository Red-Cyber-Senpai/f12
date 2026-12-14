import React, { useEffect, useState } from "react";
import { getForecast, getSeriesError } from "../api/client";
import ForecastChart from "../components/charts/ForecastChart";
import { formatHorizonLabel } from "../components/charts/chartTheme";
import { normalizeForecastResponse } from "../components/charts/normalizeForecastResponse";
import SeriesPicker from "../components/SeriesPicker";
import DataTable from "../components/ui/DataTable";
import FilterBar from "../components/ui/FilterBar";
import MetricStrip from "../components/ui/MetricStrip";
import { EmptyState, ErrorState, Skeleton } from "../components/ui/StateViews";
import StatusBadge from "../components/ui/StatusBadge";

export default function ForecastExplorer({
  dataset = "favorita",
  datasetSpec,
  seriesList,
  selectedSeries,
  onSelectSeries,
}) {
  const [data, setData] = useState(null);
  const [seriesErr, setSeriesErr] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    if (!selectedSeries) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    getSeriesError(selectedSeries, dataset)
      .then((res) => {
        if (!cancelled) setSeriesErr(res);
      })
      .catch(() => {
        if (!cancelled) setSeriesErr(null);
      });
    const historyDays = datasetSpec?.freq === "W-FRI" ? 365 : 90;
    getForecast(selectedSeries, { run_id: "latest", history_days: historyDays, dataset })
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setData(null);
          setError(err.message || "Failed to load forecast.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedSeries, dataset, datasetSpec?.freq, reloadTick]);

  const selectionPayload = seriesErr
    ? {
        scope: "selection",
        dataset,
        metrics: {
          wape: { value: seriesErr.wape, unit: "%", status: seriesErr.wape != null ? "ok" : "unavailable" },
          wql: { value: seriesErr.wql, unit: "ratio", status: seriesErr.wql != null ? "ok" : "unavailable" },
          mae: { value: seriesErr.mae, unit: "units", status: seriesErr.mae != null ? "ok" : "unavailable" },
        },
      }
    : null;

  return (
    <div className="space-y-4">
      <FilterBar className="justify-between">
        <SeriesPicker
          seriesList={seriesList}
          selectedSeries={selectedSeries}
          onSelectSeries={onSelectSeries}
        />
        {data && (
          <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400">
            {seriesErr?.volume_class && (
              <StatusBadge status="ok" label={`${seriesErr.volume_class} volume`} />
            )}
            <span>
              Model: <strong className="text-slate-200">{data.model_version}</strong>
            </span>
            <span>
              Cutoff: <strong className="text-slate-200">{data.cutoff}</strong>
            </span>
            <span>
              Horizon:{" "}
              <strong className="text-slate-200">
                {formatHorizonLabel(data.forecast?.length, datasetSpec?.freq || "D")}
              </strong>
            </span>
          </div>
        )}
      </FilterBar>

      {selectionPayload && <MetricStrip metricPayload={selectionPayload} />}

      {loading && (
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-6">
          <Skeleton rows={4} />
        </div>
      )}
      {error && <ErrorState detail={error} onRetry={() => setReloadTick((t) => t + 1)} />}
      {!loading && !error && !data && (
        <EmptyState title="No forecast selected" reason="Select a series to view its forecast." />
      )}
      {!loading && !error && data && (
        <>
          <ForecastChart chartModel={normalizeForecastResponse(data, datasetSpec)} />
          {Array.isArray(data.forecast) && data.forecast.length > 0 && (
            <DataTable
              initialSortKey="date"
              columns={[
                { key: "date", label: "Date" },
                { key: "q10", label: "P10", align: "right", render: (v) => Number(v).toFixed(2) },
                { key: "q50", label: "P50", align: "right", render: (v) => Number(v).toFixed(2) },
                { key: "q90", label: "P90", align: "right", render: (v) => Number(v).toFixed(2) },
              ]}
              rows={data.forecast.slice(0, 14).map((r) => ({ ...r, id: r.date }))}
            />
          )}
        </>
      )}
    </div>
  );
}
