import React, { useEffect, useState } from "react";
import {
  getForecast,
  getInventoryRecommendations,
  getInventorySummary,
} from "../api/client";
import ForecastChart from "../components/charts/ForecastChart";
import { normalizeForecastResponse } from "../components/charts/normalizeForecastResponse";
import DataTable from "../components/ui/DataTable";
import FilterBar from "../components/ui/FilterBar";
import MetricStrip from "../components/ui/MetricStrip";
import { EmptyState, ErrorState, Skeleton } from "../components/ui/StateViews";

export default function InventoryPage({ dataset = "favorita", datasetSpec, selectedSeries, onSelectSeries }) {
  const maxLead = datasetSpec?.horizon || 28;
  const unit = datasetSpec?.freq?.startsWith("W") ? "w" : "d";
  const [serviceLevel, setServiceLevel] = useState(0.95);
  const [leadTimeDays, setLeadTimeDays] = useState(Math.min(7, maxLead));
  const [summary, setSummary] = useState(null);
  const [items, setItems] = useState([]);
  const [forecastData, setForecastData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    const clampedLt = Math.min(leadTimeDays, maxLead);
    Promise.all([
      getInventorySummary({ service_level: serviceLevel, lead_time_days: clampedLt, dataset }),
      getInventoryRecommendations({ service_level: serviceLevel, lead_time_days: clampedLt, limit: 50, dataset }),
    ])
      .then(([sumRes, recRes]) => {
        if (cancelled) return;
        setSummary(sumRes);
        const list = recRes.items || [];
        setItems(list);
        if (!selectedSeries && list.length > 0) {
          onSelectSeries(list[0].series_id);
        }
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || "Failed to load inventory policy.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [serviceLevel, leadTimeDays, dataset, maxLead, reloadTick]);

  useEffect(() => {
    if (!selectedSeries) return;
    const historyDays = datasetSpec?.freq?.startsWith("W") ? 365 : 90;
    getForecast(selectedSeries, { run_id: "latest", history_days: historyDays, dataset })
      .then(setForecastData)
      .catch(() => setForecastData(null));
  }, [selectedSeries, dataset, datasetSpec?.freq]);

  const kpiPayload = summary
    ? {
        scope: "selection",
        dataset,
        metrics: {
          series_count: { value: summary.n_series, unit: "series", status: "ok" },
          total_order: { value: summary.total_recommended_order, unit: "units", status: "ok" },
          avg_safety_stock: { value: summary.avg_safety_stock, unit: "units", status: "ok" },
        },
      }
    : null;

  return (
    <div className="space-y-4">
      <div className="inline-flex items-center rounded-full border border-zinc-800 bg-zinc-900/80 px-3 py-1.5 text-xs text-zinc-300">
        What-if simulation ({dataset}): On-hand stock is assumed from default periods-of-cover since
        the dataset contains no live inventory balances. Adjust service level and lead time below.
      </div>

      <FilterBar className="gap-6 text-xs">
        <div className="flex items-center gap-2">
          <span className="text-zinc-400">Service Level:</span>
          {[0.9, 0.95, 0.99].map((lvl) => (
            <button
              key={lvl}
              type="button"
              onClick={() => setServiceLevel(lvl)}
              className={`rounded-md px-2.5 py-1 transition-colors ${
                serviceLevel === lvl
                  ? "bg-white font-semibold text-zinc-950"
                  : "bg-zinc-800 font-medium text-zinc-300 hover:bg-zinc-700"
              }`}
            >
              {(lvl * 100).toFixed(0)}%
            </button>
          ))}
        </div>

        <label className="flex items-center gap-3 text-zinc-300">
          <span className="text-zinc-400">
            Lead Time: <strong className="tabular-nums text-zinc-100">{Math.min(leadTimeDays, maxLead)}{unit}</strong>
          </span>
          <input
            type="range"
            min={1}
            max={maxLead}
            value={Math.min(leadTimeDays, maxLead)}
            onChange={(e) => setLeadTimeDays(Number(e.target.value))}
            className="accent-amber-500"
          />
        </label>
      </FilterBar>

      {kpiPayload && <MetricStrip metricPayload={kpiPayload} />}

      {loading && (
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-6">
          <Skeleton rows={4} />
        </div>
      )}
      {error && <ErrorState detail={error} onRetry={() => setReloadTick((t) => t + 1)} />}
      {!loading && !error && items.length === 0 && (
        <EmptyState title="No inventory recommendations" reason={`No forecast items available for ${dataset}.`} />
      )}
      {!loading && !error && items.length > 0 && (
        <DataTable
          initialSortKey="order_qty"
          columns={[
            {
              key: "series_id",
              label: "Series",
              render: (v) => (
                <button
                  type="button"
                  onClick={() => onSelectSeries(v)}
                  className={`font-mono text-left hover:underline ${
                    v === selectedSeries ? "font-semibold text-amber-400" : "text-zinc-200"
                  }`}
                >
                  {v}
                </button>
              ),
            },
            { key: "reorder_point", label: "Reorder Point", align: "right", render: (v) => Number(v).toFixed(1) },
            { key: "safety_stock", label: "Safety Stock", align: "right", render: (v) => Number(v).toFixed(1) },
            { key: "order_qty", label: "Order Qty", align: "right", render: (v) => Number(v).toFixed(1) },
          ]}
          rows={items.map((it) => ({ ...it, id: it.series_id }))}
        />
      )}

      {forecastData && (
        <div className="space-y-2">
          <h3 className="text-sm font-semibold text-zinc-200">
            Forecast Fan: {selectedSeries}
          </h3>
          <ForecastChart chartModel={normalizeForecastResponse(forecastData, datasetSpec)} />
        </div>
      )}
    </div>
  );
}
