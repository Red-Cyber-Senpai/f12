import React, { useEffect, useState } from "react";
import {
  getForecast,
  getInventoryRecommendations,
  getInventorySummary,
} from "../api/client";
import ForecastChart from "../components/charts/ForecastChart";
import { normalizeForecastResponse } from "../components/charts/normalizeForecastResponse";
import InventoryTable from "../components/InventoryTable";
import StockoutGauge from "../components/StockoutGauge";

export default function InventoryPage({ dataset = "favorita", datasetSpec, selectedSeries, onSelectSeries }) {
  const maxLead = datasetSpec?.horizon || 28;
  const unit = datasetSpec?.freq?.startsWith("W") ? "w" : "d";
  const [serviceLevel, setServiceLevel] = useState(0.95);
  const [leadTimeDays, setLeadTimeDays] = useState(Math.min(7, maxLead));
  const [summary, setSummary] = useState(null);
  const [items, setItems] = useState([]);
  const [forecastData, setForecastData] = useState(null);

  useEffect(() => {
    const clampedLt = Math.min(leadTimeDays, maxLead);
    getInventorySummary({ service_level: serviceLevel, lead_time_days: clampedLt, dataset })
      .then(setSummary)
      .catch(() => setSummary(null));
    getInventoryRecommendations({
      service_level: serviceLevel,
      lead_time_days: clampedLt,
      limit: 50,
      dataset,
    })
      .then((res) => {
        setItems(res.items || []);
        if (!selectedSeries && res.items?.length > 0) {
          onSelectSeries(res.items[0].series_id);
        }
      })
      .catch(() => setItems([]));
  }, [serviceLevel, leadTimeDays, dataset, maxLead]);

  useEffect(() => {
    if (!selectedSeries) return;
    getForecast(selectedSeries, { run_id: "latest", history_days: 60, dataset })
      .then(setForecastData)
      .catch(() => setForecastData(null));
  }, [selectedSeries, dataset]);

  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-amber-800/50 bg-amber-950/20 px-4 py-3 text-xs text-amber-200">
        What-if simulation ({dataset}): On-hand stock is assumed from default days-of-cover since
        the dataset contains no live inventory balances. Adjust service level and lead time below.
      </div>

      <div className="flex flex-wrap items-center gap-6 rounded-lg border border-slate-800 bg-slate-900/50 p-4 text-xs">
        <div className="flex items-center gap-2">
          <span className="text-slate-400">Service Level:</span>
          {[0.9, 0.95, 0.99].map((lvl) => (
            <button
              key={lvl}
              type="button"
              onClick={() => setServiceLevel(lvl)}
              className={`rounded px-2.5 py-1 font-mono ${
                serviceLevel === lvl
                  ? "bg-sky-500/20 text-sky-300"
                  : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              {(lvl * 100).toFixed(0)}%
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3">
          <span className="text-slate-400">
            Lead Time: {Math.min(leadTimeDays, maxLead)}{unit}
          </span>
          <input
            type="range"
            min={1}
            max={maxLead}
            value={Math.min(leadTimeDays, maxLead)}
            onChange={(e) => setLeadTimeDays(Number(e.target.value))}
            className="accent-sky-400"
          />
        </div>
      </div>

      <div className="grid gap-4 md:grid-cols-4">
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <p className="text-xs text-slate-400">Series Covered</p>
          <p className="mt-1 text-xl font-semibold text-white">{summary?.n_series ?? "—"}</p>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <p className="text-xs text-slate-400">Total Recommended Order</p>
          <p className="mt-1 font-mono text-xl font-semibold text-sky-300">
            {summary ? summary.total_recommended_order.toFixed(0) : "—"}
          </p>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <p className="text-xs text-slate-400">Avg Safety Stock</p>
          <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
            {summary ? summary.avg_safety_stock.toFixed(1) : "—"}
          </p>
        </div>
        <StockoutGauge serviceLevel={serviceLevel} />
      </div>

      <InventoryTable
        items={items}
        selectedSeries={selectedSeries}
        onSelectSeries={onSelectSeries}
      />

      {forecastData && (
        <div className="space-y-2">
          <h3 className="text-sm font-semibold text-slate-200">
            Forecast Fan: {selectedSeries}
          </h3>
          <ForecastChart chartModel={normalizeForecastResponse(forecastData, datasetSpec)} />
        </div>
      )}
    </div>
  );
}
