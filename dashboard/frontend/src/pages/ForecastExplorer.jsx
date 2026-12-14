import React, { useEffect, useState } from "react";
import { getForecast, getSeriesError } from "../api/client";
import ForecastChart from "../components/charts/ForecastChart";
import { formatHorizonLabel } from "../components/charts/chartTheme";
import { normalizeForecastResponse } from "../components/charts/normalizeForecastResponse";
import SeriesPicker from "../components/SeriesPicker";

const VOL_BADGE = {
  low: { label: "Low Volume", cls: "bg-slate-700 text-slate-200" },
  medium: { label: "Medium Volume", cls: "bg-sky-500/20 text-sky-300" },
  high: { label: "High Volume", cls: "bg-emerald-500/20 text-emerald-300" },
};

export default function ForecastExplorer({ dataset = "favorita", datasetSpec, seriesList, selectedSeries, onSelectSeries }) {
  const [data, setData] = useState(null);
  const [seriesErr, setSeriesErr] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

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
  }, [selectedSeries, dataset]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <SeriesPicker
          seriesList={seriesList}
          selectedSeries={selectedSeries}
          onSelectSeries={onSelectSeries}
        />
        {data && (
          <div className="flex flex-wrap items-center gap-4 text-xs text-slate-400">
            {seriesErr && (
              <>
                <span
                  className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                    (VOL_BADGE[seriesErr.volume_class] || VOL_BADGE.low).cls
                  }`}
                >
                  {(VOL_BADGE[seriesErr.volume_class] || VOL_BADGE.low).label}
                </span>
                <span
                  title="MAE alone misleads across scales (e.g. a 0–19 unit low-volume series vs a 500-unit series). WAPE and WQL normalize error by realized demand."
                  className="cursor-help underline decoration-dotted"
                >
                  WAPE: <strong className="text-sky-300">{(seriesErr.wape * 100).toFixed(1)}%</strong>
                </span>
                <span>
                  WQL: <strong className="text-slate-200">{seriesErr.wql.toFixed(4)}</strong>
                </span>
                <span>
                  MAE: <strong className="text-slate-200">{seriesErr.mae.toFixed(2)}</strong>
                </span>
              </>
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
                {formatHorizonLabel(data.forecast.length, datasetSpec?.freq || "D")}
              </strong>
            </span>
          </div>
        )}
      </div>

      {loading && (
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-6 text-sm text-slate-400">
          Loading forecast...
        </div>
      )}
      {error && (
        <div className="rounded-lg border border-amber-800/60 bg-amber-950/30 p-4 text-sm text-amber-300">
          {error}
        </div>
      )}
      {!loading && !error && data && (
        <ForecastChart chartModel={normalizeForecastResponse(data, datasetSpec)} />
      )}
    </div>
  );
}
