import React, { useEffect, useState } from "react";
import { getForecast } from "../api/client";
import FanChart from "../components/FanChart";
import SeriesPicker from "../components/SeriesPicker";

export default function ForecastExplorer({ seriesList, selectedSeries, onSelectSeries }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!selectedSeries) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    getForecast(selectedSeries, { run_id: "latest", history_days: 90 })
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
  }, [selectedSeries]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <SeriesPicker
          seriesList={seriesList}
          selectedSeries={selectedSeries}
          onSelectSeries={onSelectSeries}
        />
        {data && (
          <div className="flex gap-4 text-xs text-slate-400">
            <span>
              Model: <strong className="text-slate-200">{data.model_version}</strong>
            </span>
            <span>
              Cutoff: <strong className="text-slate-200">{data.cutoff}</strong>
            </span>
            <span>
              Horizon: <strong className="text-slate-200">{data.forecast.length}d</strong>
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
        <FanChart history={data.history} forecast={data.forecast} cutoff={data.cutoff} />
      )}
    </div>
  );
}
