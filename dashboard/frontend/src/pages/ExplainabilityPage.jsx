import React, { useEffect, useState } from "react";
import { getGlobalExplain, getLocalExplain } from "../api/client";
import SeriesPicker from "../components/SeriesPicker";

export default function ExplainabilityPage({ seriesList, selectedSeries, onSelectSeries }) {
  const [globalExp, setGlobalExp] = useState(null);
  const [localExp, setLocalExp] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getGlobalExplain()
      .then(setGlobalExp)
      .catch((err) => setError(err.message || "Global explanations unavailable."));
  }, []);

  useEffect(() => {
    if (!selectedSeries) return;
    getLocalExplain(selectedSeries)
      .then((res) => {
        setLocalExp(res);
        setError(null);
      })
      .catch((err) => {
        setLocalExp(null);
        setError(err.message || "Local explanations unavailable.");
      });
  }, [selectedSeries]);

  return (
    <div className="space-y-6">
      <SeriesPicker
        seriesList={seriesList}
        selectedSeries={selectedSeries}
        onSelectSeries={onSelectSeries}
      />

      {error && (
        <div className="rounded-lg border border-amber-800/60 bg-amber-950/30 p-4 text-sm text-amber-300">
          {error}
        </div>
      )}

      <div className="grid gap-6 md:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Global Signal Source Share
          </h3>
          {!globalExp ? (
            <p className="text-xs text-slate-400">No global explanation artifact.</p>
          ) : (
            <div className="space-y-2">
              {globalExp.by_source.map((s) => (
                <div key={s.signal_source} className="flex items-center justify-between text-xs">
                  <span className="text-slate-300">{s.signal_source}</span>
                  <span className="font-mono text-sky-400">{(s.share * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Local Drivers {localExp ? `(${localExp.date})` : ""}
          </h3>
          {!localExp ? (
            <p className="text-xs text-slate-400">No local explanation for selected series.</p>
          ) : (
            <div className="space-y-2">
              <div className="mb-2 flex justify-between border-b border-slate-800 pb-2 text-xs text-slate-400">
                <span>Base: {localExp.base_value.toFixed(2)}</span>
                <span>Prediction: {localExp.prediction.toFixed(2)}</span>
              </div>
              {localExp.contributions.map((c, idx) => (
                <div key={`${c.feature}-${idx}`} className="flex items-center justify-between text-xs">
                  <span className="text-slate-300">
                    {c.feature} <span className="text-slate-500">({c.signal_source})</span>
                  </span>
                  <span
                    className={`font-mono ${
                      c.contribution >= 0 ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {c.contribution >= 0 ? "+" : ""}
                    {c.contribution.toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
