import React, { useEffect, useState } from "react";
import { getGlobalExplain, getLocalExplain } from "../api/client";
import SaliencyStrip from "../components/SaliencyStrip";
import SeriesPicker from "../components/SeriesPicker";
import Waterfall from "../components/Waterfall";
import FilterBar from "../components/ui/FilterBar";
import { EmptyState, ErrorState } from "../components/ui/StateViews";

export default function ExplainabilityPage({ dataset = "favorita", seriesList, selectedSeries, onSelectSeries }) {
  const [globalExp, setGlobalExp] = useState(null);
  const [localExp, setLocalExp] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getGlobalExplain(dataset)
      .then(setGlobalExp)
      .catch((err) => setError(err.message || "Global explanations unavailable."));
  }, [dataset]);

  useEffect(() => {
    if (!selectedSeries) return;
    getLocalExplain(selectedSeries, undefined, dataset)
      .then((res) => {
        setLocalExp(res);
        setError(null);
      })
      .catch((err) => {
        setLocalExp(null);
        setError(err.message || "Local explanations unavailable.");
      });
  }, [selectedSeries, dataset]);

  return (
    <div className="space-y-6">
      <FilterBar>
        <SeriesPicker
          seriesList={seriesList}
          selectedSeries={selectedSeries}
          onSelectSeries={onSelectSeries}
        />
      </FilterBar>

      {error && <ErrorState detail={error} />}

      <div className="grid gap-6 md:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Global Signal Source Share
          </h3>
          {!globalExp ? (
            <EmptyState title="No global explanation" reason={`No global explanation artifact for ${dataset}.`} />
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

        {localExp ? (
          <Waterfall
            baseValue={localExp.base_value}
            prediction={localExp.prediction}
            contributions={localExp.contributions}
            attributionSpace={globalExp?.attribution_space || "unit"}
            date={localExp.date}
          />
        ) : (
          <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4 text-xs text-slate-400">
            No local explanation for selected series.
          </div>
        )}
      </div>

      <SaliencyStrip saliency={localExp?.saliency || []} />
    </div>
  );
}
