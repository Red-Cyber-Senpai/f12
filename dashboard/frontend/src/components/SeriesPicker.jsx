import React from "react";

export default function SeriesPicker({
  seriesList = [],
  selectedSeries,
  onSelectSeries,
}) {
  return (
    <div className="flex flex-wrap items-center gap-3">
      <label className="text-xs font-medium uppercase tracking-wider text-zinc-400">
        Series
      </label>
      <select
        aria-label="Select series"
        value={selectedSeries || ""}
        onChange={(e) => onSelectSeries(e.target.value)}
        className="max-w-full min-w-0 rounded-md border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-sm text-zinc-100 focus:border-amber-500 focus:outline-none"
      >
        {seriesList.map((s) => (
          <option key={s.series_id} value={s.series_id}>
            Store {s.store_nbr} · {s.family} ({s.series_id})
          </option>
        ))}
      </select>
    </div>
  );
}
