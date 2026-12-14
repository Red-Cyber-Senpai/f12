import React from "react";

export default function DatasetSelector({ datasets = [], dataset, onChange }) {
  const active = datasets.find((d) => d.dataset_id === dataset);
  const unit = active?.freq?.startsWith("W") ? "week" : "day";

  return (
    <div className="flex items-center gap-2">
      <select
        value={dataset}
        onChange={(e) => onChange(e.target.value)}
        className="rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs font-medium text-zinc-100 focus:border-amber-500 focus:outline-none"
      >
        {datasets.map((d) => (
          <option key={d.dataset_id} value={d.dataset_id}>
            {d.dataset_id}
          </option>
        ))}
      </select>
      {active && (
        <span className="rounded bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-300">
          {active.freq} · {active.horizon}-{unit} horizon
        </span>
      )}
    </div>
  );
}
