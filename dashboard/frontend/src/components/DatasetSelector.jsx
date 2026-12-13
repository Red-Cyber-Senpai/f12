import React from "react";

export default function DatasetSelector({ datasets = [], dataset, onChange }) {
  const active = datasets.find((d) => d.dataset_id === dataset);
  const unit = active?.freq?.startsWith("W") ? "week" : "day";

  return (
    <div className="flex items-center gap-2">
      <select
        value={dataset}
        onChange={(e) => onChange(e.target.value)}
        className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-100 focus:border-sky-500 focus:outline-none"
      >
        {datasets.map((d) => (
          <option key={d.dataset_id} value={d.dataset_id}>
            {d.dataset_id}
          </option>
        ))}
      </select>
      {active && (
        <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
          {active.freq} · {active.horizon}-{unit} horizon
        </span>
      )}
    </div>
  );
}
