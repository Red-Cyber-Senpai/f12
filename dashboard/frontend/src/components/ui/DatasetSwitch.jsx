import React from "react";

const DATASETS = [
  { id: "favorita", label: "Favorita", meta: "D · 28d" },
  { id: "walmart", label: "Walmart", meta: "W-FRI · 13w" },
];

export default function DatasetSwitch({ dataset = "favorita", onChange }) {
  const handleSelect = (id) => {
    if (typeof window !== "undefined") {
      const url = new URL(window.location.href);
      url.searchParams.set("dataset", id);
      window.history.replaceState({}, "", url.toString());
    }
    onChange?.(id);
  };

  return (
    <div
      role="group"
      aria-label="Dataset selector"
      className="inline-flex rounded-md border border-slate-700 bg-slate-900 p-0.5"
    >
      {DATASETS.map((ds) => {
        const active = dataset === ds.id;
        return (
          <button
            key={ds.id}
            type="button"
            onClick={() => handleSelect(ds.id)}
            aria-pressed={active}
            className={`rounded px-2.5 py-1 text-xs font-medium transition-colors ${
              active
                ? "bg-sky-700 text-white"
                : "text-slate-300 hover:bg-slate-800 hover:text-slate-100"
            }`}
          >
            <span>{ds.label}</span>
            <span className={`ml-1.5 text-[10px] ${active ? "text-sky-100" : "text-slate-300"}`}>{ds.meta}</span>
          </button>
        );
      })}
    </div>
  );
}
