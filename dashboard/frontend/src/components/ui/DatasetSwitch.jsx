import React from "react";
import { motion } from "framer-motion";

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
      className="inline-flex items-center gap-0.5 rounded-lg border border-zinc-800 bg-zinc-900/90 p-0.5 backdrop-blur-sm"
    >
      {DATASETS.map((ds) => {
        const active = dataset === ds.id;
        return (
          <button
            key={ds.id}
            type="button"
            onClick={() => handleSelect(ds.id)}
            aria-pressed={active}
            className={`relative rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
              active
                ? "font-semibold text-zinc-950"
                : "text-zinc-300 hover:bg-zinc-800/70 hover:text-zinc-100"
            }`}
          >
            {active && (
              <motion.span
                layoutId="dataset-pill"
                transition={{ type: "spring", stiffness: 450, damping: 34 }}
                className="absolute inset-0 rounded-md bg-white shadow-sm"
              />
            )}
            <span className="relative z-10">{ds.label}</span>
            <span className={`relative z-10 ml-1.5 text-[10px] ${active ? "text-zinc-700" : "text-zinc-400"}`}>
              {ds.meta}
            </span>
          </button>
        );
      })}
    </div>
  );
}
