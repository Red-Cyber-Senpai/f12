import React from "react";

const STATUS_STYLES = {
  ok: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  promoted: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  unavailable: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  stale: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  rejected: "bg-red-500/15 text-red-300 border-red-500/30",
  not_applicable: "bg-slate-700/40 text-slate-300 border-slate-600/40",
  retired: "bg-slate-700/40 text-slate-300 border-slate-600/40",
};

export default function StatusBadge({ status = "ok", label }) {
  const cls = STATUS_STYLES[status] || STATUS_STYLES.not_applicable;
  return (
    <span
      className={`inline-flex items-center rounded border px-2 py-0.5 text-[11px] font-medium uppercase tracking-wide ${cls}`}
    >
      {label || status}
    </span>
  );
}
