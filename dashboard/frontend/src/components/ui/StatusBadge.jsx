import React from "react";

const STATUS_STYLES = {
  ok: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  promoted: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  unavailable: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  stale: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  rejected: "bg-red-500/15 text-red-300 border-red-500/30",
  not_applicable: "bg-zinc-800/80 text-zinc-300 border-zinc-700/70",
  retired: "bg-zinc-800/80 text-zinc-300 border-zinc-700/70",
};

const DOT_STYLES = {
  ok: "bg-emerald-400",
  promoted: "bg-emerald-400",
  unavailable: "bg-amber-400",
  stale: "bg-amber-400",
  rejected: "bg-red-400",
};

export default function StatusBadge({ status = "ok", label }) {
  const cls = STATUS_STYLES[status] || STATUS_STYLES.not_applicable;
  const dotCls = DOT_STYLES[status];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium uppercase tracking-wide tabular-nums ${cls}`}
    >
      {dotCls && <span className={`h-1.5 w-1.5 rounded-full ${dotCls}`} aria-hidden="true" />}
      {label || status}
    </span>
  );
}
