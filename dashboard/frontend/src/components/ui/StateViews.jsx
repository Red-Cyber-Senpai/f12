import React from "react";

export function Skeleton({ rows = 3, className = "" }) {
  return (
    <div role="status" className={`space-y-2 ${className}`} aria-busy="true" aria-label="Loading">
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="h-4 w-full rounded bg-slate-800/80" />
      ))}
    </div>
  );
}

export function EmptyState({ title = "No data available", reason, actionLabel, onAction }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-6 text-center">
      <div className="text-sm font-medium text-slate-200">{title}</div>
      {reason && <div className="mt-1 text-xs text-slate-400">{reason}</div>}
      {actionLabel && onAction && (
        <button
          type="button"
          onClick={onAction}
          className="mt-3 rounded border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          {actionLabel}
        </button>
      )}
    </div>
  );
}

export function ErrorState({ title = "Failed to load data", detail, onRetry }) {
  return (
    <div
      role="alert"
      className="rounded-lg border border-red-800/60 bg-red-950/30 p-4 text-sm text-red-200"
    >
      <div className="font-medium">{title}</div>
      {detail && <div className="mt-1 font-mono text-xs text-red-300/90">{detail}</div>}
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="mt-3 rounded border border-red-700/60 bg-red-900/40 px-3 py-1 text-xs font-medium text-red-100 hover:bg-red-900/70"
        >
          Retry
        </button>
      )}
    </div>
  );
}
