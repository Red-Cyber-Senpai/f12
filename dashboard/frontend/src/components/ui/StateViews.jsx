import React from "react";

export function Skeleton({ rows = 3, className = "" }) {
  return (
    <div role="status" className={`space-y-2 ${className}`} aria-busy="true" aria-label="Loading">
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="h-4 w-full rounded bg-zinc-800/80" />
      ))}
    </div>
  );
}

export function EmptyState({ title = "No data available", reason, actionLabel, onAction }) {
  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-6 text-center">
      <div className="text-sm font-medium text-zinc-200">{title}</div>
      {reason && <div className="mt-1 text-xs text-zinc-400">{reason}</div>}
      {actionLabel && onAction && (
        <button
          type="button"
          onClick={onAction}
          className="mt-3 rounded border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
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
