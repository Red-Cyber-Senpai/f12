import React from "react";

export default function FilterBar({ children, className = "" }) {
  return (
    <div
      className={`flex min-w-0 max-w-full flex-wrap items-center gap-3 rounded-lg border border-zinc-800 bg-zinc-900/60 px-4 py-2.5 ${className}`}
    >
      {children}
    </div>
  );
}
