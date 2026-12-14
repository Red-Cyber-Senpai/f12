import React, { useMemo, useState } from "react";

export default function DataTable({ columns = [], rows = [], initialSortKey = null }) {
  const [sortKey, setSortKey] = useState(initialSortKey);
  const [sortAsc, setSortAsc] = useState(true);

  const sortedRows = useMemo(() => {
    if (!sortKey) return rows;
    return [...rows].sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (av == null && bv == null) return 0;
      if (av == null) return 1;
      if (bv == null) return -1;
      if (typeof av === "number" && typeof bv === "number") {
        return sortAsc ? av - bv : bv - av;
      }
      return sortAsc
        ? String(av).localeCompare(String(bv))
        : String(bv).localeCompare(String(av));
    });
  }, [rows, sortKey, sortAsc]);

  const toggleSort = (key) => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      setSortAsc(true);
    }
  };

  return (
    <div
      tabIndex={0}
      className="max-w-full overflow-x-auto rounded-lg border border-slate-800 bg-slate-900/50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500/60"
    >
      <table className="w-full border-collapse text-left text-xs">
        <thead className="sticky top-0 bg-slate-900 text-slate-400">
          <tr className="border-b border-slate-800">
            {columns.map((col) => {
              const isSorted = sortKey === col.key;
              const ariaSort = isSorted ? (sortAsc ? "ascending" : "descending") : "none";
              return (
                <th
                  key={col.key}
                  scope="col"
                  aria-sort={col.sortable !== false ? ariaSort : undefined}
                  className={`px-3 py-2 font-medium ${col.align === "right" ? "text-right" : ""}`}
                >
                  {col.sortable !== false ? (
                    <button
                      type="button"
                      onClick={() => toggleSort(col.key)}
                      className="inline-flex items-center gap-1 rounded hover:text-slate-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500/60"
                    >
                      <span>{col.label}</span>
                      {isSorted ? (sortAsc ? "↑" : "↓") : ""}
                    </button>
                  ) : (
                    col.label
                  )}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-800/70 tabular-nums text-slate-200">
          {sortedRows.map((row, idx) => (
            <tr key={row.id || idx} className="hover:bg-slate-800/40">
              {columns.map((col) => (
                <td
                  key={col.key}
                  className={`px-3 py-2 ${col.align === "right" ? "text-right" : ""}`}
                >
                  {col.render ? col.render(row[col.key], row) : row[col.key] ?? "—"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
