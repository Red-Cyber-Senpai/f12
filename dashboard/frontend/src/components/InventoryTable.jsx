import React, { useState } from "react";

export default function InventoryTable({ items = [], selectedSeries, onSelectSeries }) {
  const [sortKey, setSortKey] = useState("order_qty");
  const [asc, setAsc] = useState(false);

  const sorted = [...items].sort((a, b) => {
    const va = a[sortKey];
    const vb = b[sortKey];
    if (typeof va === "string") return asc ? va.localeCompare(vb) : vb.localeCompare(va);
    return asc ? va - vb : vb - va;
  });

  const toggleSort = (key) => {
    if (sortKey === key) setAsc(!asc);
    else {
      setSortKey(key);
      setAsc(false);
    }
  };

  return (
    <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-900/50">
      <table className="w-full text-left text-xs text-slate-300">
        <thead className="border-b border-slate-800 bg-slate-900 text-slate-400">
          <tr>
            <th className="cursor-pointer px-4 py-3" onClick={() => toggleSort("series_id")}>
              Series ID
            </th>
            <th className="cursor-pointer px-4 py-3" onClick={() => toggleSort("reorder_point")}>
              Reorder Point
            </th>
            <th className="cursor-pointer px-4 py-3" onClick={() => toggleSort("safety_stock")}>
              Safety Stock
            </th>
            <th className="cursor-pointer px-4 py-3" onClick={() => toggleSort("order_qty")}>
              Recommended Order
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-800">
          {sorted.map((it) => (
            <tr
              key={it.series_id}
              onClick={() => onSelectSeries(it.series_id)}
              className={`cursor-pointer hover:bg-slate-800/50 ${
                selectedSeries === it.series_id ? "bg-sky-950/40" : ""
              }`}
            >
              <td className="px-4 py-2.5 font-mono text-slate-100">{it.series_id}</td>
              <td className="px-4 py-2.5 font-mono">{it.reorder_point.toFixed(1)}</td>
              <td className="px-4 py-2.5 font-mono">{it.safety_stock.toFixed(1)}</td>
              <td className="px-4 py-2.5 font-mono text-sky-300">{it.order_qty.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
