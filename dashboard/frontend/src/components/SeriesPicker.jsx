import React from "react";

export default function SeriesPicker({
  stores = [],
  families = [],
  storeNbr,
  family,
  onStoreChange,
  onFamilyChange,
}) {
  return (
    <div style={{ display: "flex", gap: "12px", alignItems: "center", flexWrap: "wrap" }}>
      <label style={{ display: "flex", flexDirection: "column", fontSize: "12px", gap: "4px" }}>
        <span>Store</span>
        <select
          value={storeNbr}
          onChange={(e) => onStoreChange(Number(e.target.value))}
          style={{ padding: "6px 10px", borderRadius: "6px", border: "1px solid #cbd5e1" }}
        >
          {stores.map((s) => (
            <option key={s} value={s}>
              Store {s}
            </option>
          ))}
        </select>
      </label>

      <label style={{ display: "flex", flexDirection: "column", fontSize: "12px", gap: "4px" }}>
        <span>Product Family</span>
        <select
          value={family}
          onChange={(e) => onFamilyChange(e.target.value)}
          style={{ padding: "6px 10px", borderRadius: "6px", border: "1px solid #cbd5e1" }}
        >
          {families.map((f) => (
            <option key={f} value={f}>
              {f}
            </option>
          ))}
        </select>
      </label>
    </div>
  );
}
