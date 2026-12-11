import React from "react";

export default function FanChart({ history = [], forecast = [] }) {
  if (!history.length && !forecast.length) {
    return (
      <div style={{ padding: "24px", border: "1px dashed #cbd5e1", borderRadius: "8px", color: "#64748b" }}>
        No series data available.
      </div>
    );
  }

  return (
    <div style={{ border: "1px solid #e2e8f0", borderRadius: "8px", padding: "16px", background: "#fff" }}>
      <h3 style={{ margin: "0 0 12px 0", fontSize: "15px" }}>
        Forecast &amp; 80% Prediction Interval (Q10 / Q50 / Q90)
      </h3>
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "13px" }}>
          <thead>
            <tr style={{ borderBottom: "1px solid #e2e8f0", textAlign: "left" }}>
              <th style={{ padding: "6px 8px" }}>Date</th>
              <th style={{ padding: "6px 8px" }}>Q10</th>
              <th style={{ padding: "6px 8px" }}>Q50 (Median)</th>
              <th style={{ padding: "6px 8px" }}>Q90</th>
            </tr>
          </thead>
          <tbody>
            {forecast.map((row, idx) => (
              <tr key={row.date || idx} style={{ borderBottom: "1px solid #f1f5f9" }}>
                <td style={{ padding: "6px 8px" }}>{row.date}</td>
                <td style={{ padding: "6px 8px" }}>{Number(row.q10 ?? 0).toFixed(2)}</td>
                <td style={{ padding: "6px 8px", fontWeight: 600 }}>{Number(row.q50 ?? 0).toFixed(2)}</td>
                <td style={{ padding: "6px 8px" }}>{Number(row.q90 ?? 0).toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
