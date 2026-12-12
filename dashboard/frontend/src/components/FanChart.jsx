import React from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function FanChart({ history = [], forecast = [], cutoff }) {
  const data = [
    ...history.map((h) => ({
      date: h.date,
      actual: h.sales,
    })),
    ...forecast.map((f) => ({
      date: f.date,
      q10: f.q10,
      q50: f.q50,
      q90: f.q90,
      band: [f.q10, f.q90],
    })),
  ];

  if (data.length === 0) {
    return (
      <div className="flex h-72 items-center justify-center rounded-lg border border-slate-800 bg-slate-900/50 text-sm text-slate-400">
        No forecast data available for this series.
      </div>
    );
  }

  return (
    <div className="h-80 w-full rounded-lg border border-slate-800 bg-slate-900/50 p-4">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
          <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 11 }} minTickGap={24} />
          <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
          <Tooltip
            contentStyle={{
              backgroundColor: "#0f172a",
              borderColor: "#334155",
              color: "#f8fafc",
              fontSize: "12px",
            }}
          />
          {cutoff && (
            <ReferenceLine
              x={cutoff}
              stroke="#f59e0b"
              strokeDasharray="4 4"
              label={{ value: "Cutoff", fill: "#f59e0b", fontSize: 11, position: "top" }}
            />
          )}
          <Area
            type="monotone"
            dataKey="band"
            stroke="none"
            fill="#38bdf8"
            fillOpacity={0.2}
            name="P10–P90 Band"
          />
          <Line
            type="monotone"
            dataKey="actual"
            stroke="#e2e8f0"
            strokeWidth={2}
            dot={false}
            name="Actual Sales"
          />
          <Line
            type="monotone"
            dataKey="q50"
            stroke="#38bdf8"
            strokeWidth={2}
            dot={false}
            name="Forecast P50"
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
