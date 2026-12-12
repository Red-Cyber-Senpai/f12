import React, { useEffect, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getSeriesSignals, getSignals } from "../api/client";
import SeriesPicker from "../components/SeriesPicker";

function SignalChart({ title, data, dataKey, color }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
      <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
        {title}
      </h4>
      <div className="h-44 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="date" tick={{ fill: "#94a3b8", fontSize: 10 }} minTickGap={24} />
            <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                borderColor: "#334155",
                color: "#f8fafc",
                fontSize: "12px",
              }}
            />
            <Line type="monotone" dataKey={dataKey} stroke={color} strokeWidth={2} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export default function SignalsPage({ seriesList, selectedSeries, onSelectSeries }) {
  const [status, setStatus] = useState(null);
  const [points, setPoints] = useState([]);

  useEffect(() => {
    getSignals().then(setStatus).catch(() => setStatus(null));
  }, []);

  useEffect(() => {
    if (!selectedSeries) return;
    getSeriesSignals(selectedSeries, 90)
      .then((res) => setPoints(res.points || []))
      .catch(() => setPoints([]));
  }, [selectedSeries]);

  return (
    <div className="space-y-6">
      <SeriesPicker
        seriesList={seriesList}
        selectedSeries={selectedSeries}
        onSelectSeries={onSelectSeries}
      />

      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
        <h3 className="mb-3 text-sm font-semibold text-slate-200">
          Signal Coverage & Freshness {status?.date_max ? `(Panel max: ${status.date_max})` : ""}
        </h3>
        {!status || (status.signals || []).length === 0 ? (
          <p className="text-xs text-slate-400">No signal coverage metadata available.</p>
        ) : (
          <div className="grid gap-3 sm:grid-cols-2 md:grid-cols-3">
            {status.signals.map((s) => (
              <div
                key={s.source}
                className="rounded border border-slate-800 bg-slate-950/60 p-3 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="font-medium text-slate-200">{s.source}</span>
                  <span
                    className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                      s.stale
                        ? "bg-amber-500/20 text-amber-300"
                        : "bg-emerald-500/20 text-emerald-300"
                    }`}
                  >
                    {s.stale ? "stale" : "fresh"}
                  </span>
                </div>
                <p className="mt-1 text-slate-400">
                  Coverage: <strong className="text-slate-200">{s.coverage_pct.toFixed(1)}%</strong>
                </p>
                <p className="text-slate-500">Last date: {s.last_date || "—"}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {points.length > 0 && (
        <div className="grid gap-4 md:grid-cols-2">
          <SignalChart title="Max Temperature (°C)" data={points} dataKey="temp_max_c" color="#f59e0b" />
          <SignalChart title="Precipitation (mm)" data={points} dataKey="precip_mm" color="#38bdf8" />
          <SignalChart title="Search Index" data={points} dataKey="search_index" color="#a78bfa" />
          <SignalChart title="Oil Price (WTI)" data={points} dataKey="oil_price" color="#34d399" />
        </div>
      )}
    </div>
  );
}
