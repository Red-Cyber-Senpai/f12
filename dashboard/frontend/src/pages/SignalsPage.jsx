import React, { useEffect, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import ChartFrame from "../components/charts/ChartFrame";
import TimeSeriesTooltip from "../components/charts/TimeSeriesTooltip";
import { CHART_COLORS, CHART_STROKES, formatDateByFreq } from "../components/charts/chartTheme";
import {
  getSeriesSignals,
  getSignalAblation,
  getSignals,
  getSignalsCompare,
} from "../api/client";
import SeriesPicker from "../components/SeriesPicker";
import FilterBar from "../components/ui/FilterBar";

function SignalChart({ title, data, dataKey, color, freq = "D" }) {
  return (
    <ChartFrame
      title={title}
      heightClass="h-56"
      empty={!data || data.length === 0}
      emptyMessage={`No ${title.toLowerCase()} data available.`}
      summary={`${title} time series (${data?.length || 0} points)`}
    >
      <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray={CHART_STROKES.gridDash} stroke={CHART_COLORS.grid} />
        <XAxis
          dataKey="date"
          tick={{ fill: CHART_COLORS.axisTick, fontSize: 10 }}
          tickFormatter={(val) => formatDateByFreq(val, freq, { compact: true })}
          minTickGap={24}
        />
        <YAxis tick={{ fill: CHART_COLORS.axisTick, fontSize: 10 }} />
        <Tooltip
          cursor={{ stroke: CHART_COLORS.cursor, strokeDasharray: CHART_STROKES.cursorDash }}
          content={<TimeSeriesTooltip freq={freq} unit="" />}
        />
        <Line type="monotone" dataKey={dataKey} stroke={color} strokeWidth={2} dot={false} />
      </LineChart>
    </ChartFrame>
  );
}

export default function SignalsPage({ dataset = "favorita", seriesList, selectedSeries, onSelectSeries }) {
  const [status, setStatus] = useState(null);
  const [points, setPoints] = useState([]);
  const [ablation, setAblation] = useState(null);
  const [compare, setCompare] = useState(null);

  useEffect(() => {
    getSignals(dataset).then(setStatus).catch(() => setStatus(null));
    getSignalAblation(dataset).then(setAblation).catch(() => setAblation(null));
    getSignalsCompare().then(setCompare).catch(() => setCompare(null));
  }, [dataset]);

  useEffect(() => {
    if (!selectedSeries) return;
    getSeriesSignals(selectedSeries, 90, dataset)
      .then((res) => setPoints(res.points || []))
      .catch(() => setPoints([]));
  }, [selectedSeries, dataset]);

  return (
    <div className="space-y-6">
      <FilterBar>
        <SeriesPicker
          seriesList={seriesList}
          selectedSeries={selectedSeries}
          onSelectSeries={onSelectSeries}
        />
      </FilterBar>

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

      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-200">
            Signal Ablation (ΔWQL with 95% Bootstrap CIs)
          </h3>
          <div className="flex flex-wrap gap-2 text-[11px]">
            {ablation?.panel_signals?.search_trends?.families_total && (
              <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-300">
                Trends: {ablation.panel_signals.search_trends.families_covered} /{" "}
                {ablation.panel_signals.search_trends.families_total} families
              </span>
            )}
            {ablation?.panel_signals?.weather_fc_method && (
              <span className="rounded bg-amber-500/20 px-2 py-0.5 text-amber-300">
                Weather *_fc: {ablation.panel_signals.weather_fc_method} (seeded proxy)
              </span>
            )}
          </div>
        </div>
        {!ablation?.available ? (
          <p className="text-xs text-slate-400">Awaiting signal ablation CI artifact.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Dropped Source</th>
                  <th className="py-2 pr-4">ΔWQL</th>
                  <th className="py-2 pr-4">95% CI</th>
                  <th className="py-2 pr-4">ΔMAE</th>
                  <th className="py-2">Significance</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {(ablation.rows || []).map((r) => (
                  <tr key={r.dropped_source}>
                    <td className="py-2 pr-4 font-mono text-slate-100">{r.dropped_source}</td>
                    <td className="py-2 pr-4 font-mono">{Number(r.delta_wql).toFixed(4)}</td>
                    <td className="py-2 pr-4 font-mono text-slate-400">
                      [{Number(r.delta_wql_ci_low).toFixed(4)}, {Number(r.delta_wql_ci_high).toFixed(4)}]
                    </td>
                    <td className="py-2 pr-4 font-mono">{Number(r.delta_mae ?? 0).toFixed(2)}</td>
                    <td className="py-2">
                      <span
                        className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                          r.significant
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-slate-700 text-slate-300"
                        }`}
                      >
                        {r.significant ? "Significant" : "Noise (CI crosses 0)"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {compare?.datasets && (
        <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Cross-Dataset Signal Evidence (Favorita vs. Walmart)
          </h3>
          <div className="grid gap-6 md:grid-cols-2">
            {["favorita", "walmart"].map((dsName) => {
              const ds = compare.datasets[dsName];
              const shares = Object.entries(ds?.shap_source_shares || {});
              const rows = ds?.ablation?.rows || [];
              return (
                <div key={dsName} className="space-y-3 rounded border border-slate-800 bg-slate-950/50 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wider text-sky-300">
                      {dsName}
                    </span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-300">
                      {dsName === "favorita"
                        ? ds?.panel_signals?.weather_fc_method || "seeded_noise_proxy"
                        : "exog: past_observed"}
                    </span>
                  </div>
                  {rows.length === 0 ? (
                    <p className="text-xs text-slate-400">Awaiting {dsName} ablation artifact.</p>
                  ) : (
                    <div className="space-y-1 text-xs">
                      {rows.map((r) => (
                        <div key={r.dropped_source} className="flex items-center justify-between">
                          <span className="font-mono text-slate-300">{r.dropped_source}</span>
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-slate-200">
                              ΔWQL {Number(r.delta_wql).toFixed(4)}
                            </span>
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] ${
                                r.significant
                                  ? "bg-emerald-500/20 text-emerald-300"
                                  : "bg-slate-700 text-slate-300"
                              }`}
                            >
                              {r.significant ? "Significant" : "Noise"}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                  {shares.length > 0 && (
                    <div className="border-t border-slate-800 pt-2">
                      <p className="mb-1 text-[11px] font-medium text-slate-400">SHAP Source Shares</p>
                      <div className="space-y-1 text-xs">
                        {shares.map(([src, val]) => (
                          <div key={src} className="flex items-center justify-between">
                            <span className="text-slate-300">{src}</span>
                            <span className="font-mono text-sky-400">{(Number(val) * 100).toFixed(1)}%</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
