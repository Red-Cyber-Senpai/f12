import React from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ReferenceLine,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import ChartFrame from "./ChartFrame";
import TimeSeriesTooltip from "./TimeSeriesTooltip";
import { CHART_COLORS, CHART_STROKES, formatDateByFreq } from "./chartTheme";

/**
 * Shared forecast fan chart.
 * - Exactly ONE hover guide (single Tooltip cursor, activeDot={false} on band/actual).
 * - Exactly ONE cutoff ReferenceLine + forecast-zone ReferenceArea.
 * - Single interval band [q10, q90] via Area, never two boundary lines.
 */
export default function ForecastChart({ chartModel, loading = false, error = null }) {
  const points = chartModel?.points || [];
  const cutoff = chartModel?.cutoff || null;
  const freq = chartModel?.freq || "D";
  const unit = chartModel?.unit || "units";

  const lastDate = points.length > 0 ? points[points.length - 1].date : null;
  const summary = `Forecast chart (${freq}, ${points.length} points${cutoff ? `, cutoff ${cutoff}` : ""})`;

  return (
    <ChartFrame
      loading={loading}
      error={error}
      empty={points.length === 0}
      emptyMessage="No forecast data available for this series."
      summary={summary}
    >
      <ComposedChart data={points} margin={{ top: 24, right: 20, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray={CHART_STROKES.gridDash} stroke={CHART_COLORS.grid} />
        <XAxis
          dataKey="date"
          tick={{ fill: CHART_COLORS.axisTick, fontSize: 11 }}
          tickFormatter={(val) => formatDateByFreq(val, freq, { compact: true })}
          minTickGap={24}
        />
        <YAxis tick={{ fill: CHART_COLORS.axisTick, fontSize: 11 }} />
        <Tooltip
          cursor={{ stroke: CHART_COLORS.cursor, strokeDasharray: CHART_STROKES.cursorDash }}
          content={<TimeSeriesTooltip freq={freq} unit={unit} />}
        />
        {cutoff && lastDate && (
          <ReferenceArea
            x1={cutoff}
            x2={lastDate}
            fill={CHART_COLORS.forecastZoneFill}
            fillOpacity={CHART_COLORS.forecastZoneOpacity}
          />
        )}
        {cutoff && (
          <ReferenceLine
            x={cutoff}
            stroke={CHART_COLORS.cutoff}
            strokeDasharray={CHART_STROKES.cutoffDash}
            label={{ value: "Cutoff", fill: CHART_COLORS.cutoff, fontSize: 11, position: "top" }}
          />
        )}
        <Area
          type="monotone"
          dataKey="bandRange"
          stroke="none"
          fill={CHART_COLORS.bandFill}
          fillOpacity={CHART_COLORS.bandOpacity}
          activeDot={false}
          name="P10–P90 Band"
        />
        <Line
          type="monotone"
          dataKey="actual"
          stroke={CHART_COLORS.actual}
          strokeWidth={CHART_STROKES.actualWidth}
          dot={false}
          activeDot={false}
          name="Actual Sales"
        />
        <Line
          type="monotone"
          dataKey="q50"
          stroke={CHART_COLORS.forecast}
          strokeWidth={CHART_STROKES.forecastWidth}
          dot={false}
          activeDot={{ r: 4, fill: CHART_COLORS.forecast, stroke: CHART_COLORS.tooltipBg }}
          name="Forecast P50"
        />
      </ComposedChart>
    </ChartFrame>
  );
}
