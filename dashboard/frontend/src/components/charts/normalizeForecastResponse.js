/**
 * Single adapter normalizing `/api/v1/forecast/{series_id}` payloads into
 * `{ points, cutoff, freq, unit }` for `ForecastChart`.
 *
 * Joins the last actual point seamlessly to the first forecast point in the
 * data model (no separate connector Line).
 */
export function normalizeForecastResponse(apiPayload, datasetSpec = null) {
  if (!apiPayload) {
    return {
      points: [],
      cutoff: null,
      freq: datasetSpec?.freq || "D",
      unit: datasetSpec?.target_unit || "units",
    };
  }

  const history = Array.isArray(apiPayload.history) ? apiPayload.history : [];
  const forecast = Array.isArray(apiPayload.forecast) ? apiPayload.forecast : [];
  const freq = datasetSpec?.freq || apiPayload.freq || "D";
  const unit = datasetSpec?.target_unit || apiPayload.unit || "units";
  const cutoff = apiPayload.cutoff || (history.length > 0 ? history[history.length - 1].date : null);

  const points = history.map((h) => ({
    date: h.date,
    actual: h.sales ?? h.actual ?? null,
    q10: null,
    q50: null,
    q90: null,
    bandRange: null,
    isForecast: false,
  }));

  // Seamlessly join the last actual point to the forecast line if forecast starts after cutoff
  if (points.length > 0 && forecast.length > 0) {
    const lastActual = points[points.length - 1];
    if (lastActual.actual != null && forecast[0].date !== lastActual.date) {
      lastActual.q50 = lastActual.actual;
      lastActual.q10 = lastActual.actual;
      lastActual.q90 = lastActual.actual;
      lastActual.bandRange = [lastActual.actual, lastActual.actual];
    }
  }

  for (const f of forecast) {
    const q10 = f.q10 ?? null;
    const q90 = f.q90 ?? null;
    points.push({
      date: f.date,
      actual: null,
      q10,
      q50: f.q50 ?? null,
      q90,
      bandRange: q10 != null && q90 != null ? [q10, q90] : null,
      isForecast: true,
    });
  }

  return { points, cutoff, freq, unit };
}
