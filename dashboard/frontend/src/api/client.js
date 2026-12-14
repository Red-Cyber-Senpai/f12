const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

async function request(path) {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = body.detail;
    } catch {
      // ignore non-JSON error body
    }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export function getDatasets() {
  return request("/api/v1/datasets");
}

export function getHealth(dataset = "favorita") {
  return request(`/api/v1/health?dataset=${encodeURIComponent(dataset)}`);
}

export function getSeries({ store_nbr, family, dataset = "favorita" } = {}) {
  const params = new URLSearchParams({ dataset });
  if (store_nbr !== undefined && store_nbr !== "") params.set("store_nbr", String(store_nbr));
  if (family) params.set("family", family);
  return request(`/api/v1/series?${params.toString()}`);
}

export function getForecast(seriesId, { run_id = "latest", history_days = 90, dataset = "favorita" } = {}) {
  const params = new URLSearchParams({
    run_id,
    history_days: String(history_days),
    dataset,
  });
  return request(`/api/v1/forecast/${encodeURIComponent(seriesId)}?${params.toString()}`);
}

export function getGlobalExplain(dataset = "favorita") {
  return request(`/api/v1/explain/global?dataset=${encodeURIComponent(dataset)}`);
}

export function getLocalExplain(seriesId, date, dataset = "favorita") {
  const params = new URLSearchParams({ dataset });
  if (date) params.set("date", date);
  return request(`/api/v1/explain/${encodeURIComponent(seriesId)}?${params.toString()}`);
}

export function getModels(dataset = "favorita") {
  return request(`/api/v1/models?dataset=${encodeURIComponent(dataset)}`);
}

export function getAdaptationEvents(limit = 50, dataset = "favorita") {
  return request(`/api/v1/adaptation/events?limit=${limit}&dataset=${encodeURIComponent(dataset)}`);
}

export function getDriftReport(asOf, dataset = "favorita") {
  const params = new URLSearchParams({ dataset });
  if (asOf) params.set("as_of", asOf);
  return request(`/api/v1/monitoring/drift?${params.toString()}`);
}

export function getErrorSummary(asOf, dataset = "favorita") {
  const params = new URLSearchParams({ dataset });
  if (asOf) params.set("as_of", asOf);
  return request(`/api/v1/monitoring/errors?${params.toString()}`);
}

export function getSignals(dataset = "favorita") {
  return request(`/api/v1/signals?dataset=${encodeURIComponent(dataset)}`);
}

export function getSeriesSignals(seriesId, days = 90, dataset = "favorita") {
  return request(
    `/api/v1/signals/${encodeURIComponent(seriesId)}?days=${days}&dataset=${encodeURIComponent(dataset)}`
  );
}

export function getInventoryRecommendations({
  service_level = 0.95,
  lead_time_days = 7,
  limit = 100,
  dataset = "favorita",
} = {}) {
  const params = new URLSearchParams({
    service_level: String(service_level),
    lead_time_days: String(lead_time_days),
    limit: String(limit),
    dataset,
  });
  return request(`/api/v1/inventory/recommendations?${params.toString()}`);
}

export function getInventorySummary({
  service_level = 0.95,
  lead_time_days = 7,
  dataset = "favorita",
} = {}) {
  const params = new URLSearchParams({
    service_level: String(service_level),
    lead_time_days: String(lead_time_days),
    dataset,
  });
  return request(`/api/v1/inventory/summary?${params.toString()}`);
}

export function getSeriesError(seriesId, dataset = "favorita") {
  return request(
    `/api/v1/monitoring/errors/series/${encodeURIComponent(seriesId)}?dataset=${encodeURIComponent(dataset)}`
  );
}

export function getWorstSeriesErrors(limit = 15, dataset = "favorita") {
  return request(
    `/api/v1/monitoring/errors/worst?limit=${limit}&dataset=${encodeURIComponent(dataset)}`
  );
}

export function getReplaySummary(dataset = "favorita") {
  return request(`/api/v1/adaptation/replay-summary?dataset=${encodeURIComponent(dataset)}`);
}

export function getPipelineStatus() {
  return request("/api/v1/pipeline/status");
}

export function getSignalAblation(dataset = "favorita") {
  return request(`/api/v1/signals/ablation?dataset=${encodeURIComponent(dataset)}`);
}

export function getSignalsCompare() {
  return request("/api/v1/signals/compare");
}

export function getErrorsByTier(dataset = "favorita") {
  return request(`/api/v1/monitoring/errors/by-tier?dataset=${encodeURIComponent(dataset)}`);
}

export function getErrorsByLevel(dataset = "favorita") {
  return request(`/api/v1/monitoring/errors/by-level?dataset=${encodeURIComponent(dataset)}`);
}

export function getErrorsByFold(dataset = "favorita", model = "ensemble_v2") {
  return request(
    `/api/v1/monitoring/errors/by-fold?dataset=${encodeURIComponent(dataset)}&model=${encodeURIComponent(model)}`
  );
}
