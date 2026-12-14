import React, { useEffect, useState } from "react";
import { getDatasets, getHealth, getSeries } from "./api/client";
import AppShell from "./components/ui/AppShell";
import DatasetSwitch from "./components/ui/DatasetSwitch";
import StatusBadge from "./components/ui/StatusBadge";
import UiKitPage from "./components/ui/UiKitPage";
import ExplainabilityPage from "./pages/ExplainabilityPage";
import ForecastExplorer from "./pages/ForecastExplorer";
import InventoryPage from "./pages/InventoryPage";
import ModelsPage from "./pages/ModelsPage";
import MonitoringPage from "./pages/MonitoringPage";
import SignalsPage from "./pages/SignalsPage";

const TABS = [
  { id: "forecast", label: "Forecast Explorer" },
  { id: "explain", label: "Explainability" },
  { id: "signals", label: "Signals" },
  { id: "models", label: "Model Registry" },
  { id: "monitoring", label: "Drift & Adaptation" },
  { id: "inventory", label: "Inventory" },
];

function getInitialParam(key, fallback) {
  if (typeof window === "undefined") return fallback;
  return new URLSearchParams(window.location.search).get(key) || fallback;
}

export default function App() {
  if (typeof window !== "undefined" && new URLSearchParams(window.location.search).get("view") === "ui-kit") {
    return <UiKitPage />;
  }

  const [activeTab, setActiveTab] = useState(() => getInitialParam("tab", "forecast"));
  const [datasets, setDatasets] = useState([]);
  const [dataset, setDataset] = useState(() => getInitialParam("dataset", "favorita"));
  const [health, setHealth] = useState(null);
  const [seriesList, setSeriesList] = useState([]);
  const [selectedSeries, setSelectedSeries] = useState(() => getInitialParam("series", ""));

  useEffect(() => {
    if (typeof window === "undefined") return;
    const url = new URL(window.location.href);
    url.searchParams.set("dataset", dataset);
    url.searchParams.set("tab", activeTab);
    if (selectedSeries) {
      url.searchParams.set("series", selectedSeries);
    } else {
      url.searchParams.delete("series");
    }
    window.history.replaceState({}, "", url.toString());
  }, [dataset, activeTab, selectedSeries]);

  useEffect(() => {
    getDatasets()
      .then((res) => setDatasets(res.datasets || []))
      .catch(() => setDatasets([]));
  }, []);

  useEffect(() => {
    getHealth(dataset).then(setHealth).catch(() => setHealth({ status: "offline", storage_ok: false }));
    getSeries({ dataset })
      .then((items) => {
        setSeriesList(items);
        setSelectedSeries((prev) =>
          prev && items.some((it) => it.series_id === prev)
            ? prev
            : items.length > 0
              ? items[0].series_id
              : ""
        );
      })
      .catch(() => {
        setSeriesList([]);
        setSelectedSeries("");
      });
  }, [dataset]);

  const activeSpec = datasets.find((d) => d.dataset_id === dataset) || null;

  const headerRight = (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <DatasetSwitch dataset={dataset} onChange={setDataset} />
      <StatusBadge
        status={health?.storage_ok ? "ok" : "unavailable"}
        label={health?.storage_ok ? "Storage: OK" : "Storage: Offline"}
      />
      {health?.champion && (
        <span className="hidden rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300 sm:inline">
          {health.champion}
        </span>
      )}
    </div>
  );

  return (
    <AppShell
      navItems={TABS}
      activeId={activeTab}
      onSelectNav={setActiveTab}
      headerRight={headerRight}
    >
      {activeTab === "forecast" && (
        <ForecastExplorer
          dataset={dataset}
          datasetSpec={activeSpec}
          seriesList={seriesList}
          selectedSeries={selectedSeries}
          onSelectSeries={setSelectedSeries}
        />
      )}
      {activeTab === "explain" && (
        <ExplainabilityPage
          dataset={dataset}
          seriesList={seriesList}
          selectedSeries={selectedSeries}
          onSelectSeries={setSelectedSeries}
        />
      )}
      {activeTab === "signals" && (
        <SignalsPage
          dataset={dataset}
          seriesList={seriesList}
          selectedSeries={selectedSeries}
          onSelectSeries={setSelectedSeries}
        />
      )}
      {activeTab === "models" && <ModelsPage dataset={dataset} />}
      {activeTab === "monitoring" && <MonitoringPage dataset={dataset} />}
      {activeTab === "inventory" && (
        <InventoryPage
          dataset={dataset}
          datasetSpec={activeSpec}
          selectedSeries={selectedSeries}
          onSelectSeries={setSelectedSeries}
        />
      )}
    </AppShell>
  );
}
