import React, { useEffect, useState } from "react";
import { getDatasets, getHealth, getSeries } from "./api/client";
import DatasetSelector from "./components/DatasetSelector";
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

export default function App() {
  if (typeof window !== "undefined" && new URLSearchParams(window.location.search).get("view") === "ui-kit") {
    return <UiKitPage />;
  }
  const [activeTab, setActiveTab] = useState("forecast");
  const [datasets, setDatasets] = useState([]);
  const [dataset, setDataset] = useState("favorita");
  const [health, setHealth] = useState(null);
  const [seriesList, setSeriesList] = useState([]);
  const [selectedSeries, setSelectedSeries] = useState("");

  useEffect(() => {
    getDatasets()
      .then((res) => setDatasets(res.datasets || []))
      .catch(() => setDatasets([]));
  }, []);

  useEffect(() => {
    setSelectedSeries("");
    getHealth(dataset).then(setHealth).catch(() => setHealth({ status: "offline", storage_ok: false }));
    getSeries({ dataset })
      .then((items) => {
        setSeriesList(items);
        setSelectedSeries(items.length > 0 ? items[0].series_id : "");
      })
      .catch(() => {
        setSeriesList([]);
        setSelectedSeries("");
      });
  }, [dataset]);

  const activeSpec = datasets.find((d) => d.dataset_id === dataset) || null;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/70 px-6 py-4">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-white">
              F12 Demand Forecasting
            </h1>
            <p className="text-xs text-slate-400">
              Self-Evolving Foundation Model Pipeline
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <DatasetSelector datasets={datasets} dataset={dataset} onChange={setDataset} />
            <span
              className={`rounded-full px-2.5 py-1 font-medium ${
                health?.storage_ok
                  ? "bg-emerald-500/20 text-emerald-300"
                  : "bg-rose-500/20 text-rose-300"
              }`}
            >
              Storage: {health?.storage_ok ? "connected" : "unavailable"}
            </span>
            {health?.champion && (
              <span className="rounded-full bg-slate-800 px-2.5 py-1 font-mono text-slate-300">
                Champion: {health.champion}
              </span>
            )}
            {health?.latest_run_id && (
              <span className="rounded-full bg-slate-800 px-2.5 py-1 font-mono text-slate-300">
                Run: {health.latest_run_id}
              </span>
            )}
          </div>
        </div>
      </header>

      <nav className="border-b border-slate-800 bg-slate-900/40 px-6">
        <div className="mx-auto flex max-w-6xl gap-1">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`border-b-2 px-4 py-3 text-sm font-medium transition-colors ${
                activeTab === tab.id
                  ? "border-sky-400 text-sky-300"
                  : "border-transparent text-slate-400 hover:text-slate-200"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </nav>

      <main className="mx-auto max-w-6xl px-6 py-6">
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
      </main>
    </div>
  );
}
