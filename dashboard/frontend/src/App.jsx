import React, { Suspense, lazy, useEffect, useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { Activity, Layers, Package, Radio, Sparkles, TrendingUp } from "lucide-react";
import { getDatasets, getHealth, getSeries } from "./api/client";
import AppShell from "./components/ui/AppShell";
import DatasetSwitch from "./components/ui/DatasetSwitch";
import { Skeleton } from "./components/ui/StateViews";
import StatusBadge from "./components/ui/StatusBadge";

const UiKitPage = lazy(() => import("./components/ui/UiKitPage"));
const ExplainabilityPage = lazy(() => import("./pages/ExplainabilityPage"));
const ForecastExplorer = lazy(() => import("./pages/ForecastExplorer"));
const InventoryPage = lazy(() => import("./pages/InventoryPage"));
const ModelsPage = lazy(() => import("./pages/ModelsPage"));
const MonitoringPage = lazy(() => import("./pages/MonitoringPage"));
const SignalsPage = lazy(() => import("./pages/SignalsPage"));

const TABS = [
  { id: "forecast", label: "Forecast Explorer", icon: TrendingUp },
  { id: "explain", label: "Explainability", icon: Sparkles },
  { id: "signals", label: "Signals", icon: Radio },
  { id: "models", label: "Model Registry", icon: Layers },
  { id: "monitoring", label: "Drift & Adaptation", icon: Activity },
  { id: "inventory", label: "Inventory", icon: Package },
];

function getInitialParam(key, fallback) {
  if (typeof window === "undefined") return fallback;
  return new URLSearchParams(window.location.search).get(key) || fallback;
}

export default function App() {
  if (typeof window !== "undefined" && new URLSearchParams(window.location.search).get("view") === "ui-kit") {
    return (
      <Suspense fallback={<div className="p-6"><Skeleton rows={5} /></div>}>
        <UiKitPage />
      </Suspense>
    );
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

  const handleDatasetChange = (nextDataset) => {
    setSelectedSeries("");
    setSeriesList([]);
    setDataset(nextDataset);
  };

  useEffect(() => {
    setSelectedSeries("");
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
      <DatasetSwitch dataset={dataset} onChange={handleDatasetChange} />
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
    <MotionConfig reducedMotion="user">
      <AppShell
        navItems={TABS}
        activeId={activeTab}
        onSelectNav={setActiveTab}
        headerRight={headerRight}
      >
        <Suspense fallback={<div className="f12-surface rounded-xl p-6"><Skeleton rows={5} /></div>}>
          <AnimatePresence mode="wait">
            <motion.div
              key={`${dataset}-${activeTab}`}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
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
            </motion.div>
          </AnimatePresence>
        </Suspense>
      </AppShell>
    </MotionConfig>
  );
}
