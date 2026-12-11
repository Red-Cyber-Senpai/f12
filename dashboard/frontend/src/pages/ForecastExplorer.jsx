import React, { useEffect, useState } from "react";
import apiClient from "../api/client";
import SeriesPicker from "../components/SeriesPicker";
import FanChart from "../components/FanChart";

export default function ForecastExplorer() {
  const [stores, setStores] = useState([1]);
  const [families, setFamilies] = useState(["GROCERY I"]);
  const [storeNbr, setStoreNbr] = useState(1);
  const [family, setFamily] = useState("GROCERY I");
  const [forecast, setForecast] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    apiClient
      .get("/datasets/catalog")
      .then((res) => {
        const data = res.data || {};
        if (Array.isArray(data.stores) && data.stores.length) {
          setStores(data.stores);
          setStoreNbr(data.stores[0]);
        }
        if (Array.isArray(data.families) && data.families.length) {
          setFamilies(data.families);
          setFamily(data.families[0]);
        }
      })
      .catch(() => {});
  }, []);

  const runForecast = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await apiClient.post("/forecast", {
        store_nbr: storeNbr,
        family,
        horizon: 16,
      });
      setForecast(res.data?.forecasts || res.data?.predictions || []);
    } catch (err) {
      setError(err?.message || "Failed to fetch forecast");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ padding: "20px", display: "flex", flexDirection: "column", gap: "16px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "12px" }}>
        <SeriesPicker
          stores={stores}
          families={families}
          storeNbr={storeNbr}
          family={family}
          onStoreChange={setStoreNbr}
          onFamilyChange={setFamily}
        />
        <button
          onClick={runForecast}
          disabled={loading}
          style={{
            padding: "8px 16px",
            borderRadius: "6px",
            border: "none",
            background: "#2563eb",
            color: "#fff",
            cursor: loading ? "not-allowed" : "pointer",
          }}
        >
          {loading ? "Forecasting..." : "Run Forecast"}
        </button>
      </div>
      {error && <div style={{ color: "#dc2626", fontSize: "13px" }}>{error}</div>}
      <FanChart forecast={forecast} />
    </div>
  );
}
