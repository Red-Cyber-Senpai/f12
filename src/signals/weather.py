"""Historical weather ingestion from Open-Meteo archive API (B1.2)."""

from __future__ import annotations

import hashlib
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.common import storage

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_DAILY_URI = "f12://signals/weather/daily.parquet"

ECUADOR_CITY_COORDS: dict[str, tuple[float, float]] = {
    "Quito": (-0.1807, -78.4678),
    "Guayaquil": (-2.1894, -79.8891),
    "Cuenca": (-2.9001, -79.0059),
    "Ambato": (-1.2543, -78.6229),
    "Santo Domingo": (-0.2531, -79.1754),
    "Machala": (-3.2581, -79.9554),
    "Manta": (-0.9677, -80.7089),
    "Portoviejo": (-1.0546, -80.4545),
    "Loja": (-3.9931, -79.2042),
    "Riobamba": (-1.6636, -78.6546),
    "Ibarra": (0.3517, -78.1223),
    "Esmeraldas": (0.9682, -79.6517),
    "Latacunga": (-0.9346, -78.6155),
    "Babahoyo": (-1.8022, -79.5344),
    "Quevedo": (-1.0286, -79.4635),
    "Milagro": (-2.1340, -79.5942),
    "Daule": (-1.8622, -79.9777),
    "Libertad": (-2.2330, -80.9104),
    "Salinas": (-2.2145, -80.9515),
    "Cayambe": (0.0408, -78.1452),
    "Playas": (-2.6333, -80.3833),
    "Puyo": (-1.4837, -77.9875),
    "Guaranda": (-1.5926, -79.0010),
    "El Carmen": (-0.2731, -79.4647),
}


def fetch_city_weather(
    city: str,
    start: str,
    end: str,
    *,
    session: Any | None = None,
    retries: int = 3,
    backoff_s: float = 0.5,
) -> pd.DataFrame:
    """Fetch daily temperature_2m_max and precipitation_sum for one Ecuador city."""
    lat, lon = ECUADOR_CITY_COORDS.get(city, (-0.1807, -78.4678))
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": "temperature_2m_max,precipitation_sum",
        "timezone": "America/Guayaquil",
    }
    client = session or requests
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            daily = payload.get("daily", {})
            df = pd.DataFrame(
                {
                    "city": str(city),
                    "date": pd.to_datetime(daily["time"]).date,
                    "temp_max_c": np.asarray(daily["temperature_2m_max"], dtype="float32"),
                    "precip_mm": np.asarray(daily["precipitation_sum"], dtype="float32"),
                }
            )
            return df
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(backoff_s * (2**attempt))
    raise RuntimeError(f"Failed to fetch weather for '{city}': {last_exc}")


def ingest_weather(
    stores_csv: Path,
    start: str = "2013-01-01",
    end: str = "2017-08-15",
    *,
    dry_run: bool = False,
    throttle_s: float = 0.2,
    session: Any | None = None,
) -> str:
    """Ingest daily historical weather for all unique cities in stores.csv."""
    stores = pd.read_csv(stores_csv, usecols=["city"])
    cities = sorted(stores["city"].dropna().astype(str).unique().tolist())

    existing_df = pd.DataFrame()
    done_cities: set[str] = set()
    if storage.exists(WEATHER_DAILY_URI):
        existing_df = pd.read_parquet(storage.resolve(WEATHER_DAILY_URI))
        if not existing_df.empty and "city" in existing_df.columns:
            done_cities = set(existing_df["city"].astype(str).unique())

    pending = [c for c in cities if c not in done_cities]
    if dry_run:
        print(f"[weather] dry-run: {len(cities)} cities total, {len(pending)} pending")
        return WEATHER_DAILY_URI

    frames = [existing_df] if not existing_df.empty else []
    for idx, city in enumerate(pending, start=1):
        df = fetch_city_weather(city, start, end, session=session)
        frames.append(df)
        print(f"[weather] fetched {city} ({idx}/{len(pending)})")
        if throttle_s > 0 and idx < len(pending):
            time.sleep(throttle_s)

    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["city", "date"], keep="last")
        .sort_values(["city", "date"])
        .reset_index(drop=True)
    )
    combined["temp_max_c"] = combined["temp_max_c"].astype("float32")
    combined["precip_mm"] = combined["precip_mm"].astype("float32")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "daily.parquet"
        combined.to_parquet(tmp_path, index=False)
        storage.publish(tmp_path, WEATHER_DAILY_URI)

    return WEATHER_DAILY_URI


def add_weather_forecast_proxy(
    df: pd.DataFrame,
    *,
    lead_days: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Add deterministic seeded weather forecast-proxy columns temp_max_c_fc and precip_mm_fc."""
    out = df.copy()
    if lead_days <= 0:
        out["temp_max_c_fc"] = out["temp_max_c"].astype("float32")
        out["precip_mm_fc"] = np.clip(out["precip_mm"], 0.0, None).astype("float32")
        return out

    sigma_temp = 0.5 + 0.15 * lead_days
    sigma_precip = 0.1 + 0.03 * lead_days

    temp_fc = np.empty(len(out), dtype=np.float32)
    precip_fc = np.empty(len(out), dtype=np.float32)

    cities = out["city"].astype(str).to_numpy()
    dates = out["date"].astype(str).to_numpy()
    temps = out["temp_max_c"].to_numpy(dtype=np.float64)
    precips = out["precip_mm"].to_numpy(dtype=np.float64)

    for i in range(len(out)):
        if np.isnan(temps[i]) and np.isnan(precips[i]):
            temp_fc[i] = np.nan
            precip_fc[i] = np.nan
            continue
        key = f"{cities[i]}|{dates[i]}|{seed}".encode("utf-8")
        row_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        rng = np.random.default_rng(row_seed)
        temp_fc[i] = np.float32(temps[i] + rng.normal(0.0, sigma_temp))
        precip_fc[i] = np.float32(
            max(0.0, precips[i] * float(np.exp(rng.normal(0.0, sigma_precip))))
        )

    out["temp_max_c_fc"] = temp_fc
    out["precip_mm_fc"] = precip_fc
    return out
