from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests


PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[2])
)

ECUADOR_CITY_COORDS: Dict[str, Tuple[float, float]] = {
    "Ambato": (-1.2491, -78.6168),
    "Babahoyo": (-1.8022, -79.5344),
    "Cayambe": (0.0408, -78.1452),
    "Cuenca": (-2.9001, -79.0059),
    "Daule": (-1.8622, -79.9777),
    "El Carmen": (-0.2700, -79.4600),
    "Esmeraldas": (0.9682, -79.6517),
    "Guaranda": (-1.5926, -79.0010),
    "Guayaquil": (-2.1894, -79.8891),
    "Ibarra": (0.3517, -78.1223),
    "Latacunga": (-0.9346, -78.6155),
    "Libertad": (-2.2330, -80.9104),
    "Loja": (-3.9931, -79.2042),
    "Machala": (-3.2581, -79.9554),
    "Manta": (-0.9677, -80.7089),
    "Playas": (-2.6318, -80.3881),
    "Puyo": (-1.4837, -78.0026),
    "Quevedo": (-1.0286, -79.4635),
    "Quito": (-0.1807, -78.4678),
    "Riobamba": (-1.6635, -78.6546),
    "Salinas": (-2.2145, -80.9515),
    "Santo Domingo": (-0.2530, -79.1754),
}


@dataclass
class ProviderMetadata:
    provider: str
    source_type: str
    status: str
    rows: int
    start_date: str
    end_date: str
    updated_at: str
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExternalSignalProvider(ABC):
    name: str = "base"
    source_type: str = "unknown"

    @abstractmethod
    def fetch(
        self, start_date: str, end_date: str, force_refresh: bool = False
    ) -> Tuple[pd.DataFrame, ProviderMetadata]:
        """Fetch historical or live external signals without synthetic fabrication."""


class OpenMeteoWeatherProvider(ExternalSignalProvider):
    """Fetches real historical daily weather for the 22 Ecuadorian Favorita cities."""

    name = "open_meteo_weather"
    source_type = "real_historical_api"
    ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

    def __init__(self, cache_path: Optional[Path] = None):
        self.cache_path = cache_path or (
            PROJECT_ROOT / "data" / "processed" / "external_weather_ecuador.parquet"
        )

    def fetch(
        self, start_date: str, end_date: str, force_refresh: bool = False
    ) -> Tuple[pd.DataFrame, ProviderMetadata]:
        now_iso = datetime.now(timezone.utc).isoformat()
        existing_df = pd.DataFrame()
        existing_cities = set()
        if self.cache_path.exists():
            existing_df = pd.read_parquet(self.cache_path)
            existing_df["date"] = pd.to_datetime(existing_df["date"])
            if not existing_df.empty and not force_refresh:
                existing_cities = set(existing_df["city"].unique())
                if len(existing_cities) >= len(ECUADOR_CITY_COORDS):
                    return existing_df, ProviderMetadata(
                        provider=self.name,
                        source_type=self.source_type,
                        status="available_cached",
                        rows=len(existing_df),
                        start_date=str(existing_df["date"].min().date()),
                        end_date=str(existing_df["date"].max().date()),
                        updated_at=now_iso,
                        detail="Loaded cached Open-Meteo archive for 22 Ecuador cities.",
                    )

        frames: List[pd.DataFrame] = [existing_df] if not existing_df.empty and not force_refresh else []
        failed_cities: List[str] = []

        for city, (lat, lon) in ECUADOR_CITY_COORDS.items():
            if city in existing_cities and not force_refresh:
                continue
            success = False
            for attempt in range(3):
                try:
                    resp = requests.get(
                        self.ARCHIVE_URL,
                        params={
                            "latitude": lat,
                            "longitude": lon,
                            "start_date": start_date,
                            "end_date": end_date,
                            "daily": "temperature_2m_mean,precipitation_sum,wind_speed_10m_max",
                            "timezone": "America/Guayaquil",
                        },
                        timeout=30,
                    )
                    if resp.status_code == 429:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    daily = resp.json().get("daily", {})
                    if not daily or not daily.get("time"):
                        break
                    city_df = pd.DataFrame(
                        {
                            "date": pd.to_datetime(daily["time"]),
                            "city": city,
                            "weather_temp_mean": pd.to_numeric(
                                daily.get("temperature_2m_mean"), errors="coerce"
                            ),
                            "weather_precip_sum": pd.to_numeric(
                                daily.get("precipitation_sum"), errors="coerce"
                            ),
                            "weather_wind_max": pd.to_numeric(
                                daily.get("wind_speed_10m_max"), errors="coerce"
                            ),
                        }
                    )
                    frames.append(city_df)
                    success = True
                    time.sleep(0.5)
                    break
                except Exception:
                    time.sleep(1.5)
            if not success:
                failed_cities.append(city)

        if not frames:
            empty = pd.DataFrame(
                columns=[
                    "date",
                    "city",
                    "weather_temp_mean",
                    "weather_precip_sum",
                    "weather_wind_max",
                ]
            )
            return empty, ProviderMetadata(
                provider=self.name,
                source_type=self.source_type,
                status="unavailable",
                rows=0,
                start_date=start_date,
                end_date=end_date,
                updated_at=now_iso,
                detail=f"Open-Meteo request failed for all cities: {failed_cities}",
            )

        weather_df = (
            pd.concat(frames, ignore_index=True)
            .drop_duplicates(subset=["city", "date"])
            .sort_values(["city", "date"])
        )
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        weather_df.to_parquet(self.cache_path, index=False)

        n_cities = int(weather_df["city"].nunique())
        status = "available" if n_cities >= len(ECUADOR_CITY_COORDS) else "partial"
        detail = (
            f"Fetched {n_cities}/22 Ecuador cities from Open-Meteo archive."
            + (f" Missing: {failed_cities}" if failed_cities else "")
        )
        return weather_df, ProviderMetadata(
            provider=self.name,
            source_type=self.source_type,
            status=status,
            rows=len(weather_df),
            start_date=str(weather_df["date"].min().date()),
            end_date=str(weather_df["date"].max().date()),
            updated_at=now_iso,
            detail=detail,
        )


class GDELTNewsMacroProvider(ExternalSignalProvider):
    """Fetches real Ecuador news volume/tone via GDELT Doc 2.0 timeline API (2017+ window)."""

    name = "gdelt_news_macro"
    source_type = "real_historical_api"
    GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

    def __init__(self, cache_path: Optional[Path] = None):
        self.cache_path = cache_path or (
            PROJECT_ROOT / "data" / "processed" / "external_news_ecuador.parquet"
        )

    def fetch(
        self, start_date: str, end_date: str, force_refresh: bool = False
    ) -> Tuple[pd.DataFrame, ProviderMetadata]:
        now_iso = datetime.now(timezone.utc).isoformat()
        if self.cache_path.exists() and not force_refresh:
            df = pd.read_parquet(self.cache_path)
            df["date"] = pd.to_datetime(df["date"])
            return df, ProviderMetadata(
                provider=self.name,
                source_type=self.source_type,
                status="available_cached" if len(df) else "unavailable",
                rows=len(df),
                start_date=str(df["date"].min().date()) if len(df) else start_date,
                end_date=str(df["date"].max().date()) if len(df) else end_date,
                updated_at=now_iso,
                detail="Loaded cached GDELT Ecuador news signal.",
            )

        # GDELT DOC 2.0 timeline covers 2017-01-01 onward cleanly.
        gdelt_start = max(pd.to_datetime(start_date), pd.Timestamp("2017-01-01"))
        gdelt_end = pd.to_datetime(end_date)
        start_str = gdelt_start.strftime("%Y%m%d000000")
        end_str = gdelt_end.strftime("%Y%m%d235959")

        try:
            time.sleep(5.5)
            vol_resp = requests.get(
                self.GDELT_DOC_URL,
                params={
                    "query": "Ecuador (economy OR retail OR grocery OR oil OR inflation)",
                    "mode": "TimelineVolRaw",
                    "startdatetime": start_str,
                    "enddatetime": end_str,
                    "format": "json",
                },
                timeout=30,
            )
            if vol_resp.status_code == 429:
                time.sleep(6.0)
                vol_resp = requests.get(
                    self.GDELT_DOC_URL,
                    params={
                        "query": "Ecuador (economy OR retail OR grocery OR oil OR inflation)",
                        "mode": "TimelineVolRaw",
                        "startdatetime": start_str,
                        "enddatetime": end_str,
                        "format": "json",
                    },
                    timeout=30,
                )
            vol_resp.raise_for_status()
            time.sleep(5.5)
            tone_resp = requests.get(
                self.GDELT_DOC_URL,
                params={
                    "query": "Ecuador (economy OR retail OR grocery OR oil OR inflation)",
                    "mode": "TimelineTone",
                    "startdatetime": start_str,
                    "enddatetime": end_str,
                    "format": "json",
                },
                timeout=30,
            )
            tone_resp.raise_for_status()

            vol_series = (vol_resp.json().get("timeline") or [{}])[0].get("data", [])
            tone_series = (tone_resp.json().get("timeline") or [{}])[0].get("data", [])

            vol_df = pd.DataFrame(vol_series)
            tone_df = pd.DataFrame(tone_series)

            if vol_df.empty:
                raise ValueError("GDELT returned empty timeline data.")

            vol_df["date"] = pd.to_datetime(vol_df["date"]).dt.normalize()
            vol_df = vol_df.rename(columns={"value": "news_volume"})[["date", "news_volume"]]

            if not tone_df.empty:
                tone_df["date"] = pd.to_datetime(tone_df["date"]).dt.normalize()
                tone_df = tone_df.rename(columns={"value": "news_tone"})[["date", "news_tone"]]
                news_df = vol_df.merge(tone_df, on="date", how="left")
            else:
                news_df = vol_df.assign(news_tone=float("nan"))

            news_df = (
                news_df.groupby("date", as_index=False)
                .agg({"news_volume": "sum", "news_tone": "mean"})
                .sort_values("date")
            )
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            news_df.to_parquet(self.cache_path, index=False)

            return news_df, ProviderMetadata(
                provider=self.name,
                source_type=self.source_type,
                status="partial" if gdelt_start > pd.to_datetime(start_date) else "available",
                rows=len(news_df),
                start_date=str(news_df["date"].min().date()),
                end_date=str(news_df["date"].max().date()),
                updated_at=now_iso,
                detail="Fetched real Ecuador news volume/tone from GDELT Doc 2.0 (2017+ archive).",
            )
        except Exception as exc:
            empty = pd.DataFrame(columns=["date", "news_volume", "news_tone"])
            return empty, ProviderMetadata(
                provider=self.name,
                source_type=self.source_type,
                status="unavailable",
                rows=0,
                start_date=start_date,
                end_date=end_date,
                updated_at=now_iso,
                detail=f"GDELT Doc API unavailable: {exc}",
            )


class GoogleTrendsProvider(ExternalSignalProvider):
    """Fetches historical Ecuador search interest via pytrends when accessible."""

    name = "google_trends_search"
    source_type = "real_historical_api"
    KEYWORDS = ["supermercado", "compras", "alimentos"]

    def __init__(self, cache_path: Optional[Path] = None):
        self.cache_path = cache_path or (
            PROJECT_ROOT / "data" / "processed" / "external_search_ecuador.parquet"
        )

    def fetch(
        self, start_date: str, end_date: str, force_refresh: bool = False
    ) -> Tuple[pd.DataFrame, ProviderMetadata]:
        now_iso = datetime.now(timezone.utc).isoformat()
        if self.cache_path.exists() and not force_refresh:
            df = pd.read_parquet(self.cache_path)
            df["date"] = pd.to_datetime(df["date"])
            return df, ProviderMetadata(
                provider=self.name,
                source_type=self.source_type,
                status="available_cached" if len(df) else "unavailable",
                rows=len(df),
                start_date=str(df["date"].min().date()) if len(df) else start_date,
                end_date=str(df["date"].max().date()) if len(df) else end_date,
                updated_at=now_iso,
                detail="Loaded cached Google Trends (Ecuador) interest.",
            )

        try:
            from pytrends.request import TrendReq

            pytrends = TrendReq(hl="es-EC", tz=300, timeout=(10, 25))
            timeframe = f"{pd.to_datetime(start_date).strftime('%Y-%m-%d')} {pd.to_datetime(end_date).strftime('%Y-%m-%d')}"
            pytrends.build_payload(self.KEYWORDS, cat=0, timeframe=timeframe, geo="EC")
            raw = pytrends.interest_over_time()
            if raw is None or raw.empty:
                raise ValueError("Google Trends returned an empty dataframe.")

            raw = raw.drop(columns=[c for c in ["isPartial"] if c in raw.columns])
            raw.index = pd.to_datetime(raw.index).normalize()
            daily_idx = pd.date_range(start_date, end_date, freq="D")
            # Causal forward-fill only (no future interpolation leakage)
            daily = raw.reindex(daily_idx).ffill().reset_index().rename(columns={"index": "date"})
            daily["search_interest_index"] = daily[self.KEYWORDS].mean(axis=1)
            out = daily[["date", "search_interest_index"]].dropna()

            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(self.cache_path, index=False)

            return out, ProviderMetadata(
                provider=self.name,
                source_type=self.source_type,
                status="available",
                rows=len(out),
                start_date=str(out["date"].min().date()),
                end_date=str(out["date"].max().date()),
                updated_at=now_iso,
                detail="Fetched Ecuador Google Trends interest via pytrends (causal ffill).",
            )
        except Exception as exc:
            empty = pd.DataFrame(columns=["date", "search_interest_index"])
            return empty, ProviderMetadata(
                provider=self.name,
                source_type=self.source_type,
                status="unavailable",
                rows=0,
                start_date=start_date,
                end_date=end_date,
                updated_at=now_iso,
                detail=f"Google Trends unavailable/rate-limited: {exc}",
            )


class SocialSignalProvider(ExternalSignalProvider):
    """Pluggable interface for live social sentiment streams (requires external credentials)."""

    name = "social_sentiment"
    source_type = "pluggable_live_interface"

    def fetch(
        self, start_date: str, end_date: str, force_refresh: bool = False
    ) -> Tuple[pd.DataFrame, ProviderMetadata]:
        now_iso = datetime.now(timezone.utc).isoformat()
        endpoint = os.environ.get("F12_SOCIAL_SIGNAL_URL")
        if not endpoint:
            return (
                pd.DataFrame(columns=["date", "social_sentiment", "social_mentions"]),
                ProviderMetadata(
                    provider=self.name,
                    source_type=self.source_type,
                    status="not_configured",
                    rows=0,
                    start_date=start_date,
                    end_date=end_date,
                    updated_at=now_iso,
                    detail="No historical social archive configured; set F12_SOCIAL_SIGNAL_URL for live feeds.",
                ),
            )

        try:
            resp = requests.get(
                endpoint,
                params={"start_date": start_date, "end_date": end_date},
                timeout=15,
            )
            resp.raise_for_status()
            df = pd.DataFrame(resp.json())
            if not df.empty and "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
            return df, ProviderMetadata(
                provider=self.name,
                source_type="live_webhook",
                status="available" if not df.empty else "empty",
                rows=len(df),
                start_date=start_date,
                end_date=end_date,
                updated_at=now_iso,
                detail="Loaded from configured F12_SOCIAL_SIGNAL_URL.",
            )
        except Exception as exc:
            return (
                pd.DataFrame(columns=["date", "social_sentiment", "social_mentions"]),
                ProviderMetadata(
                    provider=self.name,
                    source_type="live_webhook",
                    status="unavailable",
                    rows=0,
                    start_date=start_date,
                    end_date=end_date,
                    updated_at=now_iso,
                    detail=f"Social signal endpoint error: {exc}",
                ),
            )
