"""Search interest / Google Trends ingestion with cluster caching & zero leakage (B1.3, B4.2)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.common import storage

TRENDS_DAILY_URI = "f12://signals/trends/daily.parquet"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "signals" / "search_keywords.yaml"

DEFAULT_FAMILY_KEYWORDS: dict[str, str] = {
    "GROCERY I": "supermercado",
    "BEVERAGES": "bebidas",
    "CLEANING": "limpieza",
    "PRODUCE": "frutas",
    "DAIRY": "leche",
    "BREAD/BAKERY": "panaderia",
}


def load_search_clusters(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, dict[str, list[str]]]:
    """Load Spanish-language Ecuador search clusters from YAML."""
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    clusters = data.get("clusters", {})
    for name, spec in clusters.items():
        kws = spec.get("keywords", [])
        if not (1 <= len(kws) <= 5):
            raise ValueError(f"Cluster '{name}' must have 1..5 keywords, got {len(kws)}")
    return clusters


def align_weekly_trends_to_daily(
    weekly_df: pd.DataFrame,
    start: str,
    end: str,
    *,
    release_lag_days: int = 7,
    fill_missing_with_zero: bool = True,
) -> pd.DataFrame:
    """Lag weekly trends by release_lag_days and forward-fill to daily with zero leakage."""
    all_dates = pd.date_range(start, end, freq="D").date
    families = sorted(weekly_df["family"].astype(str).unique().tolist())
    frames: list[pd.DataFrame] = []

    for fam in families:
        sub = weekly_df[weekly_df["family"] == fam].copy()
        sub["date"] = (
            pd.to_datetime(sub["date"]) + pd.Timedelta(days=release_lag_days)
        ).dt.date
        sub = sub.sort_values("date").drop_duplicates(subset=["date"], keep="last")

        grid = pd.DataFrame({"family": fam, "date": all_dates})
        merged = grid.merge(sub[["date", "search_index"]], on="date", how="left")
        if fill_missing_with_zero:
            merged["search_index"] = merged["search_index"].ffill().fillna(0.0).astype("float32")
            merged["search_trends_missing"] = np.int8(0)
        else:
            merged["search_index"] = merged["search_index"].ffill().astype("float32")
            merged["search_trends_missing"] = merged["search_index"].isna().astype("int8")
        frames.append(merged)

    if not frames:
        return pd.DataFrame(columns=["family", "date", "search_index", "search_trends_missing"])
    return pd.concat(frames, ignore_index=True)


def fetch_family_trends(
    family: str,
    keyword: str,
    start: str,
    end: str,
    *,
    pytrends_client: Any | None = None,
    retries: int = 3,
    backoff_s: float = 1.0,
) -> pd.DataFrame:
    """Fetch weekly Google Trends interest for one family keyword."""
    if pytrends_client is None:
        from pytrends.request import TrendReq

        pytrends_client = TrendReq(hl="es-EC", tz=300)

    timeframe = f"{start} {end}"
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            pytrends_client.build_payload([keyword], timeframe=timeframe, geo="EC")
            df = pytrends_client.interest_over_time()
            if df.empty or keyword not in df.columns:
                return pd.DataFrame(columns=["family", "date", "search_index"])
            return pd.DataFrame(
                {
                    "family": str(family),
                    "date": pd.to_datetime(df.index).date,
                    "search_index": df[keyword].astype("float32").to_numpy(),
                }
            )
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(backoff_s * (2**attempt))
    raise RuntimeError(f"Failed to fetch trends for '{family}' ({keyword}): {last_exc}")


def _fetch_cluster_cached(
    cluster_name: str,
    keywords: list[str],
    start: str,
    end: str,
    *,
    pytrends_client: Any | None = None,
    retries: int = 3,
    backoff_s: float = 0.5,
) -> pd.DataFrame:
    cache_uri = f"f12://signals/trends/raw/{cluster_name}.parquet"
    if storage.exists(cache_uri):
        return pd.read_parquet(storage.resolve(cache_uri))

    if pytrends_client is None:
        from pytrends.request import TrendReq

        pytrends_client = TrendReq(hl="es-EC", tz=300)

    timeframe = f"{start} {end}"
    for attempt in range(retries):
        try:
            pytrends_client.build_payload(keywords[:5], timeframe=timeframe, geo="EC")
            df = pytrends_client.interest_over_time()
            if df.empty:
                return pd.DataFrame(columns=["date", "search_index"])
            present = [k for k in keywords if k in df.columns]
            if not present:
                return pd.DataFrame(columns=["date", "search_index"])
            out = pd.DataFrame(
                {
                    "date": pd.to_datetime(df.index).date,
                    "search_index": df[present].mean(axis=1).astype("float32").to_numpy(),
                }
            )
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir) / f"{cluster_name}.parquet"
                out.to_parquet(tmp_path, index=False)
                storage.publish(tmp_path, cache_uri)
            return out
        except Exception:  # noqa: BLE001
            if attempt + 1 < retries:
                time.sleep(backoff_s * (2**attempt))
    return pd.DataFrame(columns=["date", "search_index"])


def ingest_trends_clusters(
    start: str = "2013-01-01",
    end: str = "2017-08-15",
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    pytrends_client: Any | None = None,
) -> tuple[str, dict[str, int]]:
    """Ingest all 33 Favorita families via Spanish clusters with explicit missing flags."""
    clusters = load_search_clusters(config_path)
    all_dates = pd.date_range(start, end, freq="D").date
    daily_frames: list[pd.DataFrame] = []
    families_covered = 0
    families_total = 0

    for cluster_name, spec in clusters.items():
        keywords = spec["keywords"]
        families = spec["families"]
        families_total += len(families)
        raw = _fetch_cluster_cached(
            cluster_name,
            keywords,
            start,
            end,
            pytrends_client=pytrends_client,
        )
        if raw.empty:
            for fam in families:
                daily_frames.append(
                    pd.DataFrame(
                        {
                            "family": fam,
                            "date": all_dates,
                            "search_index": np.float32(np.nan),
                            "search_trends_missing": np.int8(1),
                        }
                    )
                )
        else:
            families_covered += len(families)
            for fam in families:
                fam_weekly = raw.assign(family=fam)
                aligned = align_weekly_trends_to_daily(
                    fam_weekly,
                    start,
                    end,
                    fill_missing_with_zero=False,
                )
                daily_frames.append(aligned)

    daily = pd.concat(daily_frames, ignore_index=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "daily.parquet"
        daily.to_parquet(tmp_path, index=False)
        storage.publish(tmp_path, TRENDS_DAILY_URI)

    return TRENDS_DAILY_URI, {
        "families_covered": families_covered,
        "families_total": families_total,
    }


def ingest_trends(
    families: list[str] | None = None,
    start: str = "2013-01-01",
    end: str = "2017-08-15",
    *,
    dry_run: bool = False,
    pytrends_client: Any | None = None,
) -> str:
    """Ingest and forward-fill Google Trends search_index for Favorita families."""
    target_families = families or sorted(DEFAULT_FAMILY_KEYWORDS.keys())
    if dry_run:
        print(f"[trends] dry-run: {len(target_families)} families")
        return TRENDS_DAILY_URI

    weekly_frames: list[pd.DataFrame] = []
    for fam in target_families:
        kw = DEFAULT_FAMILY_KEYWORDS.get(fam, fam.lower())
        weekly_frames.append(
            fetch_family_trends(fam, kw, start, end, pytrends_client=pytrends_client)
        )

    weekly_all = pd.concat(weekly_frames, ignore_index=True)
    daily = align_weekly_trends_to_daily(weekly_all, start, end)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "daily.parquet"
        daily.to_parquet(tmp_path, index=False)
        storage.publish(tmp_path, TRENDS_DAILY_URI)

    return TRENDS_DAILY_URI
