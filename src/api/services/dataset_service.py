import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[2])
)


@lru_cache(maxsize=1)
def _build_catalog_payload() -> Dict[str, Any]:
    from api.services.forecast_service import data

    df = data
    max_date = df["date"].max()
    min_date = df["date"].min()
    cutoff_90d = max_date - pd.Timedelta(days=89)

    recent_pairs = set(
        df.loc[df["date"] >= cutoff_90d, ["store_nbr", "family"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    grouped = (
        df.sort_values("date")
        .groupby(["store_nbr", "family"], observed=True, as_index=False)
        .agg(
            city=("city", "last"),
            state=("state", "last"),
            cluster=("cluster", "last"),
            store_type=("type", "last"),
            total_rows=("unit_sales", "count"),
            last_sale_date=("date", "max"),
        )
    )

    series = []
    store_families: Dict[str, list[str]] = {}
    for row in grouped.itertuples(index=False):
        s_nbr = int(row.store_nbr)
        fam = str(row.family)
        is_active_90d = (s_nbr, fam) in recent_pairs
        series.append(
            {
                "store_nbr": s_nbr,
                "family": fam,
                "city": str(row.city),
                "state": str(row.state),
                "cluster": int(row.cluster),
                "store_type": str(row.store_type),
                "total_rows": int(row.total_rows),
                "active_90d": is_active_90d,
                "forecast_eligible": int(row.total_rows) >= 28,
                "last_sale_date": row.last_sale_date.strftime("%Y-%m-%d"),
            }
        )
        store_families.setdefault(str(s_nbr), []).append(fam)

    stores = sorted({item["store_nbr"] for item in series})
    families = sorted({item["family"] for item in series})

    return {
        "total_series": len(series),
        "stores": stores,
        "families": families,
        "store_families": {k: sorted(v) for k, v in store_families.items()},
        "date_range": {
            "min_date": min_date.strftime("%Y-%m-%d"),
            "max_date": max_date.strftime("%Y-%m-%d"),
        },
        "series": series,
    }


def get_dataset_catalog(active_only: bool = False) -> Dict[str, Any]:
    payload = _build_catalog_payload()
    if not active_only:
        return payload
    filtered = [s for s in payload["series"] if s["active_90d"]]
    store_families: Dict[str, list[str]] = {}
    for item in filtered:
        store_families.setdefault(str(item["store_nbr"]), []).append(item["family"])
    return {
        **payload,
        "total_series": len(filtered),
        "store_families": {k: sorted(v) for k, v in store_families.items()},
        "series": filtered,
    }


def get_external_signals_overview(
    days: int = 30, city: Optional[str] = None
) -> Dict[str, Any]:
    from src.signals.external_signals_pipeline import load_or_build_external_signals

    signals_df, meta = load_or_build_external_signals()
    work = signals_df.copy()
    if city:
        work = work[work["city"].str.lower() == city.lower()]
    if work.empty:
        return {"metadata": meta, "records": []}

    daily = (
        work.sort_values("date")
        .groupby("date", as_index=False)
        .agg(
            weather_temp_mean_lag1=("weather_temp_mean_lag1", "mean"),
            weather_precip_sum_lag1=("weather_precip_sum_lag1", "mean"),
            weather_temp_anomaly_lag1=("weather_temp_anomaly_lag1", "mean"),
            news_volume_lag1=("news_volume_lag1", "mean"),
            news_tone_lag1=("news_tone_lag1", "mean"),
            search_interest_lag1=("search_interest_lag1", "mean"),
        )
        .tail(days)
    )
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    return {
        "metadata": meta,
        "city_filter": city or "All 22 Ecuador Cities",
        "records": daily.to_dict(orient="records"),
    }
