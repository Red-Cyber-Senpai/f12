import os
from pathlib import Path
import pandas as pd

from src.db.repository import F12Repository

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[2])
)


def seed_catalog_from_parquet(parquet_path: Path | None = None) -> int:
    parquet_path = parquet_path or (
        PROJECT_ROOT / "data" / "processed" / "f12_retail_demand_dataset.parquet"
    )
    df = pd.read_parquet(
        parquet_path,
        columns=["date", "store_nbr", "family", "city", "state", "cluster", "type", "unit_sales"],
    )
    df["date"] = pd.to_datetime(df["date"])
    cutoff_90d = df["date"].max() - pd.Timedelta(days=89)
    recent_pairs = set(
        df.loc[df["date"] >= cutoff_90d, ["store_nbr", "family"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    summary = (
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
    records = [
        {
            "store_nbr": int(r.store_nbr),
            "family": str(r.family),
            "city": str(r.city),
            "state": str(r.state),
            "cluster": int(r.cluster),
            "store_type": str(r.store_type),
            "total_rows": int(r.total_rows),
            "active_90d": (int(r.store_nbr), str(r.family)) in recent_pairs,
            "last_sale_date": r.last_sale_date.strftime("%Y-%m-%d"),
        }
        for r in summary.itertuples(index=False)
    ]
    repo = F12Repository()
    return repo.upsert_series_catalog(records)
