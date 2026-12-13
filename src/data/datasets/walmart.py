"""Walmart weekly (W-FRI) panel builder aligned with get_spec('walmart') (B6.5)."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common import storage
from src.contracts.dataset import get_spec, panel_meta_uri, panel_uri
from src.contracts.panel import SCHEMA_VERSION, validate_panel


def build_walmart_panel(
    raw_dir: Path,
    *,
    panel_version: str = "v1",
    exog_as_known_future: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build and validate a weekly W-FRI Walmart panel from raw CSVs."""
    spec = get_spec("walmart")
    train = pd.read_csv(raw_dir / "train.csv")
    features = pd.read_csv(raw_dir / "features.csv")
    stores = pd.read_csv(raw_dir / "stores.csv")

    neg_mask = train["Weekly_Sales"] < 0
    neg_clipped = int(neg_mask.sum())
    train["sales"] = train["Weekly_Sales"].clip(lower=0.0).astype("float32")
    train["Date"] = pd.to_datetime(train["Date"])
    train["series_id"] = train["Store"].astype(str) + "__" + train["Dept"].astype(str)
    train = train.rename(columns={"Store": "store_nbr", "Dept": "dept", "Date": "date"})
    train["store_nbr"] = train["store_nbr"].astype("int16")
    train["dept"] = train["dept"].astype("int16")

    min_d, max_d = train["date"].min(), train["date"].max()
    all_fridays = pd.date_range(min_d, max_d, freq="W-FRI")
    series_meta = train[["series_id", "store_nbr", "dept"]].drop_duplicates().reset_index(drop=True)
    grid = (
        series_meta.assign(_k=1)
        .merge(pd.DataFrame({"date": all_fridays, "_k": 1}), on="_k", how="inner")
        .drop(columns=["_k"])
    )
    panel = grid.merge(
        train[["series_id", "date", "sales"]],
        on=["series_id", "date"],
        how="left",
    )
    panel["sales"] = panel["sales"].fillna(0.0).astype("float32")

    stores_clean = stores.rename(
        columns={"Store": "store_nbr", "Type": "store_type", "Size": "size"}
    )
    stores_clean["store_nbr"] = stores_clean["store_nbr"].astype("int16")
    panel = panel.merge(stores_clean[["store_nbr", "store_type", "size"]], on="store_nbr", how="left")

    feat_clean = features.rename(
        columns={
            "Store": "store_nbr",
            "Date": "date",
            "IsHoliday": "is_holiday",
            "MarkDown1": "markdown1",
            "MarkDown2": "markdown2",
            "MarkDown3": "markdown3",
            "MarkDown4": "markdown4",
            "MarkDown5": "markdown5",
            "Temperature": "temperature",
            "Fuel_Price": "fuel_price",
            "CPI": "cpi",
            "Unemployment": "unemployment",
        }
    )
    feat_clean["date"] = pd.to_datetime(feat_clean["date"])
    feat_clean["store_nbr"] = feat_clean["store_nbr"].astype("int16")
    feat_clean["is_holiday"] = feat_clean["is_holiday"].astype(bool).astype("int8")
    for md in ("markdown1", "markdown2", "markdown3", "markdown4", "markdown5"):
        feat_clean[md] = feat_clean[md].fillna(0.0).astype("float32")

    panel = panel.merge(
        feat_clean[
            [
                "store_nbr",
                "date",
                "is_holiday",
                "markdown1",
                "markdown2",
                "markdown3",
                "markdown4",
                "markdown5",
                "temperature",
                "fuel_price",
                "cpi",
                "unemployment",
            ]
        ],
        on=["store_nbr", "date"],
        how="left",
    )

    panel["store_nbr"] = panel["store_nbr"].astype("int16")
    panel["dept"] = panel["dept"].astype("int16")
    panel["size"] = panel["size"].fillna(0).astype("int32")
    panel["store_type"] = panel["store_type"].astype(str)
    panel["is_holiday"] = panel["is_holiday"].fillna(0).astype("int8")
    for col in ("markdown1", "markdown2", "markdown3", "markdown4", "markdown5"):
        panel[col] = panel[col].fillna(0.0).astype("float32")
    for col in ("temperature", "fuel_price", "cpi", "unemployment"):
        panel[col] = panel[col].astype("float32")

    signals_meta = {
        col: {"coverage_pct": round(float(panel[col].notna().mean() * 100.0), 2)}
        for col in ("is_holiday", "markdown1", "temperature", "fuel_price", "cpi", "unemployment")
    }
    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "walmart",
        "panel_version": panel_version,
        "freq": spec.freq,
        "horizon": spec.horizon,
        "season_length": spec.season_length,
        "date_min": str(min_d.date()),
        "date_max": str(max_d.date()),
        "n_series": int(panel["series_id"].nunique()),
        "negative_rows_clipped": neg_clipped,
        "exog_as_known_future": exog_as_known_future,
        "signals": signals_meta,
    }
    validate_panel(panel, meta=meta, spec=spec)
    return panel, meta


def publish_walmart_panel(
    panel: pd.DataFrame,
    meta: dict[str, Any],
    *,
    panel_version: str = "v1",
) -> tuple[str, str]:
    """Atomically publish Walmart panel.parquet and panel_meta.json."""
    p_uri = panel_uri("walmart", panel_version)
    m_uri = panel_meta_uri("walmart", panel_version)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_parquet = Path(tmp_dir) / "panel.parquet"
        panel.to_parquet(tmp_parquet, index=False)
        meta["sha256"] = hashlib.sha256(tmp_parquet.read_bytes()).hexdigest()
        storage.publish(tmp_parquet, p_uri)

    storage.write_json(meta, m_uri)
    return p_uri, m_uri
