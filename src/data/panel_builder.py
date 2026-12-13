"""Favorita panel builder: chunked ingestion and C1 panel construction (B1.1)."""

from __future__ import annotations

import hashlib
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common import storage
from src.contracts.panel import SCHEMA_VERSION, validate_panel


def parse_onpromotion(series: pd.Series) -> pd.Series:
    """Parse Favorita onpromotion column (object/str/bool/NaN) into int32 0/1."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype("int32")
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    return normalized.isin({"true", "1", "1.0", "yes"}).astype("int32")


def aggregate_favorita_train(
    train_path: Path,
    items_path: Path | None = None,
    *,
    chunksize: int = 2_000_000,
) -> tuple[pd.DataFrame, int]:
    """Stream train.csv in chunks, clip negative sales, and aggregate to (store_nbr, family, date)."""
    header = pd.read_csv(train_path, nrows=0).columns.tolist()
    is_preagg = "family" in header and ("sales" in header or "unit_sales" in header)

    item_family: pd.DataFrame | None = None
    if not is_preagg:
        if items_path is None or not items_path.exists():
            raise FileNotFoundError(
                f"items.csv is required for item-level train.csv at '{train_path}'"
            )
        item_family = pd.read_csv(
            items_path,
            usecols=["item_nbr", "family"],
            dtype={"item_nbr": "int32", "family": "string"},
        )

    usecols = ["date", "store_nbr", "onpromotion"]
    dtype_map: dict[str, str] = {"date": "string", "store_nbr": "int16", "onpromotion": "object"}
    if is_preagg:
        sales_col = "sales" if "sales" in header else "unit_sales"
        usecols.extend(["family", sales_col])
        dtype_map["family"] = "string"
        dtype_map[sales_col] = "float32"
    else:
        sales_col = "unit_sales"
        usecols.extend(["item_nbr", "unit_sales"])
        dtype_map["item_nbr"] = "int32"
        dtype_map["unit_sales"] = "float32"

    partials: list[pd.DataFrame] = []
    negative_clipped = 0

    for idx, chunk in enumerate(
        pd.read_csv(
            train_path,
            usecols=usecols,
            dtype=dtype_map,
            chunksize=chunksize,
            low_memory=False,
        ),
        start=1,
    ):
        if item_family is not None:
            chunk = chunk.merge(item_family, on="item_nbr", how="left")
            chunk["family"] = chunk["family"].fillna("UNKNOWN")

        neg_mask = chunk[sales_col] < 0
        if neg_mask.any():
            negative_clipped += int(neg_mask.sum())
            chunk[sales_col] = chunk[sales_col].clip(lower=0.0)

        chunk["onpromotion"] = parse_onpromotion(chunk["onpromotion"])

        agg = (
            chunk.groupby(["store_nbr", "family", "date"], sort=False, as_index=False)
            .agg(sales=(sales_col, "sum"), onpromotion=("onpromotion", "sum"))
        )
        partials.append(agg)
        print(f"[panel_builder] processed chunk {idx} ({len(chunk):,} rows)")

    if not partials:
        raise ValueError(f"train.csv at '{train_path}' is empty.")

    combined = pd.concat(partials, ignore_index=True)
    combined = (
        combined.groupby(["store_nbr", "family", "date"], sort=False, as_index=False)
        .agg(sales=("sales", "sum"), onpromotion=("onpromotion", "sum"))
    )
    combined["date"] = pd.to_datetime(combined["date"]).dt.date
    combined["sales"] = combined["sales"].astype("float32")
    combined["onpromotion"] = combined["onpromotion"].astype("int32")
    return combined, negative_clipped


def build_c1_panel(
    raw_dir: Path,
    *,
    chunksize: int = 2_000_000,
    panel_version: str = "v1",
    with_signals: bool = True,
    weather_fc_seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build and validate a C1 panel DataFrame and its metadata from raw Favorita CSVs."""
    train_path = raw_dir / "train.csv"
    items_path = raw_dir / "items.csv"
    agg_df, neg_clipped = aggregate_favorita_train(
        train_path,
        items_path if items_path.exists() else None,
        chunksize=chunksize,
    )

    agg_df["series_id"] = (
        agg_df["store_nbr"].astype(str) + "__" + agg_df["family"].astype(str)
    )

    # Dense daily grid per active series_id
    min_date = min(agg_df["date"])
    max_date = max(agg_df["date"])
    all_dates = pd.date_range(min_date, max_date, freq="D").date
    series_meta = (
        agg_df[["series_id", "store_nbr", "family"]].drop_duplicates().reset_index(drop=True)
    )
    grid = (
        series_meta.assign(_k=1)
        .merge(pd.DataFrame({"date": all_dates, "_k": 1}), on="_k", how="inner")
        .drop(columns=["_k"])
    )
    panel = grid.merge(
        agg_df[["series_id", "date", "sales", "onpromotion"]],
        on=["series_id", "date"],
        how="left",
    )
    panel["sales"] = panel["sales"].fillna(0.0).astype("float32")
    panel["onpromotion"] = panel["onpromotion"].fillna(0).astype("int32")

    # Join stores.csv
    stores_path = raw_dir / "stores.csv"
    if stores_path.exists():
        stores = pd.read_csv(stores_path).rename(columns={"type": "store_type"})
        panel = panel.merge(
            stores[["store_nbr", "store_type", "city", "state", "cluster"]],
            on="store_nbr",
            how="left",
        )
    else:
        panel["store_type"] = "UNKNOWN"
        panel["city"] = "UNKNOWN"
        panel["state"] = "UNKNOWN"
        panel["cluster"] = np.int16(0)

    # Join transactions.csv
    tx_path = raw_dir / "transactions.csv"
    if tx_path.exists():
        tx = pd.read_csv(tx_path)
        tx["date"] = pd.to_datetime(tx["date"]).dt.date
        panel = panel.merge(
            tx[["date", "store_nbr", "transactions"]],
            on=["date", "store_nbr"],
            how="left",
        )
    else:
        panel["transactions"] = np.nan

    # Join oil.csv (strictly forward-filled backward-looking, zero future leakage)
    oil_path = raw_dir / "oil.csv"
    oil_grid = pd.DataFrame({"date": all_dates})
    if oil_path.exists():
        oil = pd.read_csv(oil_path).rename(columns={"dcoilwtico": "oil_price"})
        oil["date"] = pd.to_datetime(oil["date"]).dt.date
        oil = oil.sort_values("date")
        oil_grid = oil_grid.merge(oil[["date", "oil_price"]], on="date", how="left")
        oil_grid["oil_price"] = oil_grid["oil_price"].ffill().fillna(0.0)
    else:
        oil_grid["oil_price"] = 0.0
    panel = panel.merge(oil_grid, on="date", how="left")

    # Calendar & holidays_events.csv
    dt_series = pd.to_datetime(panel["date"])
    panel["is_payday"] = (
        (dt_series.dt.day == 15) | dt_series.dt.is_month_end
    ).astype("int8")
    panel["is_closed"] = (
        (dt_series.dt.month == 12) & (dt_series.dt.day == 25)
    ).astype("int8")
    panel["is_holiday_national"] = np.int8(0)
    panel["is_holiday_regional"] = np.int8(0)
    panel["is_holiday_local"] = np.int8(0)
    panel["event_flag"] = np.int8(0)
    panel["is_workday"] = (dt_series.dt.dayofweek < 5).astype("int8")

    hol_path = raw_dir / "holidays_events.csv"
    if hol_path.exists():
        hol = pd.read_csv(hol_path)
        hol["date"] = pd.to_datetime(hol["date"]).dt.date
        hol = hol[hol["transferred"].astype(str).str.lower() != "true"]
        nat_dates = set(hol[(hol["locale"] == "National") & (hol["type"] != "Work Day")]["date"])
        reg_dates = set(hol[(hol["locale"] == "Regional") & (hol["type"] != "Work Day")]["date"])
        loc_dates = set(hol[(hol["locale"] == "Local") & (hol["type"] != "Work Day")]["date"])
        evt_dates = set(hol[hol["type"] == "Event"]["date"])
        work_dates = set(hol[hol["type"] == "Work Day"]["date"])

        panel.loc[panel["date"].isin(nat_dates), "is_holiday_national"] = np.int8(1)
        panel.loc[panel["date"].isin(reg_dates), "is_holiday_regional"] = np.int8(1)
        panel.loc[panel["date"].isin(loc_dates), "is_holiday_local"] = np.int8(1)
        panel.loc[panel["date"].isin(evt_dates), "event_flag"] = np.int8(1)
        panel.loc[panel["date"].isin(nat_dates), "is_workday"] = np.int8(0)
        panel.loc[panel["date"].isin(work_dates), "is_workday"] = np.int8(1)

    # External signal enrichment (B1.2 weather, B1.3 trends) or float32 placeholders
    signals_meta: dict[str, Any] = {}
    for col in ("temp_max_c", "precip_mm", "search_index"):
        panel[col] = np.float32(np.nan)

    if with_signals:
        weather_uri = "f12://signals/weather/daily.parquet"
        try:
            has_weather = storage.exists(weather_uri)
        except RuntimeError:
            has_weather = False
        if has_weather:
            w_df = pd.read_parquet(storage.resolve(weather_uri))
            w_df["date"] = pd.to_datetime(w_df["date"]).dt.date
            w_df = w_df.drop_duplicates(subset=["city", "date"], keep="last")
            panel = panel.drop(columns=["temp_max_c", "precip_mm"]).merge(
                w_df[["city", "date", "temp_max_c", "precip_mm"]],
                on=["city", "date"],
                how="left",
            )
            cov = float(panel["temp_max_c"].notna().mean() * 100.0)
            signals_meta["weather"] = {
                "coverage_pct": round(cov, 2),
                "last_date": str(w_df["date"].max()) if not w_df.empty else None,
            }

        trends_uri = "f12://signals/trends/daily.parquet"
        try:
            has_trends = storage.exists(trends_uri)
        except RuntimeError:
            has_trends = False
        if has_trends:
            t_df = pd.read_parquet(storage.resolve(trends_uri))
            t_df["date"] = pd.to_datetime(t_df["date"]).dt.date
            t_df = t_df.drop_duplicates(subset=["family", "date"], keep="last")
            join_cols = ["family", "date", "search_index"]
            if "search_trends_missing" in t_df.columns:
                join_cols.append("search_trends_missing")
            panel = panel.drop(columns=["search_index"]).merge(
                t_df[join_cols],
                on=["family", "date"],
                how="left",
            )
            if "search_trends_missing" not in panel.columns:
                panel["search_trends_missing"] = panel["search_index"].isna().astype("int8")
            else:
                panel["search_trends_missing"] = (
                    panel["search_trends_missing"].fillna(1).astype("int8")
                )
            cov = float(panel["search_index"].notna().mean() * 100.0)
            fam_cov = int(panel.loc[panel["search_index"].notna(), "family"].nunique())
            fam_tot = int(panel["family"].nunique())
            signals_meta["search_trends"] = {
                "coverage_pct": round(cov, 2),
                "last_date": str(t_df["date"].max()) if not t_df.empty else None,
                "families_covered": fam_cov,
                "families_total": fam_tot,
            }

    if panel_version in ("v2", "v3"):
        from src.signals.weather import add_weather_forecast_proxy

        panel = add_weather_forecast_proxy(panel, lead_days=1, seed=weather_fc_seed)
        if "search_trends_missing" not in panel.columns:
            panel["search_trends_missing"] = panel["search_index"].isna().astype("int8")

    closed_md: list[tuple[int, int]] = []
    if panel_version == "v3":
        from src.signals.calendar_features import build_calendar_features, infer_closed_month_days

        closed_md = infer_closed_month_days(agg_df, store_col="store_nbr", date_col="date")
        nat_hol_dates = set(
            pd.to_datetime(panel.loc[panel["is_holiday_national"] == 1, "date"]).dt.date
        )
        cal_df = build_calendar_features(panel["date"].unique(), nat_hol_dates, closed_md)
        panel = panel.merge(cal_df, on="date", how="left")

    # Enforce exact C1 dtypes
    panel["store_nbr"] = panel["store_nbr"].astype("int16")
    panel["cluster"] = panel["cluster"].fillna(0).astype("int16")
    for col in ("series_id", "family", "store_type", "city", "state"):
        panel[col] = panel[col].astype(str)
    for col in ("sales", "oil_price", "transactions", "temp_max_c", "precip_mm", "search_index"):
        panel[col] = panel[col].astype("float32")
    for col in (
        "is_holiday_national",
        "is_holiday_regional",
        "is_holiday_local",
        "is_workday",
        "is_payday",
        "event_flag",
        "is_closed",
    ):
        panel[col] = panel[col].astype("int8")

    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "panel_version": panel_version,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_min": min_date.isoformat(),
        "date_max": max_date.isoformat(),
        "n_series": int(panel["series_id"].nunique()),
        "negative_rows_clipped": neg_clipped,
        "columns": {
            "sales": {"dtype": "float32", "kind": "target", "source": "favorita"},
            "oil_price": {"dtype": "float32", "kind": "past_observed", "source": "macro_oil"},
        },
        "signals": signals_meta,
    }
    if panel_version in ("v2", "v3"):
        meta["weather_fc_method"] = "seeded_noise_proxy"
        meta["weather_fc_seed"] = weather_fc_seed
    if panel_version == "v3":
        meta["closed_month_days"] = [f"{m:02d}-{d:02d}" for m, d in closed_md]
    validate_panel(panel, meta=meta)
    return panel, meta


def publish_panel(
    panel: pd.DataFrame,
    meta: dict[str, Any],
    *,
    panel_version: str = "v1",
) -> tuple[str, str]:
    """Atomically publish panel.parquet and panel_meta.json to f12://processed/panel/..."""
    if panel_version == "v3":
        from src.contracts.dataset import panel_meta_uri, panel_uri as ds_panel_uri

        panel_uri = ds_panel_uri("favorita", "v3")
        meta_uri = panel_meta_uri("favorita", "v3")
    else:
        panel_uri = f"f12://processed/panel/{panel_version}/panel.parquet"
        meta_uri = f"f12://processed/panel/{panel_version}/panel_meta.json"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_parquet = Path(tmp_dir) / "panel.parquet"
        panel.to_parquet(tmp_parquet, index=False)
        meta["sha256"] = hashlib.sha256(tmp_parquet.read_bytes()).hexdigest()
        storage.publish(tmp_parquet, panel_uri)

    storage.write_json(meta, meta_uri)
    return panel_uri, meta_uri
