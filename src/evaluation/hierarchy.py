"""Hierarchy point-forecast metrics across series, store, family, and chain levels (B6.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import wape


def compute_hierarchy_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute point-forecast WAPE and MAE at 4 aggregation levels (no intervals above series)."""
    work = df.copy()
    parts = work["series_id"].astype(str).str.split("__", n=1, expand=True)
    work["_store"] = parts[0]
    work["_family"] = parts[1].fillna("UNKNOWN") if parts.shape[1] > 1 else "UNKNOWN"
    work["_date"] = pd.to_datetime(work["date"]).dt.date

    rows: list[dict[str, object]] = []
    levels: list[tuple[str, list[str]]] = [
        ("series", ["series_id", "_date"]),
        ("store_total", ["_store", "_date"]),
        ("family_total", ["_family", "_date"]),
        ("chain_total", ["_date"]),
    ]
    for level_name, grp_cols in levels:
        agg = work.groupby(grp_cols, sort=False, as_index=False).agg(
            y=("y", "sum"),
            q50=("q50", "sum"),
        )
        y_arr = agg["y"].to_numpy(dtype=np.float64)
        q50_arr = agg["q50"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "level": level_name,
                "n_groups": int(agg[grp_cols[0]].nunique()) if len(grp_cols) > 1 else 1,
                "mae": float(np.mean(np.abs(y_arr - q50_arr))),
                "wape": float(wape(y_arr, q50_arr)),
            }
        )
    return pd.DataFrame(rows)
