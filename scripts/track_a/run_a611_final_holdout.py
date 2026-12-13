"""Task A6.11: Unified final holdout report across Favorita and Walmart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.contracts.dataset import get_spec
from src.contracts.forecasting import LatestPointer
from src.evaluation.metrics import compute_metrics
from src.forecasting.base import resolve_uri


def _score_latest(
    dataset_id: str,
    latest_uri: str,
    panel_candidates: tuple[str, ...],
) -> dict[str, Any] | None:
    latest_path = resolve_uri(latest_uri)
    if not latest_path.exists():
        return None

    ptr = LatestPointer.from_dict(json.loads(latest_path.read_text(encoding="utf-8")))
    fc_path = resolve_uri(ptr.forecasts_uri)
    if not fc_path.exists():
        return None

    panel_path: Path | None = None
    for cand in panel_candidates:
        p = resolve_uri(cand)
        if p.exists():
            panel_path = p
            break
    if panel_path is None:
        return None

    fc = pd.read_parquet(fc_path)
    panel = pd.read_parquet(panel_path)
    fc["_date"] = pd.to_datetime(fc["date"]).dt.date
    panel["_date"] = pd.to_datetime(panel["date"]).dt.date

    gt_cols = ["series_id", "_date", "sales"]
    for extra in ("weight", "is_holiday", "is_holiday_national"):
        if extra in panel.columns:
            gt_cols.append(extra)

    merged = fc.merge(
        panel[gt_cols].rename(columns={"_date": "date", "sales": "y"}),
        on=["series_id", "date"],
        how="inner",
    )
    if merged.empty:
        return None

    spec = get_spec(dataset_id)
    h_weight = float(getattr(spec, "holiday_weight", 5.0 if dataset_id == "walmart" else 1.0))
    if h_weight > 1.0 and "weight" not in merged.columns and "is_holiday" in merged.columns:
        merged["weight"] = np.where(merged["is_holiday"].fillna(0).astype(int) == 1, h_weight, 1.0)
    metrics = compute_metrics(merged, spec=spec)
    return {
        "dataset_id": dataset_id,
        "model": ptr.model_version,
        "cutoff": ptr.cutoff,
        "wql": metrics.get("wql"),
        "wape": metrics.get("wape"),
        "mae": metrics.get("mae"),
        "rmse": metrics.get("rmse"),
        "coverage_80": metrics.get("coverage_80"),
        "wmae": metrics.get("wmae"),
    }


def run_a611_final_holdout(
    output_csv: str | Path = "experiments/p6_final_holdout.csv",
) -> pd.DataFrame:
    """Score published Favorita and Walmart champions and write p6_final_holdout.csv."""
    rows: list[dict[str, Any]] = []

    fav = _score_latest(
        "favorita",
        "f12://predictions/LATEST.json",
        (
            "f12://processed/panel/favorita/v3/panel.parquet",
            "f12://processed/panel/v2/panel.parquet",
            "f12://processed/panel/v1/panel.parquet",
        ),
    )
    if fav is not None:
        rows.append(fav)

    wm = _score_latest(
        "walmart",
        "f12://predictions/walmart/LATEST.json",
        ("f12://processed/panel/walmart/v1/panel.parquet",),
    )
    if wm is not None:
        rows.append(wm)

    cols = ["dataset_id", "model", "cutoff", "wql", "wape", "mae", "rmse", "coverage_80", "wmae"]
    df = pd.DataFrame(rows, columns=cols)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate unified final holdout report (A6.11).")
    parser.add_argument("--output-csv", default="experiments/p6_final_holdout.csv")
    args = parser.parse_args()

    df = run_a611_final_holdout(output_csv=args.output_csv)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
