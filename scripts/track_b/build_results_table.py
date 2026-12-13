"""Build reconciled reports/results_truth_table.csv from C5 truth & holdout artifacts (B6.1)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.common import storage
from src.evaluation.diagnostics import (
    compute_slice_metrics,
    family_breakdown,
    is_december_fold,
    poisson_noise_floor,
    volume_tier_breakdown,
)
from src.evaluation.hierarchy import compute_hierarchy_metrics


def build_results_truth_table(output_path: Path = Path("reports/results_truth_table.csv")) -> pd.DataFrame:
    root = storage.data_root()
    truth_root = root / "experiments" / "truth"
    rows: list[dict[str, Any]] = []

    # 1. Per-(model, cutoff) slices
    cutoff_frames: dict[tuple[str, str], pd.DataFrame] = {}
    if truth_root.exists():
        for model_dir in sorted(truth_root.iterdir()):
            if not model_dir.is_dir():
                continue
            model_name = model_dir.name
            for p in sorted(model_dir.glob("errors_*.parquet")):
                cutoff = p.stem.replace("errors_", "")
                cutoff_frames[(model_name, cutoff)] = pd.read_parquet(p)

    sn_wql_by_cutoff: dict[str, float] = {}
    for (m_name, cutoff), df in cutoff_frames.items():
        if m_name == "seasonal_naive":
            sn_wql_by_cutoff[cutoff] = compute_slice_metrics(df)["wql"]

    model_cutoff_rows: list[dict[str, Any]] = []
    for (m_name, cutoff), df in sorted(cutoff_frames.items()):
        m = compute_slice_metrics(df, seasonal_naive_wql=sn_wql_by_cutoff.get(cutoff))
        row = {
            "slice_type": "model_cutoff",
            "model": m_name,
            "cutoff": cutoff,
            "is_december_fold": is_december_fold(cutoff),
            "slice_key": f"{m_name}__{cutoff}",
            **m,
        }
        model_cutoff_rows.append(row)
        rows.append(row)

    # 2. Aggregate 12-fold mean, non-Dec mean, Dec fold per model
    if model_cutoff_rows:
        mc_df = pd.DataFrame(model_cutoff_rows)
        for m_name, grp in mc_df.groupby("model", sort=True):
            for slice_type, sub in [
                ("model_12fold_mean", grp),
                ("model_non_dec_mean", grp[~grp["is_december_fold"]]),
                ("model_dec_fold", grp[grp["is_december_fold"]]),
            ]:
                if sub.empty:
                    continue
                rows.append(
                    {
                        "slice_type": slice_type,
                        "model": m_name,
                        "cutoff": "all" if slice_type != "model_dec_fold" else str(sub["cutoff"].iloc[0]),
                        "is_december_fold": slice_type == "model_dec_fold",
                        "slice_key": m_name,
                        "n_series": int(sub["n_series"].mean()),
                        "total_volume": float(sub["total_volume"].sum()),
                        "mae": float(sub["mae"].mean()),
                        "wape": float(sub["wape"].mean()),
                        "wql": float(sub["wql"].mean()),
                        "coverage_80": float(sub["coverage_80"].mean()),
                        "bias": float(sub["bias"].mean()),
                        "skill_vs_seasonal_naive": float(sub["skill_vs_seasonal_naive"].mean()),
                    }
                )

    # 3. Holdout artifact (2017-07-18)
    holdout_path = root / "monitoring" / "errors" / "2017-07-18.parquet"
    if holdout_path.exists():
        h_df = pd.read_parquet(holdout_path)
        hm = compute_slice_metrics(h_df)
        rows.append(
            {
                "slice_type": "holdout",
                "model": "champion",
                "cutoff": "2017-07-18",
                "is_december_fold": False,
                "slice_key": "holdout_2017-07-18",
                **hm,
            }
        )
        for _, tr in volume_tier_breakdown(h_df).iterrows():
            rows.append({"slice_type": "volume_tier", "model": "champion", "cutoff": "2017-07-18", "slice_key": tr["tier"], **tr.to_dict()})
        for _, fr in family_breakdown(h_df).iterrows():
            rows.append({"slice_type": "family", "model": "champion", "cutoff": "2017-07-18", "slice_key": fr["family"], **fr.to_dict()})
        for _, hr in compute_hierarchy_metrics(h_df).iterrows():
            rows.append({"slice_type": "hierarchy_level", "model": "champion", "cutoff": "2017-07-18", "slice_key": hr["level"], "mae": hr["mae"], "wape": hr["wape"]})

    # 4. Poisson noise floor
    panel_path = root / "processed" / "panel" / "v1" / "panel.parquet"
    if panel_path.exists():
        p_df = pd.read_parquet(panel_path, columns=["series_id", "date", "sales"])
        nf = poisson_noise_floor(p_df, "2017-07-18")
        rows.append(
            {
                "slice_type": "noise_floor",
                "model": "poisson_lower_bound",
                "cutoff": "2017-07-18",
                "slice_key": "poisson_floor",
                "mae": nf["poisson_mae_floor"],
                "wape": nf["implied_wape"],
            }
        )

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"Wrote {len(out_df)} rows to {output_path}")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reconciled results_truth_table.csv.")
    parser.add_argument("--output", type=Path, default=Path("reports/results_truth_table.csv"))
    args = parser.parse_args()
    build_results_truth_table(output_path=args.output)


if __name__ == "__main__":
    main()
