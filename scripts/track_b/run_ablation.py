"""CLI for signal ablation study (B2.2)."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from src.common import storage
from src.contracts import HORIZON
from src.contracts.dataset import get_spec
from src.contracts.panel import HOLDOUT_CUTOFF
from src.evaluation.ablation import (
    publish_ablation_report,
    run_signal_ablation,
    run_study_ablation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LightGBM signal ablation study.")
    parser.add_argument("--dataset", default="favorita", help="Dataset ID (default: favorita).")
    parser.add_argument("--study", default=None, help="Study name under f12://experiments/ablation/{study}/.")
    parser.add_argument("--output", default=None, help="Output CSV path or f12:// URI for --study mode.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap draws (default: 1000).")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed (default: 42).")
    parser.add_argument("--panel-version", default="v1", help="Panel version (default: v1).")
    parser.add_argument(
        "--cutoff",
        default=HOLDOUT_CUTOFF.isoformat(),
        help="Validation cutoff date YYYY-MM-DD (default: 2017-07-18).",
    )
    parser.add_argument("--horizon", type=int, default=HORIZON, help="Horizon days (default: 28).")
    parser.add_argument("--max-series", type=int, default=None, help="Cap series count for smoke runs.")
    parser.add_argument(
        "--output-uri",
        default="f12://experiments/ablation/signal_ablation.csv",
        help="Output f12:// URI for ablation CSV.",
    )
    args = parser.parse_args()

    if args.study:
        spec = get_spec(args.dataset)
        df = run_study_ablation(
            args.study, n_boot=args.n_boot, seed=args.seed, dataset_id=args.dataset, spec=spec
        )
        out_target = args.output or f"f12://experiments/ablation/{args.study}/summary_ci.csv"
        if out_target.startswith("f12://"):
            publish_ablation_report(df, output_uri=out_target)
        else:
            Path(out_target).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_target, index=False)
        print(f"Published study '{args.study}' ablation CI report to {out_target}")
        return

    panel_df = pd.read_parquet(
        storage.resolve(f"f12://processed/panel/{args.panel_version}/panel.parquet")
    )
    ablation_df = run_signal_ablation(
        panel_df,
        cutoff=date.fromisoformat(args.cutoff),
        horizon=args.horizon,
        max_series=args.max_series,
    )
    uri = publish_ablation_report(ablation_df, output_uri=args.output_uri)
    print(f"Published signal ablation report to {uri}")


if __name__ == "__main__":
    main()
