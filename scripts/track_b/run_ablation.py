"""CLI for signal ablation study (B2.2)."""

from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

from src.common import storage
from src.contracts import HORIZON
from src.contracts.panel import HOLDOUT_CUTOFF
from src.evaluation.ablation import publish_ablation_report, run_signal_ablation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LightGBM signal ablation study.")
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
