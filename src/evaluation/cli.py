"""CLI for realized forecast evaluation and C5 error publishing (B1.4)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from src.common import storage
from src.contracts.dataset import panel_uri, predictions_latest_uri, resolve_dataset_uri
from src.evaluation.errors import score_forecasts


def main() -> None:
    parser = argparse.ArgumentParser(description="Score C3 forecasts against C1 panel and publish C5 errors.")
    parser.add_argument("--dataset", default="favorita", help="Dataset ID (default: favorita).")
    parser.add_argument(
        "--forecasts",
        default=None,
        help="URI or path to forecasts.parquet (defaults to f12://predictions/LATEST.json).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run ID under f12://predictions/{run_id}/forecasts.parquet.",
    )
    parser.add_argument(
        "--panel-version",
        default="v1",
        help="Panel version under f12://processed/panel/{version}/panel.parquet (default: v1).",
    )
    parser.add_argument(
        "--as-of",
        default=None,
        help="As-of date for publishing f12://monitoring/errors/{as_of}.parquet.",
    )
    args = parser.parse_args()

    if args.forecasts:
        forecasts_uri = args.forecasts
    elif args.run_id:
        forecasts_uri = f"f12://predictions/{args.run_id}/forecasts.parquet"
    else:
        latest_uri = resolve_dataset_uri(
            args.dataset,
            predictions_latest_uri(args.dataset),
            "f12://predictions/LATEST.json",
        )
        latest = storage.read_json(latest_uri)
        forecasts_uri = latest["forecasts_uri"]

    p_uri = resolve_dataset_uri(
        args.dataset,
        panel_uri(args.dataset, args.panel_version),
        f"f12://processed/panel/{args.panel_version}/panel.parquet",
    )
    forecasts_df = pd.read_parquet(storage.resolve(forecasts_uri))
    panel_df = pd.read_parquet(storage.resolve(p_uri))

    errors_df, summary = score_forecasts(forecasts_df, panel_df)
    as_of = args.as_of or str(pd.to_datetime(errors_df["cutoff"]).max().date())
    errors_uri = f"f12://monitoring/errors/{as_of}.parquet"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / f"{as_of}.parquet"
        errors_df.to_parquet(tmp_path, index=False)
        storage.publish(tmp_path, errors_uri)

    print(json.dumps({"errors_uri": errors_uri, "overall": summary["overall"]}, indent=2))


if __name__ == "__main__":
    main()
