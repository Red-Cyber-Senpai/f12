"""CLI to build and publish the canonical C1 Favorita panel (B1.1)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.common import storage
from src.data.datasets import get_dataset_builder


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and publish C1 panel.")
    parser.add_argument(
        "--dataset",
        default="favorita",
        choices=["favorita", "walmart"],
        help="Dataset to build (default: favorita).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Path to raw CSV directory (defaults to f12://raw/{dataset}).",
    )
    parser.add_argument(
        "--panel-version",
        "--version",
        dest="panel_version",
        default="v1",
        help="Panel version directory under f12://processed/panel/ (default: v1).",
    )
    parser.add_argument(
        "--weather-fc-seed",
        type=int,
        default=42,
        help="Deterministic seed for weather forecast-proxy in v2 (default: 42).",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=2_000_000,
        help="CSV chunk size for streaming train.csv (default: 2000000).",
    )
    parser.add_argument(
        "--no-signals",
        action="store_true",
        help="Skip joining external weather/trends signals even if present.",
    )
    parser.add_argument(
        "--walmart-exog-future",
        action="store_true",
        help="Treat Walmart exog signals as known_future (ablation only).",
    )
    args = parser.parse_args()

    raw_dir = args.raw_dir or storage.resolve(f"f12://raw/{args.dataset}", cache=False)
    builder = get_dataset_builder(args.dataset)
    if args.dataset == "walmart":
        panel, meta = builder["build"](
            raw_dir,
            panel_version=args.panel_version,
            exog_as_known_future=args.walmart_exog_future,
        )
    else:
        panel, meta = builder["build"](
            raw_dir,
            chunksize=args.chunksize,
            panel_version=args.panel_version,
            with_signals=not args.no_signals,
            weather_fc_seed=args.weather_fc_seed,
        )
    panel_uri, meta_uri = builder["publish"](panel, meta, panel_version=args.panel_version)
    print(f"Published {panel_uri} ({len(panel):,} rows) and {meta_uri}")


if __name__ == "__main__":
    main()
