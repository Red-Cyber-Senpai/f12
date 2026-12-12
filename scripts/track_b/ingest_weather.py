"""CLI for historical weather ingestion (B1.2)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.common import storage
from src.signals.weather import ingest_weather


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest historical weather for Favorita cities.")
    parser.add_argument("--start", default="2013-01-01", help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", default="2017-08-15", help="End date (YYYY-MM-DD).")
    parser.add_argument("--stores-csv", type=Path, default=None, help="Path to stores.csv.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without fetching.")
    args = parser.parse_args()

    stores_csv = args.stores_csv or storage.resolve("f12://raw/favorita/stores.csv", cache=False)
    uri = ingest_weather(stores_csv, start=args.start, end=args.end, dry_run=args.dry_run)
    print(f"Weather signal ready at {uri}")


if __name__ == "__main__":
    main()
