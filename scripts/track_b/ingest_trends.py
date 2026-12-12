"""CLI for Google Trends search_index ingestion (B1.3)."""

from __future__ import annotations

import argparse

from src.signals.trends import ingest_trends


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Google Trends search_index for Favorita families.")
    parser.add_argument("--start", default="2013-01-01", help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", default="2017-08-15", help="End date (YYYY-MM-DD).")
    parser.add_argument("--families", nargs="*", default=None, help="Optional list of families.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without fetching.")
    args = parser.parse_args()

    uri = ingest_trends(families=args.families, start=args.start, end=args.end, dry_run=args.dry_run)
    print(f"Trends signal ready at {uri}")


if __name__ == "__main__":
    main()
