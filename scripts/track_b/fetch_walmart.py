"""Walmart dataset intake, verification, and profiling CLI (B6.4, zero torch)."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common import storage
from src.contracts.dataset import get_spec

REQUIRED_FILES: dict[str, tuple[str, ...]] = {
    "train.csv": ("Store", "Dept", "Date", "Weekly_Sales", "IsHoliday"),
    "features.csv": ("Store", "Date", "Temperature", "Fuel_Price", "CPI", "Unemployment", "IsHoliday"),
    "stores.csv": ("Store", "Type", "Size"),
    "test.csv": ("Store", "Dept", "Date", "IsHoliday"),
}


def verify_walmart_raw(raw_dir: Path) -> dict[str, dict[str, Any]]:
    """Verify required Walmart CSVs exist and contain expected columns."""
    summary: dict[str, dict[str, Any]] = {}
    for fname, req_cols in REQUIRED_FILES.items():
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing required Walmart file: '{path}'")
        cols = pd.read_csv(path, nrows=0).columns.tolist()
        missing = [c for c in req_cols if c not in cols]
        if missing:
            raise ValueError(f"'{fname}' missing required columns: {missing}")
        summary[fname] = {"size_mb": round(path.stat().st_size / (1024 * 1024), 3), "columns": cols}
    return summary


def extract_walmart_zip(zip_path: Path, raw_dir: Path) -> None:
    """Unpack Kaggle Walmart bundle (including nested .csv.zip) into raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    for nested in list(raw_dir.glob("*.csv.zip")):
        with zipfile.ZipFile(nested, "r") as nzf:
            nzf.extractall(raw_dir)
        nested.unlink()


def profile_walmart(raw_dir: Path) -> str:
    """Profile raw Walmart CSVs and return a Markdown report."""
    train = pd.read_csv(raw_dir / "train.csv")
    features = pd.read_csv(raw_dir / "features.csv")
    stores = pd.read_csv(raw_dir / "stores.csv")
    spec = get_spec("walmart")

    train["Date"] = pd.to_datetime(train["Date"])
    features["Date"] = pd.to_datetime(features["Date"])
    train["series_id"] = train["Store"].astype(str) + "__" + train["Dept"].astype(str)

    n_rows = len(train)
    d_min = train["Date"].min().date()
    d_max = train["Date"].max().date()
    n_weeks = int(train["Date"].nunique())
    n_stores = int(train["Store"].nunique())
    n_depts = int(train["Dept"].nunique())
    n_series = int(train["series_id"].nunique())
    cartesian = n_stores * n_depts

    lengths = train.groupby("series_id")["Date"].nunique()
    ge_52 = int((lengths >= 52).sum())
    lt_52 = int((lengths < 52).sum())

    neg_mask = train["Weekly_Sales"] < 0
    neg_count = int(neg_mask.sum())
    neg_pct = 100.0 * neg_count / max(n_rows, 1)
    neg_min = float(train.loc[neg_mask, "Weekly_Sales"].min()) if neg_count else 0.0
    neg_series = int(train.loc[neg_mask, "series_id"].nunique())

    md_cols = [f"MarkDown{i}" for i in range(1, 6)]
    md_lines = []
    for col in md_cols:
        nn = features.loc[features[col].notna(), "Date"]
        first_dt = str(nn.min().date()) if not nn.empty else "N/A"
        miss_all = 100.0 * float(features[col].isna().mean())
        post = features[features["Date"] >= nn.min()] if not nn.empty else features
        miss_post = 100.0 * float(post[col].isna().mean()) if not post.empty else 100.0
        md_lines.append(f"| `{col}` | {first_dt} | {miss_all:.1f}% | {miss_post:.1f}% |")

    exo_lines = []
    for col in ("Temperature", "Fuel_Price", "CPI", "Unemployment"):
        miss = 100.0 * float(features[col].isna().mean())
        exo_lines.append(f"| `{col}` | {miss:.2f}% | `past_observed` (prevents competition leakage) |")

    hol_dates = sorted(train.loc[train["IsHoliday"] == True, "Date"].dt.date.unique().tolist())  # noqa: E712
    hol_vol = float(train.loc[train["IsHoliday"] == True, "Weekly_Sales"].sum())  # noqa: E712
    tot_vol = float(train["Weekly_Sales"].sum())
    hol_share = 100.0 * hol_vol / max(tot_vol, 1.0)

    type_counts = stores["Type"].value_counts().to_dict()
    lines = [
        "# Walmart Store Sales Profiling Report",
        "",
        "## 1. Overview & Series Coverage",
        f"- **Rows (`train.csv`)**: {n_rows:,}",
        f"- **Date span**: `{d_min}` to `{d_max}` ({n_weeks} unique Fridays, `W-FRI`)",
        f"- **Stores / Depts**: {n_stores} stores × {n_depts} depts (Cartesian grid = {cartesian:,})",
        f"- **Observed `(Store, Dept)` series**: {n_series:,} ({cartesian - n_series:,} absent/intermittent)",
        f"- **Series length (weeks)**: min={int(lengths.min())}, median={float(lengths.median()):.1f}, max={int(lengths.max())}",
        f"- **Context >= 52 weeks**: {ge_52:,} series (`< 52` weeks: {lt_52:,} series)",
        "",
        "## 2. Negative Sales (Returns)",
        f"- **Negative `Weekly_Sales` rows**: {neg_count:,} ({neg_pct:.3f}%), min={neg_min:,.2f}, affected series={neg_series:,}",
        "- **Handling**: Clip to `0.0` (matching Favorita).",
        "",
        "## 3. MarkDown1..5 Availability",
        "| Column | First Non-Null | Overall Missing | Post-Launch Missing |",
        "|---|---|---|---|",
        *md_lines,
        "",
        "## 4. Exogenous Signals (Leakage Prevention)",
        "| Column | Missingness | Role |",
        "|---|---|---|",
        *exo_lines,
        "",
        "## 5. Holiday Weeks (5x WMAE Weight)",
        f"- **Holiday dates ({len(hol_dates)})**: {', '.join(str(d) for d in hol_dates)}",
        f"- **Holiday volume share**: {hol_share:.2f}%",
        "",
        "## 6. Store Metadata",
        f"- **Store Types**: {type_counts}",
        f"- **Store Size**: min={int(stores['Size'].min()):,}, median={float(stores['Size'].median()):,.0f}, max={int(stores['Size'].max()):,}",
        "",
        "## 7. `DatasetSpec` Verification (`get_spec('walmart')`)",
        f"- `freq`: `{spec.freq}`, `horizon`: `{spec.horizon}`, `season_length`: `{spec.season_length}`",
        f"- `holdout_cutoff`: `{spec.holdout_cutoff}` (final 13 weeks through `{d_max}`)",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and profile raw Walmart dataset.")
    parser.add_argument("--verify", action="store_true", default=True, help="Verify raw Walmart CSVs.")
    parser.add_argument("--extract-zip", type=Path, default=None, help="Extract Kaggle zip into raw/walmart/.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Override raw Walmart directory.")
    parser.add_argument("--profile-out", type=Path, default=None, help="Write Markdown profile report.")
    args = parser.parse_args()

    raw_dir = args.raw_dir or (storage.data_root() / "raw" / "walmart")
    if args.extract_zip:
        extract_walmart_zip(args.extract_zip, raw_dir)

    summary = verify_walmart_raw(raw_dir)
    for fname, info in summary.items():
        print(f"[walmart] {fname}: {info['size_mb']} MB")

    if args.profile_out:
        report = profile_walmart(raw_dir)
        args.profile_out.parent.mkdir(parents=True, exist_ok=True)
        args.profile_out.write_text(report, encoding="utf-8")
        print(f"Wrote Walmart profile to {args.profile_out}")


if __name__ == "__main__":
    main()
