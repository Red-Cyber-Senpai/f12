
import os
import shutil
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(
    os.environ.get(
        "F12_PROJECT_ROOT",
        Path(__file__).resolve().parents[2]
    )
)
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

FILES = {
    "train": "train.csv",
    "stores": "stores.csv",
    "items": "items.csv",
    "transactions": "transactions.csv",
    "holidays": "holidays_events.csv",
    "oil": "oil.csv",
    "test": "test.csv",
}


def sync_kaggle_favorita(force_download: bool = False):
    """
    Verify raw Favorita competition CSVs exist locally; if any are missing
    (or force_download=True), download via kagglehub and copy into data/raw/.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    missing = [f for f in FILES.values() if not (RAW_DATA_DIR / f).exists()]
    if not missing and not force_download:
        return {
            "status": "verified_local",
            "raw_dir": str(RAW_DATA_DIR),
            "files_present": list(FILES.values()),
        }

    import kagglehub

    kaggle_path = Path(
        kagglehub.competition_download("favorita-grocery-sales-forecasting")
    )
    copied = []
    for filename in FILES.values():
        target = RAW_DATA_DIR / filename
        if target.exists() and not force_download:
            continue
        candidate = kaggle_path / filename
        if candidate.exists():
            shutil.copy2(candidate, target)
            copied.append(filename)
    return {
        "status": "synced_from_kagglehub",
        "kaggle_path": str(kaggle_path),
        "raw_dir": str(RAW_DATA_DIR),
        "copied_files": copied,
    }


def validate_files():
    missing = [
        filename
        for filename in FILES.values()
        if not (RAW_DATA_DIR / filename).exists()
    ]

    if missing:
        raise FileNotFoundError(f"Missing files: {missing}")

    return True


def load_small_datasets():
    """Load metadata and auxiliary datasets, excluding large sales files."""

    validate_files()

    data = {}

    for name in ["stores", "items", "transactions", "holidays", "oil"]:
        df = pd.read_csv(
            RAW_DATA_DIR / FILES[name],
            low_memory=False
        )

        if "date" in df.columns:
            df["date"] = pd.to_datetime(
                df["date"], errors="coerce"
            )

        data[name] = df

    return data


def iter_train_chunks(chunk_size=250_000):
    """Read the training sales data in manageable chunks."""

    train_path = RAW_DATA_DIR / FILES["train"]

    for chunk in pd.read_csv(
        train_path,
        chunksize=chunk_size,
        low_memory=False
    ):
        chunk["date"] = pd.to_datetime(
            chunk["date"], errors="coerce"
        )

        yield chunk


def inspect_train_data(chunk_size=250_000):
    """Inspect large training data without loading it all into memory."""

    total_rows = 0
    columns = None
    date_min = None
    date_max = None

    for chunk in iter_train_chunks(chunk_size):
        total_rows += len(chunk)
        columns = list(chunk.columns)

        chunk_min = chunk["date"].min()
        chunk_max = chunk["date"].max()

        date_min = chunk_min if date_min is None else min(date_min, chunk_min)
        date_max = chunk_max if date_max is None else max(date_max, chunk_max)

    return {
        "total_rows": total_rows,
        "columns": columns,
        "date_min": date_min,
        "date_max": date_max
    }
