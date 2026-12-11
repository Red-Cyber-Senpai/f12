
import os
from pathlib import Path
import pandas as pd
import sqlite3

PROJECT_ROOT = Path(
    os.environ.get(
        "F12_PROJECT_ROOT",
        Path(__file__).resolve().parents[2]
    )
)
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def aggregate_sales_by_family(chunk_size=250_000):

    train_path = RAW_DATA_DIR / "train.csv"
    items_path = RAW_DATA_DIR / "items.csv"

    db_path = PROCESSED_DIR / "aggregation.db"

    # Load small item metadata
    items = pd.read_csv(items_path)
    item_family_map = items[["item_nbr", "family"]]

    # Create/reset intermediate database
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)

    conn.execute("""
        CREATE TABLE sales_aggregated (
            date TEXT,
            store_nbr INTEGER,
            family TEXT,
            unit_sales REAL,
            onpromotion INTEGER,
            PRIMARY KEY (date, store_nbr, family)
        )
    """)

    total_chunks = 0

    for chunk in pd.read_csv(
        train_path,
        chunksize=chunk_size,
        low_memory=False
    ):

        total_chunks += 1

        # Attach product family
        chunk = chunk.merge(
            item_family_map,
            on="item_nbr",
            how="left"
        )

        # Normalize promotion values
        chunk["onpromotion"] = (
            chunk["onpromotion"]
            .fillna(0)
            .astype(int)
        )

        # Aggregate current chunk
        grouped = (
            chunk.groupby(
                ["date", "store_nbr", "family"],
                as_index=False
            )
            .agg(
                unit_sales=("unit_sales", "sum"),
                onpromotion=("onpromotion", "max")
            )
        )

        # Accumulate aggregates into SQLite using native Python types
        # (numpy.int64 from DataFrame.to_records binds as BLOB in sqlite3).
        records = [
            (str(date), int(store_nbr), str(family), float(unit_sales), int(onpromotion))
            for date, store_nbr, family, unit_sales, onpromotion in grouped.itertuples(
                index=False, name=None
            )
        ]

        conn.executemany("""
            INSERT INTO sales_aggregated
            (date, store_nbr, family, unit_sales, onpromotion)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(date, store_nbr, family)
            DO UPDATE SET
                unit_sales = sales_aggregated.unit_sales
                             + excluded.unit_sales,
                onpromotion = MAX(
                    sales_aggregated.onpromotion,
                    excluded.onpromotion
                )
        """, records)

        conn.commit()

        print(f"Processed chunk {total_chunks}")

    # Export aggregated result
    output_path = PROCESSED_DIR / "daily_family_sales.csv"

    result = pd.read_sql_query(
        "SELECT * FROM sales_aggregated ORDER BY date, store_nbr, family",
        conn
    )

    result.to_csv(output_path, index=False)

    conn.close()

    print("\nAggregation completed!")
    print("Output:", output_path)
    print("Rows:", len(result))

    return output_path


def rebuild_clean_sqlite_from_parquet(
    parquet_path=None,
    db_path=None,
    chunk_size=100_000,
):
    """
    Rebuild aggregation.db cleanly from the reconstructed 31-column Parquet dataset
    with native SQLite INTEGER/REAL/TEXT types (no BLOBs) and a series_catalog table.
    Writes to a local temp file first to prevent SMB file-locking errors.
    """
    import shutil
    import tempfile

    parquet_path = Path(
        parquet_path or (PROCESSED_DIR / "f12_retail_demand_dataset.parquet")
    )
    db_path = Path(db_path or (PROCESSED_DIR / "aggregation.db"))

    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"])
    max_date = df["date"].max()
    cutoff_90d = max_date - pd.Timedelta(days=89)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "aggregation.db"
        conn = sqlite3.connect(tmp_db)
        conn.execute("PRAGMA journal_mode=OFF;")
        conn.execute("PRAGMA synchronous=OFF;")

        conn.execute(
            """
            CREATE TABLE sales_aggregated (
                date TEXT NOT NULL,
                store_nbr INTEGER NOT NULL,
                family TEXT NOT NULL,
                unit_sales REAL NOT NULL,
                onpromotion INTEGER NOT NULL,
                is_imputed INTEGER NOT NULL,
                PRIMARY KEY (date, store_nbr, family)
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE series_catalog (
                store_nbr INTEGER NOT NULL,
                family TEXT NOT NULL,
                city TEXT NOT NULL,
                state TEXT NOT NULL,
                cluster INTEGER NOT NULL,
                store_type TEXT NOT NULL,
                total_rows INTEGER NOT NULL,
                active_90d INTEGER NOT NULL,
                last_sale_date TEXT NOT NULL,
                PRIMARY KEY (store_nbr, family)
            )
            """
        )

        # Insert series catalog summary
        recent_pairs = set(
            df.loc[df["date"] >= cutoff_90d, ["store_nbr", "family"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        catalog_df = (
            df.sort_values("date")
            .groupby(["store_nbr", "family"], observed=True, as_index=False)
            .agg(
                city=("city", "last"),
                state=("state", "last"),
                cluster=("cluster", "last"),
                store_type=("type", "last"),
                total_rows=("unit_sales", "count"),
                last_sale_date=("date", "max"),
            )
        )
        catalog_records = [
            (
                int(r.store_nbr),
                str(r.family),
                str(r.city),
                str(r.state),
                int(r.cluster),
                str(r.store_type),
                int(r.total_rows),
                1 if (int(r.store_nbr), str(r.family)) in recent_pairs else 0,
                r.last_sale_date.strftime("%Y-%m-%d"),
            )
            for r in catalog_df.itertuples(index=False)
        ]
        conn.executemany(
            "INSERT INTO series_catalog VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            catalog_records,
        )

        # Insert daily reconstructed series in chunks using native Python types
        df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
        df["onpromo_int"] = df["onpromotion"].fillna(0).astype(int)
        df["imputed_int"] = (
            df["is_imputed"].fillna(False).astype(int)
            if "is_imputed" in df.columns
            else 0
        )

        cols = ["date_str", "store_nbr", "family", "unit_sales", "onpromo_int", "imputed_int"]
        for start in range(0, len(df), chunk_size):
            chunk = df.iloc[start : start + chunk_size][cols]
            recs = [
                (str(d), int(s), str(f), float(u), int(p), int(imp))
                for d, s, f, u, p, imp in chunk.itertuples(index=False, name=None)
            ]
            conn.executemany(
                "INSERT INTO sales_aggregated VALUES (?, ?, ?, ?, ?, ?)", recs
            )

        conn.execute(
            "CREATE INDEX idx_sales_store_family_date ON sales_aggregated(store_nbr, family, date)"
        )
        conn.commit()
        conn.close()

        db_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp_db, db_path)

    return {
        "db_path": str(db_path),
        "sales_rows": int(len(df)),
        "catalog_pairs": int(len(catalog_records)),
    }


def resolve_f12_uri(uri: str, project_root: Path | None = None) -> Path:
    """Resolve an f12:// URI to a local filesystem path."""
    root = project_root or PROJECT_ROOT
    if not uri.startswith("f12://"):
        return Path(uri)
    rel = uri[len("f12://"):].lstrip("/")
    if os.environ.get("F12_OFFLINE") == "1":
        return root / "tests" / "fixtures" / rel
    data_root = os.environ.get("F12_DATA_ROOT")
    if data_root:
        return Path(data_root) / rel
    return root / "data" / rel


def aggregate_sales_to_parquet(
    train_csv: Path | str | None = None,
    items_csv: Path | str | None = None,
    output_uri: str = "f12://processed/sales_family_daily/v1.parquet",
    block_size: int = 16 * 1024 * 1024,
) -> dict:
    """
    Stream Favorita train.csv with pyarrow in chunks, join items.csv for family,
    clip negative unit_sales to 0 (logging clipped row count), count promoted items
    (NaN -> 0), and publish C1-compliant daily (store_nbr, family, date) parquet.
    """
    import logging
    import pyarrow as pa
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq

    logger = logging.getLogger(__name__)
    train_path = Path(train_csv) if train_csv else (RAW_DATA_DIR / "train.csv")
    items_path = Path(items_csv) if items_csv else (RAW_DATA_DIR / "items.csv")
    out_path = resolve_f12_uri(output_uri)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    items_df = pd.read_csv(items_path, usecols=["item_nbr", "family"])
    item_to_family = items_df.set_index("item_nbr")["family"]

    read_opts = pacsv.ReadOptions(block_size=block_size)
    convert_opts = pacsv.ConvertOptions(
        include_columns=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
        column_types={
            "date": pa.string(),
            "store_nbr": pa.int16(),
            "item_nbr": pa.int32(),
            "unit_sales": pa.float64(),
            "onpromotion": pa.string(),
        },
        null_values=["", "NA", "null", "NULL", "nan", "NaN"],
        strings_can_be_null=True,
    )

    acc: dict[tuple[int, str, str], list[float | int]] = {}
    negative_rows_clipped = 0
    total_rows = 0

    with pacsv.open_csv(train_path, read_options=read_opts, convert_options=convert_opts) as reader:
        for batch in reader:
            total_rows += batch.num_rows
            df = batch.to_pandas()
            df["family"] = df["item_nbr"].map(item_to_family).fillna("UNKNOWN")

            neg_mask = df["unit_sales"] < 0
            if neg_mask.any():
                negative_rows_clipped += int(neg_mask.sum())
                df.loc[neg_mask, "unit_sales"] = 0.0

            promo_str = df["onpromotion"].fillna("False").astype(str).str.strip().str.lower()
            df["promo_int"] = promo_str.isin(["true", "1", "1.0", "yes"]).astype("int32")

            grouped = df.groupby(["store_nbr", "family", "date"], sort=False, as_index=False).agg(
                sales=("unit_sales", "sum"),
                onpromotion=("promo_int", "sum"),
            )
            for s, f, d, sal, pr in grouped.itertuples(index=False, name=None):
                key = (int(s), str(f), str(d))
                if key in acc:
                    acc[key][0] += float(sal)
                    acc[key][1] += int(pr)
                else:
                    acc[key] = [float(sal), int(pr)]

    logger.info("Clipped %d negative unit_sales rows to 0.0 (total_rows=%d)", negative_rows_clipped, total_rows)

    rows = [
        (k[0], k[1], pd.Timestamp(k[2]).date(), v[0], v[1])
        for k, v in sorted(acc.items())
    ]
    out_df = pd.DataFrame(rows, columns=["store_nbr", "family", "date", "sales", "onpromotion"])
    schema = pa.schema([
        ("store_nbr", pa.int16()),
        ("family", pa.string()),
        ("date", pa.date32()),
        ("sales", pa.float32()),
        ("onpromotion", pa.int32()),
    ])
    table = pa.Table.from_pandas(out_df, schema=schema, preserve_index=False)
    pq.write_table(table, out_path)

    return {
        "output_path": str(out_path),
        "total_rows": total_rows,
        "aggregated_rows": len(out_df),
        "negative_rows_clipped": negative_rows_clipped,
    }
