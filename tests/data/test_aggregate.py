import logging
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.data.aggregate_sales import aggregate_sales_to_parquet


def test_aggregate_sales_to_parquet_matches_groupby(tmp_path, caplog):
    items_csv = tmp_path / "items.csv"
    items_csv.write_text(
        "item_nbr,family,class,perishable\n"
        "101,GROCERY I,1001,0\n"
        "102,GROCERY I,1002,0\n"
        "201,BEVERAGES,2001,0\n"
    )

    train_csv = tmp_path / "train.csv"
    train_csv.write_text(
        "id,date,store_nbr,item_nbr,unit_sales,onpromotion\n"
        "1,2017-01-01,1,101,10.5,True\n"
        "2,2017-01-01,1,102,-3.0,\n"
        "3,2017-01-01,1,201,5.0,False\n"
        "4,2017-01-02,1,101,4.0,True\n"
        "5,2017-01-02,2,201,7.5,True\n"
    )

    out_parquet = tmp_path / "v1.parquet"
    with caplog.at_level(logging.INFO):
        res = aggregate_sales_to_parquet(
            train_csv=train_csv,
            items_csv=items_csv,
            output_uri=str(out_parquet),
            block_size=128,  # force multiple chunks
        )

    assert res["total_rows"] == 5
    assert res["negative_rows_clipped"] == 1
    assert "Clipped 1 negative unit_sales rows" in caplog.text
    assert out_parquet.exists()

    table = pq.read_table(out_parquet)
    assert table.schema.field("store_nbr").type == "int16"
    assert table.schema.field("family").type == "string"
    assert table.schema.field("date").type == "date32[day]"
    assert table.schema.field("sales").type == "float"
    assert table.schema.field("onpromotion").type == "int32"

    df = table.to_pandas().sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    # Compare against direct pandas groupby
    raw = pd.read_csv(train_csv).merge(pd.read_csv(items_csv)[["item_nbr", "family"]], on="item_nbr", how="left")
    raw["unit_sales"] = raw["unit_sales"].clip(lower=0.0)
    raw["promo"] = raw["onpromotion"].fillna(False).astype(bool).astype(int)
    expected = (
        raw.groupby(["store_nbr", "family", "date"], as_index=False)
        .agg(sales=("unit_sales", "sum"), onpromotion=("promo", "sum"))
        .sort_values(["store_nbr", "family", "date"])
        .reset_index(drop=True)
    )
    assert len(df) == len(expected)
    assert df["sales"].tolist() == pytest.approx(expected["sales"].tolist())
    assert df["onpromotion"].tolist() == expected["onpromotion"].tolist()
