import pandas as pd

from src.signals.external_signals_pipeline import (
    build_lagged_external_features,
    build_unified_panel,
)


def test_build_lagged_external_features_handles_empty_sources():
    df = build_lagged_external_features(
        weather_df=pd.DataFrame(),
        news_df=pd.DataFrame(),
        trends_df=pd.DataFrame(),
        social_df=None,
        start_date="2017-01-01",
        end_date="2017-01-03",
    )
    assert not df.empty
    assert "weather_temp_mean_lag1" in df.columns
    assert "news_volume_lag1" in df.columns


def test_build_unified_panel_aligns_and_deduplicates():
    sales_df = pd.DataFrame({
        "store_nbr": [1, 1],
        "family": ["GROCERY I", "GROCERY I"],
        "date": ["2017-01-01", "2017-01-02"],
        "sales": [10.0, 12.0],
        "onpromotion": [1, 0],
    })
    stores_df = pd.DataFrame({
        "store_nbr": [1],
        "city": ["Quito"],
        "state": ["Pichincha"],
        "type": ["A"],
        "cluster": [1],
    })
    oil_df = pd.DataFrame({
        "date": ["2017-01-01", "2017-01-01"],  # duplicate date
        "dcoilwtico": [50.0, 50.0],
    })
    holidays_df = pd.DataFrame({
        "date": ["2017-01-01", "2017-01-01"],
        "type": ["Holiday", "Holiday"],
        "transferred": [False, False],
    })
    transactions_df = pd.DataFrame({
        "date": ["2017-01-01"],
        "store_nbr": [1],
        "transactions": [100],
    })

    panel = build_unified_panel(
        sales_df=sales_df,
        stores_df=stores_df,
        oil_df=oil_df,
        holidays_df=holidays_df,
        transactions_df=transactions_df,
        external_signals_df=None,
    )
    assert len(panel) == 2
    assert panel["dcoilwtico"].isna().sum() == 0
    assert panel["transactions"].tolist() == [100.0, 0.0]
    assert panel["is_holiday"].tolist() == [1, 0]
