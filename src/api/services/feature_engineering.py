import pandas as pd


CATEGORICAL_COLUMNS = [
    "store_nbr",
    "family",
    "cluster",
    "type"
]


def build_forecast_features(
    data,
    model,
    store_nbr,
    family,
    forecast_date,
    onpromotion=0
):
    """
    Build a model-compatible forecast input.

    Supports models with different feature schemas, including
    the 17-feature incumbent and 21-feature candidate.

    Parameters
    ----------
    data : pandas.DataFrame
        Processed retail demand dataset.
    model : LightGBM model
        Model whose feature names and categorical metadata
        determine the final input schema.
    store_nbr : int
        Retail store identifier.
    family : str
        Product family.
    forecast_date : str or datetime
        Date to forecast.
    onpromotion : int
        Promotion indicator.

    Returns
    -------
    pandas.DataFrame
        One-row feature dataframe in the model's exact
        expected feature order.
    """

    forecast_date = pd.to_datetime(forecast_date)

    series = data[
        (data["store_nbr"] == store_nbr) &
        (data["family"] == family)
    ].sort_values("date")

    if series.empty:
        raise ValueError(
            "Store and product family combination not found."
        )

    history = series[
        pd.to_datetime(series["date"]) < forecast_date
    ]

    if len(history) < 28:
        raise ValueError(
            "Insufficient historical data for forecasting."
        )

    sales = history["unit_sales"].to_numpy()
    latest = history.iloc[-1]

    # Complete feature representation shared by V1 and V2.
    features = {
        "store_nbr": store_nbr,
        "family": family,
        "onpromotion": onpromotion,
        "cluster": latest["cluster"],
        "type": latest["type"],

        "day_of_week": forecast_date.dayofweek,
        "day_of_month": forecast_date.day,
        "day_of_year": forecast_date.dayofyear,
        "week_of_year": int(
            forecast_date.isocalendar().week
        ),
        "month": forecast_date.month,
        "quarter": forecast_date.quarter,
        "year": forecast_date.year,

        "is_weekend": int(forecast_date.dayofweek >= 5),
        "is_month_start": int(forecast_date.is_month_start),
        "is_month_end": int(forecast_date.is_month_end),

        "lag_1": sales[-1],
        "lag_7": sales[-7],
        "lag_14": sales[-14],
        "lag_28": sales[-28],

        "rolling_mean_7": sales[-7:].mean(),
        "rolling_mean_28": sales[-28:].mean()
    }

    input_df = pd.DataFrame([features])

    expected_features = list(model.feature_name_)

    missing_features = [
        feature for feature in expected_features
        if feature not in input_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    # Match the model's original feature ordering.
    input_df = input_df[expected_features].copy()

    # Restore categorical metadata saved during training.
    saved_categories = model.booster_.pandas_categorical

    if len(saved_categories) != len(CATEGORICAL_COLUMNS):
        raise ValueError(
            "Model categorical metadata does not match "
            "the expected categorical columns."
        )

    for column, categories in zip(
        CATEGORICAL_COLUMNS,
        saved_categories
    ):
        if column not in input_df.columns:
            continue

        input_df[column] = pd.Categorical(
            input_df[column],
            categories=categories
        )

        if input_df[column].isna().any():
            raise ValueError(
                f"Unknown categorical value for feature: {column}"
            )

    return input_df
