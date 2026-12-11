
from pathlib import Path
import sys
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from explainability.explainability_engine import (
    create_shap_explainer,
    explain_prediction,
    get_shap_global_importance
)


def test_shap_explanation_and_global_importance():

    model = joblib.load(PROJECT_ROOT / "models/forecasting/lightgbm_model.pkl")

    dataset = pd.read_parquet(
        PROJECT_ROOT / "data/processed/f12_retail_demand_dataset.parquet"
    )

    dataset = dataset.sort_values(
        ["store_nbr", "family", "date"]
    ).copy()

    grouped = dataset.groupby(
        ["store_nbr", "family"],
        observed=True
    )["unit_sales"]

    dataset["lag_1"] = grouped.shift(1)
    dataset["lag_7"] = grouped.shift(7)
    dataset["lag_14"] = grouped.shift(14)
    dataset["lag_28"] = grouped.shift(28)

    dataset["rolling_mean_7"] = grouped.transform(
        lambda x: x.shift(1).rolling(7).mean()
    )

    dataset["rolling_mean_28"] = grouped.transform(
        lambda x: x.shift(1).rolling(28).mean()
    )

    feature_names = model.feature_name_

    dataset = dataset.dropna(
        subset=feature_names
    ).sample(n=10, random_state=42)

    X = dataset[feature_names].copy()

    categorical_features = [
        "store_nbr", "family", "cluster", "type"
    ]

    for feature in categorical_features:
        X[feature] = X[feature].astype("category")

    categorical_metadata = model.booster_.pandas_categorical

    for feature, categories in zip(
        categorical_features, categorical_metadata
    ):
        X[feature] = X[feature].cat.set_categories(categories)

    explainer = create_shap_explainer(model)

    result = explain_prediction(explainer, model, X)

    assert result["shap_values"].values.shape == X.shape
    assert len(result["predictions"]) == len(X)

    global_importance = get_shap_global_importance(
        result["shap_values"],
        feature_names
    )

    assert len(global_importance) == len(feature_names)
    assert global_importance["mean_abs_shap"].ge(0).all()
