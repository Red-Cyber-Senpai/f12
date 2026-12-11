import os
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

from src.forecasting.base import QuantileForecast

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[2])
)

CATEGORICAL_COLUMNS: List[str] = ["store_nbr", "family", "cluster", "type"]

EXOGENOUS_PARQUET_COLUMNS: List[str] = [
    "dcoilwtico",
    "transactions",
    "holiday_count",
    "has_holiday",
    "has_event",
    "has_additional",
    "has_transfer",
    "has_bridge",
    "has_work_day",
]

EXTERNAL_SIGNAL_COLUMNS: List[str] = [
    "weather_temp_mean_lag1",
    "weather_precip_sum_lag1",
    "weather_wind_max_lag1",
    "weather_temp_anomaly_lag1",
    "weather_heavy_rain_lag1",
    "news_volume_lag1",
    "news_tone_lag1",
    "search_interest_lag1",
]

FULL_V3_FEATURES: List[str] = [
    "store_nbr",
    "family",
    "onpromotion",
    "cluster",
    "type",
    "day_of_week",
    "day_of_month",
    "day_of_year",
    "week_of_year",
    "month",
    "quarter",
    "year",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    *EXOGENOUS_PARQUET_COLUMNS,
    *EXTERNAL_SIGNAL_COLUMNS,
]


def prepare_training_frame(
    df: pd.DataFrame, external_signals: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """Build lag/rolling + exogenous + lagged external signal features without leakage."""
    work = df.sort_values(["store_nbr", "family", "date"]).copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()

    if external_signals is not None and not external_signals.empty:
        ext = external_signals.copy()
        ext["date"] = pd.to_datetime(ext["date"]).dt.normalize()
        work = work.merge(ext, on=["date", "city"], how="left")

    grp = work.groupby(["store_nbr", "family"], observed=True)["unit_sales"]
    work["lag_1"] = grp.shift(1)
    work["lag_7"] = grp.shift(7)
    work["lag_14"] = grp.shift(14)
    work["lag_28"] = grp.shift(28)
    work["rolling_mean_7"] = grp.transform(lambda s: s.shift(1).rolling(7).mean())
    work["rolling_mean_28"] = grp.transform(lambda s: s.shift(1).rolling(28).mean())

    # Causal forward-fill on transactions/oil per series if missing
    if "transactions" in work.columns:
        work["transactions"] = (
            work.groupby("store_nbr", observed=True)["transactions"].ffill().fillna(0.0)
        )
    for col in EXOGENOUS_PARQUET_COLUMNS + EXTERNAL_SIGNAL_COLUMNS:
        if col not in work.columns:
            work[col] = 0.0
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0)

    work = work.dropna(
        subset=["lag_1", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"]
    ).copy()
    return work


class LGBMQuantileForecaster:
    """Full-feature LightGBM quantile suite (Q10 / Q50 / Q90) with recursive multi-horizon support."""

    def __init__(
        self,
        model_id: str = "lgbm_quantile_v3",
        models: Optional[Dict[str, Any]] = None,
        categories_map: Optional[Dict[str, List[Any]]] = None,
        feature_names: Optional[List[str]] = None,
    ):
        self.model_id = model_id
        self.models = models or {}
        self.categories_map = categories_map or {}
        self.feature_names = feature_names or list(FULL_V3_FEATURES)

    def fit(
        self,
        train_df: pd.DataFrame,
        sample_weight: Optional[Sequence[float]] = None,
        n_estimators: int = 250,
        learning_rate: float = 0.06,
    ) -> "LGBMQuantileForecaster":
        from lightgbm import LGBMRegressor

        df = train_df.copy()
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0.0

        self.categories_map = {}
        for col in CATEGORICAL_COLUMNS:
            df[col] = df[col].astype("category")
            self.categories_map[col] = list(df[col].cat.categories)

        X = df[self.feature_names].copy()
        y = df["unit_sales"].to_numpy(dtype=float)

        self.models = {}
        for q_label, alpha in [("q10", 0.1), ("q50", 0.5), ("q90", 0.9)]:
            reg = LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                num_leaves=63,
                subsample_for_bin=50000,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            reg.fit(X, y, sample_weight=sample_weight)
            self.models[q_label] = reg

        return self

    def _encode_row(self, features: Dict[str, Any]) -> pd.DataFrame:
        row_df = pd.DataFrame([features])[self.feature_names].copy()
        for col in CATEGORICAL_COLUMNS:
            cats = self.categories_map.get(col)
            if cats is not None:
                row_df[col] = pd.Categorical(row_df[col], categories=cats)
            else:
                row_df[col] = row_df[col].astype("category")
        return row_df

    def build_step_features(
        self,
        sales_buffer: List[float],
        latest_row: pd.Series,
        target_date: pd.Timestamp,
        store_nbr: int,
        family: str,
        onpromotion: int,
        ext_row: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        arr = np.asarray(sales_buffer, dtype=float)
        ext_row = ext_row or {}
        features: Dict[str, Any] = {
            "store_nbr": store_nbr,
            "family": family,
            "onpromotion": int(onpromotion),
            "cluster": latest_row["cluster"],
            "type": latest_row["type"],
            "day_of_week": target_date.dayofweek,
            "day_of_month": target_date.day,
            "day_of_year": target_date.dayofyear,
            "week_of_year": int(target_date.isocalendar().week),
            "month": target_date.month,
            "quarter": target_date.quarter,
            "year": target_date.year,
            "is_weekend": int(target_date.dayofweek >= 5),
            "is_month_start": int(target_date.is_month_start),
            "is_month_end": int(target_date.is_month_end),
            "lag_1": float(arr[-1]),
            "lag_7": float(arr[-7]),
            "lag_14": float(arr[-14]),
            "lag_28": float(arr[-28]),
            "rolling_mean_7": float(arr[-7:].mean()),
            "rolling_mean_28": float(arr[-28:].mean()),
        }
        for col in EXOGENOUS_PARQUET_COLUMNS:
            val = latest_row[col] if col in latest_row.index and pd.notna(latest_row[col]) else 0.0
            features[col] = float(val)
        for col in EXTERNAL_SIGNAL_COLUMNS:
            features[col] = float(ext_row.get(col, 0.0))

        return self._encode_row(features)

    def predict_quantiles(
        self,
        series_df: pd.DataFrame,
        store_nbr: int,
        family: str,
        start_date: str,
        horizon: int = 16,
        onpromotion: int = 0,
        external_signals: Optional[pd.DataFrame] = None,
    ) -> QuantileForecast:
        start_ts = pd.to_datetime(start_date).normalize()
        history = series_df[
            (series_df["store_nbr"] == store_nbr)
            & (series_df["family"] == family)
            & (pd.to_datetime(series_df["date"]) < start_ts)
        ].sort_values("date")

        if history.empty:
            raise ValueError("Store and product family combination not found.")
        if len(history) < 28:
            raise ValueError("Insufficient historical data for forecasting.")

        sales_buf = history["unit_sales"].to_numpy(dtype=float).tolist()
        latest = history.iloc[-1]
        city = str(latest["city"]) if "city" in latest.index else ""

        ext_lookup: Dict[pd.Timestamp, Dict[str, float]] = {}
        if external_signals is not None and not external_signals.empty and city:
            sub_ext = external_signals[external_signals["city"] == city]
            for r in sub_ext.itertuples(index=False):
                dt = pd.to_datetime(r.date).normalize()
                ext_lookup[dt] = {
                    col: float(getattr(r, col, 0.0)) for col in EXTERNAL_SIGNAL_COLUMNS
                }

        horizon_dates: List[str] = []
        q10_list: List[float] = []
        q50_list: List[float] = []
        q90_list: List[float] = []

        for step in range(horizon):
            target_dt = start_ts + pd.Timedelta(days=step)
            ext_row = ext_lookup.get(target_dt, ext_lookup.get(pd.to_datetime(latest["date"]).normalize(), {}))
            X_step = self.build_step_features(
                sales_buffer=sales_buf,
                latest_row=latest,
                target_date=target_dt,
                store_nbr=store_nbr,
                family=family,
                onpromotion=onpromotion,
                ext_row=ext_row,
            )
            p10 = float(self.models["q10"].predict(X_step)[0])
            p50 = float(self.models["q50"].predict(X_step)[0])
            p90 = float(self.models["q90"].predict(X_step)[0])

            p10 = max(0.0, p10)
            p50 = max(p10, p50)
            p90 = max(p50, p90)

            horizon_dates.append(target_dt.strftime("%Y-%m-%d"))
            q10_list.append(p10)
            q50_list.append(p50)
            q90_list.append(p90)
            sales_buf.append(p50)

        return QuantileForecast(
            store_nbr=store_nbr,
            family=family,
            horizon_dates=horizon_dates,
            point=list(q50_list),
            q10=q10_list,
            q50=q50_list,
            q90=q90_list,
            model_id=self.model_id,
            metadata={"features_used": len(self.feature_names)},
        ).enforce_monotonicity()

    def save(self, path: Optional[Path] = None) -> Path:
        target = path or (
            PROJECT_ROOT / "models" / "forecasting" / f"{self.model_id}.pkl"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump(
                {
                    "model_id": self.model_id,
                    "models": self.models,
                    "categories_map": self.categories_map,
                    "feature_names": self.feature_names,
                },
                f,
            )
        return target

    @classmethod
    def load(cls, path: Path) -> "LGBMQuantileForecaster":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        return cls(
            model_id=payload["model_id"],
            models=payload["models"],
            categories_map=payload["categories_map"],
            feature_names=payload["feature_names"],
        )
