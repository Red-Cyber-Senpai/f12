from functools import lru_cache
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import pandas as pd

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[3])
)

INVENTORY_ENGINE_PATH = PROJECT_ROOT / "src" / "inventory"
if str(INVENTORY_ENGINE_PATH) not in sys.path:
    sys.path.insert(0, str(INVENTORY_ENGINE_PATH))

from inventory_engine import calculate_inventory_policy, generate_recommendations


@lru_cache(maxsize=1)
def _compute_inventory_recommendations() -> pd.DataFrame:
    from api.services.forecast_service import data

    df = data
    profile_end = df["date"].max()
    profile_start = profile_end - pd.Timedelta(days=89)

    all_pairs = df[["store_nbr", "family"]].drop_duplicates()
    recent_df = df[(df["date"] >= profile_start) & (df["date"] <= profile_end)]

    recent_profile = (
        recent_df.groupby(["store_nbr", "family"], observed=True)["unit_sales"]
        .agg(avg_daily_demand="mean", std_daily_demand="std")
        .reset_index()
    )
    recent_profile["activity_status"] = "active_90d"

    full_profile = (
        df.groupby(["store_nbr", "family"], observed=True)["unit_sales"]
        .agg(avg_daily_demand="mean", std_daily_demand="std")
        .reset_index()
    )
    full_profile["activity_status"] = "low_activity_fallback"

    # Merge ensures all 1,729 valid store x family pairs receive an inventory profile (eliminates 31 false 404s)
    merged = all_pairs.merge(recent_profile, on=["store_nbr", "family"], how="left")
    missing_mask = merged["avg_daily_demand"].isna()
    if missing_mask.any():
        fallback = merged.loc[missing_mask, ["store_nbr", "family"]].merge(
            full_profile, on=["store_nbr", "family"], how="left"
        )
        merged.loc[missing_mask, "avg_daily_demand"] = fallback["avg_daily_demand"].values
        merged.loc[missing_mask, "std_daily_demand"] = fallback["std_daily_demand"].values
        merged.loc[missing_mask, "activity_status"] = "low_activity_fallback"

    merged["std_daily_demand"] = merged["std_daily_demand"].fillna(0.0)

    inventory_policy = calculate_inventory_policy(
        merged,
        lead_time_days=7,
        review_period_days=7,
        service_level_z=1.645,
    )
    inventory_policy["simulated_stock_on_hand"] = (
        inventory_policy["reorder_point"] * 0.4
    )
    return generate_recommendations(inventory_policy)


def load_inventory_recommendations() -> pd.DataFrame:
    return _compute_inventory_recommendations().copy()


def get_inventory_recommendation(
    store_nbr: int,
    family: str,
    stock_on_hand: Optional[float] = None,
    lead_time_days: int = 7,
    review_period_days: int = 7,
    holding_cost_per_unit: float = 0.5,
    stockout_cost_per_unit: float = 4.0,
    use_quantile_forecast: bool = True,
    forecast_model: str = "ensemble",
) -> Dict[str, Any]:
    inventory_df = load_inventory_recommendations()

    result = inventory_df[
        (inventory_df["store_nbr"] == store_nbr)
        & (inventory_df["family"].str.upper() == family.strip().upper())
    ]

    if result.empty:
        raise ValueError("Store and product family combination not found.")

    base_row = result.iloc[[0]].copy()
    matched_family = str(base_row["family"].iloc[0])

    q50_daily = None
    q90_daily = None
    if use_quantile_forecast:
        try:
            from api.services.forecast_service import data, forecast_demand

            next_date = (data["date"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            fc = forecast_demand(
                store_nbr=store_nbr,
                family=matched_family,
                forecast_date=next_date,
                horizon=7,
                model_name=forecast_model,
            )
            q50_vals = [float(f["q50"]) for f in fc["forecasts"] if pd.notna(f["q50"])]
            q90_vals = [float(f["q90"]) for f in fc["forecasts"] if pd.notna(f["q90"])]
            if q50_vals and q90_vals:
                q50_daily = [float(sum(q50_vals) / len(q50_vals))]
                q90_daily = [float(sum(q90_vals) / len(q90_vals))]
        except Exception:
            q50_daily = None
            q90_daily = None

    policy = calculate_inventory_policy(
        base_row[["store_nbr", "family", "avg_daily_demand", "std_daily_demand", "activity_status"]],
        lead_time_days=lead_time_days,
        review_period_days=review_period_days,
        service_level_z=1.645,
        q50_daily=q50_daily,
        q90_daily=q90_daily,
        holding_cost_per_unit=holding_cost_per_unit,
        stockout_cost_per_unit=stockout_cost_per_unit,
    )
    if stock_on_hand is not None:
        policy["simulated_stock_on_hand"] = float(max(0.0, stock_on_hand))
        policy["stock_source"] = "user_supplied"
    else:
        policy["simulated_stock_on_hand"] = policy["reorder_point"] * 0.4
        policy["stock_source"] = "simulated_40pct_rop"

    rec_df = generate_recommendations(policy)
    out = rec_df.iloc[0].to_dict()
    for k, v in list(out.items()):
        if hasattr(v, "item"):
            out[k] = v.item()
    return out
