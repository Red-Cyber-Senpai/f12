
import numpy as np
import pandas as pd

def calculate_inventory_policy(
    demand_profile,
    lead_time_days=7,
    review_period_days=7,
    service_level_z=1.645,
    q50_daily=None,
    q90_daily=None,
    holding_cost_per_unit=0.5,
    stockout_cost_per_unit=4.0,
):
    df = demand_profile.copy()

    parametric_ss = (
        service_level_z *
        df["std_daily_demand"] *
        np.sqrt(lead_time_days)
    )

    if q50_daily is not None and q90_daily is not None:
        df["q50_daily_forecast"] = np.asarray(q50_daily, dtype=float)
        df["q90_daily_forecast"] = np.asarray(q90_daily, dtype=float)
        quantile_ss = np.maximum(
            0.0,
            (df["q90_daily_forecast"] - df["q50_daily_forecast"]) * np.sqrt(lead_time_days),
        )
        # Use max of quantile upside tail and parametric safety stock for risk-aware protection
        df["safety_stock"] = np.maximum(parametric_ss, quantile_ss)
        effective_daily = np.where(
            df["q50_daily_forecast"] > 0, df["q50_daily_forecast"], df["avg_daily_demand"]
        )
        df["sizing_method"] = "quantile_risk_aware"
    else:
        df["safety_stock"] = parametric_ss
        effective_daily = df["avg_daily_demand"]
        df["sizing_method"] = "parametric_normal"

    df["reorder_point"] = (
        effective_daily * lead_time_days +
        df["safety_stock"]
    )

    df["order_up_to_level"] = (
        effective_daily *
        (lead_time_days + review_period_days) +
        df["safety_stock"] * np.sqrt((lead_time_days + review_period_days) / max(1, lead_time_days))
    )

    df[[
        "safety_stock",
        "reorder_point",
        "order_up_to_level"
    ]] = df[[
        "safety_stock",
        "reorder_point",
        "order_up_to_level"
    ]].apply(np.ceil)

    df["holding_cost_per_unit"] = float(holding_cost_per_unit)
    df["stockout_cost_per_unit"] = float(stockout_cost_per_unit)

    return df


def generate_recommendations(inventory_df, stock_column="simulated_stock_on_hand"):
    df = inventory_df.copy()

    df["recommended_order_qty"] = np.maximum(
        0,
        df["order_up_to_level"] - df[stock_column]
    )

    df["inventory_status"] = np.select(
        [
            df[stock_column] <= df["safety_stock"],
            df[stock_column] <= df["reorder_point"]
        ],
        ["Critical", "Reorder"],
        default="Healthy"
    )

    df["priority"] = np.select(
        [
            df["inventory_status"] == "Critical",
            df["inventory_status"] == "Reorder"
        ],
        ["High", "Medium"],
        default="Low"
    )

    df["recommendation"] = np.where(
        df["recommended_order_qty"] > 0,
        "Replenish",
        "No Order"
    )

    if "holding_cost_per_unit" in df.columns and "stockout_cost_per_unit" in df.columns:
        expected_shortfall = np.maximum(0.0, df["reorder_point"] - df[stock_column])
        df["estimated_holding_cost"] = (
            df[stock_column] + df["recommended_order_qty"]
        ) * df["holding_cost_per_unit"]
        df["estimated_stockout_risk_cost"] = expected_shortfall * df["stockout_cost_per_unit"]

    return df
