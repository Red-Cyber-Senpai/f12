
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
)

from inventory.inventory_engine import (
    calculate_inventory_policy,
    generate_recommendations
)


def test_inventory_policy():
    sample = pd.DataFrame({
        "avg_daily_demand": [10.0, 20.0],
        "std_daily_demand": [2.0, 5.0]
    })

    result = calculate_inventory_policy(sample)

    assert (result["safety_stock"] >= 0).all()
    assert (result["reorder_point"] >= result["safety_stock"]).all()
    assert (result["order_up_to_level"] >= result["reorder_point"]).all()


def test_recommendation_logic():
    sample = pd.DataFrame({
        "safety_stock": [10, 20, 30],
        "reorder_point": [20, 40, 60],
        "order_up_to_level": [40, 80, 120],
        "simulated_stock_on_hand": [5, 30, 100]
    })

    result = generate_recommendations(sample)

    assert result.loc[0, "priority"] == "High"
    assert result.loc[1, "priority"] == "Medium"
    assert result.loc[2, "priority"] == "Low"

    assert result["recommended_order_qty"].tolist() == [35, 50, 20]
