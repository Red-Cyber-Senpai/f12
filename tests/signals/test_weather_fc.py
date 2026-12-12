"""Tests for seeded weather forecast-proxy (B4.3)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.signals.weather import add_weather_forecast_proxy


def test_weather_fc_lead0_exact_monotone_and_deterministic() -> None:
    dates = pd.date_range("2017-01-01", periods=50, freq="D").date
    df = pd.DataFrame(
        {
            "city": ["Quito"] * 50,
            "date": dates,
            "temp_max_c": np.full(50, 20.0, dtype="float32"),
            "precip_mm": np.full(50, 2.5, dtype="float32"),
        }
    )

    lead0 = add_weather_forecast_proxy(df, lead_days=0, seed=42)
    assert np.allclose(lead0["temp_max_c_fc"], lead0["temp_max_c"])
    assert np.allclose(lead0["precip_mm_fc"], lead0["precip_mm"])

    lead1 = add_weather_forecast_proxy(df, lead_days=1, seed=42)
    lead1_b = add_weather_forecast_proxy(df, lead_days=1, seed=42)
    assert lead1["temp_max_c_fc"].equals(lead1_b["temp_max_c_fc"])
    assert lead1["precip_mm_fc"].equals(lead1_b["precip_mm_fc"])
    assert (lead1["precip_mm_fc"] >= 0.0).all()

    lead7 = add_weather_forecast_proxy(df, lead_days=7, seed=42)
    std1 = float((lead1["temp_max_c_fc"] - lead1["temp_max_c"]).std())
    std7 = float((lead7["temp_max_c_fc"] - lead7["temp_max_c"]).std())
    assert std7 > std1
