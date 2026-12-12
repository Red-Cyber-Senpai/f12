"""Vectorized probabilistic inventory optimization engine (B4.5, zero torch)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import yaml

DEFAULT_INVENTORY_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "inventory.yaml"
_Z_80_HALF = 1.2816  # norm.ppf(0.9)


@dataclass(frozen=True)
class InventoryParams:
    service_level: float = 0.95
    lead_time_days: int = 7
    review_period_days: int = 7
    rho: float = 0.3
    default_days_of_cover: float = 10.0
    watch_buffer_ratio: float = 1.15


def load_inventory_params(path: Path = DEFAULT_INVENTORY_CONFIG) -> InventoryParams:
    """Load InventoryParams from YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return InventoryParams(
        service_level=float(data.get("service_level", 0.95)),
        lead_time_days=int(data.get("lead_time_days", 7)),
        review_period_days=int(data.get("review_period_days", 7)),
        rho=float(data.get("rho", 0.3)),
        default_days_of_cover=float(data.get("default_days_of_cover", 10.0)),
        watch_buffer_ratio=float(data.get("watch_buffer_ratio", 1.15)),
    )


def compute_recommendations(
    forecasts: pd.DataFrame,
    params: InventoryParams | None = None,
    on_hand: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute vectorized per-series inventory recommendations over lead_time_days."""
    cfg = params or InventoryParams()
    if forecasts.empty:
        return pd.DataFrame(
            columns=[
                "series_id",
                "lead_time_days",
                "service_level",
                "mu_L",
                "sigma_L",
                "safety_stock",
                "reorder_point",
                "order_up_to",
                "on_hand",
                "stockout_risk",
                "action",
                "on_hand_assumed",
            ]
        )

    lt = forecasts[forecasts["horizon_step"] <= cfg.lead_time_days].copy()
    sigma_t = np.maximum(
        0.0,
        (lt["q90"].to_numpy(dtype=np.float64) - lt["q10"].to_numpy(dtype=np.float64))
        / (2.0 * _Z_80_HALF),
    )
    lt["_q50"] = lt["q50"].to_numpy(dtype=np.float64)
    lt["_sigma_t"] = sigma_t
    lt["_sigma_t2"] = sigma_t**2

    agg = lt.groupby("series_id", sort=False, as_index=False).agg(
        mu_L=("_q50", "sum"),
        mean_daily_q50=("_q50", "mean"),
        sum_sigma=("_sigma_t", "sum"),
        sum_sigma2=("_sigma_t2", "sum"),
    )

    # Vectorized correlated lead-time std:
    # sqrt((1 - rho) * sum(sigma_t^2) + rho * (sum(sigma_t))^2)
    var_L = np.maximum(
        0.0,
        (1.0 - cfg.rho) * agg["sum_sigma2"].to_numpy(dtype=np.float64)
        + cfg.rho * (agg["sum_sigma"].to_numpy(dtype=np.float64) ** 2),
    )
    sigma_L = np.sqrt(var_L)
    mu_L = agg["mu_L"].to_numpy(dtype=np.float64)
    mean_daily = agg["mean_daily_q50"].to_numpy(dtype=np.float64)

    std_norm = NormalDist()
    z_val = std_norm.inv_cdf(cfg.service_level)
    safety_stock = z_val * sigma_L
    reorder_point = mu_L + safety_stock
    order_up_to = reorder_point + cfg.review_period_days * mean_daily

    if on_hand is not None:
        mapped = agg["series_id"].map(on_hand)
        assumed_mask = mapped.isna().to_numpy(dtype=bool)
        on_hand_vals = np.where(
            assumed_mask,
            cfg.default_days_of_cover * mean_daily,
            mapped.fillna(0.0).to_numpy(dtype=np.float64),
        )
    else:
        assumed_mask = np.ones(len(agg), dtype=bool)
        on_hand_vals = cfg.default_days_of_cover * mean_daily

    # Normal upper-tail probability P(D_L > on_hand)
    stockout_risk = np.empty(len(agg), dtype=np.float64)
    pos_sigma = sigma_L > 1e-12
    z_scores = np.zeros(len(agg), dtype=np.float64)
    z_scores[pos_sigma] = (on_hand_vals[pos_sigma] - mu_L[pos_sigma]) / sigma_L[pos_sigma]
    # Use vectorized erf approximation via scipy.special.ndtr if available, else math.erf
    try:
        from scipy.special import ndtr

        stockout_risk[pos_sigma] = 1.0 - ndtr(z_scores[pos_sigma])
    except ImportError:
        import math

        stockout_risk[pos_sigma] = [
            0.5 * (1.0 - math.erf(z / math.sqrt(2.0))) for z in z_scores[pos_sigma]
        ]

    zero_sigma = ~pos_sigma
    stockout_risk[zero_sigma] = np.where(mu_L[zero_sigma] > on_hand_vals[zero_sigma], 1.0, 0.0)
    stockout_risk = np.clip(stockout_risk, 0.0, 1.0)

    action = np.where(
        on_hand_vals <= reorder_point,
        "reorder_now",
        np.where(on_hand_vals <= reorder_point * cfg.watch_buffer_ratio, "watch", "ok"),
    )

    return pd.DataFrame(
        {
            "series_id": agg["series_id"].astype(str),
            "lead_time_days": np.int32(cfg.lead_time_days),
            "service_level": np.float32(cfg.service_level),
            "mu_L": mu_L.astype(np.float32),
            "sigma_L": sigma_L.astype(np.float32),
            "safety_stock": safety_stock.astype(np.float32),
            "reorder_point": reorder_point.astype(np.float32),
            "order_up_to": order_up_to.astype(np.float32),
            "on_hand": on_hand_vals.astype(np.float32),
            "stockout_risk": stockout_risk.astype(np.float32),
            "action": action,
            "on_hand_assumed": assumed_mask,
        }
    )
