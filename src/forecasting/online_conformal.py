"""Tier-1 online conformal calibration and router weight smoothing (A4.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.contracts.forecasting import validate_forecast_frame


def _extract_family_series(
    df: pd.DataFrame, panel: pd.DataFrame | None = None
) -> pd.Series:
    fam_map: dict[str, str] = {}
    if panel is not None and "family" in panel.columns and "series_id" in panel.columns:
        sub = panel[["series_id", "family"]].drop_duplicates(subset=["series_id"])
        for row in sub.itertuples(index=False):
            fam_map[str(row.series_id)] = str(row.family)

    def _get_fam(sid: Any) -> str:
        s = str(sid)
        if s in fam_map:
            return fam_map[s]
        return s.split("__", 1)[1] if "__" in s else "ALL"

    return df["series_id"].map(_get_fam)


class OnlineConformal:
    """Per-family adaptive conformal interval calibrator (Tier-1)."""

    def __init__(
        self,
        alpha_target: float = 0.20,
        eta: float = 0.1,
        alpha_min: float = 0.02,
        alpha_max: float = 0.50,
    ) -> None:
        self.alpha_target = float(alpha_target)
        self.eta = float(eta)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.alpha_by_family: dict[str, float] = {}

    def get_scale(self, family: str) -> float:
        alpha_t = self.alpha_by_family.get(family, self.alpha_target)
        return float(np.clip(self.alpha_target / max(alpha_t, 1e-6), 0.25, 4.0))

    def update(
        self,
        realized_forecasts: pd.DataFrame,
        actuals_panel: pd.DataFrame,
    ) -> dict[str, float]:
        """Update per-family alpha_t from realized miscoverage rate."""
        fc = realized_forecasts.copy()
        fc["_date"] = pd.to_datetime(fc["date"]).dt.date
        act = actuals_panel.copy()
        act["_date"] = pd.to_datetime(act["date"]).dt.date
        t_col = "sales" if "sales" in act.columns else "unit_sales"

        merged = fc.merge(
            act[["series_id", "_date", t_col]].rename(columns={t_col: "_y"}),
            on=["series_id", "_date"],
            how="inner",
        )
        if merged.empty:
            return dict(self.alpha_by_family)

        merged["_fam"] = _extract_family_series(merged, actuals_panel)
        for fam, grp in merged.groupby("_fam", sort=False):
            fam_str = str(fam)
            y = grp["_y"].to_numpy(dtype=np.float64)
            q10 = grp["q10"].to_numpy(dtype=np.float64)
            q90 = grp["q90"].to_numpy(dtype=np.float64)
            miss_rate = float(np.mean((y < q10) | (y > q90)))
            alpha_t = self.alpha_by_family.get(fam_str, self.alpha_target)
            alpha_next = float(
                np.clip(
                    alpha_t + self.eta * (self.alpha_target - miss_rate),
                    self.alpha_min,
                    self.alpha_max,
                )
            )
            self.alpha_by_family[fam_str] = alpha_next

        return dict(self.alpha_by_family)

    def calibrate(
        self,
        forecasts: pd.DataFrame,
        panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Scale q10/q90 around q50, clip >= 0, and enforce 0 <= q10 <= q50 <= q90."""
        out = forecasts.copy()
        families = _extract_family_series(out, panel)
        scales = np.array([self.get_scale(str(f)) for f in families], dtype=np.float64)

        q10 = out["q10"].to_numpy(dtype=np.float64)
        q50 = out["q50"].to_numpy(dtype=np.float64)
        q90 = out["q90"].to_numpy(dtype=np.float64)

        lower = np.minimum(q50, q50 - scales * (q50 - q10))
        upper = np.maximum(q50, q50 + scales * (q90 - q50))

        q_mat = np.sort(np.clip(np.column_stack([lower, q50, upper]), 0.0, None), axis=1)
        out["q10"] = q_mat[:, 0].astype(forecasts["q10"].dtype)
        out["q50"] = q_mat[:, 1].astype(forecasts["q50"].dtype)
        out["q90"] = q_mat[:, 2].astype(forecasts["q90"].dtype)

        validate_forecast_frame(out)
        return out


def reweight_router_weights(
    prev_weights: dict[str, float],
    recent_pinball: dict[str, float],
    half_life_days: float = 14.0,
    step_days: float = 14.0,
    max_step_delta: float = 0.2,
) -> dict[str, float]:
    """Smoothly update router weights with exponential recency and max_step_delta cap."""
    keys = list(prev_weights.keys())
    if not keys:
        return {}

    decay = float(0.5 ** (step_days / max(half_life_days, 1e-6)))
    losses = np.array([max(float(recent_pinball.get(k, 1.0)), 1e-8) for k in keys], dtype=np.float64)
    inv_losses = 1.0 / losses
    target_w = inv_losses / np.sum(inv_losses)

    prev_arr = np.array([max(float(prev_weights.get(k, 0.0)), 0.0) for k in keys], dtype=np.float64)
    if np.sum(prev_arr) <= 0:
        prev_arr = np.full(len(keys), 1.0 / len(keys), dtype=np.float64)
    else:
        prev_arr = prev_arr / np.sum(prev_arr)

    blended = decay * prev_arr + (1.0 - decay) * target_w
    diff = blended - prev_arr
    max_abs_diff = float(np.max(np.abs(diff)))
    scale = min(1.0, max_step_delta / max(max_abs_diff, 1e-12))
    updated = np.clip(prev_arr + scale * diff, 0.0, None)
    updated = updated / float(np.sum(updated))

    return {k: float(v) for k, v in zip(keys, updated)}


__all__ = ["OnlineConformal", "reweight_router_weights"]
