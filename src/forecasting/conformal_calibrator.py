"""Split-conformal quantile calibration per (family, horizon_bucket) (A2.4)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.contracts.forecasting import SCHEMA_VERSION, validate_forecast_frame
from src.forecasting.base import resolve_uri

CALIBRATOR_FILENAME = "conformal_calibrator.json"

HORIZON_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("1-7", 1, 7),
    ("8-14", 8, 14),
    ("15-28", 15, 28),
)


def horizon_bucket(step: int) -> str:
    """Map horizon_step (1..28) to its conformal calibration bucket."""
    s = int(step)
    if s <= 7:
        return "1-7"
    if s <= 14:
        return "8-14"
    return "15-28"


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


def _finite_sample_quantile(scores: np.ndarray, target_coverage: float) -> float:
    n = len(scores)
    if n == 0:
        return 0.0
    q_level = min(1.0, float(np.ceil((n + 1) * target_coverage) / n))
    return float(np.quantile(scores, q_level))


class ConformalCalibrator:
    """Split-conformal CQR calibrator per (family, horizon_bucket)."""

    def __init__(
        self,
        target_coverage: float = 0.80,
        deltas: dict[str, dict[str, float]] | None = None,
        global_deltas: dict[str, float] | None = None,
    ) -> None:
        self.target_coverage = float(target_coverage)
        self.deltas: dict[str, dict[str, float]] = deltas or {}
        self.global_deltas: dict[str, float] = global_deltas or {}

    def fit(
        self,
        calibration_forecasts: pd.DataFrame,
        actuals_panel: pd.DataFrame,
        target_coverage: float = 0.80,
    ) -> "ConformalCalibrator":
        """Fit signed CQR adjustments per (family, horizon_bucket) and global fallback."""
        self.target_coverage = float(target_coverage)

        cal = calibration_forecasts.copy()
        cal["_date"] = pd.to_datetime(cal["date"]).dt.date

        act = actuals_panel.copy()
        act["_date"] = pd.to_datetime(act["date"]).dt.date
        target_col = "sales" if "sales" in act.columns else "unit_sales"
        act_cols = ["series_id", "_date", target_col]
        if "family" in act.columns:
            act_cols.append("family")

        merged = cal.merge(
            act[act_cols].rename(columns={target_col: "_y"}),
            on=["series_id", "_date"],
            how="inner",
        )
        if merged.empty:
            raise ValueError(
                "No overlapping (series_id, date) rows between calibration_forecasts and actuals_panel."
            )

        if "family" not in merged.columns:
            merged["family"] = _extract_family_series(merged, actuals_panel)
        merged["_bucket"] = merged["horizon_step"].map(horizon_bucket)

        y = merged["_y"].to_numpy(dtype=np.float64)
        q10 = merged["q10"].to_numpy(dtype=np.float64)
        q90 = merged["q90"].to_numpy(dtype=np.float64)
        merged["_score"] = np.maximum(q10 - y, y - q90)

        self.global_deltas = {}
        for bucket, grp in merged.groupby("_bucket", sort=False):
            self.global_deltas[str(bucket)] = _finite_sample_quantile(
                grp["_score"].to_numpy(dtype=np.float64), self.target_coverage
            )

        self.deltas = {}
        for (fam, bucket), grp in merged.groupby(["family", "_bucket"], sort=False):
            fam_str = str(fam)
            bucket_str = str(bucket)
            self.deltas.setdefault(fam_str, {})[bucket_str] = _finite_sample_quantile(
                grp["_score"].to_numpy(dtype=np.float64), self.target_coverage
            )

        return self

    def calibrate(
        self,
        forecasts: pd.DataFrame,
        panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Apply learned conformal deltas to q10 and q90, clip at 0, and re-sort."""
        out = forecasts.copy()
        families = _extract_family_series(out, panel)
        buckets = out["horizon_step"].map(horizon_bucket)

        adj = np.array(
            [
                self.deltas.get(str(fam), {}).get(
                    str(bkt), self.global_deltas.get(str(bkt), 0.0)
                )
                for fam, bkt in zip(families, buckets)
            ],
            dtype=np.float64,
        )

        q10 = out["q10"].to_numpy(dtype=np.float64) - adj
        q50 = out["q50"].to_numpy(dtype=np.float64)
        q90 = out["q90"].to_numpy(dtype=np.float64) + adj

        q_mat = np.column_stack([q10, q50, q90])
        q_mat = np.clip(q_mat, 0.0, None)
        q_mat = np.sort(q_mat, axis=1)

        out["q10"] = q_mat[:, 0].astype(forecasts["q10"].dtype)
        out["q50"] = q_mat[:, 1].astype(forecasts["q50"].dtype)
        out["q90"] = q_mat[:, 2].astype(forecasts["q90"].dtype)

        validate_forecast_frame(out)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "target_coverage": self.target_coverage,
            "horizon_buckets": [list(b) for b in HORIZON_BUCKETS],
            "deltas": self.deltas,
            "global_deltas": self.global_deltas,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ConformalCalibrator":
        return cls(
            target_coverage=float(payload.get("target_coverage", 0.80)),
            deltas={
                str(fam): {str(b): float(v) for b, v in bmap.items()}
                for fam, bmap in payload.get("deltas", {}).items()
            },
            global_deltas={
                str(b): float(v) for b, v in payload.get("global_deltas", {}).items()
            },
        )

    def save(self, uri: str) -> None:
        """Atomically save calibration parameters as JSON beside a model directory."""
        target_dir = resolve_uri(uri)
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / CALIBRATOR_FILENAME
        fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix=".tmp_cal_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2)
                f.write("\n")
            os.replace(tmp_path, dest)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    @classmethod
    def load(cls, uri: str) -> "ConformalCalibrator":
        """Load calibration parameters from JSON in a model directory."""
        target_dir = resolve_uri(uri)
        path = target_dir / CALIBRATOR_FILENAME
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)


__all__ = [
    "CALIBRATOR_FILENAME",
    "ConformalCalibrator",
    "HORIZON_BUCKETS",
    "horizon_bucket",
]
