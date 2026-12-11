"""Tests for foundation-model context saliency (A3.2)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from typing import Sequence

import pandas as pd

from src.contracts.explain import LOCAL_EXPLANATION_COLUMNS
from src.contracts.forecasting import HORIZON
from src.explainability.fm_saliency import (
    compute_context_saliency,
    summarize_week_saliency,
)
from src.forecasting.base import BaseForecaster


class ContextMeanDummyFM(BaseForecaster):
    """Dummy foundation forecaster whose q50 equals the last-56-day context mean."""

    name = "dummy_fm"
    version = "dummy-fm-1.0"

    def fit(self, panel: pd.DataFrame, train_end: date) -> "ContextMeanDummyFM":
        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        cutoff_date = pd.Timestamp(cutoff).date()
        work = panel.copy()
        work["_date"] = pd.to_datetime(work["date"]).dt.date
        hist = work[work["_date"] <= cutoff_date]
        sids = list(series_ids) if series_ids is not None else list(dict.fromkeys(hist["series_id"]))

        rows = []
        for sid in sids:
            sub = hist[hist["series_id"] == sid].sort_values("_date").tail(56)
            val = float(sub["sales"].mean())
            for step in range(1, horizon + 1):
                rows.append(
                    {
                        "series_id": sid,
                        "cutoff": cutoff_date,
                        "date": cutoff_date + timedelta(days=step),
                        "horizon_step": step,
                        "model_name": self.name,
                        "model_version": self.version,
                        "q10": max(0.0, val * 0.8),
                        "q50": val,
                        "q90": val * 1.2,
                        "mean": val,
                    }
                )
        return pd.DataFrame(rows)


def test_context_saliency_detects_level_shift_week() -> None:
    start = date(2017, 1, 1)
    cutoff = date(2017, 3, 25)  # 84 days
    rows = []
    for d_idx in range(84):
        cur = start + timedelta(days=d_idx)
        # Inject a large spike specifically in context_week_-3: (cutoff - 20d .. cutoff - 14d]
        days_ago = (cutoff - cur).days
        sales = 300.0 if 14 <= days_ago <= 20 else 100.0
        rows.append({"series_id": "1__GROCERY I", "date": cur, "sales": sales})
    panel = pd.DataFrame(rows)

    fm = ContextMeanDummyFM()
    saliency_df = compute_context_saliency(fm, panel, cutoff=cutoff, horizon=28, n_weeks=8)

    assert list(saliency_df.columns) == list(LOCAL_EXPLANATION_COLUMNS)
    assert set(saliency_df["feature"].unique()) == {f"context_week_-{k}" for k in range(1, 9)}
    assert (saliency_df["signal_source"] == "lag_history").all()
    assert (saliency_df["component"] == "foundation_model").all()

    summary = summarize_week_saliency(saliency_df)
    top_feature = summary.iloc[0]["feature"]
    assert top_feature == "context_week_-3"


def test_fm_saliency_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.explainability.fm_saliency; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
