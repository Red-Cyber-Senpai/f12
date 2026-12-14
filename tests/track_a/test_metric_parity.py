"""Cross-dataset metric parity tests (A7.3): independent NumPy/pandas vs metric_registry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common import storage
from src.contracts.dataset import get_spec
from src.evaluation.metric_registry import build_metric_payload


def _independent_metrics(df: pd.DataFrame, is_walmart: bool) -> dict[str, float]:
    y = df["y"].to_numpy(dtype=np.float64)
    q10 = df["q10"].to_numpy(dtype=np.float64)
    q50 = df["q50"].to_numpy(dtype=np.float64)
    q90 = df["q90"].to_numpy(dtype=np.float64)

    mae = float(np.mean(np.abs(y - q50)))
    sum_abs_y = float(np.sum(np.abs(y)))
    wape = float(np.sum(np.abs(y - q50)) / max(sum_abs_y, 1e-12))
    denom_smape = np.abs(y) + np.abs(q50)
    smape = float(np.mean(np.where(denom_smape > 0, 2.0 * np.abs(y - q50) / denom_smape, 0.0)))

    pinballs = []
    for alpha, q in ((0.1, q10), (0.5, q50), (0.9, q90)):
        diff = y - q
        pb = np.where(diff >= 0, alpha * diff, (alpha - 1.0) * diff)
        pinballs.append(float(np.mean(pb)))
    wql = float(np.mean(pinballs) / max(float(np.mean(np.abs(y))), 1e-12))

    coverage_80 = float(np.mean((y >= q10) & (y <= q90)))
    bias = float(np.sum(q50 - y) / max(sum_abs_y, 1e-12))
    interval_width = float(np.mean(q90 - q10))

    out = {
        "mae": mae,
        "wape": wape,
        "smape": smape,
        "wql": wql,
        "coverage_80": coverage_80,
        "bias": bias,
        "interval_width": interval_width,
    }
    if is_walmart and "weight" in df.columns:
        w = df["weight"].to_numpy(dtype=np.float64)
        out["wmae"] = float(np.sum(w * np.abs(y - q50)) / max(float(np.sum(w)), 1e-12))
    return out


@pytest.mark.parametrize("dataset_id", ["favorita", "walmart"])
def test_metric_parity_across_three_series_subsets(
    dataset_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_OFFLINE", "1")
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)

    if dataset_id == "favorita":
        err_path = storage.resolve("f12://monitoring/errors/2017-07-18.parquet")
    else:
        err_path = storage.resolve("f12://monitoring/errors/walmart/2012-07-27.parquet")

    df = pd.read_parquet(err_path)
    if dataset_id == "walmart" and "weight" not in df.columns and "is_holiday" in df.columns:
        df["weight"] = np.where(df["is_holiday"].fillna(0).astype(int) == 1, 5.0, 1.0)

    sids = sorted(df["series_id"].unique().tolist())
    subsets = [sids[:1], sids[: max(1, len(sids) // 2)], sids]
    for sub_sids in subsets:
        sub = df[df["series_id"].isin(sub_sids)].drop(
            columns=["scale", "wql", "pinball_mean", "abs_y"], errors="ignore"
        )
        payload = build_metric_payload(sub, dataset=dataset_id).metrics
        ref = _independent_metrics(sub, is_walmart=(dataset_id == "walmart"))

        for metric_name, ref_val in ref.items():
            entry = payload[metric_name]
            assert entry.status == "ok", f"{dataset_id} {metric_name}: {entry}"
            got = float(entry.value)
            rel_diff = abs(got - ref_val) / max(abs(ref_val), 1e-12)
            assert rel_diff < 1e-6, f"{dataset_id} {metric_name}: got={got}, ref={ref_val}"

        if dataset_id == "favorita":
            assert payload["wmae"].status == "not_applicable"
            assert payload["wmae"].reason == "undefined_for_dataset"
        else:
            assert payload["wmae"].status == "ok"

        assert payload["mase"].status == "unavailable"
        assert "missing_columns:scale" in (payload["mase"].reason or "")
