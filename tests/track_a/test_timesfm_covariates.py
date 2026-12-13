"""Tests for TimesFM native covariate support (A6.4)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.contracts.forecasting import validate_forecast_frame
from src.forecasting.factory import build_forecaster
from src.forecasting.features import mask_panel_for_inference
from src.forecasting.timesfm_forecaster import TimesFMForecaster


class _MockTimesFMModel:
    def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        b = len(inputs)
        pts = np.full((b, horizon), 100.0, dtype=np.float32)
        q_all = np.zeros((b, horizon, 10), dtype=np.float32)
        q_all[..., 1] = 85.0
        q_all[..., 5] = 100.0
        q_all[..., 9] = 115.0
        return pts, q_all

    def forecast_with_covariates(
        self,
        inputs: list[list[float]],
        dynamic_numerical_covariates: dict[str, list[list[float]]] | None = None,
        static_categorical_covariates: dict[str, list[str | int]] | None = None,
        **kwargs,
    ) -> tuple[np.ndarray, ...]:
        b = len(inputs)
        # Shift point forecast by +20 on promo days in the horizon
        promo_seqs = (dynamic_numerical_covariates or {}).get("onpromotion", [])
        out = np.full((b, 28), 100.0, dtype=np.float32)
        for i, seq in enumerate(promo_seqs):
            fut_promo = np.asarray(seq[-28:], dtype=np.float32)
            out[i] += 20.0 * fut_promo
        return (out,)


def _make_panel(n_days: int = 80) -> pd.DataFrame:
    start = date(2017, 1, 1)
    rows = []
    for s_idx, fam in ((1, "GROCERY I"), (2, "BEVERAGES")):
        sid = f"{s_idx}__{fam}"
        for d_idx in range(n_days):
            cur = start + timedelta(days=d_idx)
            rows.append(
                {
                    "series_id": sid,
                    "date": cur,
                    "store_nbr": s_idx,
                    "family": fam,
                    "sales": 100.0,
                    "onpromotion": int(d_idx % 5 == 0),
                    "is_holiday_national": 0,
                    "is_payday": int(cur.day == 15),
                    "is_workday": 1,
                    "event_flag": 0,
                }
            )
    return pd.DataFrame(rows)


def test_timesfm_covariate_matrix_and_mocked_predict() -> None:
    panel = _make_panel(n_days=80)
    cutoff = date(2017, 2, 15)
    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=28)

    tfm = build_forecaster("timesfm_cov")
    assert isinstance(tfm, TimesFMForecaster)
    assert tfm.use_covariates is True

    tfm._model = _MockTimesFMModel()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 2 * 28


def test_multibatch_covariate_lengths() -> None:
    panel = _make_panel(n_days=80)
    s3 = panel[panel["series_id"] == "1__GROCERY I"].copy()
    s3["series_id"] = "3__DAIRY"
    s3["store_nbr"] = 3
    s3["family"] = "DAIRY"
    panel3 = pd.concat([panel, s3], ignore_index=True)

    cutoff = date(2017, 2, 15)
    inf_panel = mask_panel_for_inference(panel3, cutoff=cutoff, horizon=28)

    tfm = build_forecaster("timesfm_cov", batch_size=2)
    tfm._model = _MockTimesFMModel()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 3 * 28


def test_64_series_category_and_timestamp_dtypes() -> None:
    start = pd.Timestamp("2017-01-01")
    rows = []
    for s_idx in range(64):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(60):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + pd.Timedelta(days=d_idx),
                    "store_nbr": s_idx + 1,
                    "family": "GROCERY I",
                    "sales": 100.0,
                    "onpromotion": int(d_idx % 4 == 0),
                }
            )
    panel = pd.DataFrame(rows)
    panel["series_id"] = panel["series_id"].astype("category")
    panel["date"] = pd.to_datetime(panel["date"])

    cutoff = date(2017, 2, 1)
    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=28)

    class _InPlacePadMock(_MockTimesFMModel):
        def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            while len(inputs) < 64:
                inputs.append(inputs[-1])
            return super().forecast(horizon, inputs)

    tfm = build_forecaster("timesfm_cov", batch_size=64)
    tfm._model = _InPlacePadMock()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 64 * 28


def test_65_series_remainder_batch_with_batch_size_64() -> None:
    start = pd.Timestamp("2017-01-01")
    rows = []
    for s_idx in range(65):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(60):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + pd.Timedelta(days=d_idx),
                    "store_nbr": s_idx + 1,
                    "family": "GROCERY I",
                    "sales": 100.0,
                    "onpromotion": int(d_idx % 4 == 0),
                }
            )
    panel = pd.DataFrame(rows)
    cutoff = date(2017, 2, 1)
    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=28)

    class _InPlacePadMock(_MockTimesFMModel):
        def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            while len(inputs) < 64:
                inputs.append(inputs[-1])
            return super().forecast(horizon, inputs)

    tfm = build_forecaster("timesfm_cov", batch_size=64)
    tfm._model = _InPlacePadMock()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 65 * 28


def test_build_covariates_exact_length_and_no_empty_dicts() -> None:
    panel = _make_panel(n_days=80)
    cutoff_ts = pd.Timestamp(date(2017, 2, 15))
    tfm = TimesFMForecaster(use_covariates=True)
    dyn, stat = tfm._build_covariates_for_batch(
        panel, ["1__GROCERY I", "2__BEVERAGES"], cutoff_ts, horizon=28, ctx_lengths=[46, 46]
    )
    assert "onpromotion" in dyn
    assert all(len(seq) == 46 + 28 for seq in dyn["onpromotion"])
    assert "store_nbr" in stat and "family" in stat

    # When no covariate columns match, predict() skips forecast_with_covariates
    minimal_panel = panel[["series_id", "date", "sales"]].copy()
    tfm2 = TimesFMForecaster(use_covariates=True)
    tfm2._model = _MockTimesFMModel()
    tfm2._active_device = "cpu"
    preds = tfm2.predict(minimal_panel, cutoff=date(2017, 2, 15), horizon=28)
    validate_forecast_frame(preds)


def test_multiseries_batch_with_missing_future_rows() -> None:
    panel = _make_panel(n_days=80)
    cutoff = date(2017, 2, 15)
    # Drop all future rows for 2__BEVERAGES
    partial = panel[
        ~((panel["series_id"] == "2__BEVERAGES") & (pd.to_datetime(panel["date"]).dt.date > cutoff))
    ].copy()
    inf_panel = mask_panel_for_inference(partial, cutoff=cutoff, horizon=28)

    tfm = build_forecaster("timesfm_cov", batch_size=2)
    tfm._model = _MockTimesFMModel()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 2 * 28


def test_multibatch_covariate_lengths() -> None:
    panel = _make_panel(n_days=80)
    s3 = panel[panel["series_id"] == "1__GROCERY I"].copy()
    s3["series_id"] = "3__DAIRY"
    s3["store_nbr"] = 3
    s3["family"] = "DAIRY"
    panel3 = pd.concat([panel, s3], ignore_index=True)

    cutoff = date(2017, 2, 15)
    inf_panel = mask_panel_for_inference(panel3, cutoff=cutoff, horizon=28)

    tfm = build_forecaster("timesfm_cov", batch_size=2)
    tfm._model = _MockTimesFMModel()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 3 * 28


def test_64_series_category_and_timestamp_dtypes() -> None:
    start = pd.Timestamp("2017-01-01")
    rows = []
    for s_idx in range(64):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(60):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + pd.Timedelta(days=d_idx),
                    "store_nbr": s_idx + 1,
                    "family": "GROCERY I",
                    "sales": 100.0,
                    "onpromotion": int(d_idx % 4 == 0),
                }
            )
    panel = pd.DataFrame(rows)
    panel["series_id"] = panel["series_id"].astype("category")
    panel["date"] = pd.to_datetime(panel["date"])

    cutoff = date(2017, 2, 1)
    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=28)

    class _InPlacePadMock(_MockTimesFMModel):
        def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            while len(inputs) < 64:
                inputs.append(inputs[-1])
            return super().forecast(horizon, inputs)

    tfm = build_forecaster("timesfm_cov", batch_size=64)
    tfm._model = _InPlacePadMock()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 64 * 28


def test_65_series_remainder_batch_with_batch_size_64() -> None:
    start = pd.Timestamp("2017-01-01")
    rows = []
    for s_idx in range(65):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(60):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + pd.Timedelta(days=d_idx),
                    "store_nbr": s_idx + 1,
                    "family": "GROCERY I",
                    "sales": 100.0,
                    "onpromotion": int(d_idx % 4 == 0),
                }
            )
    panel = pd.DataFrame(rows)
    cutoff = date(2017, 2, 1)
    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=28)

    class _InPlacePadMock(_MockTimesFMModel):
        def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            while len(inputs) < 64:
                inputs.append(inputs[-1])
            return super().forecast(horizon, inputs)

    tfm = build_forecaster("timesfm_cov", batch_size=64)
    tfm._model = _InPlacePadMock()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 65 * 28
    assert (preds["q10"] <= preds["q50"]).all()
    assert (preds["q50"] <= preds["q90"]).all()


def test_timesfm_covariates_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, src.forecasting.timesfm_forecaster, scripts.track_a.run_timesfm_covariates_probe; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_compile_passes_return_backcast_when_use_covariates() -> None:
    captured: list[object] = []

    class _FakeModel:
        def to(self, device: str) -> None:
            pass

        def compile(self, cfg: object) -> None:
            captured.append(cfg)

    tfm_cov = TimesFMForecaster(use_covariates=True)
    tfm_cov._compile_model(_FakeModel(), "cpu")
    assert getattr(captured[-1], "return_backcast") is True

    tfm_raw = TimesFMForecaster(use_covariates=False)
    tfm_raw._compile_model(_FakeModel(), "cpu")
    assert getattr(captured[-1], "return_backcast") is False


def test_timesfm_covariates_backcast_508_shape_slicing() -> None:
    class _Backcast508Mock(_MockTimesFMModel):
        def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            b = len(inputs)
            pts = np.full((b, 480 + horizon), 100.0, dtype=np.float32)
            q_all = np.zeros((b, 480 + horizon, 10), dtype=np.float32)
            q_all[..., 1] = 85.0
            q_all[..., 5] = 100.0
            q_all[..., 9] = 115.0
            return pts, q_all

    panel = _make_panel(n_days=80)
    cutoff = date(2017, 2, 15)
    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=28)

    tfm = build_forecaster("timesfm_cov")
    tfm._model = _Backcast508Mock()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 2 * 28


def test_multibatch_covariate_lengths() -> None:
    panel = _make_panel(n_days=80)
    s3 = panel[panel["series_id"] == "1__GROCERY I"].copy()
    s3["series_id"] = "3__DAIRY"
    s3["store_nbr"] = 3
    s3["family"] = "DAIRY"
    panel3 = pd.concat([panel, s3], ignore_index=True)

    cutoff = date(2017, 2, 15)
    inf_panel = mask_panel_for_inference(panel3, cutoff=cutoff, horizon=28)

    tfm = build_forecaster("timesfm_cov", batch_size=2)
    tfm._model = _MockTimesFMModel()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 3 * 28


def test_64_series_category_and_timestamp_dtypes() -> None:
    start = pd.Timestamp("2017-01-01")
    rows = []
    for s_idx in range(64):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(60):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + pd.Timedelta(days=d_idx),
                    "store_nbr": s_idx + 1,
                    "family": "GROCERY I",
                    "sales": 100.0,
                    "onpromotion": int(d_idx % 4 == 0),
                }
            )
    panel = pd.DataFrame(rows)
    panel["series_id"] = panel["series_id"].astype("category")
    panel["date"] = pd.to_datetime(panel["date"])

    cutoff = date(2017, 2, 1)
    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=28)

    class _InPlacePadMock(_MockTimesFMModel):
        def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            while len(inputs) < 64:
                inputs.append(inputs[-1])
            return super().forecast(horizon, inputs)

    tfm = build_forecaster("timesfm_cov", batch_size=64)
    tfm._model = _InPlacePadMock()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 64 * 28


def test_65_series_remainder_batch_with_batch_size_64() -> None:
    start = pd.Timestamp("2017-01-01")
    rows = []
    for s_idx in range(65):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(60):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + pd.Timedelta(days=d_idx),
                    "store_nbr": s_idx + 1,
                    "family": "GROCERY I",
                    "sales": 100.0,
                    "onpromotion": int(d_idx % 4 == 0),
                }
            )
    panel = pd.DataFrame(rows)
    cutoff = date(2017, 2, 1)
    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=28)

    class _InPlacePadMock(_MockTimesFMModel):
        def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            while len(inputs) < 64:
                inputs.append(inputs[-1])
            return super().forecast(horizon, inputs)

    tfm = build_forecaster("timesfm_cov", batch_size=64)
    tfm._model = _InPlacePadMock()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 65 * 28


def test_build_covariates_exact_length_and_no_empty_dicts() -> None:
    panel = _make_panel(n_days=80)
    cutoff_ts = pd.Timestamp(date(2017, 2, 15))
    tfm = TimesFMForecaster(use_covariates=True)
    dyn, stat = tfm._build_covariates_for_batch(
        panel, ["1__GROCERY I", "2__BEVERAGES"], cutoff_ts, horizon=28, ctx_lengths=[46, 46]
    )
    assert "onpromotion" in dyn
    assert all(len(seq) == 46 + 28 for seq in dyn["onpromotion"])
    assert "store_nbr" in stat and "family" in stat

    # When no covariate columns match, predict() skips forecast_with_covariates
    minimal_panel = panel[["series_id", "date", "sales"]].copy()
    tfm2 = TimesFMForecaster(use_covariates=True)
    tfm2._model = _MockTimesFMModel()
    tfm2._active_device = "cpu"
    preds = tfm2.predict(minimal_panel, cutoff=date(2017, 2, 15), horizon=28)
    validate_forecast_frame(preds)


def test_multiseries_batch_with_missing_future_rows() -> None:
    panel = _make_panel(n_days=80)
    cutoff = date(2017, 2, 15)
    # Drop all future rows for 2__BEVERAGES
    partial = panel[
        ~((panel["series_id"] == "2__BEVERAGES") & (pd.to_datetime(panel["date"]).dt.date > cutoff))
    ].copy()
    inf_panel = mask_panel_for_inference(partial, cutoff=cutoff, horizon=28)

    tfm = build_forecaster("timesfm_cov", batch_size=2)
    tfm._model = _MockTimesFMModel()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 2 * 28


def test_multibatch_covariate_lengths() -> None:
    panel = _make_panel(n_days=80)
    s3 = panel[panel["series_id"] == "1__GROCERY I"].copy()
    s3["series_id"] = "3__DAIRY"
    s3["store_nbr"] = 3
    s3["family"] = "DAIRY"
    panel3 = pd.concat([panel, s3], ignore_index=True)

    cutoff = date(2017, 2, 15)
    inf_panel = mask_panel_for_inference(panel3, cutoff=cutoff, horizon=28)

    tfm = build_forecaster("timesfm_cov", batch_size=2)
    tfm._model = _MockTimesFMModel()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 3 * 28


def test_64_series_category_and_timestamp_dtypes() -> None:
    start = pd.Timestamp("2017-01-01")
    rows = []
    for s_idx in range(64):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(60):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + pd.Timedelta(days=d_idx),
                    "store_nbr": s_idx + 1,
                    "family": "GROCERY I",
                    "sales": 100.0,
                    "onpromotion": int(d_idx % 4 == 0),
                }
            )
    panel = pd.DataFrame(rows)
    panel["series_id"] = panel["series_id"].astype("category")
    panel["date"] = pd.to_datetime(panel["date"])

    cutoff = date(2017, 2, 1)
    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=28)

    class _InPlacePadMock(_MockTimesFMModel):
        def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            while len(inputs) < 64:
                inputs.append(inputs[-1])
            return super().forecast(horizon, inputs)

    tfm = build_forecaster("timesfm_cov", batch_size=64)
    tfm._model = _InPlacePadMock()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 64 * 28


def test_65_series_remainder_batch_with_batch_size_64() -> None:
    start = pd.Timestamp("2017-01-01")
    rows = []
    for s_idx in range(65):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(60):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + pd.Timedelta(days=d_idx),
                    "store_nbr": s_idx + 1,
                    "family": "GROCERY I",
                    "sales": 100.0,
                    "onpromotion": int(d_idx % 4 == 0),
                }
            )
    panel = pd.DataFrame(rows)
    cutoff = date(2017, 2, 1)
    inf_panel = mask_panel_for_inference(panel, cutoff=cutoff, horizon=28)

    class _InPlacePadMock(_MockTimesFMModel):
        def forecast(self, horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            while len(inputs) < 64:
                inputs.append(inputs[-1])
            return super().forecast(horizon, inputs)

    tfm = build_forecaster("timesfm_cov", batch_size=64)
    tfm._model = _InPlacePadMock()
    tfm._active_device = "cpu"

    preds = tfm.predict(inf_panel, cutoff=cutoff, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 65 * 28
