"""Tests for Chronos fine-tuning on MPS/CPU (A2.2)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.contracts.forecasting import Forecaster, validate_forecast_frame
from src.forecasting import build_forecaster
from src.forecasting.base import MANIFEST_FILENAME
from src.training.chronos_finetune import (
    ChronosFineTunedForecaster,
    finetune_chronos,
    load_chronos_ft_config,
    sample_training_windows,
)


def _make_panel(n_series: int = 2, n_days: int = 90) -> pd.DataFrame:
    start = date(2017, 1, 1)
    rng = np.random.default_rng(12)
    rows = []
    for s_idx in range(n_series):
        sid = f"{s_idx + 1}__GROCERY I"
        for d_idx in range(n_days):
            rows.append(
                {
                    "series_id": sid,
                    "date": start + timedelta(days=d_idx),
                    "sales": float(50.0 + 10.0 * np.sin(d_idx / 7.0) + rng.normal(0, 1.0)),
                }
            )
    return pd.DataFrame(rows)


def test_config_and_window_sampling_no_leakage() -> None:
    cfg = load_chronos_ft_config()
    assert cfg["model_id"] == "amazon/chronos-t5-small"
    assert cfg["prediction_length"] == 28
    assert cfg["context_length"] == 512

    panel = _make_panel(n_series=2, n_days=90)
    train_end = date(2017, 3, 1)
    w_base = sample_training_windows(
        panel, train_end=train_end, context_length=32, prediction_length=28, max_windows=16, seed=7
    )

    perturbed = panel.copy()
    perturbed.loc[pd.to_datetime(perturbed["date"]) > pd.Timestamp(train_end), "sales"] = 999999.0
    w_pert = sample_training_windows(
        perturbed, train_end=train_end, context_length=32, prediction_length=28, max_windows=16, seed=7
    )
    for (c1, t1), (c2, t2) in zip(w_base, w_pert):
        np.testing.assert_array_equal(c1, c2)
        np.testing.assert_array_equal(t1, t2)


def test_factory_builds_chronos_ft() -> None:
    model = build_forecaster("chronos_ft")
    assert isinstance(model, ChronosFineTunedForecaster)
    assert isinstance(model, Forecaster)
    assert model.name == "chronos_ft"


@pytest.mark.ml
def test_finetune_chronos_smoke_checkpoint_resume_and_predict(tmp_path: Path) -> None:
    from transformers import T5Config, T5ForConditionalGeneration

    # Build a tiny local Chronos-T5 model so the smoke test runs offline in <2s
    tiny_model_dir = tmp_path / "tiny_chronos_t5"
    t5_cfg = T5Config(
        vocab_size=4096,
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_layers=1,
        num_heads=2,
        decoder_start_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
        chronos_config={
            "tokenizer_class": "MeanScaleUniformBins",
            "tokenizer_kwargs": {"low_limit": -15.0, "high_limit": 15.0},
            "context_length": 32,
            "prediction_length": 28,
            "n_tokens": 4096,
            "n_special_tokens": 2,
            "pad_token_id": 0,
            "eos_token_id": 1,
            "use_eos_token": True,
            "model_type": "seq2seq",
            "num_samples": 5,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 1.0,
        },
    )
    T5ForConditionalGeneration(t5_cfg).save_pretrained(tiny_model_dir)

    panel = _make_panel(n_series=2, n_days=90)
    train_end = date(2017, 3, 1)
    out_dir = tmp_path / "chronos_ft_out"

    small_cfg = {
        "model_id": str(tiny_model_dir),
        "context_length": 32,
        "prediction_length": 28,
        "batch_size": 2,
        "grad_accum_steps": 1,
        "max_steps": 2,
        "checkpoint_every": 1,
    }
    manifest1 = finetune_chronos(panel, train_end=train_end, output_uri=str(out_dir), config=small_cfg)
    assert (out_dir / "checkpoint-1").is_dir()
    assert (out_dir / "checkpoint-2").is_dir()
    assert (out_dir / MANIFEST_FILENAME).exists()
    assert manifest1["steps"] == 2

    # Resume for 1 more step
    resumed_dir = tmp_path / "chronos_ft_resumed"
    manifest2 = finetune_chronos(
        panel,
        train_end=train_end,
        output_uri=str(resumed_dir),
        config={**small_cfg, "max_steps": 1},
        resume_from=str(out_dir / "checkpoint-2"),
    )
    assert manifest2["steps"] == 3
    loaded_manifest = json.loads((resumed_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert loaded_manifest["steps"] == 3

    forecaster = ChronosFineTunedForecaster(checkpoint_uri=str(resumed_dir), context_length=32, num_samples=5)
    preds = forecaster.predict(panel, cutoff=train_end, horizon=28)
    validate_forecast_frame(preds)
    assert len(preds) == 2 * 28
