"""Fast offline smoke tests for Chronos fine-tuning config, factory, and CLI (A6.3)."""

from __future__ import annotations

import subprocess
import sys

from src.contracts.forecasting import Forecaster
from src.forecasting.factory import build_forecaster
from src.training.chronos_finetune import ChronosFineTunedForecaster, load_chronos_ft_config


def test_chronos_ft_yaml_and_factory() -> None:
    cfg = load_chronos_ft_config()
    assert cfg["base_model"] == "amazon/chronos-bolt-small"
    assert cfg["fallback_model"] == "amazon/chronos-t5-small"
    assert cfg["train_end"] == "2016-08-15"
    assert cfg["context_length"] == 512
    assert cfg["prediction_length"] == 28
    assert cfg["dtype"] == "float32"

    model = build_forecaster("chronos_ft")
    assert isinstance(model, ChronosFineTunedForecaster)
    assert isinstance(model, Forecaster)
    assert model.name == "chronos_ft"


def test_chronos_ft_import_light_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, src.training.chronos_finetune, scripts.track_a.run_chronos_ft_eval; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_prepare_chronos_labels_pads_to_tokenizer_prediction_length() -> None:
    from types import SimpleNamespace
    import torch
    from src.training.chronos_finetune import _prepare_chronos_labels

    seen_shapes: list[tuple[int, ...]] = []

    class _MockTokenizer:
        config = SimpleNamespace(prediction_length=64)

        def label_input_transform(self, target: torch.Tensor, scale: torch.Tensor):
            seen_shapes.append(tuple(target.shape))
            assert target.shape[-1] == 64
            assert torch.isnan(target[:, 28:]).all()
            labels = torch.ones((target.shape[0], 64), dtype=torch.long)
            mask = ~torch.isnan(target)
            return labels, mask

    tgt = torch.ones((2, 28), dtype=torch.float32)
    labels = _prepare_chronos_labels(_MockTokenizer(), tgt, scale=torch.ones(2))
    assert seen_shapes == [(2, 64)]
    assert (labels[:, :28] == 1).all()
    assert (labels[:, 28:] == -100).all()
