"""Thin wrapper over src.data.panel_builder for Favorita (B6.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.panel_builder import build_c1_panel, publish_panel


def build_panel(
    raw_dir: Path,
    *,
    chunksize: int = 2_000_000,
    panel_version: str = "v1",
    with_signals: bool = True,
    weather_fc_seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    return build_c1_panel(
        raw_dir,
        chunksize=chunksize,
        panel_version=panel_version,
        with_signals=with_signals,
        weather_fc_seed=weather_fc_seed,
    )


__all__ = ["build_panel", "publish_panel"]
