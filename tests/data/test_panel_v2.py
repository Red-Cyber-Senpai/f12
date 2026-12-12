"""Tests for panel v2 builder and metadata (B4.3)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.common import storage
from src.contracts.panel import validate_panel
from src.data.panel_builder import build_c1_panel, publish_panel


def test_build_and_publish_panel_v2_deterministic_and_preserves_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    monkeypatch.setenv("F12_DATA_ROOT", str(store_dir))
    monkeypatch.delenv("F12_OFFLINE", raising=False)

    (raw_dir / "stores.csv").write_text(
        "store_nbr,city,state,type,cluster\n1,Quito,Pichincha,A,1\n", encoding="utf-8"
    )
    (raw_dir / "items.csv").write_text(
        "item_nbr,family,class,perishable\n100,GROCERY I,1000,0\n", encoding="utf-8"
    )
    (raw_dir / "train.csv").write_text(
        "id,date,store_nbr,item_nbr,unit_sales,onpromotion\n"
        "1,2017-01-01,1,100,10.0,False\n"
        "2,2017-01-02,1,100,12.0,True\n",
        encoding="utf-8",
    )

    # Seed v1 sentinel to verify v2 does not touch v1
    storage.write_json({"panel_version": "v1"}, "f12://processed/panel/v1/panel_meta.json")

    p1, m1 = build_c1_panel(raw_dir, panel_version="v2", weather_fc_seed=42)
    validate_panel(p1, meta=m1)
    assert "temp_max_c_fc" in p1.columns
    assert "precip_mm_fc" in p1.columns
    assert "search_trends_missing" in p1.columns
    assert m1["weather_fc_method"] == "seeded_noise_proxy"
    assert m1["weather_fc_seed"] == 42
    publish_panel(p1, m1, panel_version="v2")

    p2, m2 = build_c1_panel(raw_dir, panel_version="v2", weather_fc_seed=42)
    publish_panel(p2, m2, panel_version="v2")
    assert m1["sha256"] == m2["sha256"]
    assert storage.read_json("f12://processed/panel/v1/panel_meta.json")["panel_version"] == "v1"
