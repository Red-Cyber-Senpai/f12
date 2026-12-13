"""Tests for Favorita panel v3 builder and D3 namespaced publishing (B6.2)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.common import storage
from src.contracts.dataset import get_spec
from src.contracts.panel import validate_panel
from src.data.panel_builder import build_c1_panel, publish_panel


def test_build_and_publish_panel_v3_preserves_v1_v2(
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
        "1,2016-12-24,1,100,20.0,False\n"
        "2,2016-12-26,1,100,15.0,True\n",
        encoding="utf-8",
    )

    storage.write_json({"panel_version": "v1"}, "f12://processed/panel/v1/panel_meta.json")
    storage.write_json({"panel_version": "v2"}, "f12://processed/panel/v2/panel_meta.json")

    p1, m1 = build_c1_panel(raw_dir, panel_version="v3")
    validate_panel(p1, meta=m1, spec=get_spec("favorita"))
    for col in ("is_closed_future", "days_to_holiday", "days_since_holiday", "holiday_window", "is_dec24", "is_dec31"):
        assert col in p1.columns

    p_uri, m_uri = publish_panel(p1, m1, panel_version="v3")
    assert p_uri == "f12://processed/panel/favorita/v3/panel.parquet"
    assert storage.exists(p_uri)
    assert storage.exists(m_uri)

    p2, m2 = build_c1_panel(raw_dir, panel_version="v3")
    publish_panel(p2, m2, panel_version="v3")
    assert m1["sha256"] == m2["sha256"]
    assert storage.read_json("f12://processed/panel/v1/panel_meta.json")["panel_version"] == "v1"
    assert storage.read_json("f12://processed/panel/v2/panel_meta.json")["panel_version"] == "v2"
