"""Tests for dataset registry and Walmart weekly panel builder (B6.5)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common import storage
from src.contracts.dataset import get_spec
from src.contracts.panel import validate_panel
from src.data.datasets import get_dataset_builder, list_dataset_builders


def test_dataset_registry_and_walmart_panel_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert set(list_dataset_builders()) == {"favorita", "walmart"}
    assert "build" in get_dataset_builder("favorita")

    raw = tmp_path / "raw_walmart"
    raw.mkdir()
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setenv("F12_DATA_ROOT", str(store))
    monkeypatch.delenv("F12_OFFLINE", raising=False)

    (raw / "stores.csv").write_text("Store,Type,Size\n1,A,150000\n", encoding="utf-8")
    (raw / "features.csv").write_text(
        "Store,Date,Temperature,Fuel_Price,MarkDown1,MarkDown2,MarkDown3,MarkDown4,MarkDown5,CPI,Unemployment,IsHoliday\n"
        "1,2012-07-20,70.0,3.5,,,,,,211.0,7.5,False\n"
        "1,2012-07-27,72.0,3.6,120.0,,,,,211.1,7.5,True\n",
        encoding="utf-8",
    )
    (raw / "train.csv").write_text(
        "Store,Dept,Date,Weekly_Sales,IsHoliday\n"
        "1,1,2012-07-20,10000.0,False\n"
        "1,1,2012-07-27,-50.0,True\n",
        encoding="utf-8",
    )

    wb = get_dataset_builder("walmart")
    p1, m1 = wb["build"](raw, panel_version="v1")
    validate_panel(p1, meta=m1, spec=get_spec("walmart"))
    assert m1["negative_rows_clipped"] == 1
    assert m1["exog_as_known_future"] is False
    assert m1["freq"] == "W-FRI"
    assert m1["horizon"] == 13
    p_uri, _ = wb["publish"](p1, m1, panel_version="v1")
    assert p_uri == "f12://processed/panel/walmart/v1/panel.parquet"
    assert storage.exists(p_uri)

    p2, m2 = wb["build"](raw, panel_version="v1")
    wb["publish"](p2, m2, panel_version="v1")
    assert m1["sha256"] == m2["sha256"]
