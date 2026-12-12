"""Tests for Favorita panel builder (B1.1)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.common import storage
from src.contracts.panel import validate_panel
from src.data.panel_builder import build_c1_panel, parse_onpromotion, publish_panel


def test_parse_onpromotion_handles_blank_and_strings() -> None:
    s = pd.Series([None, "", "True", "False", True, False], dtype="object")
    parsed = parse_onpromotion(s)
    assert list(parsed) == [0, 0, 1, 0, 1, 0]


def test_build_and_publish_c1_panel_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    monkeypatch.setenv("F12_DATA_ROOT", str(store_dir))
    monkeypatch.delenv("F12_OFFLINE", raising=False)

    # Item-level train.csv with blank onpromotion, "True"/"False", negative returns, 4 rows (chunksize=2)
    (raw_dir / "train.csv").write_text(
        "id,date,store_nbr,item_nbr,unit_sales,onpromotion\n"
        "1,2017-01-01,1,100,10.0,\n"
        "2,2017-01-01,1,101,-5.0,True\n"
        "3,2017-01-02,1,100,4.5,False\n"
        "4,2017-01-03,1,100,7.0,True\n",
        encoding="utf-8",
    )
    (raw_dir / "items.csv").write_text(
        "item_nbr,family,class,perishable\n"
        "100,GROCERY I,1000,0\n"
        "101,GROCERY I,1001,0\n",
        encoding="utf-8",
    )
    (raw_dir / "stores.csv").write_text(
        "store_nbr,city,state,type,cluster\n"
        "1,Quito,Pichincha,A,1\n",
        encoding="utf-8",
    )
    (raw_dir / "transactions.csv").write_text(
        "date,store_nbr,transactions\n"
        "2017-01-01,1,500\n"
        "2017-01-03,1,520\n",
        encoding="utf-8",
    )
    # Oil has day 1 = 50.0, day 2 = missing (must ffill 50.0, NOT bfill 60.0), day 3 = 60.0
    (raw_dir / "oil.csv").write_text(
        "date,dcoilwtico\n"
        "2017-01-01,50.0\n"
        "2017-01-03,60.0\n",
        encoding="utf-8",
    )
    (raw_dir / "holidays_events.csv").write_text(
        "date,type,locale,locale_name,description,transferred\n"
        "2017-01-01,Holiday,National,Ecuador,New Year,False\n",
        encoding="utf-8",
    )

    panel, meta = build_c1_panel(raw_dir, chunksize=2, panel_version="v1")
    validate_panel(panel, meta=meta)

    assert meta["n_series"] == 1
    assert meta["negative_rows_clipped"] == 1

    day1 = panel[panel["date"] == date(2017, 1, 1)].iloc[0]
    day2 = panel[panel["date"] == date(2017, 1, 2)].iloc[0]
    day3 = panel[panel["date"] == date(2017, 1, 3)].iloc[0]

    # Negative return (-5.0) clipped to 0.0; blank onpromotion -> 0, True -> 1
    assert float(day1["sales"]) == pytest.approx(10.0)
    assert int(day1["onpromotion"]) == 1
    assert int(day1["is_holiday_national"]) == 1

    # Oil forward-fill: day 2 must be 50.0 (zero future leakage from day 3's 60.0)
    assert float(day2["oil_price"]) == pytest.approx(50.0)
    assert float(day3["oil_price"]) == pytest.approx(60.0)

    panel_uri, meta_uri = publish_panel(panel, meta, panel_version="v1")
    assert storage.exists(panel_uri)
    assert storage.exists(meta_uri)
    saved_meta = storage.read_json(meta_uri)
    assert saved_meta["n_series"] == 1
    assert "sha256" in saved_meta


def test_build_panel_cli_help_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import scripts.track_b.build_panel as m; "
                "assert 'torch' not in sys.modules; "
                "sys.argv = ['build_panel.py', '--help']; "
                "m.main()"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Build and publish C1 Favorita panel" in proc.stdout
