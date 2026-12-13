"""Offline-safe unit tests for Walmart intake, profiler, and eval config (B6.4)."""

from __future__ import annotations

from pathlib import Path

import yaml

from scripts.track_b.fetch_walmart import profile_walmart, verify_walmart_raw
from src.contracts.dataset import get_spec


def test_walmart_verify_and_profile_synthetic(tmp_path: Path) -> None:
    raw = tmp_path / "walmart"
    raw.mkdir()
    (raw / "stores.csv").write_text("Store,Type,Size\n1,A,150000\n", encoding="utf-8")
    (raw / "features.csv").write_text(
        "Store,Date,Temperature,Fuel_Price,MarkDown1,MarkDown2,MarkDown3,MarkDown4,MarkDown5,CPI,Unemployment,IsHoliday\n"
        "1,2012-07-20,70.0,3.5,100.0,,,,,211.0,7.5,False\n"
        "1,2012-07-27,72.0,3.6,120.0,,,,,211.1,7.5,True\n",
        encoding="utf-8",
    )
    (raw / "train.csv").write_text(
        "Store,Dept,Date,Weekly_Sales,IsHoliday\n"
        "1,1,2012-07-20,10000.0,False\n"
        "1,1,2012-07-27,-50.0,True\n",
        encoding="utf-8",
    )
    (raw / "test.csv").write_text("Store,Dept,Date,IsHoliday\n1,1,2012-11-02,False\n", encoding="utf-8")

    summary = verify_walmart_raw(raw)
    assert set(summary.keys()) == {"train.csv", "features.csv", "stores.csv", "test.csv"}
    md = profile_walmart(raw)
    assert "Walmart Store Sales Profiling Report" in md
    assert "Negative `Weekly_Sales` rows" in md


def test_walmart_eval_yaml_matches_spec() -> None:
    cfg = yaml.safe_load(Path("configs/eval/walmart.yaml").read_text(encoding="utf-8"))
    spec = get_spec("walmart")
    assert cfg["dataset_id"] == spec.dataset_id
    assert cfg["freq"] == spec.freq
    assert cfg["horizon"] == spec.horizon
    assert cfg["season_length"] == spec.season_length
    assert cfg["holdout_cutoff"] == spec.holdout_cutoff.isoformat()
