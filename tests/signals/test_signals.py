"""Offline tests for weather, search trends, and panel enrichment (B1.2, B1.3)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.common import storage
from src.contracts.panel import validate_panel
from src.data.panel_builder import build_c1_panel
from src.signals.trends import align_weekly_trends_to_daily, ingest_trends
from src.signals.weather import WEATHER_DAILY_URI, ingest_weather


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    def get(self, url: str, params: dict, timeout: int = 30) -> _FakeResponse:
        return _FakeResponse(
            {
                "daily": {
                    "time": ["2017-01-01", "2017-01-02", "2017-01-03"],
                    "temperature_2m_max": [21.0, 22.5, 20.0],
                    "precipitation_sum": [0.0, 3.2, 0.5],
                }
            }
        )


class _FakePytrends:
    def build_payload(self, kw_list: list[str], timeframe: str, geo: str) -> None:
        self._kw = kw_list[0]

    def interest_over_time(self) -> pd.DataFrame:
        idx = pd.to_datetime(["2017-01-01"])
        return pd.DataFrame({self._kw: [75.0]}, index=idx)


def test_align_weekly_trends_zero_future_leakage() -> None:
    weekly = pd.DataFrame(
        {
            "family": ["GROCERY I", "GROCERY I"],
            "date": [date(2017, 1, 1), date(2017, 1, 8)],
            "search_index": [50.0, 90.0],
        }
    )
    daily = align_weekly_trends_to_daily(
        weekly, start="2017-01-01", end="2017-01-16", release_lag_days=7
    )
    # 2017-01-01..2017-01-07 must NOT see the 2017-01-01 value (50.0) yet
    before_release = daily[daily["date"] < date(2017, 1, 8)]["search_index"]
    assert (before_release == 0.0).all()

    # On 2017-01-08, 50.0 becomes visible; 90.0 is NOT visible until 2017-01-15
    jan8 = daily[daily["date"] == date(2017, 1, 8)].iloc[0]["search_index"]
    jan14 = daily[daily["date"] == date(2017, 1, 14)].iloc[0]["search_index"]
    jan15 = daily[daily["date"] == date(2017, 1, 15)].iloc[0]["search_index"]
    assert float(jan8) == pytest.approx(50.0)
    assert float(jan14) == pytest.approx(50.0)
    assert float(jan15) == pytest.approx(90.0)


def test_ingest_weather_trends_and_panel_enrichment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    monkeypatch.setenv("F12_DATA_ROOT", str(store_dir))
    monkeypatch.delenv("F12_OFFLINE", raising=False)

    (raw_dir / "stores.csv").write_text(
        "store_nbr,city,state,type,cluster\n1,Quito,Pichincha,A,1\n",
        encoding="utf-8",
    )
    (raw_dir / "items.csv").write_text(
        "item_nbr,family,class,perishable\n100,GROCERY I,1000,0\n",
        encoding="utf-8",
    )
    (raw_dir / "train.csv").write_text(
        "id,date,store_nbr,item_nbr,unit_sales,onpromotion\n"
        "1,2017-01-01,1,100,10.0,False\n"
        "2,2017-01-02,1,100,12.0,True\n"
        "3,2017-01-03,1,100,8.0,False\n",
        encoding="utf-8",
    )

    w_uri = ingest_weather(
        raw_dir / "stores.csv",
        start="2017-01-01",
        end="2017-01-03",
        throttle_s=0.0,
        session=_FakeSession(),
    )
    assert w_uri == WEATHER_DAILY_URI
    assert storage.exists(w_uri)

    t_uri = ingest_trends(
        families=["GROCERY I"],
        start="2017-01-01",
        end="2017-01-03",
        pytrends_client=_FakePytrends(),
    )
    assert storage.exists(t_uri)

    panel, meta = build_c1_panel(raw_dir, with_signals=True)
    validate_panel(panel, meta=meta)
    assert len(panel) == 3
    assert panel["temp_max_c"].notna().all()
    assert panel["precip_mm"].notna().all()
    assert panel["search_index"].notna().all()
    assert meta["signals"]["weather"]["coverage_pct"] == 100.0
    assert meta["signals"]["search_trends"]["coverage_pct"] == 100.0


@pytest.mark.parametrize(
    "module_name",
    ["scripts.track_b.ingest_weather", "scripts.track_b.ingest_trends"],
)
def test_signal_cli_help_no_torch(module_name: str) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys, {module_name} as m; "
                "assert 'torch' not in sys.modules; "
                "sys.argv = ['cli.py', '--help']; "
                "m.main()"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
