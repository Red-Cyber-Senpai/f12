"""Tests for 33-family Spanish search trends clusters and caching (B4.2)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.common import storage
from src.signals.trends import ingest_trends_clusters, load_search_clusters


class _ClusterFakePytrends:
    def __init__(self, fail_keyword: str | None = None) -> None:
        self.calls = 0
        self._kws: list[str] = []
        self._fail_keyword = fail_keyword

    def build_payload(self, kw_list: list[str], timeframe: str, geo: str) -> None:
        assert len(kw_list) <= 5
        self.calls += 1
        self._kws = kw_list

    def interest_over_time(self) -> pd.DataFrame:
        if self._fail_keyword and self._fail_keyword in self._kws:
            return pd.DataFrame()
        idx = pd.to_datetime(["2017-01-01"])
        return pd.DataFrame({k: [60.0] for k in self._kws}, index=idx)


def test_search_keywords_yaml_covers_33_families() -> None:
    clusters = load_search_clusters()
    families = [fam for spec in clusters.values() for fam in spec["families"]]
    assert len(families) == 33
    assert len(set(families)) == 33


def test_ingest_trends_clusters_caching_and_missing_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("F12_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("F12_OFFLINE", raising=False)

    client = _ClusterFakePytrends(fail_keyword="frutas")
    uri, meta = ingest_trends_clusters(
        start="2017-01-01",
        end="2017-01-14",
        pytrends_client=client,
    )
    assert storage.exists(uri)
    assert meta["families_total"] == 33
    assert meta["families_covered"] == 32  # 33 - 1 (PRODUCE)

    df = pd.read_parquet(storage.resolve(uri))
    produce = df[df["family"] == "PRODUCE"]
    assert (produce["search_trends_missing"] == 1).all()
    assert produce["search_index"].isna().all()

    # Rerun with a client that would fail everything: cached clusters must not call pytrends
    calls_before = client.calls
    uri2, _ = ingest_trends_clusters(
        start="2017-01-01",
        end="2017-01-14",
        pytrends_client=client,
    )
    assert uri2 == uri
    assert client.calls == calls_before + 1  # only uncached PRODUCE retried
