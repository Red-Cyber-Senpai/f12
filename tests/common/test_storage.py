"""Tests for src.common.storage (B0.3)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.common import storage


def test_data_root_requires_env_or_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.delenv("F12_OFFLINE", raising=False)
    with pytest.raises(RuntimeError, match="F12_DATA_ROOT"):
        storage.data_root()


def test_offline_maps_to_tests_fixtures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("F12_DATA_ROOT", raising=False)
    monkeypatch.setenv("F12_OFFLINE", "1")
    root = storage.data_root()
    assert root.name == "fixtures"
    assert root.parent.name == "tests"
    resolved = storage.resolve("f12://processed/panel/v1/panel.parquet")
    assert resolved == root / "processed" / "panel" / "v1" / "panel.parquet"


def test_publish_exists_resolve_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    store.mkdir()
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("F12_DATA_ROOT", str(store))
    monkeypatch.setenv("F12_LOCAL_CACHE", str(cache_dir))
    monkeypatch.delenv("F12_OFFLINE", raising=False)

    local_src = tmp_path / "hello.txt"
    local_src.write_text("hello f12", encoding="utf-8")

    uri = "f12://processed/test/hello.txt"
    assert not storage.exists(uri)

    returned_uri = storage.publish(local_src, uri)
    assert returned_uri == uri
    assert storage.exists(uri)

    cached_path = storage.resolve(uri, cache=True)
    assert cached_path.exists()
    assert cached_path.read_text(encoding="utf-8") == "hello f12"
    assert cached_path != store / "processed" / "test" / "hello.txt"

    direct_path = storage.resolve(uri, cache=False)
    assert direct_path == store / "processed" / "test" / "hello.txt"


def test_write_and_read_json_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setenv("F12_DATA_ROOT", str(store))
    monkeypatch.setenv("F12_LOCAL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("F12_OFFLINE", raising=False)

    uri = "f12://registry/sample.json"
    payload = {"schema_version": 1, "items": ["a", "b"]}
    storage.write_json(payload, uri)

    assert storage.exists(uri)
    assert storage.read_json(uri) == payload
    # Ensure no leftover temp files in destination directory
    leftovers = [p for p in (store / "registry").iterdir() if p.name.startswith(".tmp_")]
    assert leftovers == []
