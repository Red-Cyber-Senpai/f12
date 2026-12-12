"""Convert legacy model_registry.json into C4 Registry format (A0.5)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.contracts.registry import (
    ModelRecord,
    Registry,
    SCHEMA_VERSION,
    validate_registry,
)
from src.registry.registry import _atomic_write_registry

LEGACY_METRIC_KEYS: tuple[str, ...] = (
    "wape",
    "mae",
    "pinball_loss",
    "coverage_80",
    "wql",
    "mase",
)


def _rewrite_legacy_path(raw_path: str | None, version: str) -> str:
    if not raw_path:
        return f"f12://models/legacy/{version}/"
    if raw_path.startswith("f12://"):
        return raw_path
    rel = raw_path.lstrip("/")
    if rel.startswith("models/"):
        rel = rel[len("models/") :]
    return f"f12://models/legacy/{rel}"


def convert_legacy_dict(legacy_data: dict[str, Any] | list[dict[str, Any]]) -> Registry:
    """Convert legacy registry JSON (dict or list) into a C4 Registry with all entries retired."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if isinstance(legacy_data, list):
        items: list[tuple[str | None, dict[str, Any]]] = [(None, e) for e in legacy_data]
    else:
        raw_models = legacy_data.get("models", legacy_data.get("entries", []))
        if isinstance(raw_models, dict):
            items = [(str(k), v) for k, v in raw_models.items()]
        else:
            items = [(None, e) for e in raw_models]

    records: list[ModelRecord] = []
    for idx, (key_version, entry) in enumerate(items):
        version = str(
            key_version or entry.get("version") or entry.get("model_id") or f"legacy-{idx}"
        )
        model_type = str(
            entry.get("model_type")
            or entry.get("family")
            or entry.get("type")
            or "legacy"
        )
        raw_uri = entry.get("artifact_uri") or entry.get("path")
        artifact_uri = _rewrite_legacy_path(
            str(raw_uri) if raw_uri is not None else None, version
        )

        metrics = dict(entry.get("metrics", {}))
        for m_key in LEGACY_METRIC_KEYS:
            if m_key in entry and entry[m_key] is not None:
                metrics[m_key] = float(entry[m_key])

        records.append(
            ModelRecord(
                version=version,
                model_type=model_type,
                components=list(entry.get("components", [])),
                artifact_uri=artifact_uri,
                panel_version=str(entry.get("panel_version", "v0")),
                train_end=str(entry.get("train_end", "2017-06-20")),
                parent_version=entry.get("parent_version"),
                status="retired",
                metrics=metrics,
                created_at=str(entry.get("created_at", now_iso)),
                notes=str(entry.get("notes", "converted from legacy registry")),
            )
        )

    reg = Registry(schema_version=SCHEMA_VERSION, champion=None, models=records)
    validate_registry(reg)
    return reg


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert legacy model_registry.json to C4.")
    parser.add_argument("--input", required=True, help="Path to legacy model_registry.json")
    parser.add_argument("--output", required=True, help="Output path or f12:// URI")
    args = parser.parse_args()

    legacy_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    reg = convert_legacy_dict(legacy_data)
    _atomic_write_registry(reg, uri=args.output)


if __name__ == "__main__":
    main()
