"""C4 Model Registry library with atomic writes."""

from __future__ import annotations

import errno
import json
import os
import tempfile
import time
from pathlib import Path

from src.contracts.registry import (
    ContractError,
    ModelRecord,
    Registry,
    SCHEMA_VERSION,
    validate_model_record,
    validate_registry,
)

REGISTRY_URI = "f12://registry/model_registry.json"


def _resolve_registry_path(uri: str = REGISTRY_URI) -> Path:
    if uri.startswith("f12://"):
        rel = uri[len("f12://") :].lstrip("/")
        try:
            from src.common import storage  # type: ignore[import-not-found]

            if hasattr(storage, "resolve"):
                return Path(storage.resolve(uri))
            if hasattr(storage, "resolve_uri"):
                return Path(storage.resolve_uri(uri))
        except ImportError:
            pass

        data_root = os.environ.get("F12_DATA_ROOT")
        if data_root:
            return Path(data_root) / rel
        raise RuntimeError(
            f"Cannot resolve '{uri}': src.common.storage is not available and "
            "F12_DATA_ROOT is not set."
        )
    return Path(uri)


def _atomic_write_registry(registry: Registry, uri: str = REGISTRY_URI) -> None:
    validate_registry(registry)
    payload = json.dumps(registry.to_dict(), indent=2) + "\n"

    try:
        from src.common import storage  # type: ignore[import-not-found]

        if hasattr(storage, "publish"):
            storage.publish(uri, payload.encode("utf-8"))
            return
    except ImportError:
        pass

    dest = _resolve_registry_path(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_reg_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        for attempt in range(3):
            try:
                os.replace(tmp_path, dest)
                return
            except OSError as exc:
                if exc.errno in (errno.EBUSY, errno.EACCES) and attempt < 2:
                    time.sleep(0.2)
                    continue
                if exc.errno in (errno.EBUSY, errno.EACCES):
                    dest.write_text(payload, encoding="utf-8")
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                    return
                raise
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def load_registry(uri: str = REGISTRY_URI) -> Registry:
    """Load the C4 model registry, returning an empty Registry if not yet created."""
    path = _resolve_registry_path(uri)
    if not path.exists():
        return Registry(schema_version=SCHEMA_VERSION, champion=None, models=[])
    data = json.loads(path.read_text(encoding="utf-8"))
    return Registry.from_dict(data)


def get_model(version: str, uri: str = REGISTRY_URI) -> ModelRecord:
    """Return the ModelRecord for a given version, or raise KeyError."""
    reg = load_registry(uri)
    for model in reg.models:
        if model.version == version:
            return model
    raise KeyError(f"Model version '{version}' not found in registry.")


def get_champion(uri: str = REGISTRY_URI) -> ModelRecord:
    """Return the current champion ModelRecord, or raise RuntimeError."""
    reg = load_registry(uri)
    if reg.champion is None:
        raise RuntimeError("No champion model is currently set in the registry.")
    return get_model(reg.champion, uri=uri)


def register(record: ModelRecord, uri: str = REGISTRY_URI) -> None:
    """Register a new ModelRecord atomically."""
    validate_model_record(record)
    reg = load_registry(uri)
    if any(m.version == record.version for m in reg.models):
        raise ContractError(f"Model version '{record.version}' is already registered.")

    if record.status == "champion":
        for m in reg.models:
            if m.status == "champion":
                m.status = "retired"
        reg.champion = record.version

    reg.models.append(record)
    _atomic_write_registry(reg, uri=uri)


def promote(version: str, reason: str, uri: str = REGISTRY_URI) -> None:
    """Promote an existing model version to champion, retiring the previous champion."""
    reg = load_registry(uri)
    target: ModelRecord | None = None
    for m in reg.models:
        if m.version == version:
            target = m
            break
    if target is None:
        raise KeyError(f"Cannot promote unknown model version '{version}'.")

    for m in reg.models:
        if m.version != version and m.status == "champion":
            m.status = "retired"

    target.status = "champion"
    target.notes = f"{target.notes}; promoted: {reason}".strip("; ")
    reg.champion = version
    _atomic_write_registry(reg, uri=uri)


def rollback(to_version: str, reason: str, uri: str = REGISTRY_URI) -> None:
    """Roll back champion pointer to an existing model version."""
    reg = load_registry(uri)
    target: ModelRecord | None = None
    for m in reg.models:
        if m.version == to_version:
            target = m
            break
    if target is None:
        raise KeyError(f"Cannot rollback to unknown model version '{to_version}'.")

    for m in reg.models:
        if m.version != to_version and m.status == "champion":
            m.status = "retired"

    target.status = "champion"
    target.notes = f"{target.notes}; rollback: {reason}".strip("; ")
    reg.champion = to_version
    _atomic_write_registry(reg, uri=uri)


__all__ = [
    "REGISTRY_URI",
    "get_champion",
    "get_model",
    "load_registry",
    "promote",
    "register",
    "rollback",
]
