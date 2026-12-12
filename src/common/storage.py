"""Central storage helper for F12 (f12:// URI resolution, caching, and atomic writes)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

F12_SCHEME = "f12://"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _is_offline() -> bool:
    return os.environ.get("F12_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


def data_root() -> Path:
    """Return the root directory for F12 storage.

    When F12_OFFLINE=1, maps to tests/fixtures/. Otherwise reads $F12_DATA_ROOT
    and raises RuntimeError if unset or unmounted.
    """
    if _is_offline():
        return _REPO_ROOT / "tests" / "fixtures"

    raw = os.environ.get("F12_DATA_ROOT", "").strip()
    if not raw:
        raise RuntimeError(
            "F12_DATA_ROOT is not set. Mount the shared storage and export "
            "F12_DATA_ROOT (e.g. /Volumes/project/SelfDemand/f12_store), or set "
            "F12_OFFLINE=1 to use tests/fixtures/."
        )
    root = Path(raw)
    if not root.exists():
        raise RuntimeError(
            f"F12_DATA_ROOT path '{root}' does not exist or is not mounted. "
            "Check your Tailscale/SMB mount or set F12_OFFLINE=1."
        )
    return root


def _target_path(uri: str | Path) -> tuple[bool, Path]:
    uri_str = str(uri)
    if uri_str.startswith(F12_SCHEME):
        rel = uri_str[len(F12_SCHEME) :].lstrip("/")
        if not rel:
            raise ValueError(f"Invalid empty f12:// URI: '{uri_str}'")
        return True, Path(rel)
    return False, Path(uri_str)


def _cache_dir() -> Path:
    return Path(os.environ.get("F12_LOCAL_CACHE", str(Path.home() / ".cache" / "f12")))


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def resolve(uri: str | Path, *, cache: bool = True) -> Path:
    """Resolve an f12:// URI (or local path) to a local Path.

    When cache=True and not offline, copies remote files into F12_LOCAL_CACHE
    keyed by (mtime_ns, size) to avoid slow repeated reads over SMB.
    """
    is_f12, rel_or_path = _target_path(uri)
    if not is_f12:
        return rel_or_path

    src = data_root() / rel_or_path
    if not cache or _is_offline() or not src.exists() or src.is_dir():
        return src

    src_stat = src.stat()
    fingerprint = f"{src_stat.st_mtime_ns}:{src_stat.st_size}"
    cached = _cache_dir() / rel_or_path
    meta_path = cached.with_name(cached.name + ".f12meta")

    if cached.exists() and meta_path.exists():
        try:
            if meta_path.read_text(encoding="utf-8").strip() == fingerprint:
                return cached
        except OSError:
            pass

    _atomic_copy(src, cached)
    meta_path.write_text(fingerprint, encoding="utf-8")
    return cached


resolve_uri = resolve


def publish(local_path: Path | str, uri: str | bytes) -> str:
    """Atomically copy a local file (or write raw bytes) to the target f12:// URI."""
    if isinstance(uri, (bytes, bytearray)):
        target_uri = str(local_path)
        is_f12, rel_or_path = _target_path(target_uri)
        dst = (data_root() / rel_or_path) if is_f12 else rel_or_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(dst.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(uri)
            os.replace(tmp_path, dst)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return target_uri

    src = Path(local_path)
    if not src.exists():
        raise FileNotFoundError(f"Source file does not exist: '{src}'")

    is_f12, rel_or_path = _target_path(uri)
    dst = (data_root() / rel_or_path) if is_f12 else rel_or_path
    _atomic_copy(src, dst)
    return str(uri)


def exists(uri: str | Path) -> bool:
    """Return True if the target of uri exists."""
    is_f12, rel_or_path = _target_path(uri)
    target = (data_root() / rel_or_path) if is_f12 else rel_or_path
    return target.exists()


def read_json(uri: str | Path) -> Any:
    """Resolve uri and parse its contents as JSON."""
    path = resolve(uri)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(obj: Any, uri: str) -> str:
    """Serialize obj as JSON and atomically write it to uri."""
    is_f12, rel_or_path = _target_path(uri)
    dst = (data_root() / rel_or_path) if is_f12 else rel_or_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return str(uri)
