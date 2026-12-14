"""D6 (Pipeline manifest) contract for f12://monitoring/pipeline/last_run.json."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from src.contracts import ContractError

SCHEMA_VERSION = 1


@dataclass
class PipelineStage:
    name: str
    status: str
    returncode: int
    duration_s: float
    retries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineManifest:
    run_id: str
    started_at: str
    finished_at: str
    ok: bool
    stages: list[PipelineStage] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "ok": self.ok,
            "stages": [s.to_dict() for s in self.stages],
        }


def validate_pipeline_manifest(data: PipelineManifest | dict[str, Any]) -> None:
    """Validate a D6 pipeline manifest payload."""
    payload = data.to_dict() if isinstance(data, PipelineManifest) else data
    if not isinstance(payload, dict):
        raise ContractError("Pipeline manifest must be a dict.")
    for key in ("schema_version", "run_id", "started_at", "finished_at", "ok", "stages"):
        if key not in payload:
            raise ContractError(f"Pipeline manifest missing required field: '{key}'")
    if not isinstance(payload["ok"], bool):
        raise ContractError("Pipeline manifest 'ok' must be bool.")
    if not isinstance(payload["stages"], list):
        raise ContractError("Pipeline manifest 'stages' must be a list.")
    for idx, st in enumerate(payload["stages"]):
        if not isinstance(st, dict):
            raise ContractError(f"Pipeline stage {idx} must be a dict.")
        for sk in ("name", "status", "returncode", "duration_s", "retries"):
            if sk not in st:
                raise ContractError(f"Pipeline stage {idx} missing field: '{sk}'")


def pipeline_manifest_uri(dataset: str = "favorita") -> str:
    """Return dataset-scoped pipeline manifest URI (with legacy Favorita path)."""
    if dataset == "favorita":
        return "f12://monitoring/pipeline/last_run.json"
    return f"f12://monitoring/pipeline/{dataset}/last_run.json"
