"""C4 (Model registry) contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

try:
    from src.contracts import ContractError
except ImportError:
    class ContractError(ValueError):
        """Raised when a contract invariant is violated."""

SCHEMA_VERSION = 1

MODEL_STATUSES: tuple[str, ...] = ("champion", "challenger", "rejected", "retired")


@dataclass
class ModelRecord:
    """C4: Single model entry in the model registry."""

    version: str
    model_type: str
    artifact_uri: str
    panel_version: str
    train_end: str
    status: str
    created_at: str
    components: list[str] = field(default_factory=list)
    parent_version: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    config_hash: str | None = None
    dataset_id: str = "favorita"

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if self.config_hash is None:
            out.pop("config_hash", None)
        if self.dataset_id == "favorita":
            out.pop("dataset_id", None)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelRecord":
        try:
            record = cls(
                version=str(data["version"]),
                model_type=str(data["model_type"]),
                components=list(data.get("components", [])),
                artifact_uri=str(data["artifact_uri"]),
                panel_version=str(data["panel_version"]),
                train_end=str(data["train_end"]),
                parent_version=data.get("parent_version"),
                status=str(data["status"]),
                metrics=dict(data.get("metrics", {})),
                created_at=str(data["created_at"]),
                notes=str(data.get("notes", "")),
                config_hash=data.get("config_hash"),
                dataset_id=str(data.get("dataset_id", "favorita")),
            )
        except KeyError as exc:
            raise ContractError(f"Missing field in ModelRecord: {exc}") from exc
        validate_model_record(record)
        return record


@dataclass
class Registry:
    """C4: Model registry document."""

    champion: str | None
    models: list[ModelRecord] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "champion": self.champion,
            "models": [m.to_dict() for m in self.models],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Registry":
        schema_version = data.get("schema_version", SCHEMA_VERSION)
        if schema_version != SCHEMA_VERSION:
            raise ContractError(
                f"Unsupported Registry schema_version: {schema_version}"
            )
        try:
            models = [ModelRecord.from_dict(m) for m in data.get("models", [])]
            registry = cls(
                schema_version=schema_version,
                champion=data.get("champion"),
                models=models,
            )
        except KeyError as exc:
            raise ContractError(f"Missing field in Registry: {exc}") from exc
        validate_registry(registry)
        return registry


def validate_model_record(record: ModelRecord) -> None:
    """Validate a C4 ModelRecord."""
    if not record.version:
        raise ContractError("ModelRecord.version must be non-empty")
    if not record.model_type:
        raise ContractError("ModelRecord.model_type must be non-empty")
    if not record.artifact_uri:
        raise ContractError("ModelRecord.artifact_uri must be non-empty")
    if record.status not in MODEL_STATUSES:
        raise ContractError(
            f"Invalid ModelRecord.status '{record.status}'; expected one of {MODEL_STATUSES}"
        )


def validate_registry(registry: Registry) -> None:
    """Validate a C4 Registry."""
    if registry.schema_version != SCHEMA_VERSION:
        raise ContractError(
            f"Unsupported Registry schema_version: {registry.schema_version}"
        )

    versions: set[str] = set()
    champions: list[str] = []
    for model in registry.models:
        validate_model_record(model)
        if model.version in versions:
            raise ContractError(f"Duplicate model version in registry: {model.version}")
        versions.add(model.version)
        if model.status == "champion":
            champions.append(model.version)

    if len(champions) > 1:
        raise ContractError(
            f"Registry must have at most one champion model, found {champions}"
        )

    if registry.champion is not None:
        if registry.champion not in versions:
            raise ContractError(
                f"Registry.champion '{registry.champion}' not found in models"
            )
        if champions != [registry.champion]:
            raise ContractError(
                f"Registry.champion '{registry.champion}' does not match model with status='champion' ({champions})"
            )
