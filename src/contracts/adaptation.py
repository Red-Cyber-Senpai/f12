"""C6 (Drift report & adaptation decision) contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

try:
    from src.contracts import ContractError
except ImportError:
    class ContractError(ValueError):
        """Raised when a contract invariant is violated."""

SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS: tuple[int, ...] = (1, 2)
SHOCK_CLASSES: tuple[str, ...] = ("none", "transient", "persistent")
ADAPTATION_ACTIONS: tuple[str, ...] = (
    "none",
    "conformal_width",
    "router_reweight",
    "adapter_refit",
    "full_retrain",
    "rollback",
)

ADAPTATION_STRATEGIES: tuple[str, ...] = (
    "auto",
    "adapter_refit",
    "lgbm_refit",
    "chronos_finetune",
)


@dataclass
class SeriesDriftEvent:
    """Per-series drift detection event."""

    series_id: str
    detector: str
    detected_on: str
    severity: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SeriesDriftEvent":
        try:
            return cls(
                series_id=str(data["series_id"]),
                detector=str(data["detector"]),
                detected_on=str(data["detected_on"]),
                severity=float(data["severity"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f"Invalid SeriesDriftEvent: {exc}") from exc


@dataclass
class CovariateDriftEvent:
    """Covariate PSI drift event."""

    column: str
    psi: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CovariateDriftEvent":
        try:
            return cls(
                column=str(data["column"]),
                psi=float(data["psi"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f"Invalid CovariateDriftEvent: {exc}") from exc


@dataclass
class DriftReport:
    """C6: monitoring/drift/{as_of}.json."""

    as_of: str
    model_version: str
    share_series_drifting: float
    trigger: bool
    trigger_reason: str
    series_drift: list[SeriesDriftEvent] = field(default_factory=list)
    covariate_drift: list[CovariateDriftEvent] = field(default_factory=list)
    shock_class: str = "none"
    persistence_windows: int = 0
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "as_of": self.as_of,
            "model_version": self.model_version,
            "series_drift": [e.to_dict() for e in self.series_drift],
            "covariate_drift": [e.to_dict() for e in self.covariate_drift],
            "share_series_drifting": self.share_series_drifting,
            "trigger": self.trigger,
            "trigger_reason": self.trigger_reason,
        }
        if self.schema_version >= 2 or self.shock_class != "none" or self.persistence_windows != 0:
            out["shock_class"] = self.shock_class
            out["persistence_windows"] = self.persistence_windows
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DriftReport":
        schema_version = data.get("schema_version", SCHEMA_VERSION)
        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ContractError(
                f"Unsupported DriftReport schema_version: {schema_version}"
            )
        try:
            report = cls(
                schema_version=schema_version,
                as_of=str(data["as_of"]),
                model_version=str(data["model_version"]),
                series_drift=[
                    SeriesDriftEvent.from_dict(e)
                    for e in data.get("series_drift", [])
                ],
                covariate_drift=[
                    CovariateDriftEvent.from_dict(e)
                    for e in data.get("covariate_drift", [])
                ],
                share_series_drifting=float(data["share_series_drifting"]),
                trigger=bool(data["trigger"]),
                trigger_reason=str(data["trigger_reason"]),
                shock_class=str(data.get("shock_class", "none")),
                persistence_windows=int(data.get("persistence_windows", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f"Invalid DriftReport: {exc}") from exc
        validate_drift_report(report)
        return report


@dataclass
class AdaptationDecision:
    """C6: One line of registry/decisions.jsonl."""

    decision_id: str
    as_of: str
    trigger: str
    strategy: str
    incumbent_version: str
    candidate_version: str
    incumbent_metrics: dict[str, Any]
    candidate_metrics: dict[str, Any]
    gate: dict[str, Any]
    promoted: bool
    reason: str
    dry_run: bool
    duration_s: float
    tier: int | None = None
    action: str = "none"
    rollback_of: str | None = None
    post_promotion_check: dict[str, Any] | None = None
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if self.schema_version < 2:
            for k in ("tier", "action", "rollback_of", "post_promotion_check"):
                if out.get(k) in (None, "none"):
                    out.pop(k, None)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdaptationDecision":
        schema_version = data.get("schema_version", SCHEMA_VERSION)
        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ContractError(
                f"Unsupported AdaptationDecision schema_version: {schema_version}"
            )
        try:
            decision = cls(
                schema_version=schema_version,
                decision_id=str(data["decision_id"]),
                as_of=str(data["as_of"]),
                trigger=str(data["trigger"]),
                strategy=str(data["strategy"]),
                incumbent_version=str(data["incumbent_version"]),
                candidate_version=str(data["candidate_version"]),
                incumbent_metrics=dict(data["incumbent_metrics"]),
                candidate_metrics=dict(data["candidate_metrics"]),
                gate=dict(data["gate"]),
                promoted=bool(data["promoted"]),
                reason=str(data["reason"]),
                dry_run=bool(data["dry_run"]),
                duration_s=float(data["duration_s"]),
                tier=data.get("tier"),
                action=str(data.get("action", "none")),
                rollback_of=data.get("rollback_of"),
                post_promotion_check=data.get("post_promotion_check"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f"Invalid AdaptationDecision: {exc}") from exc
        validate_adaptation_decision(decision)
        return decision


def validate_drift_report(report: DriftReport) -> None:
    """Validate a C6 DriftReport."""
    if report.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ContractError(
            f"Unsupported DriftReport schema_version: {report.schema_version}"
        )
    if not report.as_of:
        raise ContractError("DriftReport.as_of must be non-empty")
    if not report.model_version:
        raise ContractError("DriftReport.model_version must be non-empty")
    if not (0.0 <= report.share_series_drifting <= 1.0):
        raise ContractError(
            f"DriftReport.share_series_drifting must be in [0, 1], got {report.share_series_drifting}"
        )
    for event in report.series_drift:
        if not event.series_id or event.severity < 0.0:
            raise ContractError(f"Invalid SeriesDriftEvent: {event}")
    for cov in report.covariate_drift:
        if not cov.column or cov.psi < 0.0:
            raise ContractError(f"Invalid CovariateDriftEvent: {cov}")


def validate_adaptation_decision(decision: AdaptationDecision) -> None:
    """Validate a C6 AdaptationDecision."""
    if decision.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ContractError(
            f"Unsupported AdaptationDecision schema_version: {decision.schema_version}"
        )
    if not decision.decision_id:
        raise ContractError("AdaptationDecision.decision_id must be non-empty")
    if not decision.as_of:
        raise ContractError("AdaptationDecision.as_of must be non-empty")
    if decision.strategy not in ADAPTATION_STRATEGIES:
        raise ContractError(
            f"Invalid AdaptationDecision.strategy '{decision.strategy}'; expected one of {ADAPTATION_STRATEGIES}"
        )
    if decision.duration_s < 0.0:
        raise ContractError("AdaptationDecision.duration_s must be >= 0")
