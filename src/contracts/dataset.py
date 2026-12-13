"""D1 (DatasetSpec) and D3 (per-dataset storage path helpers) contracts (B6.0)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from src.contracts import ContractError, QUANTILES
from src.contracts.panel import BACKTEST_CUTOFFS_EXT, HOLDOUT_CUTOFF, SIGNAL_SOURCE


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    freq: str
    horizon: int
    season_length: int
    quantiles: tuple[float, ...]
    backtest_cutoffs: tuple[date, ...]
    holdout_cutoff: date
    target_col: str
    known_future_cols: tuple[str, ...]
    past_observed_cols: tuple[str, ...]
    static_cols: tuple[str, ...]
    signal_source: dict[str, str]
    closed_day_col: str | None = None
    primary_metric_weights_col: str | None = None


_FAVORITA_SPEC = DatasetSpec(
    dataset_id="favorita",
    freq="D",
    horizon=28,
    season_length=7,
    quantiles=QUANTILES,
    backtest_cutoffs=tuple(BACKTEST_CUTOFFS_EXT),
    holdout_cutoff=HOLDOUT_CUTOFF,
    target_col="sales",
    known_future_cols=(
        "onpromotion",
        "is_holiday_national",
        "is_holiday_regional",
        "is_holiday_local",
        "is_workday",
        "is_payday",
        "event_flag",
    ),
    past_observed_cols=(
        "oil_price",
        "transactions",
        "temp_max_c",
        "precip_mm",
        "search_index",
    ),
    static_cols=("store_nbr", "family", "store_type", "city", "state", "cluster"),
    signal_source=dict(SIGNAL_SOURCE),
    closed_day_col="is_closed_future",
    primary_metric_weights_col=None,
)

# Walmart weekly ("W-FRI") span ending 2012-10-26 -> holdout_cutoff = 2012-07-27 (last 13 weeks)
_WALMART_HOLDOUT = date(2012, 7, 27)
_WALMART_CUTOFFS = tuple(
    _WALMART_HOLDOUT - timedelta(weeks=4 * k) for k in range(6, 0, -1)
)
_WALMART_SPEC = DatasetSpec(
    dataset_id="walmart",
    freq="W-FRI",
    horizon=13,
    season_length=52,
    quantiles=QUANTILES,
    backtest_cutoffs=_WALMART_CUTOFFS,
    holdout_cutoff=_WALMART_HOLDOUT,
    target_col="sales",
    known_future_cols=(
        "is_holiday",
        "markdown1",
        "markdown2",
        "markdown3",
        "markdown4",
        "markdown5",
    ),
    past_observed_cols=("temperature", "fuel_price", "cpi", "unemployment"),
    static_cols=("store_nbr", "dept", "store_type", "size"),
    signal_source={
        "store_nbr": "static",
        "dept": "static",
        "store_type": "static",
        "size": "static",
        "is_holiday": "calendar",
        "markdown1": "markdown",
        "markdown2": "markdown",
        "markdown3": "markdown",
        "markdown4": "markdown",
        "markdown5": "markdown",
        "temperature": "weather",
        "fuel_price": "macro_oil",
        "cpi": "macro_econ",
        "unemployment": "macro_econ",
    },
    closed_day_col=None,
    primary_metric_weights_col="weight",
)

_M5_SPEC = DatasetSpec(
    dataset_id="m5_subset",
    freq="D",
    horizon=28,
    season_length=7,
    quantiles=QUANTILES,
    backtest_cutoffs=(date(2016, 2, 28), date(2016, 3, 27)),
    holdout_cutoff=date(2016, 4, 24),
    target_col="sales",
    known_future_cols=("is_holiday_national", "snap_flag"),
    past_observed_cols=("sell_price",),
    static_cols=("store_nbr", "family", "state"),
    signal_source={
        "store_nbr": "static",
        "family": "static",
        "state": "static",
        "is_holiday_national": "calendar",
        "snap_flag": "calendar",
        "sell_price": "promotion",
    },
    closed_day_col=None,
    primary_metric_weights_col=None,
)

_SPECS: dict[str, DatasetSpec] = {
    "favorita": _FAVORITA_SPEC,
    "walmart": _WALMART_SPEC,
    "m5_subset": _M5_SPEC,
}


def get_spec(dataset_id: str) -> DatasetSpec:
    """Return the DatasetSpec for dataset_id, raising ContractError if unknown."""
    if dataset_id not in _SPECS:
        raise ContractError(
            f"Unknown dataset_id '{dataset_id}'; expected one of {sorted(_SPECS)}"
        )
    return _SPECS[dataset_id]


def list_specs() -> list[DatasetSpec]:
    """Return all registered DatasetSpec objects."""
    return [_SPECS[k] for k in ("favorita", "walmart", "m5_subset")]


# D3 — Per-dataset storage URI helpers
def panel_uri(dataset_id: str, version: str = "v1") -> str:
    return f"f12://processed/panel/{dataset_id}/{version}/panel.parquet"


def panel_meta_uri(dataset_id: str, version: str = "v1") -> str:
    return f"f12://processed/panel/{dataset_id}/{version}/panel_meta.json"


def predictions_latest_uri(dataset_id: str) -> str:
    return f"f12://predictions/{dataset_id}/LATEST.json"


def errors_dir_uri(dataset_id: str) -> str:
    return f"f12://monitoring/errors/{dataset_id}/"


def resolve_dataset_uri(dataset_id: str, namespaced_uri: str, legacy_favorita_uri: str) -> str:
    """Return namespaced_uri if it exists, else fall back to legacy_favorita_uri for favorita."""
    from src.common import storage

    if storage.exists(namespaced_uri):
        return namespaced_uri
    if dataset_id == "favorita" and storage.exists(legacy_favorita_uri):
        return legacy_favorita_uri
    return namespaced_uri
