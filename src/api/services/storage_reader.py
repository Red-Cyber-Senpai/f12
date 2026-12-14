"""Storage-backed read services for FastAPI /api/v1 (zero torch/ML imports)."""

from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from src.common import storage
from src.contracts import ContractError
from src.contracts.dataset import (
    DatasetSpec,
    get_spec,
    list_specs,
    panel_meta_uri,
    panel_uri,
    predictions_latest_uri,
    resolve_dataset_uri,
)
from src.contracts.pipeline import pipeline_manifest_uri, validate_pipeline_manifest
from src.evaluation.metric_registry import build_metric_payload
from src.evaluation.diagnostics import is_december_fold, volume_tier_breakdown
from src.evaluation.hierarchy import compute_hierarchy_metrics
from src.evaluation.metrics import compute_metrics
from src.contracts.api import (
    ContributionItem,
    DatasetSpecItem,
    DatasetsResponse,
    ExplainResponse,
    ForecastPoint,
    ForecastResponse,
    GlobalExplainResponse,
    HealthResponse,
    HistoryPoint,
    LevelErrorItem,
    MonitoringErrorsByLevelResponse,
    MonitoringErrorsByTierResponse,
    SeriesItem,
    SourceContribution,
    TierErrorItem,
)


_CACHE_LOCK = threading.RLock()
_JSON_CACHE: dict[tuple[str, int, int, tuple[str, str]], Any] = {}


def _read_json_cached(uri: str) -> Any:
    path = storage.resolve(uri)
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size, _env_key())
    with _CACHE_LOCK:
        if key not in _JSON_CACHE:
            _JSON_CACHE[key] = json.loads(path.read_text(encoding="utf-8"))
        return _JSON_CACHE[key]


def _env_key() -> tuple[str, str]:
    return (
        os.environ.get("F12_OFFLINE", ""),
        os.environ.get("F12_DATA_ROOT", ""),
    )


@lru_cache(maxsize=8)
def _load_panel_cached(dataset: str, env_key: tuple[str, str]) -> pd.DataFrame:
    del env_key
    p_uri = resolve_dataset_uri(
        dataset,
        panel_uri(dataset, "v1"),
        "f12://processed/panel/v1/panel.parquet",
    )
    path = storage.resolve(p_uri)
    df = pd.read_parquet(path)
    df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df


def get_datasets() -> DatasetsResponse:
    items = [
        DatasetSpecItem(
            dataset_id=s.dataset_id,
            freq=s.freq,
            horizon=s.horizon,
            season_length=s.season_length,
            holdout_cutoff=s.holdout_cutoff.isoformat(),
        )
        for s in list_specs()
    ]
    return DatasetsResponse(datasets=items)


@lru_cache(maxsize=8)
def _load_forecasts_cached(uri: str, env_key: tuple[str, str]) -> pd.DataFrame:
    del env_key
    df = pd.read_parquet(storage.resolve(uri))
    df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["cutoff_str"] = pd.to_datetime(df["cutoff"]).dt.strftime("%Y-%m-%d")
    return df


@lru_cache(maxsize=8)
def _load_local_explanations_cached(uri: str, env_key: tuple[str, str]) -> pd.DataFrame:
    del env_key
    df = pd.read_parquet(storage.resolve(uri))
    df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df


def get_health(dataset: str = "favorita") -> HealthResponse:
    storage_ok = False
    champion: str | None = None
    latest_run_id: str | None = None
    try:
        storage.data_root()
        storage_ok = True
    except RuntimeError:
        storage_ok = False

    pipeline_info: dict[str, Any] | None = None
    if storage_ok:
        if storage.exists("f12://registry/model_registry.json"):
            reg = _read_json_cached("f12://registry/model_registry.json")
            ds_models = [
                m for m in reg.get("models", []) if m.get("dataset_id", "favorita") == dataset
            ]
            champs = [m["version"] for m in ds_models if m.get("status") == "champion"]
            if champs:
                champion = str(champs[-1])
            elif dataset == "favorita":
                champion = reg.get("champion")

        latest_uri = resolve_dataset_uri(
            dataset,
            predictions_latest_uri(dataset),
            "f12://predictions/LATEST.json",
        )
        if storage.exists(latest_uri):
            latest = _read_json_cached(latest_uri)
            latest_run_id = latest.get("run_id")
        if storage.exists("f12://monitoring/pipeline/last_run.json"):
            try:
                manifest = _read_json_cached("f12://monitoring/pipeline/last_run.json")
                validate_pipeline_manifest(manifest)
                pipeline_info = {
                    "ok": bool(manifest["ok"]),
                    "run_id": str(manifest["run_id"]),
                    "finished_at": str(manifest["finished_at"]),
                }
            except Exception:  # noqa: BLE001
                pipeline_info = None

    return HealthResponse(
        status="ok" if storage_ok else "degraded",
        storage_ok=storage_ok,
        champion=champion,
        latest_run_id=latest_run_id,
        pipeline=pipeline_info,
    )


def list_series(
    store_nbr: int | None = None,
    family: str | None = None,
    dataset: str = "favorita",
) -> list[SeriesItem]:
    spec = get_spec(dataset)
    # Fast path: derive series list from compact cached forecasts.parquet (avoids reading multi-million-row panel.parquet)
    latest_uri = resolve_dataset_uri(
        dataset,
        predictions_latest_uri(dataset),
        "f12://predictions/LATEST.json",
    )
    if storage.exists(latest_uri):
        latest = _read_json_cached(latest_uri)
        f_df = _load_forecasts_cached(latest["forecasts_uri"], _env_key())
        sids = sorted(f_df["series_id"].astype(str).unique().tolist())
        items: list[SeriesItem] = []
        for sid in sids:
            parts = sid.split("__", 1)
            s_nbr = int(parts[0]) if parts[0].isdigit() else 0
            fam = parts[1] if len(parts) > 1 else ""
            if store_nbr is not None and s_nbr != store_nbr:
                continue
            if family is not None and fam != family:
                continue
            items.append(SeriesItem(series_id=sid, store_nbr=s_nbr, family=fam))
        return items

    df = _load_panel_cached(dataset, _env_key())
    fam_col = "family" if "family" in df.columns else spec.static_cols[1]
    meta = df[["series_id", "store_nbr", fam_col]].drop_duplicates()
    if store_nbr is not None:
        meta = meta[meta["store_nbr"] == store_nbr]
    if family is not None:
        meta = meta[meta[fam_col].astype(str) == family]
    meta = meta.sort_values(["store_nbr", fam_col])
    return [
        SeriesItem(
            series_id=str(row["series_id"]),
            store_nbr=int(row["store_nbr"]),
            family=str(row[fam_col]),
        )
        for _, row in meta.iterrows()
    ]


def get_forecast(
    series_id: str,
    run_id: str = "latest",
    history_days: int = 90,
    dataset: str = "favorita",
) -> ForecastResponse:
    get_spec(dataset)
    if run_id == "latest":
        latest_uri = resolve_dataset_uri(
            dataset,
            predictions_latest_uri(dataset),
            "f12://predictions/LATEST.json",
        )
        if not storage.exists(latest_uri):
            raise FileNotFoundError(f"LATEST.json not found for '{dataset}'.")
        latest = storage.read_json(latest_uri)
        forecasts_uri = latest["forecasts_uri"]
        model_version = latest["model_version"]
        cutoff = latest["cutoff"]
    else:
        forecasts_uri = f"f12://predictions/{run_id}/forecasts.parquet"
        if not storage.exists(forecasts_uri):
            raise FileNotFoundError(f"Forecast run '{run_id}' not found.")
        model_version = run_id
        cutoff = ""

    f_df = _load_forecasts_cached(forecasts_uri, _env_key())
    sub_f = f_df[f_df["series_id"] == series_id].sort_values("horizon_step")
    if sub_f.empty:
        raise KeyError(f"Series '{series_id}' not found in forecast run '{run_id}'.")

    if not cutoff:
        cutoff = str(sub_f["cutoff_str"].iloc[0])
    model_version = str(sub_f["model_version"].iloc[0])

    panel_df = _load_panel_cached(dataset, _env_key())
    sub_p = panel_df[
        (panel_df["series_id"] == series_id) & (panel_df["date_str"] <= cutoff)
    ].sort_values("date_str")
    if history_days > 0:
        sub_p = sub_p.tail(history_days)

    history = [
        HistoryPoint(date=str(r["date_str"]), sales=float(r["sales"]))
        for _, r in sub_p.iterrows()
    ]
    forecast = [
        ForecastPoint(
            date=str(r["date_str"]),
            horizon_step=int(r["horizon_step"]),
            q10=float(r["q10"]),
            q50=float(r["q50"]),
            q90=float(r["q90"]),
        )
        for _, r in sub_f.iterrows()
    ]
    return ForecastResponse(
        series_id=series_id,
        model_version=model_version,
        cutoff=cutoff,
        history=history,
        forecast=forecast,
    )


def get_global_explain(dataset: str = "favorita") -> GlobalExplainResponse:
    get_spec(dataset)
    latest_uri = resolve_dataset_uri(
        dataset,
        predictions_latest_uri(dataset),
        "f12://predictions/LATEST.json",
    )
    if not storage.exists(latest_uri):
        raise FileNotFoundError(f"LATEST.json not found for '{dataset}'.")
    latest = storage.read_json(latest_uri)
    exp_uri = latest.get("explanations_uri")
    if not exp_uri:
        raise FileNotFoundError("No explanations_uri in LATEST.json.")
    global_uri = f"{exp_uri.rstrip('/')}/global.json"
    if not storage.exists(global_uri):
        raise FileNotFoundError(f"Global explanations not found at '{global_uri}'.")
    return GlobalExplainResponse.model_validate(storage.read_json(global_uri))


def get_local_explain(
    series_id: str,
    target_date: str | None = None,
    dataset: str = "favorita",
) -> ExplainResponse:
    get_spec(dataset)
    latest_uri = resolve_dataset_uri(
        dataset,
        predictions_latest_uri(dataset),
        "f12://predictions/LATEST.json",
    )
    if not storage.exists(latest_uri):
        raise FileNotFoundError(f"LATEST.json not found for '{dataset}'.")
    latest = storage.read_json(latest_uri)
    exp_uri = latest.get("explanations_uri")
    if not exp_uri:
        raise FileNotFoundError("No explanations_uri in LATEST.json.")
    local_uri = f"{exp_uri.rstrip('/')}/local.parquet"
    if not storage.exists(local_uri):
        raise FileNotFoundError(f"Local explanations not found at '{local_uri}'.")

    df = _load_local_explanations_cached(local_uri, _env_key())
    sub = df[df["series_id"] == series_id]
    if sub.empty:
        raise KeyError(f"Series '{series_id}' not found in local explanations.")

    if "kind" in sub.columns:
        add_all = sub[sub["kind"] == "additive"]
        sal_all = sub[sub["kind"] == "saliency"].copy()
    else:
        add_all = sub
        sal_all = sub.iloc[0:0]

    if add_all.empty:
        raise KeyError(f"No additive explanations for '{series_id}'.")

    if target_date is None:
        target_date = str(add_all["date_str"].min())
    add_sub = add_all[add_all["date_str"] == target_date]
    if add_sub.empty:
        raise KeyError(f"No explanations for '{series_id}' on '{target_date}'.")

    base_value = float(add_sub["base_value"].iloc[0])
    total_contrib = float(add_sub["contribution"].sum())
    model_version = str(add_sub["model_version"].iloc[0])

    contributions = [
        ContributionItem(
            feature=str(r["feature"]),
            feature_value=None if pd.isna(r["feature_value"]) else float(r["feature_value"]),
            contribution=float(r["contribution"]),
            signal_source=str(r["signal_source"]),
            component=str(r["component"]),
        )
        for _, r in add_sub.iterrows()
    ]
    by_source = [
        SourceContribution(signal_source=str(src), contribution=float(val))
        for src, val in add_sub.groupby("signal_source")["contribution"].sum().items()
    ]

    saliency: list[dict[str, Any]] = []
    if not sal_all.empty:
        sal_all = sal_all.sort_values("feature", ascending=False)  # context_week_-8 .. -1
        saliency = [
            {"feature": str(r["feature"]), "contribution": float(r["contribution"])}
            for _, r in sal_all.iterrows()
        ]

    return ExplainResponse(
        series_id=series_id,
        date=target_date,
        model_version=model_version,
        base_value=base_value,
        prediction=base_value + total_contrib,
        contributions=contributions,
        by_source=by_source,
        saliency=saliency,
    )


def get_models(dataset: str = "favorita") -> dict[str, Any]:
    get_spec(dataset)
    uri = "f12://registry/model_registry.json"
    if not storage.exists(uri):
        raise FileNotFoundError("Model registry not found.")
    reg = _read_json_cached(uri)
    filtered = [m for m in reg.get("models", []) if m.get("dataset_id", "favorita") == dataset]
    champs = [m["version"] for m in filtered if m.get("status") == "champion"]
    return {
        "schema_version": reg.get("schema_version", 1),
        "champion": champs[-1] if champs else (reg.get("champion") if dataset == "favorita" else None),
        "models": filtered,
        "status": "ok" if filtered else "unavailable",
        "reason": None if filtered else "empty_for_dataset",
        "dataset": dataset,
        "items": filtered,
    }


def get_adaptation_events(limit: int = 50) -> list[dict[str, Any]]:
    uri = "f12://registry/decisions.jsonl"
    if not storage.exists(uri):
        return []
    path = storage.resolve(uri)
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    events = [json.loads(ln) for ln in lines]
    return list(reversed(events[-limit:]))


def get_drift_report(as_of: str | None = None) -> dict[str, Any]:
    root = storage.data_root() / "monitoring" / "drift"
    if not root.exists():
        raise FileNotFoundError("No drift reports directory found.")
    if as_of:
        uri = f"f12://monitoring/drift/{as_of}.json"
        if not storage.exists(uri):
            raise FileNotFoundError(f"Drift report for '{as_of}' not found.")
        return storage.read_json(uri)
    files = sorted(root.glob("*.json"))
    if not files:
        raise FileNotFoundError("No drift reports found.")
    return json.loads(files[-1].read_text(encoding="utf-8"))


def get_error_summary(as_of: str | None = None, dataset: str = "favorita") -> dict[str, Any]:
    get_spec(dataset)
    as_of_stem, df = _latest_errors_frame(dataset) if as_of is None else (as_of, pd.read_parquet(storage.data_root() / "monitoring" / "errors" / f"{as_of}.parquet"))
    if {"y", "q10", "q50", "q90"}.issubset(df.columns):
        m = compute_metrics(df)
        mean_wql = float(m["wql"])
        mean_ae = float(m["mae"])
        cov_80 = float(m["coverage_80"])
        wape_val: float | None = float(m["wape"])
        smape_val: float | None = float(m["smape"])
    else:
        mean_wql = float(df["wql"].mean())
        mean_ae = float(df["ae"].mean())
        cov_80 = float(df["covered_80"].mean())
        wape_val = None
        smape_val = None
    return {
        "as_of": as_of_stem,
        "n_rows": int(len(df)),
        "mean_wql": mean_wql,
        "mean_ae": mean_ae,
        "coverage_80": cov_80,
        "wape": wape_val,
        "smape": smape_val,
        "metric_payload": build_metric_payload(
            df, dataset=dataset, scope="latest_run", run_id=as_of_stem
        ).model_dump(),
    }


def get_series_error(series_id: str, as_of: str | None = None, dataset: str = "favorita") -> dict[str, Any]:
    if as_of is None:
        _, df = _latest_errors_frame(dataset)
        sub = df[df["series_id"].astype(str) == str(series_id)]
        if sub.empty:
            raise KeyError(f"Series '{series_id}' not found in {dataset} errors.")
        m = compute_metrics(sub)
        return {
            "series_id": series_id,
            "dataset": dataset,
            "status": "ok",
            "wql": float(m["wql"]),
            "mae": float(m["mae"]),
            "wape": float(m["wape"]),
            "coverage_80": float(m["coverage_80"]),
            "volume_class": "medium",
        }
    root = storage.data_root() / "monitoring" / "errors"
    if not root.exists():
        raise FileNotFoundError("No monitoring errors directory found.")
    if as_of:
        target = root / f"{as_of}.parquet"
        if not target.exists():
            raise FileNotFoundError(f"Errors frame for '{as_of}' not found.")
    else:
        files = sorted(root.glob("*.parquet"))
        if not files:
            raise FileNotFoundError("No errors parquet files found.")
        target = files[-1]

    df = pd.read_parquet(target)
    sub = df[df["series_id"] == series_id]
    if sub.empty:
        raise KeyError(f"Series '{series_id}' not found in errors frame '{target.stem}'.")

    m = compute_metrics(sub)
    mean_actual = float(sub["y"].mean())
    volume_class = "low" if mean_actual < 20.0 else ("medium" if mean_actual < 100.0 else "high")
    return {
        "series_id": series_id,
        "as_of": target.stem,
        "wql": float(m["wql"]),
        "mae": float(m["mae"]),
        "wape": float(m["wape"]),
        "smape": float(m["smape"]),
        "coverage_80": float(m["coverage_80"]),
        "mean_actual": mean_actual,
        "volume_class": volume_class,
    }


def get_worst_series_errors(limit: int = 15, as_of: str | None = None) -> list[dict[str, Any]]:
    root = storage.data_root() / "monitoring" / "errors"
    if not root.exists():
        raise FileNotFoundError("No monitoring errors directory found.")
    if as_of:
        target = root / f"{as_of}.parquet"
        if not target.exists():
            raise FileNotFoundError(f"Errors frame for '{as_of}' not found.")
    else:
        files = sorted(root.glob("*.parquet"))
        if not files:
            raise FileNotFoundError("No errors parquet files found.")
        target = files[-1]

    df = pd.read_parquet(target)
    rows: list[dict[str, Any]] = []
    for sid, sub in df.groupby("series_id", sort=False):
        m = compute_metrics(sub)
        mean_actual = float(sub["y"].mean())
        volume_class = "low" if mean_actual < 20.0 else ("medium" if mean_actual < 100.0 else "high")
        rows.append(
            {
                "series_id": str(sid),
                "wql": float(m["wql"]),
                "mae": float(m["mae"]),
                "wape": float(m["wape"]),
                "smape": float(m["smape"]),
                "coverage_80": float(m["coverage_80"]),
                "mean_actual": mean_actual,
                "volume_class": volume_class,
            }
        )
    rows.sort(key=lambda r: r["wql"], reverse=True)
    return rows[:limit]


def get_replay_summary() -> dict[str, Any]:
    candidates = [
        Path("experiments/p5_replay_summary.csv"),
    ]
    try:
        candidates.append(storage.data_root() / "experiments" / "reports" / "p5_replay_summary.csv")
    except RuntimeError:
        pass

    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            return {
                "available": True,
                "source": str(path),
                "rows": df.to_dict(orient="records"),
            }

    if os.environ.get("F12_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return {
            "available": True,
            "source": "offline_fixture",
            "rows": [
                {"policy": "static", "overall_wql": 0.082, "post_eq_wql": 0.145, "coverage_80": 0.71},
                {"policy": "tier1_only", "overall_wql": 0.074, "post_eq_wql": 0.118, "coverage_80": 0.79},
                {"policy": "two_tier", "overall_wql": 0.068, "post_eq_wql": 0.095, "coverage_80": 0.81},
            ],
        }
    return {"available": False, "source": None, "rows": []}


def get_pipeline_status() -> dict[str, Any]:
    uri = "f12://monitoring/pipeline/last_run.json"
    try:
        if not storage.exists(uri):
            return {"available": False, "stages": []}
        manifest = storage.read_json(uri)
        validate_pipeline_manifest(manifest)
        return {"available": True, **manifest}
    except Exception:  # noqa: BLE001
        return {"available": False, "stages": []}


def get_signal_ablation(dataset: str = "favorita") -> dict[str, Any]:
    get_spec(dataset)
    panel_signals: dict[str, Any] = {}
    meta_candidates = (
        ("f12://processed/panel/walmart/v1/panel_meta.json",)
        if dataset == "walmart"
        else ("f12://processed/panel/v2/panel_meta.json", "f12://processed/panel/v1/panel_meta.json")
    )
    for meta_uri in meta_candidates:
        try:
            if storage.exists(meta_uri):
                meta = storage.read_json(meta_uri)
                panel_signals = {
                    "search_trends": meta.get("signals", {}).get("search_trends", {}),
                    "weather_fc_method": meta.get("weather_fc_method"),
                    "exog_as_known_future": meta.get("exog_as_known_future", False),
                }
                break
        except RuntimeError:
            pass

    csv_name = "signal_ablation_walmart.csv" if dataset == "walmart" else "signal_ablation_v2.csv"
    candidates = [Path("reports") / csv_name]
    try:
        candidates.append(storage.data_root() / "reports" / csv_name)
    except RuntimeError:
        pass

    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            return {
                "available": True,
                "source": str(path),
                "rows": df.to_dict(orient="records"),
                "panel_signals": panel_signals,
            }

    if os.environ.get("F12_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        rows = (
            [
                {"dropped_source": "markdown", "delta_wql": 0.0051, "delta_wql_ci_low": 0.0021, "delta_wql_ci_high": 0.0082, "delta_wmae": 45.2, "delta_mae": 38.0, "significant": True},
                {"dropped_source": "calendar", "delta_wql": 0.0064, "delta_wql_ci_low": 0.0030, "delta_wql_ci_high": 0.0098, "delta_wmae": 62.0, "delta_mae": 41.0, "significant": True},
                {"dropped_source": "macro_econ", "delta_wql": 0.0003, "delta_wql_ci_low": -0.0012, "delta_wql_ci_high": 0.0018, "delta_wmae": 2.1, "delta_mae": 1.8, "significant": False},
                {"dropped_source": "weather", "delta_wql": 0.0002, "delta_wql_ci_low": -0.0009, "delta_wql_ci_high": 0.0014, "delta_wmae": 1.4, "delta_mae": 1.1, "significant": False},
            ]
            if dataset == "walmart"
            else [
                {"dropped_source": "weather", "delta_wql": 0.0042, "delta_wql_ci_low": 0.0018, "delta_wql_ci_high": 0.0067, "delta_mae": 0.35, "delta_coverage_80": -0.012, "significant": True},
                {"dropped_source": "search_trends", "delta_wql": 0.0004, "delta_wql_ci_low": -0.0011, "delta_wql_ci_high": 0.0019, "delta_mae": 0.02, "delta_coverage_80": -0.001, "significant": False},
            ]
        )
        return {
            "available": True,
            "source": "offline_fixture",
            "rows": rows,
            "panel_signals": panel_signals,
        }

    return {"available": False, "source": None, "rows": [], "panel_signals": panel_signals}


def get_signals_compare() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ds in ("favorita", "walmart"):
        ablation = get_signal_ablation(dataset=ds)
        shap_shares: dict[str, float] = {}
        try:
            g = get_global_explain(dataset=ds)
            shap_shares = {s.signal_source: float(s.share) for s in g.by_source}
        except Exception:  # noqa: BLE001
            shap_shares = {}
        out[ds] = {
            "ablation": ablation,
            "shap_source_shares": shap_shares,
            "panel_signals": ablation.get("panel_signals", {}),
        }
    return {"datasets": out}


def _latest_errors_frame(dataset: str = "favorita") -> tuple[str, pd.DataFrame]:
    root = storage.data_root() / "monitoring" / "errors"
    ns_root = root / dataset
    search_dir = ns_root if ns_root.exists() else root
    if not search_dir.exists():
        raise FileNotFoundError(f"No monitoring errors directory found for '{dataset}'.")
    files = sorted(search_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No errors parquet files found for '{dataset}'.")
    target = files[-1]
    return target.stem, pd.read_parquet(target)


def get_errors_by_tier(dataset: str = "favorita") -> MonitoringErrorsByTierResponse:
    as_of, df = _latest_errors_frame(dataset)
    t_df = volume_tier_breakdown(df)
    tiers = [
        TierErrorItem(
            tier=str(r["tier"]),
            n_series=int(r["n_series"]),
            wql=float(r["wql"]),
            wape=float(r["wape"]),
            smape=float(compute_metrics(df)["smape"]),
            coverage_80=float(r["coverage_80"]),
        )
        for _, r in t_df.iterrows()
    ]
    return MonitoringErrorsByTierResponse(dataset_id=dataset, as_of=as_of, tiers=tiers)


def get_errors_by_level(dataset: str = "favorita") -> MonitoringErrorsByLevelResponse:
    as_of, df = _latest_errors_frame(dataset)
    h_df = compute_hierarchy_metrics(df)
    levels = [
        LevelErrorItem(
            level=str(r["level"]),
            wql=float(r["wape"]),
            wape=float(r["wape"]),
            coverage_80=0.0,
        )
        for _, r in h_df.iterrows()
    ]
    return MonitoringErrorsByLevelResponse(dataset_id=dataset, as_of=as_of, levels=levels)


def get_errors_by_fold(dataset: str = "favorita", model: str = "ensemble_v2") -> dict[str, Any]:
    csv_path = Path("reports/results_truth_table.csv")
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        sub = df[df["slice_type"] == "model_cutoff"]
        if model and not sub.empty and model in set(sub["model"].astype(str)):
            sub = sub[sub["model"] == model]
        if not sub.empty:
            return {
                "available": True,
                "dataset_id": dataset,
                "model": model,
                "rows": sub.to_dict(orient="records"),
            }

    if os.environ.get("F12_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return {
            "available": True,
            "dataset_id": dataset,
            "model": model,
            "rows": [
                {
                    "cutoff": "2016-12-06",
                    "is_december_fold": is_december_fold("2016-12-06"),
                    "mae": 72.1,
                    "wape": 0.145,
                    "wql": 0.058,
                    "coverage_80": 0.79,
                    "skill_vs_seasonal_naive": 0.35,
                },
                {
                    "cutoff": "2017-01-31",
                    "is_december_fold": is_december_fold("2017-01-31"),
                    "mae": 61.4,
                    "wape": 0.121,
                    "wql": 0.047,
                    "coverage_80": 0.80,
                    "skill_vs_seasonal_naive": 0.41,
                },
            ],
        }
    return {"available": False, "dataset_id": dataset, "model": model, "rows": []}


def get_signals_status() -> dict[str, Any]:
    meta_uri = "f12://processed/panel/v1/panel_meta.json"
    if not storage.exists(meta_uri):
        raise FileNotFoundError("panel_meta.json not found.")
    meta = storage.read_json(meta_uri)
    date_max_str = str(meta.get("date_max", ""))
    date_max = pd.to_datetime(date_max_str).date() if date_max_str else None
    raw_signals = meta.get("signals", {})

    signals_out: list[dict[str, Any]] = []
    for source, info in raw_signals.items():
        last_date_str = info.get("last_date")
        lag_days = int(info.get("lag_days", 0))
        stale = False
        if date_max is not None and last_date_str:
            last_dt = pd.to_datetime(last_date_str).date()
            stale = (date_max - last_dt).days > lag_days
        signals_out.append(
            {
                "source": source,
                "coverage_pct": float(info.get("coverage_pct", 0.0)),
                "last_date": last_date_str,
                "lag_days": lag_days,
                "stale": stale,
            }
        )
    return {"date_max": date_max_str, "signals": signals_out}


def get_series_signals(series_id: str, days: int = 90, dataset: str = "favorita") -> dict[str, Any]:
    get_spec(dataset)
    df = _load_panel_cached(dataset, _env_key())
    sub = df[df["series_id"] == series_id].sort_values("date_str")
    if sub.empty:
        raise KeyError(f"Series '{series_id}' not found in panel.")
    if days > 0:
        sub = sub.tail(days)

    points = [
        {
            "date": str(r["date_str"]),
            "temp_max_c": None if pd.isna(r["temp_max_c"]) else float(r["temp_max_c"]),
            "precip_mm": None if pd.isna(r["precip_mm"]) else float(r["precip_mm"]),
            "search_index": None if pd.isna(r["search_index"]) else float(r["search_index"]),
            "oil_price": None if pd.isna(r["oil_price"]) else float(r["oil_price"]),
        }
        for _, r in sub.iterrows()
    ]
    return {"series_id": series_id, "points": points}
