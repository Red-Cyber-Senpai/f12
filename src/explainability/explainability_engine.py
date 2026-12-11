"""Explainability engine producing C7 local.parquet and global.json artifacts (A3.1)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.contracts.explain import (
    SCHEMA_VERSION,
    validate_global_explanations,
    validate_local_explanations,
)
from src.forecasting.features import FEATURE_SIGNAL_SOURCE, build_direct_features


def _build_global_dict(local_df: pd.DataFrame, model_version: str) -> dict[str, Any]:
    work = local_df.copy()
    work["abs_contrib"] = work["contribution"].abs()

    by_feat_df = (
        work.groupby(["feature", "signal_source"], as_index=False)["abs_contrib"]
        .mean()
        .sort_values("abs_contrib", ascending=False)
    )
    by_feature = [
        {
            "feature": str(r.feature),
            "signal_source": str(r.signal_source),
            "mean_abs_contribution": float(r.abs_contrib),
        }
        for r in by_feat_df.itertuples(index=False)
    ]

    by_src_df = (
        work.groupby("signal_source", as_index=False)["abs_contrib"]
        .sum()
        .sort_values("abs_contrib", ascending=False)
    )
    total_abs = float(by_src_df["abs_contrib"].sum())
    denom = total_abs if total_abs > 0.0 else 1.0
    by_source = [
        {
            "signal_source": str(r.signal_source),
            "share": float(r.abs_contrib / denom),
        }
        for r in by_src_df.itertuples(index=False)
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "model_version": model_version,
        "method": "tree_shap+fm_decomposition",
        "by_feature": by_feature,
        "by_source": by_source,
    }


def _explain_lgbm(
    model: Any,
    panel: pd.DataFrame,
    cutoff: date,
    model_version: str,
    series_ids: Sequence[str] | None,
    forecasts: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    import shap

    if forecasts is None:
        forecasts = model.predict(panel, cutoff=cutoff, horizon=model.horizon, series_ids=series_ids)

    feats = build_direct_features(
        panel, cutoff=cutoff, horizon=model.horizon, series_ids=series_ids
    )
    X = model._encode_features(feats, fit=False)
    explainer = shap.TreeExplainer(model._models[0.5])
    shap_vals = np.asarray(explainer.shap_values(X), dtype=np.float64)

    fc_map = forecasts.set_index(["series_id", "date"])["q50"].to_dict()
    rows: list[dict[str, Any]] = []
    for i, feat_row in feats.iterrows():
        sid = feat_row["series_id"]
        t_date = feat_row["date"]
        q50_val = float(fc_map[(sid, t_date)])
        row_shap = shap_vals[i]
        base_val = q50_val - float(np.sum(row_shap))

        for j, col in enumerate(model._feature_cols):
            raw_val = feat_row[col]
            f_val = (
                float(raw_val)
                if isinstance(raw_val, (int, float, np.number)) and pd.notna(raw_val)
                else None
            )
            rows.append(
                {
                    "series_id": sid,
                    "cutoff": feat_row["cutoff"],
                    "date": t_date,
                    "horizon_step": int(feat_row["horizon_step"]),
                    "model_version": model_version,
                    "component": "lgbm",
                    "feature": col,
                    "feature_value": f_val,
                    "contribution": float(row_shap[j]),
                    "signal_source": FEATURE_SIGNAL_SOURCE.get(col, "static"),
                    "base_value": float(base_val),
                }
            )
    return pd.DataFrame(rows), forecasts


def _explain_adapter(
    model: Any,
    panel: pd.DataFrame,
    cutoff: date,
    model_version: str,
    series_ids: Sequence[str] | None,
    forecasts: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    import shap

    cutoff_ts = pd.Timestamp(cutoff)
    cutoff_date = cutoff_ts.date()
    win_start = cutoff_date - timedelta(days=28)

    pan = panel.copy()
    pan["_date"] = pd.to_datetime(pan["date"]).dt.date
    target_col = "sales" if "sales" in pan.columns else "unit_sales"
    recent_pan = pan[(pan["_date"] > win_start) & (pan["_date"] <= cutoff_date)]
    series_means = recent_pan.groupby("series_id")[target_col].mean().to_dict()

    base_df = model.base_forecaster.predict(
        panel, cutoff=cutoff_date, horizon=model.horizon, series_ids=series_ids
    )
    if forecasts is None:
        forecasts = model.predict(
            panel,
            cutoff=cutoff_date,
            horizon=model.horizon,
            series_ids=series_ids,
            base_forecasts=base_df,
        )

    feats = build_direct_features(
        panel, cutoff=cutoff_date, horizon=model.horizon, series_ids=series_ids
    )
    feats["_date"] = pd.to_datetime(feats["date"]).dt.date
    base_df["_date"] = pd.to_datetime(base_df["date"]).dt.date
    merged = feats.merge(
        base_df[["series_id", "_date", "horizon_step", "q50"]].rename(
            columns={"q50": "base_q50"}
        ),
        on=["series_id", "_date", "horizon_step"],
        how="inner",
    )

    X = model._encode_features(merged, fit=False)
    explainer = shap.TreeExplainer(model._model)
    shap_vals = np.asarray(explainer.shap_values(X), dtype=np.float64)

    fc_map = forecasts.set_index(["series_id", "date"])["q50"].to_dict()
    feature_sources = {**FEATURE_SIGNAL_SOURCE, "base_q50": "foundation_model"}

    rows: list[dict[str, Any]] = []
    for i, m_row in merged.iterrows():
        sid = m_row["series_id"]
        t_date = m_row["date"]
        adapted_q50 = float(fc_map[(sid, t_date)])
        fm_q50 = float(m_row["base_q50"])
        base_val = float(series_means.get(sid, fm_q50))
        row_shap = shap_vals[i]

        # Foundation model contribution absorbs (fm_q50 - base_val) + any TreeSHAP expected/clipping offset
        fm_contrib = adapted_q50 - base_val - float(np.sum(row_shap))
        rows.append(
            {
                "series_id": sid,
                "cutoff": m_row["cutoff"],
                "date": t_date,
                "horizon_step": int(m_row["horizon_step"]),
                "model_version": model_version,
                "component": "foundation_model",
                "feature": "foundation_model_pred",
                "feature_value": fm_q50,
                "contribution": float(fm_contrib),
                "signal_source": "foundation_model",
                "base_value": base_val,
            }
        )

        for j, col in enumerate(model._feature_cols):
            raw_val = m_row[col]
            f_val = (
                float(raw_val)
                if isinstance(raw_val, (int, float, np.number)) and pd.notna(raw_val)
                else None
            )
            rows.append(
                {
                    "series_id": sid,
                    "cutoff": m_row["cutoff"],
                    "date": t_date,
                    "horizon_step": int(m_row["horizon_step"]),
                    "model_version": model_version,
                    "component": "adapter",
                    "feature": col,
                    "feature_value": f_val,
                    "contribution": float(row_shap[j]),
                    "signal_source": feature_sources.get(col, "static"),
                    "base_value": base_val,
                }
            )

    return pd.DataFrame(rows), forecasts


def _explain_ensemble(
    model: Any,
    panel: pd.DataFrame,
    cutoff: date,
    model_version: str,
    series_ids: Sequence[str] | None,
    forecasts: pd.DataFrame | None,
    component_explanations: dict[str, pd.DataFrame] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if forecasts is None:
        forecasts = model.predict(
            panel, cutoff=cutoff, horizon=model.horizon, series_ids=series_ids
        )

    if component_explanations is None:
        component_explanations = {}
        for cname, comp in model.components.items():
            comp_local, _ = explain_batch(
                model_version=getattr(comp, "version", cname),
                cutoff=cutoff,
                series_ids=series_ids,
                model=comp,
                panel=panel,
            )
            component_explanations[cname] = comp_local

    comp_names = list(component_explanations.keys())
    uniform = {c: 1.0 / len(comp_names) for c in comp_names}

    fam_map: dict[str, str] = {}
    if "family" in panel.columns and "series_id" in panel.columns:
        for r in panel[["series_id", "family"]].drop_duplicates("series_id").itertuples(index=False):
            fam_map[str(r.series_id)] = str(r.family)

    weighted_parts: list[pd.DataFrame] = []
    for cname, cdf in component_explanations.items():
        part = cdf.copy()
        part["_w"] = [
            float(
                model.weights.get(
                    fam_map.get(str(sid), str(sid).split("__", 1)[1] if "__" in str(sid) else "ALL"),
                    uniform,
                ).get(cname, 0.0)
            )
            for sid in part["series_id"]
        ]
        part["_w_contrib"] = part["contribution"] * part["_w"]
        part["_w_base"] = part["base_value"] * part["_w"]
        weighted_parts.append(part)

    all_parts = pd.concat(weighted_parts, ignore_index=True)
    grouped = all_parts.groupby(
        ["series_id", "cutoff", "date", "horizon_step", "component", "feature", "signal_source"],
        as_index=False,
    ).agg(
        feature_value=("feature_value", "first"),
        contribution=("_w_contrib", "sum"),
    )

    # Compute weighted base_value per (series_id, date) and align to ensemble q50
    base_per_sd = (
        all_parts.drop_duplicates(subset=["series_id", "date", "model_version"])
        .groupby(["series_id", "date"], as_index=False)["_w_base"]
        .sum()
    )
    contrib_sum_sd = grouped.groupby(["series_id", "date"], as_index=False)["contribution"].sum()
    fc_sd = forecasts[["series_id", "date", "q50"]]

    align = base_per_sd.merge(contrib_sum_sd, on=["series_id", "date"]).merge(
        fc_sd, on=["series_id", "date"]
    )
    align["base_value"] = align["q50"] - align["contribution"]

    out = grouped.merge(align[["series_id", "date", "base_value"]], on=["series_id", "date"])
    out["model_version"] = model_version
    return out, forecasts


def explain_batch(
    model_version: str,
    cutoff: date,
    series_ids: Sequence[str] | None = None,
    *,
    model: Any = None,
    panel: pd.DataFrame | None = None,
    forecasts: pd.DataFrame | None = None,
    component_explanations: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute C7 local explanations DataFrame and global.json dict for a model batch."""
    if model is None or panel is None:
        raise ValueError("model and panel must be provided to explain_batch().")

    model_name = getattr(model, "name", "")
    if model_name == "lgbm_quantile":
        local_df, forecasts = _explain_lgbm(
            model, panel, cutoff, model_version, series_ids, forecasts
        )
    elif model_name == "residual_adapter":
        local_df, forecasts = _explain_adapter(
            model, panel, cutoff, model_version, series_ids, forecasts
        )
    elif model_name == "ensemble":
        local_df, forecasts = _explain_ensemble(
            model, panel, cutoff, model_version, series_ids, forecasts, component_explanations
        )
    else:
        raise ValueError(f"Unsupported model for explain_batch: '{model_name}'")

    validate_local_explanations(local_df, forecasts=forecasts)
    global_dict = _build_global_dict(local_df, model_version=model_version)
    validate_global_explanations(global_dict)
    return local_df, global_dict


__all__ = ["explain_batch"]
