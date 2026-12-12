"""Per-family softmax-weighted ensemble router (A2.3)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.contracts.forecasting import Forecaster, HORIZON, validate_forecast_frame
from src.evaluation.metrics import compute_metrics
from src.forecasting.base import BaseForecaster, resolve_uri

WEIGHTS_FILENAME = "ensemble_weights.json"


def horizon_bucket_v2(step: int) -> str:
    s = int(step)
    if s <= 7:
        return "h1_7"
    if s <= 14:
        return "h8_14"
    return "h15_28"


def _prune_and_renormalize(w: np.ndarray, min_weight: float = 0.05) -> np.ndarray:
    w_clean = np.where(w >= min_weight, np.maximum(w, 0.0), 0.0)
    total = float(np.sum(w_clean))
    if total <= 0.0:
        best_idx = int(np.argmax(w))
        out = np.zeros_like(w, dtype=np.float64)
        out[best_idx] = 1.0
        return out
    return w_clean / total


def _fit_simplex_pinball(
    q10_mat: np.ndarray,
    q50_mat: np.ndarray,
    q90_mat: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    from scipy.optimize import minimize

    n_comps = q10_mat.shape[1]
    if n_comps == 1:
        return np.array([1.0], dtype=np.float64)

    def _loss(w: np.ndarray) -> float:
        p10 = q10_mat @ w
        p50 = q50_mat @ w
        p90 = q90_mat @ w
        total = 0.0
        for alpha, p in ((0.1, p10), (0.5, p50), (0.9, p90)):
            diff = y - p
            total += float(np.mean(np.where(diff >= 0, alpha * diff, (alpha - 1.0) * diff)))
        return total / 3.0

    w0 = np.full(n_comps, 1.0 / n_comps, dtype=np.float64)
    res = minimize(
        _loss,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_comps,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"maxiter": 100, "ftol": 1e-6},
    )
    if not res.success:
        return w0
    return np.clip(res.x, 0.0, 1.0)


def _extract_family_map(panel: pd.DataFrame, series_ids: Sequence[str]) -> dict[str, str]:
    fam_map: dict[str, str] = {}
    if "family" in panel.columns and "series_id" in panel.columns:
        sub = panel[["series_id", "family"]].drop_duplicates(subset=["series_id"])
        for row in sub.itertuples(index=False):
            fam_map[str(row.series_id)] = str(row.family)
    for sid in series_ids:
        if sid not in fam_map:
            fam_map[sid] = sid.split("__", 1)[1] if "__" in sid else "ALL"
    return fam_map


def _compute_wql(df: pd.DataFrame) -> float:
    y = df["sales"].to_numpy(dtype=np.float64)
    q10 = df["q10"].to_numpy(dtype=np.float64)
    q50 = df["q50"].to_numpy(dtype=np.float64)
    q90 = df["q90"].to_numpy(dtype=np.float64)
    losses = []
    for alpha, q in ((0.1, q10), (0.5, q50), (0.9, q90)):
        diff = y - q
        pinball = np.where(diff >= 0, alpha * diff, (alpha - 1.0) * diff)
        losses.append(2.0 * np.mean(pinball))
    denom = max(float(np.mean(np.abs(y))), 1e-6)
    return float(np.mean(losses) / denom)


class EnsembleRouter(BaseForecaster):
    """Per-family softmax-weighted quantile ensemble of C2 Forecasters."""

    name: str = "ensemble"

    def __init__(
        self,
        components: dict[str, Forecaster] | Sequence[Forecaster] | None = None,
        version: str = "ensemble-v1",
        temperature: float = 0.05,
        lookback_windows: int = 3,
        horizon: int = HORIZON,
        weights: dict[str, dict[str, float]] | None = None,
    ) -> None:
        if components is None:
            self.components: dict[str, Forecaster] = {}
        elif isinstance(components, dict):
            self.components = dict(components)
        else:
            self.components = {c.name: c for c in components}

        self.version = version
        self.temperature = float(temperature)
        self.lookback_windows = int(lookback_windows)
        self.horizon = int(horizon)
        self.weights: dict[str, dict[str, float]] = weights or {}
        self.global_weights_: dict[str, float] = {}
        self.family_bucket_weights_: dict[str, dict[str, dict[str, float]]] = {}
        self.fallback_to_single_: bool = False
        self.used_model_: str | None = None
        self.component_versions: dict[str, str] = {
            k: getattr(v, "version", "unknown") for k, v in self.components.items()
        }

    def fit_weights(
        self,
        component_forecasts: dict[str, pd.DataFrame],
        actuals_panel: pd.DataFrame,
        cutoffs: Sequence[date] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Fit per-family softmax weights over -WQL / temperature on last k windows."""
        if not component_forecasts:
            raise ValueError("component_forecasts must not be empty.")

        comp_names = list(component_forecasts.keys())
        for cname, cdf in component_forecasts.items():
            if "model_version" in cdf.columns and not cdf.empty:
                self.component_versions[cname] = str(cdf["model_version"].iloc[0])

        if cutoffs is None:
            all_cutoffs = sorted(
                {
                    pd.Timestamp(c).date()
                    for cdf in component_forecasts.values()
                    for c in cdf["cutoff"].unique()
                }
            )
            selected_cutoffs = set(all_cutoffs[-self.lookback_windows :])
        else:
            selected_cutoffs = {pd.Timestamp(c).date() for c in cutoffs}

        actuals = actuals_panel.copy()
        actuals["_date"] = pd.to_datetime(actuals["date"]).dt.date
        target_col = "sales" if "sales" in actuals.columns else "unit_sales"
        actuals_sub = actuals[["series_id", "_date", target_col]].rename(
            columns={target_col: "sales"}
        )

        # Collect per-(component, family) WQL
        all_series = sorted(
            {sid for cdf in component_forecasts.values() for sid in cdf["series_id"].unique()}
        )
        fam_map = _extract_family_map(actuals_panel, all_series)
        families = sorted(set(fam_map.values()))

        wql_table: dict[str, dict[str, float]] = {fam: {} for fam in families}
        for cname, cdf in component_forecasts.items():
            work = cdf.copy()
            work["_cutoff"] = pd.to_datetime(work["cutoff"]).dt.date
            work["_date"] = pd.to_datetime(work["date"]).dt.date
            work = work[work["_cutoff"].isin(selected_cutoffs)]
            merged = work.merge(actuals_sub, on=["series_id", "_date"], how="inner")
            merged["_family"] = merged["series_id"].map(fam_map)
            for fam, grp in merged.groupby("_family", sort=False):
                wql_table[fam][cname] = _compute_wql(grp)

        temp = max(self.temperature, 1e-8)
        new_weights: dict[str, dict[str, float]] = {}
        for fam in families:
            scores = np.array(
                [wql_table[fam].get(c, 1e6) for c in comp_names], dtype=np.float64
            )
            logits = -scores / temp
            logits -= np.max(logits)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l)
            new_weights[fam] = {c: float(p) for c, p in zip(comp_names, probs)}

        self.weights = new_weights
        return self.weights

    def fit_sparse_weights(
        self,
        component_forecasts: dict[str, pd.DataFrame],
        actuals_panel: pd.DataFrame,
        val_component_forecasts: dict[str, pd.DataFrame] | None = None,
        val_actuals_panel: pd.DataFrame | None = None,
        alpha_shrink: float = 0.5,
        min_weight: float = 0.05,
        min_rows: int = 30,
    ) -> dict[str, Any]:
        """Fit sparse simplex weights per (family, horizon_bucket) with shrinkage & fallback."""
        if not component_forecasts:
            raise ValueError("component_forecasts must not be empty.")

        comp_names = list(component_forecasts.keys())
        for cname, cdf in component_forecasts.items():
            if "model_version" in cdf.columns and not cdf.empty:
                self.component_versions[cname] = str(cdf["model_version"].iloc[0])

        def _align(c_map: dict[str, pd.DataFrame], act_df: pd.DataFrame) -> pd.DataFrame:
            act = act_df.copy()
            act["_date"] = pd.to_datetime(act["date"]).dt.date
            t_col = "sales" if "sales" in act.columns else "unit_sales"
            base = c_map[comp_names[0]][["series_id", "cutoff", "date", "horizon_step"]].copy()
            base["_date"] = pd.to_datetime(base["date"]).dt.date
            base = base.merge(
                act[["series_id", "_date", t_col]].rename(columns={t_col: "y"}),
                on=["series_id", "_date"],
                how="inner",
            )
            for cname in comp_names:
                cdf = c_map[cname][["series_id", "cutoff", "horizon_step", "q10", "q50", "q90"]].rename(
                    columns={
                        "q10": f"{cname}__q10",
                        "q50": f"{cname}__q50",
                        "q90": f"{cname}__q90",
                    }
                )
                base = base.merge(cdf, on=["series_id", "cutoff", "horizon_step"], how="inner")
            sids = base["series_id"].unique().tolist()
            fam_map = _extract_family_map(act_df, sids)
            base["_family"] = base["series_id"].map(fam_map)
            base["_bucket"] = base["horizon_step"].map(horizon_bucket_v2)
            return base

        train_df = _align(component_forecasts, actuals_panel)
        if train_df.empty:
            raise ValueError("No aligned training rows for fit_sparse_weights.")

        q10_tr = np.column_stack([train_df[f"{c}__q10"].to_numpy(dtype=np.float64) for c in comp_names])
        q50_tr = np.column_stack([train_df[f"{c}__q50"].to_numpy(dtype=np.float64) for c in comp_names])
        q90_tr = np.column_stack([train_df[f"{c}__q90"].to_numpy(dtype=np.float64) for c in comp_names])
        y_tr = train_df["y"].to_numpy(dtype=np.float64)

        w_global = _prune_and_renormalize(_fit_simplex_pinball(q10_tr, q50_tr, q90_tr, y_tr), min_weight)
        self.global_weights_ = {c: float(w) for c, w in zip(comp_names, w_global)}

        fam_buckets: dict[str, dict[str, np.ndarray]] = {}
        for (fam, bkt), grp in train_df.groupby(["_family", "_bucket"], sort=False):
            if len(grp) < min_rows:
                w_fb = w_global
            else:
                q10_l = np.column_stack([grp[f"{c}__q10"].to_numpy(dtype=np.float64) for c in comp_names])
                q50_l = np.column_stack([grp[f"{c}__q50"].to_numpy(dtype=np.float64) for c in comp_names])
                q90_l = np.column_stack([grp[f"{c}__q90"].to_numpy(dtype=np.float64) for c in comp_names])
                y_l = grp["y"].to_numpy(dtype=np.float64)
                w_local = _prune_and_renormalize(_fit_simplex_pinball(q10_l, q50_l, q90_l, y_l), min_weight)
                w_shrunk = alpha_shrink * w_local + (1.0 - alpha_shrink) * w_global
                w_fb = _prune_and_renormalize(w_shrunk, min_weight)
            fam_buckets.setdefault(str(fam), {})[str(bkt)] = w_fb

        val_df = (
            _align(val_component_forecasts, val_actuals_panel)
            if (val_component_forecasts is not None and val_actuals_panel is not None)
            else train_df
        )

        # Overfit guard: keep per-family weights only if they beat global weights on validation
        kept_fam_buckets: dict[str, dict[str, dict[str, float]]] = {}
        for fam, grp in val_df.groupby("_family", sort=False):
            fam_str = str(fam)
            q10_v = np.column_stack([grp[f"{c}__q10"].to_numpy(dtype=np.float64) for c in comp_names])
            q50_v = np.column_stack([grp[f"{c}__q50"].to_numpy(dtype=np.float64) for c in comp_names])
            q90_v = np.column_stack([grp[f"{c}__q90"].to_numpy(dtype=np.float64) for c in comp_names])
            y_v = grp["y"].to_numpy(dtype=np.float64)

            wql_glob = compute_metrics(
                pd.DataFrame({"y": y_v, "q10": q10_v @ w_global, "q50": q50_v @ w_global, "q90": q90_v @ w_global})
            )["wql"]

            bkts = grp["_bucket"].tolist()
            w_rows = np.array([fam_buckets.get(fam_str, {}).get(b, w_global) for b in bkts], dtype=np.float64)
            p10_f = np.sum(q10_v * w_rows, axis=1)
            p50_f = np.sum(q50_v * w_rows, axis=1)
            p90_f = np.sum(q90_v * w_rows, axis=1)
            wql_fam = compute_metrics(pd.DataFrame({"y": y_v, "q10": p10_f, "q50": p50_f, "q90": p90_f}))["wql"]

            if wql_fam < wql_glob - 1e-12:
                kept_fam_buckets[fam_str] = {
                    b: {c: float(val) for c, val in zip(comp_names, w_arr)}
                    for b, w_arr in fam_buckets[fam_str].items()
                }

        self.family_bucket_weights_ = kept_fam_buckets

        # Best-single-model fallback check on validation
        q10_all = np.column_stack([val_df[f"{c}__q10"].to_numpy(dtype=np.float64) for c in comp_names])
        q50_all = np.column_stack([val_df[f"{c}__q50"].to_numpy(dtype=np.float64) for c in comp_names])
        q90_all = np.column_stack([val_df[f"{c}__q90"].to_numpy(dtype=np.float64) for c in comp_names])
        y_all = val_df["y"].to_numpy(dtype=np.float64)

        w_all_rows = np.array(
            [
                [
                    self.family_bucket_weights_.get(str(f), {}).get(str(b), self.global_weights_).get(c, 0.0)
                    for c in comp_names
                ]
                for f, b in zip(val_df["_family"], val_df["_bucket"])
            ],
            dtype=np.float64,
        )
        ens_wql = compute_metrics(
            pd.DataFrame(
                {
                    "y": y_all,
                    "q10": np.sum(q10_all * w_all_rows, axis=1),
                    "q50": np.sum(q50_all * w_all_rows, axis=1),
                    "q90": np.sum(q90_all * w_all_rows, axis=1),
                }
            )
        )["wql"]

        single_wqls = {
            c: compute_metrics(
                pd.DataFrame(
                    {
                        "y": y_all,
                        "q10": val_df[f"{c}__q10"].to_numpy(dtype=np.float64),
                        "q50": val_df[f"{c}__q50"].to_numpy(dtype=np.float64),
                        "q90": val_df[f"{c}__q90"].to_numpy(dtype=np.float64),
                    }
                )
            )["wql"]
            for c in comp_names
        }
        best_single = min(single_wqls, key=lambda k: single_wqls[k])
        if ens_wql >= single_wqls[best_single] - 1e-12:
            self.fallback_to_single_ = True
            self.used_model_ = best_single
            self.global_weights_ = {c: (1.0 if c == best_single else 0.0) for c in comp_names}
            self.family_bucket_weights_ = {}
        else:
            self.fallback_to_single_ = False
            self.used_model_ = "ensemble_v2"

        return {
            "global_weights": self.global_weights_,
            "family_weights": self.family_bucket_weights_,
            "fallback_to_single": self.fallback_to_single_,
            "used_model": self.used_model_,
        }

    def fit(
        self,
        panel: pd.DataFrame,
        train_end: date,
        component_forecasts: dict[str, pd.DataFrame] | None = None,
    ) -> "EnsembleRouter":
        """Fit per-family ensemble weights using only data with date <= train_end."""
        train_end_ts = pd.Timestamp(train_end)
        work = panel.copy()
        work["_date_ts"] = pd.to_datetime(work["date"])
        train_panel = work[work["_date_ts"] <= train_end_ts].copy()
        if train_panel.empty:
            raise ValueError("No training data available at or before train_end.")

        if component_forecasts is not None:
            filtered = {
                cname: cdf[pd.to_datetime(cdf["date"]) <= train_end_ts].copy()
                for cname, cdf in component_forecasts.items()
            }
            self.fit_weights(filtered, train_panel)
            return self

        if not self.components:
            raise ValueError("Either component_forecasts or components must be provided.")

        cutoffs = [
            train_end_ts.date() - timedelta(days=self.horizon * k)
            for k in range(1, self.lookback_windows + 1)
        ]
        min_d = train_panel["_date_ts"].min().date()
        cutoffs = [c for c in sorted(cutoffs) if c > min_d]
        if not cutoffs:
            cutoffs = [train_end_ts.date() - timedelta(days=self.horizon)]

        gen_forecasts: dict[str, pd.DataFrame] = {}
        for cname, comp in self.components.items():
            frames = [
                comp.predict(train_panel, cutoff=c, horizon=self.horizon)
                for c in cutoffs
            ]
            gen_forecasts[cname] = pd.concat(frames, ignore_index=True)

        self.fit_weights(gen_forecasts, train_panel, cutoffs=cutoffs)
        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
        component_forecasts: dict[str, pd.DataFrame] | None = None,
    ) -> pd.DataFrame:
        """Compute quantile-wise weighted average across components."""
        cutoff_date = pd.Timestamp(cutoff).date()

        if component_forecasts is not None:
            comp_dfs = {}
            for cname, cdf in component_forecasts.items():
                sub = cdf[pd.to_datetime(cdf["cutoff"]).dt.date == cutoff_date].copy()
                if series_ids is not None:
                    sub = sub[sub["series_id"].isin(list(series_ids))]
                comp_dfs[cname] = sub
        elif self.components:
            comp_dfs = {
                cname: comp.predict(
                    panel, cutoff=cutoff_date, horizon=horizon, series_ids=series_ids
                )
                for cname, comp in self.components.items()
            }
        else:
            raise ValueError("Either component_forecasts or components must be provided.")

        comp_names = list(comp_dfs.keys())
        base_keys = comp_dfs[comp_names[0]][["series_id", "cutoff", "date", "horizon_step"]].copy()
        sids = base_keys["series_id"].unique().tolist()
        fam_map = _extract_family_map(panel, sids)
        uniform = {c: 1.0 / len(comp_names) for c in comp_names}

        # Build weight matrix (n_rows, n_comps)
        row_families = base_keys["series_id"].map(fam_map).tolist()
        row_buckets = [horizon_bucket_v2(s) for s in base_keys["horizon_step"].tolist()]
        if self.family_bucket_weights_ or self.global_weights_:
            w_mat = np.array(
                [
                    [
                        self.family_bucket_weights_.get(fam, {}).get(bkt, self.global_weights_).get(c, 0.0)
                        for c in comp_names
                    ]
                    for fam, bkt in zip(row_families, row_buckets)
                ],
                dtype=np.float64,
            )
        else:
            w_mat = np.array(
                [
                    [self.weights.get(fam, uniform).get(c, 0.0) for c in comp_names]
                    for fam in row_families
                ],
                dtype=np.float64,
            )
        row_sums = np.sum(w_mat, axis=1, keepdims=True)
        w_mat = np.where(row_sums > 0, w_mat / np.maximum(row_sums, 1e-12), 1.0 / len(comp_names))

        q10_acc = np.zeros(len(base_keys), dtype=np.float64)
        q50_acc = np.zeros(len(base_keys), dtype=np.float64)
        q90_acc = np.zeros(len(base_keys), dtype=np.float64)
        mean_acc = np.zeros(len(base_keys), dtype=np.float64)

        for idx, cname in enumerate(comp_names):
            cdf = base_keys.merge(
                comp_dfs[cname][["series_id", "horizon_step", "q10", "q50", "q90", "mean"]],
                on=["series_id", "horizon_step"],
                how="left",
            )
            w = w_mat[:, idx]
            q10_acc += w * cdf["q10"].to_numpy(dtype=np.float64)
            q50_acc += w * cdf["q50"].to_numpy(dtype=np.float64)
            q90_acc += w * cdf["q90"].to_numpy(dtype=np.float64)
            m_vals = cdf["mean"].fillna(cdf["q50"]).to_numpy(dtype=np.float64)
            mean_acc += w * m_vals

        q_mat = np.column_stack([q10_acc, q50_acc, q90_acc])
        q_mat = np.clip(q_mat, 0.0, None)
        q_mat = np.sort(q_mat, axis=1)
        mean_arr = np.clip(mean_acc, 0.0, None)

        out = pd.DataFrame(
            {
                "series_id": base_keys["series_id"],
                "cutoff": base_keys["cutoff"],
                "date": base_keys["date"],
                "horizon_step": base_keys["horizon_step"].astype(np.int16),
                "model_name": self.name,
                "model_version": self.version,
                "q10": q_mat[:, 0].astype(np.float32),
                "q50": q_mat[:, 1].astype(np.float32),
                "q90": q_mat[:, 2].astype(np.float32),
                "mean": mean_arr.astype(np.float32),
            }
        )
        validate_forecast_frame(out)
        return out

    def save(self, uri: str) -> None:
        """Persist ensemble artifact, manifest.json, and ensemble_weights.json."""
        super().save(uri)
        target_dir = resolve_uri(uri)
        payload = {
            "weights": self.weights,
            "global_weights": self.global_weights_,
            "family_weights": self.family_bucket_weights_,
            "fallback_to_single": self.fallback_to_single_,
            "used_model": self.used_model_,
            "temperature": self.temperature,
            "lookback_windows": self.lookback_windows,
            "component_versions": self.component_versions,
        }
        (target_dir / WEIGHTS_FILENAME).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, uri: str) -> "EnsembleRouter":
        """Load ensemble artifact and restore weights/metadata from ensemble_weights.json."""
        obj = super().load(uri)
        target_dir = resolve_uri(uri)
        weights_path = target_dir / WEIGHTS_FILENAME
        if weights_path.exists():
            payload = json.loads(weights_path.read_text(encoding="utf-8"))
            obj.weights = payload.get("weights", {})
            obj.global_weights_ = payload.get("global_weights", {})
            obj.family_bucket_weights_ = payload.get("family_weights", {})
            obj.fallback_to_single_ = bool(payload.get("fallback_to_single", False))
            obj.used_model_ = payload.get("used_model")
            obj.temperature = float(payload.get("temperature", obj.temperature))
            obj.lookback_windows = int(payload.get("lookback_windows", obj.lookback_windows))
            obj.component_versions = payload.get("component_versions", {})
        return obj  # type: ignore[return-value]


__all__ = ["EnsembleRouter", "WEIGHTS_FILENAME"]
