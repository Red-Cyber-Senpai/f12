"""Per-family softmax-weighted ensemble router (A2.3)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.contracts.forecasting import Forecaster, HORIZON, validate_forecast_frame
from src.forecasting.base import BaseForecaster, resolve_uri

WEIGHTS_FILENAME = "ensemble_weights.json"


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
            obj.temperature = float(payload.get("temperature", obj.temperature))
            obj.lookback_windows = int(payload.get("lookback_windows", obj.lookback_windows))
            obj.component_versions = payload.get("component_versions", {})
        return obj  # type: ignore[return-value]


__all__ = ["EnsembleRouter", "WEIGHTS_FILENAME"]
