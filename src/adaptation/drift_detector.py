from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Sequence
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


@dataclass
class DriftReport:
    drift_detected: bool
    severity: str  # "Normal" | "Warning" | "Drift Detected"
    adwin_triggered: bool
    page_hinkley_triggered: bool
    rolling_wape_triggered: bool
    covariate_psi_max: float
    drifted_features: List[str] = field(default_factory=list)
    psi_by_feature: Dict[str, float] = field(default_factory=dict)
    ks_pvalues: Dict[str, float] = field(default_factory=dict)
    trigger_dates: List[str] = field(default_factory=list)
    reason: str = "Within normal operating thresholds"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_psi(baseline: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    base = np.asarray(baseline, dtype=float)
    curr = np.asarray(current, dtype=float)
    base = base[~np.isnan(base)]
    curr = curr[~np.isnan(curr)]
    if len(base) < 5 or len(curr) < 5 or np.std(base) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(base, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    base_counts = np.histogram(base, bins=edges)[0] / len(base)
    curr_counts = np.histogram(curr, bins=edges)[0] / len(curr)

    eps = 1e-6
    base_pct = np.clip(base_counts, eps, None)
    curr_pct = np.clip(curr_counts, eps, None)
    return float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))


class MultiSignalDriftDetector:
    """
    Combines concept/error drift (ADWIN + Page-Hinkley + rolling WAPE ratio)
    with market-trend covariate drift (PSI + KS test).
    """

    def __init__(
        self,
        adwin_delta: float = 0.002,
        wape_spike_ratio: float = 1.25,
        psi_threshold: float = 0.20,
        ks_alpha: float = 0.01,
    ):
        self.adwin_delta = adwin_delta
        self.wape_spike_ratio = wape_spike_ratio
        self.psi_threshold = psi_threshold
        self.ks_alpha = ks_alpha

    def evaluate(
        self,
        daily_metrics_df: pd.DataFrame,
        baseline_features_df: pd.DataFrame | None = None,
        current_features_df: pd.DataFrame | None = None,
        monitor_columns: Sequence[str] = (
            "onpromotion",
            "dcoilwtico",
            "weather_temp_anomaly_lag1",
            "weather_precip_sum_lag1",
            "news_tone_lag1",
            "search_interest_lag1",
        ),
    ) -> DriftReport:
        from river.drift import ADWIN, PageHinkley

        adwin = ADWIN(delta=self.adwin_delta)
        ph = PageHinkley(min_instances=5, delta=0.005, threshold=20.0)

        adwin_triggered = False
        ph_triggered = False
        trigger_dates: List[str] = []

        ordered = daily_metrics_df.sort_values("date").reset_index(drop=True)
        wape_col = "wape" if "wape" in ordered.columns else "WAPE"
        mae_col = "mae" if "mae" in ordered.columns else "MAE"

        for row in ordered.itertuples(index=False):
            val = float(getattr(row, wape_col))
            adwin.update(val)
            ph.update(val)
            dt_str = str(getattr(row, "date"))[:10]
            if adwin.drift_detected:
                adwin_triggered = True
                if dt_str not in trigger_dates:
                    trigger_dates.append(dt_str)
            if ph.drift_detected:
                ph_triggered = True
                if dt_str not in trigger_dates:
                    trigger_dates.append(dt_str)

        rolling_wape_triggered = False
        if len(ordered) >= 6:
            baseline_wape = float(ordered[wape_col].iloc[: max(3, len(ordered) // 2)].mean())
            recent_wape = float(ordered[wape_col].iloc[-3:].mean())
            if baseline_wape > 0 and recent_wape >= baseline_wape * self.wape_spike_ratio:
                rolling_wape_triggered = True
                last_dt = str(ordered["date"].iloc[-1])[:10]
                if last_dt not in trigger_dates:
                    trigger_dates.append(last_dt)

        psi_by_feature: Dict[str, float] = {}
        ks_pvalues: Dict[str, float] = {}
        drifted_features: List[str] = []

        if baseline_features_df is not None and current_features_df is not None:
            for col in monitor_columns:
                if col in baseline_features_df.columns and col in current_features_df.columns:
                    b = pd.to_numeric(baseline_features_df[col], errors="coerce").dropna().to_numpy()
                    c = pd.to_numeric(current_features_df[col], errors="coerce").dropna().to_numpy()
                    psi = compute_psi(b, c)
                    psi_by_feature[col] = round(psi, 4)
                    pval = 1.0
                    if len(b) >= 5 and len(c) >= 5:
                        pval = float(ks_2samp(b, c).pvalue)
                    ks_pvalues[col] = round(pval, 6)
                    if psi >= self.psi_threshold or (psi >= 0.10 and pval < self.ks_alpha):
                        drifted_features.append(col)

        max_psi = max(psi_by_feature.values()) if psi_by_feature else 0.0
        error_drift = adwin_triggered or ph_triggered or rolling_wape_triggered
        cov_drift = len(drifted_features) > 0

        if error_drift and cov_drift:
            severity = "Drift Detected"
            reason = f"Error drift ({'ADWIN' if adwin_triggered else 'Rolling WAPE/PH'}) + Covariate drift ({', '.join(drifted_features)})"
        elif error_drift:
            severity = "Drift Detected"
            reasons = []
            if adwin_triggered:
                reasons.append("ADWIN error shift")
            if ph_triggered:
                reasons.append("Page-Hinkley error shift")
            if rolling_wape_triggered:
                reasons.append("3-day rolling WAPE deterioration")
            reason = " + ".join(reasons)
        elif cov_drift:
            severity = "Warning"
            reason = f"Market-trend covariate shift detected (PSI={max_psi:.3f} on {', '.join(drifted_features)})"
        else:
            severity = "Normal"
            reason = "Error stream and covariate distributions stable"

        return DriftReport(
            drift_detected=error_drift or max_psi >= self.psi_threshold,
            severity=severity,
            adwin_triggered=adwin_triggered,
            page_hinkley_triggered=ph_triggered,
            rolling_wape_triggered=rolling_wape_triggered,
            covariate_psi_max=round(max_psi, 4),
            drifted_features=drifted_features,
            psi_by_feature=psi_by_feature,
            ks_pvalues=ks_pvalues,
            trigger_dates=trigger_dates,
            reason=reason,
        )
