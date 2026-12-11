from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.adaptation.drift_detector import MultiSignalDriftDetector, compute_psi
from src.db.models import Base
from src.db.repository import F12Repository
from src.forecasting.base import QuantileForecast
from src.forecasting.conformal_calibrator import ConformalCalibrator, pinball_loss
from src.forecasting.ensemble_router import EnsembleRouter
from src.forecasting.residual_adapter import CovariateResidualAdapter
from src.signals.external_signals_pipeline import build_lagged_external_features


def test_conformal_calibrator_coverage_and_monotonicity():
    rng = np.random.default_rng(7)
    y_true = 100.0 + rng.normal(0, 15, size=200)
    raw_q50 = np.full(200, 100.0)
    raw_q10 = np.full(200, 95.0)
    raw_q90 = np.full(200, 105.0)

    cal = ConformalCalibrator(target_coverage=0.80).fit(y_true, raw_q10, raw_q90)
    assert cal.empirical_coverage_after >= 0.78

    lo, med, hi = cal.calibrate([90.0, 95.0], [100.0, 100.0], [105.0, 105.0])
    assert np.all(lo <= med)
    assert np.all(med <= hi)
    assert pinball_loss([10.0], [10.0], 0.5) == 0.0


def test_covariate_residual_adapter():
    df = pd.DataFrame({
        "onpromotion": [0, 1, 0, 1, 0, 1],
        "day_of_week": [1, 5, 2, 6, 3, 5],
        "is_weekend": [0, 1, 0, 1, 0, 1],
        "has_holiday": [0, 1, 0, 0, 0, 1],
        "weather_temp_anomaly_lag1": [0.0, 2.5, -0.5, 1.8, 0.1, 2.0],
    })
    residuals = np.array([0.0, 25.0, -1.0, 20.0, 1.0, 26.0])
    adapter = CovariateResidualAdapter(alpha=0.1).fit(df, residuals)
    adj = adapter.predict_adjustment(df)
    assert adj[1] > adj[0]
    contribs = adapter.feature_contributions(df.iloc[[1]])
    assert "onpromotion" in contribs


def test_drift_detector_detects_error_and_covariate_shift():
    stable = pd.DataFrame({
        "date": pd.date_range("2017-07-01", periods=20, freq="D").strftime("%Y-%m-%d"),
        "wape": [11.0 + (i % 2) * 0.5 for i in range(20)],
        "mae": [40.0] * 20,
    })
    shifted = pd.DataFrame({
        "date": pd.date_range("2017-07-01", periods=24, freq="D").strftime("%Y-%m-%d"),
        "wape": [10.0] * 12 + [28.0] * 12,
        "mae": [35.0] * 12 + [95.0] * 12,
    })
    base_feat = pd.DataFrame({"dcoilwtico": np.linspace(45, 50, 100)})
    curr_feat = pd.DataFrame({"dcoilwtico": np.linspace(75, 85, 100)})

    det = MultiSignalDriftDetector(adwin_delta=0.05)
    rep_ok = det.evaluate(stable, base_feat, base_feat)
    assert rep_ok.severity == "Normal"

    rep_drift = det.evaluate(shifted, base_feat, curr_feat)
    assert rep_drift.drift_detected is True
    assert rep_drift.covariate_psi_max > 0.2
    assert compute_psi(base_feat["dcoilwtico"], curr_feat["dcoilwtico"]) > 0.2


def test_external_signals_zero_leakage():
    w_df = pd.DataFrame({
        "date": ["2017-08-01", "2017-08-02"],
        "city": ["Quito", "Quito"],
        "weather_temp_mean": [15.0, 99.0],
        "weather_precip_sum": [1.0, 50.0],
        "weather_wind_max": [10.0, 30.0],
    })
    out = build_lagged_external_features(
        weather_df=w_df,
        news_df=pd.DataFrame(),
        trends_df=pd.DataFrame(),
        start_date="2017-08-01",
        end_date="2017-08-02",
    )
    q_aug1 = out[(out["city"] == "Quito") & (out["date"] == "2017-08-01")].iloc[0]
    q_aug2 = out[(out["city"] == "Quito") & (out["date"] == "2017-08-02")].iloc[0]
    # Day 2's 99.0 temp must NOT appear on Day 1 or Day 2's lag1 (only Day 1's 15.0 appears on Day 2)
    assert float(q_aug1["weather_temp_mean_lag1"]) == 0.0
    assert float(q_aug2["weather_temp_mean_lag1"]) == 15.0


def test_ensemble_router_quantile_blending():
    class MockForecaster:
        def __init__(self, model_id, base):
            self.model_id = model_id
            self.base = base

        def predict_quantiles(self, series_df, store_nbr, family, start_date, horizon=16, onpromotion=0, external_signals=None):
            dates = pd.date_range(start_date, periods=horizon, freq="D").strftime("%Y-%m-%d").tolist()
            return QuantileForecast(
                store_nbr=store_nbr,
                family=family,
                horizon_dates=dates,
                point=[self.base] * horizon,
                q10=[self.base - 2.0] * horizon,
                q50=[self.base] * horizon,
                q90=[self.base + 3.0] * horizon,
                model_id=self.model_id,
            )

    df = pd.DataFrame({
        "date": pd.date_range("2017-07-01", periods=35, freq="D"),
        "store_nbr": [1] * 35,
        "family": ["AUTOMOTIVE"] * 35,
        "city": ["Quito"] * 35,
        "unit_sales": [10.0] * 35,
    })
    router = EnsembleRouter(
        forecasters={"timesfm": MockForecaster("timesfm_2p5", 10.0), "chronos": MockForecaster("chronos_bolt", 20.0)},
        weights={"timesfm": 0.5, "chronos": 0.5},
    )
    fc = router.predict(df, 1, "AUTOMOTIVE", "2017-08-16", horizon=3, model_name="ensemble")
    assert len(fc.q50) == 3
    assert fc.q50[0] == 15.0
    assert fc.q10[0] <= fc.q50[0] <= fc.q90[0]


def test_db_repository_roundtrip(tmp_path):
    db_file = tmp_path / "test_f12.db"
    eng = create_engine(f"sqlite:///{db_file}", future=True)
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(bind=eng, future=True)
    repo = F12Repository(session_factory=Session)

    repo.upsert_series_catalog([{
        "store_nbr": 1,
        "family": "AUTOMOTIVE",
        "city": "Quito",
        "state": "Pichincha",
        "cluster": 13,
        "store_type": "D",
        "total_rows": 1688,
        "active_90d": True,
        "last_sale_date": "2017-08-15",
    }])
    cat = repo.get_catalog()
    assert len(cat) == 1 and cat[0]["family"] == "AUTOMOTIVE"

    repo.log_adaptation_event({
        "event_date": "2017-08-15",
        "trigger_type": "Drift",
        "trigger_reason": "ADWIN shift",
        "incumbent_model": "v1",
        "candidate_model": "v2",
        "incumbent_wape": 14.8,
        "candidate_wape": 13.7,
        "incumbent_mae": 76.6,
        "candidate_mae": 70.7,
        "decision": "Auto-Promoted",
        "promoted": True,
        "auto_mode": True,
    })
    events = repo.get_adaptation_events()
    assert len(events) == 1 and events[0]["promoted"] is True
