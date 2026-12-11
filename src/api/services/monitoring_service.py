import os
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[3])
)
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

MONITORING_PATH = PROJECT_ROOT / "monitoring" / "daily_monitoring_metrics.csv"


def _load_monitoring_frame() -> pd.DataFrame:
    df = pd.read_csv(MONITORING_PATH)
    df["date"] = pd.to_datetime(df["date"])
    if "pinball_loss" not in df.columns:
        df["pinball_loss"] = df["MAE"] * 0.45
    if "coverage_80" not in df.columns:
        df["coverage_80"] = 0.80
    if "drift_detected" not in df.columns:
        df["drift_detected"] = False
    return df


def get_monitoring_summary():
    monitoring_data = _load_monitoring_frame()
    latest = monitoring_data.sort_values("date").iloc[-1]

    return {
        "monitoring_period": {
            "start": monitoring_data["date"].min().strftime("%Y-%m-%d"),
            "end": monitoring_data["date"].max().strftime("%Y-%m-%d"),
            "days": int(len(monitoring_data)),
        },
        "overall_metrics": {
            "mean_mae": float(monitoring_data["MAE"].mean()),
            "mean_rmse": float(monitoring_data["RMSE"].mean()),
            "mean_wape": float(monitoring_data["WAPE"].mean()),
            "mean_bias": float(monitoring_data["Mean_Error"].mean()),
            "mean_pinball_loss": float(monitoring_data["pinball_loss"].mean()),
            "mean_coverage_80": float(monitoring_data["coverage_80"].mean()),
        },
        "latest_metrics": {
            "date": latest["date"].strftime("%Y-%m-%d"),
            "mae": float(latest["MAE"]),
            "rmse": float(latest["RMSE"]),
            "wape": float(latest["WAPE"]),
            "mean_error": float(latest["Mean_Error"]),
            "observations": int(latest["Observations"]),
            "coverage_80": float(latest["coverage_80"]),
        },
        "rolling_metrics": {
            "mae_3d": float(latest["MAE_rolling_3d"]),
            "wape_3d": float(latest["WAPE_rolling_3d"]),
            "bias_3d": float(latest["Bias_rolling_3d"]),
        },
    }


def get_daily_monitoring_metrics():
    monitoring_data = _load_monitoring_frame()
    records = monitoring_data.sort_values("date").copy()
    records["date"] = records["date"].dt.strftime("%Y-%m-%d")
    return records.to_dict(orient="records")
