import numpy as np
import pandas as pd


def seasonal_naive_forecast(
    history_df: pd.DataFrame,
    horizon: int = 16,
    season_length: int = 7,
) -> pd.DataFrame:
    """
    Produce seasonal naive quantile forecasts (q10, q50, q90) for each
    (store_nbr, family) series in history_df.
    """
    df = history_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values(["store_nbr", "family", "date"])

    rows = []
    for (store_nbr, family), grp in df.groupby(["store_nbr", "family"], sort=False):
        vals = grp["sales"].to_numpy(dtype=float)
        last_date = grp["date"].max()
        std = float(np.std(vals[-max(season_length * 2, 7):])) if len(vals) > 1 else 0.0
        for h in range(1, horizon + 1):
            idx = len(vals) - season_length + ((h - 1) % season_length)
            point = float(vals[idx]) if idx >= 0 and len(vals) > 0 else float(vals[-1])
            q50 = max(0.0, point)
            q10 = max(0.0, q50 - 1.2816 * std)
            q90 = max(q50, q50 + 1.2816 * std)
            rows.append({
                "store_nbr": int(store_nbr),
                "family": str(family),
                "date": last_date + pd.Timedelta(days=h),
                "q10": q10,
                "q50": q50,
                "q90": q90,
            })
    return pd.DataFrame(rows)
