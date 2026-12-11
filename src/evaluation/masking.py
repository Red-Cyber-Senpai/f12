import pandas as pd


def mask_future_panel(
    panel_df: pd.DataFrame,
    cutoff_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Return only rows with date <= cutoff_date to prevent look-ahead leakage."""
    df = panel_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    cutoff = pd.to_datetime(cutoff_date).normalize()
    return df[df["date"] <= cutoff].copy()
