import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from src.signals.providers import (
    ECUADOR_CITY_COORDS,
    GDELTNewsMacroProvider,
    GoogleTrendsProvider,
    OpenMeteoWeatherProvider,
    SocialSignalProvider,
)

PROJECT_ROOT = Path(
    os.environ.get("F12_PROJECT_ROOT", Path(__file__).resolve().parents[2])
)

SIGNALS_PARQUET = PROJECT_ROOT / "data" / "processed" / "external_signals_daily.parquet"
SIGNALS_META = PROJECT_ROOT / "data" / "processed" / "external_signals_metadata.json"


def build_lagged_external_features(
    weather_df: pd.DataFrame,
    news_df: pd.DataFrame,
    trends_df: pd.DataFrame,
    social_df: Optional[pd.DataFrame] = None,
    start_date: str = "2013-01-01",
    end_date: str = "2017-08-15",
) -> pd.DataFrame:
    """
    Build strictly causal (t-1 lagged) external signals keyed by (date, city).
    Prevents look-ahead leakage into demand forecasts.
    """
    dates = pd.date_range(start_date, end_date, freq="D")
    cities = sorted(ECUADOR_CITY_COORDS.keys())
    grid = pd.MultiIndex.from_product([dates, cities], names=["date", "city"]).to_frame(
        index=False
    )

    if weather_df is not None and not weather_df.empty:
        w = weather_df.copy()
        w["date"] = pd.to_datetime(w["date"]).dt.normalize()
        w = w.sort_values(["city", "date"])
        grp = w.groupby("city", observed=True)
        w["weather_temp_rolling_30d"] = grp["weather_temp_mean"].transform(
            lambda s: s.rolling(30, min_periods=1).mean()
        )
        w["weather_temp_anomaly"] = w["weather_temp_mean"] - w["weather_temp_rolling_30d"]
        w["weather_heavy_rain"] = (w["weather_precip_sum"].fillna(0.0) >= 10.0).astype(int)

        # Strictly t-1 lagged weather features
        w["weather_temp_mean_lag1"] = grp["weather_temp_mean"].shift(1)
        w["weather_precip_sum_lag1"] = grp["weather_precip_sum"].shift(1)
        w["weather_wind_max_lag1"] = grp["weather_wind_max"].shift(1)
        w["weather_temp_anomaly_lag1"] = grp["weather_temp_anomaly"].shift(1)
        w["weather_heavy_rain_lag1"] = grp["weather_heavy_rain"].shift(1)

        keep_w = [
            "date",
            "city",
            "weather_temp_mean_lag1",
            "weather_precip_sum_lag1",
            "weather_wind_max_lag1",
            "weather_temp_anomaly_lag1",
            "weather_heavy_rain_lag1",
        ]
        grid = grid.merge(w[keep_w], on=["date", "city"], how="left")
    else:
        for col in [
            "weather_temp_mean_lag1",
            "weather_precip_sum_lag1",
            "weather_wind_max_lag1",
            "weather_temp_anomaly_lag1",
            "weather_heavy_rain_lag1",
        ]:
            grid[col] = 0.0

    # National daily signals (lagged by 1 day)
    national = pd.DataFrame({"date": dates})
    if news_df is not None and not news_df.empty:
        n = news_df.copy()
        n["date"] = pd.to_datetime(n["date"]).dt.normalize()
        n = n.sort_values("date")
        n["news_volume_lag1"] = pd.to_numeric(n["news_volume"], errors="coerce").shift(1)
        n["news_tone_lag1"] = pd.to_numeric(n["news_tone"], errors="coerce").shift(1)
        national = national.merge(
            n[["date", "news_volume_lag1", "news_tone_lag1"]], on="date", how="left"
        )
    else:
        national["news_volume_lag1"] = 0.0
        national["news_tone_lag1"] = 0.0

    if trends_df is not None and not trends_df.empty:
        t = trends_df.copy()
        t["date"] = pd.to_datetime(t["date"]).dt.normalize()
        t = t.sort_values("date")
        t["search_interest_lag1"] = pd.to_numeric(
            t["search_interest_index"], errors="coerce"
        ).shift(1)
        national = national.merge(
            t[["date", "search_interest_lag1"]], on="date", how="left"
        )
    else:
        national["search_interest_lag1"] = 0.0

    if social_df is not None and not social_df.empty:
        s = social_df.copy()
        s["date"] = pd.to_datetime(s["date"]).dt.normalize()
        s = s.sort_values("date")
        s["social_sentiment_lag1"] = pd.to_numeric(
            s.get("social_sentiment"), errors="coerce"
        ).shift(1)
        s["social_mentions_lag1"] = pd.to_numeric(
            s.get("social_mentions"), errors="coerce"
        ).shift(1)
        national = national.merge(
            s[["date", "social_sentiment_lag1", "social_mentions_lag1"]],
            on="date",
            how="left",
        )
    else:
        national["social_sentiment_lag1"] = 0.0
        national["social_mentions_lag1"] = 0.0

    merged = grid.merge(national, on="date", how="left")
    numeric_cols = [c for c in merged.columns if c not in ("date", "city")]
    merged[numeric_cols] = merged[numeric_cols].fillna(0.0).astype("float32")
    return merged


def load_or_build_external_signals(
    start_date: str = "2013-01-01",
    end_date: str = "2017-08-15",
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if SIGNALS_PARQUET.exists() and SIGNALS_META.exists() and not force_refresh:
        df = pd.read_parquet(SIGNALS_PARQUET)
        df["date"] = pd.to_datetime(df["date"])
        with open(SIGNALS_META, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return df, meta

    weather_provider = OpenMeteoWeatherProvider()
    news_provider = GDELTNewsMacroProvider()
    trends_provider = GoogleTrendsProvider()
    social_provider = SocialSignalProvider()

    weather_df, weather_meta = weather_provider.fetch(
        start_date, end_date, force_refresh=force_refresh
    )
    news_df, news_meta = news_provider.fetch(
        start_date, end_date, force_refresh=force_refresh
    )
    trends_df, trends_meta = trends_provider.fetch(
        start_date, end_date, force_refresh=force_refresh
    )
    social_df, social_meta = social_provider.fetch(
        start_date, end_date, force_refresh=force_refresh
    )

    signals_df = build_lagged_external_features(
        weather_df=weather_df,
        news_df=news_df,
        trends_df=trends_df,
        social_df=social_df,
        start_date=start_date,
        end_date=end_date,
    )

    SIGNALS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    signals_df.to_parquet(SIGNALS_PARQUET, index=False)

    meta = {
        "start_date": start_date,
        "end_date": end_date,
        "rows": int(len(signals_df)),
        "leakage_policy": "strict_t_minus_1_lag",
        "providers": {
            "weather": weather_meta.to_dict(),
            "news_macro": news_meta.to_dict(),
            "search_trends": trends_meta.to_dict(),
            "social": social_meta.to_dict(),
        },
    }
    with open(SIGNALS_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return signals_df, meta


def build_unified_panel(
    sales_df: pd.DataFrame,
    stores_df: Optional[pd.DataFrame] = None,
    oil_df: Optional[pd.DataFrame] = None,
    holidays_df: Optional[pd.DataFrame] = None,
    transactions_df: Optional[pd.DataFrame] = None,
    external_signals_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Combine aggregated daily (store_nbr, family, date) sales with store metadata,
    oil prices, holidays, transactions, and optional lagged external signals.
    Handles missing values, date alignment, duplicate records, and unavailable sources.
    """
    panel = sales_df.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.drop_duplicates(subset=["store_nbr", "family", "date"])

    if stores_df is not None and not stores_df.empty:
        stores = stores_df.drop_duplicates(subset=["store_nbr"])
        panel = panel.merge(stores, on="store_nbr", how="left")
    if "city" not in panel.columns:
        panel["city"] = "Quito"

    if oil_df is not None and not oil_df.empty:
        oil = oil_df.copy()
        oil["date"] = pd.to_datetime(oil["date"]).dt.normalize()
        oil = oil.drop_duplicates(subset=["date"]).sort_values("date")
        oil["dcoilwtico"] = pd.to_numeric(oil["dcoilwtico"], errors="coerce").ffill().bfill()
        panel = panel.merge(oil[["date", "dcoilwtico"]], on="date", how="left")
        panel["dcoilwtico"] = panel["dcoilwtico"].ffill().bfill().fillna(0.0)
    else:
        panel["dcoilwtico"] = 0.0

    if holidays_df is not None and not holidays_df.empty:
        hol = holidays_df.copy()
        hol["date"] = pd.to_datetime(hol["date"]).dt.normalize()
        if "transferred" in hol.columns:
            hol = hol[hol["transferred"].astype(str).str.lower() != "true"]
        hol_dates = hol[["date"]].drop_duplicates().assign(is_holiday=1)
        panel = panel.merge(hol_dates, on="date", how="left")
        panel["is_holiday"] = panel["is_holiday"].fillna(0).astype("int8")
    else:
        panel["is_holiday"] = 0

    if transactions_df is not None and not transactions_df.empty:
        tx = transactions_df.copy()
        tx["date"] = pd.to_datetime(tx["date"]).dt.normalize()
        tx = tx.drop_duplicates(subset=["date", "store_nbr"])
        panel = panel.merge(tx[["date", "store_nbr", "transactions"]], on=["date", "store_nbr"], how="left")
        panel["transactions"] = pd.to_numeric(panel["transactions"], errors="coerce").fillna(0.0)
    else:
        panel["transactions"] = 0.0

    if external_signals_df is not None and not external_signals_df.empty:
        ext = external_signals_df.copy()
        ext["date"] = pd.to_datetime(ext["date"]).dt.normalize()
        ext = ext.drop_duplicates(subset=["date", "city"])
        panel = panel.merge(ext, on=["date", "city"], how="left")

    return panel.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
