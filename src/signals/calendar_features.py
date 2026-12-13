"""Known-future calendar, closed-day inference, and holiday-distance features (B6.2)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Iterable

import numpy as np
import pandas as pd


def infer_closed_month_days(
    df: pd.DataFrame,
    *,
    store_col: str = "store_nbr",
    date_col: str = "date",
    threshold: float = 0.95,
) -> list[tuple[int, int]]:
    """Infer recurring (month, day) pairs where >= threshold of stores are absent in every year."""
    if df.empty:
        return []
    dates = pd.to_datetime(df[date_col]).dt.date
    stores = df[store_col]
    n_stores = int(stores.nunique())
    if n_stores == 0:
        return []

    work = pd.DataFrame({"_d": dates, "_s": stores})
    years = sorted({d.year for d in dates})
    counts = work.groupby("_d")["_s"].nunique().to_dict()

    min_d, max_d = min(dates), max(dates)
    all_dates = pd.date_range(min_d, max_d, freq="D").date
    by_md: dict[tuple[int, int], list[float]] = {}
    for d in all_dates:
        present = counts.get(d, 0)
        absent_frac = 1.0 - (present / n_stores)
        by_md.setdefault((d.month, d.day), []).append(absent_frac)

    closed: list[tuple[int, int]] = []
    for md, fracs in sorted(by_md.items()):
        if len(fracs) >= min(2, len(years)) and all(f >= threshold for f in fracs):
            closed.append(md)
    return closed


def build_calendar_features(
    dates: Iterable[date],
    national_holiday_dates: set[date],
    closed_month_days: list[tuple[int, int]],
) -> pd.DataFrame:
    """Build strictly known-future calendar & holiday-distance features for a date sequence."""
    unique_dates = sorted(set(pd.to_datetime(list(dates)).date))
    closed_set = set(closed_month_days)
    sorted_hols = sorted(national_holiday_dates)

    # Anchor dates for holiday_window: within 3 days of Dec 24, Dec 25, Dec 31, Jan 1
    years = sorted({d.year for d in unique_dates})
    anchors: set[date] = set()
    for y in range(min(years) - 1, max(years) + 2):
        for m, day in ((1, 1), (12, 24), (12, 25), (12, 31)):
            anchors.add(date(y, m, day))

    rows: list[dict[str, object]] = []
    for d in unique_dates:
        is_closed_fut = 1 if (d.month, d.day) in closed_set else 0

        # Distance to next / previous national holiday (capped 0..365)
        days_to = 365
        days_since = 365
        for h in sorted_hols:
            if h >= d:
                days_to = min(365, (h - d).days)
                break
        for h in reversed(sorted_hols):
            if h <= d:
                days_since = min(365, (d - h).days)
                break

        in_win = 1 if any(abs((d - a).days) <= 3 for a in anchors) else 0
        rows.append(
            {
                "date": d,
                "is_closed_future": np.int8(is_closed_fut),
                "days_to_holiday": np.int16(days_to),
                "days_since_holiday": np.int16(days_since),
                "holiday_window": np.int8(in_win),
                "is_dec24": np.int8(1 if (d.month == 12 and d.day == 24) else 0),
                "is_dec31": np.int8(1 if (d.month == 12 and d.day == 31) else 0),
            }
        )

    out = pd.DataFrame(rows)
    out["is_closed_future"] = out["is_closed_future"].astype("int8")
    out["days_to_holiday"] = out["days_to_holiday"].astype("int16")
    out["days_since_holiday"] = out["days_since_holiday"].astype("int16")
    out["holiday_window"] = out["holiday_window"].astype("int8")
    out["is_dec24"] = out["is_dec24"].astype("int8")
    out["is_dec31"] = out["is_dec31"].astype("int8")
    return out
