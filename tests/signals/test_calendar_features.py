"""Tests for known-future calendar & closed-day features (B6.2)."""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.signals.calendar_features import build_calendar_features, infer_closed_month_days


def test_infer_closed_month_days_requires_every_year() -> None:
    # 20 stores across 2015 and 2016; Dec 25 and Jan 1 are absent in BOTH years,
    # whereas Mar 15 is absent only in 2015.
    rows = [{"store_nbr": s, "date": date(2014, 12, 31)} for s in range(1, 21)]
    for y in (2015, 2016):
        for d in pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D").date:
            if (d.month, d.day) in {(1, 1), (12, 25)}:
                continue
            if d == date(2015, 3, 15):
                continue
            for s in range(1, 21):
                rows.append({"store_nbr": s, "date": d})

    df = pd.DataFrame(rows)
    closed = infer_closed_month_days(df, threshold=0.95)
    assert closed == [(1, 1), (12, 25)]


def test_build_calendar_features_values_and_dtypes() -> None:
    dates = [date(2016, 12, 24), date(2016, 12, 25), date(2016, 12, 31), date(2017, 1, 10)]
    hols = {date(2016, 12, 25), date(2017, 1, 1)}
    cal = build_calendar_features(dates, hols, [(1, 1), (12, 25)])

    assert cal.loc[0, "is_dec24"] == 1
    assert cal.loc[0, "is_closed_future"] == 0
    assert cal.loc[0, "days_to_holiday"] == 1
    assert cal.loc[1, "is_closed_future"] == 1
    assert cal.loc[1, "days_to_holiday"] == 0
    assert cal.loc[2, "is_dec31"] == 1
    assert cal.loc[2, "holiday_window"] == 1
    assert cal.loc[3, "holiday_window"] == 0
    assert cal.loc[3, "days_since_holiday"] == 9
