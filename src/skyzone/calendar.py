"""Everything about a date that is known in advance.

School dates come from the published calendars of the two districts around the
park: District 54 (elementary and middle) and District 211 (high school).
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

SCHOOL_YEARS: dict[str, list[tuple[str, str]]] = {
    "d54": [("2024-08-15", "2025-05-29"), ("2025-08-14", "2026-05-26")],
    "d211": [("2024-08-12", "2025-05-23"), ("2025-08-11", "2026-06-01")],
}

SCHOOL_BREAKS: dict[str, list[tuple[str, str]]] = {
    "d54": [
        ("2024-11-25", "2024-11-29"),
        ("2024-12-23", "2025-01-03"),
        ("2025-03-24", "2025-04-01"),
        ("2025-11-24", "2025-11-28"),
        ("2025-12-22", "2026-01-02"),
        ("2026-03-23", "2026-03-27"),
    ],
    "d211": [
        ("2024-11-27", "2024-11-29"),
        ("2024-12-23", "2025-01-03"),
        ("2025-03-24", "2025-03-28"),
        ("2025-11-26", "2025-11-28"),
        ("2025-12-22", "2026-01-02"),
        ("2026-03-23", "2026-03-27"),
    ],
}

EASTER = ["2025-04-20", "2026-04-05"]
MOTHERS_DAY = ["2025-05-11", "2026-05-10"]

FIRST_DAY = pd.Timestamp("2024-08-15")
LAST_DAY = pd.Timestamp("2026-08-09")
MAX_BREAK_DISTANCE = 30

FEATURES = [
    "day_of_week",
    "is_weekend",
    "is_friday",
    "month",
    "day_of_year",
    "d54_in_session",
    "d211_in_session",
    "any_school_in_session",
    "is_school_break",
    "is_summer_break",
    "is_holiday",
    "days_until_holiday",
    "days_since_holiday",
    "is_long_weekend",
    "is_easter",
    "is_mothers_day",
    "days_until_break",
    "days_after_break",
]


def _within(dates: pd.DatetimeIndex, periods: list[tuple[str, str]]) -> np.ndarray:
    inside = np.zeros(len(dates), dtype=bool)
    for start, end in periods:
        inside |= (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    return inside


def _days_to(dates: pd.DatetimeIndex, events: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Days until the next event and since the last one (0 on the day itself)."""
    days = dates.to_numpy().astype("datetime64[D]").astype(int)
    marks = events.to_numpy().astype("datetime64[D]").astype(int)
    ahead = np.searchsorted(marks, days, side="left")
    behind = np.searchsorted(marks, days, side="right") - 1
    until = np.where(ahead < len(marks), marks[np.minimum(ahead, len(marks) - 1)] - days, 365)
    since = np.where(behind >= 0, days - marks[np.maximum(behind, 0)], 365)
    return until, since


def build_calendar(dates: pd.DatetimeIndex | pd.Series | list) -> pd.DataFrame:
    """Describe each date using only facts that are known ahead of time.

    Raises ValueError for dates outside the loaded school calendars, because a
    missing school break would quietly look like an ordinary week.
    """
    days = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if len(days) and (days.min() < FIRST_DAY or days.max() > LAST_DAY):
        raise ValueError(
            f"School calendars cover {FIRST_DAY:%Y-%m-%d} to {LAST_DAY:%Y-%m-%d}. "
            "Add newer school dates in skyzone/calendar.py to go further."
        )
    weekday = days.day_of_week
    official = holidays.country_holidays("US", subdiv="IL", years=range(2024, 2028))
    names = {pd.Timestamp(day): name for day, name in official.items()}
    holiday_dates = pd.DatetimeIndex(sorted(names))
    is_holiday = days.isin(holiday_dates)
    in_break = _within(days, SCHOOL_BREAKS["d54"]) | _within(days, SCHOOL_BREAKS["d211"])
    in_session = {
        district: _within(days, SCHOOL_YEARS[district])
        & (weekday < 5)
        & ~_within(days, SCHOOL_BREAKS[district])
        for district in SCHOOL_YEARS
    }
    any_school = in_session["d54"] | in_session["d211"]
    break_dates = pd.DatetimeIndex(
        sorted(
            {
                day
                for periods in SCHOOL_BREAKS.values()
                for start, end in periods
                for day in pd.date_range(start, end)
            }
        )
    )
    until_holiday, since_holiday = _days_to(days, holiday_dates)
    until_break, after_break = _days_to(days, break_dates)
    one = pd.Timedelta(days=1)
    long_weekend = (
        (is_holiday & ((weekday == 0) | (weekday == 4)))
        | ((weekday == 5) & (days - one).isin(holiday_dates))
        | ((weekday == 6) & (days + one).isin(holiday_dates))
    )
    easter = days.isin(pd.to_datetime(EASTER))
    mothers_day = days.isin(pd.to_datetime(MOTHERS_DAY))

    def label(day: pd.Timestamp, on_break: bool, is_easter: bool, is_mothers: bool) -> str:
        if day in names:
            return names[day].split(";")[0]
        if is_easter:
            return "Easter"
        if is_mothers:
            return "Mother's Day"
        return "School break" if on_break else ""

    table = pd.DataFrame(
        {
            "date": days,
            "day_of_week": weekday,
            "is_weekend": weekday >= 5,
            "is_friday": weekday == 4,
            "month": days.month,
            "day_of_year": days.day_of_year,
            "d54_in_session": in_session["d54"],
            "d211_in_session": in_session["d211"],
            "any_school_in_session": any_school,
            "is_school_break": in_break,
            "is_summer_break": ~any_school & days.month.isin([6, 7, 8]),
            "is_holiday": is_holiday,
            "days_until_holiday": until_holiday,
            "days_since_holiday": since_holiday,
            "is_long_weekend": long_weekend,
            "is_easter": easter,
            "is_mothers_day": mothers_day,
            "days_until_break": np.minimum(until_break, MAX_BREAK_DISTANCE),
            "days_after_break": np.minimum(after_break, MAX_BREAK_DISTANCE),
        }
    )
    table[FEATURES] = table[FEATURES].astype(int)
    table["is_special"] = is_holiday | in_break | easter | mothers_day
    table["occasion"] = [
        label(*row) for row in zip(days, in_break, easter, mothers_day, strict=True)
    ]
    return table
