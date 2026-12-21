import pandas as pd
import pytest

from skyzone.calendar import FEATURES, build_calendar


def day(date: str) -> pd.Series:
    return build_calendar([date]).iloc[0]


@pytest.mark.parametrize(
    ("date", "d54", "d211"),
    [
        ("2024-12-25", 0, 0),  # Christmas
        ("2025-01-06", 1, 1),  # first Monday after winter break
        ("2024-11-26", 0, 1),  # only the elementary district is off
        ("2025-05-27", 1, 0),  # only the high school year is over
        ("2025-07-15", 0, 0),  # summer
    ],
)
def test_school_days_follow_each_district(date, d54, d211):
    assert (day(date)["d54_in_session"], day(date)["d211_in_session"]) == (d54, d211)


def test_memorial_day_2026_is_a_holiday():
    assert day("2026-05-25")["is_special"]
    assert day("2026-05-25")["occasion"] == "Memorial Day"


def test_holiday_countdown():
    assert day("2025-12-24")["days_until_holiday"] == 1
    assert day("2025-12-25")["days_until_holiday"] == 0
    assert day("2025-12-26")["days_since_holiday"] == 1


def test_labor_day_weekend_is_long():
    weekend = build_calendar(pd.date_range("2025-08-30", "2025-09-02"))
    assert weekend["is_long_weekend"].tolist() == [0, 1, 1, 0]


def test_dates_without_school_calendars_are_refused():
    with pytest.raises(ValueError, match="School calendars cover"):
        build_calendar(["2027-01-01"])


def test_no_feature_is_ever_missing():
    table = build_calendar(pd.date_range("2025-01-01", "2026-08-01"))
    assert not table[FEATURES].isna().any().any()
