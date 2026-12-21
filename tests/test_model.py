import numpy as np
import pandas as pd
import pytest

from skyzone.model import DemandForecaster, baselines, check_history


def test_busy_mlk_day_does_not_distort_the_next_monday(history):
    """A last-week guess misses this Monday by 591 guests."""
    after = pd.Series([pd.Timestamp("2026-01-26")])
    row = baselines(after, history).iloc[0]
    actual = history.set_index("date").loc["2026-01-26", "guests"]
    assert actual - row["last_week"] == -591
    assert abs(actual - row["last_normal"]) < 10


def test_baselines_never_see_the_future(history):
    dates = pd.Series(pd.date_range("2026-02-01", "2026-02-28"))
    changed = history.copy()
    changed.loc[changed["date"] >= "2026-02-01", "guests"] = 99_999
    cutoff = pd.Timestamp("2026-01-31")
    pd.testing.assert_frame_equal(
        baselines(dates, history, cutoff), baselines(dates, changed, cutoff)
    )


def test_closed_days_are_not_used_as_a_baseline(history):
    # Thursday 18 September 2025 was closed, so the 25th looks back to the 11th.
    row = baselines(pd.Series([pd.Timestamp("2025-09-25")]), history).iloc[0]
    assert row["last_week"] == history.set_index("date").loc["2025-09-11", "guests"]


def test_ordinary_days_use_the_average_and_breaks_use_the_model(history):
    known = history[history["date"] < "2026-03-16"]
    table = DemandForecaster().fit(known).predict(pd.date_range("2026-03-16", "2026-03-27"))
    ordinary = table[~table["is_special"]]
    school_break = table[table["occasion"] == "School break"]
    assert np.allclose(ordinary["forecast"], ordinary["normal_day"])
    assert (school_break["forecast"] > 1.5 * school_break["normal_day"]).all()


def test_mothers_day_repeats_last_years_drop(history):
    known = history[history["date"] < "2026-05-04"]
    row = DemandForecaster().fit(known).predict(["2026-05-10"]).iloc[0]
    assert row["forecast"] < row["normal_day"] - 100


def test_forecasts_can_look_weeks_ahead(history):
    table = DemandForecaster().fit(history).predict(pd.date_range("2026-05-30", periods=60))
    assert (table["forecast"] >= 0).all()
    assert table["forecast"].notna().all()


def test_same_input_gives_same_forecast(history):
    dates = pd.date_range("2026-05-30", periods=7)
    first = DemandForecaster().fit(history).predict(dates)
    pd.testing.assert_frame_equal(first, DemandForecaster().fit(history).predict(dates))


def test_past_dates_are_refused(history):
    with pytest.raises(ValueError, match="must be after"):
        DemandForecaster().fit(history).predict(["2026-01-01"])


@pytest.mark.parametrize("problem", ["duplicate", "negative", "column"])
def test_bad_history_is_refused(history, problem):
    bad = history.copy()
    if problem == "duplicate":
        bad = pd.concat([bad, bad.head(1)])
    elif problem == "negative":
        bad.loc[0, "guests"] = -1
    else:
        bad = bad.drop(columns="is_closed")
    with pytest.raises(ValueError):
        check_history(bad)
