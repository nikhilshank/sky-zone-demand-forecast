"""The forecast: a normal-day average, corrected on holidays and school breaks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor

from skyzone.calendar import FEATURES, build_calendar

MODEL_SETTINGS = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_samples_leaf": 15,
    "random_state": 42,
}
WEEKS_AVERAGED = 4
MAX_WEEKS_BACK = 12
RANGE_COVERAGE = 0.80
MIN_ERRORS_FOR_RANGE = 20
YEARLY_EVENTS = ["is_easter", "is_mothers_day"]


def check_history(history: pd.DataFrame) -> pd.DataFrame:
    """Validate daily attendance and return it sorted by date."""
    missing = {"date", "guests", "is_closed"} - set(history.columns)
    if missing:
        raise ValueError(f"History is missing columns: {sorted(missing)}")
    table = history[["date", "guests", "is_closed"]].copy()
    table["date"] = pd.to_datetime(table["date"])
    if table["date"].duplicated().any():
        raise ValueError("History has more than one row for the same date.")
    if table["guests"].isna().any() or (table["guests"] < 0).any():
        raise ValueError("Guest counts must be present and not negative.")
    table["is_closed"] = table["is_closed"].astype(bool)
    return table.sort_values("date").reset_index(drop=True)


def recent_same_weekdays(
    day: pd.Timestamp, guests_by_date: dict[pd.Timestamp, float], known_until: pd.Timestamp
) -> list[float]:
    """Latest same-weekday counts before `day` that were known at `known_until`."""
    found: list[float] = []
    # Forecasts further ahead start from the last week we actually know.
    start = 1 + max(0, (day - known_until).days - 1) // 7
    for weeks in range(start, start + MAX_WEEKS_BACK):
        earlier = day - pd.Timedelta(weeks=weeks)
        if earlier <= known_until and earlier in guests_by_date:
            found.append(guests_by_date[earlier])
        if len(found) == WEEKS_AVERAGED:
            break
    return found


def baselines(
    dates: pd.Series, history: pd.DataFrame, known_until: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Build same-weekday baselines without using anything from the future.

    `normal_day` averages the last four ordinary same weekdays. Holidays and
    school breaks are skipped, so one busy MLK Day cannot distort the next Monday.
    `last_week` is the simple guess used for comparison: the last open same weekday.
    """
    history = check_history(history)
    open_days = history[~history["is_closed"]]
    # Easter and Mother's Day stay in: both fall on Sundays the average can absorb.
    special = build_calendar(open_days["date"])[["is_holiday", "is_school_break"]].any(axis=1)
    any_open = dict(zip(open_days["date"], open_days["guests"], strict=True))
    normal = {
        d: g
        for d, g, s in zip(open_days["date"], open_days["guests"], special, strict=True)
        if not s
    }
    rows = []
    for day in pd.to_datetime(dates):
        cutoff = day - pd.Timedelta(days=1)
        if known_until is not None:
            cutoff = min(cutoff, known_until)
        usual = recent_same_weekdays(day, normal, cutoff)
        simple = recent_same_weekdays(day, any_open, cutoff)
        rows.append(
            {
                "last_week": simple[0] if simple else np.nan,
                "last_normal": usual[0] if usual else np.nan,
                "normal_day": float(np.mean(usual)) if usual else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=["last_week", "last_normal", "normal_day"])


def _day_group(table: pd.DataFrame) -> np.ndarray:
    """Ranges are sized separately for special days, weekends and weekdays."""
    return np.where(
        table["is_special"], "special", np.where(table["day_of_week"] >= 5, "weekend", "weekday")
    )


@dataclass
class DemandForecaster:
    """Forecast guests per day from past attendance and the calendar.

    Ordinary days use the normal-day average. On holidays and school breaks a
    gradient-boosted tree model adds how far the day should differ from normal.
    Easter and Mother's Day come once a year, too rarely for the model to learn, so
    they repeat last year's difference from normal once one has been seen.
    """

    settings: dict = field(default_factory=lambda: dict(MODEL_SETTINGS))
    range_errors: dict[str, np.ndarray] = field(default_factory=dict)
    regressor: RegressorMixin | None = None  # swap in another model to compare it

    def fit(self, history: pd.DataFrame) -> DemandForecaster:
        self.history_ = check_history(history)
        table = self._features(self.history_["date"])
        usable = ~self.history_["is_closed"] & table["last_normal"].notna()
        if usable.sum() < 2 * self.settings["min_samples_leaf"]:
            raise ValueError("Not enough history: about nine weeks of attendance are needed.")
        target = self.history_["guests"] - table["last_normal"]
        self.model_ = (
            clone(self.regressor)
            if self.regressor is not None
            else HistGradientBoostingRegressor(**self.settings)
        )
        self.model_.fit(table.loc[usable, self._columns], target[usable])
        differs = (self.history_["guests"] - table["normal_day"])[~self.history_["is_closed"]]
        self.event_effect_ = {
            event: float(seen.iloc[-1])
            for event in YEARLY_EVENTS
            if len(seen := differs[table[event] == 1].dropna())
        }
        return self

    _columns = [*FEATURES, "last_normal", "normal_day"]

    def _features(self, dates: pd.Series, known_until: pd.Timestamp | None = None) -> pd.DataFrame:
        calendar = build_calendar(dates)
        return pd.concat([calendar, baselines(dates, self.history_, known_until)], axis=1)

    def predict(self, dates: pd.DatetimeIndex | pd.Series | list) -> pd.DataFrame:
        """Forecast dates after the end of the history, one row per date."""
        if not hasattr(self, "model_"):
            raise RuntimeError("Call fit() before predict().")
        dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
        known_until = self.history_["date"].max()
        if (dates <= known_until).any():
            raise ValueError(f"Forecast dates must be after {known_until:%Y-%m-%d}.")
        table = self._features(dates, known_until)
        if table["normal_day"].isna().any():
            raise ValueError("Some dates have no recent ordinary weekday to compare with.")
        correction = self.model_.predict(table[self._columns])
        table["model_only"] = (table["last_normal"] + correction).clip(lower=0)
        table["forecast"] = np.where(table["is_special"], table["model_only"], table["normal_day"])
        for event, effect in self.event_effect_.items():
            repeat = (table["normal_day"] + effect).clip(lower=0)
            table["forecast"] = table["forecast"].where(table[event] == 0, repeat)
        table["group"] = _day_group(table)
        table[["low", "high"]] = [
            self._range(value, group)
            for value, group in zip(table["forecast"], table["group"], strict=True)
        ]
        return table

    def learn_ranges(self, past: pd.DataFrame) -> DemandForecaster:
        """Size the forecast ranges from earlier forecasts and what really happened."""
        missed_by = past["guests"] - past["forecast"]
        groups = _day_group(past)
        self.range_errors = {g: missed_by[groups == g].to_numpy() for g in np.unique(groups)}
        return self

    def _range(self, forecast: float, group: str) -> tuple[float, float]:
        errors = self.range_errors.get(group, np.array([]))
        if len(errors) < MIN_ERRORS_FOR_RANGE:
            return (np.nan, np.nan)
        # Conformal quantiles: step outward a little to allow for the small sample.
        n = len(errors)
        rank = min(n, int(np.ceil((n + 1) * (1 + RANGE_COVERAGE) / 2)))
        ordered = np.sort(errors)
        low, high = ordered[n - rank], ordered[rank - 1]
        return (max(0.0, forecast + low), max(0.0, forecast + high))
