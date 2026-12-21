"""Score the forecast the way it would really be used.

Every week the model is refit on what was known so far, then asked for the next
seven days. Nothing from the future is ever visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

from skyzone.model import DemandForecaster, check_history

BACKTEST_START = "2025-05-26"  # leaves twelve weeks of history before the first forecast
METHODS = {
    "last_week": "Same day last week",
    "model_only": "Tree model on every day",
    "holiday_bump": "Normal-day average + flat holiday bump",
    "forecast": "This forecast",
}


def backtest(
    history: pd.DataFrame,
    start: str | pd.Timestamp = BACKTEST_START,
    days: int = 7,
    regressor: RegressorMixin | None = None,
) -> pd.DataFrame:
    """Forecast every open day from `start` on, `days` at a time."""
    history = check_history(history)
    start, last = pd.Timestamp(start), history["date"].max()
    done: list[pd.DataFrame] = []
    while start <= last:
        known = history[history["date"] < start]
        upcoming = history[
            (history["date"] >= start) & (history["date"] < start + pd.Timedelta(days=days))
        ]
        start += pd.Timedelta(days=days)
        upcoming = upcoming[~upcoming["is_closed"]]
        if upcoming.empty:
            continue
        forecaster = DemandForecaster(regressor=regressor).fit(known)
        if done:
            forecaster.learn_ranges(pd.concat(done))
        result = forecaster.predict(upcoming["date"])
        result["guests"] = upcoming["guests"].to_numpy()
        result["holiday_bump"] = result["normal_day"] + np.where(
            result["is_special"], _average_bump(forecaster), 0
        )
        done.append(result)
    if not done:
        raise ValueError("The start date is after the end of the history.")
    return pd.concat(done, ignore_index=True)


def _average_bump(forecaster: DemandForecaster) -> float:
    """Average extra guests on past special days: a rival with no machine learning."""
    history = forecaster.history_
    table = forecaster._features(history["date"])
    use = table["is_special"] & ~history["is_closed"] & table["normal_day"].notna()
    return float((history["guests"] - table["normal_day"])[use].mean()) if use.any() else 0.0


def score(results: pd.DataFrame) -> pd.DataFrame:
    """Average guests off per day for each method, by type of day."""
    rows = []
    for column, name in METHODS.items():
        miss = (results[column] - results["guests"]).abs()
        rows.append(
            {
                "method": name,
                "all_days": miss.mean(),
                "holidays_and_breaks": miss[results["is_special"]].mean(),
                "ordinary_days": miss[~results["is_special"]].mean(),
            }
        )
    return pd.DataFrame(rows).set_index("method")


def improvement(results: pd.DataFrame, method: str = "forecast") -> float:
    """Percent lower average error than guessing the same day last week."""
    ours = (results[method] - results["guests"]).abs().mean()
    simple = (results["last_week"] - results["guests"]).abs().mean()
    return float(100 * (1 - ours / simple))


def improvement_range(
    results: pd.DataFrame, block_days: int = 14, draws: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """95% bootstrap range, resampling two-week blocks because nearby days are alike."""
    ours = (results["forecast"] - results["guests"]).abs().to_numpy()
    simple = (results["last_week"] - results["guests"]).abs().to_numpy()
    block = np.arange(len(results)) // block_days
    sums = np.column_stack([np.bincount(block, ours), np.bincount(block, simple)])
    picks = np.random.default_rng(seed).integers(0, len(sums), (draws, len(sums)))
    totals = sums[picks].sum(axis=1)
    low, high = np.percentile(100 * (1 - totals[:, 0] / totals[:, 1]), [2.5, 97.5])
    return float(low), float(high)


def range_coverage(results: pd.DataFrame) -> float:
    """Share of days whose real count landed inside the forecast range."""
    ranged = results.dropna(subset=["low", "high"])
    return float(ranged["guests"].between(ranged["low"], ranged["high"]).mean())


def summary(results: pd.DataFrame) -> dict:
    """Every headline number used in the README, in one place."""
    special = results[results["is_special"]]
    low, high = improvement_range(results)
    ranged = results.dropna(subset=["low", "high"])
    return {
        "days_tested": len(results),
        "special_days_tested": len(special),
        "first_day": f"{results['date'].min():%Y-%m-%d}",
        "last_day": f"{results['date'].max():%Y-%m-%d}",
        "improvement_pct": round(improvement(results), 1),
        "improvement_low_pct": round(low, 1),
        "improvement_high_pct": round(high, 1),
        "improvement_special_pct": round(improvement(special), 1),
        "range_coverage_pct": round(100 * range_coverage(results), 1),
        "range_days": len(ranged),
        "range_median_width": round(float((ranged["high"] - ranged["low"]).median())),
        "average_miss": score(results).round(1).to_dict(orient="index"),
    }


def original_protocol(history: pd.DataFrame) -> dict[str, float]:
    """Rerun the spring 2026 test: five folds in time order, one model for every day.

    The spring project averaged each fold's error on holidays and breaks, so folds
    with two such days counted as much as one with seventeen. Both views are returned.
    """
    forecaster = DemandForecaster().fit(history)
    table = forecaster._features(forecaster.history_["date"])
    table["guests"] = forecaster.history_["guests"]
    table = table[~forecaster.history_["is_closed"] & table["last_normal"].notna()]
    table = table.reset_index(drop=True)
    folds = []
    for number, (train, test) in enumerate(TimeSeriesSplit(5).split(table)):
        known, unseen = table.iloc[train], table.iloc[test]
        model = HistGradientBoostingRegressor(**forecaster.settings)
        model.fit(known[forecaster._columns], known["guests"] - known["last_normal"])
        guess = unseen["last_normal"] + model.predict(unseen[forecaster._columns])
        errors = pd.DataFrame(
            {
                "fold": number,
                "is_special": unseen["is_special"],
                "model": (guess - unseen["guests"]).abs(),
                "simple": (unseen["last_week"] - unseen["guests"]).abs(),
            }
        )
        folds.append(errors)
    special = pd.concat(folds).query("is_special")
    by_fold = special.groupby("fold")[["model", "simple"]].mean().mean()
    pooled = special[["model", "simple"]].mean()
    return {
        "fold_average_pct": round(100 * (1 - by_fold["model"] / by_fold["simple"]), 1),
        "all_days_pooled_pct": round(100 * (1 - pooled["model"] / pooled["simple"]), 1),
        "special_days_tested": len(special),
    }
