"""The weather test that ruled weather out."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

WEATHER = ["temperature_2m_max", "precipitation_sum", "snowfall_sum", "windspeed_10m_max"]


def variance_explained(attendance: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """How much of the day-to-day change each group of facts explains (R squared)."""
    days = attendance[~attendance["is_closed"]].merge(weather, on="date", how="inner")
    weekday = pd.get_dummies(days["date"].dt.dayofweek).to_numpy(float)
    month = pd.get_dummies(days["date"].dt.month).to_numpy(float)
    trend = (days["date"] - days["date"].min()).dt.days.to_numpy(float)[:, None]
    steps = [
        ("Day of week", weekday),
        ("+ month", month),
        ("+ long-term trend", trend),
        ("+ all weather", days[WEATHER].to_numpy(float)),
    ]
    rows, used = [], np.empty((len(days), 0))
    for name, columns in steps:
        used = np.hstack([used, columns])
        fit = LinearRegression().fit(used, days["guests"])
        rows.append({"facts_used": name, "r_squared": round(fit.score(used, days["guests"]), 3)})
    return pd.DataFrame(rows)
