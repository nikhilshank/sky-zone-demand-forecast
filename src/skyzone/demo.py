"""Build the demo page: one HTML file with the test results baked in."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import pandas as pd

from skyzone.evaluate import summary


def demo_data(results: pd.DataFrame, rates: pd.DataFrame, foods: int = 12) -> dict:
    """The small amount of data the page needs."""

    def whole(value: float) -> int | None:
        return None if pd.isna(value) else round(value)

    numbers = summary(results)
    days = [
        {
            "date": f"{day.date:%Y-%m-%d}",
            "guests": int(day.guests),
            "forecast": whole(day.forecast),
            "low": whole(day.low),
            "high": whole(day.high),
            "lastWeek": whole(day.last_week),
            "normal": whole(day.normal_day),
            "special": bool(day.is_special),
            "occasion": "" if pd.isna(day.occasion) else day.occasion,
        }
        for day in results.itertuples()
    ]
    top = rates.head(foods)
    return {
        "days": days,
        "rates": list(zip(top["food"], top["units_per_100_guests"], strict=True)),
        "improvement": round(numbers["improvement_pct"]),
        "tested": numbers["days_tested"],
    }


def write_demo(path: str | Path, results: pd.DataFrame, rates: pd.DataFrame) -> Path:
    """Fill the page template and save it."""
    template = files("skyzone").joinpath("demo_template.html").read_text(encoding="utf-8")
    payload = json.dumps(demo_data(results, rates), separators=(",", ":")).replace("<", "\\u003c")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("__DATA__", payload), encoding="utf-8")
    return path
