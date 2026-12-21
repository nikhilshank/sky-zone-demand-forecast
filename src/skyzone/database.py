"""Ask questions of the attendance data in SQL, using a small SQLite database."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from importlib.resources import files

import pandas as pd

from skyzone.calendar import build_calendar
from skyzone.model import check_history

QUERIES = ("weekday_levels", "busiest_surprises", "normal_day")


def _load(connection: sqlite3.Connection, history: pd.DataFrame) -> None:
    history = check_history(history)
    calendar = build_calendar(history["date"])
    days = pd.DataFrame(
        {
            "date": history["date"].dt.strftime("%Y-%m-%d"),
            "weekday": history["date"].dt.day_name(),
            "day_of_week": calendar["day_of_week"],
            "guests": history["guests"],
            "is_closed": history["is_closed"].astype(int),
            "is_special": calendar["is_special"].astype(int),
            "skip_in_baseline": calendar[["is_holiday", "is_school_break"]].max(axis=1),
            "occasion": calendar["occasion"],
        }
    )
    connection.execute(
        """
        CREATE TABLE days (
            date TEXT PRIMARY KEY,
            weekday TEXT NOT NULL,
            day_of_week INTEGER NOT NULL,
            guests INTEGER NOT NULL CHECK (guests >= 0),
            is_closed INTEGER NOT NULL,
            is_special INTEGER NOT NULL,
            skip_in_baseline INTEGER NOT NULL,
            occasion TEXT NOT NULL
        )
        """
    )
    days.to_sql("days", connection, if_exists="append", index=False)


def run_query(name: str, history: pd.DataFrame) -> pd.DataFrame:
    """Run one of the saved queries against the attendance history."""
    if name not in QUERIES:
        raise ValueError(f"Unknown query {name!r}. Choose from: {', '.join(QUERIES)}.")
    query = files("skyzone").joinpath("sql", f"{name}.sql").read_text(encoding="utf-8")
    with closing(sqlite3.connect(":memory:")) as connection:
        _load(connection, history)
        return pd.read_sql_query(query, connection)
