from pathlib import Path

import pandas as pd
import pytest

from skyzone import evaluate

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def history() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "daily_attendance.csv", parse_dates=["date"])


@pytest.fixture(scope="session")
def rates() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "prep_rates.csv")


@pytest.fixture(scope="session")
def results(history: pd.DataFrame) -> pd.DataFrame:
    return evaluate.backtest(history)
