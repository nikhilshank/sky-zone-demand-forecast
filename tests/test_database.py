import numpy as np
import pytest

from skyzone.database import QUERIES, run_query
from skyzone.model import baselines


def test_sql_and_python_agree_on_the_baseline(history):
    """Two separate versions of the key calculation must give the same answer."""
    in_sql = history.assign(date=history["date"].dt.strftime("%Y-%m-%d")).merge(
        run_query("normal_day", history), on="date", how="left"
    )["normal_day"]
    in_python = baselines(history["date"], history)["normal_day"]
    np.testing.assert_allclose(in_sql.astype(float), in_python, equal_nan=True)


def test_weekday_levels_covers_the_week(history):
    levels = run_query("weekday_levels", history)
    assert levels["weekday"].iloc[[0, -1]].tolist() == ["Monday", "Sunday"]
    assert levels.set_index("weekday")["ordinary_guests"].idxmax() == "Saturday"


@pytest.mark.parametrize("name", QUERIES)
def test_every_query_returns_rows(history, name):
    assert len(run_query(name, history)) > 0


def test_unknown_query_is_refused(history):
    with pytest.raises(ValueError, match="Unknown query"):
        run_query("drop_table", history)
