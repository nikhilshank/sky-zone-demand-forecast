"""How long members keep coming back. Only group totals ever leave this module."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RECURRING = r"elite|basic"


def load_memberships(path: str | Path) -> pd.DataFrame:
    """Read product, status and visit count. Names, emails and birth dates are not loaded."""
    table = pd.read_csv(
        path, usecols=["Product", "Status", "Redemption Days"], encoding="utf-8-sig"
    )
    table.columns = ["product", "status", "visits"]
    return table[table["product"].str.contains(RECURRING, case=False)].reset_index(drop=True)


def retention_curve(memberships: pd.DataFrame, max_visits: int = 10) -> pd.DataFrame:
    """Share of memberships that reached at least N visits."""
    visits = range(1, max_visits + 1)
    share = [100 * (memberships["visits"] >= n).mean() for n in visits]
    return pd.DataFrame({"visits": visits, "pct_reaching": pd.Series(share).round(1)})
