"""Fail the build if anything that looks like guest data gets into the project."""

import re

import pandas as pd
import pytest
from conftest import ROOT

EXPECTED_COLUMNS = {
    "daily_attendance.csv": ["date", "guests", "is_closed"],
    "prep_rates.csv": ["food", "units", "units_per_100_guests", "party_share_pct"],
    "basket_pairs.csv": ["food_a", "food_b", "baskets_together", "lift"],
    "membership_retention.csv": ["visits", "pct_reaching"],
}
SKIP = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "rebuilt"}


def project_files():
    for path in ROOT.rglob("*"):
        parts = path.relative_to(ROOT).parts
        if path.is_file() and not any(p in SKIP or p.endswith(".egg-info") for p in parts):
            yield path


@pytest.mark.parametrize(("name", "columns"), EXPECTED_COLUMNS.items())
def test_published_tables_hold_only_totals(name, columns):
    assert list(pd.read_csv(ROOT / "data" / name, nrows=1)) == columns


def test_no_raw_exports_or_saved_models():
    risky = re.compile(r"BookingsCore|_Membership_|\.joblib$|\.pkl$|\.env$", re.I)
    assert not [p.name for p in project_files() if risky.search(p.name)]


def test_no_email_addresses_except_made_up_ones():
    email = re.compile(rb"[\w.+-]+@[\w-]+\.(?:com|net|org|edu|gov|io)\b")
    found = {m for p in project_files() for m in email.findall(p.read_bytes())}
    assert not {m for m in found if not m.endswith(b"@example.com")}
