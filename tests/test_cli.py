import json
import re

import pytest
from conftest import ROOT

from skyzone import cli, synthetic


@pytest.fixture(autouse=True)
def project_folder(monkeypatch):
    monkeypatch.chdir(ROOT)


def test_forecast_prints_every_day(capsys):
    cli.main(["forecast", "--days", "7"])
    output = capsys.readouterr().out
    assert len(re.findall(r"2026", output)) == 7


def test_prep(capsys):
    cli.main(["prep", "450"])
    assert "57 staff" in capsys.readouterr().out


def test_bad_input_is_a_message_not_a_crash():
    with pytest.raises(SystemExit, match="Error: buffer"):
        cli.main(["prep", "450", "--buffer", "15"])


def test_rebuild_from_made_up_exports(tmp_path):
    bookings, members = synthetic.write_sample(tmp_path)
    out = tmp_path / "out"
    cli.main(
        ["rebuild", "--bookings", str(bookings), "--memberships", str(members), "--out", str(out)]
    )
    assert {p.name for p in out.iterdir()} == {
        "daily_attendance.csv",
        "prep_rates.csv",
        "basket_pairs.csv",
        "membership_retention.csv",
    }


def test_demo_page_holds_every_tested_day():
    page = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'type="application/json">(.*?)</script>', page, re.S)[1])
    saved = json.loads((ROOT / "results" / "summary.json").read_text())
    assert len(data["days"]) == saved["days_tested"]
    assert data["improvement"] == round(saved["improvement_pct"])
