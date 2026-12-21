"""The published numbers must match what the code produces."""

import json
import re

import pytest
from conftest import ROOT

from skyzone import evaluate


def test_forecast_clearly_beats_last_week(results):
    assert evaluate.improvement(results) > 20
    assert evaluate.improvement_range(results)[0] > 5


def test_forecast_beats_the_version_without_machine_learning(results):
    misses = evaluate.score(results)["holidays_and_breaks"]
    assert misses["This forecast"] < misses["Normal-day average + flat holiday bump"]


def test_ranges_hold_about_as_often_as_promised(results):
    assert 0.72 <= evaluate.range_coverage(results) <= 0.88


def test_saved_results_are_current(results):
    saved = json.loads((ROOT / "results" / "summary.json").read_text())
    fresh = evaluate.summary(results)
    assert fresh["days_tested"] == saved["days_tested"]
    # Library updates can move tree models slightly, so allow a small margin.
    assert fresh["improvement_pct"] == pytest.approx(saved["improvement_pct"], abs=2)


def test_readme_quotes_the_saved_results():
    saved = json.loads((ROOT / "results" / "summary.json").read_text())
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"**{saved['improvement_pct']:.0f}% lower error**" in readme
    rows = dict(re.findall(r"^\| \**([^|*]+?)\** \| \**(\d+)\** \|", readme, re.M))
    for method, misses in saved["average_miss"].items():
        assert int(rows[method]) == round(misses["all_days"]), method


def test_spring_result_can_be_rerun(history):
    rerun = evaluate.original_protocol(history)
    assert rerun["special_days_tested"] == 33
    assert rerun["fold_average_pct"] == pytest.approx(20, abs=4)
