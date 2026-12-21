import pandas as pd
import pytest

from skyzone.prep import prep_list, staff_needed

ONE = pd.DataFrame({"food": ["Fries"], "units_per_100_guests": [10.0]})


def test_prep_adds_the_margin_and_rounds_up():
    assert prep_list(105, ONE, 0.15)["prepare"].item() == 13  # 10.5 x 1.15 = 12.1


def test_rounding_dust_does_not_add_a_unit():
    assert prep_list(100, ONE, 0.10)["prepare"].item() == 11


@pytest.mark.parametrize(("guests", "staff"), [(0, 3), (24, 3), (25, 4), (400, 50)])
def test_staff(guests, staff):
    assert staff_needed(guests) == staff


@pytest.mark.parametrize(("guests", "buffer"), [(-1, 0.15), (100, 15)])
def test_impossible_input_is_refused(guests, buffer):
    with pytest.raises(ValueError):
        prep_list(guests, ONE, buffer)
