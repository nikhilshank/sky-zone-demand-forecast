"""Turn a guest forecast into a food prep list and a staff count."""

from __future__ import annotations

import math

import pandas as pd

GUESTS_PER_STAFF = 8  # ratio given by the park
MINIMUM_STAFF = 3
SAFETY_BUFFER = 0.15


def prep_list(guests: float, rates: pd.DataFrame, buffer: float = SAFETY_BUFFER) -> pd.DataFrame:
    """Units to prepare for each food, rounded up, with a safety margin on top."""
    if guests < 0:
        raise ValueError("guests cannot be negative.")
    if not 0 <= buffer <= 1:
        raise ValueError("buffer must be between 0 and 1, for example 0.15 for 15%.")
    expected = guests * rates["units_per_100_guests"] / 100
    return pd.DataFrame(
        {
            "food": rates["food"],
            "expected": expected.round(1),
            # round() first so floating-point dust cannot add an extra unit
            "prepare": [math.ceil(round(units * (1 + buffer), 6)) for units in expected],
        }
    )


def staff_needed(guests: float) -> int:
    """Staff on the floor at one per eight guests, never fewer than three."""
    if guests < 0:
        raise ValueError("guests cannot be negative.")
    return max(MINIMUM_STAFF, math.ceil(guests / GUESTS_PER_STAFF))
