"""Turn raw Roller point-of-sale exports into daily attendance and food demand.

Roller stores a whole basket in one text field, for example
``"2 x 90 Minute Ticket - General, 1 x Frozen Drinks - ICEE (16 OZ)"``.
Every booking is therefore a basket, which is what makes food rates measurable.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path

import pandas as pd

COLUMNS = ["Items", "Booking Date", "Cost", "Guests", "Booking ID"]
RAMP_UP_DAYS = 42
CLOSED_SHARE = 0.30

_LINE_ITEM = re.compile(r"(\d+)\s*x\s+(.*?)(?=,\s*\d+\s*x\s|\Z)", re.S)

# Checked in order, first match wins. Names are lower-cased before matching.
_FOOD_RULES: list[tuple[str, str]] = [
    (r"pizza - personal|personal pizza", "Personal pizza"),
    (r"pizza", "Whole pizza"),
    (r"icee|frozen drink", "ICEE / frozen drink"),
    (r"frozen treat", "Frozen treat"),
    (r"gatorade", "Gatorade"),
    (r"water bottle|aquafina|life water", "Bottled water"),
    (r"energy drink", "Energy drink"),
    (r"bottled beverage", "Other bottled drink"),
    (r"included party items - drinks|additional party drinks", "Party fountain drink"),
    (r"fountain (beverage|pitcher)|souvenir cup", "Fountain drink"),
    (r"coffee", "Coffee / hot drink"),
    (r"chips - ", "Chips"),
    (r"candy", "Candy"),
    (r"pop ?corn chicken", "Popcorn chicken"),
    (r"pop ?corn", "Popcorn"),
    (r"nachos", "Nachos"),
    (r"pretzel bites", "Pretzel bites"),
    (r"tender", "Chicken tenders"),
    (r"churro fries", "Churro fries"),
    (r"fries", "Fries"),
    (r"wings", "Wings"),
    (r"corn dog", "Corn dog nuggets"),
]

# A combo is one sale but several things to prepare.
_COMBO_PARTS: list[tuple[str, list[str]]] = [
    (r"chicken tenders, fries", ["Chicken tenders", "Fries", "Fountain drink"]),
    (r"personal pizza & fountain", ["Personal pizza", "Fountain drink"]),
    (r"pizza & fountain pitcher", ["Whole pizza", "Fountain drink"]),
    (r"nachos & fountain", ["Nachos", "Fountain drink"]),
    (r"popcorn chicken, fries", ["Popcorn chicken", "Fries", "Fountain drink"]),
    (r"pretzel bites, bag", ["Pretzel bites", "Chips", "Fountain drink"]),
    (r"corn dog nuggets, bag", ["Corn dog nuggets", "Chips", "Fountain drink"]),
]


def load_bookings(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Read one or more BookingsCore exports and drop repeated bookings.

    Only the columns the analysis needs are kept. Free-text comments, which can
    contain contact details, are never loaded.
    """
    wanted = set(COLUMNS)
    frames = [pd.read_csv(p, usecols=lambda c: c.strip() in wanted) for p in paths]
    if not frames:
        raise ValueError("No booking files were given.")
    for frame in frames:
        frame.columns = [c.strip() for c in frame.columns]
        missing = wanted - set(frame.columns)
        if missing:
            raise ValueError(f"Booking export is missing columns: {sorted(missing)}")
    bookings = pd.concat(frames, ignore_index=True).drop_duplicates("Booking ID")
    bookings["date"] = pd.to_datetime(bookings["Booking Date"]).dt.normalize()
    bookings["guests"] = pd.to_numeric(bookings["Guests"], errors="coerce").fillna(0).astype(int)
    return bookings.rename(columns={"Booking ID": "booking_id", "Items": "items"})[
        ["booking_id", "date", "guests", "items"]
    ].reset_index(drop=True)


def daily_attendance(bookings: pd.DataFrame, ramp_up_days: int = RAMP_UP_DAYS) -> pd.DataFrame:
    """Add up guests per day, skip the opening weeks, and flag closed days.

    A day counts as closed (or booked out privately) when it falls below 30% of
    the usual attendance for that weekday. Days without any booking become zero.
    """
    totals = bookings.groupby("date")["guests"].sum()
    totals = totals.reindex(pd.date_range(totals.index.min(), totals.index.max()), fill_value=0)
    totals = totals.iloc[ramp_up_days:]
    typical = totals.groupby(totals.index.day_of_week).transform("median")
    return pd.DataFrame(
        {
            "date": totals.index,
            "guests": totals.to_numpy(),
            "is_closed": (totals < CLOSED_SHARE * typical).to_numpy(),
        }
    )


def _food_parts(name: str) -> tuple[str, list[str]]:
    """Return how an item was sold and which foods it contains."""
    text = name.lower()
    if text.startswith("combos"):
        for pattern, parts in _COMBO_PARTS:
            if re.search(pattern, text):
                return "combo", parts
        return "other", []
    if text.startswith("included party items"):
        sold_as = "party"
    elif text.startswith(("additional party", "party platters", "party - ", "f&b party")):
        sold_as = "party add-on"
    else:
        sold_as = "cafe"
    for pattern, food in _FOOD_RULES:
        if re.search(pattern, text):
            return sold_as, [food]
    return "other", []


def food_lines(bookings: pd.DataFrame) -> pd.DataFrame:
    """Expand each basket into one row per food item."""
    cache: dict[str, tuple[str, list[str]]] = {}
    rows = []
    for booking_id, items in zip(bookings["booking_id"], bookings["items"].fillna(""), strict=True):
        for quantity, name in _LINE_ITEM.findall(str(items)):
            name = name.strip()
            if name not in cache:
                cache[name] = _food_parts(name)
            sold_as, foods = cache[name]
            rows.extend((booking_id, sold_as, food, int(quantity)) for food in foods)
    return pd.DataFrame(rows, columns=["booking_id", "sold_as", "food", "units"])


def prep_rates(lines: pd.DataFrame, total_guests: int, min_units: int = 100) -> pd.DataFrame:
    """Units to prepare per 100 guests, counting party and combo food too."""
    if total_guests <= 0:
        raise ValueError("total_guests must be positive.")
    units = lines.groupby("food")["units"].sum()
    from_parties = (
        lines[lines["sold_as"].isin(["party", "party add-on"])].groupby("food")["units"].sum()
    )
    table = pd.DataFrame(
        {
            "units": units,
            "units_per_100_guests": (100 * units / total_guests).round(2),
            "party_share_pct": (100 * from_parties / units).fillna(0).round(0),
        }
    )
    table = table[table["units"] >= min_units].sort_values("units", ascending=False)
    return table.astype({"party_share_pct": int}).reset_index()


def basket_pairs(
    lines: pd.DataFrame, sold_as: Sequence[str] = ("cafe",), min_together: int = 100
) -> pd.DataFrame:
    """Which foods are bought together more often than chance (lift above 1)?"""
    picked = lines[lines["sold_as"].isin(sold_as)]
    baskets = picked.groupby("booking_id")["food"].agg(lambda s: sorted(set(s)))
    n = len(baskets)
    alone = baskets.explode().value_counts()
    together = baskets.map(lambda foods: list(combinations(foods, 2))).explode().dropna()
    counts = together.value_counts()
    rows = [
        (a, b, int(k), round(k * n / (alone[a] * alone[b]), 2))
        for (a, b), k in counts.items()
        if k >= min_together
    ]
    pairs = pd.DataFrame(rows, columns=["food_a", "food_b", "baskets_together", "lift"])
    return pairs.sort_values("lift", ascending=False).reset_index(drop=True)
