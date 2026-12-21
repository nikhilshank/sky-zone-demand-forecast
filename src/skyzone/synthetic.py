"""Made-up Roller exports, so the raw-data code can run without real guests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from skyzone.calendar import build_calendar

TYPICAL_GUESTS = [80, 80, 80, 80, 200, 450, 320]  # invented, Monday to Sunday
_CAFE = [
    ("Frozen Drinks - ICEE (16 OZ)", 0.22),
    ("Bottled Beverage - Aquafina Water", 0.14),
    ("Candy - Candy (Assorted)", 0.10),
    ("Chips - Chips - Cheetos", 0.10),
    ("Fountain Beverage - Fountain Beverage", 0.12),
    ("Small Bites - Nachos", 0.05),
    ("Combos - 4. Chicken Tenders, Fries & Fountain Drink", 0.06),
]


def make_bookings(start: str = "2025-01-20", days: int = 200, seed: int = 7) -> pd.DataFrame:
    """Invent a booking export with the same columns and text format as Roller's."""
    rng = np.random.default_rng(seed)
    calendar = build_calendar(pd.date_range(start, periods=days))
    names, chances = zip(*_CAFE, strict=True)
    rows = []
    for day in calendar.itertuples():
        expected = TYPICAL_GUESTS[day.day_of_week] + (250 if day.is_special else 0)
        remaining = int(rng.poisson(expected))
        while remaining > 0:
            group = min(remaining, int(rng.integers(1, 7)))
            remaining -= group
            rows.append((day.date, group, f"{group} x 90 Minute Ticket - General", 22.0 * group))
        for _ in range(int(expected * 0.4)):
            basket = [n for n, c in zip(names, chances, strict=True) if rng.random() < c]
            if basket:
                items = ", ".join(f"{rng.integers(1, 3)} x {name}" for name in basket)
                rows.append((day.date, 0, items, 5.0 * len(basket)))
        if day.day_of_week >= 5:
            party = (
                "12 x Epic Party Package - Epic Party Package, "
                "2 x Included Party Items - Pizza - Cheese, "
                "12 x Included Party Items - Water Bottle - Included Party Items - Water Bottle"
            )
            rows.append((day.date, 12, party, 400.0))
    table = pd.DataFrame(rows, columns=["Booking Date", "Guests", "Items", "Cost"])
    table["Booking Date"] = table["Booking Date"].dt.strftime("%Y-%m-%d")
    table["Created Date"] = table["Booking Date"]
    table["Comments"] = "Made-up booking"
    table["Booking ID"] = np.arange(1, len(table) + 1) + 900_000_000
    return table


def make_memberships(count: int = 300, seed: int = 7) -> pd.DataFrame:
    """Invent a membership export. Names and addresses are plainly fake."""
    rng = np.random.default_rng(seed)
    number = np.arange(1, count + 1)
    return pd.DataFrame(
        {
            "Product": rng.choice(["Elite Membership", "Basic Membership"], count),
            "Members Name": [f"Sample Member {n}" for n in number],
            "Members Email": [f"member{n}@example.com" for n in number],
            "Members DOB": "1900-01-01",
            "Status": rng.choice(["Current", "Terminated"], count, p=[0.3, 0.7]),
            "Redemption Days": rng.geometric(0.25, count),
        }
    )


def write_sample(folder: str | Path) -> list[Path]:
    """Write both sample exports to a folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    bookings, members = folder / "sample_bookings.csv", folder / "sample_memberships.csv"
    make_bookings(days=90).to_csv(bookings, index=False)
    make_memberships().to_csv(members, index=False)
    return [bookings, members]
