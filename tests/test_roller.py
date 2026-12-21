import pandas as pd
import pytest

from skyzone import membership, roller, synthetic


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return synthetic.write_sample(tmp_path_factory.mktemp("sample"))


def basket(*items: str) -> pd.DataFrame:
    return pd.DataFrame({"booking_id": range(len(items)), "items": items})


def test_items_are_counted_and_named():
    lines = roller.food_lines(
        basket("2 x 90 Minute Ticket - General, 3 x Frozen Drinks - ICEE (16 OZ)")
    )
    assert lines[["food", "units"]].values.tolist() == [["ICEE / frozen drink", 3]]


def test_combo_counts_everything_in_it():
    """One combo sale means several things to prepare."""
    lines = roller.food_lines(basket("2 x Combos - 4. Chicken Tenders, Fries & Fountain Drink"))
    assert set(lines["food"]) == {"Chicken tenders", "Fries", "Fountain drink"}
    assert (lines["units"] == 2).all()
    assert (lines["sold_as"] == "combo").all()


@pytest.mark.parametrize(
    ("item", "food"),
    [
        ("Small Bites - Popcorn Chicken", "Popcorn chicken"),
        ("Pop Corn - Pop Corn", "Popcorn"),
        ("Small Bites - Personal Pizza", "Personal pizza"),
        ("Included Party Items - Pizza - Cheese", "Whole pizza"),
        ("Bottled Beverage - Gatorade", "Gatorade"),
        ("Bottled Beverage - Aquafina Water", "Bottled water"),
    ],
)
def test_similar_names_are_kept_apart(item, food):
    assert roller.food_lines(basket(f"1 x {item}"))["food"].tolist() == [food]


def test_repeated_bookings_count_once(files):
    assert len(roller.load_bookings([files[0]])) == len(roller.load_bookings([files[0]] * 2))


def test_comments_are_never_loaded(files):
    assert list(roller.load_bookings([files[0]])) == ["booking_id", "date", "guests", "items"]


def test_wrong_file_gives_a_clear_error(files):
    with pytest.raises(ValueError, match="missing columns"):
        roller.load_bookings([files[1]])


def test_nearly_empty_days_are_flagged_closed():
    days = pd.date_range("2025-01-06", periods=84)
    bookings = pd.DataFrame({"date": days, "guests": 100})
    bookings.loc[60, "guests"] = 5
    result = roller.daily_attendance(bookings)
    assert result["is_closed"].sum() == 1
    assert result.loc[result["is_closed"], "date"].item() == days[60]


def test_lift_finds_foods_bought_together():
    together = ["1 x Small Bites - Fries, 1 x Small Bites - Chicken Tenders"] * 5
    apart = ["1 x Candy - Cotton Candy"] * 15
    pairs = roller.basket_pairs(roller.food_lines(basket(*together, *apart)), min_together=2)
    assert pairs["lift"].tolist() == [4.0]


def test_memberships_load_without_personal_details(files):
    members = membership.load_memberships(files[1])
    assert list(members) == ["product", "status", "visits"]
    assert membership.retention_curve(members)["pct_reaching"].is_monotonic_decreasing
