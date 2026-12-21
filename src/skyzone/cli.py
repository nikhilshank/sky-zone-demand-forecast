"""Command line entry point: `skyzone --help`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from skyzone import database, evaluate, membership, roller, synthetic, weather
from skyzone.model import DemandForecaster
from skyzone.prep import SAFETY_BUFFER, prep_list, staff_needed

DATA, RESULTS, DOCS = Path("data"), Path("results"), Path("docs")


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Could not find {path}. Run this from the project folder.")
    table = pd.read_csv(path)
    if "date" in table:
        table["date"] = pd.to_datetime(table["date"])
    return table


def cmd_forecast(args: argparse.Namespace) -> None:
    history = _read(args.history)
    forecaster = DemandForecaster().fit(history)
    if args.history == DATA / "daily_attendance.csv" and (RESULTS / "backtest.csv").exists():
        forecaster.learn_ranges(_read(RESULTS / "backtest.csv"))
    start = history["date"].max() + pd.Timedelta(days=1)
    table = forecaster.predict(pd.date_range(start, periods=args.days))
    shown = pd.DataFrame(
        {
            "date": table["date"].dt.strftime("%a %b %d %Y"),
            "guests": table["forecast"].round().astype(int),
            "low": table["low"].round().astype("Int64"),
            "high": table["high"].round().astype("Int64"),
            "staff": table["forecast"].map(staff_needed),
            "occasion": table["occasion"],
        }
    )
    print(shown.to_string(index=False))


def cmd_prep(args: argparse.Namespace) -> None:
    print(f"{args.guests} guests, {staff_needed(args.guests)} staff\n")
    table = prep_list(args.guests, _read(DATA / "prep_rates.csv"), args.buffer)
    print(table.to_string(index=False))


def cmd_sql(args: argparse.Namespace) -> None:
    table = database.run_query(args.query, _read(DATA / "daily_attendance.csv"))
    print(table.to_string(index=False))


def cmd_evaluate(args: argparse.Namespace) -> None:
    history = _read(DATA / "daily_attendance.csv")
    results = evaluate.backtest(history)
    numbers = evaluate.summary(results)
    numbers["original_test"] = evaluate.original_protocol(history)
    RESULTS.mkdir(exist_ok=True)
    keep = [
        "date", "guests", "forecast", "low", "high", "last_week", "normal_day",
        "model_only", "holiday_bump", "is_special", "day_of_week", "occasion",
    ]  # fmt: skip
    results[keep].to_csv(RESULTS / "backtest.csv", index=False, float_format="%.1f")
    (RESULTS / "summary.json").write_text(json.dumps(numbers, indent=2) + "\n")
    print(evaluate.score(results).round(1).to_string())
    print(
        f"\n{numbers['improvement_pct']}% lower error than last week's count "
        f"(95% range {numbers['improvement_low_pct']}% to {numbers['improvement_high_pct']}%)"
    )


def cmd_site(args: argparse.Namespace) -> None:
    from skyzone import charts, demo  # matplotlib is only needed here

    history = _read(DATA / "daily_attendance.csv")
    results, rates = _read(RESULTS / "backtest.csv"), _read(DATA / "prep_rates.csv")
    steps = weather.variance_explained(history, _read(DATA / "weather.csv"))
    saved = charts.draw_all(DOCS / "img", history, results, rates, steps)
    saved.append(demo.write_demo(DOCS / "index.html", results, rates))
    print("\n".join(str(path) for path in saved))


def cmd_rebuild(args: argparse.Namespace) -> None:
    bookings = roller.load_bookings(args.bookings)
    days = roller.daily_attendance(bookings)
    open_days = days[~days["is_closed"]]
    lines = roller.food_lines(bookings[bookings["date"].isin(open_days["date"])])
    args.out.mkdir(parents=True, exist_ok=True)
    days.to_csv(args.out / "daily_attendance.csv", index=False)
    rates = roller.prep_rates(lines, int(open_days["guests"].sum()))
    rates.to_csv(args.out / "prep_rates.csv", index=False)
    roller.basket_pairs(lines).to_csv(args.out / "basket_pairs.csv", index=False)
    if args.memberships:
        curve = membership.retention_curve(membership.load_memberships(args.memberships))
        curve.to_csv(args.out / "membership_retention.csv", index=False)
    print(f"{len(bookings):,} bookings and {len(days)} days written to {args.out}/")


def cmd_sample(args: argparse.Namespace) -> None:
    print("\n".join(str(path) for path in synthetic.write_sample(DATA / "sample")))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="skyzone", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    p = commands.add_parser("forecast", help="forecast the days after the history ends")
    p.add_argument("--days", type=int, default=14, choices=range(1, 61), metavar="1-60")
    p.add_argument("--history", type=Path, default=DATA / "daily_attendance.csv")
    p.set_defaults(run=cmd_forecast)

    p = commands.add_parser("prep", help="food and staff for a guest count")
    p.add_argument("guests", type=int)
    p.add_argument("--buffer", type=float, default=SAFETY_BUFFER, help="0.15 means 15%% extra")
    p.set_defaults(run=cmd_prep)

    p = commands.add_parser("sql", help="run a saved SQL query on the attendance data")
    p.add_argument("query", choices=database.QUERIES)
    p.set_defaults(run=cmd_sql)

    p = commands.add_parser("evaluate", help="rerun the year-long test and save the results")
    p.set_defaults(run=cmd_evaluate)

    p = commands.add_parser("site", help="redraw the charts and the demo page")
    p.set_defaults(run=cmd_site)

    p = commands.add_parser("rebuild", help="build the data tables from raw Roller exports")
    p.add_argument("--bookings", type=Path, nargs="+", required=True)
    p.add_argument("--memberships", type=Path)
    p.add_argument("--out", type=Path, default=Path("rebuilt"))
    p.set_defaults(run=cmd_rebuild)

    p = commands.add_parser("sample", help="write made-up exports to try the rebuild with")
    p.set_defaults(run=cmd_sample)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except ValueError as problem:
        raise SystemExit(f"Error: {problem}") from problem


if __name__ == "__main__":
    main()
