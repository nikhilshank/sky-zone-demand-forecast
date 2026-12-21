"""README charts, drawn once for light pages and once for dark ones."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from skyzone.calendar import build_calendar
from skyzone.evaluate import score

THEMES = {
    "light": {
        "page": "#ffffff", "ink": "#191919", "soft": "#666666", "line": "#e4e4e4",
        "blue": "#257de0", "orange": "#f47230", "gray": "#b9bec6",
        "ramp": ["#e8f2fd", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"],
    },
    "dark": {
        "page": "#0d1117", "ink": "#efefef", "soft": "#9c9c9c", "line": "#2b313a",
        "blue": "#338ced", "orange": "#e76624", "gray": "#5b636e",
        "ramp": ["#16263a", "#0f4a96", "#2370cd", "#6aabf1", "#cce3fd"],
    },
}  # fmt: skip


def _figure(theme: dict, width: float, height: float) -> tuple[plt.Figure, plt.Axes]:
    figure, axes = plt.subplots(figsize=(width, height), facecolor=theme["page"])
    axes.set_facecolor(theme["page"])
    for side in axes.spines.values():
        side.set_visible(False)
    axes.tick_params(colors=theme["soft"], length=0, labelsize=11)
    return figure, axes


def _title(figure: plt.Figure, theme: dict, title: str, note: str) -> None:
    height = figure.get_figheight()
    figure.text(
        0.02, 1 - 0.16 / height, title, fontsize=15, weight="bold", color=theme["ink"], va="top"
    )
    figure.text(0.02, 1 - 0.50 / height, note, fontsize=11, color=theme["soft"], va="top")


def attendance_calendar(theme: dict, history: pd.DataFrame) -> plt.Figure:
    """One square per day: weekends form bands, holidays and breaks stand out."""
    history = history.reset_index(drop=True)
    calendar = build_calendar(history["date"])
    monday = history["date"].min() - pd.Timedelta(days=int(history["date"].min().dayofweek))
    week = (history["date"] - monday).dt.days // 7
    figure, axes = _figure(theme, 11, 2.75)
    figure.subplots_adjust(left=0.055, right=0.985, top=0.76, bottom=0.10)
    colors = LinearSegmentedColormap.from_list("guests", theme["ramp"])
    top = 800
    for i, day in history.iterrows():
        x, y = week[i], int(calendar["day_of_week"][i])
        fill = theme["page"] if day["is_closed"] else colors(min(day["guests"] / top, 1))
        special = bool(calendar["is_special"][i]) and not day["is_closed"]
        edge = theme["orange"] if special else (theme["line"] if day["is_closed"] else "none")
        axes.add_patch(
            Rectangle(
                (x + 0.09, y + 0.09), 0.82, 0.82, facecolor=fill, edgecolor=edge, linewidth=1.7
            )
        )
    weeks = int(week.max()) + 1
    axes.set(xlim=(0, weeks), ylim=(7, 0), aspect="equal")
    axes.set_yticks(np.arange(7) + 0.5, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    firsts = history[history["date"].dt.day <= 7].groupby(history["date"].dt.to_period("M")).head(1)
    axes.set_xticks(
        [week[i] + 0.1 for i in firsts.index],
        [d.strftime("%b\n%Y") if d.month in (1, 3) and n in (0, 10) else d.strftime("%b")
         for n, d in enumerate(firsts["date"])],
        ha="left",
    )  # fmt: skip
    _title(
        figure, theme, "Demand follows the calendar",
        "Guests per day, March 2025 to May 2026. Orange outlines are holidays and school breaks.",
    )  # fmt: skip
    key = figure.add_axes((0.80, 0.90, 0.13, 0.045))
    key.imshow(np.linspace(0, 1, 200)[None, :], aspect="auto", cmap=colors)
    key.set_axis_off()
    figure.text(0.795, 0.922, "0", ha="right", va="center", color=theme["soft"], fontsize=10)
    figure.text(0.935, 0.922, f"{top}+", ha="left", va="center", color=theme["soft"], fontsize=10)
    return figure


def error_comparison(theme: dict, results: pd.DataFrame) -> plt.Figure:
    """Average miss for every method, ours in blue."""
    table = score(results)["all_days"].sort_values()
    figure, axes = _figure(theme, 9, 3.3)
    figure.subplots_adjust(left=0.40, right=0.94, top=0.73, bottom=0.04)
    colors = [theme["blue"] if name == "This forecast" else theme["gray"] for name in table.index]
    axes.barh(range(len(table)), table, height=0.5, color=colors)
    for y, value in enumerate(table):
        axes.text(
            value + 1.2,
            y,
            f"{value:.0f}",
            va="center",
            color=theme["ink"],
            fontsize=12,
            weight="bold",
        )
    axes.set_yticks(range(len(table)), table.index, color=theme["ink"], fontsize=11.5)
    axes.set_xticks([])
    axes.set_ylim(len(table) - 0.5, -0.5)
    _title(
        figure, theme, "Fewer guests off, on average",
        f"Average miss in guests per day over {len(results)} days the forecast had not seen.",
    )  # fmt: skip
    return figure


def food_rates(theme: dict, rates: pd.DataFrame, top: int = 10) -> plt.Figure:
    """What a hundred guests actually eat and drink."""
    table = rates.head(top)
    figure, axes = _figure(theme, 9, 4.6)
    figure.subplots_adjust(left=0.24, right=0.94, top=0.81, bottom=0.03)
    axes.barh(range(len(table)), table["units_per_100_guests"], height=0.55, color=theme["blue"])
    for y, value in enumerate(table["units_per_100_guests"]):
        axes.text(value + 0.2, y, f"{value:.1f}", va="center", color=theme["ink"], fontsize=11)
    axes.set_yticks(range(len(table)), table["food"], color=theme["ink"], fontsize=11.5)
    axes.set_xticks([])
    axes.set_ylim(len(table) - 0.5, -0.5)
    _title(
        figure, theme, "What to prepare for every 100 guests",
        "Units per 100 guests, including food inside party packages and combos.",
    )  # fmt: skip
    return figure


def weather_test(theme: dict, steps: pd.DataFrame) -> plt.Figure:
    """The calendar explains most of attendance. Weather adds almost nothing."""
    figure, axes = _figure(theme, 9, 3.3)
    figure.subplots_adjust(left=0.24, right=0.94, top=0.73, bottom=0.04)
    share = 100 * steps["r_squared"]
    colors = [theme["gray"]] * (len(steps) - 1) + [theme["orange"]]
    axes.barh(range(len(steps)), share, height=0.5, color=colors)
    for y, value in enumerate(share):
        axes.text(
            value + 0.8,
            y,
            f"{value:.1f}%",
            va="center",
            color=theme["ink"],
            fontsize=12,
            weight="bold",
        )
    axes.set_yticks(range(len(steps)), steps["facts_used"], color=theme["ink"], fontsize=11.5)
    axes.set_xticks([])
    axes.set_ylim(len(steps) - 0.5, -0.5)
    axes.set_xlim(0, 85)
    _title(
        figure, theme, "Weather added less than one point",
        "Share of day-to-day change in attendance explained as each group of facts is added.",
    )  # fmt: skip
    return figure


def draw_all(
    folder: str | Path, history: pd.DataFrame, results: pd.DataFrame,
    rates: pd.DataFrame, weather_steps: pd.DataFrame,
) -> list[Path]:  # fmt: skip
    """Save every chart as SVG in both themes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    charts: dict[str, Callable[[dict], plt.Figure]] = {
        "attendance-calendar": lambda t: attendance_calendar(t, history),
        "error-comparison": lambda t: error_comparison(t, results),
        "food-rates": lambda t: food_rates(t, rates),
        "weather-test": lambda t: weather_test(t, weather_steps),
    }
    saved = []
    style = {"font.family": "DejaVu Sans", "svg.hashsalt": "skyzone"}
    with mpl.rc_context(style):
        for name, draw in charts.items():
            for mode, theme in THEMES.items():
                figure = draw(theme)
                path = folder / f"{name}-{mode}.svg"
                figure.savefig(path, facecolor=theme["page"], metadata={"Date": None})
                plt.close(figure)
                saved.append(path)
    return saved
