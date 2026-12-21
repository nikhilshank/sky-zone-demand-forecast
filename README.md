# Sky Zone demand forecast

*Built February to June 2026 for Sky Zone Schaumburg. Published to GitHub in December 2026 with the owners' permission.*

[![tests](https://github.com/nikhilshank/sky-zone-demand-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/nikhilshank/sky-zone-demand-forecast/actions/workflows/tests.yml)

A trampoline park sees 60 guests one Tuesday and 500 the next. This project forecasts how many people will come each day, then turns that number into a food prep list and a staff count. The owners use the spring version for weekly and monthly prep planning.

**[Try the live demo](https://nikhilshank.github.io/sky-zone-demand-forecast/)**: pick any day and compare the forecast with what really happened.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/attendance-calendar-dark.svg">
  <img alt="Calendar of daily guests. Weekends are busiest, and school breaks fill otherwise quiet weekdays." src="docs/img/attendance-calendar-light.svg">
</picture>

## Results

**24% lower error** than guessing the same as last week, across 366 days the forecast had not seen (95% range: 13% to 33%).

| Average guests off per day | All days | Holidays and breaks |
|---|---|---|
| Same day last week | 90 | 200 |
| Tree model on every day | 79 | 150 |
| Normal-day average + flat holiday bump | 70 | 163 |
| **This forecast** | **68** | **143** |

- **Ranges:** the 80% forecast ranges held on 79% of days.
- **Savings:** the owner estimates about $2,500 in inventory savings.
- **Scale:** 102,067 bookings processed, giving 447 open days and 114,555 guests to learn from.

## How it works

```mermaid
flowchart TD
  A[Past attendance] --> B[Average of the last<br/>four normal same weekdays]
  C[Holidays and<br/>school calendars] --> D{Holiday or<br/>school break?}
  B --> D
  D -- no --> F[Guest forecast<br/>and range]
  D -- yes --> E[Tree model adds<br/>the difference] --> F
  F --> G[Food prep list<br/>and staff count]
```

Ordinary days are already predictable, so a careful average handles them. Machine learning is saved for holidays and school breaks, where last week tells you little. [The method page](docs/method.md) covers the design, the test and the limits.

## What I tried and dropped

**Weather.** The project began with the idea that rain sends families indoors. Once weekday and month were accounted for, all the weather data together explained less than one more point of the change in attendance. It was dropped.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/weather-test-dark.svg">
  <img alt="Day of week explains 69.7% of the change in attendance, adding month gives 73.6%, and adding all weather gives 74.3%." src="docs/img/weather-test-light.svg" width="720">
</picture>

**Machine learning on every day.** It learned the big swings but added noise to ordinary days, so it now runs only where it helps.

**Trusting last week.** MLK Day brought 642 guests, so a last-week guess overshot the next Monday by 591. Leaving holidays out of the average fixes that.

## What the data showed

- **ICEEs come first.** Guests buy about 16 for every 100 visitors, more than any other food or drink.
- **Pizza is a party food.** 82% of whole pizzas go to parties, so pizza prep should follow party bookings.
- **Memberships fade early.** Half reach a third visit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/food-rates-dark.svg">
  <img alt="Units to prepare per 100 guests: ICEE 15.7, bottled water 14.5, whole pizza 9.5, frozen treat 8.7, then fountain drinks, candy, chips, Gatorade and fries." src="docs/img/food-rates-light.svg" width="720">
</picture>

## Run it

You need Python 3.11 or newer.

```bash
git clone https://github.com/nikhilshank/sky-zone-demand-forecast.git
cd sky-zone-demand-forecast
pip install -e ".[dev]"

skyzone forecast --days 14   # the two weeks after the data ends
skyzone prep 450             # food and staff for 450 guests
skyzone sql weekday_levels   # a saved SQL query on the data
skyzone evaluate             # rerun the year-long test
pytest                       # run the tests
```

The same thing in Python:

```python
import pandas as pd
from skyzone import DemandForecaster

history = pd.read_csv("data/daily_attendance.csv", parse_dates=["date"])
forecaster = DemandForecaster().fit(history)
print(forecaster.predict(pd.date_range("2026-05-30", periods=7))[["date", "forecast"]])
```

Raw bookings stay private, but the code that processes them runs on made-up files:

```bash
skyzone rebuild --bookings data/sample/sample_bookings.csv --memberships data/sample/sample_memberships.csv
```

## Project layout

| Folder | What's inside |
|---|---|
| `src/skyzone` | Forecast, food prep, raw data processing and charts |
| `src/skyzone/sql` | SQL queries, including a second version of the baseline that checks the Python one |
| `tests` | Checks for the code, the published numbers and guest privacy |
| `data` | Daily totals and [notes on the data](data/README.md) |
| `results` | Saved output of the year-long test |
| `scripts` | Comparison with six other models |
| `notebooks` | A short walkthrough of the main findings |
| `docs` | Live demo, charts and method |

Built with Python, SQL (SQLite), pandas and scikit-learn. This is an independent project, not an official Sky Zone product. Code is under the [MIT license](LICENSE).
