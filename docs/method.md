# How it works

## The forecast

1. **Find a normal day.** Average the last four ordinary days that fell on the same weekday. Holidays, school breaks and closed days are skipped.
2. **On an ordinary day, stop there.** That average is hard to beat.
3. **On a holiday or school break, add a correction.** A gradient-boosted tree model (`HistGradientBoostingRegressor`) learns how far such days land from normal, using only calendar facts and the recent normal level.
4. **On Easter and Mother's Day, repeat last year's difference.** They come once a year, too rarely for the model to learn.
5. **Add a range.** Its width comes from how far earlier forecasts missed on similar days, using conformal quantiles that aim to be right 80% of the time.

## The test

The test replays a year. Each week the model is refit on what was known by then and forecasts the next seven days. It covers 366 open days from May 26, 2025 to May 29, 2026, and 34 of them are holidays, school breaks, Easter or Mother's Day.

The comparison is the count from the last open day on the same weekday. The 95% range resamples two-week blocks, because nearby days are alike.

| Average guests off per day | All days | Holidays and breaks | Ordinary days |
|---|---|---|---|
| Same day last week | 90.2 | 200.1 | 78.9 |
| Tree model on every day | 79.0 | 149.7 | 71.7 |
| Normal-day average + flat holiday bump | 70.1 | 162.6 | 60.6 |
| **This forecast** | **68.3** | **143.3** | **60.6** |

![Average guests off per day for each method](img/error-comparison-light.svg)

Most of the gain comes from the better average. Machine learning earns its place on holidays and breaks, where it beats a flat bump by about 19 guests a day.

## Would a fancier model help?

Not measurably. I swapped in six other models and replayed the same year:

| Model for holidays and breaks | Lower error than last week |
|---|---|
| Neural network | 25.8% |
| Gaussian process | 25.5% |
| Random forest | 25.1% |
| Ensemble of three | 25.1% |
| Extra trees | 24.8% |
| **Gradient boosting (used here)** | **24.3%** |
| Ridge regression | 24.2% |

They all land within two points of each other, far inside the 13% to 33% range of uncertainty. Picking the top one would mean picking luck. With only 34 special days to judge on, more data will help more than a bigger model. `python scripts/compare_models.py` reruns the comparison.

## Design choices

- **Holidays never enter the baseline.** One busy MLK Day would otherwise throw off the next Monday by 591 guests.
- **The baseline is calculated twice.** A SQL query rebuilds it separately from the Python code, and a test checks that both agree on every date.
- **Combos are split into their parts.** A combo is one sale but several things to prepare, so each ingredient counts toward the prep list.
- **Unknown dates are refused.** The code stops when a date falls outside the loaded school calendars instead of guessing.
- **Personal details are never read.** Names, emails, birth dates and comments are skipped when raw files load, and a test fails if any reach the repo.

## Versions

The spring 2026 version ran the tree model every day and cut error by 22% on holidays and breaks, averaged over five test periods. The December 2026 version limits the model to those days, corrects the holiday calendar, and adds forecast ranges, SQL and automatic tests. `skyzone evaluate` also reruns the spring test on the corrected calendar, which gives 20% with the same averaging and 31% with every day counted equally.

## Limits

- There is just over one year of data, so most holidays appear once. The largest misses were the Saturday after Thanksgiving, MLK Day and Good Friday, and holiday ranges are wide.
- The design was chosen on the same year it is scored on. A second year would be a stricter test.
- Party food follows the number of parties more than the number of guests. Forecasting parties separately is the natural next step.
