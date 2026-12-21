# Data

The park's owners gave permission to publish these tables. They hold totals only. No names, emails, birth dates, comments or individual bookings are included, and a test fails if any appear.

| File | One row per | Source |
|---|---|---|
| `daily_attendance.csv` | Day, March 3, 2025 to May 29, 2026 | Park bookings, added up |
| `prep_rates.csv` | Food | Park bookings, added up |
| `basket_pairs.csv` | Pair of foods bought together at least 100 times | Park bookings, added up |
| `membership_retention.csv` | Number of visits | Membership records, added up |
| `weather.csv` | Day | [Open-Meteo](https://open-meteo.com/) (CC BY 4.0) |
| `sample/` | Booking or member | **Invented** by `skyzone sample` |

`is_closed` marks six days with under 30% of the usual guests for that weekday, such as Christmas and private bookings.

The MIT license covers the code. The park's tables are shared to make the results checkable. Please ask before using them for anything else.
