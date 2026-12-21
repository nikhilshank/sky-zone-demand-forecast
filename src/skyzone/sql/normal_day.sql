-- The forecast's baseline in SQL: for every date, average the last four ordinary
-- days that fell on the same weekday, looking back at most twelve weeks.
WITH ranked AS (
    SELECT
        today.date,
        past.guests,
        ROW_NUMBER() OVER (PARTITION BY today.date ORDER BY past.date DESC) AS recency
    FROM days AS today
    JOIN days AS past
        ON past.day_of_week = today.day_of_week
        AND past.date < today.date
        AND past.date >= DATE(today.date, '-84 days')
    WHERE past.is_closed = 0
        AND past.skip_in_baseline = 0
)
SELECT date, AVG(guests) AS normal_day
FROM ranked
WHERE recency <= 4
GROUP BY date
ORDER BY date;
