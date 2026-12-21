-- Which days beat the same weekday one week earlier by the most?
WITH compared AS (
    SELECT
        date,
        weekday,
        occasion,
        guests,
        LAG(guests) OVER (PARTITION BY day_of_week ORDER BY date) AS week_before
    FROM days
    WHERE is_closed = 0
)
SELECT date, weekday, occasion, week_before, guests, guests - week_before AS jump
FROM compared
WHERE week_before IS NOT NULL
ORDER BY jump DESC
LIMIT 10;
