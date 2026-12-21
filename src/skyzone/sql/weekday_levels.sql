-- How busy is each weekday, and how much do holidays and school breaks add?
SELECT
    weekday,
    ROUND(AVG(CASE WHEN is_special = 0 THEN guests END)) AS ordinary_guests,
    ROUND(AVG(CASE WHEN is_special = 1 THEN guests END)) AS special_guests,
    SUM(is_special) AS special_days
FROM days
WHERE is_closed = 0
GROUP BY day_of_week, weekday
ORDER BY day_of_week;
