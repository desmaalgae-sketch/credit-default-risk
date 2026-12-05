-- 04. Default rate by occupation, ranked (RANK); small groups excluded
WITH occ AS (
    SELECT COALESCE(OCCUPATION_TYPE, 'Unknown') AS occupation,
           COUNT(*) AS applications, SUM(TARGET) AS defaults, AVG(TARGET) AS dr
    FROM applications GROUP BY 1
    HAVING COUNT(*) >= 100
)
SELECT RANK() OVER (ORDER BY dr DESC) AS risk_rank,
       occupation, applications, defaults,
       ROUND(dr * 100, 2) AS default_rate_pct
FROM occ ORDER BY risk_rank;
