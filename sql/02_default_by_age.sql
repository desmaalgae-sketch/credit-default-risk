-- 02. Default rate by age group, compared with the portfolio average (window AVG)
WITH aged AS (
    SELECT TARGET,
           CASE WHEN AGE_YEARS < 25 THEN '1. <25'
                WHEN AGE_YEARS < 35 THEN '2. 25-34'
                WHEN AGE_YEARS < 45 THEN '3. 35-44'
                WHEN AGE_YEARS < 55 THEN '4. 45-54'
                ELSE '5. 55+' END AS age_group
    FROM applications
), grp AS (
    SELECT age_group, COUNT(*) AS applications, SUM(TARGET) AS defaults, AVG(TARGET) AS dr
    FROM aged GROUP BY age_group
)
SELECT age_group, applications, defaults,
       ROUND(dr * 100, 2) AS default_rate_pct,
       ROUND(dr / (SUM(defaults) OVER () * 1.0 / SUM(applications) OVER ()), 2) AS risk_index_vs_avg
FROM grp ORDER BY age_group;
