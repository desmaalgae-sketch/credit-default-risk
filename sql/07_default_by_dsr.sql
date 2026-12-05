-- 07. Default rate by debt-service ratio (annuity / income) band: affordability check
WITH d AS (
    SELECT TARGET,
           CASE WHEN ANNUITY_TO_INCOME IS NULL THEN '9. Unknown'
                WHEN ANNUITY_TO_INCOME < 0.10 THEN '1. <10%'
                WHEN ANNUITY_TO_INCOME < 0.20 THEN '2. 10-20%'
                WHEN ANNUITY_TO_INCOME < 0.30 THEN '3. 20-30%'
                WHEN ANNUITY_TO_INCOME < 0.40 THEN '4. 30-40%'
                ELSE '5. 40%+' END AS dsr_band
    FROM applications
)
SELECT dsr_band, COUNT(*) AS applications, SUM(TARGET) AS defaults,
       ROUND(AVG(TARGET) * 100, 2) AS default_rate_pct,
       ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS share_of_apps_pct
FROM d GROUP BY dsr_band ORDER BY dsr_band;
