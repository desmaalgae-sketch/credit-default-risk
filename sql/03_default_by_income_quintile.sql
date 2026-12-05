-- 03. Default rate by income quintile (NTILE)
WITH q AS (
    SELECT TARGET, AMT_INCOME_TOTAL,
           NTILE(5) OVER (ORDER BY AMT_INCOME_TOTAL) AS income_quintile
    FROM applications
)
SELECT income_quintile,
       COUNT(*)                         AS applications,
       ROUND(MIN(AMT_INCOME_TOTAL), 0)  AS income_min,
       ROUND(MAX(AMT_INCOME_TOTAL), 0)  AS income_max,
       SUM(TARGET)                      AS defaults,
       ROUND(AVG(TARGET) * 100, 2)      AS default_rate_pct
FROM q GROUP BY income_quintile ORDER BY income_quintile;
