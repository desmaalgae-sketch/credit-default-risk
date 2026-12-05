-- 09. Exposure concentration: loan-size deciles with cumulative share of exposure (SUM() OVER)
WITH dec AS (
    SELECT AMT_CREDIT, TARGET, NTILE(10) OVER (ORDER BY AMT_CREDIT DESC) AS loan_decile
    FROM applications
), agg AS (
    SELECT loan_decile, COUNT(*) AS applications,
           SUM(AMT_CREDIT) AS exposure, AVG(TARGET) AS dr,
           MIN(AMT_CREDIT) AS loan_min, MAX(AMT_CREDIT) AS loan_max
    FROM dec GROUP BY loan_decile
)
SELECT loan_decile, applications, ROUND(loan_min, 0) AS loan_min, ROUND(loan_max, 0) AS loan_max,
       ROUND(exposure, 0) AS exposure,
       ROUND(exposure * 100.0 / SUM(exposure) OVER (), 2) AS share_of_exposure_pct,
       ROUND(SUM(exposure) OVER (ORDER BY loan_decile) * 100.0 / SUM(exposure) OVER (), 2) AS cum_share_of_exposure_pct,
       ROUND(dr * 100, 2) AS default_rate_pct
FROM agg ORDER BY loan_decile;
