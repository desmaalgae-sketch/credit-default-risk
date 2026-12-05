-- 01. Headline portfolio KPIs (baseline for every other query)
WITH base AS (
    SELECT TARGET, AMT_CREDIT, AMT_INCOME_TOTAL, ANNUITY_TO_INCOME FROM applications
)
SELECT COUNT(*)                                   AS applications,
       SUM(TARGET)                                AS defaults,
       ROUND(AVG(TARGET) * 100, 2)                AS default_rate_pct,
       ROUND(SUM(AMT_CREDIT), 0)                  AS total_exposure,
       ROUND(AVG(AMT_CREDIT), 0)                  AS avg_loan,
       ROUND(AVG(ANNUITY_TO_INCOME) * 100, 2)     AS avg_dsr_pct,
       ROUND(SUM(CASE WHEN TARGET = 1 THEN AMT_CREDIT ELSE 0 END) * 100.0 / SUM(AMT_CREDIT), 2)
                                                  AS exposure_in_default_pct
FROM base;
