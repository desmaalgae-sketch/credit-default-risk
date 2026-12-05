-- 10. Risk concentration: deciles of external score (1 = worst) and cumulative share of defaults
WITH dec AS (
    SELECT TARGET, AMT_CREDIT, EXT_SOURCE_MEAN,
           NTILE(10) OVER (ORDER BY EXT_SOURCE_MEAN ASC) AS ext_decile
    FROM applications WHERE EXT_SOURCE_MEAN IS NOT NULL
), agg AS (
    SELECT ext_decile, COUNT(*) AS applications, SUM(TARGET) AS defaults,
           SUM(CASE WHEN TARGET = 1 THEN AMT_CREDIT ELSE 0 END) AS defaulted_exposure
    FROM dec GROUP BY ext_decile
)
SELECT ext_decile, applications, defaults,
       ROUND(defaults * 100.0 / applications, 2) AS default_rate_pct,
       ROUND(defaults * 100.0 / SUM(defaults) OVER (), 2) AS share_of_defaults_pct,
       ROUND(SUM(defaults) OVER (ORDER BY ext_decile) * 100.0 / SUM(defaults) OVER (), 2) AS cum_share_of_defaults_pct,
       ROUND(defaulted_exposure, 0) AS defaulted_exposure
FROM agg ORDER BY ext_decile;
