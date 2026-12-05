-- 08. Top 15 risky segments (income type x occupation x age group), minimum 200 applications
WITH seg AS (
    SELECT NAME_INCOME_TYPE AS income_type,
           COALESCE(OCCUPATION_TYPE, 'Unknown') AS occupation,
           CASE WHEN AGE_YEARS < 35 THEN '<35' WHEN AGE_YEARS < 50 THEN '35-49' ELSE '50+' END AS age_group,
           TARGET
    FROM applications
), agg AS (
    SELECT income_type, occupation, age_group,
           COUNT(*) AS applications, SUM(TARGET) AS defaults, AVG(TARGET) AS dr
    FROM seg GROUP BY 1, 2, 3 HAVING COUNT(*) >= 200
), ranked AS (
    SELECT *, DENSE_RANK() OVER (ORDER BY dr DESC) AS risk_rank,
           (SELECT AVG(TARGET) FROM applications) AS portfolio_dr
    FROM agg
)
SELECT risk_rank, income_type, occupation, age_group, applications, defaults,
       ROUND(dr * 100, 2) AS default_rate_pct,
       ROUND(dr / portfolio_dr, 2) AS risk_index_vs_avg
FROM ranked WHERE risk_rank <= 15 ORDER BY risk_rank;
