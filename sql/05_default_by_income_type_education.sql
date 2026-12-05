-- 05. Default rate by income type x education, ranked within each income type (DENSE_RANK)
WITH cell AS (
    SELECT NAME_INCOME_TYPE AS income_type, NAME_EDUCATION_TYPE AS education,
           COUNT(*) AS applications, SUM(TARGET) AS defaults, AVG(TARGET) AS dr
    FROM applications GROUP BY 1, 2
    HAVING COUNT(*) >= 50
)
SELECT income_type, education, applications, defaults,
       ROUND(dr * 100, 2) AS default_rate_pct,
       DENSE_RANK() OVER (PARTITION BY income_type ORDER BY dr DESC) AS rank_within_income_type
FROM cell ORDER BY income_type, rank_within_income_type;
