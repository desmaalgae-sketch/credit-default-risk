-- 06. Default rate by product (contract type) x loan term bucket
WITH t AS (
    SELECT NAME_CONTRACT_TYPE AS product, TARGET, AMT_CREDIT,
           CASE WHEN CREDIT_TERM IS NULL THEN '9. Unknown'
                WHEN CREDIT_TERM < 12 THEN '1. <12'
                WHEN CREDIT_TERM < 24 THEN '2. 12-23'
                WHEN CREDIT_TERM < 36 THEN '3. 24-35'
                ELSE '4. 36+' END AS term_bucket
    FROM applications
)
SELECT product, term_bucket, COUNT(*) AS applications, SUM(TARGET) AS defaults,
       ROUND(AVG(TARGET) * 100, 2) AS default_rate_pct,
       ROUND(AVG(AMT_CREDIT), 0) AS avg_loan,
       ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (PARTITION BY product), 2) AS share_within_product_pct
FROM t GROUP BY product, term_bucket ORDER BY product, term_bucket;
