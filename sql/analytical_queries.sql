-- ============================================================
-- SQL Analytical Queries — Banking Churn & Credit Risk
-- Database: banking_analytics  
-- Author: Salma El Moudi
-- ============================================================

-- ── 1. Overall KPIs ──────────────────────────────────────────
SELECT
    COUNT(*)                                    AS total_clients,
    SUM(exited)                                 AS churned,
    ROUND(AVG(exited::numeric) * 100, 2)        AS churn_rate_pct,
    ROUND(AVG(balance), 2)                      AS avg_balance,
    ROUND(AVG(credit_score), 1)                 AS avg_credit_score,
    ROUND(AVG(estimated_salary), 2)             AS avg_salary
FROM fact_customers;

-- ── 2. Churn Rate by Geography ───────────────────────────────
SELECT
    geography,
    COUNT(*)                                    AS total,
    SUM(exited)                                 AS churned,
    ROUND(AVG(exited::numeric) * 100, 2)        AS churn_rate_pct,
    ROUND(AVG(balance), 0)                      AS avg_balance,
    ROUND(AVG(credit_score), 0)                 AS avg_credit_score
FROM fact_customers
GROUP BY geography
ORDER BY churn_rate_pct DESC;

-- ── 3. Churn Rate by Number of Products ─────────────────────
SELECT
    num_products,
    COUNT(*)                                    AS total_clients,
    SUM(exited)                                 AS churned,
    ROUND(AVG(exited::numeric) * 100, 2)        AS churn_rate_pct,
    ROUND(AVG(balance), 0)                      AS avg_balance
FROM fact_customers
GROUP BY num_products
ORDER BY num_products;

-- ── 4. Age Cohort Churn Analysis ────────────────────────────
SELECT
    CASE
        WHEN age BETWEEN 18 AND 25 THEN '18-25'
        WHEN age BETWEEN 26 AND 35 THEN '26-35'
        WHEN age BETWEEN 36 AND 45 THEN '36-45'
        WHEN age BETWEEN 46 AND 55 THEN '46-55'
        ELSE '56+'
    END                                         AS age_cohort,
    COUNT(*)                                    AS total,
    SUM(exited)                                 AS churned,
    ROUND(AVG(exited::numeric) * 100, 2)        AS churn_rate_pct,
    ROUND(AVG(balance), 0)                      AS avg_balance
FROM fact_customers
GROUP BY age_cohort
ORDER BY age_cohort;

-- ── 5. Credit Risk Distribution ──────────────────────────────
SELECT
    credit_risk_label,
    COUNT(*)                                    AS clients,
    SUM(exited)                                 AS churned,
    ROUND(AVG(exited::numeric) * 100, 2)        AS churn_rate_pct,
    ROUND(AVG(credit_score), 0)                 AS avg_credit_score,
    ROUND(AVG(balance), 0)                      AS avg_balance
FROM fact_customers
GROUP BY credit_risk_label
ORDER BY CASE credit_risk_label WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;

-- ── 6. High-Risk Clients Alert List (Priority Intervention) ──
SELECT
    customer_id,
    age,
    geography,
    gender,
    credit_score,
    balance,
    num_products,
    churn_pred_proba,
    credit_risk_label,
    risk_tier
FROM fact_customers
WHERE risk_tier = 'High Risk'
  AND exited = 0  -- Still active, can be retained
  AND churn_pred_proba >= 0.6
ORDER BY churn_pred_proba DESC
LIMIT 100;

-- ── 7. Cross-sell Opportunity: Active Members, Multi-Products ─
SELECT
    num_products,
    is_active_member,
    has_cr_card,
    COUNT(*)                                    AS clients,
    SUM(exited)                                 AS churned,
    ROUND(AVG(exited::numeric) * 100, 2)        AS churn_rate_pct,
    ROUND(AVG(balance), 0)                      AS avg_balance
FROM fact_customers
GROUP BY num_products, is_active_member, has_cr_card
ORDER BY num_products, is_active_member DESC;

-- ── 8. Churn Funnel: From Lead to At-Risk (Window Functions) ─
WITH risk_ranked AS (
    SELECT
        customer_id,
        geography,
        credit_risk_label,
        churn_pred_proba,
        NTILE(5) OVER (ORDER BY churn_pred_proba DESC) AS churn_quintile,
        RANK() OVER (PARTITION BY geography ORDER BY churn_pred_proba DESC) AS geo_rank
    FROM fact_customers
    WHERE exited = 0
)
SELECT
    churn_quintile,
    COUNT(*)                                    AS clients,
    ROUND(AVG(churn_pred_proba) * 100, 1)       AS avg_churn_proba_pct,
    COUNT(CASE WHEN credit_risk_label = 'High' THEN 1 END) AS high_risk_count
FROM risk_ranked
GROUP BY churn_quintile
ORDER BY churn_quintile;

-- ── 9. Balance Segmentation with Running Totals ──────────────
WITH balance_buckets AS (
    SELECT
        customer_id,
        exited,
        balance,
        CASE
            WHEN balance = 0         THEN 'Zero Balance'
            WHEN balance < 50000     THEN 'Low (<50K)'
            WHEN balance < 125000    THEN 'Medium (50-125K)'
            WHEN balance < 200000    THEN 'High (125-200K)'
            ELSE 'Premium (>200K)'
        END AS balance_tier
    FROM fact_customers
)
SELECT
    balance_tier,
    COUNT(*)                                    AS clients,
    SUM(exited)                                 AS churned,
    ROUND(AVG(exited::numeric) * 100, 2)        AS churn_rate_pct,
    ROUND(SUM(balance), 0)                      AS total_balance,
    SUM(COUNT(*)) OVER (ORDER BY COUNT(*) DESC) AS running_client_total
FROM balance_buckets
JOIN fact_customers USING (customer_id)
GROUP BY balance_tier
ORDER BY clients DESC;

-- ── 10. Geography × Gender Churn Matrix ──────────────────────
SELECT
    geography,
    gender,
    COUNT(*)                                    AS total,
    SUM(exited)                                 AS churned,
    ROUND(AVG(exited::numeric) * 100, 2)        AS churn_rate_pct,
    ROUND(AVG(credit_score), 0)                 AS avg_credit_score,
    ROUND(AVG(balance), 0)                      AS avg_balance
FROM fact_customers
GROUP BY geography, gender
ORDER BY geography, churn_rate_pct DESC;

-- ── 11. CTE: Retention Score for Active Clients ──────────────
WITH retention_flags AS (
    SELECT
        customer_id,
        geography,
        CASE WHEN is_active_member = 1 THEN 1 ELSE 0 END        AS active_flag,
        CASE WHEN has_cr_card = 1 THEN 1 ELSE 0 END              AS card_flag,
        CASE WHEN num_products >= 2 THEN 1 ELSE 0 END            AS multi_product_flag,
        CASE WHEN credit_score >= 700 THEN 1 ELSE 0 END          AS good_credit_flag,
        CASE WHEN balance > 50000 THEN 1 ELSE 0 END              AS healthy_balance_flag
    FROM fact_customers
    WHERE exited = 0
)
SELECT
    geography,
    COUNT(*)                                    AS retained_clients,
    ROUND(AVG(active_flag) * 100, 1)            AS pct_active,
    ROUND(AVG(multi_product_flag) * 100, 1)     AS pct_multi_product,
    ROUND(AVG(good_credit_flag) * 100, 1)       AS pct_good_credit,
    ROUND(AVG(active_flag + card_flag + multi_product_flag + good_credit_flag + healthy_balance_flag), 2) AS avg_retention_score
FROM retention_flags
GROUP BY geography
ORDER BY avg_retention_score DESC;

-- ── 12. Model Performance Validation ────────────────────────
-- Compare predicted churn probability vs actual churn by decile
WITH deciled AS (
    SELECT
        exited,
        churn_pred_proba,
        NTILE(10) OVER (ORDER BY churn_pred_proba DESC) AS decile
    FROM fact_customers
)
SELECT
    decile,
    COUNT(*)                                    AS total,
    SUM(exited)                                 AS actual_churned,
    ROUND(AVG(churn_pred_proba) * 100, 1)       AS avg_predicted_pct,
    ROUND(AVG(exited::numeric) * 100, 1)        AS actual_rate_pct
FROM deciled
GROUP BY decile
ORDER BY decile;

-- ── 13. Tenure Analysis: Loyalty vs Churn ────────────────────
SELECT
    tenure,
    COUNT(*)                                    AS clients,
    SUM(exited)                                 AS churned,
    ROUND(AVG(exited::numeric) * 100, 2)        AS churn_rate_pct,
    ROUND(AVG(balance), 0)                      AS avg_balance,
    ROUND(AVG(num_products), 2)                 AS avg_products
FROM fact_customers
GROUP BY tenure
ORDER BY tenure;

-- ── 14. High-Value At-Risk Clients (Revenue Impact) ──────────
SELECT
    customer_id,
    geography,
    age,
    balance,
    credit_score,
    num_products,
    churn_pred_proba,
    risk_tier,
    ROUND(balance * churn_pred_proba, 0)        AS expected_loss_at_risk
FROM fact_customers
WHERE exited = 0
  AND balance > 100000
  AND churn_pred_proba > 0.5
ORDER BY expected_loss_at_risk DESC
LIMIT 50;

-- ── 15. Summary Dashboard View ───────────────────────────────
CREATE OR REPLACE VIEW v_churn_dashboard AS
SELECT
    geography,
    credit_risk_label,
    risk_tier,
    COUNT(*)                                    AS total_clients,
    SUM(exited)                                 AS churned,
    SUM(CASE WHEN exited = 0 AND churn_pred_proba > 0.5 THEN 1 ELSE 0 END) AS at_risk_retained,
    ROUND(AVG(exited::numeric) * 100, 2)        AS churn_rate_pct,
    ROUND(AVG(balance), 0)                      AS avg_balance,
    ROUND(AVG(churn_pred_proba) * 100, 1)       AS avg_churn_proba_pct,
    ROUND(SUM(balance * churn_pred_proba), 0)   AS total_exposure
FROM fact_customers
GROUP BY geography, credit_risk_label, risk_tier;
