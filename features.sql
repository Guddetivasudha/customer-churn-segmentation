-- Clean the raw Telco table and build customer-level features (SQLite).
-- RFM-style scores adapted to a subscription: tenure (loyalty), engagement (number of services) and
-- monetary value (monthly charges), each scored 1-5 with NTILE.

WITH base AS (
    SELECT
        customerID                                                 AS customer_id,
        CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END                  AS churned,
        CAST(tenure AS INTEGER)                                    AS tenure,
        CAST(MonthlyCharges AS REAL)                               AS monthly_charges,
        -- TotalCharges is blank for customers in their first month
        CASE WHEN TRIM(TotalCharges) = '' THEN 0.0 ELSE CAST(TotalCharges AS REAL) END AS total_charges,
        CAST(SeniorCitizen AS INTEGER)                             AS senior_citizen,
        CASE WHEN Partner = 'Yes' THEN 1 ELSE 0 END                AS has_partner,
        CASE WHEN Dependents = 'Yes' THEN 1 ELSE 0 END             AS has_dependents,
        CASE WHEN PaperlessBilling = 'Yes' THEN 1 ELSE 0 END       AS paperless_billing,
        CASE Contract WHEN 'Month-to-month' THEN 1 WHEN 'One year' THEN 12 ELSE 24 END AS contract_months,
        CASE WHEN PaymentMethod LIKE '%automatic%' THEN 1 ELSE 0 END AS auto_pay,
        CASE WHEN PaymentMethod = 'Electronic check' THEN 1 ELSE 0 END AS pays_electronic_check,
        InternetService                                            AS internet_service,
        CASE WHEN PhoneService = 'Yes' THEN 1 ELSE 0 END           AS phone_service,
        CASE WHEN MultipleLines = 'Yes' THEN 1 ELSE 0 END          AS multiple_lines,
        CASE WHEN OnlineSecurity = 'Yes' THEN 1 ELSE 0 END         AS online_security,
        CASE WHEN OnlineBackup = 'Yes' THEN 1 ELSE 0 END           AS online_backup,
        CASE WHEN DeviceProtection = 'Yes' THEN 1 ELSE 0 END       AS device_protection,
        CASE WHEN TechSupport = 'Yes' THEN 1 ELSE 0 END            AS tech_support,
        CASE WHEN StreamingTV = 'Yes' THEN 1 ELSE 0 END            AS streaming_tv,
        CASE WHEN StreamingMovies = 'Yes' THEN 1 ELSE 0 END        AS streaming_movies
    FROM raw_customers
),
features AS (
    SELECT
        *,
        phone_service + multiple_lines + CASE WHEN internet_service <> 'No' THEN 1 ELSE 0 END
            + online_security + online_backup + device_protection + tech_support
            + streaming_tv + streaming_movies                       AS n_services,
        online_security + tech_support                              AS n_support_services,
        CASE WHEN tenure > 0 THEN total_charges / tenure ELSE monthly_charges END AS avg_monthly_spend
    FROM base
)
SELECT
    *,
    monthly_charges - avg_monthly_spend           AS price_increase,   -- current bill vs historical average
    NTILE(5) OVER (ORDER BY tenure)               AS tenure_score,
    NTILE(5) OVER (ORDER BY n_services)           AS engagement_score,
    NTILE(5) OVER (ORDER BY monthly_charges)      AS monetary_score
FROM features
ORDER BY customer_id;
