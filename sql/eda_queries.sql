-- =============================================================
-- EDA-запросы по Home Credit Default Risk
-- Цель: продемонстрировать агрегации, CTE и оконные функции
-- =============================================================

-- 1. Доля дефолтов
SELECT
    "TARGET",
    COUNT(*) AS n_clients,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM application_train
GROUP BY "TARGET";


-- 2. Доля дефолтов по доходным группам
SELECT
    CASE
        WHEN "AMT_INCOME_TOTAL" < 100000 THEN 'low'
        WHEN "AMT_INCOME_TOTAL" < 200000 THEN 'medium'
        WHEN "AMT_INCOME_TOTAL" < 400000 THEN 'high'
        ELSE 'very_high'
    END AS income_bucket,
    COUNT(*) AS n_clients,
    ROUND(AVG("TARGET")::numeric, 4) AS default_rate
FROM application_train
GROUP BY income_bucket
ORDER BY default_rate DESC;


-- 3. CTE: количество предыдущих кредитов в БКИ на клиента + их дефолт-рейт
WITH bureau_counts AS (
    SELECT
        "SK_ID_CURR",
        COUNT(*) AS n_previous_credits
    FROM bureau
    GROUP BY "SK_ID_CURR"
)
SELECT
    CASE
        WHEN bc.n_previous_credits IS NULL THEN '0'
        WHEN bc.n_previous_credits <= 2 THEN '1-2'
        WHEN bc.n_previous_credits <= 5 THEN '3-5'
        ELSE '6+'
    END AS credit_history_bucket,
    COUNT(*) AS n_clients,
    ROUND(AVG(a."TARGET")::numeric, 4) AS default_rate
FROM application_train a
LEFT JOIN bureau_counts bc ON a."SK_ID_CURR" = bc."SK_ID_CURR"
GROUP BY credit_history_bucket
ORDER BY default_rate DESC;


-- 4. Оконная функция: ранжирование клиентов по сумме кредита внутри
--    своей доходной группы (RANK OVER PARTITION BY)
SELECT
    "SK_ID_CURR",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "NAME_INCOME_TYPE",
    RANK() OVER (
        PARTITION BY "NAME_INCOME_TYPE"
        ORDER BY "AMT_CREDIT" DESC
    ) AS credit_rank_within_income_type
FROM application_train
ORDER BY "NAME_INCOME_TYPE", credit_rank_within_income_type
LIMIT 50;


-- 5. Доля просроченных платежей на клиента (installments_payments)
--    + связь с TARGET
WITH late_payments AS (
    SELECT
        "SK_ID_CURR",
        COUNT(*) AS n_installments,
        SUM(
            CASE WHEN "DAYS_ENTRY_PAYMENT" > "DAYS_INSTALMENT" THEN 1 ELSE 0 END
        ) AS n_late
    FROM installments_payments
    GROUP BY "SK_ID_CURR"
)
SELECT
    lp."SK_ID_CURR",
    lp.n_installments,
    lp.n_late,
    ROUND(lp.n_late::numeric / lp.n_installments, 3) AS late_ratio,
    a."TARGET"
FROM late_payments lp
JOIN application_train a ON a."SK_ID_CURR" = lp."SK_ID_CURR"
WHERE lp.n_installments > 5
ORDER BY late_ratio DESC
LIMIT 50;


-- 6. Скользящее среднее дефолт-рейта по возрастным группам
--    (оконная функция со скользящим окном)
WITH age_default AS (
    SELECT
        FLOOR(-1 * "DAYS_BIRTH" / 365.0)::int AS age,
        AVG("TARGET")::numeric AS default_rate
    FROM application_train
    GROUP BY age
)
SELECT
    age,
    ROUND(default_rate, 4) AS default_rate,
    ROUND(
        AVG(default_rate) OVER (
            ORDER BY age
            ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING
        ), 4
    ) AS rolling_avg_default_rate
FROM age_default
ORDER BY age;


-- 7. Процент одобрения предыдущих заявок по типу контракта
SELECT
    "NAME_CONTRACT_TYPE",
    "NAME_CONTRACT_STATUS",
    COUNT(*) AS n,
    ROUND(
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY "NAME_CONTRACT_TYPE"),
        2
    ) AS pct_within_contract_type
FROM previous_application
GROUP BY "NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS"
ORDER BY "NAME_CONTRACT_TYPE", n DESC;


-- 8. Кумулятивное количество новых клиентов по дате регистрации
--    заявки (оконная функция SUM OVER с накоплением)
WITH daily_counts AS (
    SELECT
        FLOOR("DAYS_REGISTRATION" / 30)::int AS months_since_registration,
        COUNT(*) AS n_clients
    FROM application_train
    GROUP BY months_since_registration
)
SELECT
    months_since_registration,
    n_clients,
    SUM(n_clients) OVER (ORDER BY months_since_registration) AS cumulative_clients
FROM daily_counts
ORDER BY months_since_registration
LIMIT 50;