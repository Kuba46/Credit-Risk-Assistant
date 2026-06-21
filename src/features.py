"""
Сборка обучающей выборки из Postgres.

application_train + агрегаты из:
  - bureau (история кредитов в БКИ)
  - previous_application (предыдущие заявки в Home Credit)

Агрегаты считаются прямо в SQL (CTE + GROUP BY), а не в pandas — так нагрузка
по агрегации ложится на базу, а не на память Python-процесса.
"""

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

DB_URL = "postgresql://credit_user:credit_pass@localhost:5433/credit_risk_db"

FEATURES_QUERY = """
WITH bureau_agg AS (
    SELECT
        "SK_ID_CURR",
        COUNT(*) AS bureau_n_credits,
        SUM(CASE WHEN "CREDIT_ACTIVE" = 'Active' THEN 1 ELSE 0 END) AS bureau_n_active,
        AVG("DAYS_CREDIT") AS bureau_avg_days_credit,
        SUM(COALESCE("AMT_CREDIT_SUM_DEBT", 0)) AS bureau_total_debt,
        SUM(COALESCE("AMT_CREDIT_SUM", 0)) AS bureau_total_credit_sum,
        MAX(COALESCE("AMT_CREDIT_MAX_OVERDUE", 0)) AS bureau_max_overdue
    FROM bureau
    GROUP BY "SK_ID_CURR"
),
prev_app_agg AS (
    SELECT
        "SK_ID_CURR",
        COUNT(*) AS prev_n_applications,
        SUM(CASE WHEN "NAME_CONTRACT_STATUS" = 'Approved' THEN 1 ELSE 0 END) AS prev_n_approved,
        SUM(CASE WHEN "NAME_CONTRACT_STATUS" = 'Refused' THEN 1 ELSE 0 END) AS prev_n_refused,
        AVG("AMT_CREDIT") AS prev_avg_amt_credit,
        AVG("AMT_ANNUITY") AS prev_avg_amt_annuity
    FROM previous_application
    GROUP BY "SK_ID_CURR"
)
SELECT
    a."SK_ID_CURR",
    a."TARGET",
    a."AMT_INCOME_TOTAL",
    a."AMT_CREDIT",
    a."AMT_ANNUITY",
    a."AMT_GOODS_PRICE",
    a."DAYS_BIRTH",
    a."DAYS_EMPLOYED",
    a."DAYS_REGISTRATION",
    a."CNT_CHILDREN",
    a."CNT_FAM_MEMBERS",
    a."NAME_CONTRACT_TYPE",
    a."NAME_INCOME_TYPE",
    a."NAME_EDUCATION_TYPE",
    a."NAME_FAMILY_STATUS",
    a."NAME_HOUSING_TYPE",
    a."CODE_GENDER",
    a."FLAG_OWN_CAR",
    a."FLAG_OWN_REALTY",
    a."EXT_SOURCE_1",
    a."EXT_SOURCE_2",
    a."EXT_SOURCE_3",
    COALESCE(b.bureau_n_credits, 0) AS bureau_n_credits,
    COALESCE(b.bureau_n_active, 0) AS bureau_n_active,
    b.bureau_avg_days_credit,
    COALESCE(b.bureau_total_debt, 0) AS bureau_total_debt,
    COALESCE(b.bureau_total_credit_sum, 0) AS bureau_total_credit_sum,
    COALESCE(b.bureau_max_overdue, 0) AS bureau_max_overdue,
    COALESCE(p.prev_n_applications, 0) AS prev_n_applications,
    COALESCE(p.prev_n_approved, 0) AS prev_n_approved,
    COALESCE(p.prev_n_refused, 0) AS prev_n_refused,
    p.prev_avg_amt_credit,
    p.prev_avg_amt_annuity
FROM application_train a
LEFT JOIN bureau_agg b ON a."SK_ID_CURR" = b."SK_ID_CURR"
LEFT JOIN prev_app_agg p ON a."SK_ID_CURR" = p."SK_ID_CURR"
"""


def get_engine():
    return create_engine(DB_URL)


def load_training_data() -> pd.DataFrame:
    """Загружает полную обучающую выборку с агрегированными фичами."""
    engine = get_engine()
    df = pd.read_sql(FEATURES_QUERY, engine)

    # Несколько производных фич, которые дешевле считать в pandas, чем в SQL
    df["prev_approval_rate"] = df["prev_n_approved"] / df["prev_n_applications"].replace(0, np.nan)
    df["credit_to_income_ratio"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["annuity_to_income_ratio"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["age_years"] = -df["DAYS_BIRTH"] / 365.25
    df["employed_years"] = (-df["DAYS_EMPLOYED"] / 365.25).where(df["DAYS_EMPLOYED"] < 0)  # 365243 = "не работает", фильтруем

    return df


if __name__ == "__main__":
    data = load_training_data()
    print(f"Загружено {len(data):,} строк, {data.shape[1]} столбцов")
    print(data["TARGET"].value_counts(normalize=True))