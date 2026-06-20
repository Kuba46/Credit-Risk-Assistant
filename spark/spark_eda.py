"""
Spark SQL EDA по Home Credit Default Risk.

Цель этапа — продемонстрировать синтаксис Spark SQL: чтение CSV в DataFrame,
регистрация temp view, запросы с CASE/GROUP BY/JOIN/оконными функциями
через spark.sql(), а не через DataFrame API.

Запуск:
    python spark/spark_eda.py

Требования:
    - установленная Java. Spark требует Java для работы.
     Убедитесь, что Java установлена и доступна в PATH.
     На Windows может потребоваться установить JAVA_HOME.
     На Linux/Mac обычно Java уже есть или устанавливается через пакетный менеджер.
     Проверить установку Java можно командой:
        java -version
    
    - pip install pyspark
"""

import os
from pyspark.sql import SparkSession

RAW_DIR = "data/raw"


def get_spark() -> SparkSession:
    spark = (
        SparkSession.builder
        .appName("CreditRiskEDA")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_tables(spark: SparkSession):
    app_train = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(os.path.join(RAW_DIR, "application_train.csv"))
    )
    bureau = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(os.path.join(RAW_DIR, "bureau.csv"))
    )
    previous_application = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(os.path.join(RAW_DIR, "previous_application.csv"))
    )

    app_train.createOrReplaceTempView("application_train")
    bureau.createOrReplaceTempView("bureau")
    previous_application.createOrReplaceTempView("previous_application")

    return app_train, bureau, previous_application


def run_queries(spark: SparkSession):
    print("\n==1: Распределение TARGET")
    spark.sql("""
        SELECT 
            TARGET, 
            COUNT(*) AS n_clients,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
        FROM application_train
        GROUP BY TARGET
    """).show()

    print("\n=== 2. Дефолт-рейт по доходным группам (CASE WHEN) ===")
    spark.sql("""
        SELECT
            CASE
                WHEN AMT_INCOME_TOTAL < 100000 THEN 'low'
                WHEN AMT_INCOME_TOTAL < 200000 THEN 'medium'
                WHEN AMT_INCOME_TOTAL < 400000 THEN 'high'
                ELSE 'very_high'
            END AS income_bucket,
            COUNT(*) AS n_clients,
            ROUND(AVG(TARGET), 4) AS default_rate
        FROM application_train
        GROUP BY income_bucket
        ORDER BY default_rate DESC
    """).show()

    print("\n=== 3. Дефолт-рейт по количеству кредитов в БКИ (подзапрос + JOIN) ===")
    spark.sql("""
        WITH bureau_counts AS (
            SELECT SK_ID_CURR, COUNT(*) AS n_previous_credits
            FROM bureau
            GROUP BY SK_ID_CURR
        )
        SELECT
            CASE
                WHEN bc.n_previous_credits IS NULL THEN '0'
                WHEN bc.n_previous_credits <= 2 THEN '1-2'
                WHEN bc.n_previous_credits <= 5 THEN '3-5'
                ELSE '6+'
            END AS credit_history_bucket,
            COUNT(*) AS n_clients,
            ROUND(AVG(a.TARGET), 4) AS default_rate
        FROM application_train a
        LEFT JOIN bureau_counts bc ON a.SK_ID_CURR = bc.SK_ID_CURR
        GROUP BY credit_history_bucket
        ORDER BY default_rate DESC
    """).show()

    print("\n=== 4. Процент одобрения предыдущих заявок по типу контракта (оконная функция) ===")
    spark.sql("""
        SELECT
            NAME_CONTRACT_TYPE,
            NAME_CONTRACT_STATUS,
            COUNT(*) AS n,
            ROUND(
                100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY NAME_CONTRACT_TYPE),
                2
            ) AS pct_within_contract_type
        FROM previous_application
        GROUP BY NAME_CONTRACT_TYPE, NAME_CONTRACT_STATUS
        ORDER BY NAME_CONTRACT_TYPE, n DESC
    """).show(20)

    print("\n=== 5. Ранжирование клиентов по сумме кредита внутри типа дохода (RANK OVER) ===")
    spark.sql("""
        SELECT
            SK_ID_CURR,
            AMT_INCOME_TOTAL,
            AMT_CREDIT,
            NAME_INCOME_TYPE,
            RANK() OVER (
                PARTITION BY NAME_INCOME_TYPE
                ORDER BY AMT_CREDIT DESC
            ) AS credit_rank_within_income_type
        FROM application_train
        ORDER BY NAME_INCOME_TYPE, credit_rank_within_income_type
    """).show(15)


def main():
    spark = get_spark()
    print("Spark-сессия запущена.")

    load_tables(spark)
    print("Данные загружены и зарегистрированы как temp views.")
    run_queries(spark)
    spark.stop()
    print("\nSpark-сессия остановлена.")


if __name__ == "__main__":
    main()