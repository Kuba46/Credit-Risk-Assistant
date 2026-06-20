# Credit Risk Assistant

Данный проект представляет собой имитацию реальной банковской задачи: скоринг + чат-бот для оператора/клиента, который объясняет решение по заявке.

Датасет: [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle).

## Технологический стек

- **Python**: pandas, numpy, scikit-learn
- **SQL**: PostgreSQL, Spark SQL
- **Big Data**: PySpark
- **ML**: CatBoost / LightGBM
- **LLM / RAG**: FAISS / Chroma + LLM API

## Структура проекта

```
credit-risk-assistant/
├── data/raw/              # исходные CSV
├── sql/
│   ├── indexes.sql        # индексы по ключам джойнов
│   └── eda_queries.sql    # EDA-запросы: CTE, оконные функции, агрегации
├── spark/
│   └── spark_eda.py       # те же EDA-запросы через Spark SQL
├── notebooks/             # Jupyter-ноутбуки с анализом данных ()
├── rag/                   # RAG-пайплайн (В разработке)
├── api/                   # FastAPI-сервис (В разработке)
├── src/                   # обучение и инференс модели (В разработке)
├── docker-compose.yml     # Postgres
├── load_to_postgres.py    # загрузка CSV в Postgres через COPY
└── requirements.txt
```

---

## PostgreSQL: загрузка данных и EDA

### Запуск

```bash
docker-compose up -d
docker ps   # убедиться, что контейнер healthy

pip install -r requirements.txt
python load_to_postgres.py

docker exec -i credit_risk_pg psql -U credit_user -d credit_risk_db < sql/indexes.sql
docker exec -i credit_risk_pg psql -U credit_user -d credit_risk_db < sql/eda_queries.sql
```

### Что сделано

- Все 8 таблиц датасета загружены в Postgres через `COPY` (быстрее, чем `pandas.to_sql` на десятках млн строк):

| Таблица                | Строк      |
|------------------------|------------|
| application_train      | 307,511    |
| application_test       | 48,744     |
| bureau                 | 1,716,428  |
| bureau_balance         | 27,299,925 |
| POS_CASH_balance        | 10,001,358 |
| credit_card_balance     | 3,840,312  |
| previous_application    | 1,670,214  |
| installments_payments   | 13,605,401 |

- Индексы по `SK_ID_CURR` / `SK_ID_PREV` / `SK_ID_BUREAU` для ускорения джойнов.
- 8 EDA-запросов: `GROUP BY` + `CASE WHEN`, `CTE` с подзапросами, оконные функции
  (`RANK() OVER (PARTITION BY ...)`, `SUM(...) OVER ()`, скользящее среднее
  `ROWS BETWEEN ... PRECEDING AND ... FOLLOWING`).

### Ключевые находки EDA

- **Дисбаланс классов**: 91.93% / 8.07% (TARGET=0 / TARGET=1) — accuracy как метрика
  бессмысленна, нужны AUC / Gini / KS.
- **Доход монотонно снижает дефолт**: 8.55% (medium) → 5.80% (very_high).
- **"Thin file" эффект**: у клиентов без кредитной истории в БКИ дефолт-рейт выше
  (10.12%), чем у клиентов с историей — отсутствие истории сам по себе риск-фактор.
- **U-образная зависимость от возраста**: пик риска в 21–23 года (~13%), дальше
  монотонно снижается к 69 годам (~0–4%).
- **Просрочка ≠ дефолт**: многие клиенты с `late_ratio = 1.0` (всегда платят с
  опозданием) при этом не попадают в `TARGET = 1` — нужно агрегировать просрочку
  по величине задержки, а не бинарно.

---

## Spark SQL слой

### Запуск

```bash
pip install pyspark
python spark/spark_eda.py
```

Требуется установленная Java (JDK 11+).

### Что сделано

`spark/spark_eda.py` читает `application_train.csv`, `bureau.csv` и
`previous_application.csv` напрямую (не из Postgres), регистрирует их как temp
views и воспроизводит часть запросов из Этапа 1 через `spark.sql()`:
распределение TARGET, дефолт-рейт по доходным группам, JOIN с подзапросом по
кредитной истории, оконная функция `RANK() OVER (PARTITION BY ...)`.

Цель этапа — не объём данных (они спокойно влезают и в Postgres), а
демонстрация синтаксиса Spark SQL: `spark.read.csv()`, `createOrReplaceTempView`,
`spark.sql()` с CTE и оконными функциями.

Результаты совпадают с Postgres-EDA — кросс-проверка логики между движками.

---

## Дальнейшие планы

- **Метрики**: Риск-метрики PSI, IV, KS, Gini + модель LogReg baseline vs CatBoost
- **Построение агента**: RAG-ассистент, который объясняет решение модели на основе внутренних документов (кредитная политика и FAQ)