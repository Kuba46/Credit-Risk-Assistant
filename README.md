# Credit Risk Assistant

Данный проект представляет собой имитацию реальной банковской задачи: скоринг + чат-бот для оператора/клиента, который объясняет решение по заявке.

Датасет: [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle).

## Технологический стек

- **Python**: pandas, numpy, scikit-learn
- **SQL**: PostgreSQL, Spark SQL
- **Big Data**: PySpark
- **ML**: CatBoost / LogisticRegression, SHAP-интерпретация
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
├── notebooks/             # Jupyter-ноутбуки
├── rag/                   # RAG-пайплайн (Этап 4)
├── api/                   # FastAPI-сервис (Этап 5)
├── src/
│   ├── metrics.py         # PSI, IV/WOE, KS, Gini
│   ├── woe.py             # WOE-энкодер (fit/transform без leakage)
│   ├── features.py        # выгрузка обучающей выборки из Postgres
│   ├── train.py           # обучение LogReg (WOE) vs CatBoost
│   ├── predict.py         # инференс на новых заявках
│   └── shap_analysis.py   # SHAP-интерпретация CatBoost
├── models/                # сохранённые модели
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

## Риск-метрики и модель (LogReg vs CatBoost)

### Запуск

```bash
pip install scikit-learn catboost joblib matplotlib
python src/train.py
python src/shap_analysis.py
```

Требуется доступ к Postgres (`src/features.py` подключается на `localhost:5433`).

### Что сделано

- `src/metrics.py` — PSI, IV/WOE-диагностика, KS, Gini
- `src/woe.py` — WOE-энкодер с честным fit (на train) / transform (на train и test тем же маппингом, без data leakage)
- `src/features.py` — выгрузка обучающей выборки: `application_train` + агрегаты из `bureau` и `previous_application`, посчитанные в SQL (CTE + GROUP BY)
- `src/train.py` — обучение двух моделей и сравнение
- `src/shap_analysis.py` — SHAP-интерпретация CatBoost (глобальная важность + dependence plots + объяснение конкретных решений)

### Результаты

| Модель | AUC | Gini | KS |
|---|---|---|---|
| LogReg (WOE) | 0.7448 | 0.4896 | 0.3738 |
| **CatBoost** | **0.7674** | **0.5349** | **0.4048** |

PSI скора между train и test у обеих моделей ≈ 0.0002–0.0003 — модели стабильны, скор не "уезжает" на новых данных.

Топ фичей по Information Value (LogReg): `EXT_SOURCE_3` (0.41), `EXT_SOURCE_1` (0.35), `EXT_SOURCE_2` (0.30), `bureau_avg_days_credit` (0.13).
Топ фичей по SHAP-важности (CatBoost): `EXT_SOURCE_2`, `EXT_SOURCE_3`, `AMT_GOODS_PRICE`, `EXT_SOURCE_1`, `CODE_GENDER`.

Совпадение топ-фичей между двумя независимыми методами (IV vs SHAP) — хороший сигнал, что значимость этих признаков не артефакт конкретного алгоритма.

### Ключевые находки SHAP-анализа

- **`EXT_SOURCE_1` и `EXT_SOURCE_2`** показывают чистую монотонную зависимость SHAP-вклада от значения фичи — чем выше внешний скоринговый балл, тем сильнее модель снижает оценку риска, эффект стабилен по всей выборке.
- **`EXT_SOURCE_3`** даёт нелинейный "горб" в области малых значений (0.0–0.1) с отдельным кластером точек ровно на x=0. Вероятная причина — пропуски (missing values) в исходных данных, закодированные нулём, смешаны с реальными низкими значениями скоринга. Это согласуется с "thin file" эффектом из Этапа 1 (отсутствие кредитной истории — само по себе риск-фактор, отличный от просто низкого скоринга). **Не устранено в текущей версии** — зафиксировано как известное ограничение; возможное улучшение — разделить на `EXT_SOURCE_3` + бинарный флаг `EXT_SOURCE_3_is_missing`.
- **`CODE_GENDER` входит в топ-5 по важности (SHAP и для CatBoost)** — это fairness-риск, а не просто фича. В реальном банковском скоринге использование пола как предиктора — потенциальная дискриминация по защищённому признаку (fair lending requirements). На продакшен-уровне эту фичу либо исключают, либо проверяют через disparate impact analysis: объясняется ли её вклад другими легитимными факторами, или это прямой дискриминационный эффект. В проекте оставлена для демонстрации SHAP-анализа, но в проде была бы кандидатом на удаление или отдельную проверку.

---

## Дальнейшие планы

- **Построение агента**: RAG-ассистент, который объясняет решение модели на основе внутренних документов (кредитная политика и FAQ) — используя как раз формат вывода `explain_single_client()` из `shap_analysis.py`
- **FastAPI**-обёртка