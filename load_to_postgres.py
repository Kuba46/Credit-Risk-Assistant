import os
import pandas as pd
import psycopg2

DB_CONFIG = dict(
    host="localhost",
    port=5433,
    dbname="credit_risk_db",
    user="credit_user",
    password="credit_pass",
)

RAW_DIR = "data/raw"

FILE_TO_TABLE = {
    "application_train.csv": "application_train",
    "application_test.csv": "application_test",
    "bureau_balance.csv": "bureau_balance",
    "bureau.csv": "bureau",
    "credit_card_balance.csv": "credit_card_balance",
    "POS_CASH_balance.csv": "POS_CASH_balance",
    "previous_application.csv": "previous_application",
    "installments_payments.csv": "installments_payments",
}

def infer_pg_type(dtype) -> str:
    if pd.api.types.is_integer_dtype(dtype):
        return "BIGINT"
    if pd.api.types.is_float_dtype(dtype):
        return "DOUBLE PRECISION"
    return "TEXT"


def build_create_table_query(table_name: str, csv_path: str, sample_rows: int = 5000) -> tuple[str, list[str]]:
    sample = pd.read_csv(csv_path, nrows=sample_rows)
    columns = list(sample.columns)
    
    col_defs = []
    for col in columns:
        pg_type = infer_pg_type(sample[col].dtype)
        col_defs.append(f'"{col}" {pg_type}')

    ddl = f'DROP TABLE IF EXISTS "{table_name}";\n'
    ddl += f'CREATE TABLE "{table_name}" (\n    ' + ",\n    ".join(col_defs) + "\n);"
    return ddl, columns


def load_csv_via_copy(conn, table_name: str, csv_path: str, columns: list[str]):
    cols_sql = ", ".join(f'"{c}"' for c in columns)
    copy_sql = (
        f'COPY "{table_name}" ({cols_sql}) '
        f"FROM STDIN WITH (FORMAT csv, HEADER true, NULL '')"
    )

    with conn.cursor() as cur:
        with open(csv_path, "r", encoding="utf-8") as f:
            cur.copy_expert(copy_sql, f)
    conn.commit()


def main():
    conn = psycopg2.connect(**DB_CONFIG)
    print("Подключение к базе данных успешно установлено.")

    for filename, table_name in FILE_TO_TABLE.items():
        csv_path = os.path.join(RAW_DIR, filename)
        if not os.path.exists(csv_path):
            print(f" {filename} не найден в {RAW_DIR}. Пропускаем.")
            continue

        print(f"-> Загрузка {filename} в таблицу {table_name}...")
        ddl, columns = build_create_table_query(table_name, csv_path)
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()

        load_csv_via_copy(conn, table_name, csv_path, columns)

        with conn.cursor() as cur:
            cur.execute(f'SELECT COUNT(*) FROM "{table_name}";')
            count = cur.fetchone()[0]
        print(f"   Загружено {count} строк в {table_name}.")

    conn.close()
    print("Все файлы успешно загружены. Подключение закрыто.")


if __name__ == "__main__":
    main()