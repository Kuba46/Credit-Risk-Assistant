"""
Обучение и сравнение двух моделей кредитного скоринга:

1.  Логистическая регрессия на WOE-преобразованных признаках - baseline,
    стандарт банковской индустрии: интерпретируемый, легко объяснить
    регулятору/риск-комитету "почему отказали".
2.  CatBoost на исходных признаках - сильнее по метрикам, но менее прозрачен
    (компенсируется SHAP-анализом, см. notebooks/).
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier, Pool

from features import load_training_data
from metrics import summarize_metrics, calculate_psi
from woe import WOEEncoder

NUMERIC_FEATURES = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION",
    "CNT_CHILDREN", "CNT_FAM_MEMBERS",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "bureau_n_credits", "bureau_n_active", "bureau_avg_days_credit",
    "bureau_total_debt", "bureau_total_credit_sum", "bureau_max_overdue",
    "prev_n_applications", "prev_n_approved", "prev_n_refused",
    "prev_avg_amt_credit", "prev_avg_amt_annuity",
    "prev_approval_rate", "credit_to_income_ratio", "annuity_to_income_ratio",
    "age_years", "employed_years",
]

CATEGORICAL_FEATURES = [
    "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "CODE_GENDER",
    "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "TARGET"


def train_logreg_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Обучение логистической регрессии на WOE-признаках."""
    woe_encoder = WOEEncoder(bins=10)
    woe_encoder.fit(train_df, target=TARGET, features=ALL_FEATURES)

    iv_report = woe_encoder.iv_report()
    print("\nТоп-10 фичей по Information Value:")
    print(iv_report.head(10).to_string(index=False))

    selected_features = iv_report[(iv_report["iv"] >= 0.02) & (iv_report["iv"] <= 0.5)]["feature"].tolist()
    print(f"\nОтобрано {len(selected_features)} фичей из {len(ALL_FEATURES)} (по критерию IV)")

    woe_cols = [f"{f}_woe" for f in selected_features]
    X_train = woe_encoder.transform(train_df, selected_features)[woe_cols]
    X_test = woe_encoder.transform(test_df, selected_features)[woe_cols]
    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)

    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]

    print("\nМетрики на train:", summarize_metrics(y_train, train_proba))
    print("Метрики на test: ", summarize_metrics(y_test, test_proba))

    # PSI на скоре модели train vs test — sanity-check на стабильность
    score_psi = calculate_psi(train_proba, test_proba, buckets=10)
    print(f"PSI(score, train vs test) = {score_psi:.4f} ({'стабильно' if score_psi < 0.1 else 'есть дрифт, проверить'})")

    return model, woe_encoder, selected_features, test_proba


def train_catboost(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Обучение CatBoost на исходных признаках."""
    print("\n--- CatBoost ---")

    X_train = train_df[ALL_FEATURES]
    X_test = test_df[ALL_FEATURES]
    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    train_pool = Pool(X_train, y_train, cat_features=CATEGORICAL_FEATURES)
    test_pool = Pool(X_test, y_test, cat_features=CATEGORICAL_FEATURES)

    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        eval_metric="AUC",
        loss_function="Logloss",
        class_weights=[1, (y_train == 0).sum() / (y_train == 1).sum()],
        random_seed=42,
        early_stopping_rounds=50,
        verbose=100,
    )
    model.fit(train_pool, eval_set=test_pool)

    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]

    print("\nМетрики на train:", summarize_metrics(y_train, train_proba))
    print("Метрики на test: ", summarize_metrics(y_test, test_proba))

    score_psi = calculate_psi(train_proba, test_proba, buckets=10)
    print(f"PSI(score, train vs test) = {score_psi:.4f} ({'стабильно' if score_psi < 0.1 else 'есть дрифт, проверить'})")

    # Топ фичей по важности
    importances = pd.DataFrame({
        "feature": ALL_FEATURES,
        "importance": model.get_feature_importance(train_pool),
    }).sort_values("importance", ascending=False)
    print("\nТоп-10 фичей по важности (CatBoost):")
    print(importances.head(10).to_string(index=False))

    return model, test_proba


def main():
    print("Загрузка данных из Postgres...")
    df = load_training_data()
    print(f"Загружено {len(df):,} строк")

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df[TARGET]
    )
    print(f"Train: {len(train_df):,}, Test: {len(test_df):,}")

    logreg_model, woe_encoder, selected_features, logreg_test_proba = train_logreg_baseline(train_df, test_df)
    catboost_model, catboost_test_proba = train_catboost(train_df, test_df)

    print("\n=== Итоговое сравнение на test ===")
    comparison = pd.DataFrame([
        {"model": "LogReg (WOE)", **summarize_metrics(test_df[TARGET], logreg_test_proba)},
        {"model": "CatBoost", **summarize_metrics(test_df[TARGET], catboost_test_proba)},
    ])
    print(comparison.to_string(index=False))

    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"model": logreg_model, "woe_encoder": woe_encoder, "features": selected_features},
        "models/logreg_woe.pkl",
    )
    catboost_model.save_model("models/catboost.cbm")
    print("\nМодели сохранены в папке 'models/'")


if __name__ == "__main__":
    main()