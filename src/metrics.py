"""
Риск-метрики, используемые в кредитном скоринге.

- PSI (Population Stability Index) — насколько распределение фичи "сдвинулось"
  между двумя выборками (например, train vs test, или train vs текущий поток
  заявок). PSI > 0.25 обычно считается сигналом значимого дрифта.
- IV (Information Value) / WOE (Weight of Evidence) — насколько фича разделяет
  классы TARGET=0 / TARGET=1. IV < 0.02 — фича бесполезна, IV > 0.3 — подозрительно
  сильная (возможен data leakage, стоит перепроверить).
- KS (Kolmogorov-Smirnov statistic) — максимальное расстояние между кумулятивными
  распределениями скоров для класса 0 и класса 1. Используется как метрика
  разделяющей способности модели наравне с AUC.
- Gini = 2 * AUC - 1 — стандартная метрика для скоринговых моделей в банковской
  практике (более привычна риск-менеджерам, чем AUC).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """
    PSI между двумя выборками одной непрерывной фичи.

    expected — базовое распределение (например, train)
    actual   — распределение для сравнения (например, test / новый поток)
    """
    expected = pd.Series(expected).dropna()
    actual = pd.Series(actual).dropna()

    # Бины строим по квантилям expected-выборки — так каждый бин
    # изначально содержит ~равную долю наблюдений
    breakpoints = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    breakpoints = np.unique(breakpoints)  # на случай повторяющихся квантилей

    expected_counts = pd.cut(expected, bins=breakpoints).value_counts(sort=False)
    actual_counts = pd.cut(actual, bins=breakpoints).value_counts(sort=False)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    # Защита от деления на ноль / log(0)
    epsilon = 1e-4
    expected_pct = expected_pct.replace(0, epsilon)
    actual_pct = actual_pct.replace(0, epsilon)

    psi_values = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
    return float(psi_values.sum())


def calculate_iv_woe(df: pd.DataFrame, feature: str, target: str, bins: int = 10) -> tuple[float, pd.DataFrame]:
    """
    Считает Information Value и таблицу WOE по бинам для одной фичи.

    Возвращает (iv_total, woe_table).
    woe_table содержит по каждому бину: границы, n_good, n_bad, woe, вклад в iv.
    """
    data = df[[feature, target]].copy()
    data = data.dropna(subset=[feature])

    if pd.api.types.is_numeric_dtype(data[feature]) and data[feature].nunique() > bins:
        data["bin"] = pd.qcut(data[feature], q=bins, duplicates="drop")
    else:
        data["bin"] = data[feature]

    grouped = data.groupby("bin")[target].agg(n_total="count", n_bad="sum")
    grouped["n_good"] = grouped["n_total"] - grouped["n_bad"]

    total_good = grouped["n_good"].sum()
    total_bad = grouped["n_bad"].sum()

    epsilon = 0.5  # защита от деления на ноль в бинах с 0 наблюдений одного класса
    grouped["pct_good"] = (grouped["n_good"] + epsilon) / (total_good + epsilon * len(grouped))
    grouped["pct_bad"] = (grouped["n_bad"] + epsilon) / (total_bad + epsilon * len(grouped))

    grouped["woe"] = np.log(grouped["pct_good"] / grouped["pct_bad"])
    grouped["iv_contribution"] = (grouped["pct_good"] - grouped["pct_bad"]) * grouped["woe"]

    iv_total = float(grouped["iv_contribution"].sum())
    return iv_total, grouped.reset_index()


def interpret_iv(iv: float) -> str:
    """Стандартная интерпретация силы фичи по IV (банковская практика)."""
    if iv < 0.02:
        return "бесполезная"
    elif iv < 0.1:
        return "слабая"
    elif iv < 0.3:
        return "средняя"
    elif iv < 0.5:
        return "сильная"
    else:
        return "подозрительно сильная (проверить на leakage)"


def calculate_ks(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    KS-statistic: максимальное расстояние между кумулятивными TPR и FPR.
    Эквивалентно максимальному разрыву между ROC-кривой и диагональю.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def calculate_gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Gini = 2 * AUC - 1."""
    auc = roc_auc_score(y_true, y_score)
    return float(2 * auc - 1)


def summarize_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Сводка метрик качества модели для отчёта/сравнения."""
    auc = roc_auc_score(y_true, y_score)
    return {
        "AUC": round(auc, 4),
        "Gini": round(2 * auc - 1, 4),
        "KS": round(calculate_ks(y_true, y_score), 4),
    }