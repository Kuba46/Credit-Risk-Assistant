"""
SHAP-анализ модели CatBoost.

Зачем это нужно риск-команде: CatBoost точнее LogReg, но менее прозрачен.
SHAP позволяет объяснить:
  1) глобально — какие фичи в среднем сильнее всего двигают предсказание
  2) локально — почему именно ЭТОМУ клиенту присвоен именно ТАКОЙ скор
     (это прямое требование к объяснимым решениям в кредитном скоринге,
     и то, что в Этапе 4 будет проговаривать RAG-ассистент клиенту/оператору)

Использует встроенный в CatBoost расчёт SHAP (без отдельной библиотеки shap) —
get_feature_importance(type="ShapValues") отдаёт точно такие же значения,
как библиотека shap.TreeExplainer, но без проблем совместимости версий.

Запуск:
    python src/shap_analysis.py
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

from features import load_training_data
from train import ALL_FEATURES, CATEGORICAL_FEATURES, TARGET


def load_test_split():
    """Воспроизводим тот же train/test split, что и в train.py (random_state=42)."""
    df = load_training_data()
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df[TARGET]
    )
    return train_df, test_df


def compute_shap_values(model: CatBoostClassifier, df: pd.DataFrame) -> np.ndarray:
    X = df[ALL_FEATURES]
    pool = Pool(X, df[TARGET], cat_features=CATEGORICAL_FEATURES)
    # shape: (n_samples, n_features + 1) — последний столбец это base_value (expected value)
    shap_values = model.get_feature_importance(data=pool, type="ShapValues")
    return shap_values


def plot_global_importance(shap_values: np.ndarray, feature_names: list[str], top_n: int = 15):
    """Глобальная важность фичей по среднему |SHAP| — аналог summary_plot."""
    mean_abs_shap = np.abs(shap_values[:, :-1]).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).head(top_n)

    plt.figure(figsize=(8, 6))
    plt.barh(importance_df["feature"][::-1], importance_df["mean_abs_shap"][::-1])
    plt.xlabel("Средний |SHAP value|")
    plt.title("Глобальная важность фичей (CatBoost SHAP)")
    plt.tight_layout()
    plt.savefig("figures/shap_global_importance.png", dpi=120)
    print("Сохранено: figures/shap_global_importance.png")

    print("\nТоп-15 фичей по среднему |SHAP|:")
    print(importance_df.to_string(index=False))


def explain_single_client(
    shap_values: np.ndarray,
    df: pd.DataFrame,
    feature_names: list[str],
    row_idx: int,
    top_n: int = 8,
):
    """
    Локальное объяснение одного решения — то, что должен будет проговаривать
    RAG-ассистент клиенту/оператору в Этапе 4.
    """
    client_shap = shap_values[row_idx, :-1]
    base_value = shap_values[row_idx, -1]
    client_row = df.iloc[row_idx]

    contributions = pd.DataFrame({
        "feature": feature_names,
        "value": [client_row[f] for f in feature_names],
        "shap_contribution": client_shap,
    }).sort_values("shap_contribution", key=abs, ascending=False).head(top_n)

    print(f"\n=== Объяснение решения: SK_ID_CURR={client_row['SK_ID_CURR']} ===")
    print(f"Фактический TARGET: {client_row[TARGET]}")
    print(f"Базовое значение модели (среднее по выборке, в логитах): {base_value:.4f}")
    print(f"\nТоп-{top_n} факторов, повлиявших на решение:")
    for _, row in contributions.iterrows():
        direction = "повышает риск" if row["shap_contribution"] > 0 else "снижает риск"
        print(f"  {row['feature']:<28} = {row['value']!s:<15} | вклад: {row['shap_contribution']:+.4f} ({direction})")

    return contributions


def plot_dependence(
    shap_values: np.ndarray,
    df: pd.DataFrame,
    feature_names: list[str],
    feature: str,
    color_by: str | None = None,
):
    """
    SHAP dependence plot: как вклад фичи в предсказание меняется в зависимости
    от её значения — показывает реальное направление эффекта по всей выборке,
    а не по одному клиенту (в отличие от локальных объяснений).

    color_by — опционально, вторая фича для подсветки взаимодействия (как цвет точек).
    """
    feature_idx = feature_names.index(feature)
    feature_values = df[feature].astype(float)
    shap_for_feature = shap_values[:, feature_idx]

    plt.figure(figsize=(7, 5))

    if color_by is not None and color_by in df.columns:
        color_values = pd.to_numeric(df[color_by], errors="coerce")
        scatter = plt.scatter(
            feature_values, shap_for_feature,
            c=color_values, cmap="coolwarm", alpha=0.4, s=8,
        )
        plt.colorbar(scatter, label=color_by)
    else:
        plt.scatter(feature_values, shap_for_feature, alpha=0.3, s=8, color="steelblue")

    plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.xlabel(feature)
    plt.ylabel(f"SHAP-вклад {feature}")
    plt.title(f"SHAP dependence: {feature}")
    plt.tight_layout()

    filename = f"figures/shap_dependence_{feature}.png"
    plt.savefig(filename, dpi=120)
    plt.close()
    print(f"Сохранено: {filename}")


def main():
    os.makedirs("figures", exist_ok=True)
    print("Загрузка модели и тестовой выборки...")
    model = CatBoostClassifier()
    model.load_model("models/catboost.cbm")

    _, test_df = load_test_split()
    test_df = test_df.reset_index(drop=True)

    print(f"Расчёт SHAP-значений для {len(test_df):,} строк test-выборки...")
    shap_values = compute_shap_values(model, test_df)

    plot_global_importance(shap_values, ALL_FEATURES)

    print("\nПостроение SHAP dependence plots для EXT_SOURCE_1/2/3...")
    for ext_source in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        plot_dependence(shap_values, test_df, ALL_FEATURES, feature=ext_source)

    # Локальное объяснение для пары конкретных клиентов: один из дефолтников, один — нет
    defaulters = test_df[test_df[TARGET] == 1].index
    non_defaulters = test_df[test_df[TARGET] == 0].index

    if len(defaulters) > 0:
        explain_single_client(shap_values, test_df, ALL_FEATURES, row_idx=defaulters[0])
    if len(non_defaulters) > 0:
        explain_single_client(shap_values, test_df, ALL_FEATURES, row_idx=non_defaulters[0])


if __name__ == "__main__":
    main()