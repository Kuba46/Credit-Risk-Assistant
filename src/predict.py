"""
Скоринг новых заявок сохранёнными моделями.
"""

import joblib
import pandas as pd
from catboost import CatBoostClassifier

from train import ALL_FEATURES, CATEGORICAL_FEATURES


def load_models(models_dir: str = "models"):
    logreg_bundle = joblib.load(f"{models_dir}/logreg_woe.joblib")

    catboost_model = CatBoostClassifier()
    catboost_model.load_model(f"{models_dir}/catboost.cbm")

    return logreg_bundle, catboost_model


def score_logreg(logreg_bundle: dict, applications: pd.DataFrame) -> pd.Series:
    model = logreg_bundle["model"]
    woe_encoder = logreg_bundle["woe_encoder"]
    features = logreg_bundle["features"]

    woe_cols = [f"{f}_woe" for f in features]
    X = woe_encoder.transform(applications, features)[woe_cols]
    return pd.Series(model.predict_proba(X)[:, 1], index=applications.index, name="logreg_score")


def score_catboost(catboost_model: CatBoostClassifier, applications: pd.DataFrame) -> pd.Series:
    X = applications[ALL_FEATURES]
    return pd.Series(catboost_model.predict_proba(X)[:, 1], index=applications.index, name="catboost_score")


def decision_from_score(score: float, threshold: float = 0.5) -> str:
    return "reject" if score >= threshold else "approve"


def main():
    from features import load_training_data

    print("Загрузка моделей...")
    logreg_bundle, catboost_model = load_models()

    print("Загрузка примера заявок (берём 5 строк из обучающей выборки для демонстрации)...")
    sample = load_training_data().sample(5, random_state=1)

    logreg_scores = score_logreg(logreg_bundle, sample)
    catboost_scores = score_catboost(catboost_model, sample)

    result = pd.DataFrame({
        "SK_ID_CURR": sample["SK_ID_CURR"],
        "actual_target": sample["TARGET"],
        "logreg_score": logreg_scores.values,
        "catboost_score": catboost_scores.values,
    })
    result["decision"] = result["catboost_score"].apply(decision_from_score)

    print("\nРезультат скоринга:")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()