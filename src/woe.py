"""
WOE-энкодер для логистической регрессии.

В отличие от calculate_iv_woe в metrics.py (который считает IV/WOE как
диагностику на одном датафрейме), этот класс реализует полноценный fit/transform:
биннинг и WOE-значения считаются один раз на train и затем применяются
к train и test одинаково. Без этого WOE, посчитанный отдельно на test,
был бы утечкой информации о TARGET test-выборки в признаки.
"""

import numpy as np
import pandas as pd


class WOEEncoder:
    def __init__(self, bins: int = 10):
        self.bins = bins
        self.numeric_breakpoints: dict[str, np.ndarray] = {}
        self.woe_maps: dict[str, dict] = {}
        self.iv_scores: dict[str, float] = {}
        self.feature_types: dict[str, str] = {}

    def fit(self, df: pd.DataFrame, target: str, features: list[str]) -> "WOEEncoder":
        for feature in features:
            data = df[[feature, target]].dropna(subset=[feature]).copy()
            is_numeric = pd.api.types.is_numeric_dtype(data[feature]) and data[feature].nunique() > self.bins

            if is_numeric:
                breakpoints = np.quantile(data[feature], np.linspace(0, 1, self.bins + 1))
                breakpoints[0] = -np.inf
                breakpoints[-1] = np.inf
                breakpoints = np.unique(breakpoints)
                self.numeric_breakpoints[feature] = breakpoints
                data["bin"] = pd.cut(data[feature], bins=breakpoints)
                self.feature_types[feature] = "numeric"
            else:
                data["bin"] = data[feature].astype(str)
                self.feature_types[feature] = "categorical"

            grouped = data.groupby("bin")[target].agg(n_total="count", n_bad="sum")
            grouped["n_good"] = grouped["n_total"] - grouped["n_bad"]

            total_good = grouped["n_good"].sum()
            total_bad = grouped["n_bad"].sum()
            epsilon = 0.5

            pct_good = (grouped["n_good"] + epsilon) / (total_good + epsilon * len(grouped))
            pct_bad = (grouped["n_bad"] + epsilon) / (total_bad + epsilon * len(grouped))
            woe = np.log(pct_good / pct_bad)

            self.woe_maps[feature] = woe.to_dict()
            self.iv_scores[feature] = float(((pct_good - pct_bad) * woe).sum())

        return self

    def transform(self, df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
        result = pd.DataFrame(index=df.index)

        for feature in features:
            woe_col = f"{feature}_woe"

            if self.feature_types.get(feature) == "numeric":
                breakpoints = self.numeric_breakpoints[feature]
                binned = pd.cut(df[feature], bins=breakpoints).astype(object)
                result[woe_col] = binned.map(self.woe_maps[feature])
            else:
                binned = df[feature].astype(str)
                result[woe_col] = binned.map(self.woe_maps[feature])

            # Если бин не встречался в train (новая категория / выход за границы) — WOE = 0 (нейтрально)
            result[woe_col] = result[woe_col].astype(float).fillna(0.0)

        return result

    def iv_report(self) -> pd.DataFrame:
        report = pd.DataFrame({
            "feature": list(self.iv_scores.keys()),
            "iv": list(self.iv_scores.values()),
        }).sort_values("iv", ascending=False)
        return report.reset_index(drop=True)