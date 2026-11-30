"""Lightweight model interpretation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def tree_feature_importance(model, feature_columns: list[str], top_n: int = 30) -> pd.DataFrame:
    """Return native tree-model feature importances, if supported."""
    if not hasattr(model, "feature_importances_"):
        raise TypeError(f"Модель {type(model).__name__} не предоставляет feature_importances_.")
    values = np.asarray(model.feature_importances_, dtype=float)
    if len(values) != len(feature_columns):
        raise ValueError("Количество importance не совпадает с количеством признаков.")
    result = pd.DataFrame({"feature": feature_columns, "importance": values})
    return result.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def permutation_feature_importance(model, X_validation, y_validation,
                                   feature_columns: list[str], n_repeats: int = 5,
                                   random_state: int = 42, scoring: str = "roc_auc") -> pd.DataFrame:
    """Compute validation permutation importance. May be expensive for wide data."""
    from sklearn.inspection import permutation_importance
    result = permutation_importance(model, X_validation, y_validation, n_repeats=n_repeats,
                                    random_state=random_state, scoring=scoring, n_jobs=-1)
    table = pd.DataFrame({"feature": feature_columns,
                          "importance_mean": result.importances_mean,
                          "importance_std": result.importances_std})
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def shap_values_optional(model, X_sample):
    """Calculate SHAP values if SHAP is installed; returns the SHAP Explanation."""
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Для SHAP установите дополнительную зависимость: pip install '.[interpretability]'.") from exc
    explainer = shap.Explainer(model)
    return explainer(X_sample)
