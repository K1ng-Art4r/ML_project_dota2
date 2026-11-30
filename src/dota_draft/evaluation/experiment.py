"""Helpers to compare several classifiers on the same temporal split."""

from __future__ import annotations

import pandas as pd
from scipy.sparse import csr_matrix

from .metrics import evaluate_probabilities
from ..features.draft import get_draft_feature_columns
from ..models.baseline import make_dummy_classifier, make_logistic_regression
from ..models.random_forest import make_random_forest
from ..models.catboost_model import make_catboost


def make_xy(frame: pd.DataFrame, feature_columns: list[str], target: str = "radiant_win"):
    missing = set(feature_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Не найдены признаки: {sorted(missing)[:10]}")
    if target not in frame.columns:
        raise ValueError(f"Не найдена целевая переменная {target!r}.")
    X = csr_matrix(frame[feature_columns].to_numpy(dtype="float32"))
    y = frame[target].to_numpy(dtype="int8")
    return X, y


def compare_default_models(train: pd.DataFrame, validation: pd.DataFrame,
                           feature_columns: list[str] | None = None,
                           include_catboost: bool = True) -> tuple[pd.DataFrame, dict]:
    """Fit baseline model classes on Train and report metrics on Validation.

    This is a starting comparison, not a hyperparameter search. Do not pass Test.
    """
    if feature_columns is None:
        feature_columns = get_draft_feature_columns(train)
    X_train, y_train = make_xy(train, feature_columns)
    X_val, y_val = make_xy(validation, feature_columns)

    model_factories = {
        "Dummy (prior)": make_dummy_classifier,
        "Logistic Regression": make_logistic_regression,
        "Random Forest": make_random_forest,
    }
    if include_catboost:
        model_factories["CatBoost"] = make_catboost

    rows, fitted = [], {}
    for name, factory in model_factories.items():
        model = factory()
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_val)[:, 1]
        rows.append(evaluate_probabilities(y_val, probabilities, model_name=name))
        fitted[name] = model
    results = pd.DataFrame(rows).set_index("model").sort_values("roc_auc", ascending=False)
    return results, fitted
