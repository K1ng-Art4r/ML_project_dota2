"""Small validation-only hyperparameter search helpers."""

from __future__ import annotations

from time import perf_counter

from sklearn.model_selection import ParameterGrid
import pandas as pd

from ..evaluation.metrics import evaluate_probabilities
from ..evaluation.experiment import make_xy


def search_on_validation(
    model_factory,
    parameter_grid: dict,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: list[str],
    target: str = "radiant_win",
    selection_metric: str = "roc_auc",
):
    """Evaluate a parameter grid on a fixed Train/Validation split.

    The best configuration is selected by Validation ROC-AUC (descending),
    with Log Loss (ascending) as a tie-breaker. Test must not be passed here.
    Returns `(results_table, best_model, best_parameters)`.
    """
    if selection_metric not in {"roc_auc", "log_loss"}:
        raise ValueError("selection_metric должен быть roc_auc или log_loss.")
    if not parameter_grid:
        raise ValueError("Сетка параметров не должна быть пустой.")

    X_train, y_train = make_xy(train, feature_columns, target)
    X_val, y_val = make_xy(validation, feature_columns, target)
    rows = []

    for params in ParameterGrid(parameter_grid):
        model = model_factory(**params)
        fit_started = perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - fit_started

        predict_started = perf_counter()
        probabilities = model.predict_proba(X_val)[:, 1]
        predict_seconds = perf_counter() - predict_started

        metrics = evaluate_probabilities(
            y_val, probabilities, model_name=type(model).__name__
        )
        rows.append({
            **params,
            **metrics,
            "fit_seconds": round(fit_seconds, 3),
            "predict_seconds": round(predict_seconds, 3),
        })

    if not rows:
        raise ValueError("Сетка параметров не содержит конфигураций.")

    results = pd.DataFrame(rows)
    ascending = [selection_metric == "log_loss", True]
    results = results.sort_values(
        [selection_metric, "log_loss"], ascending=ascending
    ).reset_index(drop=True)
    best_row = results.iloc[0]
    best_params = {key: best_row[key] for key in parameter_grid}

    # Refit the selected configuration on Train only. Validation remains a
    # selection set; the final refit on Train + Validation is a separate step.
    best_model = model_factory(**best_params)
    best_model.fit(X_train, y_train)
    return results, best_model, best_params
