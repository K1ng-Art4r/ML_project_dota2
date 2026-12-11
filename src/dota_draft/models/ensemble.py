"""Fit ensembles on chronological out-of-fold predictions."""

from itertools import pairwise
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .history import score_model

ENSEMBLE_NAMES = ("Soft Voting", "Weighted Soft Voting", "Stacking")


def chronological_oof(X, y, start_times, end_times, estimators):
    """Fit on completed matches only, keeping each start timestamp in one fold."""
    n = len(X)
    cutoffs = start_times[(n * np.array([0.4, 0.6, 0.8])).astype(int)]
    boundaries = np.r_[np.searchsorted(start_times, cutoffs, side="left"), n]
    if boundaries[0] == 0 or np.any(np.diff(boundaries) <= 0):
        raise ValueError("Недостаточно разных дат для трёх временных OOF-фолдов.")

    predictions = np.full((n, len(estimators)), np.nan)
    results = []
    for fold, (left, right) in enumerate(pairwise(boundaries), 1):
        cutoff = start_times[left]
        train_rows = np.flatnonzero((start_times < cutoff) & (end_times < cutoff))
        if np.unique(y[train_rows]).size < 2 or np.unique(y[left:right]).size < 2:
            raise ValueError(f"В обеих выборках OOF-фолда {fold} нужны два класса.")
        for column, (name, template) in enumerate(estimators.items()):
            start = perf_counter()
            estimator = clone(template).fit(X.iloc[train_rows], y[train_rows])
            probabilities = estimator.predict_proba(X.iloc[left:right])[:, 1]
            predictions[left:right, column] = probabilities
            results.append(
                {
                    "Fold": fold,
                    **score_model(name, y[left:right], probabilities),
                    "Time, sec": round(perf_counter() - start, 2),
                }
            )
    return predictions[boundaries[0] :], y[boundaries[0] :], pd.DataFrame(results)


def _optimal_weights(oof, labels, equal_weights):
    def objective(weights):
        return log_loss(labels, np.clip(oof @ weights, 1e-7, 1 - 1e-7), labels=[0, 1])

    result = minimize(
        objective,
        x0=equal_weights,
        method="SLSQP",
        bounds=[(0, 1)] * len(equal_weights),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"maxiter": 300, "ftol": 1e-10},
    )
    if result.success:
        weights = np.clip(result.x, 0, 1)
        weights /= weights.sum()
        if objective(weights) <= objective(equal_weights):
            return weights
    return equal_weights


def _meta_transform(probabilities):
    return logit(np.clip(probabilities, 1e-5, 1 - 1e-5))


def compare_ensembles(
    X_train, y_train, X_val, y_val, start_times, end_times, templates, fitted
):
    oof, oof_labels, fold_scores = chronological_oof(
        X_train, y_train, start_times, end_times, templates
    )
    equal_weights = np.full(len(templates), 1 / len(templates))
    weights = _optimal_weights(oof, oof_labels, equal_weights)
    meta_model = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    ).fit(_meta_transform(oof), oof_labels)

    predictions = {}
    for name, template in templates.items():
        model = fitted.get(name)
        if model is None:
            model = clone(template).fit(X_train, y_train)
        predictions[name] = model.predict_proba(X_val)[:, 1]

    val_predictions = np.column_stack(list(predictions.values()))
    predictions.update(
        dict(
            zip(
                ENSEMBLE_NAMES,
                (
                    val_predictions @ equal_weights,
                    val_predictions @ weights,
                    meta_model.predict_proba(_meta_transform(val_predictions))[:, 1],
                ),
            )
        )
    )
    scores = pd.DataFrame(
        [
            score_model(name, y_val, probabilities)
            for name, probabilities in predictions.items()
        ]
    ).sort_values("ROC-AUC", ascending=False, ignore_index=True)
    weights_table = pd.DataFrame(
        {"Model": list(templates), "Weight": weights}
    ).sort_values("Weight", ascending=False, ignore_index=True)
    return scores, fold_scores, weights_table
