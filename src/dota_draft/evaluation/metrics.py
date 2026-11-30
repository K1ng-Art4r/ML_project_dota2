"""Classification metrics for probability predictions."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score


def evaluate_probabilities(y_true, probabilities, threshold: float = 0.5, model_name: str = "model") -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(y_true) != len(probabilities):
        raise ValueError("y_true и probabilities должны иметь одинаковую длину.")
    if not np.isfinite(probabilities).all():
        raise ValueError("В предсказанных вероятностях есть NaN или бесконечность.")
    probabilities = np.clip(probabilities, 1e-15, 1 - 1e-15)
    predicted = (probabilities >= threshold).astype(int)
    return {
        "model": model_name,
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "threshold": float(threshold),
    }
