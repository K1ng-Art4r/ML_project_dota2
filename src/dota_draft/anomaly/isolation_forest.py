"""Isolation Forest scoring for unusual draft compositions."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest

from ..features.draft import get_draft_feature_columns


def fit_isolation_forest(train: pd.DataFrame, evaluation: pd.DataFrame,
                         feature_columns: list[str] | None = None,
                         n_estimators: int = 300, contamination: float = 0.05,
                         random_state: int = 42, n_jobs: int = -1):
    """Fit Isolation Forest on Train drafts and score a later split.

    Prefer pick-only columns, as in the current team notebook. Higher returned
    `anomaly_score` means a more unusual draft.
    """
    if feature_columns is None:
        feature_columns = [c for c in get_draft_feature_columns(train) if c.startswith("pick_")]
    if not feature_columns:
        raise ValueError("Не найдены признаки для Isolation Forest.")
    missing = set(feature_columns) - set(train.columns) | (set(feature_columns) - set(evaluation.columns))
    if missing:
        raise ValueError(f"В выборках отсутствуют признаки: {sorted(missing)[:10]}")

    model = IsolationForest(n_estimators=n_estimators, contamination=contamination,
                            random_state=random_state, n_jobs=n_jobs)
    model.fit(train[feature_columns].to_numpy(dtype="float32"))
    scores = -model.score_samples(evaluation[feature_columns].to_numpy(dtype="float32"))
    result = evaluation[[c for c in ["start_date_time", "patch", "radiant_win"] if c in evaluation.columns]].copy()
    result["match_id"] = evaluation.index.to_numpy()
    result["anomaly_score"] = scores
    result = result.sort_values("anomaly_score", ascending=False).reset_index(drop=True)
    return model, result
