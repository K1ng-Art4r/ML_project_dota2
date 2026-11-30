"""Build tidy prediction tables for downstream analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_prediction_table(frame: pd.DataFrame, y_true, probabilities,
                           threshold: float = 0.5, model_name: str = "model") -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(frame) != len(y_true) or len(y_true) != len(probabilities):
        raise ValueError("Число строк frame, y_true и probabilities должно совпадать.")
    p_actual = np.where(y_true == 1, probabilities, 1 - probabilities)
    p_actual = np.clip(p_actual, 1e-15, 1.0)
    result = pd.DataFrame(index=frame.index)
    result["match_id"] = frame.index.to_numpy()
    for column in ["start_date_time", "patch"]:
        if column in frame.columns:
            result[column] = frame[column].to_numpy()
    result["radiant_win"] = y_true
    result["p_radiant_win"] = probabilities
    result["p_actual_outcome"] = p_actual
    result["predicted_radiant_win"] = (probabilities >= threshold).astype(int)
    result["correct"] = result["predicted_radiant_win"].to_numpy() == y_true
    result["model_surprisal"] = -np.log(p_actual)
    result["model"] = model_name
    return result.sort_values("model_surprisal", ascending=False).reset_index(drop=True)
