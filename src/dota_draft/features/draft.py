"""Multi-hot draft feature construction, preserving the team's -1/0/+1 encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_draft_features(drafts: pd.DataFrame, match_ids=None) -> pd.DataFrame:
    """Build pick_*/ban_* columns: +1 Radiant action, -1 Dire action, 0 absent.

    `match_ids` can be supplied to retain rows with no represented draft action.
    The returned DataFrame is indexed by match_id.
    """
    required = {"match_id", "hero_id", "team", "is_pick"}
    missing = required - set(drafts.columns)
    if missing:
        raise ValueError(f"В drafts отсутствуют столбцы: {sorted(missing)}")

    frame = drafts.copy()
    frame["team"] = pd.to_numeric(frame["team"], errors="raise").astype(int)
    if not set(frame["team"].unique()).issubset({0, 1}):
        raise ValueError("team должен содержать только 0 (Radiant) и 1 (Dire).")
    frame["hero_id"] = pd.to_numeric(frame["hero_id"], errors="raise").astype(int)
    frame["value"] = frame["team"].map({0: 1, 1: -1}).astype("int8")
    frame["action"] = np.where(frame["is_pick"].astype(bool), "pick", "ban")
    frame["feature"] = frame["action"] + "_" + frame["hero_id"].astype(str)

    matrix = frame.pivot_table(
        index="match_id", columns="feature", values="value", aggfunc="first", fill_value=0
    )
    if match_ids is not None:
        matrix = matrix.reindex(index=pd.Index(match_ids, name="match_id"), fill_value=0)
    matrix = matrix.sort_index(axis=1).astype("int8")
    matrix.columns.name = None
    return matrix


def build_ml_dataset(matches: pd.DataFrame, drafts: pd.DataFrame) -> pd.DataFrame:
    """Join metadata and multi-hot draft features into a chronological table."""
    if "match_id" not in matches.columns:
        raise ValueError("В matches отсутствует match_id.")
    metadata = matches.set_index("match_id").copy()
    features = build_draft_features(drafts, match_ids=metadata.index)
    dataset = metadata.join(features, how="inner")
    return dataset.sort_values("start_date_time").copy()


def get_draft_feature_columns(frame: pd.DataFrame, actions=("pick_", "ban_")) -> list[str]:
    """Return draft feature names from a prepared match-level table."""
    return [column for column in frame.columns if column.startswith(actions)]
