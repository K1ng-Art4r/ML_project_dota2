"""Join independently computed match-level feature tables."""

from __future__ import annotations

import pandas as pd


def merge_match_features(dataset: pd.DataFrame, *feature_tables: pd.DataFrame) -> pd.DataFrame:
    """One-to-one merge feature tables by match_id, preserving dataset index style."""
    had_match_id_index = dataset.index.name == "match_id" and "match_id" not in dataset.columns
    result = dataset.reset_index() if had_match_id_index else dataset.copy()
    if "match_id" not in result.columns:
        raise ValueError("В dataset должен быть столбец или индекс match_id.")
    for table in feature_tables:
        if table is None or table.empty:
            continue
        if "match_id" not in table.columns:
            raise ValueError("Каждая таблица признаков должна содержать match_id.")
        if table["match_id"].duplicated().any():
            raise ValueError("В таблице дополнительных признаков match_id должен быть уникальным.")
        overlap = (set(result.columns) & set(table.columns)) - {"match_id"}
        if overlap:
            raise ValueError(f"Повторяющиеся названия признаков при объединении: {sorted(overlap)}")
        result = result.merge(table, on="match_id", how="left", validate="one_to_one")
    if had_match_id_index:
        result = result.set_index("match_id")
    return result


def side_features(radiant: pd.DataFrame, dire: pd.DataFrame) -> pd.DataFrame:
    """Combine the two sides' features and their Radiant-minus-Dire differences."""
    return pd.concat(
        [radiant.add_prefix("radiant_"), dire.add_prefix("dire_"), (radiant - dire).add_suffix("_diff")],
        axis=1,
    )
