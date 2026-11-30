"""Validation and cleaning of match metadata and draft actions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .loader import REQUIRED_DRAFT_COLUMNS, REQUIRED_MATCH_COLUMNS


def _to_bool(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series):
        values = set(series.dropna().unique())
        if values.issubset({0, 1}):
            return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    mapping = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    result = normalized.map(mapping)
    if result.isna().any():
        bad = normalized[result.isna()].unique()[:5].tolist()
        raise ValueError(f"Невозможно преобразовать {name} в bool. Примеры: {bad}")
    return result.astype(bool)


def prepare_matches_and_drafts(matches: pd.DataFrame, drafts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clean raw tables, keep matches with exactly five unique picks per side.

    Returns `(matches_clean, drafts_enriched, picks, bans)`. The pick table gets
    a side-relative `win` target: 1 if the side that picked the hero won.
    """
    missing_matches = set(REQUIRED_MATCH_COLUMNS) - set(matches.columns)
    missing_drafts = set(REQUIRED_DRAFT_COLUMNS) - set(drafts.columns)
    if missing_matches:
        raise ValueError(f"В matches отсутствуют столбцы: {sorted(missing_matches)}")
    if missing_drafts:
        raise ValueError(f"В drafts отсутствуют столбцы: {sorted(missing_drafts)}")

    matches = matches.copy()
    drafts = drafts.copy()

    if matches["match_id"].duplicated().any():
        duplicate_count = int(matches["match_id"].duplicated().sum())
        raise ValueError(f"В metadata обнаружено {duplicate_count} повторных match_id. Разберите дубликаты до обучения.")

    matches["radiant_win"] = _to_bool(matches["radiant_win"], "radiant_win").astype("int8")
    matches["start_date_time"] = pd.to_datetime(matches["start_date_time"], utc=True, errors="coerce")
    if matches["start_date_time"].isna().any():
        raise ValueError("В start_date_time есть пустые или некорректные даты.")

    drafts["is_pick"] = _to_bool(drafts["is_pick"], "is_pick")
    drafts["hero_id"] = pd.to_numeric(drafts["hero_id"], errors="coerce")
    drafts["team"] = pd.to_numeric(drafts["team"], errors="coerce")
    drafts["order"] = pd.to_numeric(drafts["order"], errors="coerce")
    drafts = drafts.dropna(subset=["hero_id", "team"]).copy()
    drafts["hero_id"] = drafts["hero_id"].astype(int)
    drafts["team"] = drafts["team"].astype(int)
    drafts = drafts[drafts["hero_id"] > 0].copy()

    unknown_sides = set(drafts["team"].unique()) - {0, 1}
    if unknown_sides:
        raise ValueError(f"Неизвестные значения team: {sorted(unknown_sides)}; ожидаются 0 и 1.")

    picks_only = drafts[drafts["is_pick"]]
    pick_counts = picks_only.groupby(["match_id", "team"]).size().unstack(fill_value=0)
    pick_counts = pick_counts.reindex(columns=[0, 1], fill_value=0)
    unique_heroes = picks_only.groupby("match_id")["hero_id"].nunique()
    valid_ids = pick_counts.index[(pick_counts[0] == 5) & (pick_counts[1] == 5)]
    valid_ids = [match_id for match_id in valid_ids if unique_heroes.get(match_id, 0) == 10]

    matches_clean = matches[matches["match_id"].isin(valid_ids)].copy()
    drafts_enriched = drafts.merge(matches_clean, on="match_id", how="inner", validate="many_to_one")
    picks = drafts_enriched[drafts_enriched["is_pick"]].copy()
    bans = drafts_enriched[~drafts_enriched["is_pick"]].copy()
    picks["win"] = np.where(picks["team"].eq(0), picks["radiant_win"], 1 - picks["radiant_win"]).astype("int8")
    return matches_clean, drafts_enriched, picks, bans
