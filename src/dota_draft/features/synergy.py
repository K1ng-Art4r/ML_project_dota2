"""Descriptive and leakage-safe historical hero-combination statistics."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd


def combination_win_rates(picks: pd.DataFrame, k: int = 2, min_matches: int = 50,
                          hero_names: dict[int, str] | None = None,
                          exclude_hero_names: tuple[str, ...] = ()) -> pd.DataFrame:
    """Compute team-side win rates for combinations of k picked heroes.

    This is descriptive EDA, not a feature generator. Use
    `historical_synergy_features` for past-only model features.
    """
    if k < 2 or k > 5:
        raise ValueError("k должен быть от 2 до 5.")
    required = {"match_id", "team", "hero_id", "win"}
    if required - set(picks.columns):
        raise ValueError(f"Для расчёта комбинаций нужны столбцы: {sorted(required)}")

    team_drafts = picks.groupby(["match_id", "team"], sort=False).agg(
        heroes=("hero_id", lambda values: tuple(sorted(set(map(int, values))))),
        win=("win", "first"),
    )
    stats = defaultdict(lambda: [0, 0])
    for heroes, win in team_drafts[["heroes", "win"]].itertuples(index=False, name=None):
        if len(heroes) < k:
            continue
        for combo in combinations(heroes, k):
            labels = [hero_names.get(hero_id, str(hero_id)) if hero_names else str(hero_id) for hero_id in combo]
            label = " + ".join(labels)
            if any(excluded in label for excluded in exclude_hero_names):
                continue
            stats[combo][0] += 1
            stats[combo][1] += int(win)

    rows = []
    for combo, (games, wins) in stats.items():
        if games < min_matches:
            continue
        labels = [hero_names.get(hero_id, str(hero_id)) if hero_names else str(hero_id) for hero_id in combo]
        rows.append({"combo_ids": combo, "combo": " + ".join(labels), "games": games,
                     "wins": wins, "win_rate": wins / games})
    results = pd.DataFrame(rows, columns=["combo_ids", "combo", "games", "wins", "win_rate"])
    return results.sort_values(["win_rate", "games"], ascending=[False, False], ignore_index=True)


def historical_synergy_features(picks: pd.DataFrame, matches: pd.DataFrame,
                                k: int = 2, min_history: int = 5) -> pd.DataFrame:
    """Create past-only average synergy rate per match and side.

    Returns one row per match with Radiant/Dire historical average combination
    win rates and their difference. Statistics are grouped by patch and hero
    combination, ordered by match timestamp, and shifted before aggregation.
    """
    required_picks = {"match_id", "team", "hero_id", "win"}
    if required_picks - set(picks.columns):
        raise ValueError(f"В picks отсутствуют столбцы: {sorted(required_picks - set(picks.columns))}")
    meta_cols = ["match_id", "start_date_time", "patch"]
    if set(meta_cols) - set(matches.columns):
        raise ValueError(f"В matches нужны столбцы: {meta_cols}")

    team_drafts = picks.groupby(["match_id", "team"], sort=False).agg(
        heroes=("hero_id", lambda values: tuple(sorted(set(map(int, values))))),
        win=("win", "first"),
    ).reset_index()
    team_drafts = team_drafts.merge(matches[meta_cols], on="match_id", how="left", validate="many_to_one")

    rows = []
    for row in team_drafts.itertuples(index=False):
        for combo in combinations(row.heroes, k):
            rows.append({"match_id": row.match_id, "team": row.team, "patch": row.patch,
                         "start_date_time": row.start_date_time, "combo": combo, "win": int(row.win)})
    if not rows:
        return pd.DataFrame(columns=["match_id", "radiant_synergy_wr", "dire_synergy_wr", "synergy_wr_diff"])
    combo_frame = pd.DataFrame(rows).sort_values(["start_date_time", "match_id"])
    combo_frame["prior_games"] = combo_frame.groupby(["patch", "combo"], dropna=False).cumcount()
    combo_frame["prior_win_rate"] = combo_frame.groupby(["patch", "combo"], dropna=False)["win"].transform(
        lambda values: values.shift(1).expanding(min_periods=1).mean()
    )
    combo_frame.loc[combo_frame["prior_games"] < min_history, "prior_win_rate"] = np.nan
    grouped_side = combo_frame.groupby(["match_id", "team"])["prior_win_rate"]
    side_mean = grouped_side.mean().unstack("team")
    side_count = grouped_side.count().unstack("team")
    side_mean = side_mean.rename(columns={0: "radiant_synergy_wr", 1: "dire_synergy_wr"})
    side_count = side_count.rename(columns={0: "radiant_synergy_history_count", 1: "dire_synergy_history_count"})
    for column in ["radiant_synergy_wr", "dire_synergy_wr"]:
        if column not in side_mean.columns:
            side_mean[column] = np.nan
    for column in ["radiant_synergy_history_count", "dire_synergy_history_count"]:
        if column not in side_count.columns:
            side_count[column] = 0
    side_stats = side_mean.join(side_count)
    # 0.5 is a neutral fallback when there is not enough historical evidence.
    side_stats[["radiant_synergy_wr", "dire_synergy_wr"]] = side_stats[["radiant_synergy_wr", "dire_synergy_wr"]].fillna(0.5)
    side_stats[["radiant_synergy_history_count", "dire_synergy_history_count"]] = side_stats[["radiant_synergy_history_count", "dire_synergy_history_count"]].fillna(0).astype(int)
    side_stats["synergy_wr_diff"] = side_stats["radiant_synergy_wr"] - side_stats["dire_synergy_wr"]
    return side_stats.reset_index()
