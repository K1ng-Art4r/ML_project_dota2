"""Historical hero performance features (past matches only)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def historical_hero_features(picks: pd.DataFrame, matches: pd.DataFrame,
                              min_history: int = 10) -> pd.DataFrame:
    """Aggregate each side's picked-hero historical win rates within patch.

    For every hero occurrence, its feature is computed from earlier matches
    only. Returns match-level Radiant/Dire means and their difference.
    """
    required_picks = {"match_id", "team", "hero_id", "win"}
    required_matches = {"match_id", "start_date_time", "patch"}
    if required_picks - set(picks.columns) or required_matches - set(matches.columns):
        raise ValueError("Для historical_hero_features нужны picks (match_id/team/hero_id/win) и matches (match_id/start_date_time/patch).")

    frame = picks[["match_id", "team", "hero_id", "win"]].merge(
        matches[["match_id", "start_date_time", "patch"]], on="match_id", how="left", validate="many_to_one"
    ).sort_values(["start_date_time", "match_id"])
    grouped = frame.groupby(["patch", "hero_id"], dropna=False)["win"]
    frame["prior_games"] = frame.groupby(["patch", "hero_id"], dropna=False).cumcount()
    frame["hero_prior_wr"] = grouped.transform(lambda values: values.shift(1).expanding(min_periods=1).mean())
    frame.loc[frame["prior_games"] < min_history, "hero_prior_wr"] = np.nan

    grouped_side = frame.groupby(["match_id", "team"])["hero_prior_wr"]
    side_mean = grouped_side.mean().unstack("team")
    side_count = grouped_side.count().unstack("team")
    side_mean = side_mean.rename(columns={0: "radiant_hero_wr", 1: "dire_hero_wr"})
    side_count = side_count.rename(columns={0: "radiant_hero_history_count", 1: "dire_hero_history_count"})
    for column in ["radiant_hero_wr", "dire_hero_wr"]:
        if column not in side_mean.columns:
            side_mean[column] = np.nan
    for column in ["radiant_hero_history_count", "dire_hero_history_count"]:
        if column not in side_count.columns:
            side_count[column] = 0
    side = side_mean.join(side_count)
    # 0.5 is a neutral fallback when a hero has insufficient past matches.
    side[["radiant_hero_wr", "dire_hero_wr"]] = side[["radiant_hero_wr", "dire_hero_wr"]].fillna(0.5)
    side[["radiant_hero_history_count", "dire_hero_history_count"]] = side[["radiant_hero_history_count", "dire_hero_history_count"]].fillna(0).astype(int)
    side["hero_wr_diff"] = side["radiant_hero_wr"] - side["dire_hero_wr"]
    return side.reset_index()
