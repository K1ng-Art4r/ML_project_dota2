"""Past-only team form features, if stable team identifiers exist in metadata."""

from __future__ import annotations

import pandas as pd


def historical_team_form(matches: pd.DataFrame, windows=(5, 10)) -> pd.DataFrame:
    """Calculate prior N-match win rates for Radiant and Dire team IDs.

    Requires `radiant_team_id` and `dire_team_id`. These fields are optional in
    the source data used by the current notebook. Features are shifted, so the
    current match outcome is never included in its own form.
    """
    required = {"match_id", "start_date_time", "radiant_win", "radiant_team_id", "dire_team_id"}
    missing = required - set(matches.columns)
    if missing:
        raise ValueError(
            "Нельзя построить форму команд: в metadata отсутствуют "
            f"{sorted(missing)}. Нужен источник с идентификаторами команд."
        )
    if matches[["radiant_team_id", "dire_team_id"]].isna().any().any():
        raise ValueError("В идентификаторах команд есть пропуски; сначала разберите их.")

    rows = []
    radiant = matches[["match_id", "start_date_time", "radiant_team_id", "radiant_win"]].copy()
    radiant.columns = ["match_id", "start_date_time", "team_id", "win"]
    dire = matches[["match_id", "start_date_time", "dire_team_id", "radiant_win"]].copy()
    dire.columns = ["match_id", "start_date_time", "team_id", "radiant_win"]
    dire["win"] = 1 - dire["radiant_win"].astype(int)
    for side, frame in [("radiant", radiant), ("dire", dire)]:
        frame = frame.drop(columns=[c for c in ["radiant_win"] if c in frame.columns])
        frame = frame.sort_values(["team_id", "start_date_time", "match_id"]).copy()
        grouped = frame.groupby("team_id", sort=False)["win"]
        for window in windows:
            column = f"{side}_form_{window}"
            frame[column] = grouped.transform(lambda values: values.shift(1).rolling(window, min_periods=1).mean())
        frame[f"{side}_matches_before"] = frame.groupby("team_id").cumcount()
        rows.append(frame.set_index("match_id").drop(columns=["team_id", "start_date_time", "win"]))

    result = rows[0].join(rows[1], how="outer")
    form_columns = [f"{side}_form_{window}" for side in ["radiant", "dire"] for window in windows]
    result[form_columns] = result[form_columns].fillna(0.5)
    for window in windows:
        result[f"team_form_diff_{window}"] = result[f"radiant_form_{window}"] - result[f"dire_form_{window}"]
    return result.reset_index()
