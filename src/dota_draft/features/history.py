"""Assemble the draft and historical features used in the Colab experiment."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dota_draft.data.history import get_match_end_times, load_players
from dota_draft.data.loader import (
    KAGGLE_DATASET,
    download_kaggle_dataset,
    load_raw_data,
)
from dota_draft.data.preprocessing import _to_bool, prepare_matches_and_drafts

from .completed_hero_form import build_completed_hero_features
from .completed_team_form import build_completed_team_features, prepare_team_matches
from .draft import build_ml_dataset, get_draft_feature_columns
from .player_form import build_player_form, prepare_player_history

FULL_FEATURE_SET = "Драфт + команды + игроки + герои"


@dataclass
class HistoricalDataset:
    matches: pd.DataFrame
    end_times: pd.Series
    draft_columns: list[str]
    team_columns: list[str]
    player_columns: list[str]
    hero_columns: list[str]

    def feature_sets(self) -> dict[str, list[str]]:
        draft, team, player, hero = (
            self.draft_columns,
            self.team_columns,
            self.player_columns,
            self.hero_columns,
        )
        return {
            "Только драфт": draft,
            "Драфт + команды": draft + team,
            "Драфт + игроки": draft + player,
            "Драфт + команды + игроки": draft + team + player,
            "Драфт + герои": draft + hero,
            FULL_FEATURE_SET: draft + team + player + hero,
        }

    def feature_groups(self) -> dict[str, list[str]]:
        return {
            "Draft": self.draft_columns,
            "Team Form": [c for c in self.team_columns if "elo" not in c],
            "Elo": [c for c in self.team_columns if "elo" in c],
            "Player Form": self.player_columns,
            "Hero Form": self.hero_columns,
        }


def build_historical_dataset(data_dir: Path | None = None) -> HistoricalDataset:
    root = (
        Path(data_dir).expanduser().resolve()
        if data_dir
        else download_kaggle_dataset(f"{KAGGLE_DATASET}/versions/257")
    )
    metadata, raw_drafts = load_raw_data(root)
    matches, drafts, picks, bans = prepare_matches_and_drafts(metadata, raw_drafts)
    del raw_drafts, picks, bans
    draft_dataset = (
        build_ml_dataset(matches, drafts)
        .sort_index()
        .sort_values("start_date_time", kind="stable")
    )

    del matches, drafts

    metadata["start_date_time"] = pd.to_datetime(metadata["start_date_time"], utc=True)
    metadata["radiant_win"] = _to_bool(metadata["radiant_win"], "radiant_win").astype(
        "int8"
    )

    players = load_players(root)
    end_times = get_match_end_times(players, metadata)
    team_matches = prepare_team_matches(root, metadata, end_times)
    team = build_completed_team_features(team_matches)
    queries, events = prepare_player_history(players, metadata, draft_dataset)
    del players
    player = build_player_form(queries, events)
    hero = build_completed_hero_features(draft_dataset, end_times)
    combined = draft_dataset.join([team, player, hero], validate="one_to_one")
    return HistoricalDataset(
        combined,
        end_times,
        get_draft_feature_columns(draft_dataset),
        team.columns.tolist(),
        player.columns.tolist(),
        hero.columns.tolist(),
    )
