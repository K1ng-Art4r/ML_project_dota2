"""Load player rows and validate match completion times."""

from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

PERFORMANCE_COLUMNS = [
    "kills",
    "deaths",
    "assists",
    "gold_per_min",
    "xp_per_min",
    "hero_damage",
]


def load_players(path: Path) -> pd.DataFrame:
    player_cols = [
        "match_id",
        "account_id",
        "player_slot",
        "hero_id",
        "isRadiant",
        "win",
        "lose",
        "start_time",
        "duration",
        *PERFORMANCE_COLUMNS,
    ]
    side_mapping = {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
    numeric_cols = [col for col in player_cols if col != "isRadiant"]
    player_parts = []

    files = sorted(path.rglob("players.csv"))
    if not files:
        raise FileNotFoundError(f"Не найден файл players.csv внутри {path}")

    for file in tqdm(files, desc="Загрузка players.csv"):
        for chunk in pd.read_csv(
            file, usecols=player_cols, chunksize=20_000, low_memory=False
        ):
            side = chunk["isRadiant"].astype(str).str.strip().str.lower()
            chunk["isRadiant"] = side.map(side_mapping).astype("float32")

            for col in numeric_cols:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            chunk[PERFORMANCE_COLUMNS] = chunk[PERFORMANCE_COLUMNS].astype("float32")
            player_parts.append(chunk[player_cols])

    players_raw = pd.concat(player_parts, ignore_index=True)
    return players_raw


def get_match_end_times(players: pd.DataFrame, metadata: pd.DataFrame) -> pd.Series:
    # Ignore incomplete rows so groupby min/max cannot hide missing values.
    timing_rows = players.dropna(subset=["start_time", "duration"])
    match_timing = timing_rows.groupby("match_id").agg(
        start_min=("start_time", "min"),
        start_max=("start_time", "max"),
        duration_min=("duration", "min"),
        duration_max=("duration", "max"),
    )

    timing_valid = (
        match_timing["start_min"].eq(match_timing["start_max"])
        & match_timing["duration_min"].eq(match_timing["duration_max"])
        & match_timing["duration_min"].gt(0)
    )

    metadata_start = metadata.set_index("match_id")["start_date_time"]
    expected_start = (
        metadata_start.dt.as_unit("s").astype("int64").reindex(match_timing.index)
    )
    timing_valid &= match_timing["start_min"].eq(expected_start)
    return (
        (match_timing["start_min"] + match_timing["duration_min"])
        .where(timing_valid)
        .rename("end_time")
    )
