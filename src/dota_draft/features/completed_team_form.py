"""Team history and Elo based on completed matches."""

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from dota_draft.data.loader import _read_csv_files

from .assembly import side_features

TEAM_STAT_COLUMNS = [
    "team_prev_matches",
    "team_wr_all_prev",
    "team_wr_last_5",
    "team_wr_last_10",
    "team_wr_last_20",
    "team_wr_ewm_10",
    "team_last_match_win",
    "team_days_since_last",
    "team_matches_last_30d",
    "team_matches_last_90d",
    "team_wr_last_30d",
    "team_wr_last_90d",
    "team_win_streak",
]


def unique_valid_id(series):
    ids = pd.to_numeric(series, errors="coerce")
    valid_ids = ids[ids > 0].unique()
    return int(valid_ids[0]) if len(valid_ids) == 1 else np.nan


def prepare_team_matches(path, metadata, match_end_times):
    teams_all = _read_csv_files(
        path, "teams.csv", ["match_id", "radiant.team_id", "dire.team_id"]
    )
    metadata_all = metadata.reindex(
        columns=[
            "match_id",
            "start_date_time",
            "patch",
            "radiant_win",
            "radiant_team_id",
            "dire_team_id",
        ]
    )
    roster_ids = teams_all.groupby("match_id")[["radiant.team_id", "dire.team_id"]].agg(
        unique_valid_id
    )
    team_matches = metadata_all.drop(columns="patch").join(
        roster_ids, on="match_id", validate="one_to_one"
    )

    for side in ("radiant", "dire"):
        column = f"{side}_team_id"
        meta_id = pd.to_numeric(team_matches[column], errors="coerce")
        roster_id = team_matches.pop(f"{side}.team_id")
        # Если два источника указывают разные ID команды, пропускаем этот матч.
        conflict = roster_id.gt(0) & meta_id.gt(0) & roster_id.ne(meta_id)
        team_matches[column] = roster_id.fillna(meta_id).mask(conflict)

    r, d = team_matches["radiant_team_id"], team_matches["dire_team_id"]
    valid = r.gt(0) & d.gt(0) & r.ne(d) & team_matches["start_date_time"].notna()

    columns = [
        "match_id",
        "start_date_time",
        "radiant_team_id",
        "dire_team_id",
        "radiant_win",
    ]
    clean_team_matches = team_matches.loc[
        valid & team_matches["radiant_win"].isin([0, 1]), columns
    ].astype(
        {"radiant_team_id": "int64", "dire_team_id": "int64", "radiant_win": "int8"}
    )
    team_matches = clean_team_matches.sort_values(
        ["start_date_time", "match_id"]
    ).reset_index(drop=True)
    team_matches["start_time"] = (
        team_matches["start_date_time"].dt.as_unit("s").astype("int64")
    )
    team_matches["end_time"] = team_matches["match_id"].map(match_end_times)
    team_matches = team_matches.loc[
        team_matches["end_time"] > team_matches["start_time"]
    ].copy()
    team_matches["end_time"] = team_matches["end_time"].astype("int64")
    return team_matches


def calculate_completed_team_form(group):
    history = group.sort_values(["end_time", "match_id"])
    end_times = history["end_time"].to_numpy(dtype=np.int64)
    wins = history["team_win"].to_numpy(dtype=np.float64)
    query_times = group["start_time"].to_numpy(dtype=np.int64)

    # К началу матча известны результаты только тех игр, которые уже завершились.
    n_prev = np.searchsorted(end_times, query_times, side="left")
    has_history = n_prev > 0

    last_pos = np.maximum(n_prev - 1, 0)
    prefix = np.concatenate([[0.0], np.cumsum(wins)])

    def calculate_wr(left):
        count = n_prev - left
        wins_count = prefix[n_prev] - prefix[left]
        result = np.full(len(group), np.nan, dtype=np.float64)
        np.divide(wins_count, count, out=result, where=count > 0)

        return result

    wr_all = calculate_wr(0)

    rolling_rates = [
        calculate_wr(np.maximum(n_prev - window, 0)) for window in (5, 10, 20)
    ]

    ewm_history = pd.Series(wins).ewm(span=10, adjust=False).mean().to_numpy()
    wr_ewm = np.where(has_history, ewm_history[last_pos], np.nan)
    last_win = np.where(has_history, wins[last_pos], np.nan)
    days_since = np.where(
        has_history, (query_times - end_times[last_pos]) / 86400, np.nan
    )

    left_30 = np.searchsorted(end_times, query_times - 30 * 86400)
    left_90 = np.searchsorted(end_times, query_times - 90 * 86400)

    streak_history = np.zeros(len(history), dtype=np.int32)

    bucket_starts = np.r_[0, np.flatnonzero(end_times[1:] != end_times[:-1]) + 1]
    bucket_ends = np.r_[bucket_starts[1:], len(history)]
    streak = 0

    for left, right in zip(bucket_starts, bucket_ends):
        bucket_size = right - left
        bucket_wins = prefix[right] - prefix[left]

        if bucket_wins == bucket_size:
            streak = max(streak, 0) + bucket_size

        elif bucket_wins == 0:
            streak = min(streak, 0) - bucket_size

        else:
            streak = 0
        streak_history[left:right] = streak

    current_streak = np.where(has_history, streak_history[last_pos], 0)

    return np.column_stack(
        [
            n_prev,
            wr_all,
            *rolling_rates,
            wr_ewm,
            last_win,
            days_since,
            n_prev - left_30,
            n_prev - left_90,
            calculate_wr(left_30),
            calculate_wr(left_90),
            current_streak,
        ]
    )


def calculate_completed_elo(matches, K=32, initial_elo=1500):
    n = len(matches)
    match_ids = matches["match_id"].to_numpy()
    start_times = matches["start_time"].to_numpy(dtype=np.int64)
    end_times = matches["end_time"].to_numpy(dtype=np.int64)
    radiant_ids = matches["radiant_team_id"].to_numpy(dtype=np.int64)
    dire_ids = matches["dire_team_id"].to_numpy(dtype=np.int64)
    results = matches["radiant_win"].to_numpy(dtype=np.int8)

    ratings = {}
    radiant_pre = np.zeros(n, dtype=np.float64)
    dire_pre = np.zeros(n, dtype=np.float64)
    expected_radiant = np.zeros(n, dtype=np.float64)

    event_times = np.concatenate([start_times, end_times])
    event_types = np.concatenate(
        [np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)]
    )
    event_match_ids = np.concatenate([match_ids, match_ids])

    # При совпадении времени сначала фиксируем Elo на старте, затем обновляем рейтинг по результату.
    event_order = np.lexsort((event_match_ids, event_types, event_times))

    for event in tqdm(event_order, desc="Расчёт безопасного Elo", disable=n < 100):
        i = event % n
        r = radiant_ids[i]
        d = dire_ids[i]

        if event < n:
            r_elo = ratings.get(r, initial_elo)
            d_elo = ratings.get(d, initial_elo)
            radiant_pre[i] = r_elo
            dire_pre[i] = d_elo
            expected_radiant[i] = 1 / (1 + 10 ** ((d_elo - r_elo) / 400))

        else:
            delta = K * (results[i] - expected_radiant[i])
            ratings[r] = ratings.get(r, initial_elo) + delta
            ratings[d] = ratings.get(d, initial_elo) - delta

    return pd.DataFrame(
        {
            "match_id": match_ids,
            "radiant_elo_pre": radiant_pre,
            "dire_elo_pre": dire_pre,
            "elo_diff": radiant_pre - dire_pre,
            "elo_expected_radiant": expected_radiant,
        }
    )


def build_completed_team_features(team_matches):
    def team_rows(side):
        columns = [
            "match_id",
            "start_time",
            "end_time",
            f"{side}_team_id",
            "radiant_win",
        ]
        rows = team_matches[columns].rename(columns={f"{side}_team_id": "team_id"})
        radiant_win = rows.pop("radiant_win")
        rows["team_win"] = radiant_win if side == "radiant" else 1 - radiant_win
        return rows

    team_events = pd.concat(
        [team_rows("radiant"), team_rows("dire")], ignore_index=True
    )

    team_values = np.empty((len(team_events), len(TEAM_STAT_COLUMNS)))

    for _, group in tqdm(
        team_events.groupby("team_id", sort=False), desc="Расчёт Team Form"
    ):
        team_values[group.index] = calculate_completed_team_form(group)

    team_history_features = pd.concat(
        [
            team_events[["match_id", "team_id"]],
            pd.DataFrame(team_values, columns=TEAM_STAT_COLUMNS),
        ],
        axis=1,
    )

    elo_features = calculate_completed_elo(team_matches)

    history = team_history_features.set_index(["match_id", "team_id"])

    def aligned_team_history(side):
        keys = pd.MultiIndex.from_frame(team_matches[["match_id", f"{side}_team_id"]])
        return history.reindex(keys).set_axis(pd.Index(team_matches["match_id"]))

    team_form_indexed = side_features(
        aligned_team_history("radiant"), aligned_team_history("dire")
    )
    team_form_indexed = team_form_indexed.join(
        elo_features.set_index("match_id"), validate="one_to_one"
    )
    return team_form_indexed
