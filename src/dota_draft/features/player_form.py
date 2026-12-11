"""Player, player-hero and player-patch form before each draft."""

import numpy as np
import pandas as pd

from dota_draft.data.history import PERFORMANCE_COLUMNS

from .assembly import side_features


def prepare_player_history(players_raw, metadata, draft_dataset):
    player_meta = (
        metadata[["match_id", "start_date_time", "radiant_win", "patch"]]
        .copy()
        .set_index("match_id")
    )
    player_meta["radiant_win"] = pd.to_numeric(
        player_meta["radiant_win"], errors="coerce"
    )
    player_meta["patch"] = pd.to_numeric(player_meta["patch"], errors="coerce")

    valid_slots = [0, 1, 2, 3, 4, 128, 129, 130, 131, 132]
    account = players_raw["account_id"]
    hero = players_raw["hero_id"]
    identity_valid = (
        account.gt(0)
        & account.lt(4294967295)
        & account.mod(1).eq(0)
        & players_raw["player_slot"].isin(valid_slots)
        & hero.gt(0)
        & hero.mod(1).eq(0)
    )

    side_from_slot = players_raw["player_slot"].lt(128)
    side_conflict = players_raw["isRadiant"].isin([0, 1]) & side_from_slot.ne(
        players_raw["isRadiant"].eq(1)
    )
    duplicate_slot = players_raw.duplicated(["match_id", "player_slot"], keep=False)
    player_base = players_raw.loc[
        identity_valid & ~side_conflict & ~duplicate_slot
    ].copy()
    duplicate_player = player_base.duplicated(["match_id", "account_id"], keep=False)
    player_base = player_base.loc[~duplicate_player].reset_index(drop=True)

    player_base["account_id"] = player_base["account_id"].astype("int64")
    player_base["hero_id"] = player_base["hero_id"].astype("int64")
    player_base["isRadiant"] = player_base["player_slot"].lt(128).astype("int8")
    player_base["meta_start"] = player_base["match_id"].map(
        player_meta["start_date_time"]
    )
    raw_start = pd.to_datetime(
        player_base["start_time"], unit="s", utc=True, errors="coerce"
    )
    time_matches = raw_start.eq(player_base["meta_start"])

    timing_versions = player_base.groupby("match_id")[
        ["start_time", "duration"]
    ].nunique()
    bad_timing_ids = timing_versions.index[timing_versions.gt(1).any(axis=1)]

    meta_win = player_base["match_id"].map(player_meta["radiant_win"])
    expected_win = np.where(player_base["isRadiant"].eq(1), meta_win, 1 - meta_win)
    win_valid = (
        player_base["win"].isin([0, 1])
        & player_base["win"].eq(expected_win)
        & player_base["lose"].eq(1 - player_base["win"])
    )

    meta_patch = player_base["match_id"].map(player_meta["patch"])
    player_base["patch"] = meta_patch.fillna(-1).astype("int64")
    history_valid = (
        win_valid
        & time_matches
        & player_base["duration"].gt(0)
        & ~player_base["match_id"].isin(bad_timing_ids)
    )

    history_cols = [
        "match_id",
        "account_id",
        "hero_id",
        "patch",
        "win",
        *PERFORMANCE_COLUMNS,
    ]
    player_history_events = player_base.loc[history_valid, history_cols].copy()
    times = player_base.loc[history_valid, ["start_time", "duration"]]
    player_history_events["end_time"] = times["start_time"] + times["duration"]
    player_history_events["win"] = player_history_events["win"].astype("int8")

    for col in PERFORMANCE_COLUMNS:
        player_history_events[col] = player_history_events[col].where(
            player_history_events[col] >= 0
        )
    player_history_events["kda"] = (
        player_history_events["kills"] + player_history_events["assists"]
    ) / player_history_events["deaths"].clip(lower=1)

    query_cols = [
        "match_id",
        "account_id",
        "hero_id",
        "patch",
        "isRadiant",
        "meta_start",
    ]
    player_queries = (
        player_base.loc[
            player_base["match_id"].isin(draft_dataset.index)
            & player_base["meta_start"].notna(),
            query_cols,
        ]
        .copy()
        .reset_index(drop=True)
    )
    player_queries["prediction_time"] = (
        player_queries.pop("meta_start").dt.as_unit("s").astype("int64")
    )

    pick_cols = [col for col in draft_dataset.columns if col.startswith("pick_")]
    pick_matrix = draft_dataset[pick_cols].to_numpy(dtype=np.int8)
    match_pos = draft_dataset.index.get_indexer(player_queries["match_id"])
    hero_pos = pd.Index(pick_cols).get_indexer(
        "pick_" + player_queries["hero_id"].astype(str)
    )
    known_hero = hero_pos >= 0
    expected_side = np.where(player_queries["isRadiant"].eq(1), 1, -1)
    matching_side = np.zeros(len(player_queries), dtype=bool)
    matching_side[known_hero] = (
        pick_matrix[match_pos[known_hero], hero_pos[known_hero]]
        == expected_side[known_hero]
    )
    player_queries = player_queries.loc[matching_side].reset_index(drop=True)

    # merge_asof requires the same dtype for query and history timestamps.
    player_history_events["end_time"] = player_history_events["end_time"].astype(
        "int64"
    )
    return player_queries, player_history_events


def build_player_history(queries, events, keys, mode="player"):
    performance_mapping = {
        "kda": "kda",
        "kills": "kills",
        "deaths": "deaths",
        "assists": "assists",
        "gold_per_min": "gpm",
        "xp_per_min": "xpm",
        "hero_damage": "damage",
    }
    event_cols = keys + ["match_id", "end_time", "win"]

    if mode == "player":
        event_cols += list(performance_mapping)

    ev = (
        events[event_cols]
        .sort_values(keys + ["end_time", "match_id"])
        .reset_index(drop=True)
    )
    positions = np.arange(len(ev), dtype=np.int64)
    group_count = ev.groupby(keys, sort=False).cumcount().to_numpy(dtype=np.int64)
    group_start = positions - group_count
    ev["_hist_pos"] = positions

    left = queries[keys + ["prediction_time"]].copy()
    left["_query_pos"] = np.arange(len(left))
    left = left.sort_values("prediction_time", kind="stable")
    right = ev[keys + ["end_time", "_hist_pos"]].sort_values("end_time", kind="stable")

    # Для каждого игрока берём последнюю игру, завершившуюся строго до начала текущей.
    matched = pd.merge_asof(
        left,
        right,
        left_on="prediction_time",
        right_on="end_time",
        by=keys,
        direction="backward",
        allow_exact_matches=False,
    ).sort_values("_query_pos")

    hist_pos = matched["_hist_pos"].fillna(-1).to_numpy(dtype=np.int64)
    has_history = hist_pos >= 0

    upper = hist_pos + 1
    lower = np.zeros(len(queries), dtype=np.int64)
    lower[has_history] = group_start[hist_pos[has_history]]
    previous_matches = upper - lower

    def historical_means(column, windows):
        values = ev[column].to_numpy(dtype=np.float64)
        valid = np.isfinite(values)

        sums = np.r_[0.0, np.cumsum(np.where(valid, values, 0))]
        counts = np.r_[0, np.cumsum(valid, dtype=np.int64)]
        result = {}

        for window in windows:
            window_lower = (
                lower if window is None else np.maximum(lower, upper - window)
            )

            total = sums[upper] - sums[window_lower]
            n = counts[upper] - counts[window_lower]
            mean = np.full(len(queries), np.nan, dtype=np.float32)
            np.divide(total, n, out=mean, where=n > 0)
            result[window] = mean

        return result

    features = {}

    if mode == "player":
        wr = historical_means("win", [None, 5, 10, 20])
        features["player_prev_matches"] = previous_matches.astype("int32")
        features["player_wr_all"] = wr[None]
        for window in (5, 10, 20):
            features[f"player_wr_last_{window}"] = wr[window]

        last_end = matched["end_time"].to_numpy()
        days_since = (queries["prediction_time"].to_numpy() - last_end) / 86400
        features["player_days_since_last"] = days_since.astype("float32")

        for raw_col, short_name in performance_mapping.items():
            stats = historical_means(raw_col, [20])
            features[f"player_{short_name}_last_20"] = stats[20]

    elif mode in ["hero", "patch"]:
        prefix = f"player_{mode}"
        wr = historical_means("win", [None])[None]
        features[f"{prefix}_prev_matches"] = previous_matches.astype("int32")
        features[f"{prefix}_wr"] = wr

        wins = np.nan_to_num(wr, nan=0.0) * previous_matches
        features[f"{prefix}_wr_smoothed"] = (
            (wins + 5) / (previous_matches + 10)
        ).astype("float32")

    else:
        raise ValueError(f"Неизвестный mode: {mode}")

    return pd.DataFrame(features, index=queries.index)


def build_player_form(player_queries, player_history_events):
    player_general = build_player_history(
        player_queries, player_history_events, ["account_id"]
    )
    player_hero = build_player_history(
        player_queries, player_history_events, ["account_id", "hero_id"], "hero"
    )
    player_patch = build_player_history(
        player_queries,
        player_history_events.loc[player_history_events["patch"].ge(0)],
        ["account_id", "patch"],
        "patch",
    )

    player_history_features = pd.concat(
        [
            player_queries[["match_id", "isRadiant"]],
            player_general,
            player_hero,
            player_patch,
        ],
        axis=1,
    )
    player_feature_cols = [*player_general, *player_hero, *player_patch]

    player_team_agg = player_history_features.groupby(
        ["match_id", "isRadiant"], sort=False
    )[player_feature_cols].mean()
    player_team_wide = player_team_agg.unstack("isRadiant").reindex(
        columns=pd.MultiIndex.from_product([player_feature_cols, [0, 1]])
    )

    radiant_player_form = player_team_wide.xs(1, axis=1, level=1)
    dire_player_form = player_team_wide.xs(0, axis=1, level=1)
    player_form_indexed = side_features(radiant_player_form, dire_player_form).astype(
        "float32"
    )
    return player_form_indexed
