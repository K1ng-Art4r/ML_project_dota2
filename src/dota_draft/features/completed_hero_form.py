"""Global and patch-level hero form from completed drafts."""

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .assembly import side_features

HERO_STAT_COLUMNS = [
    "hero_prev_picks",
    "hero_wr_all",
    "hero_wr_last_50",
    "hero_wr_last_100",
    "hero_patch_prev_picks",
    "hero_patch_wr",
    "hero_pick_rate",
    "hero_ban_rate",
    "hero_patch_pick_rate",
    "hero_patch_ban_rate",
]


def calculate_hero_history(
    query_times, history_end_times, history_picks, history_bans, history_results
):
    completed_matches = np.searchsorted(history_end_times, query_times, side="left")

    picked = history_picks != 0
    banned = history_bans != 0
    pick_times = history_end_times[picked]
    ban_times = history_end_times[banned]
    previous_picks = np.searchsorted(pick_times, query_times, side="left")
    previous_bans = np.searchsorted(ban_times, query_times, side="left")

    winning_side = np.where(history_results[picked] == 1, 1, -1)
    hero_wins = history_picks[picked] == winning_side
    cumulative_wins = np.r_[0, np.cumsum(hero_wins, dtype=np.int64)]

    # Добавляем пять условных побед и пять поражений: при малом числе пиков винрейт ближе к 50%.
    wr_all = (cumulative_wins[previous_picks] + 5) / (previous_picks + 10)

    def recent_wr(window):
        lower = np.maximum(previous_picks - window, 0)
        wins = cumulative_wins[previous_picks] - cumulative_wins[lower]
        games = previous_picks - lower

        return (wins + 5) / (games + 10)

    denominator = np.where(completed_matches > 0, completed_matches, np.nan)
    return np.column_stack(
        [
            previous_picks,
            wr_all,
            recent_wr(50),
            recent_wr(100),
            previous_picks / denominator,
            previous_bans / denominator,
        ]
    ).astype(np.float32)


def build_completed_hero_features(hero_source, match_end_times):
    hero_ids_form = sorted(
        int(col.split("_")[1]) for col in hero_source if col.startswith("pick_")
    )
    hero_pick_cols = [f"pick_{hero_id}" for hero_id in hero_ids_form]
    hero_ban_cols = [f"ban_{hero_id}" for hero_id in hero_ids_form]

    hero_pick_matrix = hero_source[hero_pick_cols].to_numpy(dtype=np.int8)
    hero_ban_matrix = hero_source.reindex(columns=hero_ban_cols, fill_value=0).to_numpy(
        dtype=np.int8
    )

    radiant_pick_count = (hero_pick_matrix == 1).sum(axis=1)
    dire_pick_count = (hero_pick_matrix == -1).sum(axis=1)
    valid_drafts = (radiant_pick_count == 5) & (dire_pick_count == 5)

    hero_start_times = (
        hero_source["start_date_time"].dt.as_unit("s").astype("int64").to_numpy()
    )
    hero_end_times = match_end_times.reindex(hero_source.index).to_numpy(dtype=float)
    hero_duration_valid = np.isfinite(hero_end_times)

    hero_match_results = hero_source["radiant_win"].to_numpy()
    hero_match_patches = (
        pd.to_numeric(hero_source["patch"], errors="coerce")
        .fillna(-1)
        .to_numpy(dtype=np.int64)
    )

    valid_results = np.isin(hero_match_results, [0, 1])
    hero_history_valid = valid_drafts & hero_duration_valid & valid_results
    hero_history_rows = np.flatnonzero(hero_history_valid)
    hero_history_rows = hero_history_rows[
        np.argsort(hero_end_times[hero_history_rows], kind="stable")
    ]

    hero_patch_history_rows = {
        int(patch): hero_history_rows[hero_match_patches[hero_history_rows] == patch]
        for patch in np.unique(hero_match_patches[hero_history_rows])
        if patch >= 0
    }

    n_matches = len(hero_source)
    n_hero_stats = len(HERO_STAT_COLUMNS)
    hero_feature_sums = np.zeros((n_matches, 2, n_hero_stats), dtype=np.float64)
    hero_feature_counts = np.zeros((n_matches, 2, n_hero_stats), dtype=np.uint8)

    for hero_col in tqdm(range(len(hero_ids_form)), desc="Расчёт Hero Form"):
        pick_values = hero_pick_matrix[:, hero_col]
        ban_values = hero_ban_matrix[:, hero_col]

        query_rows = np.flatnonzero(pick_values != 0)

        if len(query_rows) == 0:
            continue
        query_times = hero_start_times[query_rows]
        query_patches = hero_match_patches[query_rows]
        query_sides = (pick_values[query_rows] == 1).astype(np.int64)

        def hero_stats_for(times, rows, picks, bans):
            return calculate_hero_history(
                times,
                hero_end_times[rows],
                picks[rows],
                bans[rows],
                hero_match_results[rows],
            )

        global_stats = hero_stats_for(
            query_times, hero_history_rows, pick_values, ban_values
        )
        current_stats = np.full(
            (len(query_rows), n_hero_stats), np.nan, dtype=np.float32
        )

        current_stats[:, 0:4] = global_stats[:, 0:4]

        current_stats[:, 6:8] = global_stats[:, 4:6]

        for patch in np.unique(query_patches):
            if patch < 0:
                continue
            patch_query_mask = query_patches == patch
            patch_rows = hero_patch_history_rows.get(
                int(patch), np.empty(0, dtype=np.int64)
            )
            patch_stats = hero_stats_for(
                query_times[patch_query_mask], patch_rows, pick_values, ban_values
            )
            current_stats[patch_query_mask, 4:6] = patch_stats[:, :2]
            current_stats[patch_query_mask, 8:10] = patch_stats[:, 4:6]

        valid_values = np.isfinite(current_stats)
        hero_feature_sums[query_rows, query_sides] += np.where(
            valid_values, current_stats, 0
        )
        hero_feature_counts[query_rows, query_sides] += valid_values.astype(np.uint8)

    hero_team_means = np.full(hero_feature_sums.shape, np.nan, dtype=np.float32)
    np.divide(
        hero_feature_sums,
        hero_feature_counts,
        out=hero_team_means,
        where=hero_feature_counts > 0,
    )

    def hero_form_for_side(side):
        return pd.DataFrame(
            hero_team_means[:, side, :],
            index=hero_source.index,
            columns=HERO_STAT_COLUMNS,
        )

    return side_features(hero_form_for_side(1), hero_form_for_side(0))
