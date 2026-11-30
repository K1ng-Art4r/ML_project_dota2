import pandas as pd
from dota_draft.data.preprocessing import prepare_matches_and_drafts


def test_preprocessing_keeps_only_complete_drafts():
    matches = pd.DataFrame({
        "match_id": [1, 2], "radiant_win": [True, False],
        "start_date_time": ["2024-01-01", "2024-01-02"], "patch": [7.0, 7.0],
    })
    rows = []
    for team in [0, 1]:
        for hero in range(1, 6):
            rows.append({"match_id": 1, "hero_id": hero + team * 5, "team": team,
                         "is_pick": True, "order": hero})
    # Match 2 has only one pick and must be excluded.
    rows.append({"match_id": 2, "hero_id": 99, "team": 0, "is_pick": True, "order": 1})
    drafts = pd.DataFrame(rows)
    cleaned_matches, enriched, picks, bans = prepare_matches_and_drafts(matches, drafts)
    assert cleaned_matches.match_id.tolist() == [1]
    assert len(picks) == 10
    assert picks.win.sum() in (5, 10)
