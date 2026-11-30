import pandas as pd
from dota_draft.features.draft import build_draft_features


def test_draft_feature_signs_and_zero_fill():
    drafts = pd.DataFrame({
        "match_id": [1, 1, 1],
        "hero_id": [10, 20, 30],
        "team": [0, 1, 0],
        "is_pick": [True, True, False],
    })
    result = build_draft_features(drafts, match_ids=[1, 2])
    assert result.loc[1, "pick_10"] == 1
    assert result.loc[1, "pick_20"] == -1
    assert result.loc[1, "ban_30"] == 1
    assert (result.loc[2] == 0).all()
