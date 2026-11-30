import pandas as pd
from dota_draft.features.assembly import merge_match_features


def test_merge_match_features_preserves_match_index():
    base = pd.DataFrame({"radiant_win": [1, 0]}, index=pd.Index([10, 20], name="match_id"))
    extra = pd.DataFrame({"match_id": [10, 20], "hero_wr_diff": [0.1, -0.2]})
    result = merge_match_features(base, extra)
    assert result.index.name == "match_id"
    assert result.loc[10, "hero_wr_diff"] == 0.1
