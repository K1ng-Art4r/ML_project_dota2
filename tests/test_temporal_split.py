import pandas as pd
from dota_draft.validation.split import temporal_split


def test_temporal_split_is_ordered_and_non_overlapping():
    frame = pd.DataFrame({
        "start_date_time": pd.date_range("2024-01-01", periods=100, freq="h"),
        "radiant_win": [0, 1] * 50,
    })
    split = temporal_split(frame)
    assert split.train.start_date_time.max() < split.validation.start_date_time.min()
    assert split.validation.start_date_time.max() < split.test.start_date_time.min()
    assert len(split.train) + len(split.validation) + len(split.test) == len(frame)
