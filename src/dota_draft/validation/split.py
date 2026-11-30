"""Chronological train/validation/test split."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def summary(self, datetime_col: str = "start_date_time") -> pd.DataFrame:
        frames = [("Train", self.train), ("Validation", self.validation), ("Test", self.test)]
        total = sum(len(frame) for _, frame in frames)
        rows = []
        for name, frame in frames:
            rows.append({
                "sample": name,
                "matches": len(frame),
                "share_%": 100 * len(frame) / total if total else 0,
                "date_from": frame[datetime_col].min() if len(frame) else pd.NaT,
                "date_to": frame[datetime_col].max() if len(frame) else pd.NaT,
            })
        return pd.DataFrame(rows)


def temporal_split(frame: pd.DataFrame, datetime_col: str = "start_date_time",
                   train_fraction: float = 0.70, validation_fraction: float = 0.15) -> TemporalSplit:
    """Split chronologically without shuffling.

    Cutoffs are selected by row quantiles as in the team's current notebook.
    All rows sharing a timestamp stay in the same split.
    """
    if datetime_col not in frame.columns:
        raise ValueError(f"Не найден столбец времени {datetime_col!r}.")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 and train_fraction + validation_fraction < 1):
        raise ValueError("Доли Train и Validation должны быть положительными и в сумме меньше 1.")
    data = frame.sort_values(datetime_col).copy()
    if data.empty:
        raise ValueError("Нельзя разделить пустой датасет.")
    if data[datetime_col].isna().any():
        raise ValueError(f"В {datetime_col} есть пропуски.")
    n = len(data)
    train_pos = min(int(n * train_fraction), n - 2)
    val_pos = min(int(n * (train_fraction + validation_fraction)), n - 1)
    train_cutoff = data[datetime_col].iloc[train_pos]
    validation_cutoff = data[datetime_col].iloc[val_pos]

    train = data[data[datetime_col] <= train_cutoff].copy()
    validation = data[(data[datetime_col] > train_cutoff) & (data[datetime_col] <= validation_cutoff)].copy()
    test = data[data[datetime_col] > validation_cutoff].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("После временного разделения одна из выборок оказалась пустой. Проверьте даты и объём данных.")
    if not (train[datetime_col].max() < validation[datetime_col].min() < test[datetime_col].min()):
        raise AssertionError("Нарушена хронология между выборками.")
    return TemporalSplit(train=train, validation=validation, test=test)
