"""Read raw Dota 2 match and draft tables."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

KAGGLE_DATASET = "bwandowando/dota-2-pro-league-matches-2023"
REQUIRED_MATCH_COLUMNS = ["match_id", "radiant_win", "start_date_time", "patch"]
REQUIRED_DRAFT_COLUMNS = ["match_id", "hero_id", "team", "is_pick", "order"]
# Keep these fields if the downloaded version contains them. They are useful for
# optional feature engineering, but are not guaranteed by the current notebook.
OPTIONAL_MATCH_COLUMNS = [
    "radiant_team_id", "dire_team_id", "radiant_team", "dire_team",
    "leagueid", "series_id", "game_number",
]


def download_kaggle_dataset(dataset: str = KAGGLE_DATASET) -> Path:
    """Download a Kaggle dataset with KaggleHub and return its local directory."""
    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "KaggleHub is required. Install project requirements with `pip install -r requirements.txt`."
        ) from exc
    return Path(kagglehub.dataset_download(dataset))


def _read_csv_files(root: Path, filename: str, required: Iterable[str], optional=()) -> pd.DataFrame:
    files = sorted(root.rglob(filename))
    if not files:
        raise FileNotFoundError(f"Не найден файл {filename} внутри {root}")

    allowed = set(required) | set(optional)
    frames = []
    for path in files:
        header = pd.read_csv(path, nrows=0).columns.tolist()
        selected = [column for column in header if column in allowed]
        missing = sorted(set(required) - set(selected))
        if missing:
            raise ValueError(f"В {path.name} отсутствуют обязательные столбцы: {missing}")
        frames.append(pd.read_csv(path, usecols=selected))
    return pd.concat(frames, ignore_index=True)


def load_raw_data(data_dir: str | Path | None = None, download_if_missing: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load `main_metadata.csv` and `picks_bans.csv`.

    If `data_dir` is omitted, KaggleHub downloads/locates the dataset.
    Optional team columns are retained if present in the source files.
    """
    if data_dir is None:
        if not download_if_missing:
            raise ValueError("Укажите data_dir или разрешите загрузку через KaggleHub.")
        root = download_kaggle_dataset()
    else:
        root = Path(data_dir).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Папка с данными не найдена: {root}")

    matches = _read_csv_files(root, "main_metadata.csv", REQUIRED_MATCH_COLUMNS, OPTIONAL_MATCH_COLUMNS)
    drafts = _read_csv_files(root, "picks_bans.csv", REQUIRED_DRAFT_COLUMNS)
    return matches, drafts
