from pathlib import Path
import argparse

from dota_draft.data.loader import load_raw_data
from dota_draft.data.preprocessing import prepare_matches_and_drafts
from dota_draft.features.draft import build_ml_dataset


def main():
    parser = argparse.ArgumentParser(description="Download and prepare Dota 2 draft dataset")
    parser.add_argument("--data-dir", type=Path, default=None, help="Папка с распакованными CSV; по умолчанию KaggleHub")
    parser.add_argument("--output", type=Path, default=Path("data/processed/dota2_drafts_ml.parquet"))
    args = parser.parse_args()

    matches_raw, drafts_raw = load_raw_data(args.data_dir)
    matches, drafts, picks, bans = prepare_matches_and_drafts(matches_raw, drafts_raw)
    dataset = build_ml_dataset(matches, drafts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(args.output)
    print(f"Сохранено: {args.output}")
    print(f"Матчей: {len(dataset):,}; признаков драфта: {sum(c.startswith(('pick_', 'ban_')) for c in dataset.columns)}")
    print(f"Пики: {len(picks):,}; баны: {len(bans):,}")


if __name__ == "__main__":
    main()
