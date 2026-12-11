"""Prepare the historical feature matrix and run the Colab experiments."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, save_npz

from dota_draft.evaluation.historical_experiment import run_historical_experiment
from dota_draft.features.history import build_historical_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, help="Папка с CSV; по умолчанию KaggleHub"
    )
    parser.add_argument(
        "--features-dir", type=Path, default=Path("data/processed/historical")
    )
    parser.add_argument(
        "--reports-dir", type=Path, default=Path("data/processed/metrics/historical")
    )
    args = parser.parse_args()

    data = build_historical_dataset(args.data_dir)
    args.features_dir.mkdir(parents=True, exist_ok=True)
    data.matches.join(data.end_times).to_parquet(
        args.features_dir / "historical_features.parquet"
    )
    draft = data.matches[data.draft_columns]
    metadata = data.matches[["radiant_win", "start_date_time", "patch"]]
    metadata.join(draft).to_csv(args.features_dir / "dota2_drafts_ml.csv")
    save_npz(
        args.features_dir / "dota2_base_draft_features.npz",
        csr_matrix(draft.to_numpy(dtype="float32")),
    )
    pd.Series(data.draft_columns).to_csv(
        args.features_dir / "dota2_base_draft_feature_names.csv", index=False
    )

    reports, ensemble = run_historical_experiment(data)
    joblib.dump(ensemble, args.features_dir / "ensemble.joblib", compress=3)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    for name, table in reports.items():
        table.to_csv(args.reports_dir / f"{name}.csv", index=False)
    print(reports["ensemble_validation"].to_string(index=False))
    print(f"Признаки: {args.features_dir}. Отчёты: {args.reports_dir}.")


if __name__ == "__main__":
    main()
