from pathlib import Path
import argparse

import pandas as pd

from dota_draft.validation.split import temporal_split
from dota_draft.evaluation.experiment import compare_default_models


def main():
    parser = argparse.ArgumentParser(description="Compare Dota draft classifiers on Validation")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/dota2_drafts_ml.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/metrics/model_comparison_validation.csv"))
    parser.add_argument("--without-catboost", action="store_true", help="Не запускать CatBoost")
    args = parser.parse_args()

    dataset = pd.read_parquet(args.dataset)
    split = temporal_split(dataset)
    print(split.summary().to_string(index=False))
    results, models = compare_default_models(split.train, split.validation, include_catboost=not args.without_catboost)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output)
    print("\nValidation results:")
    print(results.to_string())
    print(f"\nМетрики сохранены: {args.output}")

    # Save local fitted models for repeatable analysis; artifacts are git-ignored.
    import joblib
    artifact_dir = Path("artifacts/models")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump({"model": model, "feature_columns": [c for c in split.train.columns if c.startswith(("pick_", "ban_"))]},
                    artifact_dir / f"{safe_name}.joblib")


if __name__ == "__main__":
    main()
