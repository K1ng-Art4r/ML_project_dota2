"""Convenience entry point for the Logistic Regression baseline."""

from pathlib import Path
import argparse
import joblib
import pandas as pd

from dota_draft.validation.split import temporal_split
from dota_draft.evaluation.experiment import make_xy
from dota_draft.features.draft import get_draft_feature_columns
from dota_draft.models.baseline import make_logistic_regression
from dota_draft.evaluation.metrics import evaluate_probabilities
from dota_draft.evaluation.predictions import build_prediction_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/dota2_drafts_ml.parquet"))
    parser.add_argument("--C", type=float, default=1.0)
    args = parser.parse_args()

    dataset = pd.read_parquet(args.dataset)
    split = temporal_split(dataset)
    features = get_draft_feature_columns(dataset)
    X_train, y_train = make_xy(split.train, features)
    X_val, y_val = make_xy(split.validation, features)

    model = make_logistic_regression(C=args.C)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_val)[:, 1]
    metrics = evaluate_probabilities(y_val, probabilities, model_name="Logistic Regression")
    predictions = build_prediction_table(split.validation, y_val, probabilities, model_name="Logistic Regression")

    Path("reports/metrics").mkdir(parents=True, exist_ok=True)
    Path("reports/metrics/baseline_validation.csv").write_text(pd.DataFrame([metrics]).to_csv(index=False), encoding="utf-8")
    predictions.to_csv("reports/metrics/baseline_validation_predictions.csv", index=False)
    Path("artifacts/models").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": features, "target": "radiant_win", "threshold": 0.5},
                "artifacts/models/logistic_regression_baseline.joblib")
    print(metrics)


if __name__ == "__main__":
    main()
