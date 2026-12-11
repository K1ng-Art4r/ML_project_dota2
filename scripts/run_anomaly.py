from pathlib import Path
import argparse
import pandas as pd

from dota_draft.validation.split import temporal_split
from dota_draft.anomaly.isolation_forest import fit_isolation_forest


def main():
    parser = argparse.ArgumentParser(description="Run Isolation Forest on later draft matches")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/dota2_drafts_ml.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/metrics/test_draft_anomaly_scores.csv"))
    args = parser.parse_args()
    dataset = pd.read_parquet(args.dataset)
    split = temporal_split(dataset)
    model, scored = fit_isolation_forest(split.train, split.test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    print(scored.head(20).to_string(index=False))
    print(f"Сохранено: {args.output}")


if __name__ == "__main__":
    main()
