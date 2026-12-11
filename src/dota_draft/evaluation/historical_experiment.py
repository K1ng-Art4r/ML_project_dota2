"""Run the historical feature ablation, importance and ensemble experiments."""

from time import perf_counter

import pandas as pd
from scipy.sparse import csr_matrix

from dota_draft.features.history import FULL_FEATURE_SET, HistoricalDataset
from dota_draft.models.ensemble import FittedEnsemble, fit_ensemble
from dota_draft.models.history import (
    catboost,
    lightgbm,
    logistic_regression,
    score_model,
    train_ablations,
    xgboost,
)
from dota_draft.validation.split import temporal_split

from .final_analysis import evaluate_holdout, validation_diagnostics
from .group_importance import group_importance


def run_historical_experiment(
    data: HistoricalDataset,
) -> tuple[dict[str, pd.DataFrame], FittedEnsemble]:
    split = temporal_split(data.matches)
    validation = split.validation
    val_start = validation["start_date_time"].min().timestamp()
    train = split.train.loc[data.end_times.reindex(split.train.index).lt(val_start)]
    for name, frame in (
        ("Train", train),
        ("Validation", validation),
        ("Test", split.test),
    ):
        if frame["radiant_win"].nunique() != 2:
            raise ValueError(f"В выборке {name} нужны матчи с победами обеих сторон.")

    feature_sets = data.feature_sets()
    ablations, models = train_ablations(
        train, validation, feature_sets, data.draft_columns
    )
    columns = feature_sets[FULL_FEATURE_SET]
    catboost_model = models[FULL_FEATURE_SET, "CatBoost"]
    features, groups, permutations = group_importance(
        catboost_model, validation, columns, data.feature_groups()
    )

    X_train = train[columns].astype("float32")
    X_val = validation[columns].astype("float32")
    y_train = train["radiant_win"].to_numpy()
    y_val = validation["radiant_win"].to_numpy()

    # Отдельный эксперимент с 200 деревьями на разреженной матрице.
    start = perf_counter()
    sparse_lgbm = lightgbm(
        n_estimators=200, zero_as_missing=False, use_missing=True, force_col_wise=True
    )
    sparse_lgbm.fit(csr_matrix(X_train.to_numpy()), y_train)
    probabilities = sparse_lgbm.predict_proba(csr_matrix(X_val.to_numpy()))[:, 1]
    lightgbm_baseline = pd.DataFrame(
        [
            {
                "Features": len(columns),
                **score_model("LightGBM", y_val, probabilities),
                "Time, sec": round(perf_counter() - start, 2),
            }
        ]
    )

    templates = {
        "Logistic Regression": logistic_regression(columns, data.draft_columns),
        "CatBoost": catboost(),
        "LightGBM": lightgbm(),
        "XGBoost": xgboost(),
    }
    ensemble, folds, weights = fit_ensemble(
        X_train,
        y_train,
        train["start_date_time"].dt.as_unit("s").astype("int64").to_numpy(),
        data.end_times.reindex(train.index).to_numpy(),
        templates,
        {
            name: models[FULL_FEATURE_SET, name]
            for name in ("Logistic Regression", "CatBoost")
        },
    )
    validation_probabilities = ensemble.predict_all(X_val)
    holdout_reports = evaluate_holdout(
        data,
        train,
        validation,
        split.test,
        ensemble,
        validation_probabilities,
        draft_model=models["Только драфт", "CatBoost"],
    )
    diagnostics = validation_diagnostics(data, validation, validation_probabilities)
    split_summary = split.summary()
    split_summary["used_for_fit"] = [len(train), 0, 0]
    return {
        "split": split_summary,
        "ablation_validation": ablations,
        "catboost_features": features,
        "catboost_groups": groups.reset_index(),
        "catboost_permutation": permutations,
        "lightgbm_sparse_validation": lightgbm_baseline,
        "ensemble_oof_folds": folds,
        "ensemble_weights": weights,
        **holdout_reports,
        **diagnostics,
    }, ensemble
