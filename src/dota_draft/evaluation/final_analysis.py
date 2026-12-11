"""Validation diagnostics, draft contribution and final chronological holdout."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from dota_draft.features.history import FULL_FEATURE_SET
from dota_draft.models.history import score_model

DIAGNOSTIC_MODELS = ("CatBoost", "Stacking")
METRICS = ("ROC-AUC", "Log Loss", "Accuracy")

ELO_GROUPS = ["0–50", "50–100", "100–200", "200–400", "400+"]
EXPERIENCE_GROUPS = ["0–20", "20–50", "50–100", "100–300", "300–500", "500+"]
COVERAGE_GROUPS = ["0–50%", "50–75%", "75–90%", "90–99%", "99–100%"]


def _scores(labels, predictions):
    return pd.DataFrame(
        [
            score_model(name, labels, probabilities)
            for name, probabilities in predictions.items()
        ]
    )


def _bootstrap_auc_delta(labels, before, after, groups=None):
    """Resample matched predictions together, optionally drawing whole weeks."""
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(500):
        if groups is None:
            rows = rng.integers(len(labels), size=len(labels))
        else:
            sampled = rng.integers(len(groups), size=len(groups))
            rows = np.concatenate([groups[group] for group in sampled])
        sample_labels = labels[rows]
        if np.unique(sample_labels).size == 2:
            deltas.append(
                roc_auc_score(sample_labels, after[rows])
                - roc_auc_score(sample_labels, before[rows])
            )
    limits = np.percentile(deltas, [2.5, 97.5]) if deltas else [np.nan, np.nan]
    summary = pd.DataFrame(
        [
            {
                "Delta AUC": roc_auc_score(labels, after)
                - roc_auc_score(labels, before),
                "CI 2.5%": limits[0],
                "CI 97.5%": limits[1],
            }
        ]
    )
    return summary, pd.DataFrame({"Delta AUC": deltas})


def _compare_draft(data, train, validation, test, catboost_model, draft_model):
    pre_draft = data.team_columns + [
        column for column in data.player_columns if "player_hero_" not in column
    ]
    feature_sets = {
        "Только драфт": data.draft_columns,
        "До драфта": pre_draft,
        "До драфта + пики и баны": pre_draft + data.draft_columns,
        "После драфта": data.feature_sets()[FULL_FEATURE_SET],
    }
    labels_train = train["radiant_win"]
    labels_val = validation["radiant_win"].to_numpy()
    labels_test = test["radiant_win"]
    val_probabilities, test_probabilities = {}, {}
    fitted = {"Только драфт": draft_model, "После драфта": catboost_model}
    for name, columns in feature_sets.items():
        model = fitted.get(name)
        if model is None:
            model = clone(catboost_model).fit(
                train[columns].astype("float32"), labels_train
            )
        val_probabilities[name] = model.predict_proba(
            validation[columns].astype("float32")
        )[:, 1]
        test_probabilities[name] = model.predict_proba(test[columns].astype("float32"))[
            :, 1
        ]

    validation_scores = _scores(labels_val, val_probabilities)
    validation_scores["N features"] = [
        len(columns) for columns in feature_sets.values()
    ]
    scores = validation_scores.set_index("Model")
    contributions = []
    for label, before, after in (
        ("Пики и баны", "До драфта", "До драфта + пики и баны"),
        (
            "История героев и владение героями",
            "До драфта + пики и баны",
            "После драфта",
        ),
        ("Полный вклад драфта", "До драфта", "После драфта"),
    ):
        delta = scores.loc[after] - scores.loc[before]
        contributions.append(
            {
                "Component": label,
                "Delta AUC": delta["ROC-AUC"],
                "Log Loss Improvement": -delta["Log Loss"],
                "Delta Accuracy": delta["Accuracy"],
            }
        )
    summary, deltas = _bootstrap_auc_delta(
        labels_val, val_probabilities["До драфта"], val_probabilities["После драфта"]
    )
    return {
        "draft_scores": validation_scores.merge(
            _scores(labels_test, test_probabilities),
            on="Model",
            suffixes=(" Validation", " Test"),
        ),
        "draft_contribution": pd.DataFrame(contributions),
        "draft_bootstrap": summary,
        "draft_bootstrap_samples": deltas,
    }


def evaluate_holdout(
    data, train, validation, test, ensemble, validation_probabilities, draft_model
):
    validation_scores = _scores(
        validation["radiant_win"], validation_probabilities
    ).sort_values("ROC-AUC", ascending=False, kind="stable", ignore_index=True)
    selected = validation_scores.at[0, "Model"]
    columns = data.feature_sets()[FULL_FEATURE_SET]
    labels_test = test["radiant_win"].to_numpy()
    test_probabilities = ensemble.predict_all(test[columns].astype("float32"))
    test_scores = _scores(labels_test, test_probabilities)
    comparison = validation_scores.merge(
        test_scores, on="Model", suffixes=(" Validation", " Test")
    )
    for metric, delta in zip(
        METRICS, ("Delta AUC", "Delta Log Loss", "Delta Accuracy")
    ):
        comparison[delta] = (
            comparison[f"{metric} Test"] - comparison[f"{metric} Validation"]
        )

    weeks = test["start_date_time"].dt.tz_localize(None).dt.to_period("W")
    week_groups = list(test.groupby(weeks, sort=True).indices.values())
    summary, samples = _bootstrap_auc_delta(
        labels_test,
        test_probabilities["CatBoost"],
        test_probabilities["Stacking"],
        week_groups,
    )
    return {
        "ensemble_validation": validation_scores,
        "ensemble_test": test_scores.sort_values("ROC-AUC", ascending=False),
        "ensemble_comparison": comparison,
        "selected_model": comparison.loc[comparison["Model"].eq(selected)],
        "ensemble_bootstrap": summary,
        "ensemble_bootstrap_samples": samples,
        **_compare_draft(
            data, train, validation, test, ensemble.estimators["CatBoost"], draft_model
        ),
    }


def _segment_scores(validation, predictions, segments):
    results = []
    for name, labels in segments.items():
        for group, rows in validation.groupby(
            labels, observed=True, dropna=False
        ).indices.items():
            if len(rows) < 100:
                continue
            actual = predictions["Actual"].to_numpy()[rows]
            for model in DIAGNOSTIC_MODELS:
                probs = predictions[model].to_numpy()[rows]
                results.append(
                    {
                        "Segment": name,
                        "Group": str(group),
                        "Matches": len(rows),
                        "Model": model,
                        "ROC-AUC": roc_auc_score(actual, probs)
                        if np.unique(actual).size == 2
                        else np.nan,
                        "Log Loss": log_loss(actual, probs, labels=[0, 1]),
                        "Accuracy": accuracy_score(actual, probs >= 0.5),
                    }
                )
    return pd.DataFrame(
        results, columns=["Segment", "Group", "Matches", "Model", *METRICS]
    )


def validation_diagnostics(data, validation, validation_probabilities):
    labels = validation["radiant_win"].to_numpy()
    predictions = pd.DataFrame(
        {
            "Actual": labels,
            **{name: validation_probabilities[name] for name in DIAGNOSTIC_MODELS},
        },
        index=validation.index.rename("match_id"),
    )
    thresholds, correct = [], {}
    for model in DIAGNOSTIC_MODELS:
        probs = predictions[model].to_numpy()
        correct[model] = (probs >= 0.5) == labels
        confidence = np.maximum(probs, 1 - probs)
        for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
            chosen = confidence >= threshold
            accuracy = correct[model][chosen].mean() if chosen.any() else np.nan
            mean_confidence = confidence[chosen].mean() if chosen.any() else np.nan
            thresholds.append(
                {
                    "Model": model,
                    "Confidence Threshold": threshold,
                    "Matches": chosen.sum(),
                    "Coverage": chosen.mean(),
                    "Errors": (chosen & ~correct[model]).sum(),
                    "Accuracy": accuracy,
                    "Mean Confidence": mean_confidence,
                    "Calibration Gap": mean_confidence - accuracy,
                }
            )

    cat, stack = (correct[name] for name in DIAGNOSTIC_MODELS)
    overlap = pd.DataFrame(
        {
            "Category": [
                "Both Correct",
                "Only CatBoost Correct",
                "Only Stacking Correct",
                "Both Incorrect",
            ],
            "Matches": [
                (cat & stack).sum(),
                (cat & ~stack).sum(),
                (~cat & stack).sum(),
                (~cat & ~stack).sum(),
            ],
        }
    )
    overlap["Share"] = overlap["Matches"] / len(labels)

    dates = validation["start_date_time"].dt
    experience = validation[
        ["radiant_player_prev_matches", "dire_player_prev_matches"]
    ].mean(axis=1, skipna=False)
    coverage = (
        validation[data.team_columns + data.player_columns + data.hero_columns]
        .notna()
        .mean(axis=1)
    )
    segments = _segment_scores(
        validation,
        predictions,
        {
            "Month": dates.strftime("%Y-%m"),
            "Quarter": dates.tz_localize(None).dt.to_period("Q"),
            "Patch": validation["patch"],
            "Elo Difference": pd.cut(
                validation["elo_diff"].abs(),
                [0, 50, 100, 200, 400, np.inf],
                labels=ELO_GROUPS,
                include_lowest=True,
            ),
            "Player Experience": pd.cut(
                experience,
                [0, 20, 50, 100, 300, 500, np.inf],
                labels=EXPERIENCE_GROUPS,
                include_lowest=True,
            ),
            "History Coverage": pd.cut(
                coverage,
                [0, 0.5, 0.75, 0.9, 0.99, 1],
                labels=COVERAGE_GROUPS,
                include_lowest=True,
            ),
        },
    )
    return {
        "validation_predictions": predictions.reset_index(),
        "confidence_thresholds": pd.DataFrame(thresholds),
        "error_overlap": overlap,
        "validation_segments": segments,
    }
