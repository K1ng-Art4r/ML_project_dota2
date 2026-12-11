"""SHAP and LIME explanations for the fitted CatBoost and stacking models."""

import numpy as np
import pandas as pd
import shap
from catboost import Pool
from lime.lime_tabular import LimeTabularExplainer


def catboost_shap(model, features):
    values = model.get_feature_importance(Pool(features), type="ShapValues")
    return shap.Explanation(
        values=values[:, :-1],
        base_values=values[:, -1],
        data=features.to_numpy(),
        feature_names=features.columns.tolist(),
    )


def most_confident_cases(predictions):
    cases = predictions.copy()
    cases["Predicted"] = (cases["Stacking"] >= 0.5).astype(int)
    cases["Confidence"] = np.maximum(cases["Stacking"], 1 - cases["Stacking"])
    positive = cases["Predicted"].eq(1)
    actual = cases["Actual"].eq(1)
    cases["Type"] = np.select(
        [positive & actual, ~positive & ~actual, positive & ~actual],
        ["TP", "TN", "FP"],
        default="FN",
    )
    return (
        cases.sort_values("Confidence", ascending=False, kind="stable")
        .groupby("Type")
        .head(1)
    )


def explain_with_lime(train, cases, predictors, draft_columns):
    columns = train.columns.tolist()
    sample = train.sample(min(5000, len(train)), random_state=42)
    fill = train.median().fillna(0)
    explainer = LimeTabularExplainer(
        sample.fillna(fill).to_numpy(),
        feature_names=columns,
        class_names=["Dire", "Radiant"],
        categorical_features=[
            i for i, col in enumerate(columns) if col in draft_columns
        ],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )
    explanations = {}
    for match_id, row in cases.fillna(fill).iterrows():
        for name, predict in predictors.items():
            explanations[match_id, name] = explainer.explain_instance(
                row.to_numpy(),
                predict,
                labels=(1,),
                num_features=min(15, len(columns)),
                num_samples=3000,
            )
    return explanations


def agreement(left, right, *, rank_absolute=False):
    left_top = set(np.argsort(np.abs(left))[-10:])
    right_top = set(np.argsort(np.abs(right))[-10:])
    shared = list(left_top & right_top)
    left_rank, right_rank = (
        (np.abs(left), np.abs(right)) if rank_absolute else (left, right)
    )
    return {
        "Common Top-10": len(shared),
        "Jaccard": len(shared) / len(left_top | right_top),
        "Direction Agreement": (
            np.mean(np.sign(left[shared]) == np.sign(right[shared]))
            if shared
            else np.nan
        ),
        "Spearman": pd.Series(left_rank).corr(pd.Series(right_rank), method="spearman"),
    }


def lime_weights(explanation, n_features):
    weights = np.zeros(n_features)
    for index, value in explanation.as_map()[1]:
        weights[index] = value
    return weights
