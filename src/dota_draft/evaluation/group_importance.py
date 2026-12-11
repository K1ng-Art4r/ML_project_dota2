"""CatBoost importance and grouped within-patch permutations."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


def group_importance(model, validation, columns_all, groups):
    selection_val = validation[columns_all].astype("float32")
    labels = validation["radiant_win"]
    selection_probs = model.predict_proba(selection_val)[:, 1]
    selection_auc = roc_auc_score(labels, selection_probs)
    selection_loss = log_loss(labels, selection_probs)

    feature_to_group = {
        feature: group for group, columns in groups.items() for feature in columns
    }
    feature_importance_df = pd.DataFrame(
        {
            "Feature": columns_all,
            "Importance": model.get_feature_importance(type="PredictionValuesChange"),
        }
    )
    feature_importance_df["Group"] = feature_importance_df["Feature"].map(
        feature_to_group
    )
    feature_importance_df = feature_importance_df.sort_values(
        "Importance", ascending=False
    ).reset_index(drop=True)

    group_importance_df = (
        feature_importance_df.groupby("Group")
        .agg(
            Features=("Feature", "size"),
            Total_importance=("Importance", "sum"),
            Mean_importance=("Importance", "mean"),
            Zero_importance=("Importance", lambda x: (x == 0).sum()),
        )
        .sort_values("Total_importance", ascending=False)
    )

    # Перемешиваем признаки внутри одного месяца и патча, чтобы сравнивать матчи в похожих условиях.
    strata = (
        validation["start_date_time"].dt.strftime("%Y-%m")
        + "_"
        + validation["patch"].astype(str)
    )
    strata_indices = (
        pd.Series(np.arange(len(selection_val))).groupby(strata.to_numpy()).indices
    )

    rng = np.random.default_rng(42)
    n_repeats = 3
    permutations = []
    for _ in range(n_repeats):
        shuffled = np.arange(len(selection_val))

        for positions in strata_indices.values():
            shuffled[positions] = rng.permutation(positions)
        permutations.append(shuffled)

    permutation_results = []
    for group_name, columns in groups.items():
        auc_drops = []
        loss_increases = []

        for shuffled in permutations:
            X_permuted = selection_val.copy()
            X_permuted[columns] = selection_val[columns].to_numpy()[shuffled]
            probabilities = model.predict_proba(X_permuted)[:, 1]
            auc_drops.append(selection_auc - roc_auc_score(labels, probabilities))
            loss_increases.append(log_loss(labels, probabilities) - selection_loss)
        permutation_results.append(
            {
                "Group": group_name,
                "Features": len(columns),
                "AUC Drop": np.mean(auc_drops),
                "AUC Drop Std": np.std(auc_drops, ddof=1),
                "Log Loss Increase": np.mean(loss_increases),
            }
        )

    permutation_df = (
        pd.DataFrame(permutation_results)
        .sort_values("AUC Drop", ascending=False)
        .reset_index(drop=True)
    )
    return feature_importance_df, group_importance_df, permutation_df
