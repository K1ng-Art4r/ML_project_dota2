"""Estimators and feature ablations from the historical draft experiment."""

from time import perf_counter

import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from dota_draft.evaluation.metrics import evaluate_probabilities


def logistic_regression(columns, draft_columns):
    history_columns = [column for column in columns if column not in draft_columns]
    transformers = [("draft", "passthrough", draft_columns)]
    if history_columns:
        history_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("history", history_pipeline, history_columns))
    return Pipeline(
        [
            ("preprocessor", ColumnTransformer(transformers)),
            (
                "model",
                LogisticRegression(
                    C=1.0, solver="liblinear", max_iter=2000, random_state=42
                ),
            ),
        ]
    )


def catboost():
    return CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )


def lightgbm(n_estimators=350, **kwargs):
    return LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=40,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
        **kwargs,
    )


def xgboost():
    return XGBClassifier(
        n_estimators=350,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=4,
        verbosity=0,
    )


def score_model(name, labels, probabilities):
    scores = evaluate_probabilities(labels, probabilities, model_name=name)
    return {
        "Model": scores["model"],
        "ROC-AUC": scores["roc_auc"],
        "Log Loss": scores["log_loss"],
        "Accuracy": scores["accuracy"],
    }


def train_ablations(train, validation, feature_sets, draft_columns):
    labels_train, labels_val = train["radiant_win"], validation["radiant_win"]
    results, models = [], {}
    for set_name, columns in feature_sets.items():
        X_train = train[columns].astype("float32")
        X_val = validation[columns].astype("float32")
        candidates = {
            "Logistic Regression": logistic_regression(columns, draft_columns),
            "CatBoost": catboost(),
        }
        for name, model in candidates.items():
            start = perf_counter()
            model.fit(X_train, labels_train)
            probabilities = model.predict_proba(X_val)[:, 1]
            results.append(
                {
                    "Features": set_name,
                    "N features": len(columns),
                    **score_model(name, labels_val, probabilities),
                    "Time, sec": round(perf_counter() - start, 2),
                }
            )
            models[set_name, name] = model

    scores = pd.DataFrame(results)
    baseline = scores.loc[scores["Features"] == "Только драфт"].set_index("Model")
    scores["Delta AUC"] = scores["ROC-AUC"] - scores["Model"].map(baseline["ROC-AUC"])
    scores["Log Loss improvement"] = (
        scores["Model"].map(baseline["Log Loss"]) - scores["Log Loss"]
    )
    return scores.sort_values("ROC-AUC", ascending=False).reset_index(drop=True), models
