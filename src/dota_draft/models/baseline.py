"""Logistic Regression and Dummy baseline models."""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression


def make_logistic_regression(C: float = 1.0, solver: str = "liblinear",
                             max_iter: int = 1000, random_state: int = 42) -> LogisticRegression:
    """Create the team's regularized Logistic Regression baseline."""
    # L2 is sklearn LogisticRegression default; omit deprecated `penalty="l2"`.
    return LogisticRegression(C=C, solver=solver, max_iter=max_iter,
                              random_state=random_state)


def make_dummy_classifier(strategy: str = "prior") -> DummyClassifier:
    """Create a non-feature-based control model."""
    return DummyClassifier(strategy=strategy)


def train_baseline(X_train, y_train, **kwargs) -> LogisticRegression:
    model = make_logistic_regression(**kwargs)
    model.fit(X_train, y_train)
    return model
