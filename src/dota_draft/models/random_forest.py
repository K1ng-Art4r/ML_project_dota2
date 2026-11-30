"""Random Forest model factory."""

from sklearn.ensemble import RandomForestClassifier


def make_random_forest(
    n_estimators: int = 150,
    max_depth: int | None = 12,
    min_samples_split: int = 10,
    min_samples_leaf: int = 10,
    max_features: str | float = "sqrt",
    max_samples: float | None = 0.8,
    class_weight=None,
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """Create a computationally moderate Random Forest for the first comparison.

    Defaults intentionally limit tree size and train each tree on a subsample.
    Tune these parameters on Validation before choosing a final configuration.
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        max_samples=max_samples,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs,
    )
