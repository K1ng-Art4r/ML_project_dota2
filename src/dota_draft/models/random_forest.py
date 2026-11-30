"""Random Forest model factory."""

from sklearn.ensemble import RandomForestClassifier


def make_random_forest(n_estimators: int = 300, max_depth: int | None = None,
                       min_samples_split: int = 2, min_samples_leaf: int = 2,
                       max_features: str | float = "sqrt", class_weight=None,
                       random_state: int = 42, n_jobs: int = -1) -> RandomForestClassifier:
    """Create a Random Forest classifier; tune parameters on Validation only."""
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
        max_features=max_features, class_weight=class_weight,
        random_state=random_state, n_jobs=n_jobs,
    )
