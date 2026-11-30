"""CatBoost model factory."""


def make_catboost(iterations: int = 600, depth: int = 6, learning_rate: float = 0.05,
                  l2_leaf_reg: float = 3.0, random_seed: int = 42,
                  thread_count: int = -1, verbose: bool = False):
    """Create CatBoostClassifier. CatBoost is an optional dependency."""
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("Установите CatBoost: `pip install catboost`.") from exc
    return CatBoostClassifier(
        iterations=iterations, depth=depth, learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg, loss_function="Logloss", eval_metric="AUC",
        random_seed=random_seed, thread_count=thread_count, verbose=verbose,
        allow_writing_files=False,
    )
