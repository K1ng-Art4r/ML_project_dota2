import pandas as pd
from dota_draft.models.baseline import make_logistic_regression
from dota_draft.models.tuning import search_on_validation


def test_search_on_validation_returns_best_configuration():
    train = pd.DataFrame({"radiant_win": [0, 1] * 20, "pick_1": [-1, 1] * 20})
    validation = pd.DataFrame({"radiant_win": [0, 1] * 10, "pick_1": [-1, 1] * 10})
    results, model, params = search_on_validation(
        make_logistic_regression, {"C": [0.1, 1.0]}, train, validation, ["pick_1"]
    )
    assert len(results) == 2
    assert params["C"] in (0.1, 1.0)
    assert hasattr(model, "predict_proba")
