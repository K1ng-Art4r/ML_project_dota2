from dota_draft.evaluation.metrics import evaluate_probabilities


def test_metrics_are_finite():
    result = evaluate_probabilities([0, 1, 0, 1], [0.2, 0.8, 0.4, 0.6])
    assert 0 <= result["roc_auc"] <= 1
    assert result["log_loss"] > 0
    assert 0 <= result["accuracy"] <= 1
