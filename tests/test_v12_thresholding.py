import numpy as np

from japan_claims_anti_fraud.ml.thresholding import (
    threshold_cost_sensitive,
    threshold_max_f1,
    threshold_youden_j,
)


def _brute_threshold(y, scores, objective):
    best_threshold = 0.5
    best_value = -float("inf")
    for threshold in sorted(set(scores), reverse=True):
        prediction = scores >= threshold
        value = objective(prediction)
        if value > best_value:
            best_threshold = threshold
            best_value = value
    return best_threshold


def test_linearithmic_threshold_algorithms_match_brute_force_with_ties():
    y = np.array([0, 1, 0, 1, 1, 0])
    scores = np.array([0.9, 0.9, 0.7, 0.4, 0.4, 0.1])
    amounts = np.array([0, 100, 0, 300, 200, 0], dtype=float)

    expected_f1 = _brute_threshold(
        y,
        scores,
        lambda pred: 2 * ((pred & (y == 1)).sum() / max(pred.sum(), 1)) * ((pred & (y == 1)).sum() / y.sum())
        / max((pred & (y == 1)).sum() / max(pred.sum(), 1) + (pred & (y == 1)).sum() / y.sum(), 1e-12),
    )
    expected_youden = _brute_threshold(
        y,
        scores,
        lambda pred: (pred & (y == 1)).sum() / (y == 1).sum() + ((~pred) & (y == 0)).sum() / (y == 0).sum() - 1,
    )
    expected_cost = _brute_threshold(
        y,
        scores,
        lambda pred: float((amounts[pred] * y[pred]).sum() - 25 * pred.sum() - 10 * (pred & (y == 0)).sum()),
    )

    assert threshold_max_f1(y, scores) == expected_f1
    assert threshold_youden_j(y, scores) == expected_youden
    assert threshold_cost_sensitive(y, scores, amounts, investigation_cost=25, false_positive_penalty=10) == expected_cost
