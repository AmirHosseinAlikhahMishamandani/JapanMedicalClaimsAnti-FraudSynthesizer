"""Probability calibration utilities."""

from __future__ import annotations

import numpy as np

from japan_claims_anti_fraud.ml.evaluate import brier_score, expected_calibration_error


class PlattCalibrator:
    def fit(self, scores, y):
        scores = np.asarray(scores, dtype=float).clip(1e-6, 1 - 1e-6)
        y = np.asarray(y, dtype=float)
        logits = np.log(scores / (1 - scores))
        self.a_, self.b_ = 1.0, 0.0
        lr = 0.05
        for _ in range(300):
            pred = 1 / (1 + np.exp(-(self.a_ * logits + self.b_)))
            self.a_ -= lr * np.mean((pred - y) * logits)
            self.b_ -= lr * np.mean(pred - y)
        return self

    def predict(self, scores):
        scores = np.asarray(scores, dtype=float).clip(1e-6, 1 - 1e-6)
        logits = np.log(scores / (1 - scores))
        return (1 / (1 + np.exp(-(self.a_ * logits + self.b_)))).clip(0, 1)


def calibration_metrics(y_true, scores) -> dict[str, float]:
    return {"brier_score": brier_score(y_true, scores), "ece": expected_calibration_error(y_true, scores)}
