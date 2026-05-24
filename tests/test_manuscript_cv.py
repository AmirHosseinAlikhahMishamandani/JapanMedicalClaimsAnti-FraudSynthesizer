import numpy as np
import pandas as pd
import pytest

from japan_claims_anti_fraud.ml.cross_validation import nested_cross_validate
from japan_claims_anti_fraud.ml.cross_validation import _validate_manuscript_cv_folds


def _toy_xy():
    X = pd.DataFrame({"x": np.arange(12), "z": np.arange(12) % 3})
    y = pd.Series([0, 1] * 6)
    return X, y


def test_manuscript_cv_does_not_fallback_to_random_stratified():
    X, y = _toy_xy()
    meta = pd.DataFrame({"provider_id": [f"PR{i % 3}" for i in range(len(X))]})
    with pytest.raises(ValueError, match="forbids fallback|requires claim_date"):
        nested_cross_validate(
            X,
            y,
            ["DummyClassifier"],
            meta=meta,
            outer_folds=3,
            inner_folds=2,
            strict_temporal=True,
        )


def test_manuscript_cv_fails_when_temporal_folds_missing():
    X, y = _toy_xy()
    meta = pd.DataFrame({"claim_date": ["not-a-date"] * len(X), "provider_id": [f"PR{i % 3}" for i in range(len(X))]})
    with pytest.raises(ValueError, match="could not build temporal_blocked outer folds"):
        nested_cross_validate(
            X,
            y,
            ["DummyClassifier"],
            meta=meta,
            outer_folds=3,
            inner_folds=2,
            strict_temporal=True,
        )


def test_manuscript_cv_fails_when_group_overlap_remaining():
    folds = [
        {"fold_id": 1, "outer_test_overlap": 1, "train_positive": 2, "test_positive": 1},
        {"fold_id": 2, "outer_test_overlap": 0, "train_positive": 2, "test_positive": 1},
    ]
    with pytest.raises(ValueError, match="group overlap"):
        _validate_manuscript_cv_folds(folds, min_folds=2, strategy_name="outer")


def test_manuscript_cv_reports_zero_positive_folds():
    folds = [
        {"fold_id": 1, "outer_test_overlap": 0, "train_positive": 2, "test_positive": 0},
        {"fold_id": 2, "outer_test_overlap": 0, "train_positive": 2, "test_positive": 1},
    ]
    with pytest.raises(ValueError, match="zero-positive"):
        _validate_manuscript_cv_folds(folds, min_folds=2, strategy_name="outer")
