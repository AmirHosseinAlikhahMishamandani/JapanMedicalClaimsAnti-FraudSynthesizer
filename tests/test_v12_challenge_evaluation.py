import numpy as np
import pandas as pd

from japan_claims_anti_fraud.ml.challenge_evaluation import (
    shifted_distribution_challenge,
    unseen_fraud_type_challenge,
)


def _challenge_data():
    rows = []
    for index in range(120):
        positive = index % 5 == 0
        rows.append(
            {
                "claim_id": f"C{index:04d}",
                "is_fraud": int(positive),
                "fraud_type_label": "type_a" if positive and index % 10 == 0 else "type_b" if positive else "",
                "fraud_amount_yen": 1000.0 if positive else 0.0,
            }
        )
    frame = pd.DataFrame(rows)
    X = pd.DataFrame(
        {
            "claim_total_points": np.arange(120, dtype=float) + frame["is_fraud"] * 50,
            "claims_last_7d": np.arange(120) % 8,
        }
    )
    fold = {"train_idx": np.arange(0, 80), "test_idx": np.arange(80, 120)}
    return frame, X, fold


def test_challenges_are_development_only_and_declared():
    frame, X, fold = _challenge_data()
    unseen = unseen_fraud_type_challenge(
        frame,
        X,
        development_fold=fold,
        model_name="LogisticRegression",
    )
    shifted, specification = shifted_distribution_challenge(
        frame,
        X,
        development_fold=fold,
        model_name="LogisticRegression",
    )

    assert set(unseen["status"]) == {"RUN"}
    assert (unseen["train_heldout_type_positives"] == 0).all()
    assert set(shifted["scenario"]) == {"observed_development_fold", "declared_covariate_shift"}
    assert specification["labels_modified"] is False
    assert specification["used_for_model_or_threshold_selection"] is False
