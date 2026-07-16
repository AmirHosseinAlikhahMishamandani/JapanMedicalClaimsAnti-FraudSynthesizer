import pandas as pd

from japan_claims_anti_fraud.ml.simple_rule_comparator import AuditableRuleComparator


def test_simple_comparator_is_label_free_and_auditable():
    X = pd.DataFrame(
        {
            "claim_total_points": [10, 20, 30, 1000],
            "claims_last_7d": [1, 1, 2, 20],
            "category": ["a", "a", "b", "b"],
        }
    )
    comparator = AuditableRuleComparator().fit(X)
    scores = comparator.predict_proba(X)[:, 1]
    specification = comparator.audit_specification()

    assert scores[-1] > scores[0]
    assert specification["training_labels_used"] is False
    assert {rule["feature"] for rule in specification["rules"]} == {"claim_total_points", "claims_last_7d"}
