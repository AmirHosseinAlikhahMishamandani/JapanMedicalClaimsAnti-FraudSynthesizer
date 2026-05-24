import pandas as pd

from japan_claims_anti_fraud.validation.billing_consistency import validate_billing_consistency


def test_billing_validation_fails_non_fraud_amount_above_hard_cap():
    claims = pd.DataFrame(
        [
            {"claim_id": "C1", "claim_type": "followup", "care_setting": "outpatient", "total_points": 600000.0, "total_cost_yen": 6000000},
        ]
    )
    empty = pd.DataFrame(columns=["claim_id", "total_points"])
    report = validate_billing_consistency(claims, empty, empty, pd.DataFrame(columns=["claim_id", "total_dpc_points"]))
    row = report[report["check"] == "non-fraud claim amount below hard cap"].iloc[0]
    assert row["status"] == "FAIL"
    assert row["rows_failed"] == 1


def test_billing_validation_allows_fraud_amount_above_hard_cap():
    claims = pd.DataFrame(
        [
            {"claim_id": "C1", "claim_type": "followup", "care_setting": "outpatient", "total_points": 600000.0, "total_cost_yen": 6000000},
        ]
    )
    labels = pd.DataFrame([{"claim_id": "C1", "fraud_type": "upcoding"}])
    empty = pd.DataFrame(columns=["claim_id", "total_points"])
    report = validate_billing_consistency(claims, empty, empty, pd.DataFrame(columns=["claim_id", "total_dpc_points"]), fraud_labels=labels)
    row = report[report["check"] == "non-fraud claim amount below hard cap"].iloc[0]
    assert row["status"] == "PASS"
    assert row["rows_failed"] == 0
