import pandas as pd

from japan_claims_anti_fraud.validation.billing_consistency import (
    validate_billing_consistency,
)


def test_billing_validation_fails_non_fraud_amount_above_hard_cap():
    claims = pd.DataFrame(
        [
            {
                "claim_id": "C1",
                "claim_type": "followup",
                "care_setting": "outpatient",
                "total_points": 600000.0,
                "total_cost_yen": 6000000,
            },
        ]
    )
    empty = pd.DataFrame(columns=["claim_id", "total_points"])
    report = validate_billing_consistency(
        claims, empty, empty, pd.DataFrame(columns=["claim_id", "total_dpc_points"])
    )
    row = report[report["check"] == "non-fraud claim amount below hard cap"].iloc[0]
    assert row["status"] == "FAIL"
    assert row["rows_failed"] == 1


def test_billing_validation_allows_fraud_amount_above_hard_cap():
    claims = pd.DataFrame(
        [
            {
                "claim_id": "C1",
                "claim_type": "followup",
                "care_setting": "outpatient",
                "total_points": 600000.0,
                "total_cost_yen": 6000000,
            },
        ]
    )
    labels = pd.DataFrame([{"claim_id": "C1", "fraud_type": "upcoding"}])
    empty = pd.DataFrame(columns=["claim_id", "total_points"])
    report = validate_billing_consistency(
        claims,
        empty,
        empty,
        pd.DataFrame(columns=["claim_id", "total_dpc_points"]),
        fraud_labels=labels,
    )
    row = report[report["check"] == "non-fraud claim amount below hard cap"].iloc[0]
    assert row["status"] == "PASS"
    assert row["rows_failed"] == 0


def test_peer_group_outlier_evidence_preserves_count_fraction_and_threshold():
    eligible_count = 38
    excluded_count = 4
    claim_count = eligible_count + excluded_count
    claims = pd.DataFrame(
        {
            "claim_id": [f"C{index}" for index in range(claim_count)],
            "claim_type": ["followup"] * eligible_count + ["initial"] * excluded_count,
            "care_setting": ["outpatient"] * claim_count,
            "total_points": [1.0] * (eligible_count - 1)
            + [10_000.0]
            + [5.0] * excluded_count,
            "total_cost_yen": [10] * (eligible_count - 1)
            + [100_000]
            + [50] * excluded_count,
        }
    )
    empty = pd.DataFrame(columns=["claim_id", "total_points"])

    report = validate_billing_consistency(
        claims,
        empty,
        empty,
        pd.DataFrame(columns=["claim_id", "total_dpc_points"]),
    )

    row = report.loc[report["check"].eq("peer-group amount z-score outliers")].iloc[0]
    assert row["status"] == "WARN"
    assert row["rows_failed"] == 1
    assert row["numerator"] == 1
    assert row["denominator"] == eligible_count
    assert row["metric_value"] == 1 / eligible_count
    assert row["threshold"] == "row flag: |z|>6; WARN if flagged_count>0"


def test_peer_group_outlier_threshold_is_strictly_greater_than_six():
    claim_count = 37
    claims = pd.DataFrame(
        {
            "claim_id": [f"C{index}" for index in range(claim_count)],
            "claim_type": ["followup"] * claim_count,
            "care_setting": ["outpatient"] * claim_count,
            "total_points": [1.0] * (claim_count - 1) + [10_000.0],
            "total_cost_yen": [10] * (claim_count - 1) + [100_000],
        }
    )
    empty = pd.DataFrame(columns=["claim_id", "total_points"])

    report = validate_billing_consistency(
        claims,
        empty,
        empty,
        pd.DataFrame(columns=["claim_id", "total_dpc_points"]),
    )

    row = report.loc[report["check"].eq("peer-group amount z-score outliers")].iloc[0]
    assert row["status"] == "PASS"
    assert row["rows_failed"] == 0
    assert row["denominator"] == claim_count


def test_amount_warning_denominators_exclude_invalid_amounts():
    valid_count = 38
    claim_count = valid_count + 3
    claims = pd.DataFrame(
        {
            "claim_id": [f"C{index}" for index in range(claim_count)],
            "claim_type": ["followup"] * claim_count,
            "care_setting": ["outpatient"] * claim_count,
            "total_points": [1.0] * (valid_count - 1)
            + [300_000.0, float("nan"), -5.0, float("inf")],
            "total_cost_yen": [10] * (valid_count - 1)
            + [3_000_000, float("nan"), -50, float("inf")],
        }
    )
    empty = pd.DataFrame(columns=["claim_id", "total_points"])

    report = validate_billing_consistency(
        claims,
        empty,
        empty,
        pd.DataFrame(columns=["claim_id", "total_dpc_points"]),
    )

    extreme = report.loc[report["check"].eq("extreme amount flagged")].iloc[0]
    peer = report.loc[report["check"].eq("peer-group amount z-score outliers")].iloc[0]
    assert extreme["numerator"] == 1
    assert extreme["denominator"] == valid_count
    assert extreme["metric_value"] == 1 / valid_count
    assert peer["numerator"] == 1
    assert peer["denominator"] == valid_count
    assert peer["metric_value"] == 1 / valid_count


def test_extreme_amount_warning_preserves_count_fraction_and_threshold():
    claims = pd.DataFrame(
        {
            "claim_id": ["C1", "C2"],
            "claim_type": ["followup", "followup"],
            "care_setting": ["outpatient", "outpatient"],
            "total_points": [100.0, 300_000.0],
            "total_cost_yen": [1_000, 3_000_000],
        }
    )
    empty = pd.DataFrame(columns=["claim_id", "total_points"])

    report = validate_billing_consistency(
        claims,
        empty,
        empty,
        pd.DataFrame(columns=["claim_id", "total_dpc_points"]),
    )

    row = report.loc[report["check"].eq("extreme amount flagged")].iloc[0]
    assert row["status"] == "WARN"
    assert row["rows_failed"] == 1
    assert row["numerator"] == 1
    assert row["denominator"] == 2
    assert row["metric_value"] == 0.5
    assert row["threshold"] == (
        "row flag: total_points>250000; WARN if flagged_count>0"
    )
