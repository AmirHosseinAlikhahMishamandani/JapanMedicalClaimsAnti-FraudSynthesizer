import pandas as pd


def test_fraud_labels_are_valid(synthetic_dir, fraud_labels):
    claims = pd.read_csv(synthetic_dir / "fraud_injected" / "claims.csv", dtype={"claim_id": "string"})
    valid_types = {
        "duplicate_billing",
        "upcoding",
        "excessive_testing",
        "drug_overprescribing",
        "dpc_severity_upcoding",
    }
    assert not fraud_labels.empty
    assert fraud_labels["claim_id"].isin(claims["claim_id"]).all()
    assert (fraud_labels["fraud_flag"] == 1).all()
    assert set(fraud_labels["fraud_type"]).issubset(valid_types)
    assert (fraud_labels["fraud_amount_points"] > 0).all()


def test_clean_files_remain_separate_from_fraud_injected(synthetic_dir):
    clean_claims = pd.read_csv(synthetic_dir / "clean" / "claims.csv", dtype={"claim_id": "string"})
    fraud_claims = pd.read_csv(synthetic_dir / "fraud_injected" / "claims.csv", dtype={"claim_id": "string"})
    assert len(clean_claims) == len(fraud_claims)
    assert fraud_claims["total_points"].sum() > clean_claims["total_points"].sum()


def test_duplicate_billing_creates_detectable_duplicate_pattern(synthetic_dir, fraud_labels):
    duplicate_claim_ids = fraud_labels[fraud_labels["fraud_type"] == "duplicate_billing"]["claim_id"]
    procedures = pd.read_csv(
        synthetic_dir / "fraud_injected" / "claim_procedures.csv",
        dtype={"claim_id": "string", "procedure_code": "string"},
        usecols=["claim_id", "patient_id", "provider_id", "procedure_code", "service_date"],
    )
    subset = procedures[procedures["claim_id"].isin(duplicate_claim_ids)]
    duplicate_count = subset.duplicated(["claim_id", "patient_id", "provider_id", "procedure_code", "service_date"]).sum()
    assert duplicate_count > 0


def test_overprescribing_and_dpc_upcoding_changed_target_tables(synthetic_dir, fraud_labels):
    drug_claims = set(fraud_labels[fraud_labels["fraud_type"] == "drug_overprescribing"]["claim_id"])
    dpc_claims = set(fraud_labels[fraud_labels["fraud_type"] == "dpc_severity_upcoding"]["claim_id"])
    drugs = pd.read_csv(synthetic_dir / "fraud_injected" / "claim_drugs.csv", dtype={"claim_id": "string"})
    dpc = pd.read_csv(synthetic_dir / "fraud_injected" / "claim_dpc.csv", dtype={"claim_id": "string"})
    assert (drugs[drugs["claim_id"].isin(drug_claims)]["days_supply"] > 56).any()
    assert (dpc[dpc["claim_id"].isin(dpc_claims)]["severity_flag"] == 1).any()
