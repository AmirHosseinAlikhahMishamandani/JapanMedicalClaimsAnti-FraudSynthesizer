import numpy as np
import pandas as pd

from japan_claims_anti_fraud.validation.clinical_plausibility import validate_clinical_plausibility


def test_drug_rows_reference_claims_and_master(claims, claim_drugs):
    assert not claim_drugs.empty
    assert claim_drugs["claim_drug_id"].is_unique
    assert claim_drugs["claim_id"].isin(claims["claim_id"]).all()
    master_codes = set(pd.read_csv("data/drug_master.csv", dtype={"drug_code": "string"}, usecols=["drug_code"])["drug_code"])
    assert claim_drugs["drug_code"].isin(master_codes).all()


def test_drug_points_and_flags_are_consistent(claim_drugs):
    assert (claim_drugs["quantity"] > 0).all()
    assert (claim_drugs["days_supply"] > 0).all()
    assert (claim_drugs["points_per_unit"] >= 0).all()
    expected = (claim_drugs["quantity"] * claim_drugs["points_per_unit"]).round(2)
    assert np.allclose(expected, claim_drugs["total_points"])
    assert set(claim_drugs["outside_hospital_flag"]).issubset({0, 1})


def test_drug_classes_are_known(claim_drugs):
    valid = {
        "antihypertensive", "antidiabetic", "antibiotic", "analgesic", "respiratory",
        "gastrointestinal", "urology", "psychiatric", "dermatology", "cardiovascular",
    }
    assert set(claim_drugs["drug_class"]).issubset(valid)


def test_clean_drug_generation_passes_diagnosis_drug_compatibility(patients, claims, claim_diagnoses, claim_procedures, claim_drugs, claim_dpc):
    report = validate_clinical_plausibility(patients, claims, claim_diagnoses, claim_procedures, claim_drugs, claim_dpc)
    row = report[report["check"] == "diagnosis-drug compatibility"].iloc[0]
    assert row["status"] == "PASS"


def test_drug_generation_records_compatibility_fallback_reason_column(claim_drugs):
    assert "compatibility_fallback_reason" in claim_drugs.columns
    assert claim_drugs["compatibility_fallback_reason"].fillna("").map(lambda value: isinstance(value, str)).all()
