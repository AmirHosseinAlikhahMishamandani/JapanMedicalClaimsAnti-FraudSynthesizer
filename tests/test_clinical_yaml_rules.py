import pandas as pd

from japan_claims_anti_fraud.validation.clinical_plausibility import (
    load_clinical_rule_files,
    validate_clinical_plausibility,
)


def _base_tables():
    patients = pd.DataFrame({"patient_id": ["P1"], "age": [35], "sex": ["M"]})
    claims = pd.DataFrame({"claim_id": ["CL1"], "patient_id": ["P1"]})
    diagnoses = pd.DataFrame(
        {"claim_id": ["CL1"], "patient_id": ["P1"], "provider_id": ["H1"], "diagnosis_role": ["PRIMARY"], "diagnosis_code": ["D1"], "icd10_code": ["O800"]}
    )
    procedures = pd.DataFrame(columns=["claim_id", "patient_id", "provider_id", "procedure_category", "provider_specialty"])
    drugs = pd.DataFrame(columns=["claim_id", "patient_id", "provider_id", "drug_class"])
    dpc = pd.DataFrame(columns=["claim_id", "patient_id", "provider_id", "mdc_code"])
    return patients, claims, diagnoses, procedures, drugs, dpc


def test_clinical_validator_loads_yaml_rules():
    rules = load_clinical_rule_files()
    assert {"icd_age_sex_constraints", "diagnosis_procedure_compatibility", "diagnosis_drug_compatibility", "dpc_mdc_icd_compatibility", "provider_specialty_procedure_rules"}.issubset(rules)
    assert rules["icd_age_sex_constraints"]


def test_male_pregnancy_diagnosis_detected_from_rule_file():
    report = validate_clinical_plausibility(*_base_tables())
    row = report[report["check"] == "sex-diagnosis compatibility"].iloc[0]
    assert row["status"] == "FAIL"
    assert "no_male_obstetric_diagnoses" in row["failed_rule_id"]


def test_female_prostate_diagnosis_detected_from_rule_file():
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "N400"
    report = validate_clinical_plausibility(patients, claims, diagnoses, procedures, drugs, dpc)
    row = report[report["check"] == "sex-diagnosis compatibility"].iloc[0]
    assert row["status"] == "FAIL"
    assert "no_female_prostate_diagnoses" in row["failed_rule_id"]


def test_invalid_diagnosis_procedure_pair_detected_from_rule_file():
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "I10"
    procedures = pd.DataFrame({"claim_id": ["CL1"], "patient_id": ["P1"], "provider_id": ["H1"], "procedure_category": ["surgery"], "provider_specialty": ["internal_medicine"]})
    report = validate_clinical_plausibility(patients, claims, diagnoses, procedures, drugs, dpc)
    assert report[report["check"] == "diagnosis-procedure compatibility"].iloc[0]["status"] == "FAIL"


def test_invalid_diagnosis_drug_pair_detected_from_rule_file():
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "E11"
    drugs = pd.DataFrame({"claim_id": ["CL1"], "patient_id": ["P1"], "provider_id": ["H1"], "drug_class": ["urology"]})
    report = validate_clinical_plausibility(patients, claims, diagnoses, procedures, drugs, dpc)
    assert report[report["check"] == "diagnosis-drug compatibility"].iloc[0]["status"] == "FAIL"


def test_invalid_provider_specialty_procedure_pair_detected_from_rule_file():
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "M870"
    procedures = pd.DataFrame({"claim_id": ["CL1"], "patient_id": ["P1"], "provider_id": ["H1"], "procedure_category": ["surgery"], "provider_specialty": ["internal_medicine"]})
    report = validate_clinical_plausibility(patients, claims, diagnoses, procedures, drugs, dpc)
    assert report[report["check"] == "provider-specialty-procedure compatibility"].iloc[0]["status"] == "FAIL"


def test_dpc_mdc_icd_mismatch_detected_from_rule_file():
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "K35"
    dpc = pd.DataFrame({"claim_id": ["CL1"], "patient_id": ["P1"], "provider_id": ["H1"], "mdc_code": ["05"], "dpc_mdc_compatible_flag": [1]})
    report = validate_clinical_plausibility(patients, claims, diagnoses, procedures, drugs, dpc)
    assert report[report["check"] == "DPC-MDC-diagnosis compatibility"].iloc[0]["status"] == "FAIL"


def test_fraud_expected_violation_policy_classifies_intentional_signal():
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "I10"
    procedures = pd.DataFrame(
        {"claim_id": ["CL1"], "patient_id": ["P1"], "provider_id": ["H1"], "procedure_category": ["surgery"], "provider_specialty": ["internal_medicine"]}
    )
    labels = pd.DataFrame({"claim_id": ["CL1"], "fraud_type": ["upcoding"]})
    report = validate_clinical_plausibility(patients, claims, diagnoses, procedures, drugs, dpc, fraud_labels=labels)
    row = report[report["check"] == "diagnosis-procedure compatibility"].iloc[0]
    assert row["status"] == "EXPECTED_FRAUD_SIGNAL"
    assert row["rows_failed"] == 0
    assert row["expected_fraud_signal_rows"] == 1


def test_fraud_policy_does_not_hide_unjustified_clinical_failures():
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "I10"
    procedures = pd.DataFrame(
        {"claim_id": ["CL1"], "patient_id": ["P1"], "provider_id": ["H1"], "procedure_category": ["surgery"], "provider_specialty": ["internal_medicine"]}
    )
    labels = pd.DataFrame({"claim_id": ["CL1"], "fraud_type": ["duplicate_billing"]})
    report = validate_clinical_plausibility(patients, claims, diagnoses, procedures, drugs, dpc, fraud_labels=labels)
    row = report[report["check"] == "diagnosis-procedure compatibility"].iloc[0]
    assert row["status"] == "FAIL"
    assert row["unjustified_rows_failed"] == 1
