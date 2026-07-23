import pandas as pd
import pytest

from japan_claims_anti_fraud.validation.clinical_plausibility import (
    load_clinical_rule_files,
    load_fraud_expected_violation_policy,
    validate_clinical_plausibility,
)


def _base_tables():
    patients = pd.DataFrame({"patient_id": ["P1"], "age": [35], "sex": ["M"]})
    claims = pd.DataFrame(
        {
            "claim_id": ["CL1"],
            "patient_id": ["P1"],
            "patient_age_at_claim": [35],
        }
    )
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


def test_legacy_scenario_policy_is_scoped_to_subtype_and_scenario():
    policy = load_fraud_expected_violation_policy()

    assert policy[
        "drug_overprescribing:duplicate_therapeutic_class@legacy"
    ] == {"diagnosis_drug_compatibility"}
    assert policy[
        "drug_overprescribing:high_cost_substitution@legacy"
    ] == {"diagnosis_drug_compatibility"}
    assert "diagnosis_drug_compatibility" not in policy["drug_overprescribing"]
    assert "diagnosis_drug_compatibility" not in policy.get(
        "drug_overprescribing:duplicate_therapeutic_class",
        set(),
    )
    assert "diagnosis_drug_compatibility" not in policy.get(
        "drug_overprescribing:high_cost_substitution",
        set(),
    )


@pytest.mark.parametrize(
    ("fraud_subtype", "expected_status", "expected_rows", "unjustified_rows"),
    [
        ("diagnosis_incompatible_prescribing", "EXPECTED_FRAUD_SIGNAL", 1, 0),
        ("high_cost_substitution", "FAIL", 0, 1),
        ("duplicate_therapeutic_class", "FAIL", 0, 1),
    ],
)
def test_diagnosis_drug_expected_signal_is_subtype_specific(
    fraud_subtype,
    expected_status,
    expected_rows,
    unjustified_rows,
):
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "E11"
    drugs = pd.DataFrame(
        {
            "claim_id": ["CL1"],
            "patient_id": ["P1"],
            "provider_id": ["H1"],
            "drug_class": ["urology"],
        }
    )
    labels = pd.DataFrame(
        {
            "claim_id": ["CL1"],
            "fraud_type": ["drug_overprescribing"],
            "fraud_subtype": [fraud_subtype],
        }
    )

    report = validate_clinical_plausibility(
        patients,
        claims,
        diagnoses,
        procedures,
        drugs,
        dpc,
        fraud_labels=labels,
    )

    row = report[report["check"] == "diagnosis-drug compatibility"].iloc[0]
    assert row["status"] == expected_status
    assert row["expected_fraud_signal_rows"] == expected_rows
    assert row["unjustified_rows_failed"] == unjustified_rows


@pytest.mark.parametrize(
    "fraud_subtype",
    ["high_cost_substitution", "duplicate_therapeutic_class"],
)
def test_legacy_unenforced_diagnosis_drug_signal_is_expected(fraud_subtype):
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "E11"
    drugs = pd.DataFrame(
        {
            "claim_id": ["CL1"],
            "patient_id": ["P1"],
            "provider_id": ["H1"],
            "drug_class": ["urology"],
        }
    )
    labels = pd.DataFrame(
        {
            "claim_id": ["CL1"],
            "fraud_type": ["drug_overprescribing"],
            "fraud_subtype": [fraud_subtype],
            "fraud_difficulty_scenario": ["legacy"],
            "clinical_compatibility_enforced": [0],
        }
    )

    report = validate_clinical_plausibility(
        patients,
        claims,
        diagnoses,
        procedures,
        drugs,
        dpc,
        fraud_labels=labels,
    )

    row = report[report["check"] == "diagnosis-drug compatibility"].iloc[0]
    assert row["status"] == "EXPECTED_FRAUD_SIGNAL"
    assert row["expected_fraud_signal_rows"] == 1
    assert row["unjustified_rows_failed"] == 0


@pytest.mark.parametrize(
    ("scenario", "fraud_subtype", "compatibility_enforced"),
    [
        ("corrected_primary", "high_cost_substitution", 1),
        ("legacy", "high_cost_substitution", 1),
        ("legacy", "high_cost_substitution", "0"),
        ("legacy", "high_cost_substitution", False),
        ("legacy", "high_cost_substitution", float("nan")),
        (" legacy", "high_cost_substitution", 0),
        ("legacy", "high_cost_substitution ", 0),
        (None, "high_cost_substitution", 0),
        ("legacy", None, 0),
    ],
)
def test_scenario_specific_diagnosis_drug_policy_fails_closed(
    scenario,
    fraud_subtype,
    compatibility_enforced,
):
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "E11"
    drugs = pd.DataFrame(
        {
            "claim_id": ["CL1"],
            "patient_id": ["P1"],
            "provider_id": ["H1"],
            "drug_class": ["urology"],
        }
    )
    labels = pd.DataFrame(
        {
            "claim_id": ["CL1"],
            "fraud_type": ["drug_overprescribing"],
            "fraud_subtype": [fraud_subtype],
            "fraud_difficulty_scenario": [scenario],
            "clinical_compatibility_enforced": [compatibility_enforced],
        }
    )

    report = validate_clinical_plausibility(
        patients,
        claims,
        diagnoses,
        procedures,
        drugs,
        dpc,
        fraud_labels=labels,
    )

    row = report[report["check"] == "diagnosis-drug compatibility"].iloc[0]
    assert row["status"] == "FAIL"
    assert row["expected_fraud_signal_rows"] == 0
    assert row["unjustified_rows_failed"] == 1


@pytest.mark.parametrize(
    "missing_column",
    ["fraud_difficulty_scenario", "clinical_compatibility_enforced"],
)
def test_scenario_specific_diagnosis_drug_policy_requires_metadata(missing_column):
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients.loc[0, "sex"] = "F"
    diagnoses.loc[0, "icd10_code"] = "E11"
    drugs = pd.DataFrame(
        {
            "claim_id": ["CL1"],
            "patient_id": ["P1"],
            "provider_id": ["H1"],
            "drug_class": ["urology"],
        }
    )
    label_data = {
        "claim_id": ["CL1"],
        "fraud_type": ["drug_overprescribing"],
        "fraud_subtype": ["duplicate_therapeutic_class"],
        "fraud_difficulty_scenario": ["legacy"],
        "clinical_compatibility_enforced": [0],
    }
    del label_data[missing_column]

    report = validate_clinical_plausibility(
        patients,
        claims,
        diagnoses,
        procedures,
        drugs,
        dpc,
        fraud_labels=pd.DataFrame(label_data),
    )

    row = report[report["check"] == "diagnosis-drug compatibility"].iloc[0]
    assert row["status"] == "FAIL"
    assert row["expected_fraud_signal_rows"] == 0
    assert row["unjustified_rows_failed"] == 1


@pytest.mark.parametrize("role", ["PRIMARY", "SECONDARY"])
@pytest.mark.parametrize(
    ("claim_age", "expected_status", "expected_failed"),
    [(0, "PASS", 0), (1, "PASS", 0), (2, "FAIL", 1)],
)
def test_neonatal_age_rule_uses_claim_age_for_every_diagnosis_role(
    role,
    claim_age,
    expected_status,
    expected_failed,
):
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    # Keep the patient snapshot age deliberately different: clinical
    # compatibility must be evaluated at the claim's service time.
    patients.loc[0, "age"] = 35
    claims["patient_age_at_claim"] = claim_age
    diagnoses.loc[0, "diagnosis_role"] = role
    diagnoses.loc[0, "icd10_code"] = "P071"

    report = validate_clinical_plausibility(
        patients,
        claims,
        diagnoses,
        procedures,
        drugs,
        dpc,
    )
    row = report[report["check"] == "age-diagnosis compatibility"].iloc[0]

    assert row["status"] == expected_status
    assert int(row["denominator"]) == 1
    assert int(row["rows_failed"]) == expected_failed
    assert int(row["numerator"]) == 1 - expected_failed
    if expected_failed:
        assert "neonatal_diagnoses_age_limited" in row["failed_rule_id"]
        assert f'"age_at_diagnosis": "{claim_age}"' in row["example_rows"]


def test_missing_claim_age_fails_closed_for_strict_age_validation():
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    claims["patient_age_at_claim"] = None
    diagnoses.loc[0, "icd10_code"] = "P071"

    report = validate_clinical_plausibility(
        patients,
        claims,
        diagnoses,
        procedures,
        drugs,
        dpc,
    )
    context_row = report[
        report["check"] == "diagnosis age context completeness"
    ].iloc[0]
    compatibility_row = report[
        report["check"] == "age-diagnosis compatibility"
    ].iloc[0]

    assert context_row["status"] == "FAIL"
    assert int(context_row["rows_failed"]) == 1
    assert compatibility_row["status"] == "FAIL"
    assert "neonatal_diagnoses_age_limited" in compatibility_row["failed_rule_id"]


def test_absent_claim_age_column_fails_closed_in_strict_mode():
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    claims = claims.drop(columns=["patient_age_at_claim"])
    diagnoses.loc[0, "icd10_code"] = "P071"

    report = validate_clinical_plausibility(
        patients,
        claims,
        diagnoses,
        procedures,
        drugs,
        dpc,
    )

    context_row = report[
        report["check"] == "diagnosis age context completeness"
    ].iloc[0]
    assert context_row["status"] == "FAIL"
    assert int(context_row["rows_failed"]) == 1


def test_claim_age_is_reconciled_to_claim_year_and_birth_year():
    patients, claims, diagnoses, procedures, drugs, dpc = _base_tables()
    patients["birth_year"] = 2000
    claims["claim_date"] = "2026-01-01"
    claims["patient_age_at_claim"] = 1
    diagnoses.loc[0, "icd10_code"] = "P071"

    report = validate_clinical_plausibility(
        patients,
        claims,
        diagnoses,
        procedures,
        drugs,
        dpc,
    )
    temporal_row = report[
        report["check"] == "claim age temporal consistency"
    ].iloc[0]

    assert temporal_row["status"] == "FAIL"
    assert int(temporal_row["rows_failed"]) == 1
