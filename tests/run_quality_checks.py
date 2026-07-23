"""Standard-library runner for core generated-data quality checks.

This complements the pytest suite for environments where pytest is not
installed.
"""

# ruff: noqa: E402

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from japan_claims_anti_fraud.generators.diagnosis_assignment_generator import (
    DiagnosisAssignmentConfig,
    DiagnosisAssignmentGenerator,
)
from japan_claims_anti_fraud.pipeline import run_pipeline

REFERENCE_DATA_SENTINELS = (
    ROOT / "data" / "japan_city_population_2020_ja.csv",
    ROOT / "data" / "mhlw_hospital_master.csv",
    ROOT / "data" / "disease_name_master.csv",
    ROOT / "data" / "icd10_2019_master_bilingual_complete.csv",
    ROOT / "data" / "medical_action_master.csv",
    ROOT / "data" / "drug_master.csv",
    ROOT
    / "data"
    / "ndb_open_data_10"
    / "medical_patient_count"
    / "Medical practice — Initial_follow-up consultation fees — number of patients by sex and age__入院.csv",
    ROOT
    / "data"
    / "ndb_open_data_10"
    / "medical_patient_count"
    / "Medical practice — Initial_follow-up consultation fees — number of patients by sex and age__外来.csv",
    ROOT
    / "data"
    / "ndb_open_data_10"
    / "medical_patient_count"
    / "Medical practice — Initial_follow-up consultation fees — number of patients by prefecture__入院.csv",
    ROOT
    / "data"
    / "ndb_open_data_10"
    / "medical_patient_count"
    / "Medical practice — Initial_follow-up consultation fees — number of patients by prefecture__外来.csv",
    ROOT
    / "data"
    / "ndb_open_data_10"
    / "medical_procedure_billed_count"
    / "Medical procedures —Initial_follow-up consultation fees — by month__入院.csv",
    ROOT
    / "data"
    / "ndb_open_data_10"
    / "medical_procedure_billed_count"
    / "Medical procedures —Initial_follow-up consultation fees — by month__入院（加算）.csv",
    ROOT
    / "data"
    / "ndb_open_data_10"
    / "medical_procedure_billed_count"
    / "Medical procedures —Initial_follow-up consultation fees — by month__外来.csv",
    ROOT
    / "data"
    / "ndb_open_data_10"
    / "medical_procedure_billed_count"
    / "Medical procedures —Initial_follow-up consultation fees — by month__外来（加算）.csv",
    ROOT / "data" / "dpc_sheets" / "01_mdc_names.csv",
    ROOT / "data" / "dpc_sheets" / "02_classification_names.csv",
    ROOT / "data" / "dpc_sheets" / "04_icd_mapping.csv",
    ROOT / "data" / "dpc_sheets" / "11_dpc_points_table.csv",
    ROOT / "data" / "dpc_sheets" / "12_conversion_table.csv",
)


def assert_true(condition: bool, message: str) -> None:
    if not bool(condition):
        raise AssertionError(message)


def run_checks(synthetic_dir: Path) -> None:
    patients = pd.read_csv(synthetic_dir / "patients.csv", dtype={"patient_id": "string"}, usecols=["patient_id"])
    providers = pd.read_csv(synthetic_dir / "providers.csv", dtype={"provider_id": "string"}, usecols=["provider_id"])
    episodes = pd.read_csv(
        synthetic_dir / "episodes.csv",
        dtype={"episode_id": "string", "patient_id": "string", "provider_id": "string"},
    )
    claims = pd.read_csv(
        synthetic_dir / "claims.csv",
        dtype={
            "claim_id": "string",
            "episode_id": "string",
            "patient_id": "string",
            "provider_id": "string",
            "primary_diagnosis_code": "string",
        },
    )
    diagnoses = pd.read_csv(
        synthetic_dir / "claim_diagnoses.csv",
        dtype={"claim_id": "string", "diagnosis_code": "string", "icd10_code": "string"},
    )
    procedures = pd.read_csv(synthetic_dir / "claim_procedures.csv", dtype={"claim_id": "string"})
    drugs = pd.read_csv(synthetic_dir / "claim_drugs.csv", dtype={"claim_id": "string", "drug_code": "string"})
    dpc = pd.read_csv(synthetic_dir / "claim_dpc.csv", dtype={"claim_id": "string"})
    labels = pd.read_csv(synthetic_dir / "fraud_labels.csv", dtype={"claim_id": "string"})

    assert_true(claims["claim_id"].is_unique, "claim_id must be unique")
    assert_true(len(claims) == int(pd.to_numeric(episodes["expected_claim_count"]).sum()), "claims must expand expected_claim_count")
    assert_true(claims["patient_id"].isin(patients["patient_id"]).all(), "claim patient_id FK failed")
    assert_true(claims["provider_id"].isin(providers["provider_id"]).all(), "claim provider_id FK failed")
    assert_true(((episodes["patient_sex"] == "M") & (episodes["selected_specialty"] == "obstetrics_gynecology")).sum() == 0, "male OB/GYN episodes found")

    primary = diagnoses[diagnoses["diagnosis_role"] == "PRIMARY"]
    assert_true(len(primary) == len(claims), "every claim must have one primary diagnosis row")
    merged_primary = claims[["claim_id", "episode_id", "primary_diagnosis_code"]].merge(
        primary[["claim_id", "diagnosis_code", "icd10_code", "diagnosis_name_ja"]],
        on="claim_id",
    )
    assert_true((merged_primary["primary_diagnosis_code"].astype(str) == merged_primary["diagnosis_code"].astype(str)).all(), "claims.primary_diagnosis_code mismatch")
    assert_true((merged_primary.groupby("episode_id")["diagnosis_code"].nunique() == 1).all(), "episode primary diagnosis coherence failed")

    icd = pd.read_csv(ROOT / "data" / "icd10_2019_master_bilingual_complete.csv", dtype={"normalized_code": "string"}, usecols=["normalized_code"])
    valid_icd = set(icd["normalized_code"].dropna().map(DiagnosisAssignmentGenerator._normalize_icd10))
    assert_true(diagnoses["icd10_code"].map(DiagnosisAssignmentGenerator._normalize_icd10).isin(valid_icd).all(), "invalid ICD-10 output rows found")

    cfg = DiagnosisAssignmentConfig()
    sex_ctx = diagnoses.merge(claims[["claim_id", "patient_sex"]], on="claim_id")
    male_bad = sex_ctx[
        (sex_ctx["patient_sex"] == "M")
        & (
            sex_ctx["icd10_code"].map(lambda c: DiagnosisAssignmentGenerator._starts_with_any(c, cfg.female_only_icd_prefixes))
            | sex_ctx["diagnosis_name_ja"].map(lambda n: any(token in str(n) for token in cfg.female_only_disease_name_tokens))
        )
    ]
    female_bad = sex_ctx[
        (sex_ctx["patient_sex"] == "F")
        & (
            sex_ctx["icd10_code"].map(lambda c: DiagnosisAssignmentGenerator._starts_with_any(c, cfg.male_only_icd_prefixes))
            | sex_ctx["diagnosis_name_ja"].map(lambda n: any(token in str(n) for token in cfg.male_only_disease_name_tokens))
        )
    ]
    assert_true(male_bad.empty and female_bad.empty, "sex-specific diagnosis conflict found")

    assert_true(claims[claims["claim_type"] != "dpc"]["claim_id"].isin(procedures["claim_id"]).all(), "non-DPC claim missing procedure")
    assert_true(set(dpc["claim_id"]) == set(claims[(claims["claim_type"] == "dpc") & (claims["care_setting"] == "inpatient")]["claim_id"]), "DPC claim coverage failed")
    assert_true(not drugs.empty, "claim_drugs.csv should not be empty")
    assert_true(not labels.empty and (labels["fraud_amount_points"] > 0).all(), "fraud labels invalid")

    report = pd.read_csv(synthetic_dir / "validation_report.csv")
    assert_true((report["status"] == "PASS").all(), "validation_report contains failures")
    print("quality checks passed")


def main() -> None:
    missing = [path for path in REFERENCE_DATA_SENTINELS if not path.is_file()]
    if missing:
        print(
            "quality checks skipped: external reference assets are not installed; "
            "see docs/DATA_SOURCES_AND_RIGHTS.md"
        )
        return
    with TemporaryDirectory(prefix="jclaims_quality_") as tmp_dir:
        synthetic_dir = run_pipeline(
            n_patients=30,
            n_episodes=60,
            output_dir=Path(tmp_dir) / "synthetic",
            seed=42,
            project_root=ROOT,
            fast_test_mode=True,
            max_providers=100,
            max_actions=500,
            max_drugs=500,
            write_parquet=False,
            write_inventory=False,
        )
        run_checks(synthetic_dir)


if __name__ == "__main__":
    main()
