from japan_claims_anti_fraud.generators.diagnosis_assignment_generator import (
    DiagnosisAssignmentConfig,
    DiagnosisAssignmentGenerator,
)


def test_every_claim_has_exactly_one_primary_diagnosis(claims, claim_diagnoses):
    primary = claim_diagnoses[claim_diagnoses["diagnosis_role"] == "PRIMARY"]
    counts = primary.groupby("claim_id").size()
    assert len(primary) == len(claims)
    assert counts.eq(1).all()
    merged = claims[["claim_id", "primary_diagnosis_code"]].merge(
        primary[["claim_id", "diagnosis_code"]], on="claim_id"
    )
    assert (merged["primary_diagnosis_code"].astype(str) == merged["diagnosis_code"].astype(str)).all()


def test_primary_diagnosis_is_episode_coherent(claims, claim_diagnoses):
    primary = claim_diagnoses[claim_diagnoses["diagnosis_role"] == "PRIMARY"]
    ctx = claims[["claim_id", "episode_id"]].merge(primary[["claim_id", "diagnosis_code"]], on="claim_id")
    assert (ctx.groupby("episode_id")["diagnosis_code"].nunique() == 1).all()


def test_diagnosis_reference_and_role_integrity(claims, claim_diagnoses):
    assert claim_diagnoses["claim_diagnosis_id"].is_unique
    assert claim_diagnoses["claim_id"].isin(claims["claim_id"]).all()
    assert set(claim_diagnoses["diagnosis_role"]).issubset({"PRIMARY", "SECONDARY"})
    assert claim_diagnoses["icd10_code"].notna().all()


def test_icd_codes_resolve_to_icd10_master(claim_diagnoses):
    import pandas as pd

    icd = pd.read_csv("data/icd10_2019_master_bilingual_complete.csv", dtype={"normalized_code": "string"})
    valid = set(icd["normalized_code"].dropna().map(DiagnosisAssignmentGenerator._normalize_icd10))
    normalized = claim_diagnoses["icd10_code"].map(DiagnosisAssignmentGenerator._normalize_icd10)
    assert normalized.isin(valid).all()


def test_sex_specific_diagnosis_constraints(claims, claim_diagnoses):
    cfg = DiagnosisAssignmentConfig()
    ctx = claim_diagnoses.merge(claims[["claim_id", "patient_sex"]], on="claim_id")

    male_bad = ctx[
        (ctx["patient_sex"] == "M")
        & (
            ctx["icd10_code"].map(lambda c: DiagnosisAssignmentGenerator._starts_with_any(c, cfg.female_only_icd_prefixes))
            | ctx["diagnosis_name_ja"].map(lambda n: any(token in str(n) for token in cfg.female_only_disease_name_tokens))
        )
    ]
    female_bad = ctx[
        (ctx["patient_sex"] == "F")
        & (
            ctx["icd10_code"].map(lambda c: DiagnosisAssignmentGenerator._starts_with_any(c, cfg.male_only_icd_prefixes))
            | ctx["diagnosis_name_ja"].map(lambda n: any(token in str(n) for token in cfg.male_only_disease_name_tokens))
        )
    ]

    assert male_bad.empty
    assert female_bad.empty
