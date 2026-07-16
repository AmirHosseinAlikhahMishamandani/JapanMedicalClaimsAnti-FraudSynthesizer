from types import SimpleNamespace

import numpy as np
import pytest

from japan_claims_anti_fraud.generators.diagnosis_assignment_generator import (
    DiagnosisAssignmentConfig,
    DiagnosisAssignmentGenerator,
)
from japan_claims_anti_fraud.validation.clinical_plausibility import load_clinical_rule_files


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


def test_neonatal_diagnoses_respect_claim_age_boundary(claims, claim_diagnoses):
    rules = load_clinical_rule_files()["icd_age_sex_constraints"]
    neonatal_rule = next(rule for rule in rules if rule["id"] == "neonatal_diagnoses_age_limited")
    prefixes = tuple(neonatal_rule["icd10_prefixes"])
    max_age = int(neonatal_rule["max_age_years"])
    ctx = claim_diagnoses.merge(
        claims[["claim_id", "patient_age_at_claim"]],
        on="claim_id",
        how="left",
    )
    neonatal = ctx[
        ctx["icd10_code"].map(
            lambda code: DiagnosisAssignmentGenerator._starts_with_any(
                code,
                prefixes,
            )
        )
    ]

    assert neonatal["patient_age_at_claim"].le(max_age).all()


def test_neonatal_age_filter_applies_to_requested_and_fallback_pools():
    generator = DiagnosisAssignmentGenerator.__new__(DiagnosisAssignmentGenerator)
    generator.config = DiagnosisAssignmentConfig()
    generator.all_indices = np.array([0, 1], dtype=np.int64)
    generator.icd10_code = np.array(["P071", "J00"])
    generator._age_constraint_rules = tuple(
        rule
        for rule in load_clinical_rule_files()["icd_age_sex_constraints"]
        if "max_age_years" in rule or "min_age_years" in rule
    )
    generator.is_female_only = np.array([False, False], dtype=bool)
    generator.is_male_only = np.array([False, False], dtype=bool)
    claim = SimpleNamespace(patient_sex="F", patient_age_at_claim=2)

    selected = generator._filter_by_patient_constraints(
        np.array([0], dtype=np.int64),
        claim,
    )

    assert selected.tolist() == [1]


def test_neonatal_age_filter_fails_closed_without_compatible_diagnosis():
    generator = DiagnosisAssignmentGenerator.__new__(DiagnosisAssignmentGenerator)
    generator.config = DiagnosisAssignmentConfig()
    generator.all_indices = np.array([0], dtype=np.int64)
    generator.icd10_code = np.array(["P071"])
    generator._age_constraint_rules = tuple(
        rule
        for rule in load_clinical_rule_files()["icd_age_sex_constraints"]
        if "max_age_years" in rule or "min_age_years" in rule
    )
    generator.is_female_only = np.array([False], dtype=bool)
    generator.is_male_only = np.array([False], dtype=bool)
    claim = SimpleNamespace(patient_sex="M", patient_age_at_claim=2)

    with pytest.raises(ValueError, match="no age- and sex-compatible candidates"):
        generator._filter_by_patient_constraints(
            np.array([0], dtype=np.int64),
            claim,
        )


def test_episode_shared_primary_uses_oldest_claim_age():
    generator = DiagnosisAssignmentGenerator.__new__(DiagnosisAssignmentGenerator)
    generator.config = DiagnosisAssignmentConfig(random_seed=11)
    generator.rng = np.random.default_rng(11)
    generator._candidate_cache = {
        ("pediatrics", "diagnostic", "outpatient"): np.array([0], dtype=np.int64),
    }
    generator._age_constraint_rules = tuple(
        rule
        for rule in load_clinical_rule_files()["icd_age_sex_constraints"]
        if "max_age_years" in rule or "min_age_years" in rule
    )
    generator.all_indices = np.array([0, 1], dtype=np.int64)
    generator.icd10_code = np.array(["P071", "J00"])
    generator.is_female_only = np.array([False, False], dtype=bool)
    generator.is_male_only = np.array([False, False], dtype=bool)
    generator.is_chronic = np.array([False, False], dtype=bool)
    generator.is_acute = np.array([False, True], dtype=bool)
    generator.is_dpc_mapped = np.array([False, False], dtype=bool)
    generator.is_inpatient_compatible = np.array([False, False], dtype=bool)
    generator.elderly_compatible = np.array([False, False], dtype=bool)
    claim = SimpleNamespace(
        selected_specialty="pediatrics",
        claim_type="diagnostic",
        care_setting="outpatient",
        patient_sex="F",
        patient_age_at_claim=1,
        episode_min_patient_age_at_claim=1,
        episode_max_patient_age_at_claim=2,
        chronic_condition_flag=0,
    )

    selected = generator._sample_primary_index(claim)

    assert generator.icd10_code[selected] == "J00"


def test_generator_age_filter_covers_every_canonical_age_rule():
    generator = DiagnosisAssignmentGenerator.__new__(DiagnosisAssignmentGenerator)
    generator._age_constraint_rules = tuple(
        rule
        for rule in load_clinical_rule_files()["icd_age_sex_constraints"]
        if "max_age_years" in rule or "min_age_years" in rule
    )
    representative_codes = [str(rule["icd10_prefixes"][0]) for rule in generator._age_constraint_rules]
    generator.icd10_code = np.asarray(representative_codes)
    indices = np.arange(len(representative_codes), dtype=np.int64)

    for index, rule in enumerate(generator._age_constraint_rules):
        if "max_age_years" in rule:
            mask = generator._age_compatible_mask(
                indices,
                float(rule["max_age_years"]) + 1,
            )
            assert not bool(mask[index])
        if "min_age_years" in rule:
            mask = generator._age_compatible_mask(
                indices,
                float(rule["min_age_years"]) - 1,
            )
            assert not bool(mask[index])
