import shutil
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
import pytest

from japan_claims_anti_fraud.generators.fraud_injection_engine import (
    FraudInjectionConfig,
    FraudInjectionEngine,
)
from japan_claims_anti_fraud.validation.fraud_validation import validate_fraud
from japan_claims_anti_fraud.validation.validation_report import (
    _apply_evidence_hierarchy,
)


REQUIRED = [
    "patients.csv",
    "providers.csv",
    "provider_specialties.csv",
    "episodes.csv",
    "claims.csv",
    "claim_diagnoses.csv",
    "claim_procedures.csv",
    "claim_drugs.csv",
    "claim_dpc.csv",
]


def _copy_clean(synthetic_dir, tmp_path):
    for name in REQUIRED:
        shutil.copy2(synthetic_dir / "clean" / name, tmp_path / name)


def _run_copy_claim_fraud(synthetic_dir, tmp_path, **counts):
    _copy_clean(synthetic_dir, tmp_path)
    config_values = {
        "random_seed": 444,
        "duplicate_billing_count": 0,
        "duplicate_near_claim_count": 0,
        "upcoding_count": 0,
        "excessive_testing_count": 0,
        "drug_overprescribing_count": 0,
        "dpc_severity_upcoding_count": 0,
        "phantom_billing_count": 0,
        "unbundling_count": 0,
        "provider_collusion_count": 0,
        "allow_multi_fraud_claims": True,
        "max_mutations_per_claim": 5,
    }
    config_values.update(counts)
    config = FraudInjectionConfig(**config_values)
    FraudInjectionEngine(tmp_path, config=config).generate()
    labels = pd.read_csv(
        tmp_path / "fraud_labels.csv",
        dtype={"claim_id": "string", "provider_id": "string"},
    )
    diagnoses = pd.read_csv(
        tmp_path / "fraud_injected" / "claim_diagnoses.csv",
        dtype={
            "claim_id": "string",
            "claim_diagnosis_id": "string",
            "provider_id": "string",
        },
    )
    return labels, diagnoses


def _assert_one_primary(diagnoses: pd.DataFrame, claim_ids) -> None:
    claim_ids = pd.Series(list(claim_ids), dtype="string").dropna().astype(str)
    assert not claim_ids.empty
    primary = diagnoses[
        diagnoses["diagnosis_role"].astype(str).str.upper() == "PRIMARY"
    ]
    counts = primary.groupby(primary["claim_id"].astype(str)).size()
    missing = set(claim_ids) - set(counts.index)
    assert not missing
    assert (counts.reindex(claim_ids).fillna(0).astype(int) == 1).all()


def _assert_claim_temporal_integrity(run_dir) -> None:
    claims = pd.read_csv(
        run_dir / "fraud_injected" / "claims.csv", dtype={"episode_id": "string"}
    )
    episodes = pd.read_csv(
        run_dir / "fraud_injected" / "episodes.csv", dtype={"episode_id": "string"}
    )
    patients = pd.read_csv(
        run_dir / "fraud_injected" / "patients.csv", dtype={"patient_id": "string"}
    )
    claims["claim_date"] = pd.to_datetime(claims["claim_date"], errors="coerce")
    claims["_sequence"] = pd.to_numeric(
        claims["claim_sequence_in_episode"], errors="coerce"
    )
    episode_dates = episodes[
        ["episode_id", "episode_start_date", "episode_end_date"]
    ].copy()
    episode_dates["episode_start_date"] = pd.to_datetime(
        episode_dates["episode_start_date"], errors="coerce"
    )
    episode_dates["episode_end_date"] = pd.to_datetime(
        episode_dates["episode_end_date"], errors="coerce"
    )
    joined = claims.merge(episode_dates, on="episode_id", how="left")
    outside_episode = joined[
        (joined["claim_date"] < joined["episode_start_date"])
        | (joined["claim_date"] > joined["episode_end_date"])
    ]
    assert outside_episode.empty

    bad_episodes = []
    for episode_id, group in claims.sort_values(
        ["episode_id", "claim_date", "_sequence"]
    ).groupby("episode_id"):
        if (group["_sequence"].dropna().diff().dropna() < 0).any():
            bad_episodes.append(str(episode_id))
    assert bad_episodes == []

    if "patient_age_at_claim" in claims.columns:
        age_context = claims.merge(
            patients[["patient_id", "birth_year"]],
            on="patient_id",
            how="left",
            validate="many_to_one",
        )
        expected_age = age_context["claim_date"].dt.year - pd.to_numeric(
            age_context["birth_year"]
        )
        assert pd.to_numeric(age_context["patient_age_at_claim"]).eq(expected_age).all()
    if "patient_age_at_episode" in episodes.columns:
        episode_age_context = episodes.merge(
            patients[["patient_id", "birth_year"]],
            on="patient_id",
            how="left",
            validate="many_to_one",
        )
        start_year = pd.to_datetime(
            episode_age_context["episode_start_date"],
            errors="coerce",
        ).dt.year
        expected_episode_age = start_year - pd.to_numeric(
            episode_age_context["birth_year"]
        )
        assert (
            pd.to_numeric(episode_age_context["patient_age_at_episode"])
            .eq(expected_episode_age)
            .all()
        )


def test_fraud_date_shift_recomputes_year_grain_claim_age():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    claim = {
        "claim_id": "CL1",
        "patient_id": "P1",
        "claim_date": "2024-12-31",
        "claim_month": 12,
        "claim_year": 2024,
        "patient_age_at_claim": 64,
        "service_month": "2024-12",
        "submission_month": "2025-01",
    }
    tables = {
        "patients": pd.DataFrame([{"patient_id": "P1", "birth_year": 1960}]),
    }

    engine._set_claim_date_fields(claim, pd.Timestamp("2025-01-02"), tables)

    assert claim["claim_date"] == "2025-01-02"
    assert claim["claim_month"] == 1
    assert claim["claim_year"] == 2025
    assert claim["patient_age_at_claim"] == 65
    assert claim["service_month"] == "2025-01"
    assert claim["submission_month"] == "2025-02"


def test_fraud_date_shift_fails_without_unique_patient_birth_year():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    claim = {
        "patient_id": "P1",
        "claim_date": "2024-12-31",
        "patient_age_at_claim": 64,
    }
    tables = {"patients": pd.DataFrame([{"patient_id": "P2", "birth_year": 1960}])}

    with pytest.raises(ValueError, match="exactly one matching patient birth year"):
        engine._set_claim_date_fields(claim, pd.Timestamp("2025-01-02"), tables)


def test_shifted_insert_rejects_neonatal_diagnosis_after_age_boundary():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    diagnoses = pd.DataFrame(
        [
            {
                "claim_id": "CL1",
                "diagnosis_role": "PRIMARY",
                "icd10_code": "P071",
            }
        ]
    )

    assert engine._diagnoses_age_compatible(
        {"patient_age_at_claim": 1},
        diagnoses,
    )
    assert not engine._diagnoses_age_compatible(
        {"patient_age_at_claim": 2},
        diagnoses,
    )
    assert not engine._diagnoses_age_compatible({}, diagnoses)


def test_episode_position_changes_only_after_insert_is_accepted():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    engine._episode_position_index = {
        "E1": {
            "max_claim_date": pd.Timestamp("2024-12-31"),
            "max_sequence": 1,
        }
    }
    tables = {"claims": pd.DataFrame()}

    new_date, new_sequence = engine._next_episode_claim_position(
        tables,
        [],
        "E1",
        pd.Timestamp("2024-12-31"),
        1,
    )

    assert engine._episode_position_index["E1"]["max_sequence"] == 1
    assert engine._episode_position_index["E1"]["max_claim_date"] == pd.Timestamp(
        "2024-12-31"
    )
    engine._register_episode_claim_position("E1", new_date, new_sequence)
    assert engine._episode_position_index["E1"]["max_sequence"] == 2
    assert engine._episode_position_index["E1"]["max_claim_date"] == pd.Timestamp(
        "2025-01-01"
    )


def test_fraud_injection_plan_created(synthetic_dir):
    plan = pd.read_csv(synthetic_dir / "fraud_injection_plan.csv")
    assert {
        "fraud_type",
        "requested_count",
        "eligible_count",
        "planned_count",
        "skipped_count",
        "skip_reason",
    }.issubset(plan.columns)
    assert (plan["requested_count"] >= plan["planned_count"]).all()


def test_fraud_type_with_no_candidates_warns_not_silent_skip():
    plan = pd.DataFrame(
        [
            {
                "fraud_type": "dpc_severity_upcoding",
                "requested_count": 1,
                "eligible_count": 0,
                "planned_count": 0,
                "skipped_count": 1,
                "skip_reason": "no_eligible_candidates",
            }
        ]
    )
    report = validate_fraud(
        pd.DataFrame(columns=["claim_id"]),
        pd.DataFrame(),
        pd.DataFrame({"claim_id": ["CL1"]}),
        plan=plan,
    )
    assert "WARN" in set(report["status"])
    row = report.loc[report["status"].eq("WARN")].iloc[0]
    assert row["numerator"] == 1
    assert row["denominator"] == 1
    assert row["metric_value"] == 1.0
    assert row["threshold"] == ("WARN if any requested fraud type has planned_count=0")
    normalized = _apply_evidence_hierarchy(report)
    assert normalized.loc[normalized["status"].eq("WARN"), "value"].iloc[0] == 1.0


def test_excessive_testing_audit_contains_peer_baseline(synthetic_dir):
    audit = pd.read_csv(synthetic_dir / "fraud_mutation_audit.csv")
    rows = audit[audit["fraud_type"] == "excessive_testing"]
    assert not rows.empty
    assert {
        "baseline_test_rate",
        "post_injection_test_rate",
        "peer_group_p95",
        "affected_claim_count",
    }.issubset(rows.columns)
    assert (
        pd.to_numeric(rows["post_injection_test_rate"], errors="coerce")
        >= pd.to_numeric(rows["baseline_test_rate"], errors="coerce")
    ).all()


def test_dpc_upcoding_audit_contains_old_and_new_dpc_code(synthetic_dir):
    audit = pd.read_csv(synthetic_dir / "fraud_mutation_audit.csv")
    rows = audit[audit["fraud_type"] == "dpc_severity_upcoding"]
    if rows.empty:
        return
    assert rows["old_dpc_code"].notna().all()
    assert rows["new_dpc_code"].notna().all()
    assert (
        pd.to_numeric(rows["new_points"], errors="coerce")
        > pd.to_numeric(rows["old_points"], errors="coerce")
    ).all()


def test_advanced_provider_and_phantom_evidence_written(synthetic_dir, tmp_path):
    _copy_clean(synthetic_dir, tmp_path)
    FraudInjectionEngine(
        tmp_path,
        config=FraudInjectionConfig(
            random_seed=222,
            duplicate_billing_count=0,
            duplicate_near_claim_count=0,
            upcoding_count=0,
            excessive_testing_count=0,
            drug_overprescribing_count=5,
            dpc_severity_upcoding_count=0,
            phantom_billing_count=2,
            unbundling_count=2,
            provider_collusion_count=2,
            allow_multi_fraud_claims=True,
            max_mutations_per_claim=4,
        ),
    ).generate()
    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    audit = pd.read_csv(tmp_path / "fraud_mutation_audit.csv")
    assert {
        "early_refill",
        "excess_days_supply",
        "duplicate_therapeutic_class",
    }.intersection(set(labels["fraud_subtype"]))
    assert (
        audit.loc[
            audit["fraud_type"] == "phantom_billing", "prior_patient_provider_visits"
        ]
        .notna()
        .all()
    )
    collusion = audit[audit["fraud_type"] == "provider_collusion"]
    assert not collusion.empty
    assert (
        pd.to_numeric(collusion["provider_count"], errors="coerce").between(3, 8).all()
    )
    unbundling = audit[audit["fraud_type"] == "unbundling"]
    if not unbundling.empty:
        assert unbundling["component_codes"].astype(str).str.len().gt(0).all()


def test_fraud_injection_preserves_one_primary_per_new_claim(synthetic_dir, tmp_path):
    labels, diagnoses = _run_copy_claim_fraud(
        synthetic_dir,
        tmp_path,
        duplicate_near_claim_count=2,
        phantom_billing_count=2,
        provider_collusion_count=2,
    )
    copied_claims = labels[
        labels["fraud_subtype"].isin(
            [
                "near_duplicate_claim",
                "artificial_short_episode",
                "shared_patient_cluster",
            ]
        )
    ]["claim_id"]
    _assert_one_primary(diagnoses, copied_claims)
    assert diagnoses["claim_diagnosis_id"].is_unique


def test_near_duplicate_claim_has_exactly_one_primary(synthetic_dir, tmp_path):
    labels, diagnoses = _run_copy_claim_fraud(
        synthetic_dir, tmp_path, duplicate_near_claim_count=3
    )
    claim_ids = labels[labels["fraud_subtype"] == "near_duplicate_claim"]["claim_id"]
    _assert_one_primary(diagnoses, claim_ids)


def test_near_duplicate_dpc_claim_without_procedure_rows_copies_dpc_detail(
    synthetic_dir, tmp_path
):
    _copy_clean(synthetic_dir, tmp_path)
    claims = pd.read_csv(tmp_path / "claims.csv", dtype={"claim_id": "string"})
    observation_start = str(pd.to_datetime(claims["claim_date"]).min().date())
    observation_end = str(pd.to_datetime(claims["claim_date"]).max().date())
    dpc = pd.read_csv(tmp_path / "claim_dpc.csv", dtype={"claim_id": "string"})
    if dpc.empty:
        return
    dpc_claim_id = str(dpc.iloc[0]["claim_id"])
    claims[claims["claim_id"].astype(str).eq(dpc_claim_id)].to_csv(
        tmp_path / "claims.csv", index=False
    )
    for name in ["claim_diagnoses", "claim_drugs", "claim_dpc"]:
        table = pd.read_csv(tmp_path / f"{name}.csv", dtype={"claim_id": "string"})
        table[table["claim_id"].astype(str).eq(dpc_claim_id)].to_csv(
            tmp_path / f"{name}.csv", index=False
        )
    procedures = pd.read_csv(
        tmp_path / "claim_procedures.csv", dtype={"claim_id": "string"}
    )
    procedures.head(0).to_csv(tmp_path / "claim_procedures.csv", index=False)

    FraudInjectionEngine(
        tmp_path,
        config=FraudInjectionConfig(
            random_seed=333,
            observation_start_date=observation_start,
            observation_end_date=observation_end,
            duplicate_billing_count=0,
            duplicate_near_claim_count=1,
            upcoding_count=0,
            excessive_testing_count=0,
            drug_overprescribing_count=0,
            dpc_severity_upcoding_count=0,
            phantom_billing_count=0,
            unbundling_count=0,
            provider_collusion_count=0,
        ),
    ).generate()
    labels = pd.read_csv(tmp_path / "fraud_labels.csv", dtype={"claim_id": "string"})
    near = labels[labels["fraud_subtype"] == "near_duplicate_claim"]
    assert len(near) == 1
    new_claim_id = str(near.iloc[0]["claim_id"])
    fraud_claims = pd.read_csv(
        tmp_path / "fraud_injected" / "claims.csv", dtype={"claim_id": "string"}
    )
    fraud_dpc = pd.read_csv(
        tmp_path / "fraud_injected" / "claim_dpc.csv", dtype={"claim_id": "string"}
    )
    new_claim = fraud_claims[
        fraud_claims["claim_id"].astype(str).eq(new_claim_id)
    ].iloc[0]
    copied_dpc = fraud_dpc[fraud_dpc["claim_id"].astype(str).eq(new_claim_id)]
    assert not copied_dpc.empty
    assert float(new_claim["dpc_points"]) > 0
    # A DPC claim total includes its claim-level base points plus all billable
    # child components.  The copied DPC detail must not erase the legitimate
    # base or drug components merely because procedure rows are absent.
    expected_total = sum(
        float(new_claim.get(column, 0.0) or 0.0)
        for column in ["base_points", "procedure_points", "drug_points", "dpc_points"]
    )
    assert float(new_claim["total_points"]) == pytest.approx(expected_total)


def test_near_duplicate_does_not_append_unlabeled_claim_on_failed_candidate(
    synthetic_dir, tmp_path
):
    _copy_clean(synthetic_dir, tmp_path)
    clean_claims = pd.read_csv(tmp_path / "claims.csv", dtype={"claim_id": "string"})
    for name in ["claim_procedures", "claim_drugs", "claim_dpc"]:
        table = pd.read_csv(tmp_path / f"{name}.csv", dtype={"claim_id": "string"})
        table.head(0).to_csv(tmp_path / f"{name}.csv", index=False)

    FraudInjectionEngine(
        tmp_path,
        config=FraudInjectionConfig(
            random_seed=333,
            duplicate_billing_count=0,
            duplicate_near_claim_count=1,
            upcoding_count=0,
            excessive_testing_count=0,
            drug_overprescribing_count=0,
            dpc_severity_upcoding_count=0,
            phantom_billing_count=0,
            unbundling_count=0,
            provider_collusion_count=0,
        ),
    ).generate()
    fraud_claims = pd.read_csv(
        tmp_path / "fraud_injected" / "claims.csv", dtype={"claim_id": "string"}
    )
    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    assert len(fraud_claims) == len(clean_claims)
    assert labels.empty


def test_near_duplicate_new_claim_has_positive_recomputed_total(
    synthetic_dir, tmp_path
):
    _copy_clean(synthetic_dir, tmp_path)
    FraudInjectionEngine(
        tmp_path,
        config=FraudInjectionConfig(
            random_seed=334,
            duplicate_billing_count=0,
            duplicate_near_claim_count=3,
            upcoding_count=0,
            excessive_testing_count=0,
            drug_overprescribing_count=0,
            dpc_severity_upcoding_count=0,
            phantom_billing_count=0,
            unbundling_count=0,
            provider_collusion_count=0,
        ),
    ).generate()
    clean_claims = pd.read_csv(
        tmp_path / "clean" / "claims.csv", dtype={"claim_id": "string"}
    )
    fraud_claims = pd.read_csv(
        tmp_path / "fraud_injected" / "claims.csv", dtype={"claim_id": "string"}
    )
    labels = pd.read_csv(tmp_path / "fraud_labels.csv", dtype={"claim_id": "string"})
    new_claim_ids = set(fraud_claims["claim_id"].astype(str)) - set(
        clean_claims["claim_id"].astype(str)
    )
    near_ids = set(
        labels.loc[
            labels["fraud_subtype"] == "near_duplicate_claim", "claim_id"
        ].astype(str)
    )
    assert new_claim_ids == near_ids
    inserted = fraud_claims[fraud_claims["claim_id"].astype(str).isin(new_claim_ids)]
    assert (pd.to_numeric(inserted["total_points"], errors="coerce") > 0).all()
    detail_total = (
        pd.to_numeric(inserted.get("procedure_points", 0), errors="coerce").fillna(0)
        + pd.to_numeric(inserted.get("drug_points", 0), errors="coerce").fillna(0)
        + pd.to_numeric(inserted.get("dpc_points", 0), errors="coerce").fillna(0)
    )
    assert (detail_total > 0).all()


def test_near_duplicate_claim_preserves_episode_sequence_monotonicity(
    synthetic_dir, tmp_path
):
    _copy_clean(synthetic_dir, tmp_path)
    FraudInjectionEngine(
        tmp_path,
        config=FraudInjectionConfig(
            random_seed=335,
            duplicate_billing_count=0,
            duplicate_near_claim_count=3,
            upcoding_count=0,
            excessive_testing_count=0,
            drug_overprescribing_count=0,
            dpc_severity_upcoding_count=0,
            phantom_billing_count=0,
            unbundling_count=0,
            provider_collusion_count=0,
        ),
    ).generate()
    _assert_claim_temporal_integrity(tmp_path)


def test_duplicate_billing_preserves_nonmutable_procedure_rows():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    engine.config = FraudInjectionConfig(
        random_seed=336, duplicate_billing_count=1, max_mutations_per_claim=1
    )
    engine.rng = np.random.default_rng(336)
    engine._planned_counts = {"duplicate_billing": 1}
    engine._audit_rows = []
    engine._claim_mutation_counts = {"CL1": 1}
    procedures = pd.DataFrame(
        [
            {
                "claim_procedure_id": "CPR000000000001",
                "claim_id": "CL1",
                "patient_id": "P1",
                "provider_id": "H1",
                "procedure_code": "A",
                "procedure_name_ja": "A",
                "procedure_name_en": "A",
                "procedure_category": "consultation",
                "points_per_unit": 10.0,
                "quantity": 1,
                "total_points": 10.0,
            },
            {
                "claim_procedure_id": "CPR000000000002",
                "claim_id": "CL2",
                "patient_id": "P2",
                "provider_id": "H2",
                "procedure_code": "B",
                "procedure_name_ja": "B",
                "procedure_name_en": "B",
                "procedure_category": "laboratory",
                "points_per_unit": 20.0,
                "quantity": 1,
                "total_points": 20.0,
            },
        ]
    )
    tables = {
        "claims": pd.DataFrame({"claim_id": ["CL1", "CL2"]}),
        "claim_procedures": procedures.copy(),
        "claim_diagnoses": pd.DataFrame(),
        "claim_drugs": pd.DataFrame(),
        "claim_dpc": pd.DataFrame(),
    }
    engine._initialize_id_allocators(tables)
    engine._initialize_child_claim_index(tables)
    labels: list[dict[str, object]] = []

    engine._inject_duplicate_billing(tables, labels)

    result = tables["claim_procedures"]
    assert set(procedures["claim_procedure_id"]) <= set(result["claim_procedure_id"])
    assert (result["claim_id"].astype(str) == "CL1").any()
    assert len(labels) == 1
    assert labels[0]["claim_id"] == "CL2"


def test_inserted_drug_only_claim_is_auditable_with_positive_drug_detail():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    clean_tables = {
        "claims": pd.DataFrame(
            [{"claim_id": "CL1", "claim_type": "followup", "total_points": 10.0}]
        ),
    }
    fraud_tables = {
        "claims": pd.DataFrame(
            [
                {"claim_id": "CL1", "claim_type": "followup", "total_points": 10.0},
                {"claim_id": "CL2", "claim_type": "followup", "total_points": 25.0},
            ]
        ),
        "claim_diagnoses": pd.DataFrame(
            [
                {
                    "claim_diagnosis_id": "CDX1",
                    "claim_id": "CL1",
                    "diagnosis_role": "PRIMARY",
                },
                {
                    "claim_diagnosis_id": "CDX2",
                    "claim_id": "CL2",
                    "diagnosis_role": "PRIMARY",
                },
            ]
        ),
        "claim_procedures": pd.DataFrame(columns=["claim_id", "total_points"]),
        "claim_drugs": pd.DataFrame(
            [{"claim_drug_id": "CDR1", "claim_id": "CL2", "total_points": 25.0}]
        ),
        "claim_dpc": pd.DataFrame(columns=["claim_id", "total_dpc_points"]),
    }
    labels = pd.DataFrame([{"claim_id": "CL2"}])

    engine._validate_inserted_claim_auditability(fraud_tables, labels, clean_tables)


def test_provider_collusion_uses_only_claims_with_billable_children():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    engine.config = FraudInjectionConfig(
        random_seed=337, provider_collusion_count=1, allow_multi_fraud_claims=True
    )
    engine.rng = np.random.default_rng(337)
    engine._planned_counts = {"provider_collusion": 1}
    engine._audit_rows = []
    engine._claim_mutation_counts = {}
    tables = {
        "patients": pd.DataFrame(
            [
                {"patient_id": "P1", "birth_year": 1990},
                {"patient_id": "P2", "birth_year": 1990},
            ]
        ),
        "providers": pd.DataFrame(
            [
                {"provider_id": "H1", "prefecture": "Tokyo"},
                {"provider_id": "H2", "prefecture": "Tokyo"},
                {"provider_id": "H3", "prefecture": "Tokyo"},
            ]
        ),
        "episodes": pd.DataFrame(
            [
                {
                    "episode_id": "E1",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "episode_start_date": "2026-01-01",
                    "episode_end_date": "2026-01-01",
                    "patient_age_at_episode": 36,
                },
                {
                    "episode_id": "E2",
                    "patient_id": "P2",
                    "provider_id": "H2",
                    "episode_start_date": "2026-01-02",
                    "episode_end_date": "2026-01-02",
                    "patient_age_at_episode": 36,
                },
            ]
        ),
        "claims": pd.DataFrame(
            [
                {
                    "claim_id": "CL1",
                    "episode_id": "E1",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "claim_date": "2026-01-01",
                    "patient_age_at_claim": 36,
                    "claim_type": "followup",
                    "claim_sequence_in_episode": 1,
                    "total_points": 10.0,
                },
                {
                    "claim_id": "CL2",
                    "episode_id": "E2",
                    "patient_id": "P2",
                    "provider_id": "H2",
                    "claim_date": "2026-01-02",
                    "patient_age_at_claim": 36,
                    "claim_type": "followup",
                    "claim_sequence_in_episode": 1,
                    "total_points": 25.0,
                },
            ]
        ),
        "claim_diagnoses": pd.DataFrame(
            [
                {
                    "claim_diagnosis_id": "CDX1",
                    "claim_id": "CL1",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "diagnosis_role": "PRIMARY",
                    "icd10_code": "I10",
                },
                {
                    "claim_diagnosis_id": "CDX2",
                    "claim_id": "CL2",
                    "patient_id": "P2",
                    "provider_id": "H2",
                    "diagnosis_role": "PRIMARY",
                    "icd10_code": "I10",
                },
            ]
        ),
        "claim_procedures": pd.DataFrame(
            columns=[
                "claim_procedure_id",
                "claim_id",
                "patient_id",
                "provider_id",
                "total_points",
            ]
        ),
        "claim_drugs": pd.DataFrame(
            [
                {
                    "claim_drug_id": "CDR1",
                    "claim_id": "CL2",
                    "patient_id": "P2",
                    "provider_id": "H2",
                    "prescription_date": "2026-01-02",
                    "total_points": 25.0,
                }
            ]
        ),
        "claim_dpc": pd.DataFrame(
            columns=[
                "claim_dpc_id",
                "claim_id",
                "patient_id",
                "provider_id",
                "total_dpc_points",
            ]
        ),
    }
    engine._initialize_id_allocators(tables)
    engine._initialize_child_claim_index(tables)
    engine._initialize_episode_position_index(tables)
    labels: list[dict[str, object]] = []
    provider_labels: list[dict[str, object]] = []

    engine._inject_provider_collusion(tables, labels, provider_labels)

    new_claim_id = labels[0]["claim_id"]
    copied_drugs = tables["claim_drugs"][
        tables["claim_drugs"]["claim_id"].astype(str).eq(str(new_claim_id))
    ]
    assert not copied_drugs.empty
    assert pd.to_numeric(copied_drugs["total_points"], errors="coerce").sum() > 0


def test_phantom_billing_prefers_clinically_broad_procedure_template():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    engine.config = FraudInjectionConfig(
        random_seed=338, phantom_billing_count=1, allow_multi_fraud_claims=True
    )
    engine.rng = np.random.default_rng(338)
    engine._planned_counts = {"phantom_billing": 1}
    engine._audit_rows = []
    engine._claim_mutation_counts = {}
    tables = {
        "providers": pd.DataFrame(
            [
                {"provider_id": "H1", "provider_risk_score": 0.1},
                {"provider_id": "H2", "provider_risk_score": 0.9},
            ]
        ),
        "episodes": pd.DataFrame(
            [
                {
                    "episode_id": "E1",
                    "patient_id": "P1",
                        "provider_id": "H1",
                        "episode_start_date": "2026-01-01",
                        "episode_end_date": "2026-01-01",
                        "episode_type": "outpatient_followup",
                        "care_setting": "outpatient",
                    }
            ]
        ),
        "claims": pd.DataFrame(
            [
                {
                    "claim_id": "CL1",
                    "episode_id": "E1",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "claim_date": "2026-01-01",
                    "claim_type": "followup",
                    "care_setting": "outpatient",
                    "claim_sequence_in_episode": 1,
                    "total_points": 100.0,
                }
            ]
        ),
        "claim_diagnoses": pd.DataFrame(
            [
                {
                    "claim_diagnosis_id": "CDX1",
                    "claim_id": "CL1",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "diagnosis_role": "PRIMARY",
                    "icd10_code": "I10",
                }
            ]
        ),
        "claim_procedures": pd.DataFrame(
            [
                {
                    "claim_procedure_id": "CPR1",
                    "claim_id": "CL1",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "procedure_category": "inpatient_base",
                    "procedure_code": "A",
                    "service_date": "2026-01-01",
                    "points_per_unit": 500.0,
                    "quantity": 1,
                    "total_points": 500.0,
                },
                {
                    "claim_procedure_id": "CPR2",
                    "claim_id": "CL1",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "procedure_category": "consultation",
                    "procedure_code": "B",
                    "service_date": "2026-01-01",
                    "points_per_unit": 10.0,
                    "quantity": 1,
                    "total_points": 10.0,
                },
            ]
        ),
        "claim_drugs": pd.DataFrame(
            columns=[
                "claim_drug_id",
                "claim_id",
                "patient_id",
                "provider_id",
                "total_points",
            ]
        ),
        "claim_dpc": pd.DataFrame(
            columns=[
                "claim_dpc_id",
                "claim_id",
                "patient_id",
                "provider_id",
                "total_dpc_points",
            ]
        ),
    }
    engine._initialize_id_allocators(tables)
    engine._initialize_child_claim_index(tables)
    engine._initialize_episode_position_index(tables)
    labels: list[dict[str, object]] = []

    engine._inject_phantom_billing(tables, labels)

    new_claim_id = labels[0]["claim_id"]
    new_proc = tables["claim_procedures"][
        tables["claim_procedures"]["claim_id"].astype(str).eq(str(new_claim_id))
    ]
    assert new_proc["procedure_category"].astype(str).tolist() == ["consultation"]


def test_every_new_claim_created_by_fraud_has_fraud_label(synthetic_dir, tmp_path):
    _copy_clean(synthetic_dir, tmp_path)
    config = FraudInjectionConfig(
        random_seed=445,
        duplicate_billing_count=0,
        duplicate_near_claim_count=2,
        upcoding_count=0,
        excessive_testing_count=0,
        drug_overprescribing_count=4,
        dpc_severity_upcoding_count=0,
        phantom_billing_count=2,
        unbundling_count=0,
        provider_collusion_count=2,
        allow_multi_fraud_claims=True,
        max_mutations_per_claim=5,
    )
    FraudInjectionEngine(tmp_path, config=config).generate()
    clean_claims = pd.read_csv(
        tmp_path / "clean" / "claims.csv", dtype={"claim_id": "string"}
    )
    fraud_claims = pd.read_csv(
        tmp_path / "fraud_injected" / "claims.csv", dtype={"claim_id": "string"}
    )
    labels = pd.read_csv(tmp_path / "fraud_labels.csv", dtype={"claim_id": "string"})
    new_claim_ids = set(fraud_claims["claim_id"].astype(str)) - set(
        clean_claims["claim_id"].astype(str)
    )
    assert new_claim_ids
    assert new_claim_ids <= set(labels["claim_id"].astype(str))
    _assert_claim_temporal_integrity(tmp_path)


def test_phantom_claim_has_exactly_one_primary(synthetic_dir, tmp_path):
    labels, diagnoses = _run_copy_claim_fraud(
        synthetic_dir, tmp_path, phantom_billing_count=3
    )
    phantom = labels[labels["fraud_type"] == "phantom_billing"]
    _assert_one_primary(diagnoses, phantom["claim_id"])
    merged = diagnoses.merge(
        phantom[["claim_id", "provider_id"]],
        on="claim_id",
        suffixes=("_diagnosis", "_label"),
    )
    assert (
        merged["provider_id_diagnosis"].astype(str)
        == merged["provider_id_label"].astype(str)
    ).all()


def test_provider_collusion_claim_has_exactly_one_primary(synthetic_dir, tmp_path):
    labels, diagnoses = _run_copy_claim_fraud(
        synthetic_dir, tmp_path, provider_collusion_count=3
    )
    collusion = labels[labels["fraud_type"] == "provider_collusion"]
    _assert_one_primary(diagnoses, collusion["claim_id"])
    merged = diagnoses.merge(
        collusion[["claim_id", "provider_id"]],
        on="claim_id",
        suffixes=("_diagnosis", "_label"),
    )
    assert (
        merged["provider_id_diagnosis"].astype(str)
        == merged["provider_id_label"].astype(str)
    ).all()


def test_all_fraud_injected_claims_have_exactly_one_primary_property(
    synthetic_dir, tmp_path
):
    labels, diagnoses = _run_copy_claim_fraud(
        synthetic_dir,
        tmp_path,
        duplicate_billing_count=2,
        duplicate_near_claim_count=2,
        upcoding_count=2,
        excessive_testing_count=2,
        drug_overprescribing_count=4,
        dpc_severity_upcoding_count=2,
        phantom_billing_count=2,
        provider_collusion_count=2,
    )
    _assert_one_primary(diagnoses, labels["claim_id"].unique())


def test_copied_diagnoses_repair_duplicate_primary_and_id_collisions():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    table = pd.DataFrame(
        [
            {
                "claim_diagnosis_id": "CDX000000000010",
                "claim_id": "CL1",
                "patient_id": "P1",
                "provider_id": "H1",
                "diagnosis_code": "D1",
                "icd10_code": "I10",
                "diagnosis_role": "PRIMARY",
            },
            {
                "claim_diagnosis_id": "CDX000000000011",
                "claim_id": "CL1",
                "patient_id": "P1",
                "provider_id": "H1",
                "diagnosis_code": "D2",
                "icd10_code": "E11",
                "diagnosis_role": "PRIMARY",
            },
        ]
    )
    tables = {
        "claims": pd.DataFrame(
            [
                {
                    "claim_id": "CL1",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "primary_diagnosis_code": "I10",
                    "claim_date": "2026-01-01",
                }
            ]
        ),
        "claim_diagnoses": table,
    }
    copied = engine._copy_child_rows(
        tables,
        "claim_diagnoses",
        "CL1",
        "CL2",
        "claim_diagnosis_id",
        "CDX",
        provider_id="H2",
    )
    assert copied == 2
    new_rows = tables["claim_diagnoses"][tables["claim_diagnoses"]["claim_id"] == "CL2"]
    assert new_rows["claim_diagnosis_id"].is_unique
    assert not set(new_rows["claim_diagnosis_id"]).intersection(
        set(table["claim_diagnosis_id"])
    )
    assert (new_rows["diagnosis_role"] == "PRIMARY").sum() == 1
    assert (new_rows["provider_id"] == "H2").all()


def test_copy_diagnoses_creates_fallback_primary_when_source_has_no_diagnosis():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    columns = [
        "claim_diagnosis_id",
        "claim_id",
        "patient_id",
        "provider_id",
        "diagnosis_code",
        "icd10_code",
        "diagnosis_role",
        "onset_date",
    ]
    tables = {
        "claims": pd.DataFrame(
            [
                {
                    "claim_id": "CL1",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "primary_diagnosis_code": "I10",
                    "claim_date": "2026-01-01",
                }
            ]
        ),
        "claim_diagnoses": pd.DataFrame(columns=columns),
    }
    copied = engine._copy_child_rows(
        tables,
        "claim_diagnoses",
        "CL1",
        "CL2",
        "claim_diagnosis_id",
        "CDX",
        patient_id="P2",
        provider_id="H2",
    )
    assert copied == 1
    row = tables["claim_diagnoses"].iloc[0]
    assert row["diagnosis_role"] == "PRIMARY"
    assert row["patient_id"] == "P2"
    assert row["provider_id"] == "H2"


def test_dpc_transition_selection_requires_icd_compatible_mdc_and_same_flags():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    master = pd.DataFrame(
        [
            {
                "mdc_code": "05",
                "classification_code": "050050",
                "dpc_code": "050050B",
                "surgery_flag": "0",
                "procedure_1_flag": "1",
                "procedure_2_flag": "0",
                "defined_comorbidity_flag": "1",
                "hospital_days_period_1": 10,
                "hospital_days_period_2": 20,
                "points_period_1": 250,
                "points_period_2": 200,
                "points_period_3": 150,
            },
            {
                "mdc_code": "05",
                "classification_code": "050050",
                "dpc_code": "050050C",
                "surgery_flag": "1",
                "procedure_1_flag": "0",
                "procedure_2_flag": "0",
                "defined_comorbidity_flag": "1",
                "hospital_days_period_1": 10,
                "hospital_days_period_2": 20,
                "points_period_1": 500,
                "points_period_2": 400,
                "points_period_3": 300,
            },
        ]
    )
    row = SimpleNamespace(
        mdc_code="05",
        classification_code="050050",
        dpc_code="050050A",
        total_dpc_points=1000,
        length_of_stay=5,
        surgery_flag="0",
        procedure_1_flag="1",
        procedure_2_flag="0",
        comorbidity_flag=0,
    )
    selected = engine._select_dpc_transition(master, row, "I10")
    assert selected is not None
    assert selected["dpc_code"] == "050050B"
    assert engine._select_dpc_transition(master, row, "K35") is None


def test_dpc_upcoding_preserves_leading_zero_codes_without_dtype_warnings():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    engine.config = FraudInjectionConfig(
        random_seed=777,
        duplicate_billing_count=0,
        duplicate_near_claim_count=0,
        upcoding_count=0,
        excessive_testing_count=0,
        drug_overprescribing_count=0,
        dpc_severity_upcoding_count=1,
        phantom_billing_count=0,
        unbundling_count=0,
        provider_collusion_count=0,
        allow_multi_fraud_claims=True,
    )
    engine.rng = np.random.default_rng(777)
    engine._planned_counts = {"dpc_severity_upcoding": 1}
    engine._audit_rows = []
    engine._claim_mutation_counts = {}
    engine._dpc_points_master_cache = pd.DataFrame(
        [
            {
                "mdc_code": "01",
                "classification_code": "0020",
                "dpc_code": "01002099",
                "surgery_flag": "0",
                "procedure_1_flag": "0",
                "procedure_2_flag": "0",
                "defined_comorbidity_flag": "1",
                "hospital_days_period_1": 10,
                "hospital_days_period_2": 20,
                "hospital_days_period_3": 30,
                "points_period_1": 200,
                "points_period_2": 150,
                "points_period_3": 100,
            }
        ]
    )
    tables = {
        "claim_dpc": pd.DataFrame(
            [
                {
                    "claim_dpc_id": "DPC000000000001",
                    "claim_id": "CL1",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "mdc_code": 1,
                    "classification_code": 20,
                    "dpc_code": "01001001",
                    "dpc_code_family": 10010,
                    "surgery_flag": 0,
                    "procedure_1_flag": 0,
                    "procedure_2_flag": 0,
                    "comorbidity_flag": 0,
                    "length_of_stay": 3,
                    "coefficient": 1.0,
                    "total_dpc_points": 300.0,
                }
            ]
        ),
        "claim_diagnoses": pd.DataFrame(),
    }
    labels: list[dict[str, object]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        engine._inject_dpc_severity_upcoding(tables, labels)

    claim_dpc = tables["claim_dpc"]
    assert len(labels) == 1
    assert claim_dpc["classification_code"].astype(str).str.fullmatch(r"\d{4}").all()
    assert claim_dpc["dpc_code_family"].astype(str).str.fullmatch(r"\d{6}").all()
