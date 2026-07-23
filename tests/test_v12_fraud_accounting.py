import json
from types import SimpleNamespace

import pandas as pd
import pytest

from japan_claims_anti_fraud.config import FraudConfig
from japan_claims_anti_fraud.fraud.mutation_audit import (
    validate_counterfactual_delta_audit,
    validate_mutation_audit,
)
from japan_claims_anti_fraud.generators.fraud_injection_engine import (
    FraudInjectionConfig,
    FraudInjectionEngine,
)
from japan_claims_anti_fraud.pipeline import _fraud_injection_config_from_v2
from japan_claims_anti_fraud.validation.fraud_validation import validate_fraud


REQUIRED_TABLES = [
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


def _write_minimal_clean_run(destination):
    destination.mkdir(parents=True, exist_ok=True)
    claim_rows = []
    episode_rows = []
    diagnosis_rows = []
    procedure_rows = []
    patient_rows = []
    claim_dates = ["2026-01-01", "2026-04-01", "2026-07-01", "2026-12-01"]
    for index, claim_date in enumerate(claim_dates, start=1):
        patient_id = f"P{index}"
        episode_id = f"E{index}"
        claim_id = f"CL{index:010d}"
        patient_rows.append({"patient_id": patient_id, "birth_year": 1990})
        episode_rows.append(
            {
                "episode_id": episode_id,
                "patient_id": patient_id,
                "provider_id": "H1",
                "episode_start_date": claim_date,
                "episode_end_date": claim_date,
                "patient_age_at_episode": 36,
                "episode_type": "outpatient_followup",
                "care_setting": "outpatient",
                "is_chronic": 0,
                "is_surgical": 0,
                "is_emergency": 0,
                "expected_claim_count": 1,
            }
        )
        claim_rows.append(
            {
                "claim_id": claim_id,
                "episode_id": episode_id,
                "patient_id": patient_id,
                "provider_id": "H1",
                "claim_date": claim_date,
                "patient_age_at_claim": 36,
                "claim_type": "followup",
                "care_setting": "outpatient",
                "claim_sequence_in_episode": 1,
                "primary_diagnosis_code": "I10",
                "selected_specialty": "internal_medicine",
                "base_points": 10.0,
                "procedure_points": 20.0,
                "drug_points": 0.0,
                "dpc_points": 0.0,
                "total_points": 30.0,
                "total_cost_yen": 300,
                "total_yen": 300,
            }
        )
        diagnosis_rows.append(
            {
                "claim_diagnosis_id": f"CDX{index:012d}",
                "claim_id": claim_id,
                "patient_id": patient_id,
                "provider_id": "H1",
                "diagnosis_code": "I10",
                "icd10_code": "I10",
                "diagnosis_role": "PRIMARY",
                "onset_date": claim_date,
            }
        )
        procedure_rows.append(
            {
                "claim_procedure_id": f"CPR{index:012d}",
                "claim_id": claim_id,
                "patient_id": patient_id,
                "provider_id": "H1",
                "procedure_code": f"PROC{index}",
                "procedure_name_ja": "検査",
                "procedure_name_en": "Laboratory test",
                "procedure_category": "laboratory",
                "procedure_family": "diagnostic_test",
                "points_per_unit": 20.0,
                "quantity": 1,
                "total_points": 20.0,
                "service_date": claim_date,
                "care_setting": "outpatient",
                "is_test": 1,
                "is_surgery": 0,
            }
        )
    tables = {
        "patients.csv": pd.DataFrame(patient_rows),
        "providers.csv": pd.DataFrame(
            [{"provider_id": "H1", "prefecture": "Tokyo", "provider_risk_score": 0.5}]
        ),
        "provider_specialties.csv": pd.DataFrame(
            [{"provider_id": "H1", "specialty": "internal_medicine"}]
        ),
        "episodes.csv": pd.DataFrame(episode_rows),
        "claims.csv": pd.DataFrame(claim_rows),
        "claim_diagnoses.csv": pd.DataFrame(diagnosis_rows),
        "claim_procedures.csv": pd.DataFrame(procedure_rows),
        "claim_drugs.csv": pd.DataFrame(
            columns=[
                "claim_drug_id", "claim_id", "patient_id", "provider_id", "drug_code",
                "drug_class", "days_supply", "quantity", "points_per_unit", "total_points",
                "prescription_date",
            ]
        ),
        "claim_dpc.csv": pd.DataFrame(
            columns=[
                "claim_dpc_id", "claim_id", "patient_id", "provider_id", "dpc_code",
                "classification_code", "dpc_code_family", "mdc_code", "total_dpc_points",
            ]
        ),
    }
    assert sorted(tables) == sorted(REQUIRED_TABLES)
    for name, table in tables.items():
        table.to_csv(destination / name, index=False)


def _only_mechanism(**overrides):
    values = {
        "duplicate_billing_count": 0,
        "duplicate_near_claim_count": 0,
        "upcoding_count": 0,
        "excessive_testing_count": 0,
        "drug_overprescribing_count": 0,
        "dpc_severity_upcoding_count": 0,
        "phantom_billing_count": 0,
        "unbundling_count": 0,
        "provider_collusion_count": 0,
    }
    values.update(overrides)
    return FraudInjectionConfig(random_seed=1212, **values)


def _load_relational_tables(directory):
    return {
        name: pd.read_csv(directory / f"{name}.csv")
        for name in ["claims", "claim_procedures", "claim_drugs", "claim_dpc"]
    }


@pytest.fixture(scope="module")
def v12_near_run(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("v12_near_accounting")
    _write_minimal_clean_run(run_dir)
    FraudInjectionEngine(
        run_dir,
        config=_only_mechanism(duplicate_near_claim_count=2),
    ).generate()
    return run_dir


@pytest.fixture(scope="module")
def v12_excessive_run(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("v12_excessive_accounting")
    _write_minimal_clean_run(run_dir)
    FraudInjectionEngine(
        run_dir,
        config=_only_mechanism(excessive_testing_count=1),
    ).generate()
    return run_dir


@pytest.mark.parametrize(
    (
        "mechanism_counts",
        "expected_mechanism",
        "expected_subtype",
        "expected_skip_reason",
    ),
    [
        (
            {"duplicate_billing_count": 3},
            "duplicate_billing",
            "adjacent_month_duplicate",
            "adjacent_month_service_date_outside_clean_observation_window",
        ),
        (
            {"duplicate_near_claim_count": 2},
            "duplicate_near_claim",
            "near_duplicate_claim",
            "shifted_claim_date_outside_clean_observation_window",
        ),
        (
            {"drug_overprescribing_count": 3},
            "drug_overprescribing",
            "early_refill",
            "early_refill_date_outside_clean_observation_window",
        ),
        (
            {"provider_collusion_count": 1},
            "provider_collusion",
            "shared_patient_cluster",
            "shifted_claim_date_outside_clean_observation_window",
        ),
    ],
)
def test_shifted_fraud_events_stay_within_clean_observation_window(
    tmp_path,
    monkeypatch,
    mechanism_counts,
    expected_mechanism,
    expected_subtype,
    expected_skip_reason,
):
    _write_minimal_clean_run(tmp_path)
    providers = pd.DataFrame(
        [
            {
                "provider_id": provider_id,
                "prefecture": "Tokyo",
                "provider_risk_score": risk,
            }
            for provider_id, risk in [("H1", 0.5), ("H2", 0.4), ("H3", 0.3)]
        ]
    )
    providers.to_csv(tmp_path / "providers.csv", index=False)
    pd.DataFrame(
        [
            {"provider_id": provider_id, "specialty": "internal_medicine"}
            for provider_id in providers["provider_id"]
        ]
    ).to_csv(tmp_path / "provider_specialties.csv", index=False)
    episodes = pd.read_csv(tmp_path / "episodes.csv")
    episodes["start_date"] = episodes["episode_start_date"]
    episodes["end_date"] = episodes["episode_end_date"]
    episodes["duration_days"] = 0
    episodes.to_csv(tmp_path / "episodes.csv", index=False)

    date_priority_by_mechanism = {
        "duplicate_billing": {
            "2026-01-01": 0,
            "2026-04-01": 1,
            "2026-12-01": 2,
            "2026-07-01": 3,
        },
        "duplicate_near_claim": {
            "2026-12-01": 0,
            "2026-07-01": 1,
            "2026-04-01": 2,
            "2026-01-01": 3,
        },
        "drug_overprescribing": {
            "2026-01-01": 0,
            "2026-12-01": 1,
            "2026-07-01": 2,
            "2026-04-01": 3,
        },
    }

    def sample_with_boundary_candidate(self, frame, n):
        if frame.empty or int(n) <= 0:
            return frame.head(0)
        date_column = next(
            (
                column
                for column in ("service_date", "claim_date", "prescription_date")
                if column in frame.columns
            ),
            None,
        )
        priority = date_priority_by_mechanism.get(expected_mechanism, {})
        if date_column is not None and priority:
            ordered = frame.assign(
                _test_priority=frame[date_column].astype(str).map(priority).fillna(99)
            ).sort_values("_test_priority", kind="stable")
            return ordered.drop(columns=["_test_priority"]).head(
                min(int(n), len(ordered))
            ).copy()
        return frame.head(min(int(n), len(frame))).copy()

    monkeypatch.setattr(FraudInjectionEngine, "_sample", sample_with_boundary_candidate)

    if expected_mechanism == "provider_collusion":
        claims = pd.read_csv(tmp_path / "claims.csv")
        claims.sort_values("claim_date", ascending=False, kind="stable").to_csv(
            tmp_path / "claims.csv",
            index=False,
        )
    if expected_mechanism == "drug_overprescribing":
        claims = pd.read_csv(tmp_path / "claims.csv")
        claims["drug_points"] = 10.0
        claims["total_points"] = 40.0
        claims["total_cost_yen"] = 400
        claims["total_yen"] = 400
        claims.to_csv(tmp_path / "claims.csv", index=False)
        pd.DataFrame(
            [
                {
                    "claim_drug_id": f"CDR{index:012d}",
                    "claim_id": row.claim_id,
                    "patient_id": row.patient_id,
                    "provider_id": row.provider_id,
                    "drug_code": f"DRUG{index}",
                    "drug_name_ja": "試験薬",
                    "drug_name_en": "Test drug",
                    "drug_class": "analgesic",
                    "therapeutic_class": "pain",
                    "route": "oral",
                    "days_supply": 30,
                    "quantity": 2,
                    "points_per_unit": 5.0,
                    "total_points": 10.0,
                    "prescription_date": row.claim_date,
                }
                for index, row in enumerate(claims.itertuples(index=False), start=1)
            ]
        ).to_csv(tmp_path / "claim_drugs.csv", index=False)

    FraudInjectionEngine(
        tmp_path,
        config=_only_mechanism(**mechanism_counts),
    ).generate()

    clean_claims = pd.read_csv(tmp_path / "clean" / "claims.csv")
    start = pd.to_datetime(clean_claims["claim_date"]).min()
    end = pd.to_datetime(clean_claims["claim_date"]).max()
    date_columns = {
        "claims": ["claim_date"],
        "episodes": ["episode_start_date", "episode_end_date"],
        "claim_procedures": ["service_date"],
        "claim_drugs": ["prescription_date"],
        "claim_dpc": ["admission_date", "discharge_date"],
    }
    for table_name, columns in date_columns.items():
        table = pd.read_csv(tmp_path / "fraud_injected" / f"{table_name}.csv")
        for column in columns:
            if table.empty or column not in table.columns:
                continue
            dates = pd.to_datetime(table[column], errors="coerce")
            assert dates.notna().all()
            assert dates.between(start, end).all()

    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    assert labels["fraud_mechanism"].astype(str).eq(expected_mechanism).any()
    assert labels["fraud_subtype"].astype(str).eq(expected_subtype).any()
    candidate_audit = pd.read_csv(tmp_path / "fraud_candidate_audit.csv")
    assert candidate_audit["skip_reason"].astype(str).eq(
        expected_skip_reason
    ).any()
    if expected_mechanism == "duplicate_billing":
        duplicate_labels = labels[
            labels["fraud_mechanism"].astype(str).eq("duplicate_billing")
        ]
        assert len(duplicate_labels) == 3
        assert duplicate_labels["fraud_subtype"].value_counts().to_dict() == {
            "exact_duplicate": 1,
            "same_family_duplicate": 1,
            "adjacent_month_duplicate": 1,
        }
        adjacent = duplicate_labels[
            duplicate_labels["fraud_subtype"]
            .astype(str)
            .eq("adjacent_month_duplicate")
        ].iloc[0]
        assert int(adjacent["inserted_claim_flag"]) == 1
        assert adjacent["requested_unit_definition"] == (
            "claim_procedure_mutation_event"
        )
        assert str(adjacent["source_claim_id"]) != str(adjacent["claim_id"])
        procedures = pd.read_csv(
            tmp_path / "fraud_injected" / "claim_procedures.csv"
        )
        claims = pd.read_csv(tmp_path / "fraud_injected" / "claims.csv")
        episodes = pd.read_csv(tmp_path / "fraud_injected" / "episodes.csv")
        procedure = procedures[
            procedures["claim_procedure_id"].astype(str)
            == str(adjacent["evidence_key"])
        ].iloc[0]
        parent = claims[
            claims["claim_id"].astype(str) == str(procedure["claim_id"])
        ].iloc[0]
        assert str(parent["claim_id"]) == str(adjacent["claim_id"])
        assert float(parent["base_points"]) == 0.0
        assert float(adjacent["independently_recomputed_delta_points"]) == float(
            procedure["total_points"]
        )
        assert float(adjacent["fraud_amount_points"]) == float(
            procedure["total_points"]
        )
        assert pd.Timestamp(parent["claim_date"]) == pd.Timestamp(
            procedure["service_date"]
        )
        source_claim = claims[
            claims["claim_id"].astype(str) == str(adjacent["source_claim_id"])
        ].iloc[0]
        source_episode = episodes[
            episodes["episode_id"].astype(str) == str(source_claim["episode_id"])
        ].iloc[0]
        inserted_episode = episodes[
            episodes["episode_id"].astype(str) == str(parent["episode_id"])
        ].iloc[0]
        assert inserted_episode["episode_type"] == source_episode["episode_type"]
        assert inserted_episode["care_setting"] == source_episode["care_setting"]
        assert "adjacent_month" not in str(inserted_episode["episode_type"])
        inserted_procedures = procedures[
            procedures["claim_id"].astype(str).eq(str(parent["claim_id"]))
        ]
        assert len(inserted_procedures) == 1
        clean_procedures = pd.read_csv(
            tmp_path / "clean" / "claim_procedures.csv"
        )
        source_procedure = clean_procedures[
            clean_procedures["claim_id"].astype(str).eq(
                str(adjacent["source_claim_id"])
            )
        ].iloc[0]
        assert pd.Timestamp(procedure["service_date"]) == (
            pd.Timestamp(source_procedure["service_date"])
            + pd.DateOffset(months=1)
        )
        diagnoses = pd.read_csv(
            tmp_path / "fraud_injected" / "claim_diagnoses.csv"
        )
        inserted_diagnoses = diagnoses[
            diagnoses["claim_id"].astype(str).eq(str(parent["claim_id"]))
        ]
        assert not inserted_diagnoses.empty
        assert int(
            inserted_diagnoses["diagnosis_role"]
            .astype(str)
            .str.upper()
            .eq("PRIMARY")
            .sum()
        ) == 1
        episode = episodes[
            episodes["episode_id"].astype(str) == str(parent["episode_id"])
        ].iloc[0]
        service_date = pd.Timestamp(procedure["service_date"])
        assert pd.Timestamp(episode["episode_start_date"]) == service_date
        assert pd.Timestamp(episode["episode_end_date"]) == service_date
        assert episode["end_date"] == episode["episode_end_date"]
        assert episode["start_date"] == episode["episode_start_date"]
        assert int(episode["duration_days"]) == 0
    prevalence = json.loads(
        (tmp_path / "fraud_prevalence_reconciliation.json").read_text(
            encoding="utf-8"
        )
    )
    audit = prevalence["observation_window_audit"]
    assert audit["status"] == "PASS"
    assert all(value == 0 for value in audit["out_of_window_counts"].values())
    assert audit["final_claim_date_max"] == end.strftime("%Y-%m-%d")


@pytest.mark.parametrize(
    ("table_name", "column"),
    [
        ("claims", "claim_date"),
        ("episodes", "episode_start_date"),
        ("episodes", "episode_end_date"),
        ("episodes", "start_date"),
        ("episodes", "end_date"),
        ("claim_diagnoses", "onset_date"),
        ("claim_procedures", "service_date"),
        ("claim_drugs", "prescription_date"),
        ("claim_dpc", "admission_date"),
        ("claim_dpc", "discharge_date"),
    ],
)
def test_observation_window_validator_fails_closed_for_every_service_date(
    table_name,
    column,
):
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    engine._observation_start = pd.Timestamp("2026-01-01")
    engine._observation_end = pd.Timestamp("2026-12-01")
    tables = {table_name: pd.DataFrame([{column: "2026-12-02"}])}

    with pytest.raises(ValueError, match="outside the clean observation window"):
        engine._validate_observation_window(tables, scope="test")


def test_observation_window_counts_retain_empty_required_date_columns():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    engine._observation_start = pd.Timestamp("2026-01-01")
    engine._observation_end = pd.Timestamp("2026-12-01")
    tables = {
        "claims": pd.DataFrame(columns=["claim_date"]),
        "episodes": pd.DataFrame(
            columns=[
                "episode_start_date",
                "episode_end_date",
                "start_date",
                "end_date",
            ]
        ),
        "claim_diagnoses": pd.DataFrame(columns=["onset_date"]),
        "claim_procedures": pd.DataFrame(columns=["service_date"]),
        "claim_drugs": pd.DataFrame(columns=["prescription_date"]),
        "claim_dpc": pd.DataFrame(columns=["admission_date", "discharge_date"]),
    }

    counts = engine._observation_window_counts(tables)

    assert set(counts) == {
        f"{table_name}.{column}"
        for table_name, column, _ in engine._observation_date_specs()
    }
    assert all(value == 0 for value in counts.values())


def test_episode_alias_and_duration_consistency_fails_closed():
    tables = {
        "episodes": pd.DataFrame(
            [
                {
                    "episode_start_date": "2026-01-01",
                    "episode_end_date": "2026-01-10",
                    "start_date": "2026-01-01",
                    "end_date": "2026-01-09",
                    "duration_days": 9,
                }
            ]
        )
    }

    with pytest.raises(ValueError, match="episode date alias inconsistent"):
        FraudInjectionEngine._validate_episode_date_consistency(
            tables,
            scope="test",
        )


def test_episode_duration_consistency_fails_closed_independently_of_aliases():
    tables = {
        "episodes": pd.DataFrame(
            [
                {
                    "episode_start_date": "2026-01-01",
                    "episode_end_date": "2026-01-10",
                    "start_date": "2026-01-01",
                    "end_date": "2026-01-10",
                    "duration_days": 8,
                }
            ]
        )
    }

    with pytest.raises(ValueError, match="duration_days inconsistent"):
        FraudInjectionEngine._validate_episode_date_consistency(
            tables,
            scope="test",
        )


def test_procedure_service_date_must_fall_within_parent_episode():
    tables = {
        "claims": pd.DataFrame(
            [
                {
                    "claim_id": "CL1",
                    "episode_id": "E1",
                    "claim_date": "2026-01-10",
                }
            ]
        ),
        "episodes": pd.DataFrame(
            [
                {
                    "episode_id": "E1",
                    "episode_start_date": "2026-01-01",
                    "episode_end_date": "2026-01-10",
                }
            ]
        ),
        "claim_procedures": pd.DataFrame(
            [{"claim_id": "CL1", "service_date": "2026-01-11"}]
        ),
    }

    with pytest.raises(ValueError, match="outside their parent episode"):
        FraudInjectionEngine._validate_procedure_service_dates_within_episode(
            tables,
            scope="test",
        )


def test_procedure_service_date_must_equal_parent_claim_date():
    tables = {
        "claims": pd.DataFrame(
            [
                {
                    "claim_id": "CL1",
                    "episode_id": "E1",
                    "claim_date": "2026-01-05",
                }
            ]
        ),
        "episodes": pd.DataFrame(
            [
                {
                    "episode_id": "E1",
                    "episode_start_date": "2026-01-01",
                    "episode_end_date": "2026-01-10",
                }
            ]
        ),
        "claim_procedures": pd.DataFrame(
            [{"claim_id": "CL1", "service_date": "2026-01-06"}]
        ),
    }

    with pytest.raises(ValueError, match="different from their parent claims.claim_date"):
        FraudInjectionEngine._validate_procedure_service_dates_within_episode(
            tables,
            scope="test",
        )


def test_drug_prescription_date_must_equal_parent_claim_date():
    tables = {
        "claims": pd.DataFrame(
            [{"claim_id": "CL1", "claim_date": "2026-01-05"}]
        ),
        "claim_drugs": pd.DataFrame(
            [{"claim_id": "CL1", "prescription_date": "2026-01-06"}]
        ),
    }

    with pytest.raises(ValueError, match="different from their parent claims.claim_date"):
        FraudInjectionEngine._validate_drug_prescription_dates_match_claims(
            tables,
            scope="test",
        )


def test_temporal_row_indexes_support_constant_time_parent_extension():
    engine = FraudInjectionEngine.__new__(FraudInjectionEngine)
    tables = {
        "claims": pd.DataFrame(
            [
                {
                    "claim_id": "CL1",
                    "episode_id": "E1",
                    "claim_date": "2026-01-05",
                }
            ],
            index=[17],
        ),
        "episodes": pd.DataFrame(
            [
                {
                    "episode_id": "E1",
                    "episode_start_date": "2026-01-01",
                    "episode_end_date": "2026-01-05",
                    "end_date": "2026-01-05",
                    "duration_days": 4,
                }
            ],
            index=[23],
        ),
    }

    engine._initialize_temporal_row_indexes(tables)

    assert engine._claim_row_index == {"CL1": 17}
    assert engine._episode_row_index == {"E1": 23}
    assert engine._claim_row_by_id(tables, "CL1")["episode_id"] == "E1"
    engine._extend_episode_to_claim_date(tables, "E1", pd.Timestamp("2026-01-10"))
    episode = tables["episodes"].loc[23]
    assert episode["episode_end_date"] == "2026-01-10"
    assert episode["end_date"] == "2026-01-10"
    assert int(episode["duration_days"]) == 9


def test_phantom_billing_uses_only_pristine_clean_sources(tmp_path, monkeypatch):
    _write_minimal_clean_run(tmp_path)

    def sample_newest_claim_first(self, frame, n):
        ordered = (
            frame.sort_values("claim_id", ascending=False)
            if "claim_id" in frame.columns
            else frame
        )
        return ordered.head(min(int(n), len(ordered))).copy()

    monkeypatch.setattr(FraudInjectionEngine, "_sample", sample_newest_claim_first)
    FraudInjectionEngine(
        tmp_path,
        config=_only_mechanism(
            duplicate_near_claim_count=1,
            phantom_billing_count=1,
        ),
    ).generate()

    clean_ids = set(
        pd.read_csv(tmp_path / "clean" / "claims.csv")["claim_id"].astype(str)
    )
    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    phantom = labels[
        labels["fraud_mechanism"].astype(str).eq("phantom_billing")
    ]
    assert len(phantom) == 1
    phantom_source = str(phantom.iloc[0]["source_claim_id"])
    assert phantom_source in clean_ids
    assert phantom_source not in set(labels["claim_id"].astype(str))


def test_phantom_uses_clean_procedure_snapshot_and_synchronizes_episode_dates(
    tmp_path,
    monkeypatch,
):
    _write_minimal_clean_run(tmp_path)
    episodes = pd.read_csv(tmp_path / "episodes.csv")
    episodes["start_date"] = episodes["episode_start_date"]
    episodes["end_date"] = episodes["episode_end_date"]
    episodes["duration_days"] = 0
    source_episode = episodes["episode_id"].astype(str).eq("E2")
    episodes.loc[source_episode, "episode_start_date"] = "2026-03-25"
    episodes.loc[source_episode, "episode_end_date"] = "2026-04-10"
    episodes.loc[source_episode, "start_date"] = "2026-03-25"
    episodes.loc[source_episode, "end_date"] = "2026-04-10"
    episodes.loc[source_episode, "duration_days"] = 16
    episodes.to_csv(tmp_path / "episodes.csv", index=False)

    replacement_master = pd.DataFrame(
        [
            {
                "procedure_code": "UPGRADED_PROC",
                "procedure_name_ja": "高額検査",
                "procedure_name_en": "Upgraded laboratory test",
                "procedure_category": "laboratory",
                "procedure_family": "diagnostic_test",
                "care_setting_compatibility": "both",
                "points_per_unit": 40.0,
            }
        ]
    )
    monkeypatch.setattr(
        FraudInjectionEngine,
        "_procedure_master",
        lambda self: replacement_master,
    )
    monkeypatch.setattr(
        FraudInjectionEngine,
        "_sample",
        lambda self, frame, n: frame.head(min(int(n), len(frame))).copy(),
    )

    engine = FraudInjectionEngine(
        tmp_path,
        config=_only_mechanism(
            upcoding_count=1,
            phantom_billing_count=1,
        ),
    )
    engine.generate()

    assert isinstance(engine._clean_phantom_procedure_template, dict)
    assert not hasattr(engine, "_clean_claim_procedure_templates")

    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    assert labels["fraud_mechanism"].astype(str).eq("upcoding").any()
    phantom = labels[
        labels["fraud_mechanism"].astype(str).eq("phantom_billing")
    ].iloc[0]
    procedures = pd.read_csv(
        tmp_path / "fraud_injected" / "claim_procedures.csv"
    )
    phantom_procedure = procedures[
        procedures["claim_id"].astype(str) == str(phantom["claim_id"])
    ].iloc[0]
    assert phantom_procedure["procedure_code"] == "PROC1"
    assert phantom_procedure["procedure_code"] != "UPGRADED_PROC"

    claims = pd.read_csv(tmp_path / "fraud_injected" / "claims.csv")
    phantom_claim = claims[
        claims["claim_id"].astype(str) == str(phantom["claim_id"])
    ].iloc[0]
    fraud_episodes = pd.read_csv(tmp_path / "fraud_injected" / "episodes.csv")
    phantom_episode = fraud_episodes[
        fraud_episodes["episode_id"].astype(str)
        == str(phantom_claim["episode_id"])
    ].iloc[0]
    assert phantom_episode["episode_start_date"] == "2026-04-01"
    assert phantom_episode["episode_end_date"] == "2026-04-01"
    assert phantom_episode["start_date"] == "2026-04-01"
    assert phantom_episode["end_date"] == "2026-04-01"
    assert int(phantom_episode["duration_days"]) == 0
    source_claim = claims[
        claims["claim_id"].astype(str) == str(phantom["source_claim_id"])
    ].iloc[0]
    source_episode = fraud_episodes[
        fraud_episodes["episode_id"].astype(str)
        == str(source_claim["episode_id"])
    ].iloc[0]
    assert phantom_episode["episode_type"] == source_episode["episode_type"]
    assert phantom_episode["care_setting"] == source_episode["care_setting"]
    assert "phantom" not in str(phantom_episode["episode_type"])


def test_legacy_target_rate_maps_to_explicit_requested_event_rate():
    legacy = FraudConfig(target_fraud_rate=0.05, fraud_types=["duplicate_near_claim"])
    assert legacy.schema_version == "2.0"
    assert legacy.target_requested_mutation_event_rate == 0.05
    assert legacy.target_fraud_rate == 0.05
    converted = _fraud_injection_config_from_v2(legacy, 100)
    assert converted.duplicate_near_claim_count == 5
    assert converted.target_requested_mutation_event_rate == 0.05
    assert converted.requested_mutation_event_denominator == 100
    assert converted.allocation_basis == "clean_claim_count"

    bounded = _fraud_injection_config_from_v2(
        legacy,
        100,
        observation_start_date="2024-04-01",
        observation_end_date="2025-03-31",
    )
    assert bounded.observation_start_date == "2024-04-01"
    assert bounded.observation_end_date == "2025-03-31"

    explicit = FraudConfig(
        target_fraud_rate=0.03,
        target_requested_mutation_event_rate=0.04,
        fraud_types=["upcoding"],
    )
    assert explicit.target_fraud_rate == explicit.target_requested_mutation_event_rate == 0.04


def test_fraud_difficulty_scenarios_preserve_legacy_and_enforce_corrected_controls():
    legacy = FraudConfig()
    assert legacy.fraud_difficulty_scenario == "legacy"
    assert legacy.require_clinical_compatibility is False

    corrected = FraudConfig(fraud_difficulty_scenario="corrected_primary")
    assert corrected.require_clinical_compatibility is True
    converted = _fraud_injection_config_from_v2(corrected, 100)
    assert converted.fraud_difficulty_scenario == "corrected_primary"
    assert converted.require_clinical_compatibility is True

    harder = FraudInjectionConfig(fraud_difficulty_scenario="harder_challenge")
    assert harder.require_clinical_compatibility is True
    with pytest.raises(ValueError, match="fraud_difficulty_scenario"):
        FraudInjectionConfig(fraud_difficulty_scenario="unknown")
    with pytest.raises(ValueError, match="at least 1.0"):
        FraudConfig(upcoding_max_amount_multiplier=0.99)


def test_corrected_scenario_is_auditable_and_hard_upcoding_bound_is_applied(tmp_path):
    _write_minimal_clean_run(tmp_path)
    FraudInjectionEngine(
        tmp_path,
        config=_only_mechanism(
            duplicate_near_claim_count=2,
            fraud_difficulty_scenario="corrected_primary",
        ),
    ).generate()

    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    assert labels["fraud_difficulty_scenario"].eq("corrected_primary").all()
    assert labels["clinical_compatibility_enforced"].astype(int).eq(1).all()
    assert labels["configured_amount_multiplier_upper_bound"].astype(float).eq(1.5).all()

    counterfactual = pd.read_csv(tmp_path / "fraud_counterfactual_delta_audit.csv")
    validate_counterfactual_delta_audit(counterfactual)
    assert counterfactual["difficulty_bound_status"].eq("PASS").all()
    assert (
        counterfactual["observed_claim_total_multiplier"]
        <= counterfactual["configured_amount_multiplier_upper_bound"]
    ).all()

    mechanism = pd.read_csv(tmp_path / "fraud_mechanism_reconciliation.csv")
    row = mechanism[mechanism["fraud_mechanism"] == "duplicate_near_claim"].iloc[0]
    assert row["fraud_difficulty_scenario"] == "corrected_primary"
    assert float(row["configured_amount_multiplier_upper_bound"]) == 1.5
    assert int(row["clinical_compatibility_enforced"]) == 1
    assert row["difficulty_bound_status"] == "PASS"

    prevalence = json.loads(
        (tmp_path / "fraud_prevalence_reconciliation.json").read_text(encoding="utf-8")
    )
    assert prevalence["fraud_difficulty_scenario"] == "corrected_primary"
    assert prevalence["fraud_difficulty_controls"]["clinical_compatibility_enforced"] is True
    assert prevalence["fraud_difficulty_controls"]["near_duplicate_max_amount_multiplier"] == 1.5

    engine = object.__new__(FraudInjectionEngine)
    engine.config = FraudInjectionConfig(fraud_difficulty_scenario="harder_challenge")
    old = SimpleNamespace(
        points_per_unit=100.0,
        procedure_category="laboratory",
        procedure_family="diagnostic_test",
        care_setting="outpatient",
        procedure_code="OLD",
    )
    master = pd.DataFrame(
        [
            {
                "procedure_code": "WITHIN",
                "procedure_category": "laboratory",
                "procedure_family": "diagnostic_test",
                "care_setting_compatibility": "outpatient",
                "points_per_unit": 140.0,
            },
            {
                "procedure_code": "ABOVE",
                "procedure_category": "laboratory",
                "procedure_family": "diagnostic_test",
                "care_setting_compatibility": "outpatient",
                "points_per_unit": 160.0,
            },
        ]
    )
    replacement = engine._select_upcoding_replacement(master, old)
    assert replacement is not None
    assert replacement["procedure_code"] == "WITHIN"
    assert engine._select_upcoding_replacement(master.iloc[[1]], old) is None


def test_weighted_fraud_composition_uses_exact_largest_remainder_and_is_recorded(tmp_path):
    config = FraudConfig(
        target_requested_mutation_event_rate=0.10,
        fraud_types=["duplicate_near_claim", "excessive_testing"],
        fraud_type_weights={"duplicate_near_claim": 9.0, "excessive_testing": 1.0},
    )
    converted = _fraud_injection_config_from_v2(config, 100)
    requested = {
        "duplicate_near_claim": converted.duplicate_near_claim_count,
        "excessive_testing": converted.excessive_testing_count,
    }
    assert sum(requested.values()) == 10
    assert requested["duplicate_near_claim"] >= 4 * requested["excessive_testing"]
    assert converted.composition_allocation_basis == "fraud_type_weights_largest_remainder"
    assert converted.fraud_type_weights == {
        "duplicate_near_claim": 9.0,
        "excessive_testing": 1.0,
    }

    _write_minimal_clean_run(tmp_path)
    FraudInjectionEngine(tmp_path, config=converted).generate()
    mechanism = pd.read_csv(tmp_path / "fraud_mechanism_reconciliation.csv")
    weighted = mechanism[
        mechanism["fraud_mechanism"].isin(["duplicate_near_claim", "excessive_testing"])
    ].set_index("fraud_mechanism")
    assert weighted["requested_count"].astype(int).to_dict() == requested
    assert weighted["fraud_type_weight"].astype(float).to_dict() == {
        "duplicate_near_claim": 9.0,
        "excessive_testing": 1.0,
    }
    assert weighted["fraud_type_weight_share"].astype(float).to_dict() == {
        "duplicate_near_claim": 0.9,
        "excessive_testing": 0.1,
    }
    assert weighted["composition_allocation_basis"].eq(
        "fraud_type_weights_largest_remainder"
    ).all()

    with pytest.raises(ValueError, match="positive for enabled"):
        FraudConfig(
            fraud_types=["upcoding"],
            fraud_type_weights={"upcoding": 0.0},
        )
    with pytest.raises(ValueError, match="finite and non-negative"):
        FraudConfig(fraud_type_weights={"phantom_billing": -1.0})


def test_near_duplicate_keeps_mechanism_family_and_source_claim(v12_near_run):
    labels = pd.read_csv(v12_near_run / "fraud_labels.csv", dtype="string")
    near = labels[labels["fraud_subtype"] == "near_duplicate_claim"]
    assert len(near) == 2
    assert near["schema_version"].eq("2.0").all()
    assert near["fraud_mechanism"].eq("duplicate_near_claim").all()
    assert near["fraud_type"].eq("duplicate_near_claim").all()
    assert near["fraud_family"].eq("duplicate_billing").all()
    assert near["inserted_claim_flag"].astype(int).eq(1).all()
    assert near["source_claim_id"].str.strip().ne("").all()
    assert near["affected_entity_type"].eq("claim").all()
    assert near["requested_unit_definition"].eq("inserted_claim_mutation_event").all()


def test_counterfactual_delta_is_relational_and_corrects_label_amount(v12_near_run):
    labels = pd.read_csv(v12_near_run / "fraud_labels.csv", dtype={"mutation_id": "string"})
    counterfactual = pd.read_csv(
        v12_near_run / "fraud_counterfactual_delta_audit.csv",
        dtype={"mutation_id": "string", "claim_id": "string"},
    )
    validate_counterfactual_delta_audit(counterfactual)
    assert (counterfactual["clean_total_points"] == 0).all()
    assert (
        counterfactual["injected_total_points"].round(2)
        == counterfactual["independently_recomputed_delta_points"].round(2)
    ).all()
    merged = labels.merge(
        counterfactual[["mutation_id", "independently_recomputed_delta_points"]],
        on="mutation_id",
        suffixes=("_label", "_counterfactual"),
    )
    assert (
        pd.to_numeric(merged["fraud_amount_points"], errors="raise").round(2)
        == merged["independently_recomputed_delta_points_counterfactual"].round(2)
    ).all()

    mutation_audit = pd.read_csv(v12_near_run / "fraud_mutation_audit.csv")
    validate_mutation_audit(mutation_audit)


def test_mechanism_subtype_and_prevalence_artifacts_recompute(v12_near_run):
    mechanism = pd.read_csv(v12_near_run / "fraud_mechanism_reconciliation.csv")
    subtype = pd.read_csv(v12_near_run / "fraud_subtype_reconciliation.csv")
    row = mechanism[mechanism["fraud_mechanism"] == "duplicate_near_claim"].iloc[0]
    assert row["fraud_family"] == "duplicate_billing"
    assert int(row["requested_count"]) == 2
    assert int(row["planned_count"]) == 2
    assert int(row["attempted_mutation_count"]) == 2
    assert int(row["successful_mutation_event_count"]) == 2
    assert int(row["inserted_claim_count"]) == 2
    assert int(row["final_label_row_count"]) == 2
    assert row["reconciliation_status"] == "PASS"

    subtype_row = subtype[
        (subtype["fraud_mechanism"] == "duplicate_near_claim")
        & (subtype["fraud_subtype"] == "near_duplicate_claim")
    ].iloc[0]
    assert int(subtype_row["successful_mutation_event_count"]) == 2
    assert subtype_row["reconciliation_status"] == "PASS"

    prevalence = json.loads(
        (v12_near_run / "fraud_prevalence_reconciliation.json").read_text(encoding="utf-8")
    )
    clean_claims = pd.read_csv(v12_near_run / "clean" / "claims.csv")
    final_claims = pd.read_csv(v12_near_run / "fraud_injected" / "claims.csv")
    assert prevalence["clean_claim_count"] == len(clean_claims)
    assert prevalence["final_claim_count"] == len(final_claims) == len(clean_claims) + 2
    assert prevalence["requested_mutation_event_count"] == 2
    assert prevalence["successful_mutation_event_count"] == 2
    assert prevalence["final_unique_labeled_claim_count"] == 2
    final_prevalence = prevalence["final_unique_labeled_claim_prevalence"]
    assert final_prevalence["numerator"] == 2
    assert final_prevalence["denominator"] == len(final_claims)
    assert final_prevalence["value"] == round(2 / len(final_claims), 10)


def test_provider_multirow_labels_count_as_one_requested_event(v12_excessive_run):
    labels = pd.read_csv(v12_excessive_run / "fraud_labels.csv")
    labels = labels[labels["fraud_mechanism"] == "excessive_testing"]
    assert len(labels) >= 2
    assert labels["mutation_event_id"].nunique() == 1
    assert labels["affected_entity_type"].eq("provider").all()
    mechanism = pd.read_csv(v12_excessive_run / "fraud_mechanism_reconciliation.csv")
    row = mechanism[mechanism["fraud_mechanism"] == "excessive_testing"].iloc[0]
    assert int(row["successful_mutation_event_count"]) == 1
    assert int(row["final_label_row_count"]) == len(labels)
    assert int(row["audit_row_count"]) == len(labels)
    assert row["reconciliation_status"] == "PASS"


def test_inserted_phantom_delta_includes_base_and_billable_children(tmp_path):
    _write_minimal_clean_run(tmp_path)
    FraudInjectionEngine(
        tmp_path,
        config=_only_mechanism(phantom_billing_count=1),
    ).generate()
    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    counterfactual = pd.read_csv(tmp_path / "fraud_counterfactual_delta_audit.csv")
    row = counterfactual[counterfactual["fraud_mechanism"] == "phantom_billing"].iloc[0]
    label = labels[labels["mutation_id"] == row["mutation_id"]].iloc[0]
    assert float(row["clean_total_points"]) == 0.0
    assert float(row["injected_total_points"]) == 60.0
    assert float(row["reported_delta_points_before_reconciliation"]) == 50.0
    assert float(row["independently_recomputed_delta_points"]) == 60.0
    assert int(row["legacy_delta_corrected_flag"]) == 1
    assert float(label["fraud_amount_points"]) == 60.0


def test_validation_fails_when_counterfactual_or_plan_is_tampered(v12_near_run):
    labels = pd.read_csv(v12_near_run / "fraud_labels.csv")
    audit = pd.read_csv(v12_near_run / "fraud_mutation_audit.csv")
    claims = pd.read_csv(v12_near_run / "fraud_injected" / "claims.csv")
    plan = pd.read_csv(v12_near_run / "fraud_injection_plan.csv")
    counterfactual = pd.read_csv(v12_near_run / "fraud_counterfactual_delta_audit.csv")

    bad_counterfactual = counterfactual.copy()
    bad_counterfactual.loc[0, "independently_recomputed_delta_points"] += 1
    counter_report = validate_fraud(
        labels,
        audit,
        claims,
        plan=plan,
        counterfactual_audit=bad_counterfactual,
    )
    counter_check = counter_report[
        counter_report["check"] == "independent clean/injected relational deltas reconcile"
    ]
    assert counter_check.iloc[0]["status"] == "FAIL"

    bad_plan = plan.copy()
    near = bad_plan["fraud_mechanism"] == "duplicate_near_claim"
    bad_plan.loc[near, "successful_mutation_event_count"] += 1
    plan_report = validate_fraud(labels, audit, claims, plan=bad_plan)
    plan_check = plan_report[
        plan_report["check"] == "fraud injection plan successful mutation events reconcile"
    ]
    assert plan_check.iloc[0]["status"] == "FAIL"

    clean_tables = _load_relational_tables(v12_near_run / "clean")
    injected_tables = _load_relational_tables(v12_near_run / "fraud_injected")
    changed_claim = str(counterfactual.iloc[0]["claim_id"])
    procedure_mask = injected_tables["claim_procedures"]["claim_id"].astype(str).eq(changed_claim)
    injected_tables["claim_procedures"].loc[procedure_mask, "total_points"] += 1.0
    table_report = validate_fraud(
        labels,
        audit,
        claims,
        plan=plan,
        counterfactual_audit=counterfactual,
        clean_tables=clean_tables,
        injected_tables=injected_tables,
    )
    table_check = table_report[
        table_report["check"] == "counterfactual artifact matches supplied clean and injected relational tables"
    ]
    assert table_check.iloc[0]["status"] == "FAIL"


def test_incompatible_drug_overprescribing_cannot_reduce_claim_total():
    engine = object.__new__(FraudInjectionEngine)
    engine.config = FraudInjectionConfig(fraud_difficulty_scenario="legacy")
    master = pd.DataFrame(
        [
            {"drug_code": "LOW", "drug_class": "urology", "points_per_unit": 5.0},
            {"drug_code": "HIGH", "drug_class": "psychiatric", "points_per_unit": 15.0},
        ]
    )
    row = SimpleNamespace(drug_class="antihypertensive", points_per_unit=10.0)
    selected = engine._select_incompatible_drug(master, "I10", row)
    assert selected is not None
    assert selected["drug_code"] == "HIGH"
    assert float(selected["points_per_unit"]) > row.points_per_unit

    no_increase = master[master["points_per_unit"] <= row.points_per_unit]
    assert engine._select_incompatible_drug(no_increase, "I10", row) is None


def test_same_therapeutic_substitution_preserves_diagnosis_compatibility():
    engine = object.__new__(FraudInjectionEngine)
    engine.config = FraudInjectionConfig(fraud_difficulty_scenario="corrected_primary")
    master = pd.DataFrame(
        [
            {
                "drug_code": "INCOMPATIBLE_HIGH",
                "drug_class": "antidiabetic",
                "therapeutic_class": "cardiometabolic",
                "route": "oral",
                "points_per_unit": 20.0,
            },
            {
                "drug_code": "COMPATIBLE_HIGH",
                "drug_class": "antihypertensive",
                "therapeutic_class": "cardiometabolic",
                "route": "oral",
                "points_per_unit": 15.0,
            },
        ]
    )
    row = SimpleNamespace(
        drug_code="ORIGINAL",
        therapeutic_class="cardiometabolic",
        route="oral",
        points_per_unit=10.0,
    )

    selected = engine._select_same_therapeutic_drug(
        master,
        row,
        higher_cost=True,
        icd10="I10",
    )

    assert selected is not None
    assert selected["drug_code"] == "COMPATIBLE_HIGH"
    assert selected["drug_class"] == "antihypertensive"


def test_legacy_same_therapeutic_substitution_preserves_unfiltered_behavior():
    engine = object.__new__(FraudInjectionEngine)
    engine.config = FraudInjectionConfig(fraud_difficulty_scenario="legacy")
    master = pd.DataFrame(
        [
            {
                "drug_code": "INCOMPATIBLE_HIGH",
                "drug_class": "antidiabetic",
                "therapeutic_class": "cardiometabolic",
                "route": "oral",
                "points_per_unit": 20.0,
            },
            {
                "drug_code": "COMPATIBLE_HIGH",
                "drug_class": "antihypertensive",
                "therapeutic_class": "cardiometabolic",
                "route": "oral",
                "points_per_unit": 15.0,
            },
        ]
    )
    row = SimpleNamespace(
        drug_code="ORIGINAL",
        therapeutic_class="cardiometabolic",
        route="oral",
        points_per_unit=10.0,
    )

    selected = engine._select_same_therapeutic_drug(
        master,
        row,
        higher_cost=True,
        icd10="I10",
    )

    assert selected is not None
    assert selected["drug_code"] == "INCOMPATIBLE_HIGH"
    assert selected["drug_class"] == "antidiabetic"


def test_pristine_copy_source_filter_is_independent_of_multi_fraud_mode():
    engine = object.__new__(FraudInjectionEngine)
    engine.config = FraudInjectionConfig(allow_multi_fraud_claims=True)
    engine._clean_claim_ids = {"CL1", "CL2"}
    engine._claim_mutation_counts = {"CL1": 1}
    candidates = pd.DataFrame({"claim_id": ["CL1", "CL2", "CL3"]})

    filtered = engine._filter_pristine_copy_sources(candidates)

    assert filtered["claim_id"].tolist() == ["CL2"]


def test_copied_child_bundle_rejects_unintended_clinical_signal():
    engine = object.__new__(FraudInjectionEngine)
    engine.config = FraudInjectionConfig(fraud_difficulty_scenario="corrected_primary")
    prepared = {
        "claim_diagnoses": pd.DataFrame(
            [{"diagnosis_role": "PRIMARY", "icd10_code": "I10"}]
        ),
        "claim_procedures": pd.DataFrame(),
        "claim_drugs": pd.DataFrame([{"drug_class": "antidiabetic"}]),
        "claim_dpc": pd.DataFrame(),
    }

    assert not engine._prepared_children_clinically_compatible(prepared)

    prepared["claim_drugs"].loc[0, "drug_class"] = "antihypertensive"
    assert engine._prepared_children_clinically_compatible(prepared)


def test_near_duplicate_never_copies_a_previously_mutated_source(tmp_path, monkeypatch):
    _write_minimal_clean_run(tmp_path)

    def sample_in_source_order(self, frame, n):
        return frame.head(min(int(n), len(frame))).copy()

    monkeypatch.setattr(FraudInjectionEngine, "_sample", sample_in_source_order)
    FraudInjectionEngine(
        tmp_path,
        config=_only_mechanism(
            duplicate_billing_count=1,
            duplicate_near_claim_count=1,
            fraud_difficulty_scenario="corrected_primary",
        ),
    ).generate()

    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    duplicate_claims = set(
        labels.loc[
            labels["fraud_mechanism"].astype(str).eq("duplicate_billing"),
            "claim_id",
        ].astype(str)
    )
    near_sources = set(
        labels.loc[
            labels["fraud_mechanism"].astype(str).eq("duplicate_near_claim"),
            "source_claim_id",
        ].astype(str)
    )
    assert len(duplicate_claims) == 1
    assert len(near_sources) == 1
    assert duplicate_claims.isdisjoint(near_sources)

    counterfactual = pd.read_csv(tmp_path / "fraud_counterfactual_delta_audit.csv")
    near = counterfactual[
        counterfactual["fraud_mechanism"].astype(str).eq("duplicate_near_claim")
    ]
    assert near["difficulty_bound_status"].eq("PASS").all()
    assert (
        near["observed_claim_total_multiplier"]
        <= near["configured_amount_multiplier_upper_bound"]
    ).all()


def test_provider_collusion_never_copies_a_previously_mutated_source(
    tmp_path,
    monkeypatch,
):
    _write_minimal_clean_run(tmp_path)
    providers = pd.DataFrame(
        [
            {"provider_id": "H1", "prefecture": "Tokyo", "provider_risk_score": 0.5},
            {"provider_id": "H2", "prefecture": "Tokyo", "provider_risk_score": 0.4},
            {"provider_id": "H3", "prefecture": "Tokyo", "provider_risk_score": 0.3},
        ]
    )
    providers.to_csv(tmp_path / "providers.csv", index=False)
    pd.DataFrame(
        [
            {"provider_id": provider_id, "specialty": "internal_medicine"}
            for provider_id in providers["provider_id"]
        ]
    ).to_csv(tmp_path / "provider_specialties.csv", index=False)

    def sample_in_source_order(self, frame, n):
        return frame.head(min(int(n), len(frame))).copy()

    monkeypatch.setattr(FraudInjectionEngine, "_sample", sample_in_source_order)
    FraudInjectionEngine(
        tmp_path,
        config=_only_mechanism(
            duplicate_billing_count=1,
            provider_collusion_count=1,
            fraud_difficulty_scenario="corrected_primary",
        ),
    ).generate()

    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    prior_claims = set(
        labels.loc[
            labels["fraud_mechanism"].astype(str).eq("duplicate_billing"),
            "claim_id",
        ].astype(str)
    )
    collusion_sources = set(
        labels.loc[
            labels["fraud_mechanism"].astype(str).eq("provider_collusion"),
            "source_claim_id",
        ].astype(str)
    )

    assert len(prior_claims) == 1
    assert len(collusion_sources) == 1
    assert prior_claims.isdisjoint(collusion_sources)


def test_near_duplicate_skips_copied_diagnosis_crossing_age_boundary(
    tmp_path,
    monkeypatch,
):
    _write_minimal_clean_run(tmp_path)
    patients = pd.read_csv(tmp_path / "patients.csv")
    patients.loc[patients["patient_id"] == "P1", "birth_year"] = 2023
    patients.to_csv(tmp_path / "patients.csv", index=False)

    episodes = pd.read_csv(tmp_path / "episodes.csv")
    episode_mask = episodes["episode_id"] == "E1"
    episodes.loc[episode_mask, ["episode_start_date", "episode_end_date"]] = "2024-12-31"
    episodes.loc[episode_mask, "patient_age_at_episode"] = 1
    episodes.to_csv(tmp_path / "episodes.csv", index=False)

    claims = pd.read_csv(tmp_path / "claims.csv")
    claim_mask = claims["claim_id"] == "CL0000000001"
    claims.loc[claim_mask, "claim_date"] = "2024-12-31"
    claims.loc[claim_mask, "patient_age_at_claim"] = 1
    claims.loc[claim_mask, "primary_diagnosis_code"] = "P071"
    claims.to_csv(tmp_path / "claims.csv", index=False)

    diagnoses = pd.read_csv(tmp_path / "claim_diagnoses.csv")
    diagnosis_mask = diagnoses["claim_id"] == "CL0000000001"
    diagnoses.loc[diagnosis_mask, "diagnosis_code"] = "P071"
    diagnoses.loc[diagnosis_mask, "icd10_code"] = "P071"
    diagnoses.to_csv(tmp_path / "claim_diagnoses.csv", index=False)

    procedures = pd.read_csv(tmp_path / "claim_procedures.csv")
    procedures.loc[
        procedures["claim_id"] == "CL0000000001",
        "service_date",
    ] = "2024-12-31"
    procedures.to_csv(tmp_path / "claim_procedures.csv", index=False)

    monkeypatch.setattr(
        FraudInjectionEngine,
        "_sample",
        lambda self, frame, n: frame.head(min(int(n), len(frame))).copy(),
    )
    FraudInjectionEngine(
        tmp_path,
        config=_only_mechanism(
            duplicate_near_claim_count=1,
            duplicate_day_window=1,
        ),
    ).generate()

    candidate_audit = pd.read_csv(tmp_path / "fraud_candidate_audit.csv")
    skipped = candidate_audit[
        candidate_audit["skip_reason"] == "copied_diagnosis_age_incompatible"
    ]
    assert set(skipped["claim_id"].astype(str)) == {"CL0000000001"}
    fraud_episodes = pd.read_csv(tmp_path / "fraud_injected" / "episodes.csv")
    source_episode = fraud_episodes[fraud_episodes["episode_id"] == "E1"].iloc[0]
    assert source_episode["episode_end_date"] == "2024-12-31"


def test_duplicate_therapeutic_class_enforces_full_claim_bound(tmp_path, monkeypatch):
    _write_minimal_clean_run(tmp_path)
    claims = pd.read_csv(tmp_path / "claims.csv")
    claims["drug_points"] = 100.0
    claims["total_points"] = 130.0
    claims["total_cost_yen"] = 1300
    claims["total_yen"] = 1300
    claims.to_csv(tmp_path / "claims.csv", index=False)

    drugs = pd.DataFrame(
        [
            {
                "claim_drug_id": f"CDR{index:012d}",
                "claim_id": f"CL{index:010d}",
                "patient_id": f"P{index}",
                "provider_id": "H1",
                "drug_code": f"DRUG{index}",
                "drug_name_ja": "試験薬",
                "drug_name_en": "Test drug",
                "drug_class": "analgesic",
                "therapeutic_class": "pain",
                "route": "oral",
                "days_supply": 30,
                "quantity": 2,
                "points_per_unit": 50.0,
                "total_points": 100.0,
                "prescription_date": str(claims.iloc[index - 1]["claim_date"]),
            }
            for index in range(1, 5)
        ]
    )
    drugs.to_csv(tmp_path / "claim_drugs.csv", index=False)

    def sample_in_source_order(self, frame, n):
        return frame.head(min(int(n), len(frame))).copy()

    monkeypatch.setattr(FraudInjectionEngine, "_sample", sample_in_source_order)
    monkeypatch.setattr(FraudInjectionEngine, "_drug_master", lambda self: pd.DataFrame())
    FraudInjectionEngine(
        tmp_path,
        config=_only_mechanism(
            drug_overprescribing_count=3,
            fraud_difficulty_scenario="harder_challenge",
        ),
    ).generate()

    counterfactual = pd.read_csv(tmp_path / "fraud_counterfactual_delta_audit.csv")
    bounded = counterfactual[
        counterfactual["configured_amount_multiplier_upper_bound"].notna()
    ]
    assert bounded["difficulty_bound_status"].eq("PASS").all()
    assert (
        bounded["injected_total_points"]
        <= bounded["source_clean_total_points"]
        * bounded["configured_amount_multiplier_upper_bound"]
    ).all()

    candidate_audit = pd.read_csv(tmp_path / "fraud_candidate_audit.csv")
    assert candidate_audit["skip_reason"].astype(str).eq(
        "duplicate_therapeutic_class_exceeds_amount_multiplier_bound"
    ).any()


def test_duplicate_therapeutic_label_points_to_inserted_drug_row(tmp_path, monkeypatch):
    _write_minimal_clean_run(tmp_path)
    claims = pd.read_csv(tmp_path / "claims.csv")
    drugs = pd.DataFrame(
        [
            {
                "claim_drug_id": f"CDR{index:012d}",
                "claim_id": f"CL{index:010d}",
                "patient_id": f"P{index}",
                "provider_id": "H1",
                "drug_code": f"DRUG{index}",
                "drug_name_ja": "試験薬",
                "drug_name_en": "Test drug",
                "drug_class": "analgesic",
                "therapeutic_class": "pain",
                "route": "oral",
                "days_supply": 30,
                "quantity": 2,
                "points_per_unit": 5.0,
                "total_points": 10.0,
                "prescription_date": str(claims.iloc[index - 1]["claim_date"]),
            }
            for index in range(1, 5)
        ]
    )
    drugs.to_csv(tmp_path / "claim_drugs.csv", index=False)
    source_keys = set(drugs["claim_drug_id"].astype(str))

    monkeypatch.setattr(
        FraudInjectionEngine,
        "_sample",
        lambda self, frame, n: frame.head(min(int(n), len(frame))).copy(),
    )
    monkeypatch.setattr(FraudInjectionEngine, "_drug_master", lambda self: pd.DataFrame())
    FraudInjectionEngine(
        tmp_path,
        config=_only_mechanism(
            drug_overprescribing_count=3,
            fraud_difficulty_scenario="legacy",
        ),
    ).generate()

    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    duplicate = labels[
        labels["fraud_subtype"].eq("duplicate_therapeutic_class")
    ].iloc[0]
    evidence_key = str(duplicate["evidence_key"])
    injected_drugs = pd.read_csv(tmp_path / "fraud_injected" / "claim_drugs.csv")
    audit = pd.read_csv(tmp_path / "fraud_mutation_audit.csv")
    audit_row = audit[audit["mutation_id"].eq(duplicate["mutation_id"])].iloc[0]
    evidence_row = injected_drugs[
        injected_drugs["claim_drug_id"].astype(str).eq(evidence_key)
    ].iloc[0]

    assert evidence_key not in source_keys
    assert injected_drugs["claim_drug_id"].astype(str).eq(evidence_key).sum() == 1
    assert str(evidence_row["claim_id"]) == str(duplicate["claim_id"])
    assert str(audit_row["table_name"]) == "claim_drugs"
    assert str(audit_row["primary_key"]) == evidence_key


def test_label_evidence_validation_rejects_wrong_child_primary_key():
    engine = object.__new__(FraudInjectionEngine)
    fraud_tables = {
        "claim_drugs": pd.DataFrame(
            {
                "claim_drug_id": ["CDR000000000001"],
                "claim_id": ["CL0000000001"],
            }
        )
    }
    labels = pd.DataFrame(
        {
            "evidence_table": ["claim_drugs"],
            "evidence_key": ["CDR_DOES_NOT_EXIST"],
            "claim_id": ["CL0000000001"],
        }
    )

    with pytest.raises(ValueError, match="Fraud label evidence row is missing"):
        engine._validate_label_evidence(fraud_tables, labels)
