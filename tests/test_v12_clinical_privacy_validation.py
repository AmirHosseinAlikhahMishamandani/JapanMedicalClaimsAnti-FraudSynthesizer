import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd
import pytest

from japan_claims_anti_fraud.generators.drug_assignment_generator import (
    DrugAssignmentConfig,
    DrugAssignmentGenerator,
)
from japan_claims_anti_fraud.generators.procedure_assignment_generator import (
    ProcedureAssignmentConfig,
    ProcedureAssignmentGenerator,
)
from japan_claims_anti_fraud.generators.provider_generator import (
    ProviderGenerator,
    ProviderGeneratorConfig,
)
from japan_claims_anti_fraud.validation.clinical_plausibility import (
    validate_clinical_plausibility,
)
from japan_claims_anti_fraud.validation.privacy_validation import (
    privacy_report,
    provider_linkage_diagnostics,
)
from japan_claims_anti_fraud.validation.readiness import _manuscript_privacy_violations
from japan_claims_anti_fraud.validation.reference_fidelity_runner import (
    _apply_fidelity_thresholds,
    _longitudinal_fidelity_rows,
    _metric_row,
)
from japan_claims_anti_fraud.validation.validation_report import (
    _apply_evidence_hierarchy,
    _resolve_provider_linkage_evidence,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _csv_rows(path: Path) -> int:
    with path.open("rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def _write_provider_linkage_bundle(directory: Path) -> pd.DataFrame:
    directory.mkdir(parents=True, exist_ok=True)
    providers = pd.DataFrame(
        {
            "provider_id": ["H1", "C1"],
            "provider_type": ["hospital", "clinic"],
            "prefecture": ["東京都", "大阪府"],
            "city": ["文京区", "大阪市"],
            "bed_count": [101, 0],
        }
    )
    specialties = pd.DataFrame(
        {
            "provider_id": ["H1", "C1"],
            "specialty": ["internal_medicine", "general_medicine"],
            "specialty_rank": [1, 1],
        }
    )
    source = pd.DataFrame({"source_id": ["R1", "R2", "R3"]})
    providers_path = directory / "providers.csv"
    specialties_path = directory / "provider_specialties.csv"
    source_path = directory / "source.csv"
    providers.to_csv(providers_path, index=False)
    specialties.to_csv(specialties_path, index=False)
    source.to_csv(source_path, index=False)
    source_hash = _sha256(source_path)
    evidence = pd.DataFrame(
        [
            {
                "metric": metric,
                "value": 0,
                "numerator": 0,
                "denominator": len(providers),
                "status": "PASS",
                "metric_role": "privacy_hard_gate",
                "reference_scope": "full_public_source",
                "source_reference_sha256": source_hash,
                "source_reference_rows": len(source),
            }
            for metric in [
                "provider_source_exact_match_count",
                "provider_source_exact_match_rate",
            ]
        ]
    )
    diagnostics_path = directory / "provider_linkage_diagnostics.csv"
    evidence.to_csv(diagnostics_path, index=False)
    manifest = {
        "schema_version": "1.0",
        "artifact": "provider_linkage_diagnostics",
        "reference_scope": "full_public_source",
        "source_reference": {
            "file": source_path.name,
            "sha256": source_hash,
            "rows": _csv_rows(source_path),
        },
        "synthetic_providers": {
            "file": providers_path.name,
            "sha256": _sha256(providers_path),
            "rows": _csv_rows(providers_path),
        },
        "provider_specialties": {
            "file": specialties_path.name,
            "sha256": _sha256(specialties_path),
            "rows": _csv_rows(specialties_path),
        },
        "diagnostics": {
            "file": diagnostics_path.name,
            "sha256": _sha256(diagnostics_path),
            "rows": _csv_rows(diagnostics_path),
        },
    }
    (directory / "provider_linkage_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return evidence


def _clinical_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    claims = pd.DataFrame(
        {
            "claim_id": ["CL1", "CL2", "CL3", "CL4"],
            "episode_id": ["E1", "E1", "E2", "E2"],
            "patient_id": ["P1", "P1", "P2", "P2"],
            "provider_id": ["H1", "H1", "H1", "H1"],
            "claim_date": ["2024-04-01", "2024-04-20", "2024-04-01", "2024-04-20"],
            "care_setting": ["outpatient"] * 4,
            "claim_type": ["consultation", "followup", "consultation", "followup"],
            "selected_specialty": ["internal_medicine"] * 4,
            "claim_sequence_in_episode": [1, 2, 1, 2],
            "total_points": [0.0] * 4,
            "total_cost_yen": [0] * 4,
        }
    )
    diagnoses = pd.DataFrame(
        {
            "claim_id": claims["claim_id"],
            "diagnosis_code": ["D1"] * 4,
            "icd10_code": ["E110"] * 4,
            "diagnosis_role": ["PRIMARY"] * 4,
            "is_chronic": [1] * 4,
        }
    )
    patients = pd.DataFrame(
        {
            "patient_id": ["P1", "P2"],
            "age": [72, 38],
            "sex": ["F", "M"],
            "comorbidity_count": [4, 0],
            "comorbidity_score": [0.67, 0.0],
        }
    )
    episodes = pd.DataFrame(
        {
            "episode_id": ["E1", "E2"],
            "episode_type": ["chronic", "chronic"],
            "selected_specialty": ["internal_medicine", "internal_medicine"],
            "duration_days": [30, 30],
            "expected_claim_count": [2, 2],
        }
    )
    paths = [
        tmp_path / name
        for name in ["claims.csv", "diagnoses.csv", "patients.csv", "episodes.csv"]
    ]
    for frame, path in zip([claims, diagnoses, patients, episodes], paths):
        frame.to_csv(path, index=False)
    return tuple(paths)


@pytest.mark.requires_reference_data
def test_procedure_history_context_is_deterministic_and_manifest_is_explicit(tmp_path):
    claims, diagnoses, patients, episodes = _clinical_inputs(tmp_path)
    config = ProcedureAssignmentConfig(
        random_seed=81,
        chronic_management_probability=1.0,
        followup_test_probability=1.0,
        consultation_test_probability=1.0,
        longitudinal_continuity_probability=1.0,
        procedure_switch_probability=1.0,
        escalation_probability=1.0,
        elective_discontinuation_probability=0.0,
    )
    generator = ProcedureAssignmentGenerator(
        claims,
        diagnoses,
        PROJECT_ROOT / "data" / "medical_action_master.csv",
        config=config,
        patients_csv=patients,
        episodes_csv=episodes,
    )
    first_claims, first = generator.generate()
    second_claims, second = generator.generate()
    pd.testing.assert_frame_equal(first_claims, second_claims)
    pd.testing.assert_frame_equal(first, second)
    assert {
        "prior_patient_claim_count",
        "prior_same_diagnosis_count",
        "longitudinal_decision",
        "clinical_context_score",
        "legitimate_hard_negative_flag",
    }.issubset(first.columns)
    assert first["prior_patient_claim_count"].max() >= 1
    assert first["clinical_context_score"].nunique() > 1
    diagnostic_counts = (
        first.loc[first["procedure_family"].eq("diagnostic_test")]
        .groupby("claim_id")
        .size()
    )
    assert diagnostic_counts.max() <= 1

    partial_patients = tmp_path / "partial_patients.csv"
    pd.read_csv(patients).head(1).to_csv(partial_patients, index=False)
    missing_context = ProcedureAssignmentGenerator(
        claims,
        diagnoses,
        PROJECT_ROOT / "data" / "medical_action_master.csv",
        config=config,
        patients_csv=partial_patients,
        episodes_csv=episodes,
    ).generate()[1]
    p2_context = missing_context.loc[
        missing_context["patient_id"].astype(str).eq("P2"), "clinical_context_score"
    ]
    assert p2_context.notna().all()
    assert p2_context.max() < 1.0

    manifest = tmp_path / "procedure_assumptions.json"
    generator.generate_to_csv(
        tmp_path / "procedure_claims.csv", tmp_path / "procedures.csv", manifest
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["generator"] == "procedure_assignment"
    assert payload["assumptions"]
    assert {row["source_type"] for row in payload["assumptions"]} == {
        "simulation_assumption"
    }


@pytest.mark.requires_reference_data
def test_drug_history_records_continuity_and_manifest(tmp_path):
    claims, diagnoses, patients, episodes = _clinical_inputs(tmp_path)
    config = DrugAssignmentConfig(
        random_seed=82,
        chronic_followup_probability=1.0,
        chronic_continuity_probability=1.0,
        discontinuation_probability=0.0,
        therapeutic_switch_probability=0.0,
    )
    generator = DrugAssignmentGenerator(
        claims,
        diagnoses,
        PROJECT_ROOT / "data" / "drug_master.csv",
        config=config,
        patients_csv=patients,
        episodes_csv=episodes,
    )
    _, drugs = generator.generate()
    assert {
        "prior_same_therapeutic_class_count",
        "medication_continuity_state",
        "clinical_context_score",
        "legitimate_hard_negative_flag",
    }.issubset(drugs.columns)
    assert "continued" in set(drugs["medication_continuity_state"])
    p1 = drugs[drugs["patient_id"].astype(str).eq("P1")].sort_values(
        "prescription_date"
    )
    assert p1["drug_code"].nunique() == 1

    manifest = tmp_path / "drug_assumptions.json"
    generator.generate_to_csv(
        tmp_path / "drug_claims.csv", tmp_path / "drugs.csv", manifest
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["generator"] == "drug_assignment"
    assert any(
        row["assumption_id"] == "DRUG_CONTINUITY" for row in payload["assumptions"]
    )

    switching = DrugAssignmentGenerator(
        claims,
        diagnoses,
        PROJECT_ROOT / "data" / "drug_master.csv",
        config=DrugAssignmentConfig(
            random_seed=82,
            chronic_followup_probability=1.0,
            chronic_continuity_probability=1.0,
            therapeutic_switch_probability=1.0,
            discontinuation_probability=0.0,
        ),
        patients_csv=patients,
        episodes_csv=episodes,
    ).generate()[1]
    switched_p1 = switching[switching["patient_id"].astype(str).eq("P1")]
    assert "switched" in set(switched_p1["medication_continuity_state"])
    assert switched_p1["drug_code"].nunique() > 1


@pytest.mark.requires_reference_data
def test_drug_discontinuation_clears_prior_medication_state(tmp_path):
    claims, diagnoses, patients, episodes = _clinical_inputs(tmp_path)
    claims_frame = pd.read_csv(claims)
    third = claims_frame.loc[claims_frame["claim_id"].eq("CL2")].copy()
    third["claim_id"] = "CL5"
    third["claim_date"] = "2024-05-10"
    third["claim_sequence_in_episode"] = 3
    claims_frame = pd.concat([claims_frame, third], ignore_index=True)
    claims_frame.to_csv(claims, index=False)
    diagnoses_frame = pd.read_csv(diagnoses)
    third_diagnosis = diagnoses_frame.loc[diagnoses_frame["claim_id"].eq("CL2")].copy()
    third_diagnosis["claim_id"] = "CL5"
    pd.concat([diagnoses_frame, third_diagnosis], ignore_index=True).to_csv(
        diagnoses, index=False
    )

    drugs = DrugAssignmentGenerator(
        claims,
        diagnoses,
        PROJECT_ROOT / "data" / "drug_master.csv",
        config=DrugAssignmentConfig(
            random_seed=93,
            chronic_followup_probability=1.0,
            chronic_continuity_probability=1.0,
            therapeutic_switch_probability=0.0,
            discontinuation_probability=1.0,
            patient_heterogeneity_strength=0.0,
        ),
        patients_csv=patients,
        episodes_csv=episodes,
    ).generate()[1]
    p1 = drugs.loc[drugs["patient_id"].astype(str).eq("P1")].sort_values(
        "prescription_date"
    )
    assert p1["claim_id"].tolist() == ["CL1", "CL5"]
    assert p1["medication_continuity_state"].tolist() == ["initiated", "initiated"]


def test_provider_archetypes_have_no_exact_source_signature(tmp_path):
    source = pd.DataFrame(
        {
            "Provider_ID": [f"R{i}" for i in range(1, 7)],
            "Provider_Name": [
                "病院A",
                "病院B",
                "病院C",
                "診療所D",
                "診療所E",
                "診療所F",
            ],
            "Provider_Type": ["hospital"] * 3 + ["clinic"] * 3,
            "Provider_Prefecture": ["東京都"] * 3 + ["大阪府"] * 3,
            "Provider_City": ["千代田区", "港区", "新宿区", "大阪市", "堺市", "豊中市"],
            "Specialties": [
                "内科|外科|循環器内科",
                "内科|整形外科|救急科",
                "内科|消化器内科|外科",
                "内科",
                "内科|皮膚科",
                "内科|小児科",
            ],
            "Total_Beds": [120, 150, 180, 0, 0, 0],
            "Open_Days_Count": [7, 7, 7, 6, 6, 6],
        }
    )
    cities = pd.DataFrame(
        {
            "prefecture": ["東京都"] * 4 + ["大阪府"] * 4,
            "city": [
                "千代田区",
                "港区",
                "新宿区",
                "文京区",
                "大阪市",
                "堺市",
                "豊中市",
                "吹田市",
            ],
        }
    )
    source_path, cities_path = (
        tmp_path / "providers_source.csv",
        tmp_path / "cities.csv",
    )
    source.to_csv(source_path, index=False)
    cities.to_csv(cities_path, index=False)
    generator = ProviderGenerator(
        source_path,
        cities_path,
        config=ProviderGeneratorConfig(random_seed=91, minimum_archetype_pool_size=2),
    )
    providers, specialties = generator.generate_to_csv(
        tmp_path / "providers.csv", tmp_path / "provider_specialties.csv"
    )
    assert set(providers["provider_generation_method"]) == {
        "aggregate_archetype_resample"
    }
    assert "provider_archetype_id" in providers.columns
    expected_strata = (
        pd.Series(
            list(
                zip(
                    source["Provider_Type"],
                    source["Provider_Prefecture"],
                    ["100-199"] * 3 + ["0"] * 3,
                )
            )
        )
        .value_counts()
        .sort_index()
    )
    actual_strata = (
        pd.Series(
            list(
                zip(
                    providers["provider_type"],
                    providers["prefecture"],
                    providers["bed_count_band"],
                )
            )
        )
        .value_counts()
        .sort_index()
    )
    pd.testing.assert_series_equal(actual_strata, expected_strata)
    diagnostics = provider_linkage_diagnostics(
        providers, source, provider_specialties=specialties
    )
    exact = diagnostics.loc[
        diagnostics["metric"].eq("provider_source_exact_match_count")
    ].iloc[0]
    assert int(exact["value"]) == 0
    assert exact["status"] == "PASS"
    assert (tmp_path / "provider_linkage_diagnostics.csv").exists()
    adversarial_signatures = {
        ("clinic", "大阪府", "大阪市", 0, 1),
        ("clinic", "大阪府", "大阪市", 0, 2),
    }
    city, bed_count, specialty_set = generator._avoid_exact_source_signature(
        "clinic",
        "大阪府",
        "大阪市",
        0,
        ["general_medicine"],
        "0",
        adversarial_signatures,
        city_candidates=["大阪市"],
    )
    assert (
        "clinic",
        "大阪府",
        city,
        bed_count,
        len(specialty_set),
    ) not in adversarial_signatures
    assert "合成地域" in city


def _high_bed_named_clinic_source() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.DataFrame(
        {
            "Provider_ID": ["CLINIC_ANCHOR", "HOSPITAL_MATCH"],
            "Provider_Name": ["札幌心臓血管クリニック", "札幌南病院"],
            "Provider_Type": [1, 1],
            "Provider_Prefecture": ["北海道", "北海道"],
            "Provider_City": ["札幌市", "札幌市"],
            "Specialties": ["内科|循環器内科|呼吸器内科"] * 2,
            "Total_Beds": [107, 100],
            "Open_Days_Count": [7, 7],
        }
    )
    cities = pd.DataFrame({"prefecture": ["北海道"], "city": ["札幌市"]})
    return source, cities


def _forced_high_bed_clinic_generator(tmp_path) -> ProviderGenerator:
    source, cities = _high_bed_named_clinic_source()
    source_path = tmp_path / "providers_source.csv"
    cities_path = tmp_path / "cities.csv"
    source.to_csv(source_path, index=False)
    cities.to_csv(cities_path, index=False)
    generator = ProviderGenerator(
        source_path,
        cities_path,
        config=ProviderGeneratorConfig(
            random_seed=202608,
            minimum_archetype_pool_size=1,
            max_providers=1,
        ),
    )
    generator._jitter_bed_count = lambda values, band, donor_value: 100
    generator._sample_city = lambda prefecture, donor_city, *, candidates=None: "札幌市"
    generator._sample_specialty_summary = lambda summary, provider_type, bed_count: [
        "respiratory_medicine",
        "cardiology",
        "internal_medicine",
    ]
    return generator


def test_provider_type_is_finalized_before_source_signature_avoidance(tmp_path):
    generator = _forced_high_bed_clinic_generator(tmp_path)
    providers, specialties = generator.generate()
    first = providers.iloc[0]
    assert first["provider_type"] == "hospital"
    assert int(first["bed_count"]) == 101
    diagnostics = provider_linkage_diagnostics(
        providers,
        generator.full_hospital_master,
        provider_specialties=specialties,
    )
    exact = diagnostics.loc[
        diagnostics["metric"].eq("provider_source_exact_match_count")
    ].iloc[0]
    assert int(exact["value"]) == 0


def test_release_safe_provider_generation_fails_closed_on_exact_source_match(tmp_path):
    generator = _forced_high_bed_clinic_generator(tmp_path)
    generator._avoid_exact_source_signature = (
        lambda provider_type, prefecture, city, bed_count, specialties, bed_band, source_signatures, city_candidates=None: (
            city,
            bed_count,
            specialties,
        )
    )
    with pytest.raises(ValueError, match="exact public-source signature"):
        generator.generate()


def test_max_provider_sample_does_not_narrow_linkage_reference(tmp_path):
    source = pd.DataFrame(
        {
            "Provider_ID": [f"R{i}" for i in range(1, 7)],
            "Provider_Name": [f"病院{i}" for i in range(1, 7)],
            "Provider_Type": ["hospital"] * 6,
            "Provider_Prefecture": ["東京都"] * 6,
            "Provider_City": [f"区{i}" for i in range(1, 7)],
            "Specialties": ["内科"] * 6,
            "Total_Beds": [100 + i for i in range(1, 7)],
        }
    )
    cities = pd.DataFrame(
        {"prefecture": ["東京都"] * 6, "city": [f"区{i}" for i in range(1, 7)]}
    )
    source_path, cities_path = (
        tmp_path / "providers_source.csv",
        tmp_path / "cities.csv",
    )
    source.to_csv(source_path, index=False)
    cities.to_csv(cities_path, index=False)
    generator = ProviderGenerator(
        source_path,
        cities_path,
        config=ProviderGeneratorConfig(random_seed=92, max_providers=2),
    )
    assert len(generator.full_hospital_master) == 6
    assert len(generator.hospital_master) == 2

    sampled_ids = set(generator.hospital_master["Provider_ID"].astype(str))
    excluded = generator.full_hospital_master.loc[
        ~generator.full_hospital_master["Provider_ID"].astype(str).isin(sampled_ids)
    ].iloc[0]
    providers = pd.DataFrame(
        {
            "provider_id": ["H_TEST"],
            "provider_type": ["hospital"],
            "prefecture": [excluded["Provider_Prefecture"]],
            "city": [excluded["Provider_City"]],
            "bed_count": [int(excluded["Total_Beds"])],
        }
    )
    specialties = pd.DataFrame(
        {
            "provider_id": ["H_TEST"],
            "specialty": ["internal_medicine"],
            "specialty_rank": [1],
        }
    )
    generator.generate = lambda: (providers, specialties)
    generator.generate_to_csv(
        tmp_path / "providers.csv", tmp_path / "provider_specialties.csv"
    )
    diagnostics = pd.read_csv(tmp_path / "provider_linkage_diagnostics.csv")
    exact = diagnostics.loc[
        diagnostics["metric"].eq("provider_source_exact_match_count")
    ].iloc[0]
    assert int(exact["value"]) == 1
    assert exact["status"] == "FAIL"
    assert set(diagnostics["reference_scope"]) == {"full_public_source"}
    assert set(diagnostics["source_reference_rows"].astype(int)) == {6}
    assert set(diagnostics["source_reference_sha256"]) == {_sha256(source_path)}


def test_provider_linkage_is_required_and_propagates_to_injected_validation(tmp_path):
    patients = pd.DataFrame(
        {
            "age": [41, 42, 43, 44, 45],
            "sex": ["F"] * 5,
            "prefecture": ["東京都"] * 5,
            "city": ["新宿区"] * 5,
        }
    )
    providers = pd.DataFrame(
        {
            "provider_id": ["H1"],
            "provider_type": ["hospital"],
            "prefecture": ["東京都"],
            "city": ["文京区"],
            "bed_count": [101],
        }
    )
    missing = privacy_report(patients, providers=providers)
    linkage_gate = missing.loc[
        missing["metric"].eq("provider_source_linkage_not_assessed")
    ].iloc[0]
    assert linkage_gate["status"] == "FAIL"
    assert linkage_gate["metric_role"] == "privacy_hard_gate"
    assert linkage_gate["threshold"] == "assessment_required"

    evidence = _write_provider_linkage_bundle(tmp_path)
    injected = tmp_path / "fraud_injected"
    injected.mkdir()
    for name in ["providers.csv", "provider_specialties.csv"]:
        shutil.copy2(tmp_path / name, injected / name)
    resolved = _resolve_provider_linkage_evidence(injected, {})
    pd.testing.assert_frame_equal(resolved, evidence)
    arbitrary_child = tmp_path / "clean_copy_without_sidecars"
    arbitrary_child.mkdir()
    for name in ["providers.csv", "provider_specialties.csv"]:
        shutil.copy2(tmp_path / name, arbitrary_child / name)
    assert _resolve_provider_linkage_evidence(arbitrary_child, {}) is None
    no_qi = privacy_report(
        pd.DataFrame({"patient_id": ["P1", "P2"]}),
        providers=pd.read_csv(injected / "providers.csv"),
        provider_linkage=evidence,
    )
    assert "provider_source_exact_match_count" in set(no_qi["metric"])
    no_qi_k = no_qi.loc[no_qi["metric"].eq("k_anonymity_min")].iloc[0]
    assert int(no_qi_k["value"]) == 2
    assert int(no_qi_k["denominator"]) == 1


def test_privacy_warning_rows_publish_their_configured_thresholds():
    patients = pd.DataFrame(
        {
            "age": [20, 30, 40, 50, 60, 70],
            "age_band": ["20", "30", "40", "50", "60", "70"],
            "sex": ["F", "M", "F", "M", "F", "M"],
            "prefecture": ["東京都"] * 6,
            "city": [f"city-{index}" for index in range(6)],
        }
    )
    providers = pd.DataFrame(
        {
            "provider_id": ["H1", "H2"],
            "provider_type": ["hospital", "clinic"],
            "prefecture": ["東京都", "東京都"],
            "bed_band": ["100-199", "0"],
            "is_dpc_hospital": [True, False],
            "city": ["city-1", "city-2"],
            "bed_count": [120, 0],
        }
    )
    claims = pd.DataFrame(
        {
            "claim_month": ["2024-01", "2024-02"],
            "care_setting": ["inpatient", "outpatient"],
            "claim_type": ["dpc", "followup"],
            "prefecture": ["東京都", "東京都"],
            "total_points": [1000, 2000],
        }
    )

    report = privacy_report(patients, providers=providers, claims=claims)
    thresholds = report.set_index("metric")["threshold"].fillna("").astype(str)

    assert thresholds["quasi_identifier_uniqueness"] == "warn>0.05"
    assert thresholds["detailed_small_cell_count"] == "warn>0 cells;cell_size<5"
    assert thresholds["city_suppression_small_cell_count"] == (
        "warn>0 cells;cell_size<5"
    )
    assert thresholds["provider_small_cell_risk"] == "warn>0 cells;cell_size<5"
    assert thresholds["claim_detailed_rare_combination_risk"] == (
        "warn>0 singleton cells;cell_size=1"
    )
    warning_rows = report.loc[report["status"].eq("WARN")]
    assert warning_rows["threshold"].fillna("").astype(str).ne("").all()
    ungated_metrics = {
        "k_anonymity_p05",
        "k_anonymity_median",
        "attribute_disclosure_proxy",
        "suppression_recommendations",
        "age_generalization_uniqueness",
        "age_generalization_unique_ratio",
        "nearest_neighbor_uniqueness_proxy",
    }
    ungated = report.loc[report["metric"].isin(ungated_metrics)]
    assert set(ungated["metric"]) == ungated_metrics
    assert set(ungated["status"]) == {"INFO"}
    assert ungated["threshold"].fillna("").astype(str).str.strip().eq("").all()


@pytest.mark.parametrize("threshold", [None, "   ", "nan"])
def test_evidence_hierarchy_rejects_warning_without_configured_threshold(threshold):
    frame = pd.DataFrame(
        [
            {
                "family": "billing",
                "check": "warning without a declared rule",
                "status": "WARN",
                "rows_failed": 1,
                "numerator": 1,
                "denominator": 10,
                "metric_value": 0.1,
                "threshold": threshold,
            }
        ]
    )

    with pytest.raises(ValueError, match="must declare their configured thresholds"):
        _apply_evidence_hierarchy(frame)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("numerator", ""),
        ("numerator", -1),
        ("denominator", 0),
        ("metric_value", float("inf")),
    ],
)
def test_evidence_hierarchy_rejects_warning_without_finite_quantitative_semantics(
    field,
    value,
):
    row = {
        "family": "billing",
        "check": "warning with invalid quantitative semantics",
        "status": "WARN",
        "rows_failed": 1,
        "numerator": 1,
        "denominator": 10,
        "metric_value": 0.1,
        "threshold": "warn>0",
    }
    row[field] = value

    with pytest.raises(ValueError, match="finite numerator"):
        _apply_evidence_hierarchy(pd.DataFrame([row]))


def test_provider_linkage_normalization_is_schema_safe():
    missing_schema = provider_linkage_diagnostics(
        pd.DataFrame({"provider_id": ["H1"]}),
        pd.DataFrame({"Provider_ID": ["R1"]}),
    )
    assert missing_schema.iloc[0]["metric"] == "provider_source_linkage_not_assessed"
    assert missing_schema.iloc[0]["status"] == "FAIL"

    synthetic = pd.DataFrame(
        {
            "provider_id": ["H1"],
            "provider_type": ["hospital"],
            "prefecture": ["東京都"],
            "city": ["合成市"],
            "bed_count": [101],
            "specialty_count": [2],
        }
    )
    normalized_reference = pd.DataFrame(
        {
            "provider_type": ["hospital"],
            "prefecture": ["東京都"],
            "city": ["実在市"],
            "bed_count": [101],
            "specialty_count": [2],
        }
    )
    assessed = provider_linkage_diagnostics(synthetic, normalized_reference)
    assert "provider_source_exact_match_count" in set(assessed["metric"])


def test_provider_linkage_rejects_truncated_stale_and_mismatched_evidence(tmp_path):
    valid = tmp_path / "valid"
    expected = _write_provider_linkage_bundle(valid)
    pd.testing.assert_frame_equal(
        _resolve_provider_linkage_evidence(valid, {}), expected
    )

    truncated = tmp_path / "truncated"
    shutil.copytree(valid, truncated)
    expected.head(1).to_csv(truncated / "provider_linkage_diagnostics.csv", index=False)
    assert _resolve_provider_linkage_evidence(truncated, {}) is None

    stale_manifest = tmp_path / "stale_manifest"
    shutil.copytree(valid, stale_manifest)
    manifest_path = stale_manifest / "provider_linkage_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["diagnostics"]["rows"] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert _resolve_provider_linkage_evidence(stale_manifest, {}) is None

    stale_source = tmp_path / "stale_source"
    shutil.copytree(valid, stale_source)
    pd.DataFrame({"source_id": ["R1"]}).to_csv(stale_source / "source.csv", index=False)
    assert _resolve_provider_linkage_evidence(stale_source, {}) is None

    injected = valid / "fraud_injected"
    injected.mkdir()
    for name in ["providers.csv", "provider_specialties.csv"]:
        shutil.copy2(valid / name, injected / name)
    changed = pd.read_csv(injected / "providers.csv")
    changed.loc[0, "city"] = "改変市"
    changed.to_csv(injected / "providers.csv", index=False)
    assert _resolve_provider_linkage_evidence(injected, {}) is None


def test_manuscript_privacy_gate_requires_zero_provider_source_linkage():
    privacy = pd.DataFrame(
        [
            {"metric": "k_anonymity_min", "value": 5},
            {"metric": "small_cell_count", "value": 0},
            {"metric": "provider_reidentification_risk", "value": 0},
            {"metric": "provider_source_exact_match_count", "value": 1},
            {"metric": "provider_source_exact_match_rate", "value": 0.01},
            {"metric": "rare_combination_count", "value": 0},
            {"metric": "claim_rare_combination_risk", "value": 0},
        ]
    )
    violations = _manuscript_privacy_violations(privacy)
    assert "provider_source_exact_match_count:1" in violations
    assert "provider_source_exact_match_rate:0.01" in violations


def test_clinical_validation_is_strict_and_quantitative_by_default():
    patients = pd.DataFrame({"patient_id": ["P1"], "age": [40], "sex": ["M"]})
    claims = pd.DataFrame(
        {
            "claim_id": ["CL1"],
            "patient_id": ["P1"],
            "patient_age_at_claim": [40],
        }
    )
    diagnoses = pd.DataFrame(
        {
            "claim_id": ["CL1"],
            "patient_id": ["P1"],
            "provider_id": ["H1"],
            "diagnosis_role": ["PRIMARY"],
            "diagnosis_code": ["D1"],
            "icd10_code": ["O800"],
        }
    )
    empty_procedures = pd.DataFrame(
        columns=["claim_id", "procedure_category", "provider_specialty"]
    )
    empty_drugs = pd.DataFrame(columns=["claim_id", "drug_class"])
    empty_dpc = pd.DataFrame(columns=["claim_id", "mdc_code"])
    report = validate_clinical_plausibility(
        patients,
        claims,
        diagnoses,
        empty_procedures,
        empty_drugs,
        empty_dpc,
    )
    row = report.loc[report["check"].eq("sex-diagnosis compatibility")].iloc[0]
    assert row["status"] == "FAIL"
    assert int(row["denominator"]) == 1
    assert int(row["numerator"]) == 0
    assert row["evidence_class"] == "internal_clinical_rule_consistency"
    assert row["threshold"] == 1.0
    assert bool(row["directly_targeted"]) is False


def test_fidelity_hierarchy_and_longitudinal_metrics_are_explicit():
    direct = _metric_row(
        "patient_age_distribution",
        "js_divergence",
        0.01,
        numerator=1000,
        denominator=1000,
    )
    report = _apply_fidelity_thresholds(pd.DataFrame([direct]), patient_count=2000)
    row = report.iloc[0]
    assert row["evidence_class"] == "directly_calibrated_external"
    assert bool(row["directly_targeted"]) is True
    assert row["status"] == "PASS"
    assert row["threshold"]
    assert row["interpretation"]

    procedures = pd.DataFrame(
        {
            "patient_id": ["P1", "P1"],
            "claim_id": ["C1", "C2"],
            "procedure_family": ["evaluation", "evaluation"],
            "longitudinal_decision": ["initiated", "continued"],
            "legitimate_hard_negative_flag": [0, 1],
        }
    )
    drugs = pd.DataFrame(
        {
            "patient_id": ["P1", "P1"],
            "claim_id": ["C1", "C2"],
            "therapeutic_class": ["cardiometabolic", "cardiometabolic"],
            "medication_continuity_state": ["initiated", "continued"],
            "legitimate_hard_negative_flag": [0, 1],
        }
    )
    rows = _longitudinal_fidelity_rows(
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        procedures,
        drugs,
        pd.DataFrame(),
    )
    dimensions = {row["dimension"] for row in rows}
    assert {
        "procedure_longitudinal_continuity",
        "medication_longitudinal_continuity",
        "procedure_legitimate_hard_negatives",
        "medication_legitimate_hard_negatives",
    }.issubset(dimensions)
    assert {row["evidence_class"] for row in rows} == {"synthetic_only_diagnostic"}
    procedure_continuity = next(
        row for row in rows if row["dimension"] == "procedure_longitudinal_continuity"
    )
    medication_continuity = next(
        row for row in rows if row["dimension"] == "medication_longitudinal_continuity"
    )
    assert procedure_continuity["numerator"] == procedure_continuity["denominator"] == 1
    assert (
        medication_continuity["numerator"] == medication_continuity["denominator"] == 1
    )
