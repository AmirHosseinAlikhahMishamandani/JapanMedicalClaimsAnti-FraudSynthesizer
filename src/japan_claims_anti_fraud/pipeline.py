from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pandas as pd

from japan_claims_anti_fraud import __version__
from japan_claims_anti_fraud.config import FraudConfig, GenerationConfig, MLConfig, ValidationConfig
from japan_claims_anti_fraud.generators.claim_generator import ClaimGenerator, ClaimGeneratorConfig
from japan_claims_anti_fraud.generators.diagnosis_assignment_generator import (
    DiagnosisAssignmentConfig,
    DiagnosisAssignmentGenerator,
)
from japan_claims_anti_fraud.generators.dpc_claim_generator import DPCClaimGenerator
from japan_claims_anti_fraud.generators.drug_assignment_generator import DrugAssignmentConfig, DrugAssignmentGenerator
from japan_claims_anti_fraud.generators.episode_generator import EpisodeGenerator, EpisodeGeneratorConfig
from japan_claims_anti_fraud.generators.fraud_injection_engine import FraudInjectionConfig, FraudInjectionEngine
from japan_claims_anti_fraud.generators.patient_generator import PatientGenerator, PatientGeneratorConfig
from japan_claims_anti_fraud.generators.procedure_assignment_generator import (
    ProcedureAssignmentConfig,
    ProcedureAssignmentGenerator,
)
from japan_claims_anti_fraud.generators.provider_patient_graph_generator import ProviderPatientGraphGenerator, ProviderPatientGraphConfig, ProviderPatientGraphSampler
from japan_claims_anti_fraud.generators.provider_generator import ProviderGenerator, ProviderGeneratorConfig
from japan_claims_anti_fraud.generators.validation_engine import ValidationEngine
from japan_claims_anti_fraud.io_utils import write_directory_parquet_copies
from japan_claims_anti_fraud.reporting.experiment_manifest import validate_manifest
from japan_claims_anti_fraud.validation.reference_fidelity_runner import build_reference_fidelity_report
from japan_claims_anti_fraud.validation.validation_report import build_validation_report


@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path
    n_patients: int = 500_000
    n_episodes: int = 1_000_000
    start_date: str = "2024-04-01"
    end_date: str = "2025-03-31"
    created_year: int = 2024
    episode_year: int = 2024
    seed: int = 42
    inpatient_ratio: float = 0.055
    dpc_claim_ratio: float = 0.045
    drug_claim_ratio: float = 0.65
    output_dir: Path | None = None
    inject_fraud: bool = True
    write_inventory: bool = True
    fast_test_mode: bool = False
    max_providers: int | None = None
    max_actions: int | None = None
    max_drugs: int | None = None
    write_parquet: bool = True


def run_pipeline(
    config: PipelineConfig | None = None,
    *,
    n_patients: int | None = None,
    n_episodes: int | None = None,
    output_dir: str | Path | None = None,
    seed: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    inpatient_ratio: float | None = None,
    dpc_claim_ratio: float | None = None,
    drug_claim_ratio: float | None = None,
    project_root: str | Path | None = None,
    inject_fraud: bool | None = None,
    write_inventory: bool | None = None,
    fast_test_mode: bool | None = None,
    max_providers: int | None = None,
    max_actions: int | None = None,
    max_drugs: int | None = None,
    write_parquet: bool | None = None,
    fraud_config: FraudConfig | None = None,
) -> Path:
    """Run the end-to-end generator and return the output directory.

    The keyword API is intentionally test-friendly:

    ``run_pipeline(n_patients=500, n_episodes=1200, output_dir=tmp, seed=42)``

    Existing callers can still pass a ``PipelineConfig`` instance.
    """

    config = _resolve_pipeline_config(
        config,
        n_patients=n_patients,
        n_episodes=n_episodes,
        output_dir=output_dir,
        seed=seed,
        start_date=start_date,
        end_date=end_date,
        inpatient_ratio=inpatient_ratio,
        dpc_claim_ratio=dpc_claim_ratio,
        drug_claim_ratio=drug_claim_ratio,
        project_root=project_root,
        inject_fraud=inject_fraud,
        write_inventory=write_inventory,
        fast_test_mode=fast_test_mode,
        max_providers=max_providers,
        max_actions=max_actions,
        max_drugs=max_drugs,
        write_parquet=write_parquet,
    )
    data_dir = config.project_root / "data"
    synthetic_dir = Path(config.output_dir) if config.output_dir else data_dir / "synthetic"
    docs_dir = config.project_root / "docs"
    dpc_dir = data_dir / "dpc_sheets"
    patient_count_dir = data_dir / "ndb_open_data_10" / "medical_patient_count"
    procedure_dir = data_dir / "ndb_open_data_10" / "medical_procedure_billed_count"

    synthetic_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    patient_sex_age_files = [
        patient_count_dir / "Medical practice — Initial_follow-up consultation fees — number of patients by sex and age__入院.csv",
        patient_count_dir / "Medical practice — Initial_follow-up consultation fees — number of patients by sex and age__外来.csv",
    ]
    patient_prefecture_files = [
        patient_count_dir / "Medical practice — Initial_follow-up consultation fees — number of patients by prefecture__入院.csv",
        patient_count_dir / "Medical practice — Initial_follow-up consultation fees — number of patients by prefecture__外来.csv",
    ]
    monthly_procedure_files = [
        procedure_dir / "Medical procedures —Initial_follow-up consultation fees — by month__入院.csv",
        procedure_dir / "Medical procedures —Initial_follow-up consultation fees — by month__入院（加算）.csv",
        procedure_dir / "Medical procedures —Initial_follow-up consultation fees — by month__外来.csv",
        procedure_dir / "Medical procedures —Initial_follow-up consultation fees — by month__外来（加算）.csv",
    ]
    generation_config = GenerationConfig(
        n_patients=config.n_patients,
        n_episodes=config.n_episodes,
        start_date=config.start_date,
        end_date=config.end_date,
        seed=config.seed,
        inpatient_ratio=config.inpatient_ratio,
        dpc_claim_ratio=config.dpc_claim_ratio,
        drug_claim_ratio=config.drug_claim_ratio,
        output_dir=synthetic_dir,
        fast_test_mode=config.fast_test_mode,
        max_providers=config.max_providers,
        max_actions=config.max_actions,
        max_drugs=config.max_drugs,
        write_parquet=config.write_parquet,
    )
    active_fraud_config = fraud_config if fraud_config is not None else FraudConfig(enabled=config.inject_fraud, seed=_stage_seed(config.seed, 8))
    if not config.inject_fraud:
        active_fraud_config = FraudConfig(enabled=False, seed=active_fraud_config.seed)
    performance_report = _new_performance_report(config)

    print("1/10 patients.csv")
    stage_started = time.perf_counter()
    PatientGenerator(
        city_population_csv=data_dir / "japan_city_population_2020_ja.csv",
        ndb_sex_age_csvs=patient_sex_age_files,
        ndb_prefecture_csvs=patient_prefecture_files,
        config=PatientGeneratorConfig(created_year=config.created_year, random_seed=_stage_seed(config.seed, 1)),
    ).generate_to_csv(
        n_patients=config.n_patients,
        output_csv=synthetic_dir / "patients.csv",
    )
    _record_performance_stage(performance_report, "patients", stage_started, synthetic_dir / "patients.csv")

    print("2/10 providers.csv + provider_specialties.csv")
    stage_started = time.perf_counter()
    ProviderGenerator(
        mhlw_hospital_master_csv=data_dir / "mhlw_hospital_master.csv",
        city_population_csv=data_dir / "japan_city_population_2020_ja.csv",
        dpc_dir=dpc_dir,
        medical_action_master_csv=data_dir / "medical_action_master.csv",
        config=ProviderGeneratorConfig(
            random_seed=_stage_seed(config.seed, 2),
            max_providers=config.max_providers if config.max_providers is not None else (100 if config.fast_test_mode else None),
        ),
    ).generate_to_csv(
        providers_csv=synthetic_dir / "providers.csv",
        provider_specialties_csv=synthetic_dir / "provider_specialties.csv",
    )
    _record_performance_stage(performance_report, "providers", stage_started, [synthetic_dir / "providers.csv", synthetic_dir / "provider_specialties.csv"])

    print("3/10 episodes.csv")
    stage_started = time.perf_counter()
    ProviderPatientGraphSampler(
        patients_csv=synthetic_dir / "patients.csv",
        providers_csv=synthetic_dir / "providers.csv",
        provider_specialties_csv=synthetic_dir / "provider_specialties.csv",
        config=ProviderPatientGraphConfig(random_seed=_stage_seed(config.seed, 30)),
    ).generate_to_csv(synthetic_dir / "candidate_provider_patient_edges.csv")
    EpisodeGenerator(
        patients_csv=synthetic_dir / "patients.csv",
        providers_csv=synthetic_dir / "providers.csv",
        provider_specialties_csv=synthetic_dir / "provider_specialties.csv",
        ndb_monthly_procedure_csvs=monthly_procedure_files,
        provider_patient_edges_csv=synthetic_dir / "candidate_provider_patient_edges.csv",
        config=EpisodeGeneratorConfig(
            random_seed=_stage_seed(config.seed, 3),
            episode_year=config.episode_year,
            start_date=config.start_date,
            end_date=config.end_date,
            base_inpatient_probability=config.inpatient_ratio,
            inpatient_dpc_probability_when_available=_dpc_probability_from_generation_config(config),
            max_inpatient_probability=max(config.inpatient_ratio, 0.22),
        ),
    ).generate_to_csv(
        n_episodes=config.n_episodes,
        output_csv=synthetic_dir / "episodes.csv",
    )
    _record_performance_stage(performance_report, "episodes", stage_started, [synthetic_dir / "candidate_provider_patient_edges.csv", synthetic_dir / "episodes.csv"])

    print("4/10 claims.csv")
    stage_started = time.perf_counter()
    ClaimGenerator(
        patients_csv=synthetic_dir / "patients.csv",
        providers_csv=synthetic_dir / "providers.csv",
        provider_specialties_csv=synthetic_dir / "provider_specialties.csv",
        episodes_csv=synthetic_dir / "episodes.csv",
        config=ClaimGeneratorConfig(
            random_seed=_stage_seed(config.seed, 4),
            claim_date_min=config.start_date,
            claim_date_max=config.end_date,
            enforce_claim_date_bounds=True,
        ),
    ).generate_to_csv(synthetic_dir / "claims.csv")
    _record_performance_stage(performance_report, "claims", stage_started, synthetic_dir / "claims.csv")

    print("5/10 claim_diagnoses.csv")
    stage_started = time.perf_counter()
    DiagnosisAssignmentGenerator(
        claims_csv=synthetic_dir / "claims.csv",
        patients_csv=synthetic_dir / "patients.csv",
        episodes_csv=synthetic_dir / "episodes.csv",
        disease_name_master_csv=data_dir / "disease_name_master.csv",
        icd10_master_csv=data_dir / "icd10_2019_master_bilingual_complete.csv",
        dpc_icd_mapping_csv=dpc_dir / "04_icd_mapping.csv",
        config=DiagnosisAssignmentConfig(random_seed=_stage_seed(config.seed, 5)),
    ).generate_to_csv(
        updated_claims_csv=synthetic_dir / "claims.csv",
        claim_diagnoses_csv=synthetic_dir / "claim_diagnoses.csv",
    )
    _record_performance_stage(performance_report, "diagnoses", stage_started, [synthetic_dir / "claims.csv", synthetic_dir / "claim_diagnoses.csv"])

    print("6/10 claim_procedures.csv")
    stage_started = time.perf_counter()
    ProcedureAssignmentGenerator(
        claims_csv=synthetic_dir / "claims.csv",
        claim_diagnoses_csv=synthetic_dir / "claim_diagnoses.csv",
        medical_action_master_csv=data_dir / "medical_action_master.csv",
        config=ProcedureAssignmentConfig(
            random_seed=_stage_seed(config.seed, 6),
            max_actions=config.max_actions if config.max_actions is not None else (500 if config.fast_test_mode else None),
        ),
    ).generate_to_csv(
        updated_claims_csv=synthetic_dir / "claims.csv",
        claim_procedures_csv=synthetic_dir / "claim_procedures.csv",
    )
    _record_performance_stage(performance_report, "procedures", stage_started, [synthetic_dir / "claims.csv", synthetic_dir / "claim_procedures.csv"])

    print("7/10 claim_drugs.csv")
    stage_started = time.perf_counter()
    DrugAssignmentGenerator(
        claims_csv=synthetic_dir / "claims.csv",
        claim_diagnoses_csv=synthetic_dir / "claim_diagnoses.csv",
        drug_master_csv=data_dir / "drug_master.csv",
        config=DrugAssignmentConfig(
            random_seed=_stage_seed(config.seed, 7),
            max_drugs=config.max_drugs if config.max_drugs is not None else (500 if config.fast_test_mode else None),
            chronic_followup_probability=config.drug_claim_ratio,
            acute_drug_probability=config.drug_claim_ratio,
            pain_drug_probability=config.drug_claim_ratio,
            diagnostic_drug_probability=min(config.drug_claim_ratio, 0.35),
            dpc_drug_probability=min(config.drug_claim_ratio, 0.35),
        ),
    ).generate_to_csv(
        updated_claims_csv=synthetic_dir / "claims.csv",
        claim_drugs_csv=synthetic_dir / "claim_drugs.csv",
    )
    _record_performance_stage(performance_report, "drugs", stage_started, [synthetic_dir / "claims.csv", synthetic_dir / "claim_drugs.csv"])

    print("8/10 claim_dpc.csv")
    stage_started = time.perf_counter()
    DPCClaimGenerator(
        claims_csv=synthetic_dir / "claims.csv",
        episodes_csv=synthetic_dir / "episodes.csv",
        claim_diagnoses_csv=synthetic_dir / "claim_diagnoses.csv",
        claim_procedures_csv=synthetic_dir / "claim_procedures.csv",
        dpc_dir=dpc_dir,
    ).generate_to_csv(
        updated_claims_csv=synthetic_dir / "claims.csv",
        claim_dpc_csv=synthetic_dir / "claim_dpc.csv",
    )
    _enrich_v2_tables(synthetic_dir)
    _generate_provider_patient_edges(synthetic_dir)
    _record_performance_stage(performance_report, "dpc_and_graph_edges", stage_started, [synthetic_dir / "claims.csv", synthetic_dir / "claim_dpc.csv", synthetic_dir / "provider_patient_edges.csv"])

    if config.inject_fraud:
        print("9/10 fraud_labels.csv")
        stage_started = time.perf_counter()
        n_claims = _count_csv_rows(synthetic_dir / "claims.csv")
        FraudInjectionEngine(
            synthetic_dir,
            config=_fraud_injection_config_from_v2(active_fraud_config, n_claims),
        ).generate()
        target_dir = synthetic_dir / "fraud_injected"
        _enrich_v2_tables(target_dir)
        _generate_provider_patient_edges(target_dir)
        _record_performance_stage(performance_report, "fraud_injection", stage_started, [target_dir / "claims.csv", target_dir / "fraud_labels.csv", target_dir / "fraud_mutation_audit.csv"])
    else:
        print("9/10 fraud injection skipped")
        target_dir = synthetic_dir

    print("10/10 validation and inventories")
    stage_started = time.perf_counter()
    _, _, validation_manifest = ValidationEngine(synthetic_dir, target_dir=target_dir, output_dir=synthetic_dir).generate()
    build_validation_report(target_dir, synthetic_dir / "validation_report_v2.json")
    build_reference_fidelity_report(target_dir, data_dir, synthetic_dir / "reference_fidelity_report.csv", fast_mode=config.fast_test_mode)
    if (synthetic_dir / "reference_fidelity_report.csv").exists():
        (synthetic_dir / "fidelity_report.csv").write_text(
            (synthetic_dir / "reference_fidelity_report.csv").read_text(encoding="utf-8-sig"),
            encoding="utf-8",
        )
    if config.write_parquet:
        _write_parquet_artifacts(synthetic_dir, target_dir)
    _record_performance_stage(performance_report, "validation_and_reporting", stage_started, [synthetic_dir / "validation_report_v2.csv", synthetic_dir / "reference_fidelity_report.csv", synthetic_dir / "privacy_report.csv"])
    _finalize_performance_report(performance_report)
    _write_json(synthetic_dir / "performance_report.json", performance_report)
    _write_lineage_artifacts(
        output_dir=synthetic_dir,
        target_dir=target_dir,
        data_dir=data_dir,
        generation_config=generation_config,
        fraud_config=active_fraud_config,
        ml_config=MLConfig(random_seed=config.seed),
        validation_config=ValidationConfig(),
        validation_manifest=validation_manifest,
        performance_report=performance_report,
    )
    if config.write_inventory:
        write_data_inventory(config.project_root, docs_dir)
    print(f"Pipeline complete. Outputs are in {synthetic_dir}")
    return synthetic_dir


def _resolve_pipeline_config(
    config: PipelineConfig | None,
    *,
    n_patients: int | None,
    n_episodes: int | None,
    output_dir: str | Path | None,
    seed: int | None,
    start_date: str | None,
    end_date: str | None,
    inpatient_ratio: float | None,
    dpc_claim_ratio: float | None,
    drug_claim_ratio: float | None,
    project_root: str | Path | None,
    inject_fraud: bool | None,
    write_inventory: bool | None,
    fast_test_mode: bool | None,
    max_providers: int | None,
    max_actions: int | None,
    max_drugs: int | None,
    write_parquet: bool | None,
) -> PipelineConfig:
    if config is None:
        config = PipelineConfig(project_root=Path(project_root) if project_root else Path.cwd())

    return PipelineConfig(
        project_root=Path(project_root) if project_root else Path(config.project_root),
        n_patients=n_patients if n_patients is not None else config.n_patients,
        n_episodes=n_episodes if n_episodes is not None else config.n_episodes,
        start_date=start_date if start_date is not None else config.start_date,
        end_date=end_date if end_date is not None else config.end_date,
        created_year=config.created_year,
        episode_year=config.episode_year,
        seed=seed if seed is not None else config.seed,
        inpatient_ratio=inpatient_ratio if inpatient_ratio is not None else config.inpatient_ratio,
        dpc_claim_ratio=dpc_claim_ratio if dpc_claim_ratio is not None else config.dpc_claim_ratio,
        drug_claim_ratio=drug_claim_ratio if drug_claim_ratio is not None else config.drug_claim_ratio,
        output_dir=Path(output_dir) if output_dir is not None else config.output_dir,
        inject_fraud=inject_fraud if inject_fraud is not None else config.inject_fraud,
        write_inventory=write_inventory if write_inventory is not None else config.write_inventory,
        fast_test_mode=fast_test_mode if fast_test_mode is not None else config.fast_test_mode,
        max_providers=max_providers if max_providers is not None else config.max_providers,
        max_actions=max_actions if max_actions is not None else config.max_actions,
        max_drugs=max_drugs if max_drugs is not None else config.max_drugs,
        write_parquet=write_parquet if write_parquet is not None else config.write_parquet,
    )


def run_pipeline_from_generation_config(
    generation_config: GenerationConfig,
    *,
    project_root: str | Path | None = None,
    fraud_config: FraudConfig | None = None,
    inject_fraud: bool | None = None,
    write_inventory: bool = False,
) -> Path:
    """Run the pipeline using the full GenerationConfig contract."""

    should_inject_fraud = bool(fraud_config.enabled) if fraud_config is not None else bool(inject_fraud)
    return run_pipeline(
        n_patients=generation_config.n_patients,
        n_episodes=generation_config.n_episodes,
        start_date=generation_config.start_date,
        end_date=generation_config.end_date,
        seed=generation_config.seed,
        inpatient_ratio=generation_config.inpatient_ratio,
        dpc_claim_ratio=generation_config.dpc_claim_ratio,
        drug_claim_ratio=generation_config.drug_claim_ratio,
        output_dir=generation_config.output_dir,
        project_root=project_root,
        inject_fraud=should_inject_fraud,
        write_inventory=write_inventory,
        fast_test_mode=generation_config.fast_test_mode,
        max_providers=generation_config.max_providers,
        max_actions=generation_config.max_actions,
        max_drugs=generation_config.max_drugs,
        write_parquet=generation_config.write_parquet,
        fraud_config=fraud_config,
    )


def _stage_seed(base_seed: int, offset: int) -> int:
    return int(base_seed) + int(offset)


def _dpc_probability_from_generation_config(config: PipelineConfig) -> float:
    if config.inpatient_ratio <= 0:
        return 0.0
    return float(min(max(config.dpc_claim_ratio / max(config.inpatient_ratio, 1e-9), 0.0), 1.0))


def _fraud_injection_config_from_v2(config: FraudConfig, n_claims: int) -> FraudInjectionConfig:
    all_types = [
        "duplicate_billing",
        "duplicate_near_claim",
        "upcoding",
        "excessive_testing",
        "drug_overprescribing",
        "dpc_severity_upcoding",
        "phantom_billing",
        "unbundling",
        "provider_collusion",
    ]
    zero_counts = {fraud_type: 0 for fraud_type in all_types}

    if not config.enabled:
        return FraudInjectionConfig(
            random_seed=config.seed,
            duplicate_billing_count=zero_counts["duplicate_billing"],
            duplicate_near_claim_count=zero_counts["duplicate_near_claim"],
            upcoding_count=zero_counts["upcoding"],
            excessive_testing_count=zero_counts["excessive_testing"],
            drug_overprescribing_count=zero_counts["drug_overprescribing"],
            dpc_severity_upcoding_count=zero_counts["dpc_severity_upcoding"],
            phantom_billing_count=zero_counts["phantom_billing"],
            unbundling_count=zero_counts["unbundling"],
            provider_collusion_count=zero_counts["provider_collusion"],
            experiment_mode=config.experiment_mode,
            minimum_fraud_labels=config.minimum_fraud_labels,
            minimum_fraud_labels_per_type=config.minimum_fraud_labels_per_type,
        )

    enabled_types = [fraud_type for fraud_type in all_types if fraud_type in config.fraud_types]
    counts = {fraud_type: 0 for fraud_type in all_types}
    if enabled_types:
        target_mutations = max(
            len(enabled_types),
            int(round(n_claims * config.target_fraud_rate)),
            int(config.minimum_fraud_labels),
            len(enabled_types) * int(config.minimum_fraud_labels_per_type),
        )
        base_count, remainder = divmod(target_mutations, len(enabled_types))
        for index, fraud_type in enumerate(enabled_types):
            counts[fraud_type] = max(
                base_count + (1 if index < remainder else 0),
                int(config.minimum_fraud_labels_per_type),
            )

    return FraudInjectionConfig(
        random_seed=config.seed,
        duplicate_billing_count=counts["duplicate_billing"],
        duplicate_near_claim_count=counts["duplicate_near_claim"],
        upcoding_count=counts["upcoding"],
        excessive_testing_count=counts["excessive_testing"],
        drug_overprescribing_count=counts["drug_overprescribing"],
        dpc_severity_upcoding_count=counts["dpc_severity_upcoding"],
        phantom_billing_count=counts["phantom_billing"],
        unbundling_count=counts["unbundling"],
        provider_collusion_count=counts["provider_collusion"],
        max_mutations_per_claim=config.max_mutations_per_claim,
        allow_multi_fraud_claims=config.allow_multi_fraud_claims,
        experiment_mode=config.experiment_mode,
        minimum_fraud_labels=config.minimum_fraud_labels,
        minimum_fraud_labels_per_type=config.minimum_fraud_labels_per_type,
    )


def _write_lineage_artifacts(
    *,
    output_dir: Path,
    target_dir: Path,
    data_dir: Path,
    generation_config: GenerationConfig,
    fraud_config: FraudConfig,
    ml_config: MLConfig,
    validation_config: ValidationConfig,
    validation_manifest: dict[str, object],
    performance_report: dict[str, object] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    generation_config.to_yaml(output_dir / "generation_config.yaml")
    fraud_config.to_yaml(output_dir / "fraud_config.yaml")
    ml_config.to_yaml(output_dir / "ml_config.yaml")
    validation_config.to_yaml(output_dir / "validation_config.yaml")

    validation_report_csv = output_dir / "validation_report.csv"
    validation_report = pd.read_csv(validation_report_csv).to_dict(orient="records")
    _write_json(
        output_dir / "validation_report.json",
        {
            "validation_status": validation_manifest.get("validation_status", "FAIL"),
            "checks": validation_report,
        },
    )
    _write_json(output_dir / "data_dictionary.json", _build_data_dictionary(output_dir, target_dir))

    manifest = {
        "run_id": f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": generation_config.seed,
        "n_patients": generation_config.n_patients,
        "n_episodes": generation_config.n_episodes,
        "config_hash": _config_hash(generation_config, fraud_config, ml_config, validation_config),
        "reference_data_hash": _reference_data_hash(data_dir),
        "table_rows": _table_row_counts(output_dir),
        "target_table_rows": _table_row_counts(target_dir),
        "reference_files": _reference_file_hashes(data_dir),
        "code_version": __version__,
        "git_commit": _git_commit(data_dir.parent),
        "git_dirty": _git_dirty(data_dir.parent),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_version": __version__,
        "dependency_versions": _pipeline_dependency_versions(),
        "random_seed_by_stage": {
            "patients": _stage_seed(generation_config.seed, 1),
            "providers": _stage_seed(generation_config.seed, 2),
            "episodes": _stage_seed(generation_config.seed, 3),
            "claims": _stage_seed(generation_config.seed, 4),
            "diagnoses": _stage_seed(generation_config.seed, 5),
            "procedures": _stage_seed(generation_config.seed, 6),
            "drugs": _stage_seed(generation_config.seed, 7),
            "fraud": fraud_config.seed,
        },
        "runtime_seconds_by_stage": {
            str(stage.get("stage")): float(stage.get("runtime_seconds", 0.0))
            for stage in (performance_report or {}).get("stages", [])
        },
        "validation_status": validation_manifest.get("validation_status", "FAIL"),
        "validation_checks": validation_manifest.get("validation_checks"),
    }
    validate_manifest(manifest)
    _write_json(output_dir / "manifest.json", manifest)
    _write_json(output_dir / "file_hashes.json", _output_file_hashes(output_dir, artifact_files=False))
    _write_json(output_dir / "file_hashes_data.json", _output_file_hashes(output_dir, artifact_files=False))
    _write_json(output_dir / "file_hashes_artifacts.json", _output_file_hashes(output_dir, artifact_files=True))


def _new_performance_report(config: PipelineConfig) -> dict[str, object]:
    mode = "tiny" if config.fast_test_mode and config.n_patients <= 100 else "small" if config.n_patients <= 10_000 else "medium"
    gates = {
        "tiny": {"max_runtime_seconds": 30},
        "small": {"max_runtime_seconds": 300},
        "medium": {"max_runtime_seconds": 1800},
        "manuscript": {"max_runtime_seconds": None},
    }
    return {
        "profile": mode,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "acceptance_gates": gates,
        "stages": [],
    }


def _record_performance_stage(
    report: dict[str, object],
    stage: str,
    started: float,
    output_paths: Path | list[Path],
) -> None:
    paths = [output_paths] if isinstance(output_paths, Path) else list(output_paths)
    runtime = max(time.perf_counter() - started, 0.0)
    rows = sum(_count_csv_rows(path) for path in paths if path.exists())
    stages = report.setdefault("stages", [])
    if isinstance(stages, list):
        stages.append(
            {
                "stage": stage,
                "runtime_seconds": round(float(runtime), 6),
                "rows_processed": int(rows),
                "rows_per_second": round(float(rows) / runtime, 3) if runtime > 0 else 0.0,
                "output_files": [path.name for path in paths if path.exists()],
            }
        )


def _finalize_performance_report(report: dict[str, object]) -> None:
    stages = report.get("stages", [])
    total_runtime = sum(float(stage.get("runtime_seconds", 0.0)) for stage in stages) if isinstance(stages, list) else 0.0
    total_rows = sum(int(stage.get("rows_processed", 0)) for stage in stages) if isinstance(stages, list) else 0
    profile = str(report.get("profile", "medium"))
    gate = (report.get("acceptance_gates", {}) or {}).get(profile, {}) if isinstance(report.get("acceptance_gates"), dict) else {}
    max_runtime = gate.get("max_runtime_seconds") if isinstance(gate, dict) else None
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    report["total_runtime_seconds"] = round(float(total_runtime), 6)
    report["total_rows_processed"] = int(total_rows)
    report["overall_rows_per_second"] = round(float(total_rows) / total_runtime, 3) if total_runtime > 0 else 0.0
    report["peak_memory_mb"] = _peak_memory_mb()
    report["gate_status"] = "REPORT_ONLY" if max_runtime is None else "PASS" if total_runtime <= float(max_runtime) else "FAIL"


def _peak_memory_mb() -> float:
    try:
        import resource

        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            peak = peak / (1024 * 1024)
        else:
            peak = peak / 1024
        return round(max(peak, 0.0), 3)
    except Exception:
        return 0.0


def _build_data_dictionary(output_dir: Path, target_dir: Path) -> dict[str, object]:
    tables: dict[str, object] = {}
    for path in sorted(output_dir.glob("*.csv")):
        if path.name in {"validation_report.csv", "distribution_summary.csv"}:
            continue
        tables[path.stem] = _table_schema(path)
    if target_dir != output_dir:
        fraud_tables: dict[str, object] = {}
        for path in sorted(target_dir.glob("*.csv")):
            fraud_tables[path.stem] = _table_schema(path)
        tables["fraud_injected"] = fraud_tables
    return {
        "format": "csv+parquet",
        "tables": tables,
    }


def _table_schema(path: Path) -> dict[str, object]:
    df = pd.read_csv(path, nrows=100)
    return {
        "rows": _count_csv_rows(path),
        "columns": [{"name": str(column), "dtype": str(dtype)} for column, dtype in df.dtypes.items()],
    }


def _table_row_counts(directory: Path) -> dict[str, int]:
    rows: dict[str, int] = {}
    for path in sorted(directory.glob("*.csv")):
        if path.name in {"validation_report.csv", "distribution_summary.csv"}:
            continue
        rows[path.stem] = _count_csv_rows(path)
    return rows


def _reference_file_hashes(data_dir: Path) -> dict[str, str]:
    reference_files = {
        "city_population": data_dir / "japan_city_population_2020_ja.csv",
        "hospital_master": data_dir / "mhlw_hospital_master.csv",
        "disease_master": data_dir / "disease_name_master.csv",
        "icd10_master": data_dir / "icd10_2019_master_bilingual_complete.csv",
        "drug_master": data_dir / "drug_master.csv",
        "medical_action_master": data_dir / "medical_action_master.csv",
        "dpc_icd_mapping": data_dir / "dpc_sheets" / "04_icd_mapping.csv",
        "dpc_points_table": data_dir / "dpc_sheets" / "11_dpc_points_table.csv",
    }
    return {name: _sha256(path) for name, path in reference_files.items() if path.exists()}


def _reference_data_hash(data_dir: Path) -> str:
    digest = hashlib.sha256()
    for name, file_hash in sorted(_reference_file_hashes(data_dir).items()):
        digest.update(name.encode("utf-8"))
        digest.update(file_hash.encode("utf-8"))
    return digest.hexdigest()


def _config_hash(*configs: object) -> str:
    digest = hashlib.sha256()
    for config in configs:
        payload = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        digest.update(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
    return digest.hexdigest()


def _output_file_hashes(output_dir: Path, *, artifact_files: bool = False) -> dict[str, str]:
    hashes: dict[str, str] = {}
    artifact_names = {
        "manifest.json",
        "data_dictionary.json",
        "generation_config.yaml",
        "fraud_config.yaml",
        "ml_config.yaml",
        "validation_config.yaml",
        "validation_report.json",
        "validation_report_v2.json",
        "validation_report_v2.csv",
        "validation_report_v2.md",
        "privacy_report.csv",
        "fidelity_report.csv",
        "reference_fidelity_report.csv",
        "internal_distribution_summary.csv",
        "dataset_manifest.json",
        "performance_report.json",
        "file_hashes.json",
        "file_hashes_data.json",
        "file_hashes_artifacts.json",
    }
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file() or path.name in {"file_hashes.json", "file_hashes_data.json", "file_hashes_artifacts.json"}:
            continue
        if path.name == "manifest.json" or path.name.endswith("_manifest.json"):
            continue
        if path.suffix.lower() not in {".csv", ".json", ".yaml", ".parquet"}:
            continue
        is_artifact = path.name in artifact_names or path.name.startswith("validation_report") or path.name.endswith("_manifest.json")
        if artifact_files != is_artifact:
            continue
        hashes[path.relative_to(output_dir).as_posix()] = _sha256(path)
    return hashes


def _count_csv_rows(path: Path) -> int:
    with open(path, "rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _git_dirty(project_root: Path) -> bool | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return bool(result.stdout.strip())


def _pipeline_dependency_versions() -> dict[str, str]:
    versions = {}
    for package in ["numpy", "pandas", "PyYAML", "scikit-learn"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    return versions


def _enrich_v2_tables(directory: Path) -> None:
    """Add V2-compatible aliases and derived columns to generated CSV tables."""

    directory = Path(directory)
    _enrich_patients(directory / "patients.csv")
    _enrich_providers(directory / "providers.csv", directory / "provider_specialties.csv")
    _enrich_episodes(directory / "episodes.csv")
    _enrich_claims(
        directory / "claims.csv",
        directory / "claim_procedures.csv",
        directory / "claim_drugs.csv",
        directory / "claim_dpc.csv",
    )


def _enrich_patients(path: Path) -> None:
    if not path.exists():
        return
    df = pd.read_csv(path, dtype={"patient_id": "string"})
    age = pd.to_numeric(df.get("age", 0), errors="coerce").fillna(0).clip(0, 120)
    comorbidity = pd.to_numeric(df.get("comorbidity_count", 0), errors="coerce").fillna(0).clip(lower=0)
    chronic = pd.to_numeric(df.get("chronic_condition_flag", 0), errors="coerce").fillna(0).clip(0, 1)
    df["age_band"] = age.astype(int).map(_age_band)
    df["comorbidity_score"] = (comorbidity / 6.0).clip(0, 1).round(4)
    df["chronic_risk_score"] = ((age / 100.0) * 0.45 + chronic * 0.30 + df["comorbidity_score"] * 0.25).clip(0, 1).round(4)
    df["frailty_score"] = (((age - 60).clip(lower=0) / 45.0) * 0.75 + df["comorbidity_score"] * 0.25).clip(0, 1).round(4)
    df["insurance_type"] = [
        _insurance_type(int(a), str(pid))
        for a, pid in zip(age.astype(int), df["patient_id"].astype(str))
    ]
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _enrich_providers(path: Path, specialties_path: Path) -> None:
    if not path.exists():
        return
    df = pd.read_csv(path, dtype={"provider_id": "string"})
    specialties = (
        pd.read_csv(specialties_path, dtype={"provider_id": "string"})
        if specialties_path.exists()
        else pd.DataFrame(columns=["provider_id", "specialty"])
    )
    specialty_count = specialties.groupby("provider_id")["specialty"].nunique() if not specialties.empty else pd.Series(dtype=int)
    bed_count = pd.to_numeric(df.get("bed_count", 0), errors="coerce").fillna(0).clip(lower=0)
    volume_band = df.get("provider_volume_band", pd.Series("MEDIUM", index=df.index)).astype(str)
    volume_score = volume_band.map({"LOW": 0.45, "MEDIUM": 1.0, "HIGH": 1.7, "VERY_HIGH": 2.6}).fillna(1.0)
    df["bed_band"] = df.get("bed_count_band", pd.cut(bed_count, bins=[-1, 0, 19, 99, 199, 499, 99999], labels=["0", "1-19", "20-99", "100-199", "200-499", "500+"]).astype(str))
    df["is_dpc_hospital"] = pd.to_numeric(df.get("dpc_capable_flag", 0), errors="coerce").fillna(0).astype(int)
    emergency_provider_ids = set(
        specialties.loc[specialties["specialty"].astype(str).eq("emergency_medicine"), "provider_id"].astype(str)
    ) if not specialties.empty else set()
    df["has_emergency"] = (
        df["provider_id"].astype(str).isin(emergency_provider_ids)
        | (bed_count >= 100)
        | (df["provider_type"].astype(str).str.contains("hospital|病院", case=False, regex=True, na=False))
    ).astype(int)
    df["specialty_count"] = df["provider_id"].map(specialty_count).fillna(1).astype(int).clip(lower=1)
    df["capacity_score"] = (0.2 + (bed_count / 600.0).clip(0, 1.5) + (df["specialty_count"] / 20.0).clip(0, 0.8)).round(4)
    df["baseline_claim_volume"] = (df["capacity_score"] * volume_score * 120).round().astype(int).clip(lower=1)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _enrich_episodes(path: Path) -> None:
    if not path.exists():
        return
    df = pd.read_csv(path, dtype={"episode_id": "string", "patient_id": "string", "provider_id": "string"})
    start = pd.to_datetime(df["episode_start_date"], errors="coerce")
    end = pd.to_datetime(df["episode_end_date"], errors="coerce")
    df["primary_provider_id"] = df["provider_id"].astype(str)
    df["start_date"] = start.dt.strftime("%Y-%m-%d")
    df["end_date"] = end.dt.strftime("%Y-%m-%d")
    df["duration_days"] = (end - start).dt.days.fillna(0).astype(int).clip(lower=0)
    episode_type = df.get("episode_type", pd.Series("", index=df.index)).astype(str)
    specialty = df.get("selected_specialty", pd.Series("", index=df.index)).astype(str)
    df["primary_diagnosis_category"] = specialty.replace("", "internal_medicine")
    df["is_chronic"] = episode_type.str.contains("chronic", case=False, na=False).astype(int)
    df["is_surgical"] = (
        episode_type.str.contains("surgical|inpatient|DPC_inpatient", case=False, regex=True, na=False)
        | specialty.str.contains("surgery|orthopedics|neurosurgery", case=False, regex=True, na=False)
    ).astype(int)
    df["is_emergency"] = episode_type.str.contains("emergency", case=False, na=False).astype(int)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _enrich_claims(claims_path: Path, procedures_path: Path, drugs_path: Path, dpc_path: Path) -> None:
    if not claims_path.exists():
        return
    claims = pd.read_csv(
        claims_path,
        dtype={
            "claim_id": "string",
            "patient_id": "string",
            "provider_id": "string",
            "episode_id": "string",
            "primary_diagnosis_code": "string",
        },
    )
    claim_dates = pd.to_datetime(claims["claim_date"], errors="coerce")
    claims["service_month"] = claim_dates.dt.to_period("M").astype(str)
    claims["submission_month"] = (claim_dates + pd.offsets.MonthBegin(1)).dt.to_period("M").astype(str)

    procedure_points = _sum_points_by_claim(procedures_path, "total_points")
    drug_points = _sum_points_by_claim(drugs_path, "total_points")
    dpc_points = _sum_points_by_claim(dpc_path, "total_dpc_points")
    claim_ids = claims["claim_id"].astype(str)
    claims["procedure_points"] = claim_ids.map(procedure_points).fillna(0.0).round(2)
    claims["drug_points"] = claim_ids.map(drug_points).fillna(0.0).round(2)
    claims["dpc_points"] = claim_ids.map(dpc_points).fillna(0.0).round(2)
    existing_total = pd.to_numeric(claims.get("total_points", 0), errors="coerce").fillna(0.0)
    detail_total = claims["procedure_points"] + claims["drug_points"] + claims["dpc_points"]
    claims["base_points"] = (existing_total - detail_total).clip(lower=0).round(2)
    claims["total_points"] = (claims["base_points"] + detail_total).round(2)
    claims["total_cost_yen"] = (claims["total_points"] * 10).round().astype(int)
    claims["total_yen"] = claims["total_cost_yen"]
    claims.to_csv(claims_path, index=False, encoding="utf-8-sig")


def _sum_points_by_claim(path: Path, points_col: str) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path, dtype={"claim_id": "string"}, usecols=lambda c: c in {"claim_id", points_col})
    if df.empty or points_col not in df.columns:
        return pd.Series(dtype=float)
    df[points_col] = pd.to_numeric(df[points_col], errors="coerce").fillna(0.0)
    return df.groupby(df["claim_id"].astype(str))[points_col].sum()


def _generate_provider_patient_edges(directory: Path) -> None:
    required = [directory / name for name in ["patients.csv", "providers.csv", "claims.csv"]]
    if not all(path.exists() for path in required):
        return
    ProviderPatientGraphGenerator(
        patients_csv=directory / "patients.csv",
        providers_csv=directory / "providers.csv",
        claims_csv=directory / "claims.csv",
    ).generate_to_csv(directory / "provider_patient_edges.csv")


def _write_parquet_artifacts(output_dir: Path, target_dir: Path) -> None:
    write_directory_parquet_copies(output_dir)
    if target_dir != output_dir:
        write_directory_parquet_copies(output_dir / "clean")
        write_directory_parquet_copies(target_dir)


def _age_band(age: int) -> str:
    age = max(int(age), 0)
    if age >= 90:
        return "90+"
    lower = (age // 5) * 5
    return f"{lower:02d}-{lower + 4:02d}"


def _insurance_type(age: int, patient_id: str) -> str:
    if age >= 75:
        return "late_elderly"
    if age <= 5:
        return "child"
    checksum = sum(ord(ch) for ch in patient_id)
    return "employee" if checksum % 3 else "national_health_insurance"


def write_data_inventory(project_root: Path, docs_dir: Path) -> None:
    data_dir = project_root / "data"
    inventory_rows: list[dict[str, object]] = []
    schema_rows: list[dict[str, object]] = []

    for path in sorted(data_dir.rglob("*.csv")):
        try:
            header = pd.read_csv(path, nrows=0)
            columns = list(header.columns)
            row_count = sum(1 for _ in open(path, "rb")) - 1
            rel = path.relative_to(project_root).as_posix()
            layer = _layer_for_path(rel)
            inventory_rows.append(
                {
                    "file_path": rel,
                    "layer": layer,
                    "rows": row_count,
                    "columns": len(columns),
                    "column_list": "|".join(map(str, columns)),
                }
            )
            for ordinal, column in enumerate(columns, start=1):
                schema_rows.append(
                    {
                        "file_path": rel,
                        "layer": layer,
                        "ordinal": ordinal,
                        "column_name": column,
                    }
                )
        except Exception as exc:
            inventory_rows.append(
                {
                    "file_path": path.relative_to(project_root).as_posix(),
                    "layer": "unknown",
                    "rows": None,
                    "columns": None,
                    "column_list": f"ERROR: {exc}",
                }
            )

    pd.DataFrame(inventory_rows).to_csv(docs_dir / "data_inventory.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(schema_rows).to_csv(docs_dir / "schema_inventory.csv", index=False, encoding="utf-8-sig")


def _layer_for_path(relative_path: str) -> str:
    if relative_path.startswith("data/synthetic/"):
        return "synthetic_output"
    if relative_path.startswith("data/dpc_sheets/"):
        return "dpc_reference"
    if relative_path.startswith("data/ndb_open_data_10/"):
        return "ndb_reference"
    return "reference_master"
