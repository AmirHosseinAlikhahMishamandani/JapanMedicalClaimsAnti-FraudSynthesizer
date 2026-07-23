#!/usr/bin/env python3
# ruff: noqa: E402
"""Run the isolated v12 primary, rate-sensitivity, and challenge scenarios."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from japan_claims_anti_fraud.config import (
    FraudConfig,
    GenerationConfig,
    MLConfig,
    ValidationConfig,
)
from japan_claims_anti_fraud.comparators import build_marginal_generator_baseline
from japan_claims_anti_fraud.experiments.aggregate_revision import (
    CORRECTED_HISTORICAL_SCENARIO_IDS,
    aggregate_corrected_historical_scenarios,
    aggregate_primary_seed_results,
    validate_aggregate_artifacts,
    validate_aggregate_source_hashes,
)
from japan_claims_anti_fraud.experiments.revision_orchestrator import (
    ResumableScenarioOrchestrator,
    ScenarioSpec,
    StageSpec,
    confirmatory_scenario,
    primary_seed_scenarios,
    sensitivity_scenarios,
)
from japan_claims_anti_fraud.features.feature_mart_builder import FeatureMartBuilder
from japan_claims_anti_fraud.generators.fraud_injection_engine import (
    FraudInjectionEngine,
)
from japan_claims_anti_fraud.generators.validation_engine import ValidationEngine
from japan_claims_anti_fraud.ml.experiment_runner import run_experiment
from japan_claims_anti_fraud.ml.metric_contract import metric_unit
from japan_claims_anti_fraud.pipeline import (
    _canonicalize_validation_engine_manifest,
    _copy_validation_compatibility_artifacts,
    _enrich_v2_tables,
    _fraud_injection_config_from_v2,
    _generate_provider_patient_edges,
    _peak_memory_mb,
    _propagate_generation_sidecars,
    _write_lineage_artifacts,
    _write_upstream_fraud_gate,
    _write_validation_scope_evidence,
    run_pipeline_from_generation_config,
)
from japan_claims_anti_fraud.reporting.plots import write_experiment_report_pngs
from japan_claims_anti_fraud.validation.reference_fidelity_runner import (
    build_reference_fidelity_report,
)
from japan_claims_anti_fraud.validation.readiness import build_readiness_report
from japan_claims_anti_fraud.validation.validation_report import build_validation_report


PRIMARY_GENERATION_SEED_OFFSETS = {
    "generation_base": 0,
    "patients": 1,
    "providers": 2,
    "episodes": 3,
    "claims": 4,
    "diagnoses": 5,
    "procedures": 6,
    "drugs": 7,
    "fraud_injection": 8,
    "candidate_provider_patient_graph": 30,
}
MODEL_SEED_OFFSETS = {
    "final_model": 0,
    "development_outer_fold_1": 1,
    "development_outer_fold_2": 2,
    "development_outer_fold_3": 3,
    "development_outer_fold_4": 4,
    "development_outer_fold_5": 5,
    "final_inner_search_base": 10_000,
    "amount_blind_model": 20_000,
}
COMPARATOR_GENERATION_SEED_OFFSETS = {
    "fraud_injection": 8,
    "marginal_relation_permutation": 90,
}
OBSERVATION_WINDOW_AUDIT_KEYS = frozenset(
    {
        "claims.claim_date",
        "episodes.episode_start_date",
        "episodes.episode_end_date",
        "episodes.start_date",
        "episodes.end_date",
        "claim_diagnoses.onset_date",
        "claim_procedures.service_date",
        "claim_drugs.prescription_date",
        "claim_dpc.admission_date",
        "claim_dpc.discharge_date",
    }
)
OBSERVATION_WINDOW_AUDIT_FIELDS = frozenset(
    {
        "configured_start_date",
        "configured_end_date",
        "clean_observed_start_date",
        "clean_observed_end_date",
        "final_claim_date_min",
        "final_claim_date_max",
        "out_of_window_counts",
        "status",
        "boundary_semantics",
    }
)
OBSERVATION_WINDOW_BOUNDARY_SEMANTICS = (
    "All injected claim and service dates remain within the configured generation "
    "window; manuscript runs additionally require clean claim support on the "
    "configured end date."
)
FROZEN_SPLIT_BOUNDARY_NAMES = (
    "train_end",
    "calibration_start",
    "calibration_end",
    "final_test_start",
    "final_test_end",
)
CONFIRMATORY_SCENARIO_ID = "confirmatory_seed_202611"
CONFIRMATORY_PROTOCOL_RELATIVE = Path("configs/confirmatory_protocol_202611.yaml")
CONFIRMATORY_ATTESTATION_NAME = "confirmatory_preaccess_attestation.json"


def _observation_contract_date(value: object, field: str) -> pd.Timestamp:
    if not isinstance(value, str) or len(value) != 10:
        raise RuntimeError(
            f"Observation-window evidence has an invalid ISO date for {field}."
        )
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Observation-window evidence has an invalid ISO date for {field}."
        ) from exc
    if parsed.strftime("%Y-%m-%d") != value:
        raise RuntimeError(
            f"Observation-window evidence has an invalid ISO date for {field}."
        )
    return parsed.normalize()


def _read_observation_json_mapping(path: Path, label: str) -> dict[str, object]:
    if not path.is_file():
        raise RuntimeError(f"Missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"The {label} is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"The {label} must contain a JSON object: {path}")
    return payload


def _validate_model_observation_contract(
    feature_mart: Path,
    generation_config_path: Path,
    *,
    prevalence_reconciliation_path: Path | None = None,
    split_manifest_path: Path | None = None,
) -> dict[str, str]:
    """Bind generator, feature-mart, and frozen-split temporal evidence."""

    try:
        generation = GenerationConfig.from_yaml(generation_config_path)
        frame = pd.read_csv(feature_mart, usecols=["claim_date"], low_memory=False)
    except Exception as exc:
        raise RuntimeError(
            "The generation configuration and claim-level feature mart must be readable."
        ) from exc
    dates = pd.to_datetime(frame["claim_date"], errors="coerce").dt.normalize()
    if frame.empty or dates.isna().any():
        raise RuntimeError(
            "The claim-level feature mart must contain valid claim_date values."
        )
    configured_start = pd.Timestamp(generation.start_date).normalize()
    configured_end = pd.Timestamp(generation.end_date).normalize()
    observed_start = pd.Timestamp(dates.min())
    observed_end = pd.Timestamp(dates.max())
    if observed_start < configured_start or observed_end > configured_end:
        raise RuntimeError(
            "The claim-level feature mart exceeds the configured generation observation window: "
            f"observed={observed_start.date()}..{observed_end.date()}, "
            f"configured={configured_start.date()}..{configured_end.date()}."
        )
    if observed_end != configured_end:
        raise RuntimeError(
            "The manuscript claim-level feature mart must support the configured "
            f"generation end date {configured_end.date()}; observed end is "
            f"{observed_end.date()}."
        )

    prevalence_path = prevalence_reconciliation_path or (
        generation_config_path.parent
        / "fraud_injected"
        / "fraud_prevalence_reconciliation.json"
    )
    prevalence = _read_observation_json_mapping(
        prevalence_path,
        "fraud prevalence reconciliation",
    )
    audit = prevalence.get("observation_window_audit")
    if not isinstance(audit, dict) or set(audit) != OBSERVATION_WINDOW_AUDIT_FIELDS:
        raise RuntimeError(
            "The fraud prevalence observation-window audit has an invalid schema."
        )
    if audit.get("status") != "PASS":
        raise RuntimeError(
            "The fraud prevalence observation-window audit must have PASS status."
        )
    if audit.get("boundary_semantics") != OBSERVATION_WINDOW_BOUNDARY_SEMANTICS:
        raise RuntimeError(
            "The fraud prevalence observation-window audit has unexpected boundary semantics."
        )
    counts = audit.get("out_of_window_counts")
    if (
        not isinstance(counts, dict)
        or set(counts) != OBSERVATION_WINDOW_AUDIT_KEYS
        or any(type(value) is not int or value != 0 for value in counts.values())
    ):
        raise RuntimeError(
            "The fraud prevalence observation-window audit must contain the exact "
            "ten zero out-of-window counts."
        )
    audit_dates = {
        field: _observation_contract_date(audit.get(field), field)
        for field in [
            "configured_start_date",
            "configured_end_date",
            "clean_observed_start_date",
            "clean_observed_end_date",
            "final_claim_date_min",
            "final_claim_date_max",
        ]
    }
    if (
        audit_dates["configured_start_date"] != configured_start
        or audit_dates["configured_end_date"] != configured_end
        or audit_dates["clean_observed_start_date"] < configured_start
        or audit_dates["clean_observed_end_date"] != configured_end
        or audit_dates["final_claim_date_min"]
        != audit_dates["clean_observed_start_date"]
        or audit_dates["final_claim_date_max"] != audit_dates["clean_observed_end_date"]
        or observed_start != audit_dates["final_claim_date_min"]
        or observed_end != audit_dates["final_claim_date_max"]
    ):
        raise RuntimeError(
            "The generation configuration, clean/final fraud audit, and feature-mart "
            "observation bounds do not reconcile."
        )
    result = {
        "configured_start_date": configured_start.strftime("%Y-%m-%d"),
        "configured_end_date": configured_end.strftime("%Y-%m-%d"),
        "feature_mart_start_date": observed_start.strftime("%Y-%m-%d"),
        "feature_mart_end_date": observed_end.strftime("%Y-%m-%d"),
        "status": "PASS",
    }
    if split_manifest_path is not None:
        split = _read_observation_json_mapping(
            split_manifest_path,
            "frozen split manifest",
        )
        boundaries = split.get("boundaries")
        if not isinstance(boundaries, dict) or set(boundaries) != set(
            FROZEN_SPLIT_BOUNDARY_NAMES
        ):
            raise RuntimeError(
                "The frozen split manifest must contain the exact five-boundary schema."
            )
        parsed_boundaries = [
            _observation_contract_date(boundaries.get(name), f"split.{name}")
            for name in FROZEN_SPLIT_BOUNDARY_NAMES
        ]
        final_end = parsed_boundaries[-1]
        if (
            not all(
                earlier < later
                for earlier, later in zip(
                    parsed_boundaries,
                    parsed_boundaries[1:],
                )
            )
            or parsed_boundaries[0] < observed_start
            or final_end != observed_end
            or final_end > configured_end
        ):
            raise RuntimeError(
                "The frozen split boundaries must be strictly ordered within the "
                "feature-mart observation window, and the final-test interval must "
                "end at the feature-mart maximum."
            )
        result["final_test_end_date"] = final_end.strftime("%Y-%m-%d")
    return result


def _confirmatory_protocol_inputs(
    project_root: Path,
    scenario: ScenarioSpec,
) -> tuple[dict[str, object], dict[str, str]]:
    protocol_path = project_root / CONFIRMATORY_PROTOCOL_RELATIVE
    if not protocol_path.is_file():
        raise RuntimeError(f"Missing confirmatory protocol: {protocol_path}")
    payload = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("The confirmatory protocol must contain a YAML mapping.")
    expected_scenario = {
        "scenario_id": scenario.scenario_id,
        "evidence_role": "independent_precommitted_confirmatory",
        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        "seed": scenario.seed,
        "n_patients": scenario.n_patients,
        "n_episodes": scenario.n_episodes,
        "requested_mutation_event_rate": scenario.requested_mutation_event_rate,
        "composition_id": scenario.composition_id,
        "generator_mode": scenario.generator_mode,
        "mechanism_composition": {
            "allocation": "equal across the nine configured mechanisms",
            "mechanisms": [
                "duplicate_billing",
                "duplicate_near_claim",
                "upcoding",
                "excessive_testing",
                "drug_overprescribing",
                "dpc_severity_upcoding",
                "phantom_billing",
                "unbundling",
                "provider_collusion",
            ],
        },
    }
    if (
        payload.get("schema_version") != "confirmatory-holdout-protocol-v2"
        or payload.get("protocol_id")
        != "jdsa-404d6841-v13-confirmatory-202611"
        or payload.get("scenario") != expected_scenario
    ):
        raise RuntimeError(
            "The confirmatory protocol does not match the registered scenario."
        )
    execution = payload.get("execution")
    reporting = payload.get("reporting")
    endpoints = payload.get("endpoints")
    if (
        not isinstance(execution, dict)
        or execution.get("output_root_policy") != "brand_new_absent_directory"
        or execution.get("scenario_selection_policy")
        != "confirmatory_must_be_the_only_selected_scenario"
        or execution.get("resume_policy") != "disabled_for_initial_execution"
        or execution.get("failure_after_final_access_reservation")
        != "no_retry_and_report_reserved_or_failed_status"
        or not isinstance(reporting, dict)
        or reporting.get("pooling_policy")
        != "do_not_add_to_the_five_seed_primary_mean_or_ten_scenario_sensitivity_table"
        or not isinstance(endpoints, dict)
        or endpoints.get("primary") != ["pr_auc"]
        or endpoints.get("success_threshold")
        != "none; report the result regardless of direction or magnitude"
    ):
        raise RuntimeError(
            "The confirmatory execution, non-pooling, or reporting contract is invalid."
        )
    temporal = payload.get("temporal_protocol")
    ml = MLConfig.from_yaml(project_root / "configs" / "ml_manuscript_v12.yaml")
    expected_temporal = {
        "protocol_version": ml.protocol_version,
        "split_strategy": ml.split_strategy,
        "final_test_fraction": ml.final_test_fraction,
        "calibration_fraction": ml.calibration_fraction,
        "embargo_days": ml.embargo_days,
        "outer_strategy": ml.outer_strategy,
        "outer_folds": ml.outer_folds,
        "inner_strategy": ml.inner_strategy,
        "inner_folds": ml.inner_folds,
        "inner_trials": ml.inner_trials,
        "model_candidates": ml.models,
        "model_selection_objective": ml.selection_objective,
        "model_selection_objective_unit": metric_unit(
            ml.selection_objective
        ),
        "calibration_method": ml.calibration_method,
        "threshold_strategy": ml.threshold_strategy,
        "calibration_fit_scope": "pre_final_calibration_interval_only",
        "threshold_fit_scope": "pre_final_calibration_interval_only",
        "review_budgets": ml.top_k_values,
        "stable_tie_breaker": ml.stable_id_col,
        "stable_score_tie_rule": (
            "score descending, then claim_id ascending"
        ),
        "final_test_access_limit": ml.final_test_access_limit,
        "final_test_index_access": (
            "sealed_until_frozen_policy_and_durable_access_reservation"
        ),
        "pre_access_partition_evidence": (
            "aggregate_date_boundaries_counts_and_identifier_hash_only"
        ),
        "row_level_final_assignments": (
            "private_and_written_only_after_durable_access_reservation"
        ),
    }
    if temporal != expected_temporal:
        raise RuntimeError(
            "The confirmatory protocol differs from the resolved frozen temporal configuration."
        )
    bound = payload.get("bound_inputs")
    if not isinstance(bound, dict):
        raise RuntimeError("The confirmatory protocol lacks bound inputs.")
    expected_input_keys = {
        "generation_config",
        "fraud_config",
        "validation_config",
        "seed_novelty_audit",
        "feature_policy",
        "ml_config",
        "experiment_runner",
        "feature_builder",
        "graph_feature_builder",
        "categorical_audit",
        "leakage_scanner",
        "frozen_protocol",
        "metric_contract",
    }
    if set(bound) != expected_input_keys | {"rule"}:
        raise RuntimeError("The confirmatory protocol bound-input schema is invalid.")
    hashes: dict[str, str] = {}
    for key in sorted(expected_input_keys):
        relative = Path(str(bound[key]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(
                "Confirmatory bound-input paths must be project-relative."
            )
        path = project_root / relative
        if not path.is_file():
            raise RuntimeError(f"Missing confirmatory bound input: {relative}")
        hashes[relative.as_posix()] = _sha256(path)
    novelty = _read_json_if_exists(
        project_root
        / str(bound["seed_novelty_audit"])
    )
    if not all(
        [
            novelty.get("schema_version")
            == "confirmatory-seed-novelty-audit-v1",
            novelty.get("candidate_seed") == scenario.seed,
            novelty.get("candidate_status")
            == "UNUSED_IN_EQUIVALENT_SCENARIO_OR_MASTER_ROLE",
            novelty.get("decision") == "USE_SEED_202611",
            isinstance(novelty.get("local_audit"), dict),
            novelty.get("local_audit", {}).get("status") == "PASS",
            novelty.get("local_audit", {}).get(
                "equivalent_role_match_count"
            )
            == 0,
            isinstance(novelty.get("public_release_audit"), dict),
            novelty.get("public_release_audit", {}).get("status") == "PASS",
            novelty.get("public_release_audit", {}).get(
                "equivalent_role_match_count"
            )
            == 0,
        ]
    ):
        raise RuntimeError(
            "The bound local/public confirmatory seed-novelty audit is invalid."
        )
    return payload, hashes


def _build_confirmatory_preaccess_attestation(
    project_root: Path,
    output_root: Path,
    execution_identity: dict[str, object],
) -> dict[str, object]:
    try:
        output_relative = output_root.relative_to(project_root).as_posix()
    except ValueError as exc:
        raise RuntimeError(
            "The confirmatory output root must be inside the project workspace."
        ) from exc
    if (
        not output_relative.startswith("outputs/")
        or "202611" not in output_root.name
    ):
        raise RuntimeError(
            "The confirmatory output root must be under outputs/ and include "
            "the precommitted seed 202611 in its basename."
        )
    scenario = confirmatory_scenario()
    _, bound_hashes = _confirmatory_protocol_inputs(project_root, scenario)
    manifests_checked = 0
    prior_matching: list[str] = []
    for path in sorted(project_root.rglob("scenario_manifest.json")):
        if not path.is_file() or ".git" in path.parts:
            continue
        manifests_checked += 1
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Cannot audit prior scenario manifest for confirmatory novelty: {path}"
            ) from exc
        recorded = manifest.get("scenario")
        if isinstance(recorded, dict) and (
            recorded.get("scenario_id") == CONFIRMATORY_SCENARIO_ID
            or recorded.get("seed") == scenario.seed
        ):
            prior_matching.append(path.relative_to(project_root).as_posix())
    if prior_matching:
        raise RuntimeError(
            "The confirmatory scenario/master seed already exists in prior output manifests: "
            + ", ".join(prior_matching)
        )
    protocol_path = project_root / CONFIRMATORY_PROTOCOL_RELATIVE
    return {
        "schema_version": "confirmatory-preaccess-attestation-v1",
        "scenario_id": scenario.scenario_id,
        "scenario_seed": scenario.seed,
        "evidence_role": "independent_precommitted_confirmatory",
        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        "attested_at": datetime.now(timezone.utc).isoformat(),
        "output_root_project_relative": output_relative,
        "output_root_was_absent_before_launch": True,
        "prior_scenario_manifests_checked": manifests_checked,
        "prior_matching_scenario_manifest_count": 0,
        "scenario_seed_novelty_status": "PASS",
        "scenario_seed_novelty_scope": (
            "No prior scenario manifest used 202611 as its scenario/master seed; "
            "numeric offset seeds in other named roles are not claimed as novel."
        ),
        "inspection_status_at_launch": (
            "No confirmatory artifacts existed because the required output root was absent."
        ),
        "execution_commitment": (
            "The scenario will execute continuously without inspecting intermediate or "
            "final-period artifacts before scenario completion."
        ),
        "human_blinding_claim": "NOT_CLAIMED; process attestation and model-code access audit only",
        "protocol_project_relative": CONFIRMATORY_PROTOCOL_RELATIVE.as_posix(),
        "protocol_sha256": _sha256(protocol_path),
        "bound_input_sha256": bound_hashes,
        "execution_git_commit": execution_identity["git_commit"],
        "execution_git_tree": execution_identity["git_tree"],
        "execution_fingerprint_sha256": execution_identity["fingerprint_sha256"],
    }


def _confirmatory_protocol_binding(
    project_root: Path,
    context,
) -> dict[str, object]:
    scenario = context.scenario
    if scenario.scenario_id != CONFIRMATORY_SCENARIO_ID:
        raise RuntimeError("Confirmatory binding requested for the wrong scenario.")
    _, bound_hashes = _confirmatory_protocol_inputs(project_root, scenario)
    root = context.scenario_dir.parent
    attestation_path = root / CONFIRMATORY_ATTESTATION_NAME
    attestation = _read_json_if_exists(attestation_path)
    identity = _revision_execution_identity(project_root)
    protocol_path = project_root / CONFIRMATORY_PROTOCOL_RELATIVE
    checks = [
        attestation.get("schema_version") == "confirmatory-preaccess-attestation-v1",
        attestation.get("scenario_id") == scenario.scenario_id,
        attestation.get("scenario_seed") == scenario.seed,
        attestation.get("scenario_seed_novelty_status") == "PASS",
        attestation.get("output_root_was_absent_before_launch") is True,
        attestation.get("protocol_sha256") == _sha256(protocol_path),
        attestation.get("bound_input_sha256") == bound_hashes,
        attestation.get("execution_git_commit") == identity["git_commit"],
        attestation.get("execution_git_tree") == identity["git_tree"],
        attestation.get("execution_fingerprint_sha256")
        == identity["fingerprint_sha256"],
    ]
    if not all(checks):
        raise RuntimeError(
            "The confirmatory pre-access attestation or its bound inputs changed before model freeze."
        )
    return {
        "schema_version": "confirmatory-protocol-binding-v1",
        "scenario_id": scenario.scenario_id,
        "evidence_role": "independent_precommitted_confirmatory",
        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        "protocol_project_relative": CONFIRMATORY_PROTOCOL_RELATIVE.as_posix(),
        "protocol_sha256": _sha256(protocol_path),
        "preaccess_attestation_project_relative": CONFIRMATORY_ATTESTATION_NAME,
        "preaccess_attestation_sha256": _sha256(attestation_path),
        "execution_git_commit": identity["git_commit"],
        "execution_git_tree": identity["git_tree"],
        "execution_fingerprint_sha256": identity["fingerprint_sha256"],
        "bound_input_sha256": bound_hashes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument(
        "--scenario",
        action="append",
        default=[],
        help="Run only explicitly named scenario(s).",
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--reuse-generation-root",
        help=(
            "Reuse hash-verified generate/ stages from a prior campaign while "
            "rebuilding features, models, reports, readiness, and aggregates."
        ),
    )
    args = parser.parse_args(argv)

    output_root = Path(args.output_root).resolve()
    project_root = Path(args.project_root).resolve()
    reuse_generation_root = (
        Path(args.reuse_generation_root).resolve()
        if args.reuse_generation_root
        else None
    )
    if reuse_generation_root is not None and not reuse_generation_root.is_dir():
        parser.error(
            f"Historical generation-reuse root does not exist: {reuse_generation_root}"
        )
    output_root_was_absent = not output_root.exists()
    execution_identity = _revision_execution_identity(project_root)
    revision_scenarios = _revision_scenarios()
    all_scenarios = _all_scenarios()
    scenarios = list(revision_scenarios)
    selected_names = set(args.scenario)
    if selected_names:
        unknown = sorted(
            selected_names - {scenario.scenario_id for scenario in all_scenarios}
        )
        if unknown:
            parser.error(f"Unknown scenario(s): {unknown}")
        scenarios = [
            scenario for scenario in scenarios if scenario.scenario_id in selected_names
        ]
        scenarios = [
            scenario
            for scenario in all_scenarios
            if scenario.scenario_id in selected_names
        ]
    confirmatory_selected = any(
        scenario.scenario_id == CONFIRMATORY_SCENARIO_ID for scenario in scenarios
    )
    if confirmatory_selected:
        if reuse_generation_root is not None:
            parser.error(
                "The new confirmatory scenario cannot reuse historical generation."
            )
        if [scenario.scenario_id for scenario in scenarios] != [
            CONFIRMATORY_SCENARIO_ID
        ]:
            parser.error(
                "The confirmatory scenario must be the only selected scenario."
            )
        if not args.no_resume:
            parser.error(
                "The confirmatory scenario requires --no-resume for its initial execution."
            )
        if not output_root_was_absent:
            parser.error(
                "The confirmatory scenario requires a brand-new absent output root."
            )
        attestation = _build_confirmatory_preaccess_attestation(
            project_root,
            output_root,
            execution_identity,
        )
    else:
        attestation = None
    output_root.mkdir(parents=True, exist_ok=True)
    _write_or_verify_execution_identity(output_root, execution_identity)
    if attestation is not None:
        _write_json_atomic(
            output_root / CONFIRMATORY_ATTESTATION_NAME,
            attestation,
        )
    plan = {
        "schema_version": "revision-experiment-plan-v2",
        "execution_fingerprint_sha256": execution_identity["fingerprint_sha256"],
        "all_required_scenarios": [
            scenario.scenario_id for scenario in revision_scenarios
        ],
        "all_registered_scenarios": [
            scenario.scenario_id for scenario in all_scenarios
        ],
        "confirmatory_scenario": CONFIRMATORY_SCENARIO_ID,
        "confirmatory_pooling_policy": ("excluded_from_primary_multiseed_aggregate"),
        "selected_scenarios": [scenario.scenario_id for scenario in scenarios],
        "generation_reuse_source": (
            str(reuse_generation_root)
            if reuse_generation_root is not None
            else None
        ),
        "historical_evidence_role": (
            "corrected_historical_diagnostic_supporting"
            if reuse_generation_root is not None
            else None
        ),
        "selection_was_explicit_subset": bool(selected_names),
        "peak_memory_measurement_protocol": (
            "Run each --scenario invocation in a fresh Python process when reporting scenario-specific "
            "process high-water memory; a single multi-scenario process yields only a cumulative high-water mark."
        ),
        "scale_500k_1m_status": "NOT_RUN_BY_THIS_SCRIPT; NEVER CLAIM AS COMPLETED WITHOUT A SEPARATE MEASURED BENCHMARK",
    }
    _write_json_atomic(output_root / "orchestration_plan.json", plan)

    orchestrator = ResumableScenarioOrchestrator(output_root, resume=not args.no_resume)
    results = []
    for scenario in scenarios:
        stages = (
            _comparator_stage_specs(project_root, output_root)
            if (
                scenario.generator_mode == "marginal_comparator"
                and reuse_generation_root is None
            )
            else _stage_specs(
                project_root,
                reuse_generation_root=reuse_generation_root,
            )
        )
        results.append(orchestrator.run_scenario(scenario, stages))
    aggregation = (
        {
            "status": "NOT_APPLICABLE_CONFIRMATORY_NON_POOLED",
            "scenario_id": CONFIRMATORY_SCENARIO_ID,
            "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        }
        if confirmatory_selected
        else _aggregate_primary_if_complete(output_root)
    )
    historical_aggregation = (
        _aggregate_corrected_historical_if_complete(
            output_root,
            reuse_generation_root,
        )
        if reuse_generation_root is not None
        else {
            "status": "NOT_APPLICABLE_NO_HISTORICAL_GENERATION_REUSE",
        }
    )
    incomplete_required = [
        scenario.scenario_id
        for scenario in revision_scenarios
        if _read_json_if_exists(
            output_root / scenario.scenario_id / "scenario_completion.json"
        ).get("status")
        != "COMPLETE"
    ]
    completion_status = (
        "COMPLETE_ALL_REQUIRED_SCENARIOS"
        if not incomplete_required
        else "COMPLETE_SELECTED_SCOPE_ONLY"
    )
    _write_json_atomic(
        output_root / "orchestration_completion.json",
        {
            "status": completion_status,
            "selected_scope_status": "COMPLETE",
            "full_required_scope_status": (
                "COMPLETE" if not incomplete_required else "INCOMPLETE"
            ),
            "selected_scenarios": [scenario.scenario_id for scenario in scenarios],
            "missing_or_incomplete_required_scenarios": incomplete_required,
            "confirmatory_scope_status": (
                "COMPLETE" if confirmatory_selected else "NOT_SELECTED"
            ),
            "confirmatory_pooling_policy": (
                "excluded_from_primary_multiseed_aggregate"
            ),
            "scenarios": results,
            "primary_seed_aggregation": aggregation,
            "corrected_ten_scenario_aggregation": historical_aggregation,
        },
    )
    return 0


def _stage_specs(
    project_root: Path,
    *,
    reuse_generation_root: Path | None = None,
) -> list[StageSpec]:
    generation_base = GenerationConfig.from_yaml(
        project_root / "configs" / "manuscript_generation_v12.yaml"
    )
    ml_base = MLConfig.from_yaml(project_root / "configs" / "ml_manuscript_v12.yaml")
    validation_base = ValidationConfig.from_yaml(
        project_root / "configs" / "validation_config_v12.yaml"
    )
    execution_fingerprint = str(
        _revision_execution_identity(project_root)["fingerprint_sha256"]
    )

    def generate(context):
        _assert_execution_identity_unchanged(
            project_root,
            execution_fingerprint,
        )
        if reuse_generation_root is not None:
            source_scenario = reuse_generation_root / context.scenario.scenario_id
            reuse_record = _reuse_hash_valid_generation(
                source_scenario,
                context.staging_dir,
            )
            return {
                "generation_reuse": reuse_record,
                "historical_evidence_role": (
                    "corrected_historical_diagnostic_supporting"
                ),
                "output_size_bytes": _directory_size(context.staging_dir),
            }
        generation = replace(
            generation_base,
            n_patients=context.scenario.n_patients,
            n_episodes=context.scenario.n_episodes,
            seed=context.scenario.seed,
            output_dir=context.staging_dir,
        )
        fraud = replace(
            FraudConfig.from_yaml(_fraud_config_path(project_root, context.scenario)),
            seed=context.scenario.seed + 8,
            target_fraud_rate=context.scenario.requested_mutation_event_rate,
            target_requested_mutation_event_rate=context.scenario.requested_mutation_event_rate,
        )
        resolved_ml = replace(ml_base, random_seed=context.scenario.seed)
        canonical_generation_dir = context.scenario_dir / "generate"
        run_pipeline_from_generation_config(
            generation,
            project_root=project_root,
            fraud_config=fraud,
            ml_config=resolved_ml,
            validation_config=validation_base,
            canonical_output_dir=canonical_generation_dir,
            write_inventory=False,
        )
        published_generation = replace(generation, output_dir=canonical_generation_dir)
        return {
            "generation_config": published_generation.to_dict(),
            "fraud_config": fraud.to_dict(),
            "ml_config": resolved_ml.to_dict(),
            "validation_config": validation_base.to_dict(),
            "performance_report": _read_json_if_exists(
                context.staging_dir / "performance_report.json"
            ),
            "output_size_bytes": _directory_size(context.staging_dir),
        }

    def features(context):
        _assert_execution_identity_unchanged(
            project_root,
            execution_fingerprint,
        )
        source = context.completed_stage_dirs["generate"]
        outputs = FeatureMartBuilder(source, output_dir=context.staging_dir).build()
        return {
            "claim_rows": int(len(outputs["claim"])),
            "provider_rows": int(len(outputs["provider"])),
            "patient_rows": int(len(outputs["patient"])),
            "output_size_bytes": _directory_size(context.staging_dir),
        }

    def model(context):
        _assert_execution_identity_unchanged(
            project_root,
            execution_fingerprint,
        )
        feature_mart = (
            context.completed_stage_dirs["features"] / "feature_mart_claim_level.csv"
        )
        generation_config_path = (
            context.completed_stage_dirs["generate"] / "generation_config.yaml"
        )
        _validate_model_observation_contract(
            feature_mart,
            generation_config_path,
        )
        config = replace(ml_base, random_seed=context.scenario.seed)
        config.to_yaml(context.staging_dir / "resolved_ml_config.yaml")
        manifest = run_experiment(
            feature_mart,
            context.staging_dir,
            config,
            final_test_ledger_path=context.scenario_dir
            / "checkpoints"
            / "final_test_access.json",
            confirmatory_protocol_binding=(
                _confirmatory_protocol_binding(project_root, context)
                if context.scenario.scenario_id == CONFIRMATORY_SCENARIO_ID
                else None
            ),
            pre_final_access_validator=lambda: (
                _assert_execution_identity_unchanged(
                    project_root,
                    execution_fingerprint,
                )
            ),
        )
        temporal_contract = _validate_model_observation_contract(
            feature_mart,
            generation_config_path,
            split_manifest_path=context.staging_dir / "split_manifest.json",
        )
        return {
            "experiment_manifest": manifest,
            "observation_window_contract": temporal_contract,
            "output_size_bytes": _directory_size(context.staging_dir),
        }

    def report(context):
        _assert_execution_identity_unchanged(
            project_root,
            execution_fingerprint,
        )
        model_dir = context.completed_stage_dirs["model"]
        _copy_report_sources(model_dir, context.staging_dir)
        written = write_experiment_report_pngs(context.staging_dir)
        return {
            "figure_count": len(written),
            "figures": [path.name for path in written],
        }

    def readiness(context):
        _assert_execution_identity_unchanged(
            project_root,
            execution_fingerprint,
        )
        _copy_readiness_sources(
            context.completed_stage_dirs["generate"],
            context.completed_stage_dirs["features"],
            context.completed_stage_dirs["model"],
            context.staging_dir,
        )
        result = build_readiness_report(
            context.staging_dir,
            mode="manuscript",
            source_evidence_root=context.completed_stage_dirs["generate"],
        )
        if result.get("readiness_status") != "PASS":
            raise RuntimeError(
                "Manuscript readiness gate failed; see staged readiness artifacts."
            )
        return result

    return [
        StageSpec(
            "generate",
            generate,
            minimum_free_gb=25,
            command_description="run_pipeline_from_generation_config",
            input_fingerprint=execution_fingerprint,
            seed_offsets=PRIMARY_GENERATION_SEED_OFFSETS,
        ),
        StageSpec(
            "features",
            features,
            minimum_free_gb=10,
            command_description="FeatureMartBuilder.build",
            input_fingerprint=execution_fingerprint,
        ),
        StageSpec(
            "model",
            model,
            minimum_free_gb=10,
            command_description="v12 frozen temporal run_experiment",
            input_fingerprint=execution_fingerprint,
            seed_offsets=MODEL_SEED_OFFSETS,
            external_artifact_paths=("checkpoints/final_test_access.json",),
        ),
        StageSpec(
            "report",
            report,
            minimum_free_gb=1,
            command_description="write_experiment_report_pngs",
            input_fingerprint=execution_fingerprint,
        ),
        StageSpec(
            "readiness",
            readiness,
            minimum_free_gb=1,
            command_description="build_readiness_report(mode=manuscript)",
            input_fingerprint=execution_fingerprint,
        ),
    ]


def _bound_comparator_generation_config(
    project_root: Path,
    primary_generation: Path,
) -> GenerationConfig:
    project_generation = GenerationConfig.from_yaml(
        project_root / "configs" / "manuscript_generation_v12.yaml"
    )
    source_config_path = primary_generation / "generation_config.yaml"
    try:
        source_generation = GenerationConfig.from_yaml(source_config_path)
    except Exception as exc:
        raise RuntimeError(
            "The cryptographically bound primary generation configuration is unreadable."
        ) from exc
    if (
        source_generation.start_date != project_generation.start_date
        or source_generation.end_date != project_generation.end_date
    ):
        raise RuntimeError(
            "The bound primary generation observation window does not match the "
            "project v12 manuscript generation configuration."
        )
    return source_generation


def _comparator_stage_specs(project_root: Path, output_root: Path) -> list[StageSpec]:
    """Run the controlled marginal baseline through the identical fraud/ML protocol."""

    ml_base = MLConfig.from_yaml(project_root / "configs" / "ml_manuscript_v12.yaml")
    validation_base = ValidationConfig.from_yaml(
        project_root / "configs" / "validation_config_v12.yaml"
    )
    primary_binding = _validated_primary_source_binding(output_root)
    base_execution_fingerprint = str(
        _revision_execution_identity(project_root)["fingerprint_sha256"]
    )
    execution_fingerprint = _bound_fingerprint(
        base_execution_fingerprint,
        primary_binding,
    )
    primary_generation = output_root / "primary_seed_202604" / "generate"
    generation_base = _bound_comparator_generation_config(
        project_root,
        primary_generation,
    )

    def generate(context):
        _assert_execution_identity_unchanged(
            project_root,
            base_execution_fingerprint,
        )
        if _validated_primary_source_binding(output_root) != primary_binding:
            raise RuntimeError(
                "The bound primary comparator source changed after stage planning."
            )
        started = time.perf_counter()
        stage_times: dict[str, float] = {}
        temporary_clean = context.staging_dir / ".marginal-clean-source"
        stage_started = time.perf_counter()
        comparator_manifest = build_marginal_generator_baseline(
            primary_generation,
            temporary_clean,
            seed=context.scenario.seed + 90,
        )
        comparator_manifest["primary_source_binding"] = primary_binding
        for path in sorted(temporary_clean.iterdir()):
            if path.is_file():
                shutil.copy2(path, context.staging_dir / path.name)
        shutil.rmtree(temporary_clean)
        stage_times["marginal_relational_permutation"] = (
            time.perf_counter() - stage_started
        )

        stage_started = time.perf_counter()
        n_claims = _csv_row_count(context.staging_dir / "claims.csv")
        fraud = replace(
            FraudConfig.from_yaml(
                project_root / "configs" / "manuscript_fraud_v12.yaml"
            ),
            seed=context.scenario.seed + 8,
            target_fraud_rate=context.scenario.requested_mutation_event_rate,
            target_requested_mutation_event_rate=context.scenario.requested_mutation_event_rate,
        )
        FraudInjectionEngine(
            context.staging_dir,
            config=_fraud_injection_config_from_v2(
                fraud,
                n_claims,
                observation_start_date=generation_base.start_date,
                observation_end_date=generation_base.end_date,
            ),
        ).generate()
        target = context.staging_dir / "fraud_injected"
        clean_target = context.staging_dir / "clean"
        _propagate_generation_sidecars(
            context.staging_dir,
            destinations=[clean_target, target],
        )
        _enrich_v2_tables(target)
        _generate_provider_patient_edges(target)
        stage_times["identical_fraud_injection"] = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        canonical_generation_dir = context.scenario_dir / "generate"
        validation_clean = context.staging_dir / "validation_clean"
        _, _, clean_validation_manifest = ValidationEngine(
            context.staging_dir,
            target_dir=clean_target,
            output_dir=validation_clean,
            config=validation_base,
        ).generate()
        _canonicalize_validation_engine_manifest(
            validation_clean / "dataset_manifest.json",
            canonical_root=canonical_generation_dir,
            canonical_dataset_dir=canonical_generation_dir / "clean",
        )
        build_reference_fidelity_report(
            clean_target,
            project_root / "data",
            validation_clean / "reference_fidelity_report.csv",
            fast_mode=False,
            validation_config=validation_base,
        )
        build_validation_report(
            clean_target, validation_clean / "validation_report_v2.json"
        )

        validation_injected = context.staging_dir / "validation_injected"
        _, _, injected_validation_manifest = ValidationEngine(
            context.staging_dir,
            target_dir=target,
            output_dir=validation_injected,
            config=validation_base,
        ).generate()
        injected_validation_manifest = _canonicalize_validation_engine_manifest(
            validation_injected / "dataset_manifest.json",
            canonical_root=canonical_generation_dir,
            canonical_dataset_dir=canonical_generation_dir / "fraud_injected",
        )
        build_reference_fidelity_report(
            target,
            project_root / "data",
            validation_injected / "reference_fidelity_report.csv",
            fast_mode=False,
            validation_config=validation_base,
        )
        build_validation_report(
            target, validation_injected / "validation_report_v2.json"
        )
        _copy_validation_compatibility_artifacts(
            validation_injected, context.staging_dir
        )
        if (context.staging_dir / "reference_fidelity_report.csv").exists():
            shutil.copy2(
                context.staging_dir / "reference_fidelity_report.csv",
                context.staging_dir / "fidelity_report.csv",
            )
        stage_times["validation_and_reference_fidelity"] = (
            time.perf_counter() - stage_started
        )
        resolved_ml = replace(ml_base, random_seed=context.scenario.seed)
        upstream_fraud_gate = _write_upstream_fraud_gate(
            output_dir=context.staging_dir,
            target_dir=target,
            fraud_config=fraud,
        )
        validation_scope_gate = _write_validation_scope_evidence(
            output_dir=context.staging_dir,
            clean_target_dir=clean_target,
            clean_validation_dir=validation_clean,
            injected_target_dir=target,
            injected_validation_dir=validation_injected,
            validation_config=validation_base,
            injection_enabled=True,
            upstream_fraud_gate=upstream_fraud_gate,
        )
        (context.staging_dir / "comparator_source_binding.json").write_text(
            json.dumps(primary_binding, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (context.staging_dir / "marginal_generator_manifest.json").write_text(
            json.dumps(comparator_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        performance = {
            "schema_version": "comparator-performance-v1",
            "measurement_scope": "marginal baseline construction, fraud injection, and validation",
            "total_runtime_seconds": time.perf_counter() - started,
            "process_lifetime_peak_memory_mb_at_stage_end": _peak_memory_mb(),
            "peak_memory_measurement_scope": (
                "process-lifetime high-water mark; comparator-specific only when this scenario runs "
                "in a fresh process"
            ),
            "stage_runtime_seconds": stage_times,
            "output_size_bytes": _directory_size(context.staging_dir),
        }
        (context.staging_dir / "performance_report.json").write_text(
            json.dumps(performance, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        generation_config = replace(
            generation_base,
            n_patients=context.scenario.n_patients,
            n_episodes=context.scenario.n_episodes,
            seed=context.scenario.seed,
            output_dir=canonical_generation_dir,
        )
        _write_lineage_artifacts(
            output_dir=context.staging_dir,
            target_dir=target,
            data_dir=project_root / "data",
            generation_config=generation_config,
            fraud_config=fraud,
            ml_config=resolved_ml,
            validation_config=validation_base,
            validation_manifest=injected_validation_manifest,
            validation_scope_gate=validation_scope_gate,
            performance_report=performance,
        )
        return {
            "comparator_manifest": comparator_manifest,
            "fraud_config": fraud.to_dict(),
            "performance_report": performance,
            "source_primary_scenario": "primary_seed_202604",
            "primary_source_binding": primary_binding,
            "downstream_protocol_difference_from_primary": "none; clean and injected validation views remain separate",
        }

    def features(context):
        _assert_execution_identity_unchanged(
            project_root,
            base_execution_fingerprint,
        )
        source = context.completed_stage_dirs["generate"]
        outputs = FeatureMartBuilder(source, output_dir=context.staging_dir).build()
        return {
            "claim_rows": int(len(outputs["claim"])),
            "provider_rows": int(len(outputs["provider"])),
            "patient_rows": int(len(outputs["patient"])),
            "output_size_bytes": _directory_size(context.staging_dir),
        }

    def model(context):
        _assert_execution_identity_unchanged(
            project_root,
            base_execution_fingerprint,
        )
        feature_mart = (
            context.completed_stage_dirs["features"] / "feature_mart_claim_level.csv"
        )
        generation_config_path = (
            context.completed_stage_dirs["generate"] / "generation_config.yaml"
        )
        _validate_model_observation_contract(
            feature_mart,
            generation_config_path,
        )
        config = replace(ml_base, random_seed=context.scenario.seed)
        config.to_yaml(context.staging_dir / "resolved_ml_config.yaml")
        manifest = run_experiment(
            feature_mart,
            context.staging_dir,
            config,
            final_test_ledger_path=context.scenario_dir
            / "checkpoints"
            / "final_test_access.json",
            pre_final_access_validator=lambda: (
                _assert_execution_identity_unchanged(
                    project_root,
                    base_execution_fingerprint,
                )
            ),
        )
        temporal_contract = _validate_model_observation_contract(
            feature_mart,
            generation_config_path,
            split_manifest_path=context.staging_dir / "split_manifest.json",
        )
        return {
            "experiment_manifest": manifest,
            "observation_window_contract": temporal_contract,
            "output_size_bytes": _directory_size(context.staging_dir),
        }

    def report(context):
        _assert_execution_identity_unchanged(
            project_root,
            base_execution_fingerprint,
        )
        model_dir = context.completed_stage_dirs["model"]
        _copy_report_sources(model_dir, context.staging_dir)
        written = write_experiment_report_pngs(context.staging_dir)
        return {
            "figure_count": len(written),
            "figures": [path.name for path in written],
        }

    def readiness(context):
        _assert_execution_identity_unchanged(
            project_root,
            base_execution_fingerprint,
        )
        _copy_readiness_sources(
            context.completed_stage_dirs["generate"],
            context.completed_stage_dirs["features"],
            context.completed_stage_dirs["model"],
            context.staging_dir,
        )
        result = build_readiness_report(
            context.staging_dir,
            mode="manuscript",
            source_evidence_root=context.completed_stage_dirs["generate"],
        )
        if result.get("readiness_status") != "PASS":
            raise RuntimeError(
                "Comparator manuscript readiness gate failed; see staged artifacts."
            )
        return result

    return [
        StageSpec(
            "generate",
            generate,
            minimum_free_gb=25,
            command_description="clinically stratified marginal comparator plus identical fraud protocol",
            input_fingerprint=execution_fingerprint,
            seed_offsets=COMPARATOR_GENERATION_SEED_OFFSETS,
        ),
        StageSpec(
            "features",
            features,
            minimum_free_gb=10,
            command_description="FeatureMartBuilder.build",
            input_fingerprint=execution_fingerprint,
        ),
        StageSpec(
            "model",
            model,
            minimum_free_gb=10,
            command_description="identical v12 frozen temporal run_experiment",
            input_fingerprint=execution_fingerprint,
            seed_offsets=MODEL_SEED_OFFSETS,
            external_artifact_paths=("checkpoints/final_test_access.json",),
        ),
        StageSpec(
            "report",
            report,
            minimum_free_gb=1,
            command_description="write_experiment_report_pngs",
            input_fingerprint=execution_fingerprint,
        ),
        StageSpec(
            "readiness",
            readiness,
            minimum_free_gb=1,
            command_description="build_readiness_report(mode=manuscript)",
            input_fingerprint=execution_fingerprint,
        ),
    ]


def _fraud_config_path(project_root: Path, scenario: ScenarioSpec) -> Path:
    if scenario.generator_mode == "harder_challenge":
        return project_root / "configs" / "revision_fraud_challenge.yaml"
    if scenario.generator_mode == "legacy":
        return project_root / "configs" / "revision_fraud_legacy_compatible.yaml"
    if abs(scenario.requested_mutation_event_rate - 0.01) < 1e-12:
        return project_root / "configs" / "revision_fraud_rate_01.yaml"
    if abs(scenario.requested_mutation_event_rate - 0.05) < 1e-12:
        return project_root / "configs" / "revision_fraud_rate_05.yaml"
    return project_root / "configs" / "manuscript_fraud_v12.yaml"


def _legacy_scenario() -> ScenarioSpec:
    return ScenarioSpec(
        "legacy_compatible_seed_202604",
        seed=202604,
        n_patients=50_000,
        n_episodes=150_000,
        requested_mutation_event_rate=0.03,
        composition_id="equal_allocation",
        generator_mode="legacy",
        metadata={
            "required_for_legacy_reproducibility": True,
            "primary_evidence": False,
        },
    )


def _marginal_comparator_scenario() -> ScenarioSpec:
    return ScenarioSpec(
        "marginal_comparator_seed_202604",
        seed=202604,
        n_patients=50_000,
        n_episodes=150_000,
        requested_mutation_event_rate=0.03,
        composition_id="equal_allocation",
        generator_mode="marginal_comparator",
        metadata={
            "required_for_manuscript": True,
            "clean_source_scenario": "primary_seed_202604",
            "comparison_contract": "same schema, fraud scenario, features, temporal ML protocol, and metrics",
        },
    )


def _revision_scenarios() -> list[ScenarioSpec]:
    return [
        *primary_seed_scenarios(),
        *sensitivity_scenarios(),
        _legacy_scenario(),
        _marginal_comparator_scenario(),
    ]


def _all_scenarios() -> list[ScenarioSpec]:
    return [*_revision_scenarios(), confirmatory_scenario()]


def _aggregate_primary_if_complete(output_root: Path) -> dict[str, object]:
    primary_dirs = [
        output_root / scenario.scenario_id for scenario in primary_seed_scenarios()
    ]
    incomplete = [
        directory.name
        for directory in primary_dirs
        if _read_json_if_exists(directory / "scenario_completion.json").get("status")
        != "COMPLETE"
    ]
    status_path = output_root / "primary_seed_aggregation_status.json"
    if incomplete:
        status = {
            "status": "NOT_RUN_INCOMPLETE_INPUTS",
            "missing_or_incomplete_scenarios": incomplete,
        }
        _write_json_atomic(status_path, status)
        return status
    aggregate_dir = output_root / "aggregate_primary"
    manifest_path = aggregate_dir / "multi_seed_manifest.json"
    if manifest_path.is_file():
        manifest = _read_json_if_exists(manifest_path)
        if manifest.get("status") != "COMPLETE":
            raise RuntimeError(f"Existing aggregate is not COMPLETE: {manifest_path}")
        validate_aggregate_source_hashes(manifest, primary_dirs)
        validate_aggregate_artifacts(manifest, aggregate_dir)
        return {**manifest, "resume_status": "REUSED_EXISTING_COMPLETE_AGGREGATE"}
    manifest = aggregate_primary_seed_results(primary_dirs, aggregate_dir)
    _write_json_atomic(status_path, manifest)
    return manifest


def _aggregate_corrected_historical_if_complete(
    output_root: Path,
    old_root: Path,
) -> dict[str, object]:
    """Aggregate exactly the ten predeclared corrected historical scenarios."""

    scenario_dirs = [
        output_root / scenario_id
        for scenario_id in CORRECTED_HISTORICAL_SCENARIO_IDS
    ]
    incomplete = [
        directory.name
        for directory in scenario_dirs
        if _read_json_if_exists(directory / "scenario_completion.json").get(
            "status"
        )
        != "COMPLETE"
    ]
    status_path = output_root / "corrected_historical_aggregation_status.json"
    if incomplete:
        status = {
            "status": "NOT_RUN_INCOMPLETE_INPUTS",
            "required_scenario_count": len(CORRECTED_HISTORICAL_SCENARIO_IDS),
            "missing_or_incomplete_scenarios": incomplete,
        }
        _write_json_atomic(status_path, status)
        return status

    aggregate_dir = output_root / "aggregate_corrected_historical"
    manifest_path = aggregate_dir / "ten_scenario_corrected_manifest.json"
    if manifest_path.is_file():
        manifest = _read_json_if_exists(manifest_path)
        if manifest.get("status") != "COMPLETE":
            raise RuntimeError(
                f"Existing corrected historical aggregate is not COMPLETE: "
                f"{manifest_path}"
            )
        validate_aggregate_source_hashes(manifest, scenario_dirs)
        validate_aggregate_artifacts(manifest, aggregate_dir)
        declared_reuse = manifest.get(
            "source_generation_reuse_manifest_sha256"
        )
        current_reuse = {
            scenario_id: _sha256(
                output_root
                / scenario_id
                / "generate"
                / "historical_generation_reuse_manifest.json"
            )
            for scenario_id in CORRECTED_HISTORICAL_SCENARIO_IDS
        }
        if declared_reuse != current_reuse:
            raise RuntimeError(
                "Corrected historical aggregate generation-reuse hashes are "
                "stale or incomplete."
            )
        return {
            **manifest,
            "resume_status": "REUSED_EXISTING_COMPLETE_AGGREGATE",
        }
    manifest = aggregate_corrected_historical_scenarios(
        output_root,
        old_root,
        aggregate_dir,
    )
    _write_json_atomic(status_path, manifest)
    return manifest


def _copy_report_sources(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.glob("*.csv"):
        shutil.copy2(path, destination / path.name)


def _reuse_hash_valid_generation(
    source_scenario_dir: Path,
    destination: Path,
) -> dict[str, object]:
    """Clone only a checkpoint-verified historical generation stage."""

    source_generation = source_scenario_dir / "generate"
    checkpoint_path = source_scenario_dir / "checkpoints" / "generate.json"
    completion_path = source_scenario_dir / "scenario_completion.json"
    checkpoint = _read_json_if_exists(checkpoint_path)
    completion = _read_json_if_exists(completion_path)
    if (
        not source_generation.is_dir()
        or checkpoint.get("status") != "COMPLETE"
        or checkpoint.get("stage") != "generate"
        or checkpoint.get("scenario_id") != source_scenario_dir.name
        or completion.get("status") != "COMPLETE"
    ):
        raise RuntimeError(
            "Historical generation reuse requires a COMPLETE source scenario "
            f"and generate checkpoint: {source_scenario_dir}"
        )
    declared_checkpoint_hash = (
        completion.get("stage_checkpoint_sha256", {}).get("generate")
        if isinstance(completion.get("stage_checkpoint_sha256"), dict)
        else None
    )
    if declared_checkpoint_hash != _sha256(checkpoint_path):
        raise RuntimeError(
            f"Historical source generate checkpoint hash is stale: {checkpoint_path}"
        )
    output_hashes = checkpoint.get("output_hashes")
    if not isinstance(output_hashes, dict) or not output_hashes:
        raise RuntimeError(
            f"Historical source generate checkpoint lacks output hashes: {checkpoint_path}"
        )
    normalized_output_hashes = {
        str(key): str(value)
        for key, value in sorted(output_hashes.items())
    }
    for raw_relative, raw_digest in sorted(output_hashes.items()):
        relative = Path(str(raw_relative))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(
                f"Unsafe historical generation artifact path: {raw_relative}"
            )
        path = source_generation / relative
        if not path.is_file() or _sha256(path) != str(raw_digest):
            raise RuntimeError(
                "Historical generation source is missing or hash-invalid: "
                f"{source_scenario_dir.name}/{relative.as_posix()}"
            )
    actual_source_tree = _tree_hashes(source_generation)
    if actual_source_tree != normalized_output_hashes:
        raise RuntimeError(
            "Historical generation source tree contains undeclared, missing, "
            f"or stale files: {source_generation}"
        )

    clone = subprocess.run(
        ["cp", "-cR", f"{source_generation}/.", str(destination)],
        check=False,
        capture_output=True,
        text=True,
    )
    if clone.returncode != 0:
        raise RuntimeError(
            "Copy-on-write historical generation clone failed: "
            + (clone.stderr.strip() or clone.stdout.strip())
        )
    if _tree_hashes(destination) != normalized_output_hashes:
        raise RuntimeError(
            "Cloned historical generation tree does not exactly preserve the "
            "checkpoint-declared source tree."
        )
    hash_set_sha256 = hashlib.sha256(
        json.dumps(
            normalized_output_hashes,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    record = {
        "schema_version": "historical-generation-reuse-v1",
        "status": "PASS",
        "evidence_role": "corrected_historical_diagnostic_supporting",
        "source_scenario_dir": str(source_scenario_dir.resolve()),
        "source_generate_checkpoint_sha256": _sha256(checkpoint_path),
        "source_scenario_completion_sha256": _sha256(completion_path),
        "verified_source_artifact_count": len(output_hashes),
        "source_output_hash_set_sha256": hash_set_sha256,
        "copy_mode": "apfs_clone_copy",
        "downstream_reuse_permitted": False,
        "rebuild_scope": (
            "features,lineage,categorical_provenance,model_selection,"
            "calibration,thresholds,final_diagnostic_evaluation,report,readiness"
        ),
    }
    _write_json_atomic(
        destination / "historical_generation_reuse_manifest.json",
        record,
    )
    return record


def _copy_readiness_sources(
    generation: Path, features: Path, model: Path, destination: Path
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for scope in ["validation_clean", "validation_injected"]:
        source_scope = generation / scope
        if source_scope.is_dir():
            shutil.copytree(source_scope, destination / scope, dirs_exist_ok=True)
    for name in [
        "validation_scope_manifest.json",
        "validation_scope_gate.json",
        "upstream_fraud_gate.json",
        "manifest.json",
        "generation_config.yaml",
        "fraud_config.yaml",
        "ml_config.yaml",
        "validation_config.yaml",
    ]:
        source = generation / name
        if source.is_file():
            shutil.copy2(source, destination / name)
    for pattern in [
        "*validation*.csv",
        "*fidelity*.csv",
        "privacy*.csv",
        "provider_linkage*.csv",
        "provider_linkage*.json",
        "*simulation_assumptions.json",
        "fraud_*.csv",
        "fraud_*.json",
    ]:
        for path in generation.glob(pattern):
            shutil.copy2(path, destination / path.name)
    fraud_target = generation / "fraud_injected"
    if fraud_target.exists():
        target = destination / "fraud_injected"
        target.mkdir(exist_ok=True)
        for pattern in [
            "fraud_*.csv",
            "fraud_*.json",
            "*validation*.csv",
            "privacy*.csv",
            "provider_linkage*.csv",
            "provider_linkage*.json",
            "*simulation_assumptions.json",
        ]:
            for path in fraud_target.glob(pattern):
                shutil.copy2(path, target / path.name)
    for path in features.glob("*"):
        if path.is_file() and path.suffix.lower() in {".csv", ".json", ".yaml"}:
            shutil.copy2(path, destination / path.name)
    ml_target = destination / "ml"
    ml_target.mkdir(exist_ok=True)
    for path in model.glob("*"):
        if path.is_file() and path.suffix.lower() in {".csv", ".json", ".yaml", ".pkl"}:
            shutil.copy2(path, ml_target / path.name)


def _revision_execution_identity(project_root: Path) -> dict[str, object]:
    """Hash every code, configuration, and public-reference input used by v12."""

    project_root = Path(project_root).resolve()
    status = subprocess.run(
        [
            "git",
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if status.returncode != 0 or status.stdout.strip():
        raise RuntimeError(
            "Revision execution requires a completely clean, committed Git working tree: "
            f"{status.stdout.strip() or status.stderr.strip()}"
        )
    paths: set[Path] = set()
    for directory in [
        project_root / "src",
        project_root / "configs",
        project_root / "data",
        project_root / "scripts",
        project_root / "tests",
    ]:
        if directory.exists():
            paths.update(
                path
                for path in directory.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix.lower() not in {".pyc", ".pyo"}
                and path.name != ".DS_Store"
            )
    for relative in [
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
    ]:
        path = project_root / relative
        if path.is_file():
            paths.add(path)

    file_hashes = {
        str(path.relative_to(project_root)): _sha256(path) for path in sorted(paths)
    }
    packages = [
        "numpy",
        "pandas",
        "pyarrow",
        "PyYAML",
        "scikit-learn",
        "scipy",
        "matplotlib",
        "networkx",
        "xgboost",
        "lightgbm",
        "catboost",
        "joblib",
        "psutil",
        "pypdf",
    ]
    dependency_versions: dict[str, str] = {}
    for package in packages:
        try:
            dependency_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependency_versions[package] = "NOT_INSTALLED"
    installed_distribution_versions = {
        str(distribution.metadata.get("Name", "")).strip(): str(distribution.version)
        for distribution in importlib.metadata.distributions()
        if str(distribution.metadata.get("Name", "")).strip()
    }
    installed_distribution_versions = dict(
        sorted(installed_distribution_versions.items())
    )
    identity: dict[str, object] = {
        "schema_version": "revision-execution-identity-v2",
        "git_commit": _git_revision(project_root, "HEAD"),
        "git_tree": _git_revision(project_root, "HEAD^{tree}"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": dependency_versions,
        "installed_distribution_versions": installed_distribution_versions,
        "input_file_sha256": file_hashes,
    }
    canonical = json.dumps(
        identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    identity["fingerprint_sha256"] = hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()
    return identity


def _git_revision(project_root: Path, revision: str) -> str:
    result = subprocess.run(
        ["git", "rev-parse", revision],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else "UNAVAILABLE"


def _write_or_verify_execution_identity(
    output_root: Path, identity: dict[str, object]
) -> None:
    path = output_root / "execution_identity.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != identity:
            raise RuntimeError(
                "The revision output root was created with different code, configuration, reference data, "
                "Python, or dependency versions. Use a new revision run directory instead of mixing evidence."
            )
        return
    _write_json_atomic(path, identity)


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _read_json_if_exists(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _validated_primary_source_binding(output_root: Path) -> dict[str, object]:
    scenario_dir = output_root / "primary_seed_202604"
    completion_path = scenario_dir / "scenario_completion.json"
    completion = _read_json_if_exists(completion_path)
    if completion.get("status") != "COMPLETE":
        raise FileNotFoundError(
            "The marginal comparator requires a complete primary_seed_202604 scenario as its clean source."
        )
    checkpoint_path = scenario_dir / "checkpoints" / "generate.json"
    checkpoint = _read_json_if_exists(checkpoint_path)
    generation_dir = scenario_dir / "generate"
    if checkpoint.get("status") != "COMPLETE" or not generation_dir.is_dir():
        raise RuntimeError("The primary generation checkpoint/source is not complete.")
    actual_tree = _tree_hashes(generation_dir)
    declared_tree = checkpoint.get("output_hashes", {})
    if actual_tree != declared_tree:
        raise RuntimeError(
            "The primary generation tree no longer matches its checkpoint hashes."
        )
    completion_checkpoint_hashes = completion.get("stage_checkpoint_sha256", {})
    if not isinstance(completion_checkpoint_hashes, dict) or str(
        completion_checkpoint_hashes.get("generate", "")
    ) != _sha256(checkpoint_path):
        raise RuntimeError(
            "The primary completion does not bind the current generation checkpoint."
        )
    required_clean_tables = [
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
    table_hashes: dict[str, str] = {}
    for name in required_clean_tables:
        path = generation_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Primary comparator source is missing {name}")
        table_hashes[name] = _sha256(path)
    tree_canonical = json.dumps(actual_tree, sort_keys=True, separators=(",", ":"))
    return {
        "scenario_id": "primary_seed_202604",
        "scenario_completion_sha256": _sha256(completion_path),
        "generate_checkpoint_sha256": _sha256(checkpoint_path),
        "generate_tree_sha256": hashlib.sha256(
            tree_canonical.encode("utf-8")
        ).hexdigest(),
        "clean_source_table_sha256": table_hashes,
    }


def _assert_execution_identity_unchanged(
    project_root: Path,
    expected_fingerprint: str,
) -> None:
    """Recompute the full committed input identity at a stage/final-access boundary."""

    current = _revision_execution_identity(project_root)
    if current.get("fingerprint_sha256") != str(expected_fingerprint):
        raise RuntimeError(
            "Revision execution inputs changed after launch; refusing to "
            "continue or reserve final-test access."
        )


def _bound_fingerprint(execution_fingerprint: str, binding: dict[str, object]) -> str:
    canonical = json.dumps(
        {"execution_fingerprint": execution_fingerprint, "source_binding": binding},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _tree_hashes(path: Path) -> dict[str, str]:
    return {
        item.relative_to(path).as_posix(): _sha256(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _csv_row_count(path: Path) -> int:
    with path.open("rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
