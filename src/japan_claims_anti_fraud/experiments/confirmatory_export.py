"""Validate and export aggregate-only evidence for the precommitted confirmation."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.ml.metric_contract import (
    MetricResolutionError,
    metric_unit,
    resolve_metric_column,
    validate_selection_metric_frame,
)


SCENARIO_ID = "confirmatory_seed_202611"
EVIDENCE_ROLE = "independent_precommitted_confirmatory"
POOLING_POLICY = "excluded_from_primary_multiseed_aggregate"
PUBLIC_FINAL_SCOPE = "precommitted_new_seed_single_access_final_interval"
PR_AUC_DEFINITION = "sklearn_average_precision_score_non_interpolated"
STAGE_ORDER = ("generate", "features", "model", "report", "readiness")
MODEL_COMPARISON_COLUMNS = (
    "model",
    "selection_metric",
    "selection_metric_unit",
    "selection_mean",
    "selection_std",
    "outer_folds",
    "mean_pr_auc",
    "std_pr_auc",
    "selection_objective_requested",
    "evaluation_scope",
    "fraud_amount_recovered_at_1pct",
)
TOP_K_COLUMNS = (
    "model",
    "k",
    "reviewed_claims",
    "precision_at_k",
    "recall_at_k",
    "f1_at_k",
    "lift_at_k",
    "fraud_amount_recovered_at_k",
    "false_positives_at_k",
    "expected_investigation_value_at_k",
    "cost_sensitive_utility_at_k",
    "evaluation_scope",
)
THRESHOLD_COLUMNS = (
    "threshold_strategy",
    "threshold",
    "selected_for_operation",
    "derived_on",
    "investigation_cost_yen",
    "false_positive_penalty_yen",
    "evaluation_scope",
    "true_positives",
    "false_positives",
    "true_negatives",
    "false_negatives",
    "precision",
    "recall",
    "fraud_amount_recovered_yen",
)
CALIBRATION_COLUMNS = (
    "bin",
    "mean_predicted_probability",
    "observed_fraction",
    "count",
    "evaluation_scope",
)
FOLD_METRIC_COLUMNS = (
    "outer_fold",
    "model",
    "best_params",
    "inner_best_value",
    "roc_auc",
    "pr_auc",
    "brier_score",
    "ece",
    "fraud_amount_recovered_at_1pct",
    "precision_at_1pct",
    "train_rows",
    "validation_rows",
    "train_start_date",
    "train_end_date",
    "validation_start_date",
    "validation_end_date",
    "provider_train_validation_overlap",
    "patient_train_validation_overlap",
    "provider_disjoint_guard_applied",
    "evaluation_scope",
)


class ConfirmatoryEvidenceError(ValueError):
    """Raised when confirmatory evidence is incomplete, stale, or inconsistent."""


def export_confirmatory_evidence(
    project_root: str | Path,
    output_root: str | Path,
    destination: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, object]:
    """Write a deterministic aggregate-only projection of one completed run."""

    project_root = Path(project_root).resolve()
    output_root = Path(output_root).resolve()
    destination = Path(destination).resolve()
    protocol_path = project_root / "configs" / "confirmatory_protocol_202611.yaml"
    scenario_dir = output_root / SCENARIO_ID

    identity = _read_json(output_root / "execution_identity.json")
    attestation_path = output_root / "confirmatory_preaccess_attestation.json"
    attestation = _read_json(attestation_path)
    plan = _read_json(output_root / "orchestration_plan.json")
    completion = _read_json(output_root / "orchestration_completion.json")
    scenario_manifest = _read_json(scenario_dir / "scenario_manifest.json")
    scenario_completion = _read_json(scenario_dir / "scenario_completion.json")
    _validate_root_contract(
        identity,
        attestation,
        plan,
        completion,
        scenario_manifest,
        scenario_completion,
        protocol_path,
    )

    checkpoints = {
        stage: _read_json(scenario_dir / "checkpoints" / f"{stage}.json")
        for stage in STAGE_ORDER
    }
    _validate_checkpoints(
        scenario_dir,
        scenario_manifest,
        scenario_completion,
        checkpoints,
        str(identity["fingerprint_sha256"]),
    )

    model_dir = scenario_dir / "model"
    generation_manifest_path = scenario_dir / "generate" / "manifest.json"
    freeze_path = model_dir / "frozen_policy.json"
    mirror_path = model_dir / "final_test_access.json"
    ledger_path = scenario_dir / "checkpoints" / "final_test_access.json"
    experiment_path = model_dir / "experiment_manifest.json"
    freeze = _read_json(freeze_path)
    mirror = _read_json(mirror_path)
    ledger = _read_json(ledger_path)
    experiment = _read_json(experiment_path)
    generation_manifest = _read_json(generation_manifest_path)
    generation_run_id = str(generation_manifest.get("run_id", "")).strip()
    model_experiment_id = str(experiment.get("experiment_id", "")).strip()
    if not generation_run_id or not model_experiment_id:
        raise ConfirmatoryEvidenceError(
            "Confirmatory generation/model run IDs are incomplete."
        )
    combined_run_id = f"{generation_run_id}:{model_experiment_id}"
    binding = _validate_freeze_and_access(
        identity,
        attestation_path,
        protocol_path,
        freeze_path,
        freeze,
        mirror_path,
        mirror,
        ledger_path,
        ledger,
        experiment,
    )
    selection_metric, selection_metric_unit = (
        _validate_metric_and_feature_contract(
            model_dir,
            freeze=freeze,
            ledger=ledger,
            experiment=experiment,
        )
    )

    metrics_path = model_dir / "metrics_summary.csv"
    bootstrap_path = model_dir / "bootstrap_confidence_intervals.csv"
    top_k_path = model_dir / "top_k_metrics.csv"
    threshold_path = model_dir / "threshold_metrics.csv"
    model_comparison_path = model_dir / "model_comparison.csv"
    calibration_curve_path = model_dir / "calibration_curve.csv"
    final_partition_path = model_dir / "final_test_partition_evidence.json"
    metrics = _one_row(metrics_path, "final metrics")
    bootstrap = _one_row(
        bootstrap_path,
        "PR-AUC bootstrap interval",
        query=lambda frame: frame.loc[frame["metric"].astype(str).eq("pr_auc")],
    )
    top_one = _one_row(
        top_k_path,
        "top-1% metrics",
        query=lambda frame: frame.loc[
            pd.to_numeric(frame["k"], errors="coerce").sub(0.01).abs().lt(1e-12)
        ],
    )
    operating = _one_row(
        threshold_path,
        "selected operating threshold",
        query=lambda frame: frame.loc[
            frame["selected_for_operation"].map(_strict_bool)
        ],
    )
    final_partition = _read_json(final_partition_path).get("partition")
    if not isinstance(final_partition, dict):
        raise ConfirmatoryEvidenceError(
            "The final partition evidence lacks a partition mapping."
        )
    raw_scope = "untouched_final_temporal_interval"
    if any(
        str(row.get("evaluation_scope")) != raw_scope
        for row in [metrics, bootstrap, top_one, operating]
    ):
        raise ConfirmatoryEvidenceError(
            "Confirmatory final metrics have an unexpected raw evaluation scope."
        )
    if (
        int(final_partition.get("rows", -1)) != int(freeze.get("final_test_rows", -2))
        or final_partition.get("date_min") != freeze.get("final_test_start")
        or final_partition.get("date_max") != freeze.get("final_test_end")
        or final_partition.get("label_status") != "AVAILABLE"
    ):
        raise ConfirmatoryEvidenceError(
            "The opened final-partition evidence does not reconcile with the freeze."
        )

    stage_runtime = sum(
        float(checkpoints[stage]["runtime_seconds"]) for stage in STAGE_ORDER
    )
    result = {
        "scenario_id": SCENARIO_ID,
        "evidence_role": EVIDENCE_ROLE,
        "pooling_policy": POOLING_POLICY,
        "scenario_seed": 202611,
        "generation_run_id": generation_run_id,
        "model_experiment_id": model_experiment_id,
        "combined_run_id": combined_run_id,
        "n_patients": 50_000,
        "n_episodes": 150_000,
        "requested_mutation_event_rate": 0.03,
        "code_commit": identity["git_commit"],
        "git_tree": identity["git_tree"],
        "execution_fingerprint_sha256": identity["fingerprint_sha256"],
        "protocol_sha256": binding["protocol_sha256"],
        "preaccess_attestation_sha256": binding["preaccess_attestation_sha256"],
        "freeze_sha256": _sha256(freeze_path),
        "final_test_access_ledger_sha256": _sha256(ledger_path),
        "selected_model": freeze["selected_model"],
        "selection_metric": selection_metric,
        "selection_metric_unit": selection_metric_unit,
        "selection_value_development_nested_cv": freeze[
            "selection_value_development_nested_cv"
        ],
        "final_test_start": freeze["final_test_start"],
        "final_test_end": freeze["final_test_end"],
        "final_test_rows": int(final_partition["rows"]),
        "final_test_positives": int(final_partition["positives"]),
        "final_test_prevalence": float(final_partition["prevalence"]),
        "pr_auc_definition": PR_AUC_DEFINITION,
        "pr_auc": _finite_float(metrics["pr_auc"], "pr_auc"),
        "pr_auc_ci_low": _finite_float(bootstrap["ci_low"], "pr_auc_ci_low"),
        "pr_auc_ci_high": _finite_float(bootstrap["ci_high"], "pr_auc_ci_high"),
        "roc_auc": _finite_float(metrics["roc_auc"], "roc_auc"),
        "brier_score": _finite_float(metrics["brier_score"], "brier_score"),
        "ece": _finite_float(metrics["ece"], "ece"),
        "top_1pct_reviewed_claims": int(top_one["reviewed_claims"]),
        "top_1pct_precision": _finite_float(
            top_one["precision_at_k"], "top_1pct_precision"
        ),
        "top_1pct_recall": _finite_float(top_one["recall_at_k"], "top_1pct_recall"),
        "top_1pct_false_positives": int(top_one["false_positives_at_k"]),
        "top_1pct_fraud_amount_recovered_yen": _finite_float(
            top_one["fraud_amount_recovered_at_k"],
            "top_1pct_fraud_amount_recovered_yen",
        ),
        "top_1pct_cost_sensitive_utility_yen": _finite_float(
            top_one["cost_sensitive_utility_at_k"],
            "top_1pct_cost_sensitive_utility_yen",
        ),
        "operating_threshold_strategy": str(operating["threshold_strategy"]),
        "operating_threshold": _finite_float(
            operating["threshold"], "operating_threshold"
        ),
        "operating_precision": _finite_float(
            operating["precision"], "operating_precision"
        ),
        "operating_recall": _finite_float(operating["recall"], "operating_recall"),
        "operating_false_positives": int(operating["false_positives"]),
        "operating_fraud_amount_recovered_yen": _finite_float(
            operating["fraud_amount_recovered_yen"],
            "operating_fraud_amount_recovered_yen",
        ),
        "evaluation_scope": PUBLIC_FINAL_SCOPE,
        "access_limit": 1,
        "access_count": 1,
        "frozen_at": freeze["frozen_at"],
        "reserved_at": ledger["reserved_at"],
        "evaluation_completed_at": ledger["evaluation_completed_at"],
        "stage_sum_runtime_seconds": stage_runtime,
        "human_blinding_claim": attestation["human_blinding_claim"],
    }

    if destination.exists():
        if not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite confirmatory export: {destination}"
            )
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.inprogress-",
            dir=destination.parent,
        )
    )
    try:
        result_path = staging / "confirmatory_result.csv"
        pd.DataFrame([result]).to_csv(result_path, index=False, lineterminator="\n")
        _write_public_csv(
            model_comparison_path,
            staging / "confirmatory_development_model_comparison.csv",
            expected_scope="development_nested_temporal_cv",
            public_scope="confirmatory_development_nested_temporal_cv",
            public_columns=MODEL_COMPARISON_COLUMNS,
        )
        _write_public_csv(
            top_k_path,
            staging / "confirmatory_top_k_curve.csv",
            expected_scope=raw_scope,
            public_scope=PUBLIC_FINAL_SCOPE,
            public_columns=TOP_K_COLUMNS,
        )
        _write_public_csv(
            threshold_path,
            staging / "confirmatory_threshold_metrics.csv",
            expected_scope=raw_scope,
            public_scope=PUBLIC_FINAL_SCOPE,
            public_columns=THRESHOLD_COLUMNS,
        )
        _write_public_csv(
            calibration_curve_path,
            staging / "confirmatory_calibration_curve.csv",
            expected_scope=raw_scope,
            public_scope=PUBLIC_FINAL_SCOPE,
            public_columns=CALIBRATION_COLUMNS,
        )
        _write_public_fold_metrics(
            model_dir / "fold_metrics.csv",
            staging / "confirmatory_development_fold_metrics.csv",
            selection_metric=selection_metric,
            selection_metric_unit=selection_metric_unit,
            run_id=combined_run_id,
        )
        _write_public_ablation_summary(
            model_dir / "ablation_metrics.csv",
            staging / "confirmatory_development_ablation_summary.csv",
            freeze=freeze,
            selection_metric=selection_metric,
            selection_metric_unit=selection_metric_unit,
            run_id=combined_run_id,
        )
        selected_hyperparameters = freeze.get("selected_hyperparameters")
        if not isinstance(selected_hyperparameters, dict):
            raise ConfirmatoryEvidenceError(
                "Frozen policy lacks selected hyperparameters."
            )
        _write_json_bytes(
            staging / "confirmatory_selected_hyperparameters.json",
            {
                "schema_version": (
                    "confirmatory-selected-hyperparameters-v1"
                ),
                "scenario_id": SCENARIO_ID,
                "scenario_seed": 202611,
                "run_id": combined_run_id,
                "generation_run_id": generation_run_id,
                "model_experiment_id": model_experiment_id,
                "selected_model": freeze["selected_model"],
                "selected_hyperparameters": selected_hyperparameters,
                "selection_metric": selection_metric,
                "selection_metric_unit": selection_metric_unit,
                "selection_scope": (
                    "development_only_final_inner_temporal_cv"
                ),
                "metric_fallback_permitted": False,
                "final_interval_used_for_selection": False,
            },
        )
        source_paths = {
            "execution_identity.json": output_root / "execution_identity.json",
            "confirmatory_preaccess_attestation.json": attestation_path,
            "scenario_manifest.json": scenario_dir / "scenario_manifest.json",
            "scenario_completion.json": scenario_dir / "scenario_completion.json",
            "generation_manifest.json": generation_manifest_path,
            "frozen_policy.json": freeze_path,
            "final_test_access.json": mirror_path,
            "durable_final_test_access.json": ledger_path,
            "experiment_manifest.json": experiment_path,
            "metrics_summary.csv": metrics_path,
            "bootstrap_confidence_intervals.csv": bootstrap_path,
            "top_k_metrics.csv": top_k_path,
            "threshold_metrics.csv": threshold_path,
            "model_comparison.csv": model_comparison_path,
            "fold_metrics.csv": model_dir / "fold_metrics.csv",
            "inner_cv_trials.csv": model_dir / "inner_cv_trials.csv",
            "final_model_inner_cv_trials.csv": model_dir
            / "final_model_inner_cv_trials.csv",
            "calibration_curve.csv": calibration_curve_path,
            "ablation_metrics.csv": model_dir / "ablation_metrics.csv",
            "ablation_delta_vs_baseline.csv": model_dir
            / "ablation_delta_vs_baseline.csv",
            "resolved_ml_config.json": model_dir / "resolved_ml_config.json",
            "frozen_feature_list.json": model_dir / "frozen_feature_list.json",
            "final_test_partition_evidence.json": final_partition_path,
            "final_feature_contract_audit.json": model_dir
            / "final_feature_contract_audit.json",
            "model_categorical_value_provenance.csv": model_dir
            / "model_categorical_value_provenance.csv",
            "clean_vs_injected_categorical_vocabulary.csv": model_dir
            / "clean_vs_injected_categorical_vocabulary.csv",
            "fraud_created_model_value_audit.csv": model_dir
            / "fraud_created_model_value_audit.csv",
            "episode_semantics_remediation_audit.csv": model_dir
            / "episode_semantics_remediation_audit.csv",
            "episode_semantics_remediation_summary.json": model_dir
            / "episode_semantics_remediation_summary.json",
            "fitted_transformed_feature_audit.csv": model_dir
            / "fitted_transformed_feature_audit.csv",
            "fitted_transformed_feature_contract.json": model_dir
            / "fitted_transformed_feature_contract.json",
        }
        exported_files = {
            path.name: {
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(staging.iterdir())
            if path.is_file()
        }
        manifest = {
            "schema_version": "confirmatory-evidence-export-v2",
            "scenario_id": SCENARIO_ID,
            "evidence_role": EVIDENCE_ROLE,
            "pooling_policy": POOLING_POLICY,
            "public_final_scope": PUBLIC_FINAL_SCOPE,
            "pr_auc_definition": PR_AUC_DEFINITION,
            "run_ids": {
                "generation_run_id": generation_run_id,
                "model_experiment_id": model_experiment_id,
                "combined_run_id": combined_run_id,
            },
            "code_commit": identity["git_commit"],
            "execution_fingerprint_sha256": identity["fingerprint_sha256"],
            "protocol_sha256": binding["protocol_sha256"],
            "freeze_sha256": _sha256(freeze_path),
            "final_test_access_ledger_sha256": _sha256(ledger_path),
            "source_artifact_sha256": {
                name: _sha256(path) for name, path in sorted(source_paths.items())
            },
            "exported_files": exported_files,
            "raw_row_level_data_included": False,
            "confidential_or_real_claim_data_included": False,
            "validation_status": "PASS",
        }
        (staging / "confirmatory_evidence_manifest.json").write_bytes(
            _canonical_json_bytes(manifest)
        )
        os.replace(staging, destination)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _validate_root_contract(
    identity: dict[str, object],
    attestation: dict[str, object],
    plan: dict[str, object],
    completion: dict[str, object],
    scenario_manifest: dict[str, object],
    scenario_completion: dict[str, object],
    protocol_path: Path,
) -> None:
    required_identity = ("git_commit", "git_tree", "fingerprint_sha256")
    if any(not str(identity.get(key, "")) for key in required_identity):
        raise ConfirmatoryEvidenceError("Execution identity is incomplete.")
    if (
        attestation.get("schema_version") != "confirmatory-preaccess-attestation-v1"
        or attestation.get("scenario_id") != SCENARIO_ID
        or attestation.get("scenario_seed") != 202611
        or attestation.get("evidence_role") != EVIDENCE_ROLE
        or attestation.get("pooling_policy") != POOLING_POLICY
        or attestation.get("output_root_was_absent_before_launch") is not True
        or attestation.get("prior_matching_scenario_manifest_count") != 0
        or attestation.get("scenario_seed_novelty_status") != "PASS"
        or attestation.get("protocol_sha256") != _sha256(protocol_path)
        or attestation.get("execution_git_commit") != identity["git_commit"]
        or attestation.get("execution_git_tree") != identity["git_tree"]
        or attestation.get("execution_fingerprint_sha256")
        != identity["fingerprint_sha256"]
    ):
        raise ConfirmatoryEvidenceError(
            "The pre-access attestation is stale or inconsistent."
        )
    if not str(attestation.get("output_root_project_relative", "")):
        raise ConfirmatoryEvidenceError("The attestation lacks a relative output root.")
    if (
        plan.get("schema_version") != "revision-experiment-plan-v2"
        or plan.get("selected_scenarios") != [SCENARIO_ID]
        or plan.get("confirmatory_scenario") != SCENARIO_ID
        or plan.get("confirmatory_pooling_policy") != POOLING_POLICY
        or completion.get("selected_scope_status") != "COMPLETE"
        or completion.get("confirmatory_scope_status") != "COMPLETE"
        or completion.get("confirmatory_pooling_policy") != POOLING_POLICY
    ):
        raise ConfirmatoryEvidenceError(
            "The orchestration plan/completion does not identify the completed non-pooled confirmation."
        )
    scenario = scenario_manifest.get("scenario")
    if not isinstance(scenario, dict):
        raise ConfirmatoryEvidenceError("Scenario manifest lacks a scenario mapping.")
    expected = {
        "scenario_id": SCENARIO_ID,
        "seed": 202611,
        "n_patients": 50_000,
        "n_episodes": 150_000,
        "requested_mutation_event_rate": 0.03,
        "composition_id": "equal_allocation",
        "generator_mode": "corrected_primary",
    }
    if any(scenario.get(key) != value for key, value in expected.items()):
        raise ConfirmatoryEvidenceError(
            "Scenario manifest differs from the committed confirmatory protocol."
        )
    metadata = scenario.get("metadata")
    if (
        not isinstance(metadata, dict)
        or metadata.get("evidence_role") != EVIDENCE_ROLE
        or metadata.get("pooling_policy") != POOLING_POLICY
        or scenario_completion.get("status") != "COMPLETE"
        or scenario_completion.get("stages") != list(STAGE_ORDER)
    ):
        raise ConfirmatoryEvidenceError(
            "Scenario role, pooling policy, or completion is invalid."
        )


def _validate_checkpoints(
    scenario_dir: Path,
    scenario_manifest: dict[str, object],
    scenario_completion: dict[str, object],
    checkpoints: dict[str, dict[str, object]],
    execution_fingerprint: str,
) -> None:
    if scenario_manifest.get("stage_order") != list(STAGE_ORDER):
        raise ConfirmatoryEvidenceError("Scenario stage order is invalid.")
    stage_fingerprints = scenario_manifest.get("stage_input_fingerprints")
    if stage_fingerprints != {stage: execution_fingerprint for stage in STAGE_ORDER}:
        raise ConfirmatoryEvidenceError("Scenario stage fingerprints are stale.")
    declared_hashes = scenario_completion.get("stage_checkpoint_sha256")
    if (
        not isinstance(declared_hashes, dict)
        or scenario_completion.get("stage_count") != len(STAGE_ORDER)
    ):
        raise ConfirmatoryEvidenceError("Scenario completion lacks checkpoint hashes.")
    external_by_stage = scenario_manifest.get(
        "stage_external_artifact_paths",
        {},
    )
    if not isinstance(external_by_stage, dict):
        raise ConfirmatoryEvidenceError(
            "Scenario manifest has invalid external-artifact declarations."
        )
    for stage, checkpoint in checkpoints.items():
        path = scenario_dir / "checkpoints" / f"{stage}.json"
        stage_dir = scenario_dir / stage
        expected_external = external_by_stage.get(stage, [])
        if not isinstance(expected_external, list):
            raise ConfirmatoryEvidenceError(
                f"Invalid external-artifact declaration: {stage}"
            )
        current_external: dict[str, str] = {}
        for raw_relative in expected_external:
            relative = Path(str(raw_relative))
            if relative.is_absolute() or ".." in relative.parts:
                raise ConfirmatoryEvidenceError(
                    f"Unsafe external-artifact path in {stage}: {raw_relative}"
                )
            external_path = scenario_dir / relative
            if not external_path.is_file():
                raise ConfirmatoryEvidenceError(
                    f"Missing external artifact in {stage}: {raw_relative}"
                )
            current_external[relative.as_posix()] = _sha256(external_path)
        if (
            checkpoint.get("status") != "COMPLETE"
            or checkpoint.get("scenario_id") != SCENARIO_ID
            or checkpoint.get("stage") != stage
            or checkpoint.get("input_fingerprint") != execution_fingerprint
            or declared_hashes.get(stage) != _sha256(path)
            or checkpoint.get("output_hashes") != _tree_hashes(stage_dir)
            or checkpoint.get("external_artifact_hashes", {})
            != current_external
        ):
            raise ConfirmatoryEvidenceError(f"Invalid or stale checkpoint: {stage}")


def _validate_freeze_and_access(
    identity: dict[str, object],
    attestation_path: Path,
    protocol_path: Path,
    freeze_path: Path,
    freeze: dict[str, object],
    mirror_path: Path,
    mirror: dict[str, object],
    ledger_path: Path,
    ledger: dict[str, object],
    experiment: dict[str, object],
) -> dict[str, object]:
    binding = freeze.get("confirmatory_protocol_binding")
    if not isinstance(binding, dict):
        raise ConfirmatoryEvidenceError("Frozen policy lacks confirmatory binding.")
    binding_hash = _canonical_sha256(binding)
    if (
        binding.get("scenario_id") != SCENARIO_ID
        or binding.get("evidence_role") != EVIDENCE_ROLE
        or binding.get("pooling_policy") != POOLING_POLICY
        or binding.get("protocol_sha256") != _sha256(protocol_path)
        or binding.get("preaccess_attestation_sha256") != _sha256(attestation_path)
        or binding.get("execution_git_commit") != identity["git_commit"]
        or binding.get("execution_git_tree") != identity["git_tree"]
        or binding.get("execution_fingerprint_sha256") != identity["fingerprint_sha256"]
        or freeze.get("input_fingerprints", {}).get(
            "confirmatory_protocol_binding_sha256"
        )
        != binding_hash
        or experiment.get("confirmatory_protocol_binding") != binding
        or experiment.get("confirmatory_protocol_binding_sha256") != binding_hash
    ):
        raise ConfirmatoryEvidenceError(
            "Confirmatory protocol, attestation, freeze, and experiment bindings do not reconcile."
        )
    if mirror != ledger or mirror_path.read_bytes() != ledger_path.read_bytes():
        raise ConfirmatoryEvidenceError(
            "Durable and published final-access ledgers differ."
        )
    if (
        ledger.get("status") != "FINAL_TEST_EVALUATED_ONCE"
        or ledger.get("access_limit") != 1
        or ledger.get("access_count") != 1
        or ledger.get("freeze_sha256") != _sha256(freeze_path)
        or ledger.get("confirmatory_scenario_id") != SCENARIO_ID
        or ledger.get("confirmatory_protocol_binding_sha256") != binding_hash
        or experiment.get("freeze_sha256") != _sha256(freeze_path)
        or experiment.get("final_test_access_count") != 1
        or experiment.get("final_test_access_sha256") != _sha256(mirror_path)
        or experiment.get("durable_final_test_ledger_sha256") != _sha256(ledger_path)
    ):
        raise ConfirmatoryEvidenceError(
            "The one-access ledger or experiment manifest is incomplete or stale."
        )
    frozen_at = _timestamp(freeze.get("frozen_at"), "frozen_at")
    reserved_at = _timestamp(ledger.get("reserved_at"), "reserved_at")
    accessed_at = _timestamp(ledger.get("accessed_at"), "accessed_at")
    completed_at = _timestamp(
        ledger.get("evaluation_completed_at"), "evaluation_completed_at"
    )
    if not (frozen_at < reserved_at == accessed_at <= completed_at):
        raise ConfirmatoryEvidenceError(
            "Freeze/access/completion timestamps are not strictly ordered."
        )
    return binding


def _validate_metric_and_feature_contract(
    model_dir: Path,
    *,
    freeze: dict[str, object],
    ledger: dict[str, object],
    experiment: dict[str, object],
) -> tuple[str, str]:
    """Require exact selection identity and leakage-safe fitted inputs."""

    feature_contract_path = model_dir / "final_feature_contract_audit.json"
    feature_contract = _read_json(feature_contract_path)
    transformed_contract_path = (
        model_dir / "fitted_transformed_feature_contract.json"
    )
    transformed_contract = _read_json(transformed_contract_path)
    transformed_audit_path = model_dir / "fitted_transformed_feature_audit.csv"
    if feature_contract.get("status") != "PASS":
        raise ConfirmatoryEvidenceError(
            "The confirmatory feature-contract audit does not report PASS."
        )
    if (
        feature_contract.get(
            "feature_retention_decision_uses_final_period_labels"
        )
        is not False
        or feature_contract.get(
            "evaluation_target_column_read_for_contract_decision"
        )
        is not False
    ):
        raise ConfirmatoryEvidenceError(
            "Feature retention is not proven independent of final labels."
        )
    remediation_summary = _read_json(
        model_dir / "episode_semantics_remediation_summary.json"
    )
    remediation_binding = feature_contract.get(
        "episode_semantics_remediation"
    )
    if (
        not isinstance(remediation_binding, dict)
        or remediation_binding.get("status") != "PASS"
        or remediation_binding.get("target_or_evaluation_labels_used")
        is not False
        or remediation_summary.get("status") != "PASS"
        or remediation_summary.get("target_or_evaluation_labels_used")
        is not False
        or remediation_summary.get("row_level_identifiers_in_public_summary")
        is not False
    ):
        raise ConfirmatoryEvidenceError(
            "Episode-semantics remediation is not target-independent and "
            "public-summary safe."
        )
    if (
        transformed_contract.get("status") != "PASS"
        or int(
            transformed_contract.get(
                "blocked_transformed_feature_count", -1
            )
        )
        != 0
        or transformed_contract.get("audit_csv_sha256")
        != _sha256(transformed_audit_path)
    ):
        raise ConfirmatoryEvidenceError(
            "The fitted transformed-feature audit is absent, blocked, or stale."
        )
    artifact_paths = {
        "final_feature_contract_sha256": feature_contract_path,
        "model_categorical_value_provenance_sha256": model_dir
        / "model_categorical_value_provenance.csv",
        "clean_vs_injected_categorical_vocabulary_sha256": model_dir
        / "clean_vs_injected_categorical_vocabulary.csv",
        "fraud_created_model_value_audit_sha256": model_dir
        / "fraud_created_model_value_audit.csv",
        "episode_semantics_remediation_audit_sha256": model_dir
        / "episode_semantics_remediation_audit.csv",
        "episode_semantics_remediation_summary_sha256": model_dir
        / "episode_semantics_remediation_summary.json",
        "fitted_transformed_feature_audit_sha256": transformed_audit_path,
        "fitted_transformed_feature_contract_sha256": transformed_contract_path,
    }
    frozen_inputs = freeze.get("input_fingerprints")
    if not isinstance(frozen_inputs, dict):
        raise ConfirmatoryEvidenceError(
            "Frozen policy lacks its categorical feature input fingerprints."
        )
    for key, path in artifact_paths.items():
        if not path.is_file():
            raise ConfirmatoryEvidenceError(
                f"Required confirmatory feature artifact is missing: {path.name}"
            )
        digest = _sha256(path)
        if (
            freeze.get(key) != digest
            or frozen_inputs.get(key) != digest
            or experiment.get(key) != digest
        ):
            raise ConfirmatoryEvidenceError(
                f"Confirmatory freeze/manifest does not bind {key}."
            )
    for key in [
        "final_feature_contract_sha256",
        "episode_semantics_remediation_audit_sha256",
        "episode_semantics_remediation_summary_sha256",
        "fitted_transformed_feature_audit_sha256",
        "fitted_transformed_feature_contract_sha256",
    ]:
        if ledger.get(key) != freeze.get(key):
            raise ConfirmatoryEvidenceError(
                f"Final-access ledger does not bind {key}."
            )

    resolved = _read_json(model_dir / "resolved_ml_config.json")
    requested = str(resolved.get("selection_objective", ""))
    cv_objective = str(resolved.get("cv_objective", ""))
    if cv_objective != requested:
        raise ConfirmatoryEvidenceError(
            "Resolved CV objective differs from the selection objective."
        )
    expected_unit = metric_unit(requested)
    for source, payload in [
        ("frozen policy", freeze),
        ("experiment manifest", experiment),
    ]:
        if payload.get("selection_metric") != requested:
            raise ConfirmatoryEvidenceError(
                f"{source} selection metric differs from the resolved config."
            )
        if payload.get("selection_metric_unit") != expected_unit:
            raise ConfirmatoryEvidenceError(
                f"{source} selection metric unit differs from the registry."
            )
    for filename in ["nested_cv_summary.csv", "model_comparison.csv"]:
        frame = pd.read_csv(model_dir / filename)
        resolution = resolve_metric_column(
            requested,
            frame.columns,
            evaluation_scope=f"confirmatory_export:{filename}",
            originating_config="resolved_ml_config.selection_objective",
        )
        if set(frame["selection_metric"].astype(str)) != {requested}:
            raise ConfirmatoryEvidenceError(
                f"{filename} declares a different selection metric."
            )
        if set(frame["selection_metric_unit"].astype(str)) != {expected_unit}:
            raise ConfirmatoryEvidenceError(
                f"{filename} declares a different selection unit."
            )
        if not pd.to_numeric(
            frame[resolution.column], errors="coerce"
        ).equals(pd.to_numeric(frame["selection_mean"], errors="coerce")):
            raise ConfirmatoryEvidenceError(
                f"{filename} selection values do not reconcile."
            )
    frozen_inputs = freeze.get("input_fingerprints")
    if not isinstance(frozen_inputs, dict):
        raise ConfirmatoryEvidenceError(
            "Frozen policy lacks input fingerprints for CV trials."
        )
    for filename in [
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
    ]:
        path = model_dir / filename
        try:
            frame = pd.read_csv(path)
            validate_selection_metric_frame(
                frame,
                cv_objective,
                value_column="value",
                evaluation_scope=f"confirmatory_export:{filename}",
                originating_config="resolved_ml_config.cv_objective",
                requested_objective=cv_objective,
            )
        except (
            OSError,
            pd.errors.ParserError,
            MetricResolutionError,
        ) as exc:
            raise ConfirmatoryEvidenceError(
                f"{filename} violates the exact metric contract: {exc}"
            ) from exc
        key = f"{path.stem}_sha256"
        digest = _sha256(path)
        if (
            frozen_inputs.get(key) != digest
            or experiment.get(key) != digest
            or (key in freeze and freeze.get(key) != digest)
        ):
            raise ConfirmatoryEvidenceError(
                f"{filename} is not hash-bound through freeze and manifest."
            )
    ablation = pd.read_csv(model_dir / "ablation_metrics.csv")
    resolve_metric_column(
        requested,
        ablation.columns,
        evaluation_scope="confirmatory_export:ablation",
        originating_config="resolved_ml_config.selection_objective",
    )
    final_metrics = pd.read_csv(model_dir / "metrics_summary.csv")
    resolve_metric_column(
        requested,
        final_metrics.columns,
        evaluation_scope="confirmatory_export:final_metrics",
        originating_config="resolved_ml_config.selection_objective",
    )
    return requested, expected_unit


def _write_public_csv(
    source: Path,
    destination: Path,
    *,
    expected_scope: str,
    public_scope: str,
    public_columns: tuple[str, ...],
) -> None:
    frame = pd.read_csv(source)
    if frame.empty or "evaluation_scope" not in frame.columns:
        raise ConfirmatoryEvidenceError(
            f"Expected non-empty scoped aggregate CSV: {source.name}"
        )
    if set(frame["evaluation_scope"].astype(str)) != {expected_scope}:
        raise ConfirmatoryEvidenceError(
            f"Unexpected evaluation scope in {source.name}."
        )
    missing = set(public_columns) - set(frame.columns)
    if missing:
        raise ConfirmatoryEvidenceError(
            f"Missing aggregate columns in {source.name}: {sorted(missing)}"
        )
    frame = frame.loc[:, list(public_columns)].copy()
    frame["evaluation_scope"] = public_scope
    frame.to_csv(destination, index=False, lineterminator="\n")


def _write_public_fold_metrics(
    source: Path,
    destination: Path,
    *,
    selection_metric: str,
    selection_metric_unit: str,
    run_id: str,
) -> None:
    frame = pd.read_csv(source)
    missing = set(FOLD_METRIC_COLUMNS) - set(frame.columns)
    if frame.empty or missing:
        raise ConfirmatoryEvidenceError(
            "Confirmatory development fold metrics are incomplete: "
            f"missing={sorted(missing)}"
        )
    resolution = resolve_metric_column(
        selection_metric,
        frame.columns,
        evaluation_scope="confirmatory_export:development_fold_metrics",
        originating_config="resolved_ml_config.selection_objective",
    )
    if (
        set(frame["evaluation_scope"].astype(str))
        != {"development_nested_temporal_outer_fold"}
        or frame.duplicated(["outer_fold", "model"]).any()
        or set(
            pd.to_numeric(frame["outer_fold"], errors="raise").astype(int)
        )
        != {1, 2, 3, 4, 5}
        or any(
            int(group["outer_fold"].nunique()) != 5
            for _, group in frame.groupby("model", sort=False)
        )
    ):
        raise ConfirmatoryEvidenceError(
            "Confirmatory development fold coverage or scope is invalid."
        )
    numeric_columns = [
        "inner_best_value",
        "roc_auc",
        "pr_auc",
        "brier_score",
        "ece",
        "fraud_amount_recovered_at_1pct",
        "precision_at_1pct",
        "train_rows",
        "validation_rows",
        resolution.column,
    ]
    numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not np.isfinite(numeric).all().all():
        raise ConfirmatoryEvidenceError(
            "Confirmatory development fold metrics contain non-finite values."
        )
    public = frame.loc[:, list(FOLD_METRIC_COLUMNS)].copy()
    public.insert(0, "run_id", run_id)
    public.insert(1, "scenario_id", SCENARIO_ID)
    public.insert(2, "evidence_role", EVIDENCE_ROLE)
    public["selection_metric"] = selection_metric
    public["selection_metric_unit"] = selection_metric_unit
    public["selection_value"] = pd.to_numeric(
        frame[resolution.column], errors="raise"
    )
    public["pr_auc_definition"] = PR_AUC_DEFINITION
    public["score_scale"] = "raw_model_probability"
    public["raw_or_calibrated_scores"] = "raw"
    public["evaluation_scope"] = (
        "confirmatory_pre_final_development_nested_temporal_outer_fold"
    )
    public = public.sort_values(
        ["outer_fold", "model"], kind="stable"
    ).reset_index(drop=True)
    public.to_csv(destination, index=False, lineterminator="\n")


def _write_public_ablation_summary(
    source: Path,
    destination: Path,
    *,
    freeze: dict[str, object],
    selection_metric: str,
    selection_metric_unit: str,
    run_id: str,
) -> None:
    ablation = pd.read_csv(source)
    plan = freeze.get("declared_ablation_plan")
    if not isinstance(plan, dict):
        raise ConfirmatoryEvidenceError(
            "Frozen policy lacks the pre-final ablation plan."
        )
    resolution = resolve_metric_column(
        selection_metric,
        ablation.columns,
        evaluation_scope="confirmatory_export:development_ablation",
        originating_config="resolved_ml_config.selection_objective",
    )
    required = {
        "ablation_group",
        "outer_fold",
        "model",
        "feature_count",
        "frozen_feature_count",
        "evaluation_scope",
        "pr_auc",
        "amount_recovered_at_1pct",
        "fraud_amount_recovered_at_1pct",
        resolution.column,
    }
    groups = [str(value) for value in plan.get("experiments", [])]
    fold_ids = [int(value) for value in plan.get("outer_fold_ids", [])]
    if (
        ablation.empty
        or not required.issubset(ablation.columns)
        or plan.get("declared_before_final_test_access") is not True
        or plan.get("executed_before_final_test_access") is not True
        or plan.get("enabled") is not True
        or plan.get("evaluation_scope")
        != "development_temporal_outer_folds"
        or plan.get("selection_metric") != selection_metric
        or plan.get("selection_metric_unit") != selection_metric_unit
        or plan.get("metrics_sha256") != _sha256(source)
        or not groups
        or not fold_ids
        or set(ablation["ablation_group"].astype(str)) != set(groups)
        or set(
            pd.to_numeric(ablation["outer_fold"], errors="raise").astype(int)
        )
        != set(fold_ids)
        or ablation.duplicated(["ablation_group", "outer_fold"]).any()
        or set(ablation["evaluation_scope"].astype(str))
        != {"development_temporal_outer_fold"}
    ):
        raise ConfirmatoryEvidenceError(
            "Confirmatory pre-final ablation plan/evidence is invalid."
        )
    numeric_columns = list(
        dict.fromkeys(
            [
                "pr_auc",
                "amount_recovered_at_1pct",
                "fraud_amount_recovered_at_1pct",
                resolution.column,
                "feature_count",
                "frozen_feature_count",
            ]
        )
    )
    numeric = ablation[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    if (
        numeric.isna().any().any()
        or not np.isfinite(numeric).all().all()
        or not np.allclose(
            numeric["amount_recovered_at_1pct"],
            numeric["fraud_amount_recovered_at_1pct"],
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise ConfirmatoryEvidenceError(
            "Confirmatory ablation exact amount metrics do not reconcile."
        )
    baseline = ablation.loc[
        ablation["ablation_group"].astype(str).eq("all_features")
    ]
    if len(baseline) != len(fold_ids):
        raise ConfirmatoryEvidenceError(
            "Confirmatory ablation lacks its all-features denominator."
        )
    denominator = float(
        pd.to_numeric(
            baseline["fraud_amount_recovered_at_1pct"],
            errors="raise",
        ).mean()
    )
    if not np.isfinite(denominator) or denominator <= 0:
        raise ConfirmatoryEvidenceError(
            "Confirmatory ablation normalization denominator is invalid."
        )
    rows: list[dict[str, object]] = []
    for group_name in groups:
        group = ablation.loc[
            ablation["ablation_group"].astype(str).eq(group_name)
        ]
        if len(group) != len(fold_ids):
            raise ConfirmatoryEvidenceError(
                "Confirmatory ablation fold coverage is incomplete: "
                f"{group_name}"
            )
        pr_values = pd.to_numeric(group["pr_auc"], errors="raise")
        amount_values = pd.to_numeric(
            group["fraud_amount_recovered_at_1pct"],
            errors="raise",
        )
        selection_values = pd.to_numeric(
            group[resolution.column], errors="raise"
        )
        rows.append(
            {
                "run_id": run_id,
                "scenario_id": SCENARIO_ID,
                "evidence_role": EVIDENCE_ROLE,
                "ablation_group": group_name,
                "model_family": str(group["model"].iloc[0]),
                "feature_count_min": int(
                    pd.to_numeric(group["feature_count"], errors="raise").min()
                ),
                "feature_count_max": int(
                    pd.to_numeric(group["feature_count"], errors="raise").max()
                ),
                "corrected_frozen_feature_count": int(
                    pd.to_numeric(
                        group["frozen_feature_count"], errors="raise"
                    ).iloc[0]
                ),
                "outer_fold_count": len(group),
                "outer_fold_ids": "|".join(
                    str(value) for value in sorted(fold_ids)
                ),
                "method": (
                    "pre_final_temporal_development_feature_family_retraining"
                ),
                "evaluation_scope": (
                    "confirmatory_pre_final_development_temporal_outer_folds"
                ),
                "score_scale": "raw_model_probability",
                "raw_or_calibrated_scores": "raw",
                "pr_auc_definition": PR_AUC_DEFINITION,
                "mean_pr_auc": float(pr_values.mean()),
                "std_pr_auc": float(pr_values.std(ddof=1)),
                "amount_recovery_metric": (
                    "exact_fraud_amount_recovered_at_1pct"
                ),
                "mean_fraud_amount_recovered_at_1pct_yen": float(
                    amount_values.mean()
                ),
                "std_fraud_amount_recovered_at_1pct_yen": float(
                    amount_values.std(ddof=1)
                ),
                "normalization_denominator_metric": (
                    "all_features_mean_fraud_amount_recovered_at_1pct_yen"
                ),
                "normalization_denominator_value_yen": denominator,
                "normalized_amount_recovery_vs_all_features": float(
                    amount_values.mean() / denominator
                ),
                "selection_metric": selection_metric,
                "selection_metric_unit": selection_metric_unit,
                "selection_mean": float(selection_values.mean()),
                "selection_std": float(selection_values.std(ddof=1)),
                "metric_fallback_permitted": False,
            }
        )
    pd.DataFrame(rows).to_csv(
        destination, index=False, lineterminator="\n"
    )


def _write_json_bytes(path: Path, payload: object) -> None:
    path.write_bytes(_canonical_json_bytes(payload))


def _one_row(
    path: Path,
    label: str,
    *,
    query=None,
) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if query is not None:
        frame = query(frame)
    if len(frame) != 1:
        raise ConfirmatoryEvidenceError(f"Expected one row for {label}: {path}")
    return frame.iloc[0].to_dict()


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ConfirmatoryEvidenceError(f"Missing required evidence: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfirmatoryEvidenceError(f"Invalid JSON evidence: {path}") from exc
    if not isinstance(payload, dict):
        raise ConfirmatoryEvidenceError(f"Expected JSON object: {path}")
    return payload


def _strict_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1"}


def _finite_float(value: object, label: str) -> float:
    number = float(value)
    if not pd.notna(number) or number in {float("inf"), float("-inf")}:
        raise ConfirmatoryEvidenceError(f"Non-finite confirmatory metric: {label}")
    return number


def _timestamp(value: object, label: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ConfirmatoryEvidenceError(f"Missing timestamp: {label}")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ConfirmatoryEvidenceError(f"Invalid timestamp: {label}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_hashes(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        return {}
    return {
        path.relative_to(directory).as_posix(): _sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _canonical_json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _canonical_sha256(payload: object) -> str:
    # The frozen-protocol layer hashes canonical JSON without a trailing newline.
    # Keep the persisted manifest serializer newline-terminated, but reproduce the
    # exact frozen binding convention when reconciling protocol evidence.
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
