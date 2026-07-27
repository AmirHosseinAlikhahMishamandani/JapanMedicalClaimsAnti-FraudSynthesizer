import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from japan_claims_anti_fraud.experiments.confirmatory_export import (
    ConfirmatoryEvidenceError,
    export_confirmatory_evidence,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha(payload: object) -> str:
    content = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return hashlib.sha256(content).hexdigest()


def _tree_hashes(path: Path) -> dict[str, str]:
    return {
        item.relative_to(path).as_posix(): _sha(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _refresh_model_checkpoint(output: Path) -> None:
    scenario = output / "confirmatory_seed_202611"
    checkpoint_path = scenario / "checkpoints" / "model.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["output_hashes"] = _tree_hashes(scenario / "model")
    checkpoint["external_artifact_hashes"] = {
        "checkpoints/final_test_access.json": _sha(
            scenario / "checkpoints" / "final_test_access.json"
        )
    }
    _write_json(checkpoint_path, checkpoint)
    completion_path = scenario / "scenario_completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["stage_checkpoint_sha256"]["model"] = _sha(
        checkpoint_path
    )
    _write_json(completion_path, completion)


def _refresh_freeze_bindings(output: Path) -> None:
    scenario = output / "confirmatory_seed_202611"
    model = scenario / "model"
    freeze_path = model / "frozen_policy.json"
    ledger_path = scenario / "checkpoints" / "final_test_access.json"
    mirror_path = model / "final_test_access.json"
    experiment_path = model / "experiment_manifest.json"

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["freeze_sha256"] = _sha(freeze_path)
    _write_json(ledger_path, ledger)
    mirror_path.write_bytes(ledger_path.read_bytes())

    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    experiment["freeze_sha256"] = _sha(freeze_path)
    experiment["final_test_access_sha256"] = _sha(mirror_path)
    experiment["durable_final_test_ledger_sha256"] = _sha(ledger_path)
    _write_json(experiment_path, experiment)
    _refresh_model_checkpoint(output)


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "project"
    output = project / "outputs" / "confirmatory"
    scenario = output / "confirmatory_seed_202611"
    model = scenario / "model"
    checkpoints = scenario / "checkpoints"
    model.mkdir(parents=True)
    checkpoints.mkdir()
    _write_json(
        scenario / "generate" / "manifest.json",
        {"run_id": "run_confirmatory_202611"},
    )
    protocol = project / "configs" / "confirmatory_protocol_202611.yaml"
    protocol.parent.mkdir(parents=True)
    protocol.write_text(
        "schema_version: confirmatory-holdout-protocol-v1\n", encoding="utf-8"
    )
    identity = {
        "git_commit": "1" * 40,
        "git_tree": "2" * 40,
        "fingerprint_sha256": "3" * 64,
    }
    _write_json(output / "execution_identity.json", identity)
    attestation = {
        "schema_version": "confirmatory-preaccess-attestation-v1",
        "scenario_id": "confirmatory_seed_202611",
        "scenario_seed": 202611,
        "evidence_role": "independent_precommitted_confirmatory",
        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        "output_root_was_absent_before_launch": True,
        "prior_matching_scenario_manifest_count": 0,
        "scenario_seed_novelty_status": "PASS",
        "output_root_project_relative": "outputs/confirmatory",
        "protocol_sha256": _sha(protocol),
        "execution_git_commit": identity["git_commit"],
        "execution_git_tree": identity["git_tree"],
        "execution_fingerprint_sha256": identity["fingerprint_sha256"],
        "human_blinding_claim": "NOT_CLAIMED; process attestation and model-code access audit only",
    }
    attestation_path = output / "confirmatory_preaccess_attestation.json"
    _write_json(attestation_path, attestation)
    _write_json(
        output / "orchestration_plan.json",
        {
            "schema_version": "revision-experiment-plan-v2",
            "selected_scenarios": ["confirmatory_seed_202611"],
            "confirmatory_scenario": "confirmatory_seed_202611",
            "confirmatory_pooling_policy": "excluded_from_primary_multiseed_aggregate",
        },
    )
    _write_json(
        output / "orchestration_completion.json",
        {
            "selected_scope_status": "COMPLETE",
            "confirmatory_scope_status": "COMPLETE",
            "confirmatory_pooling_policy": "excluded_from_primary_multiseed_aggregate",
        },
    )
    scenario_payload = {
        "scenario_id": "confirmatory_seed_202611",
        "seed": 202611,
        "n_patients": 50_000,
        "n_episodes": 150_000,
        "requested_mutation_event_rate": 0.03,
        "composition_id": "equal_allocation",
        "generator_mode": "corrected_primary",
        "metadata": {
            "evidence_role": "independent_precommitted_confirmatory",
            "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        },
    }
    stages = ["generate", "features", "model", "report", "readiness"]
    _write_json(
        scenario / "scenario_manifest.json",
        {
            "scenario": scenario_payload,
            "stage_order": stages,
            "stage_input_fingerprints": {
                stage: identity["fingerprint_sha256"] for stage in stages
            },
        },
    )
    checkpoint_hashes = {}
    for stage in stages:
        path = checkpoints / f"{stage}.json"
        _write_json(
            path,
            {
                "scenario_id": "confirmatory_seed_202611",
                "stage": stage,
                "status": "COMPLETE",
                "input_fingerprint": identity["fingerprint_sha256"],
                "runtime_seconds": 1.0,
            },
        )
        checkpoint_hashes[stage] = _sha(path)
    _write_json(
        scenario / "scenario_completion.json",
        {
            "scenario_id": "confirmatory_seed_202611",
            "status": "COMPLETE",
            "stages": stages,
            "stage_checkpoint_sha256": checkpoint_hashes,
        },
    )
    binding = {
        "schema_version": "confirmatory-protocol-binding-v1",
        "scenario_id": "confirmatory_seed_202611",
        "evidence_role": "independent_precommitted_confirmatory",
        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        "protocol_project_relative": "configs/confirmatory_protocol_202611.yaml",
        "protocol_sha256": _sha(protocol),
        "preaccess_attestation_project_relative": "confirmatory_preaccess_attestation.json",
        "preaccess_attestation_sha256": _sha(attestation_path),
        "execution_git_commit": identity["git_commit"],
        "execution_git_tree": identity["git_tree"],
        "execution_fingerprint_sha256": identity["fingerprint_sha256"],
        "bound_input_sha256": {"configs/example.yaml": "4" * 64},
    }
    binding_hash = _canonical_sha(binding)
    remediation_audit_path = (
        model / "episode_semantics_remediation_audit.csv"
    )
    pd.DataFrame(
        columns=["claim_id", "source_claim_id", "status"]
    ).to_csv(remediation_audit_path, index=False)
    remediation_summary_path = (
        model / "episode_semantics_remediation_summary.json"
    )
    _write_json(
        remediation_summary_path,
        {
            "schema_version": "episode-semantics-remediation-summary-v1",
            "status": "PASS",
            "target_or_evaluation_labels_used": False,
            "row_count": 0,
            "raw_private_audit_sha256": _sha(remediation_audit_path),
            "row_level_identifiers_in_public_summary": False,
        },
    )
    _write_json(
        model / "final_feature_contract_audit.json",
        {
            "schema_version": "final-feature-contract-audit-v1",
            "status": "PASS",
            "final_model_features": ["allowed_numeric", "clinical_setting"],
            "blocked_model_feature_count": 0,
            "feature_retention_decision_uses_final_period_labels": False,
            "evaluation_target_column_read_for_contract_decision": False,
            "episode_semantics_remediation": {
                "status": "PASS",
                "target_or_evaluation_labels_used": False,
                "raw_private_audit_sha256": _sha(
                    remediation_audit_path
                ),
                "public_summary_sha256": _sha(
                    remediation_summary_path
                ),
            },
        },
    )
    pd.DataFrame(
        [
            {
                "feature": "clinical_setting",
                "value": "outpatient",
                "model_visible": True,
                "disposition": "allowed_clinical_semantics",
            }
        ]
    ).to_csv(model / "model_categorical_value_provenance.csv", index=False)
    pd.DataFrame(
        [
            {
                "feature": "clinical_setting",
                "value": "outpatient",
                "clean_count": 80,
                "injected_count": 100,
                "injected_only": False,
            }
        ]
    ).to_csv(model / "clean_vs_injected_categorical_vocabulary.csv", index=False)
    pd.DataFrame(
        [
            {
                "feature": "clinical_setting",
                "value": "outpatient",
                "fraud_created_model_value": False,
                "disposition": "PASS",
            }
        ]
    ).to_csv(model / "fraud_created_model_value_audit.csv", index=False)
    transformed_audit_path = model / "fitted_transformed_feature_audit.csv"
    pd.DataFrame(
        [
            {
                "transformed_feature": "num__allowed_numeric",
                "blocked": False,
                "reason": "",
            },
            {
                "transformed_feature": "cat__clinical_setting_outpatient",
                "blocked": False,
                "reason": "",
            },
        ]
    ).to_csv(transformed_audit_path, index=False)
    _write_json(
        model / "fitted_transformed_feature_contract.json",
        {
            "schema_version": "fitted-transformed-feature-contract-v1",
            "status": "PASS",
            "transformed_feature_count": 2,
            "blocked_transformed_feature_count": 0,
            "audit_csv_sha256": _sha(transformed_audit_path),
        },
    )
    feature_artifact_paths = {
        "final_feature_contract_sha256": model
        / "final_feature_contract_audit.json",
        "model_categorical_value_provenance_sha256": model
        / "model_categorical_value_provenance.csv",
        "clean_vs_injected_categorical_vocabulary_sha256": model
        / "clean_vs_injected_categorical_vocabulary.csv",
        "fraud_created_model_value_audit_sha256": model
        / "fraud_created_model_value_audit.csv",
        "episode_semantics_remediation_audit_sha256": (
            remediation_audit_path
        ),
        "episode_semantics_remediation_summary_sha256": (
            remediation_summary_path
        ),
        "fitted_transformed_feature_audit_sha256": transformed_audit_path,
        "fitted_transformed_feature_contract_sha256": model
        / "fitted_transformed_feature_contract.json",
    }
    feature_artifact_hashes = {
        key: _sha(path) for key, path in feature_artifact_paths.items()
    }
    selection_metric = "fraud_amount_recovered_at_1pct"
    for filename in [
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
    ]:
        pd.DataFrame(
            [
                {
                    "model": "LogisticRegression",
                    "requested_objective": selection_metric,
                    "selection_metric": selection_metric,
                    "selection_metric_unit": "JPY",
                    "value": 100.0,
                    selection_metric: 100.0,
                }
            ]
        ).to_csv(model / filename, index=False)
    trial_hashes = {
        "inner_cv_trials_sha256": _sha(
            model / "inner_cv_trials.csv"
        ),
        "final_model_inner_cv_trials_sha256": _sha(
            model / "final_model_inner_cv_trials.csv"
        ),
    }
    _write_json(
        model / "resolved_ml_config.json",
        {
            "selection_objective": selection_metric,
            "cv_objective": selection_metric,
            "permutation_repeats": 5,
        },
    )
    _write_json(
        model / "frozen_feature_list.json",
        {
            "feature_count": 2,
            "features": ["allowed_numeric", "clinical_setting"],
        },
    )
    fold_rows = []
    for fold in range(1, 6):
        fold_rows.append(
            {
                "outer_fold": fold,
                "model": "LogisticRegression",
                "best_params": '{"model__C":1.0}',
                "inner_best_value": 100.0,
                "roc_auc": 0.9,
                "pr_auc": 0.8,
                "brier_score": 0.1,
                "ece": 0.02,
                "fraud_amount_recovered_at_1pct": 100.0,
                "precision_at_1pct": 0.8,
                "train_rows": 500,
                "validation_rows": 100,
                "train_start_date": "2024-01-01",
                "train_end_date": "2024-06-30",
                "validation_start_date": "2024-07-01",
                "validation_end_date": "2024-07-31",
                "provider_train_validation_overlap": 10,
                "patient_train_validation_overlap": 20,
                "provider_disjoint_guard_applied": False,
                "evaluation_scope": (
                    "development_nested_temporal_outer_fold"
                ),
            }
        )
    pd.DataFrame(fold_rows).to_csv(
        model / "fold_metrics.csv", index=False
    )
    ablation_rows = []
    for group, amount, pr_auc in [
        ("all_features", 100.0, 0.80),
        ("minus_graph", 80.0, 0.75),
    ]:
        for fold in [3, 4, 5]:
            ablation_rows.append(
                {
                    "ablation_group": group,
                    "outer_fold": fold,
                    "model": "LogisticRegression",
                    "feature_count": 2 if group == "all_features" else 1,
                    "frozen_feature_count": 2,
                    "selected_features": (
                        '["allowed_numeric","clinical_setting"]'
                        if group == "all_features"
                        else '["allowed_numeric"]'
                    ),
                    "evaluation_scope": (
                        "development_temporal_outer_fold"
                    ),
                    "pr_auc": pr_auc,
                    "amount_recovered_at_1pct": amount,
                    "fraud_amount_recovered_at_1pct": amount,
                }
            )
    pd.DataFrame(ablation_rows).to_csv(
        model / "ablation_metrics.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "ablation_group": "all_features",
                "selection_metric": selection_metric,
                "selection_metric_unit": "JPY",
                "selection_mean": 100.0,
                "selection_std": 0.0,
                "mean_pr_auc": 0.8,
                "std_pr_auc": 0.0,
                "evaluation_scope": "development_temporal_ablation",
            },
            {
                "ablation_group": "minus_graph",
                "selection_metric": selection_metric,
                "selection_metric_unit": "JPY",
                "selection_mean": 80.0,
                "selection_std": 0.0,
                "mean_pr_auc": 0.75,
                "std_pr_auc": 0.0,
                "evaluation_scope": "development_temporal_ablation",
            },
        ]
    ).to_csv(model / "ablation_delta_vs_baseline.csv", index=False)
    freeze_path = model / "frozen_policy.json"
    _write_json(
        freeze_path,
        {
            "frozen_at": "2026-07-23T00:00:00+00:00",
            "selected_model": "LogisticRegression",
            "selection_metric": "fraud_amount_recovered_at_1pct",
            "selection_metric_unit": "JPY",
            "selection_value_development_nested_cv": 100.0,
            "selected_hyperparameters": {"model__C": 1.0},
            "final_test_start": "2025-01-18",
            "final_test_end": "2025-03-31",
            "final_test_rows": 1000,
            "confirmatory_protocol_binding": binding,
            "declared_ablation_plan": {
                "declared_before_final_test_access": True,
                "executed_before_final_test_access": True,
                "enabled": True,
                "experiments": ["all_features", "minus_graph"],
                "evaluation_scope": "development_temporal_outer_folds",
                "outer_fold_count": 3,
                "outer_fold_ids": [3, 4, 5],
                "selection_metric": selection_metric,
                "selection_metric_unit": "JPY",
                "metrics_sha256": _sha(
                    model / "ablation_metrics.csv"
                ),
                "summary_sha256": _sha(
                    model / "ablation_delta_vs_baseline.csv"
                ),
            },
            "input_fingerprints": {
                "confirmatory_protocol_binding_sha256": binding_hash,
                **feature_artifact_hashes,
                **trial_hashes,
            },
            **feature_artifact_hashes,
        },
    )
    ledger = {
        "status": "FINAL_TEST_EVALUATED_ONCE",
        "access_limit": 1,
        "access_count": 1,
        "freeze_sha256": _sha(freeze_path),
        "confirmatory_scenario_id": "confirmatory_seed_202611",
        "confirmatory_protocol_binding_sha256": binding_hash,
        "final_feature_contract_sha256": feature_artifact_hashes[
            "final_feature_contract_sha256"
        ],
        "episode_semantics_remediation_audit_sha256": (
            feature_artifact_hashes[
                "episode_semantics_remediation_audit_sha256"
            ]
        ),
        "episode_semantics_remediation_summary_sha256": (
            feature_artifact_hashes[
                "episode_semantics_remediation_summary_sha256"
            ]
        ),
        "fitted_transformed_feature_audit_sha256": feature_artifact_hashes[
            "fitted_transformed_feature_audit_sha256"
        ],
        "fitted_transformed_feature_contract_sha256": feature_artifact_hashes[
            "fitted_transformed_feature_contract_sha256"
        ],
        "reserved_at": "2026-07-23T00:00:01+00:00",
        "accessed_at": "2026-07-23T00:00:01+00:00",
        "evaluation_completed_at": "2026-07-23T00:00:02+00:00",
    }
    ledger_path = checkpoints / "final_test_access.json"
    mirror_path = model / "final_test_access.json"
    _write_json(ledger_path, ledger)
    mirror_path.write_bytes(ledger_path.read_bytes())
    _write_json(
        model / "experiment_manifest.json",
        {
            "experiment_id": "exp_confirmatory_202611",
            "confirmatory_protocol_binding": binding,
            "confirmatory_protocol_binding_sha256": binding_hash,
            "freeze_sha256": _sha(freeze_path),
            "final_test_access_count": 1,
            "final_test_access_sha256": _sha(mirror_path),
            "durable_final_test_ledger_sha256": _sha(ledger_path),
            "selection_metric": "fraud_amount_recovered_at_1pct",
            "selection_metric_unit": "JPY",
            **feature_artifact_hashes,
            **trial_hashes,
        },
    )
    scope = "untouched_final_temporal_interval"
    pd.DataFrame(
        [
            {
                "pr_auc": 0.8,
                "roc_auc": 0.9,
                "brier_score": 0.1,
                "ece": 0.02,
                "fraud_amount_recovered_at_1pct": 1000.0,
                "evaluation_scope": scope,
            }
        ]
    ).to_csv(model / "metrics_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "metric": "pr_auc",
                "value": 0.8,
                "ci_low": 0.7,
                "ci_high": 0.9,
                "evaluation_scope": scope,
            }
        ]
    ).to_csv(model / "bootstrap_confidence_intervals.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "k": 0.01,
                "reviewed_claims": 10,
                "precision_at_k": 0.8,
                "recall_at_k": 0.4,
                "f1_at_k": 0.53,
                "lift_at_k": 8.0,
                "false_positives_at_k": 2,
                "fraud_amount_recovered_at_k": 1000.0,
                "expected_investigation_value_at_k": 950.0,
                "cost_sensitive_utility_at_k": 900.0,
                "evaluation_scope": scope,
                "claim_id": "CLM-PRIVATE-MUST-BE-DROPPED",
            }
        ]
    ).to_csv(model / "top_k_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "threshold_strategy": "cost_sensitive",
                "threshold": 0.25,
                "selected_for_operation": True,
                "derived_on": "pre_final_calibration_interval",
                "investigation_cost_yen": 1000.0,
                "false_positive_penalty_yen": 500.0,
                "true_positives": 30,
                "precision": 0.5,
                "recall": 0.75,
                "false_positives": 20,
                "true_negatives": 900,
                "false_negatives": 10,
                "fraud_amount_recovered_yen": 1200.0,
                "evaluation_scope": scope,
            }
        ]
    ).to_csv(model / "threshold_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "selection_metric": "fraud_amount_recovered_at_1pct",
                "selection_metric_unit": "JPY",
                "selection_mean": 100.0,
                "selection_std": 5.0,
                "outer_folds": 5,
                "mean_pr_auc": 0.8,
                "std_pr_auc": 0.02,
                "selection_objective_requested": "fraud_amount_recovered_at_1pct",
                "fraud_amount_recovered_at_1pct": 100.0,
                "evaluation_scope": "development_nested_temporal_cv",
            }
        ]
    ).to_csv(model / "model_comparison.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "selection_metric": "fraud_amount_recovered_at_1pct",
                "selection_metric_unit": "JPY",
                "selection_mean": 100.0,
                "fraud_amount_recovered_at_1pct": 100.0,
            }
        ]
    ).to_csv(model / "nested_cv_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "bin": 1,
                "mean_predicted_probability": 0.1,
                "observed_fraction": 0.08,
                "count": 100,
                "evaluation_scope": scope,
            }
        ]
    ).to_csv(model / "calibration_curve.csv", index=False)
    _write_json(
        model / "final_test_partition_evidence.json",
        {
            "partition": {
                "rows": 1000,
                "date_min": "2025-01-18",
                "date_max": "2025-03-31",
                "label_status": "AVAILABLE",
                "positives": 50,
                "prevalence": 0.05,
            }
        },
    )
    scenario_manifest_path = scenario / "scenario_manifest.json"
    finalized_manifest = json.loads(
        scenario_manifest_path.read_text(encoding="utf-8")
    )
    finalized_manifest["stage_external_artifact_paths"] = {
        "model": ["checkpoints/final_test_access.json"]
    }
    _write_json(scenario_manifest_path, finalized_manifest)
    checkpoint_hashes = {}
    for stage in stages:
        stage_dir = scenario / stage
        stage_dir.mkdir(exist_ok=True)
        external_hashes = (
            {
                "checkpoints/final_test_access.json": _sha(
                    checkpoints / "final_test_access.json"
                )
            }
            if stage == "model"
            else {}
        )
        checkpoint_path = checkpoints / f"{stage}.json"
        _write_json(
            checkpoint_path,
            {
                "scenario_id": "confirmatory_seed_202611",
                "stage": stage,
                "status": "COMPLETE",
                "input_fingerprint": identity["fingerprint_sha256"],
                "runtime_seconds": 1.0,
                "output_hashes": _tree_hashes(stage_dir),
                "external_artifact_hashes": external_hashes,
            },
        )
        checkpoint_hashes[stage] = _sha(checkpoint_path)
    _write_json(
        scenario / "scenario_completion.json",
        {
            "scenario_id": "confirmatory_seed_202611",
            "status": "COMPLETE",
            "stage_count": len(stages),
            "stages": stages,
            "stage_checkpoint_sha256": checkpoint_hashes,
        },
    )
    return project, output


def test_export_confirmatory_evidence_validates_and_projects(tmp_path):
    project, output = _fixture(tmp_path)
    destination = tmp_path / "public"

    manifest = export_confirmatory_evidence(project, output, destination)

    result = pd.read_csv(destination / "confirmatory_result.csv").iloc[0]
    assert manifest["validation_status"] == "PASS"
    assert result["scenario_id"] == "confirmatory_seed_202611"
    assert result["selection_metric"] == "fraud_amount_recovered_at_1pct"
    assert result["selection_metric_unit"] == "JPY"
    assert result["pr_auc_definition"] == (
        "sklearn_average_precision_score_non_interpolated"
    )
    assert manifest["pr_auc_definition"] == result["pr_auc_definition"]
    assert result["generation_run_id"] == "run_confirmatory_202611"
    assert result["model_experiment_id"] == "exp_confirmatory_202611"
    assert result["pr_auc"] == 0.8
    assert result["evaluation_scope"] == (
        "precommitted_new_seed_single_access_final_interval"
    )
    assert set(
        pd.read_csv(destination / "confirmatory_top_k_curve.csv")["evaluation_scope"]
    ) == {"precommitted_new_seed_single_access_final_interval"}
    assert (
        "claim_id"
        not in pd.read_csv(destination / "confirmatory_top_k_curve.csv").columns
    )
    development = pd.read_csv(
        destination / "confirmatory_development_model_comparison.csv"
    ).iloc[0]
    assert development["selection_metric"] == "fraud_amount_recovered_at_1pct"
    assert development["selection_metric_unit"] == "JPY"
    assert development["fraud_amount_recovered_at_1pct"] == development[
        "selection_mean"
    ]
    assert {
        "final_feature_contract_audit.json",
        "model_categorical_value_provenance.csv",
        "clean_vs_injected_categorical_vocabulary.csv",
        "fraud_created_model_value_audit.csv",
        "fitted_transformed_feature_audit.csv",
        "fitted_transformed_feature_contract.json",
    }.issubset(manifest["source_artifact_sha256"])
    folds = pd.read_csv(
        destination / "confirmatory_development_fold_metrics.csv"
    )
    assert set(folds["outer_fold"]) == {1, 2, 3, 4, 5}
    assert set(folds["score_scale"]) == {"raw_model_probability"}
    ablation = pd.read_csv(
        destination / "confirmatory_development_ablation_summary.csv"
    )
    assert {
        "mean_pr_auc",
        "mean_fraud_amount_recovered_at_1pct_yen",
        "normalization_denominator_value_yen",
    }.issubset(ablation.columns)
    assert (
        ablation.loc[
            ablation["ablation_group"].eq("all_features"),
            "normalized_amount_recovery_vs_all_features",
        ].iloc[0]
        == 1.0
    )
    hyperparameters = json.loads(
        (
            destination / "confirmatory_selected_hyperparameters.json"
        ).read_text(encoding="utf-8")
    )
    assert hyperparameters["final_interval_used_for_selection"] is False


def test_export_confirmatory_evidence_rejects_protocol_or_ledger_tampering(tmp_path):
    project, output = _fixture(tmp_path)
    protocol = project / "configs" / "confirmatory_protocol_202611.yaml"
    protocol.write_text("tampered: true\n", encoding="utf-8")
    with pytest.raises(ConfirmatoryEvidenceError, match="attestation is stale"):
        export_confirmatory_evidence(project, output, tmp_path / "bad-protocol")

    project, output = _fixture(tmp_path / "second")
    mirror = output / "confirmatory_seed_202611" / "model" / "final_test_access.json"
    payload = json.loads(mirror.read_text(encoding="utf-8"))
    payload["access_count"] = 2
    _write_json(mirror, payload)
    _refresh_model_checkpoint(output)
    with pytest.raises(ConfirmatoryEvidenceError, match="ledgers differ"):
        export_confirmatory_evidence(project, output, tmp_path / "bad-ledger")


def test_export_scenario_mismatch_names_committed_protocol(tmp_path):
    project, output = _fixture(tmp_path)
    manifest_path = (
        output
        / "confirmatory_seed_202611"
        / "scenario_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["scenario"]["n_patients"] = 49_999
    _write_json(manifest_path, manifest)

    with pytest.raises(
        ConfirmatoryEvidenceError,
        match="committed confirmatory protocol",
    ):
        export_confirmatory_evidence(
            project,
            output,
            tmp_path / "bad-scenario",
        )


def test_export_confirmatory_evidence_rejects_metric_value_mismatch(tmp_path):
    project, output = _fixture(tmp_path)
    comparison_path = (
        output
        / "confirmatory_seed_202611"
        / "model"
        / "model_comparison.csv"
    )
    comparison = pd.read_csv(comparison_path)
    comparison.loc[:, "fraud_amount_recovered_at_1pct"] = 99.0
    comparison.to_csv(comparison_path, index=False)
    _refresh_model_checkpoint(output)

    with pytest.raises(
        ConfirmatoryEvidenceError,
        match="selection values do not reconcile",
    ):
        export_confirmatory_evidence(project, output, tmp_path / "bad-metric")


@pytest.mark.parametrize(
    "filename",
    [
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
    ],
)
def test_export_confirmatory_evidence_rejects_tampered_cv_trials(
    tmp_path,
    filename,
):
    project, output = _fixture(tmp_path)
    trial_path = (
        output
        / "confirmatory_seed_202611"
        / "model"
        / filename
    )
    trials = pd.read_csv(trial_path)
    selection_metric = "fraud_amount_recovered_at_1pct"
    trials.loc[0, "value"] = 200.0
    trials.loc[0, selection_metric] = 200.0
    trials.to_csv(trial_path, index=False)
    _refresh_model_checkpoint(output)

    with pytest.raises(ConfirmatoryEvidenceError, match="not hash-bound"):
        export_confirmatory_evidence(
            project,
            output,
            tmp_path / f"bad-{Path(filename).stem}",
        )


@pytest.mark.parametrize(
    "filename",
    [
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
    ],
)
def test_export_confirmatory_evidence_rejects_stale_optional_trial_hash(
    tmp_path,
    filename,
):
    project, output = _fixture(tmp_path)
    freeze_path = (
        output
        / "confirmatory_seed_202611"
        / "model"
        / "frozen_policy.json"
    )
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    key = f"{Path(filename).stem}_sha256"
    assert key not in freeze
    freeze[key] = "0" * 64
    _write_json(freeze_path, freeze)
    _refresh_freeze_bindings(output)

    with pytest.raises(ConfirmatoryEvidenceError, match="not hash-bound"):
        export_confirmatory_evidence(
            project,
            output,
            tmp_path / f"stale-{Path(filename).stem}",
        )


def test_export_confirmatory_evidence_rejects_unbound_access_audit(tmp_path):
    project, output = _fixture(tmp_path)
    scenario = output / "confirmatory_seed_202611"
    ledger_path = scenario / "checkpoints" / "final_test_access.json"
    mirror_path = scenario / "model" / "final_test_access.json"
    experiment_path = scenario / "model" / "experiment_manifest.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger.pop("fitted_transformed_feature_contract_sha256")
    _write_json(ledger_path, ledger)
    mirror_path.write_bytes(ledger_path.read_bytes())
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    experiment["final_test_access_sha256"] = _sha(mirror_path)
    experiment["durable_final_test_ledger_sha256"] = _sha(ledger_path)
    _write_json(experiment_path, experiment)
    _refresh_model_checkpoint(output)

    with pytest.raises(
        ConfirmatoryEvidenceError,
        match="Final-access ledger does not bind",
    ):
        export_confirmatory_evidence(project, output, tmp_path / "bad-audit-binding")
