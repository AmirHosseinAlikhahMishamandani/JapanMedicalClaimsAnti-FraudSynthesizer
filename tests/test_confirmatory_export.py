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


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "project"
    output = project / "outputs" / "confirmatory"
    scenario = output / "confirmatory_seed_202609"
    model = scenario / "model"
    checkpoints = scenario / "checkpoints"
    model.mkdir(parents=True)
    checkpoints.mkdir()
    protocol = project / "configs" / "confirmatory_protocol_202609.yaml"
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
        "scenario_id": "confirmatory_seed_202609",
        "scenario_seed": 202609,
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
            "selected_scenarios": ["confirmatory_seed_202609"],
            "confirmatory_scenario": "confirmatory_seed_202609",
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
        "scenario_id": "confirmatory_seed_202609",
        "seed": 202609,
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
                "scenario_id": "confirmatory_seed_202609",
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
            "scenario_id": "confirmatory_seed_202609",
            "status": "COMPLETE",
            "stages": stages,
            "stage_checkpoint_sha256": checkpoint_hashes,
        },
    )
    binding = {
        "schema_version": "confirmatory-protocol-binding-v1",
        "scenario_id": "confirmatory_seed_202609",
        "evidence_role": "independent_precommitted_confirmatory",
        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        "protocol_project_relative": "configs/confirmatory_protocol_202609.yaml",
        "protocol_sha256": _sha(protocol),
        "preaccess_attestation_project_relative": "confirmatory_preaccess_attestation.json",
        "preaccess_attestation_sha256": _sha(attestation_path),
        "execution_git_commit": identity["git_commit"],
        "execution_git_tree": identity["git_tree"],
        "execution_fingerprint_sha256": identity["fingerprint_sha256"],
        "bound_input_sha256": {"configs/example.yaml": "4" * 64},
    }
    binding_hash = _canonical_sha(binding)
    freeze_path = model / "frozen_policy.json"
    _write_json(
        freeze_path,
        {
            "frozen_at": "2026-07-23T00:00:00+00:00",
            "selected_model": "LogisticRegression",
            "selection_metric": "fraud_amount_recovered_at_1pct",
            "selection_value_development_nested_cv": 100.0,
            "final_test_start": "2025-01-18",
            "final_test_end": "2025-03-31",
            "final_test_rows": 1000,
            "confirmatory_protocol_binding": binding,
            "input_fingerprints": {
                "confirmatory_protocol_binding_sha256": binding_hash
            },
        },
    )
    ledger = {
        "status": "FINAL_TEST_EVALUATED_ONCE",
        "access_limit": 1,
        "access_count": 1,
        "freeze_sha256": _sha(freeze_path),
        "confirmatory_scenario_id": "confirmatory_seed_202609",
        "confirmatory_protocol_binding_sha256": binding_hash,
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
            "confirmatory_protocol_binding": binding,
            "confirmatory_protocol_binding_sha256": binding_hash,
            "freeze_sha256": _sha(freeze_path),
            "final_test_access_count": 1,
            "final_test_access_sha256": _sha(mirror_path),
            "durable_final_test_ledger_sha256": _sha(ledger_path),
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
                "selection_mean": 100.0,
                "selection_std": 5.0,
                "outer_folds": 5,
                "mean_pr_auc": 0.8,
                "std_pr_auc": 0.02,
                "selection_objective_requested": "fraud_amount_recovered_at_1pct",
                "evaluation_scope": "development_nested_temporal_cv",
            }
        ]
    ).to_csv(model / "model_comparison.csv", index=False)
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
    return project, output


def test_export_confirmatory_evidence_validates_and_projects(tmp_path):
    project, output = _fixture(tmp_path)
    destination = tmp_path / "public"

    manifest = export_confirmatory_evidence(project, output, destination)

    result = pd.read_csv(destination / "confirmatory_result.csv").iloc[0]
    assert manifest["validation_status"] == "PASS"
    assert result["scenario_id"] == "confirmatory_seed_202609"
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


def test_export_confirmatory_evidence_rejects_protocol_or_ledger_tampering(tmp_path):
    project, output = _fixture(tmp_path)
    protocol = project / "configs" / "confirmatory_protocol_202609.yaml"
    protocol.write_text("tampered: true\n", encoding="utf-8")
    with pytest.raises(ConfirmatoryEvidenceError, match="attestation is stale"):
        export_confirmatory_evidence(project, output, tmp_path / "bad-protocol")

    project, output = _fixture(tmp_path / "second")
    mirror = output / "confirmatory_seed_202609" / "model" / "final_test_access.json"
    payload = json.loads(mirror.read_text(encoding="utf-8"))
    payload["access_count"] = 2
    _write_json(mirror, payload)
    with pytest.raises(ConfirmatoryEvidenceError, match="ledgers differ"):
        export_confirmatory_evidence(project, output, tmp_path / "bad-ledger")
