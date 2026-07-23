"""Validate and export aggregate-only evidence for the preregistered confirmation."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import pandas as pd


SCENARIO_ID = "confirmatory_seed_202609"
EVIDENCE_ROLE = "independent_precommitted_confirmatory"
POOLING_POLICY = "excluded_from_primary_multiseed_aggregate"
PUBLIC_FINAL_SCOPE = "precommitted_new_seed_single_access_final_interval"
STAGE_ORDER = ("generate", "features", "model", "report", "readiness")
MODEL_COMPARISON_COLUMNS = (
    "model",
    "selection_metric",
    "selection_mean",
    "selection_std",
    "outer_folds",
    "mean_pr_auc",
    "std_pr_auc",
    "selection_objective_requested",
    "evaluation_scope",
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
    protocol_path = project_root / "configs" / "confirmatory_protocol_202609.yaml"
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
    freeze_path = model_dir / "frozen_policy.json"
    mirror_path = model_dir / "final_test_access.json"
    ledger_path = scenario_dir / "checkpoints" / "final_test_access.json"
    experiment_path = model_dir / "experiment_manifest.json"
    freeze = _read_json(freeze_path)
    mirror = _read_json(mirror_path)
    ledger = _read_json(ledger_path)
    experiment = _read_json(experiment_path)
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
        "scenario_seed": 202609,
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
        "selection_metric": freeze["selection_metric"],
        "selection_value_development_nested_cv": freeze[
            "selection_value_development_nested_cv"
        ],
        "final_test_start": freeze["final_test_start"],
        "final_test_end": freeze["final_test_end"],
        "final_test_rows": int(final_partition["rows"]),
        "final_test_positives": int(final_partition["positives"]),
        "final_test_prevalence": float(final_partition["prevalence"]),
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
        source_paths = {
            "execution_identity.json": output_root / "execution_identity.json",
            "confirmatory_preaccess_attestation.json": attestation_path,
            "scenario_manifest.json": scenario_dir / "scenario_manifest.json",
            "scenario_completion.json": scenario_dir / "scenario_completion.json",
            "frozen_policy.json": freeze_path,
            "final_test_access.json": mirror_path,
            "durable_final_test_access.json": ledger_path,
            "experiment_manifest.json": experiment_path,
            "metrics_summary.csv": metrics_path,
            "bootstrap_confidence_intervals.csv": bootstrap_path,
            "top_k_metrics.csv": top_k_path,
            "threshold_metrics.csv": threshold_path,
            "model_comparison.csv": model_comparison_path,
            "calibration_curve.csv": calibration_curve_path,
            "final_test_partition_evidence.json": final_partition_path,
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
            "schema_version": "confirmatory-evidence-export-v1",
            "scenario_id": SCENARIO_ID,
            "evidence_role": EVIDENCE_ROLE,
            "pooling_policy": POOLING_POLICY,
            "public_final_scope": PUBLIC_FINAL_SCOPE,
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
        or attestation.get("scenario_seed") != 202609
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
        "seed": 202609,
        "n_patients": 50_000,
        "n_episodes": 150_000,
        "requested_mutation_event_rate": 0.03,
        "composition_id": "equal_allocation",
        "generator_mode": "corrected_primary",
    }
    if any(scenario.get(key) != value for key, value in expected.items()):
        raise ConfirmatoryEvidenceError(
            "Scenario manifest differs from preregistration."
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
    if not isinstance(declared_hashes, dict):
        raise ConfirmatoryEvidenceError("Scenario completion lacks checkpoint hashes.")
    for stage, checkpoint in checkpoints.items():
        path = scenario_dir / "checkpoints" / f"{stage}.json"
        if (
            checkpoint.get("status") != "COMPLETE"
            or checkpoint.get("scenario_id") != SCENARIO_ID
            or checkpoint.get("stage") != stage
            or checkpoint.get("input_fingerprint") != execution_fingerprint
            or declared_hashes.get(stage) != _sha256(path)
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
