import csv
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest
from pypdf import PdfWriter

from japan_claims_anti_fraud.release_builder import (
    ReleaseItem,
    build_revision_release,
)


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "build_v13_submission_package.py"
)
SPEC = importlib.util.spec_from_file_location("v13_submission_package", SCRIPT)
assert SPEC and SPEC.loader
package = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = package
SPEC.loader.exec_module(package)


REMOTE_RELEASES: dict[str, object] = {}


def test_asset_assembler_is_bound_in_closed_release_contract():
    assembler = "scripts/assemble_v13_complete_manuscript_assets.py"

    assert assembler in package.POST_EXECUTION_ALLOWED_CHANGED_PATHS
    assert assembler in package.DERIVED_TOOL_PATHS


@pytest.fixture(autouse=True)
def _authoritative_github(monkeypatch):
    REMOTE_RELEASES.clear()

    def github_json(url):
        return REMOTE_RELEASES["json"][url]

    def github_bytes(url):
        return REMOTE_RELEASES["assets"][url]

    def compile_extracted_archive(archive_path, *, expected_clean_pdf):
        with zipfile.ZipFile(archive_path) as archive:
            source_name = f"{package.LATEX_ROOT}/manuscript.tex"
            source_payload = archive.read(source_name)
        digest = package._sha256(expected_clean_pdf)
        return {
            "status": "PASS",
            "source_path": "manuscript.tex",
            "source_sha256": package._sha256_bytes(source_payload),
            "compiled_pdf_sha256": digest,
            "expected_clean_pdf_sha256": digest,
            "byte_identical_to_final_clean_pdf": True,
            "tectonic_log_sha256": "f" * 64,
        }

    monkeypatch.setattr(package, "_github_json", github_json)
    monkeypatch.setattr(package, "_github_bytes", github_bytes)
    monkeypatch.setattr(
        package,
        "_compile_extracted_latex_archive",
        compile_extracted_archive,
    )


def _write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def _write_pdf(path: Path, title: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.add_metadata({"/Title": title})
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _git_bytes(repo: Path, *args: str) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
    )
    return completed.stdout


def _mapping(
    source: Path,
    archive_path: str,
    role: str,
    aggregation_level: str | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        "source": str(source.resolve()),
        "archive_path": archive_path,
        "role": role,
    }
    if aggregation_level is not None:
        result["aggregation_level"] = aggregation_level
    return result


def _write_json(path: Path, payload: object) -> Path:
    return _write(
        path,
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
    )


def _write_csv(
    path: Path,
    columns: tuple[str, ...],
    rows: list[dict[str, object]],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(columns),
        extrasaction="raise",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return _write(path, buffer.getvalue())


def _production_release_items(
    release_input: Path,
    *,
    repository: Path,
    release_tag: str,
    release_url: str,
    previous_tag: str,
    previous_url: str,
    code_commit: str,
    git_tree: str,
    protocol_commit: str,
    execution_commit: str,
    execution_git_tree: str,
    confirmatory_run_ids: dict[str, str],
    historical_aggregate_run_id: str,
    primary_diagnostic_run_ids: dict[str, str],
) -> tuple[list[ReleaseItem], dict[str, Path | str]]:
    """Create the full production-shaped release graph used by the consumer."""

    protocol_payload = _git_bytes(
        repository,
        "show",
        f"{protocol_commit}:{package.CONFIRMATORY_PROTOCOL_PATH}",
    )
    protocol_sha256 = package._sha256_bytes(protocol_payload)
    freeze_sha256 = "b" * 64
    access_sha256 = "c" * 64
    special_sources: dict[str, Path] = {}
    changed_files: dict[str, dict[str, str | None]] = {}
    for relative in package.POST_EXECUTION_ALLOWED_CHANGED_PATHS:
        public_payload = _git_bytes(
            repository,
            "show",
            f"{code_commit}:{relative}",
        )
        execution_exists = subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "cat-file",
                "-e",
                f"{execution_commit}:{relative}",
            ],
            check=False,
            capture_output=True,
        ).returncode == 0
        execution_payload = (
            _git_bytes(
                repository,
                "show",
                f"{execution_commit}:{relative}",
            )
            if execution_exists
            else None
        )
        changed_files[relative] = {
            "status": "M" if execution_exists else "A",
            "execution_blob_sha256": (
                package._sha256_bytes(execution_payload)
                if execution_payload is not None
                else None
            ),
            "public_blob_sha256": package._sha256_bytes(public_payload),
        }
    post_execution_audit: dict[str, object] = {
        "schema_version": package.POST_EXECUTION_CHANGE_AUDIT_SCHEMA,
        "status": "PASS",
        "protocol_commit": protocol_commit,
        "execution_commit": execution_commit,
        "execution_git_tree": execution_git_tree,
        "code_commit": code_commit,
        "public_commit": code_commit,
        "public_git_tree": git_tree,
        "allowed_changed_paths": list(
            package.POST_EXECUTION_ALLOWED_CHANGED_PATHS
        ),
        "observed_changed_paths": list(
            package.POST_EXECUTION_ALLOWED_CHANGED_PATHS
        ),
        "changed_path_set_sha256": package._records_sha256(
            list(package.POST_EXECUTION_ALLOWED_CHANGED_PATHS)
        ),
        "changed_files": changed_files,
        "changed_file_records_sha256": package._records_sha256(
            changed_files
        ),
        "evaluation_affecting_path_changed": False,
    }
    post_execution_audit["audit_payload_sha256"] = (
        package._records_sha256(post_execution_audit)
    )
    derived_tool_sha256 = {
        relative: package._sha256_bytes(
            _git_bytes(repository, "show", f"{code_commit}:{relative}")
        )
        for relative in package.DERIVED_TOOL_PATHS
    }
    execution_identity_base = {
        "schema_version": "revision-execution-identity-v2",
        "git_commit": execution_commit,
        "git_tree": execution_git_tree,
        "input_file_sha256": {"fixture": "d" * 64},
    }
    execution_identity = {
        **execution_identity_base,
        "fingerprint_sha256": package._records_sha256(
            execution_identity_base
        ),
    }
    for archive_path in (
        "historical_corrected/provenance/execution_identity.json",
        "confirmatory/provenance/execution_identity.json",
    ):
        special_sources[archive_path] = _write_json(
            release_input / "payload" / archive_path,
            execution_identity,
        )
    confirmatory_manifest = _write_json(
        release_input / package.V13_RELEASE_CONFIRMATORY_MANIFEST_PATH,
        {
            "schema_version": "confirmatory-evidence-export-v2",
            "validation_status": "PASS",
            "scenario_id": "confirmatory_seed_202611",
            "code_commit": execution_commit,
            "run_ids": confirmatory_run_ids,
            "protocol_sha256": protocol_sha256,
            "freeze_sha256": freeze_sha256,
            "final_test_access_ledger_sha256": access_sha256,
        },
    )
    special_sources[
        package.V13_RELEASE_CONFIRMATORY_MANIFEST_PATH
    ] = confirmatory_manifest
    historical_manifest = _write_json(
        release_input / package.V13_RELEASE_HISTORICAL_MANIFEST_PATH,
        {
            "schema_version": "ten-scenario-corrected-aggregate-v2",
            "status": "COMPLETE",
            "pr_auc_definition": package.V13_PR_AUC_DEFINITION,
            "summary_count_field": "n_scenarios",
            "comparison_metric_units": (
                package.V13_HISTORICAL_COMPARISON_METRIC_UNITS
            ),
            "aggregate_run_id": historical_aggregate_run_id,
            "primary_diagnostic_run_ids": primary_diagnostic_run_ids,
            "scenario_ids": list(package.V13_HISTORICAL_SCENARIO_IDS),
        },
    )
    special_sources[
        package.V13_RELEASE_HISTORICAL_MANIFEST_PATH
    ] = historical_manifest
    supersession_notice = _write(
        release_input / package.V12_SUPERSESSION_NOTICE_PATH,
        (
            f"# {previous_tag} superseded\n\n"
            f"The release {previous_tag} at {previous_url} is superseded by "
            f"{release_tag} at {release_url}.\n"
        ),
    )
    special_sources[package.V12_SUPERSESSION_NOTICE_PATH] = supersession_notice
    special_sources[package.V13_RELEASE_README_PATH] = _write(
        release_input / package.V13_RELEASE_README_PATH,
        (
            f"# {release_tag}\n\n"
            f"Confirmatory run: {confirmatory_run_ids['combined_run_id']}\n\n"
            f"Historical aggregate: {historical_aggregate_run_id}\n"
        ),
    )
    special_sources["provenance/dual_provenance_manifest.json"] = _write_json(
        release_input / "provenance/dual_provenance_manifest.json",
        {
            "schema_version": "jdsa-dual-provenance-release-v3",
            "release_id": release_tag,
            "public_code": {
                "code_commit": code_commit,
                "public_commit": code_commit,
                "git_tree": git_tree,
                "protocol_commit": protocol_commit,
                "execution_commit": execution_commit,
                "execution_git_tree": execution_git_tree,
                "post_execution_change_audit_sha256": (
                    post_execution_audit["audit_payload_sha256"]
                ),
                "derived_tool_sha256": derived_tool_sha256,
            },
            "historical_corrected": {
                "evidence_role": (
                    "corrected_diagnostic_supporting_with_prior_campaign_access"
                ),
                "code_commit": execution_commit,
                "git_tree": execution_git_tree,
                "execution_fingerprint_sha256": execution_identity[
                    "fingerprint_sha256"
                ],
                "scenario_ids": list(package.V13_HISTORICAL_SCENARIO_IDS),
            },
            "confirmatory": {
                "evidence_role": "independent_precommitted_confirmatory",
                "pooling_policy": (
                    "excluded_from_primary_multiseed_aggregate"
                ),
                "code_commit": execution_commit,
                "git_tree": execution_git_tree,
                "execution_fingerprint_sha256": execution_identity[
                    "fingerprint_sha256"
                ],
                "scenario_id": "confirmatory_seed_202611",
                "protocol_sha256": protocol_sha256,
                "freeze_sha256": freeze_sha256,
                "access_ledger_sha256": access_sha256,
                "evidence_manifest_sha256": package._sha256(
                    confirmatory_manifest
                ),
            },
            "confidential_or_real_claim_data_included": False,
            "row_level_synthetic_data_included": False,
            "rights_unresolved_reference_data_included": False,
            "manuscript_or_reviewer_response_included": False,
        },
    )
    confirmatory_run_id = confirmatory_run_ids["combined_run_id"]
    selected_model = "logistic"
    final_scope = "precommitted_new_seed_single_access_final_interval"
    special_sources["confirmatory/evidence/confirmatory_result.csv"] = (
        _write_csv(
            release_input
            / "payload"
            / "confirmatory/evidence/confirmatory_result.csv",
            (
                "scenario_id",
                "evidence_role",
                "pooling_policy",
                "scenario_seed",
                "generation_run_id",
                "model_experiment_id",
                "combined_run_id",
                "selected_model",
                "pr_auc",
                "pr_auc_definition",
                "operating_threshold_strategy",
                "operating_threshold",
                "operating_precision",
                "operating_recall",
                "evaluation_scope",
                "access_limit",
                "access_count",
                "final_test_access_ledger_sha256",
            ),
            [
                {
                    "scenario_id": "confirmatory_seed_202611",
                    "evidence_role": (
                        "independent_precommitted_confirmatory"
                    ),
                    "pooling_policy": (
                        "excluded_from_primary_multiseed_aggregate"
                    ),
                    "scenario_seed": package.CONFIRMATORY_SEED,
                    "generation_run_id": confirmatory_run_ids[
                        "generation_run_id"
                    ],
                    "model_experiment_id": confirmatory_run_ids[
                        "model_experiment_id"
                    ],
                    "combined_run_id": confirmatory_run_id,
                    "selected_model": selected_model,
                    "pr_auc": 0.81,
                    "pr_auc_definition": (
                        "sklearn_average_precision_score_non_interpolated"
                    ),
                    "operating_threshold_strategy": "cost_sensitive",
                    "operating_threshold": 0.42,
                    "operating_precision": 0.8,
                    "operating_recall": 0.7,
                    "evaluation_scope": final_scope,
                    "access_limit": 1,
                    "access_count": 1,
                    "final_test_access_ledger_sha256": access_sha256,
                }
            ],
        )
    )
    special_sources[
        "confirmatory/evidence/confirmatory_selected_hyperparameters.json"
    ] = _write_json(
        release_input
        / "payload"
        / "confirmatory/evidence/confirmatory_selected_hyperparameters.json",
        {
            "schema_version": "confirmatory-selected-hyperparameters-v1",
            "scenario_id": "confirmatory_seed_202611",
            "scenario_seed": package.CONFIRMATORY_SEED,
            "run_id": confirmatory_run_id,
            "generation_run_id": confirmatory_run_ids["generation_run_id"],
            "model_experiment_id": confirmatory_run_ids[
                "model_experiment_id"
            ],
            "selected_model": selected_model,
            "selected_hyperparameters": {
                "C": 1.0,
                "class_weight": "balanced",
            },
            "selection_metric": "fraud_amount_recovered_at_1pct",
            "selection_metric_unit": "JPY",
            "selection_scope": "development_only_final_inner_temporal_cv",
            "metric_fallback_permitted": False,
            "final_interval_used_for_selection": False,
        },
    )
    special_sources[
        "confirmatory/evidence/"
        "confirmatory_development_model_comparison.csv"
    ] = _write_csv(
        release_input
        / "payload"
        / "confirmatory/evidence/"
        "confirmatory_development_model_comparison.csv",
        (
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
        ),
        [
            {
                "model": selected_model,
                "selection_metric": "fraud_amount_recovered_at_1pct",
                "selection_metric_unit": "JPY",
                "selection_mean": 800000,
                "selection_std": 10000,
                "outer_folds": 5,
                "mean_pr_auc": 0.8,
                "std_pr_auc": 0.01,
                "selection_objective_requested": (
                    "fraud_amount_recovered_at_1pct"
                ),
                "evaluation_scope": (
                    "confirmatory_development_nested_temporal_cv"
                ),
                "fraud_amount_recovered_at_1pct": 800000,
            }
        ],
    )
    fold_columns = (
        "run_id",
        "scenario_id",
        "evidence_role",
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
        "selection_metric",
        "selection_metric_unit",
        "selection_value",
        "pr_auc_definition",
        "score_scale",
        "raw_or_calibrated_scores",
    )
    special_sources[
        "confirmatory/evidence/confirmatory_development_fold_metrics.csv"
    ] = _write_csv(
        release_input
        / "payload"
        / "confirmatory/evidence/confirmatory_development_fold_metrics.csv",
        fold_columns,
        [
            {
                "run_id": confirmatory_run_id,
                "scenario_id": "confirmatory_seed_202611",
                "evidence_role": "independent_precommitted_confirmatory",
                "outer_fold": fold,
                "model": selected_model,
                "best_params": '{"C":1.0}',
                "inner_best_value": 800000 + fold,
                "roc_auc": 0.9,
                "pr_auc": 0.79 + fold / 100,
                "brier_score": 0.1,
                "ece": 0.02,
                "fraud_amount_recovered_at_1pct": 800000 + fold,
                "precision_at_1pct": 0.8,
                "train_rows": 1000,
                "validation_rows": 200,
                "train_start_date": "2020-01-01",
                "train_end_date": "2020-12-31",
                "validation_start_date": "2021-01-01",
                "validation_end_date": "2021-03-31",
                "provider_train_validation_overlap": 0,
                "patient_train_validation_overlap": 0,
                "provider_disjoint_guard_applied": True,
                "evaluation_scope": (
                    "confirmatory_pre_final_development_nested_temporal_"
                    "outer_fold"
                ),
                "selection_metric": "fraud_amount_recovered_at_1pct",
                "selection_metric_unit": "JPY",
                "selection_value": 800000 + fold,
                "pr_auc_definition": (
                    "sklearn_average_precision_score_non_interpolated"
                ),
                "score_scale": "raw_model_probability",
                "raw_or_calibrated_scores": "raw",
            }
            for fold in range(1, 6)
        ],
    )
    threshold_rows = [
        ("top_1pct", 0.21, False, 0.9, 0.3),
        ("youden_j", 0.31, False, 0.75, 0.75),
        ("cost_sensitive", 0.42, True, 0.8, 0.7),
        ("max_f1", 0.47, False, 0.82, 0.64),
        ("fixed_0_50", 0.5, False, 0.85, 0.6),
    ]
    special_sources[
        "confirmatory/evidence/confirmatory_threshold_metrics.csv"
    ] = _write_csv(
        release_input
        / "payload"
        / "confirmatory/evidence/confirmatory_threshold_metrics.csv",
        (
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
        ),
        [
            {
                "threshold_strategy": strategy,
                "threshold": threshold,
                "selected_for_operation": selected,
                "derived_on": "pre_final_calibration_interval",
                "investigation_cost_yen": 1000,
                "false_positive_penalty_yen": 100,
                "evaluation_scope": final_scope,
                "true_positives": 80,
                "false_positives": 20,
                "true_negatives": 800,
                "false_negatives": 20,
                "precision": precision,
                "recall": recall,
                "fraud_amount_recovered_yen": 800000,
            }
            for strategy, threshold, selected, precision, recall
            in threshold_rows
        ],
    )
    special_sources[
        "confirmatory/evidence/confirmatory_top_k_curve.csv"
    ] = _write_csv(
        release_input
        / "payload"
        / "confirmatory/evidence/confirmatory_top_k_curve.csv",
        (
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
        ),
        [
            {
                "model": selected_model,
                "k": 0.01,
                "reviewed_claims": 100,
                "precision_at_k": 0.8,
                "recall_at_k": 0.4,
                "f1_at_k": 0.533333,
                "lift_at_k": 8,
                "fraud_amount_recovered_at_k": 800000,
                "false_positives_at_k": 20,
                "expected_investigation_value_at_k": 700000,
                "cost_sensitive_utility_at_k": 698000,
                "evaluation_scope": final_scope,
            }
        ],
    )
    special_sources[
        "confirmatory/evidence/confirmatory_calibration_curve.csv"
    ] = _write_csv(
        release_input
        / "payload"
        / "confirmatory/evidence/confirmatory_calibration_curve.csv",
        (
            "bin",
            "mean_predicted_probability",
            "observed_fraction",
            "count",
            "evaluation_scope",
        ),
        [
            {
                "bin": f"({index / 10:.1f}, {(index + 1) / 10:.1f}]",
                "mean_predicted_probability": (index + 0.5) / 10,
                "observed_fraction": (index + 0.6) / 10,
                "count": 100,
                "evaluation_scope": final_scope,
            }
            for index in range(10)
        ],
    )
    special_sources[
        "confirmatory/feature_contract/final_feature_contract_audit.json"
    ] = _write_json(
        release_input
        / "payload"
        / "confirmatory/feature_contract/final_feature_contract_audit.json",
        {
            "schema_version": "final-feature-contract-audit-v1",
            "policy_id": "fixture-policy",
            "policy_sha256": protocol_sha256,
            "status": "PASS",
            "fail_closed": True,
            "default_injected_only_action": "block_run",
            "final_model_feature_count": 2,
            "final_model_features": ["safe_a", "safe_b"],
            "categorical_model_feature_count": 0,
            "categorical_model_features": [],
            "static_excluded_categorical_features": [],
            "audited_category_value_count": 0,
            "blocked_model_value_count": 0,
            "blocked_model_features": [],
            "missing_policy_features": [],
            "missing_projection_features": [],
            "exact_matrix_field_scan": {
                "passed": True,
                "blocked_columns": [],
                "textual_leakage_columns": [],
            },
            "fraud_mechanism_semantics_are_audit_only": True,
        },
    )
    primary_seeds = (202604, 202605, 202606, 202607, 202608)
    special_sources[
        "historical_corrected/aggregate_primary/multi_seed_values.csv"
    ] = _write_csv(
        release_input
        / "payload"
        / "historical_corrected/aggregate_primary/multi_seed_values.csv",
        (
            "scenario_id",
            "seed",
            "pr_auc",
            "roc_auc",
            "brier_score",
            "ece",
            "precision_at_1pct",
            "recall_at_1pct",
            "fraud_amount_recovered_at_1pct",
            "final_test_access_count",
        ),
        [
            {
                "scenario_id": f"primary_seed_{seed}",
                "seed": seed,
                "pr_auc": 0.76 + index / 100,
                "roc_auc": 0.86 + index / 100,
                "brier_score": 0.1,
                "ece": 0.02,
                "precision_at_1pct": 0.7,
                "recall_at_1pct": 0.3,
                "fraud_amount_recovered_at_1pct": 700000 + index,
                "final_test_access_count": 1,
            }
            for index, seed in enumerate(primary_seeds)
        ],
    )
    ten_rows = [
        {
            "scenario_id": scenario_id,
            "seed": package._HISTORICAL_SEED_BY_SCENARIO[scenario_id],
            "pr_auc": (
                0.76 + index / 100
                if index < 5
                else 0.71 + index / 100
            ),
            "roc_auc": 0.81 + index / 100,
            "brier_score": 0.1 + index / 1000,
            "ece": 0.02 + index / 1000,
            "precision_at_1pct": 0.61 + index / 100,
            "recall_at_1pct": 0.21 + index / 100,
            "fraud_amount_recovered_at_1pct": 700000 + index,
            "pr_auc_definition": package.V13_PR_AUC_DEFINITION,
        }
        for index, scenario_id in enumerate(
            package.V13_HISTORICAL_SCENARIO_IDS
        )
    ]
    special_sources[
        "historical_corrected/aggregate_ten_scenario/"
        "ten_scenario_corrected_values.csv"
    ] = _write_csv(
        release_input
        / "payload"
        / "historical_corrected/aggregate_ten_scenario/"
        "ten_scenario_corrected_values.csv",
        (
            "scenario_id",
            "seed",
            "pr_auc",
            "roc_auc",
            "brier_score",
            "ece",
            "precision_at_1pct",
            "recall_at_1pct",
            "fraud_amount_recovered_at_1pct",
            "pr_auc_definition",
        ),
        ten_rows,
    )
    mechanism_metrics = (
        "pr_auc",
        "roc_auc",
        "precision_at_1pct",
        "amount_recovered_at_1pct",
    )
    special_sources[
        "historical_corrected/aggregate_ten_scenario/"
        "ten_scenario_per_mechanism_summary.csv"
    ] = _write_csv(
        release_input
        / "payload"
        / "historical_corrected/aggregate_ten_scenario/"
        "ten_scenario_per_mechanism_summary.csv",
        (
            "label_level",
            "label_value",
            "metric",
            "metric_unit",
            "n_scenarios",
            "mean",
            "standard_deviation",
            "minimum",
            "maximum",
            "median",
        ),
        [
            {
                "label_level": "mechanism",
                "label_value": "upcoding",
                "metric": metric,
                "metric_unit": (
                    "JPY"
                    if metric == "amount_recovered_at_1pct"
                    else (
                        "proportion"
                        if metric == "precision_at_1pct"
                        else "unitless"
                    )
                ),
                "n_scenarios": 10,
                "mean": 0.77 + index / 100,
                "standard_deviation": 0.01,
                "minimum": 0.7,
                "maximum": 0.9,
                "median": 0.78,
            }
            for index, metric in enumerate(mechanism_metrics)
        ],
    )
    subtype_metrics = (
        "fraud_type_weight",
        "fraud_type_weight_share",
        "requested_count",
        "eligible_count",
        "planned_count",
        "skipped_count",
        "attempted_mutation_count",
        "successful_mutation_event_count",
        "failed_mutation_count",
        "inserted_claim_count",
        "unique_affected_claim_count",
        "unique_affected_patient_count",
        "unique_affected_provider_count",
        "final_label_row_count",
        "independently_recomputed_delta_points",
        "independently_recomputed_delta_yen",
    )
    special_sources[
        "historical_corrected/aggregate_primary/"
        "multi_seed_fraud_subtype_summary.csv"
    ] = _write_csv(
        release_input
        / "payload"
        / "historical_corrected/aggregate_primary/"
        "multi_seed_fraud_subtype_summary.csv",
        (
            "fraud_mechanism",
            "fraud_subtype",
            "metric",
            "n_seeds",
            "mean",
            "standard_deviation",
            "minimum",
            "maximum",
            "median",
        ),
        [
            {
                "fraud_mechanism": "upcoding",
                "fraud_subtype": "billing",
                "metric": metric,
                "n_seeds": 5,
                "mean": index + 1,
                "standard_deviation": 0.1,
                "minimum": index,
                "maximum": index + 2,
                "median": index + 1,
            }
            for index, metric in enumerate(subtype_metrics)
        ],
    )
    ablation_groups = (
        "all_features",
        "minus_graph",
        "minus_temporal",
        "minus_clinical",
        "minus_amount",
        "only_amount",
        "only_graph",
        "only_temporal",
        "only_japan_reference_calibrated",
    )
    special_sources[
        "historical_corrected/aggregate_ten_scenario/"
        "primary_corrected_ablation_summary.csv"
    ] = _write_csv(
        release_input
        / "payload"
        / "historical_corrected/aggregate_ten_scenario/"
        "primary_corrected_ablation_summary.csv",
        (
            "run_id",
            "scenario_id",
            "evidence_role",
            "ablation_group",
            "model_family",
            "feature_count_min",
            "feature_count_max",
            "corrected_frozen_feature_count",
            "outer_fold_count",
            "outer_fold_ids",
            "method",
            "evaluation_scope",
            "score_scale",
            "raw_or_calibrated_scores",
            "pr_auc_definition",
            "mean_pr_auc",
            "std_pr_auc",
            "amount_recovery_metric",
            "mean_fraud_amount_recovered_at_1pct_yen",
            "std_fraud_amount_recovered_at_1pct_yen",
            "normalization_denominator_metric",
            "normalization_denominator_value_yen",
            "normalized_amount_recovery_vs_all_features",
            "selection_metric",
            "selection_metric_unit",
            "selection_mean",
            "selection_std",
            "metric_fallback_permitted",
        ),
        [
            {
                "run_id": primary_diagnostic_run_ids["combined_run_id"],
                "scenario_id": "primary_seed_202604",
                "evidence_role": "corrected_primary_diagnostic",
                "ablation_group": group,
                "model_family": selected_model,
                "feature_count_min": 50 + index,
                "feature_count_max": 50 + index,
                "corrected_frozen_feature_count": 75,
                "outer_fold_count": 5,
                "outer_fold_ids": "1|2|3|4|5",
                "method": (
                    "pre_final_temporal_development_feature_family_retraining"
                ),
                "evaluation_scope": (
                    "pre_final_development_temporal_outer_folds"
                ),
                "score_scale": "raw_model_probability",
                "raw_or_calibrated_scores": "raw",
                "pr_auc_definition": (
                    "sklearn_average_precision_score_non_interpolated"
                ),
                "mean_pr_auc": 0.7 + index / 100,
                "std_pr_auc": 0.01,
                "amount_recovery_metric": (
                    "exact_fraud_amount_recovered_at_1pct"
                ),
                "mean_fraud_amount_recovered_at_1pct_yen": (
                    700000 + index
                ),
                "std_fraud_amount_recovered_at_1pct_yen": 1000,
                "normalization_denominator_metric": (
                    "all_features_mean_fraud_amount_recovered_at_1pct_yen"
                ),
                "normalization_denominator_value_yen": 700000,
                "normalized_amount_recovery_vs_all_features": (
                    1 + index / 100
                ),
                "selection_metric": "fraud_amount_recovered_at_1pct",
                "selection_metric_unit": "JPY",
                "selection_mean": 700000 + index,
                "selection_std": 1000,
                "metric_fallback_permitted": False,
            }
            for index, group in enumerate(ablation_groups)
        ],
    )

    public_source_paths = _git(
        repository,
        "ls-tree",
        "-r",
        "--name-only",
        code_commit,
        "--",
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "main.py",
        "src",
        "configs",
        "scripts",
        "docs",
    ).splitlines()
    for relative in public_source_paths:
        special_sources[f"code/{relative}"] = repository / relative

    payload_paths = {
        *package.V13_RELEASE_REQUIRED_PATHS,
        "provenance/dual_provenance_manifest.json",
        *(f"code/{relative}" for relative in public_source_paths),
        "historical_corrected/provenance/execution_identity.json",
        "confirmatory/provenance/execution_identity.json",
        "confirmatory/provenance/preaccess_attestation.json",
        "confirmatory/provenance/orchestration_plan.json",
        "confirmatory/provenance/orchestration_completion.json",
        "confirmatory/provenance/scenario_manifest.json",
        "confirmatory/provenance/scenario_completion.json",
        "confirmatory/provenance/frozen_policy.json",
        "confirmatory/provenance/final_test_access.json",
        "confirmatory/provenance/experiment_manifest.json",
        "confirmatory/provenance/split_manifest.json",
        "confirmatory/provenance/final_test_partition_evidence.json",
        *(
            f"historical_corrected/aggregate_primary/{name}"
            for name in package.V13_RELEASE_PRIMARY_AGGREGATE_FILES
        ),
        *(
            "historical_corrected/aggregate_ten_scenario/"
            f"{name}"
            for name in package.V13_RELEASE_CORRECTED_AGGREGATE_FILES
        ),
        *(
            f"confirmatory/evidence/{name}"
            for name in package.V13_RELEASE_CONFIRMATORY_EVIDENCE_FILES
        ),
        *(
            f"confirmatory/feature_contract/{name}"
            for name in package.V13_RELEASE_FEATURE_CONTRACT_FILES
        ),
        *(
            path
            for scenario_id in package.V13_HISTORICAL_SCENARIO_IDS
            for path in (
                "historical_corrected/scenarios/"
                f"{scenario_id}/scenario_manifest.json",
                "historical_corrected/scenarios/"
                f"{scenario_id}/scenario_completion.json",
                *(
                    "historical_corrected/scenarios/"
                    f"{scenario_id}/model/{name}"
                    for name in package.V13_RELEASE_SCENARIO_MODEL_ESSENTIALS
                ),
            )
        ),
    }
    payload_paths.discard("provenance/release_transform_manifest.json")
    payload_paths.discard("release_manifest.json")
    for archive_path in sorted(
        payload_paths - {package.V13_RELEASE_INVENTORY_PATH}
    ):
        if archive_path in special_sources:
            continue
        source = release_input / "payload" / archive_path
        suffix = source.suffix.lower()
        if suffix == ".json":
            special_sources[archive_path] = _write_json(
                source,
                {
                    "schema_version": "v13-fixture-evidence-v1",
                    "status": "PASS",
                    "artifact": archive_path,
                },
            )
        elif suffix == ".csv":
            special_sources[archive_path] = _write(
                source,
                "metric,value\naggregate,1\n",
            )
        elif suffix in {".py", ".toml", ".yaml"}:
            special_sources[archive_path] = _write(
                source,
                f"# public fixture for {archive_path}\n",
            )
        else:
            special_sources[archive_path] = _write(
                source,
                f"Public fixture for {archive_path}.\n",
            )

    archive_paths = sorted(
        {
            *payload_paths,
            "provenance/release_transform_manifest.json",
            "release_manifest.json",
        }
    )
    inventory = _write_json(
        release_input / package.V13_RELEASE_INVENTORY_PATH,
        {
            "schema_version": package.V13_RELEASE_INVENTORY_SCHEMA,
            "release_tag": release_tag,
            "release_url": release_url,
            "code_commit": code_commit,
            "public_commit": code_commit,
            "git_tree": git_tree,
            "protocol_commit": protocol_commit,
            "execution_commit": execution_commit,
            "execution_git_tree": execution_git_tree,
            "post_execution_change_audit": post_execution_audit,
            "derived_tool_sha256": derived_tool_sha256,
            "confirmatory": {
                "path": package.V13_RELEASE_CONFIRMATORY_MANIFEST_PATH,
                "private_source_sha256": package._sha256(
                    confirmatory_manifest
                ),
                "seed": package.CONFIRMATORY_SEED,
                "run_ids": confirmatory_run_ids,
                "protocol_sha256": protocol_sha256,
                "freeze_sha256": freeze_sha256,
                "final_test_access_ledger_sha256": access_sha256,
            },
            "historical": {
                "path": package.V13_RELEASE_HISTORICAL_MANIFEST_PATH,
                "private_source_sha256": package._sha256(
                    historical_manifest
                ),
                "aggregate_run_id": historical_aggregate_run_id,
                "primary_diagnostic_run_ids": primary_diagnostic_run_ids,
                "scenario_ids": list(package.V13_HISTORICAL_SCENARIO_IDS),
            },
            "archive_graph": {
                "schema_version": package.V13_RELEASE_GRAPH_SCHEMA,
                "archive_paths": archive_paths,
                "archive_file_count": len(archive_paths),
                "path_set_sha256": package._records_sha256(archive_paths),
            },
            "v12_supersession": {
                "status": "SUPERSEDED_BY_V13",
                "previous_tag": previous_tag,
                "previous_url": previous_url,
                "replacement_tag": release_tag,
                "replacement_url": release_url,
                "notice_path": package.V12_SUPERSESSION_NOTICE_PATH,
                "private_source_sha256": package._sha256(
                    supersession_notice
                ),
            },
        },
    )
    special_sources[package.V13_RELEASE_INVENTORY_PATH] = inventory
    assert set(special_sources) == payload_paths
    return (
        [
            ReleaseItem(special_sources[path], path)
            for path in sorted(payload_paths)
        ],
        {
            "confirmatory_manifest": confirmatory_manifest,
            "historical_manifest": historical_manifest,
            "supersession_notice": supersession_notice,
            "inventory": inventory,
            "protocol_sha256": protocol_sha256,
            "freeze_sha256": freeze_sha256,
            "access_sha256": access_sha256,
        },
    )


def _legacy_fixture(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    repo = tmp_path / "project"
    repo.mkdir()
    _git(repo, "init", "-b", "codex/package-test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Package Test")
    _write(repo / "src" / "example.py", "VALUE = 1\n")
    _write(
        repo / ".gitignore",
        "jdsa_manuscript_v13_final/\n"
        "revision_response_v13/\n"
        "revision_work/\n",
    )
    _git(repo, "add", "src/example.py", ".gitignore")
    _git(repo, "commit", "-m", "test fixture")
    commit = _git(repo, "rev-parse", "HEAD")
    remote = tmp_path / "remote.git"
    subprocess.run(
        ["git", "init", "--bare", str(remote)],
        check=True,
        capture_output=True,
        text=True,
    )
    github_remote = "https://github.com/example-org/example-repo.git"
    _git(
        repo,
        "config",
        f"url.file://{remote}.insteadOf",
        github_remote,
    )
    _git(repo, "remote", "add", "origin", github_remote)
    _git(repo, "push", "-u", "origin", "codex/package-test")

    manuscript = repo / "jdsa_manuscript_v13_final"
    response = repo / "revision_response_v13"
    clean_pdf = _write_pdf(manuscript / "manuscript.pdf", "Clean manuscript")
    marked_pdf = _write_pdf(
        manuscript / "manuscript_marked.pdf", "Marked manuscript"
    )
    response_pdf = _write_pdf(
        response / "response_to_reviewers.pdf", "Reviewer response"
    )

    main_tex = _write(
        manuscript / "manuscript.tex",
        (
            "\\documentclass{sn-jnl}\n"
            "\\begin{document}\n"
            "\\includegraphics{figures/Fig1}\n"
            "\\input{tables/Table1.tex}\n"
            "\\bibliography{references}\n"
            "\\end{document}\n"
        ),
    )
    _write(
        manuscript / "manuscript_marked.tex",
        main_tex.read_text(encoding="utf-8"),
    )
    _write(
        response / "response_to_reviewers.tex",
        "\\documentclass{article}\\begin{document}Response\\end{document}\n",
    )
    latex_entries = [
        _mapping(main_tex, "manuscript.tex", "final_clean_source"),
        _mapping(
            _write(
                manuscript / "tables" / "Table1.tex",
                "\\begin{tabular}{lr}Metric & Value\\\\\\end{tabular}\n",
            ),
            "tables/Table1.tex",
            "latex_include",
        ),
        _mapping(
            _write(manuscript / "references.bib", "@misc{safe,title={Safe}}\n"),
            "references.bib",
            "bibliography",
        ),
        _mapping(
            _write(manuscript / "sn-jnl.cls", "\\NeedsTeXFormat{LaTeX2e}\n"),
            "sn-jnl.cls",
            "journal_class_or_style",
        ),
        _mapping(
            _write_pdf(manuscript / "figures" / "Fig1.pdf", "Figure 1"),
            "figures/Fig1.pdf",
            "final_figure",
        ),
        _mapping(
            _write(
                manuscript
                / "tables"
                / "source_data"
                / "Table1_source.csv",
                "metric,value\npr_auc,0.81\n",
            ),
            "tables/source_data/Table1_source.csv",
            "table_source_csv",
        ),
        _mapping(
            _write(
                manuscript
                / "figures"
                / "source_data"
                / "Fig1_source.csv",
                "stage,count\ninput,12\n",
            ),
            "figures/source_data/Fig1_source.csv",
            "figure_source_csv",
        ),
        _mapping(
            _write(
                manuscript / "caption_metadata.json",
                json.dumps({"Fig1": "Verified pipeline flow."}),
            ),
            "caption_metadata.json",
            "caption_metadata",
        ),
        _mapping(
            _write(
                manuscript / "plot_figures.py",
                "def main():\n    return 0\n",
            ),
            "plot_figures.py",
            "figure_generation_entry_point",
        ),
    ]

    evidence_root = repo / "revision_work" / "v13" / "submission_evidence"
    supplementary_roles = {
        "confirmatory_result": "single_run_summary",
        "development_model_comparison": "model_summary",
        "fold_summary": "fold_summary",
        "selected_hyperparameters": "hyperparameter_summary",
        "threshold_metrics": "threshold_summary",
        "top_k_curve": "top_k_summary",
        "calibration_curve": "calibration_bin_summary",
        "feature_contract_summary": "feature_contract_summary",
        "corrected_historical_five_seed_summary": "seed_summary",
        "corrected_ten_scenario_summary": "scenario_summary",
        "corrected_scenario_sensitivity_summary": "scenario_summary",
        "mechanism_summary": "mechanism_summary",
        "subtype_summary": "subtype_summary",
        "corrected_ablation_source": "ablation_summary",
        "quantitative_validation_source": "validation_summary",
        "fraud_reconciliation": "fraud_reconciliation_summary",
        "source_to_table_figure_map": "source_map",
        "hashes_and_run_ids": "provenance",
    }
    confirmatory_run_id = "v13-confirmatory-202611-test"
    historical_aggregate_run_id = "v13-corrected-historical-test"
    contents = {
        "confirmatory_result": (
            "scenario_id,scenario_seed,combined_run_id,pr_auc,"
            "pr_auc_definition\n"
            f"confirmatory_seed_202611,202611,{confirmatory_run_id},0.81,"
            "sklearn_average_precision_score_non_interpolated\n"
        ),
        "development_model_comparison": (
            "run_id,scenario_id,model,selection_metric\n"
            f"{confirmatory_run_id},confirmatory_seed_202611,logistic,"
            "fraud_amount_recovered_at_1pct\n"
        ),
        "fold_summary": (
            "run_id,fold,pr_auc\n"
            f"{confirmatory_run_id},1,0.80\n"
            f"{confirmatory_run_id},2,0.82\n"
        ),
        "selected_hyperparameters": json.dumps(
            {
                "run_id": confirmatory_run_id,
                "scenario_seed": package.CONFIRMATORY_SEED,
                "selected_model": "logistic",
            }
        ),
        "threshold_metrics": (
            "run_id,threshold,precision,recall\n"
            f"{confirmatory_run_id},0.5,0.8,0.7\n"
        ),
        "top_k_curve": (
            "run_id,k_fraction,precision,recall\n"
            f"{confirmatory_run_id},0.01,0.8,0.4\n"
        ),
        "calibration_curve": (
            "run_id,bin,mean_predicted_probability,observed_prevalence\n"
            f"{confirmatory_run_id},1,0.1,0.12\n"
        ),
        "feature_contract_summary": json.dumps(
            {
                "run_id": confirmatory_run_id,
                "status": "PASS",
                "blocked_value_count": 0,
            }
        ),
        "corrected_historical_five_seed_summary": (
            "aggregate_run_id,seed,pr_auc,pr_auc_definition\n"
            f"{historical_aggregate_run_id},202604,0.80,"
            f"{package.V13_PR_AUC_DEFINITION}\n"
        ),
        "corrected_ten_scenario_summary": (
            "aggregate_run_id,scenario_id,seed,pr_auc,pr_auc_definition\n"
            f"{historical_aggregate_run_id},primary_seed_202604,202604,0.80,"
            f"{package.V13_PR_AUC_DEFINITION}\n"
        ),
        "corrected_scenario_sensitivity_summary": (
            "aggregate_run_id,scenario_id,metric,metric_unit,"
            "metric_definition,value\n"
            f"{historical_aggregate_run_id},low_rate,pr_auc,unitless,"
            f"{package.V13_PR_AUC_DEFINITION},0.78\n"
        ),
        "mechanism_summary": (
            "aggregate_run_id,mechanism,metric,metric_unit,"
            "metric_definition,value\n"
            f"{historical_aggregate_run_id},upcoding,pr_auc,unitless,"
            f"{package.V13_PR_AUC_DEFINITION},0.77\n"
        ),
        "subtype_summary": (
            "aggregate_run_id,subtype,metric,metric_unit,"
            "metric_definition,value\n"
            f"{historical_aggregate_run_id},billing,requested_count,count,"
            "mean_across_five_primary_seeds_of_requested_count,10\n"
        ),
        "corrected_ablation_source": (
            "aggregate_run_id,ablation,metric,metric_unit,"
            "metric_definition,value\n"
            f"{historical_aggregate_run_id},amount_blind,mean_pr_auc,"
            f"unitless,mean_outer_fold_{package.V13_PR_AUC_DEFINITION},0.70\n"
        ),
        "quantitative_validation_source": (
            "aggregate_run_id,metric,value\n"
            f"{historical_aggregate_run_id},claim_count,1000\n"
        ),
        "fraud_reconciliation": (
            "aggregate_run_id,metric,value\n"
            f"{historical_aggregate_run_id},fraud_count,10\n"
        ),
        "source_to_table_figure_map": (
            "source_artifact,manuscript_artifact,source_sha256,"
            "confirmatory_run_id,historical_aggregate_run_id\n"
            f"summary.csv,Table1,{'c' * 64},{confirmatory_run_id},"
            f"{historical_aggregate_run_id}\n"
        ),
        "hashes_and_run_ids": json.dumps(
            {
                "confirmatory_run_id": confirmatory_run_id,
                "historical_aggregate_run_id": historical_aggregate_run_id,
                "artifact_sha256": {"summary.csv": "d" * 64},
            }
        ),
    }
    supplementary_entries = []
    for role, aggregation_level in supplementary_roles.items():
        schema = package._SUPPLEMENTARY_ROLE_SCHEMAS[role]
        suffix = schema["suffix"]
        content = contents[role]
        archive_path = f"evidence/{role}{suffix}"
        source = _write(evidence_root / f"{role}{suffix}", content)
        supplementary_entries.append(
            _mapping(source, archive_path, role, aggregation_level)
        )

    release_tag = "jdsa-v13-confirmatory-202611-test"
    release_input = _write(
        tmp_path / "release_input" / "README.md",
        "Aggregate-only test release.\n",
    )
    release_zip = tmp_path / "release" / f"{release_tag}.zip"
    release_result = build_revision_release(
        tmp_path / "release" / "tree",
        release_zip,
        [ReleaseItem(release_input, "README.md")],
        release_id=release_tag,
    )
    second_release_zip = tmp_path / "release_second" / f"{release_tag}.zip"
    build_revision_release(
        tmp_path / "release_second" / "tree",
        second_release_zip,
        [ReleaseItem(release_input, "README.md")],
        release_id=release_tag,
    )
    assert release_zip.read_bytes() == second_release_zip.read_bytes()
    receipt = Path(release_result["receipt_path"])
    receipt_payload = json.loads(receipt.read_text(encoding="utf-8"))
    release_digest = package._sha256(release_zip)
    receipt_payload["double_build_verification"] = {
        "performed": True,
        "byte_identical": True,
        "tree_identical": True,
        "first_zip_sha256": release_digest,
        "second_zip_sha256": release_digest,
    }
    receipt.write_text(
        json.dumps(receipt_payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    release_url = (
        "https://github.com/example-org/example-repo/releases/tag/"
        f"{release_tag}"
    )
    api_url = (
        "https://api.github.com/repos/example-org/example-repo/releases/tags/"
        f"{release_tag}"
    )
    zip_download_url = (
        "https://github.com/example-org/example-repo/releases/download/"
        f"{release_tag}/{release_zip.name}"
    )
    receipt_download_url = (
        "https://github.com/example-org/example-repo/releases/download/"
        f"{release_tag}/{receipt.name}"
    )
    REMOTE_RELEASES.update(
        {
            "api_url": api_url,
            "metadata": {
                "tag_name": release_tag,
                "html_url": release_url,
                "draft": False,
                "published_at": "2026-07-23T00:00:00Z",
                "assets": [
                    {
                        "name": release_zip.name,
                        "browser_download_url": zip_download_url,
                        "state": "uploaded",
                        "size": release_zip.stat().st_size,
                    },
                    {
                        "name": receipt.name,
                        "browser_download_url": receipt_download_url,
                        "state": "uploaded",
                        "size": receipt.stat().st_size,
                    },
                ],
            },
            "assets": {
                zip_download_url: release_zip.read_bytes(),
                receipt_download_url: receipt.read_bytes(),
            },
        }
    )
    sha256 = package._sha256
    qa_commands = {}
    source_commands = []
    for command_name in sorted(package._CANONICAL_QA_COMMANDS):
        log = _write(
            repo / "revision_work" / "v13_submission_qa" / f"{command_name}.log",
            f"{command_name}: PASS\n",
        )
        qa_commands[command_name] = {
            "log_project_relative": log.relative_to(repo).as_posix(),
            "log_sha256": sha256(log),
            "log_size_bytes": log.stat().st_size,
            "unresolved_log_patterns": [],
        }
        if command_name.startswith("compile_"):
            tectonic_log = _write(
                repo
                / "revision_work"
                / "v13_submission_qa"
                / f"{command_name}.tectonic.log",
                f"{command_name}: Tectonic PASS\n",
            )
            qa_commands[command_name].update(
                {
                    "tectonic_log_project_relative": tectonic_log.relative_to(
                        repo
                    ).as_posix(),
                    "tectonic_log_sha256": sha256(tectonic_log),
                }
            )
        source_commands.append(
            {
                "name": command_name,
                "log_project_relative": log.relative_to(repo).as_posix(),
                "log_sha256": sha256(log),
            }
        )
    repository_snapshot = package._repository_snapshot(repo)
    command_chain_sha256 = package._records_sha256(source_commands)
    source_test_evidence = {
        "schema_version": "v13-submission-test-evidence-v1",
        "profile": "required_v13_submission_checks",
        "status": "PASS",
        "collection_complete": True,
        "all_commands_succeeded": True,
        "exact_required_profile": True,
        "source_inputs_unchanged": True,
        "repository_state_unchanged": True,
        "command_count": len(source_commands),
        "commands": source_commands,
        "command_chain_sha256": command_chain_sha256,
        "repository_snapshot": repository_snapshot,
        "repository_snapshot_sha256": package._records_sha256(
            repository_snapshot
        ),
    }
    source_test_evidence_path = _write(
        repo
        / "revision_work"
        / "v13_submission_qa"
        / "v13_submission_test_evidence.json",
        json.dumps(source_test_evidence, sort_keys=True),
    )
    pdf_records = {
        "clean_manuscript": clean_pdf,
        "marked_manuscript": marked_pdf,
        "reviewer_response": response_pdf,
    }
    definition_of_done = {}
    for item_id, definition in enumerate(
        package.DEFINITION_OF_DONE,
        start=1,
    ):
        status = (
            "DEFERRED"
            if item_id in {42, 43, 44, 45, 51}
            else "PASS"
        )
        details = {
            "summary": (
                f"Semantic validator {item_id} reconciled its exact "
                "authoritative inputs."
                if status == "PASS"
                else (
                    f"Package-final validator {item_id} is deferred until the "
                    "deterministic candidate exists."
                )
            ),
            "artifact_sha256": {
                "canonical_test_evidence": package._sha256(
                    source_test_evidence_path
                ),
                "canonical_test_evidence_copy": package._sha256(
                    source_test_evidence_path
                ),
            },
        }
        definition_of_done[str(item_id)] = {
            "definition": definition,
            "status": status,
            "details": details,
            "evidence_sha256": package.definition_evidence_sha256(
                item_id,
                definition,
                status,
                details,
            ),
        }
    qa_report = {
        "schema_version": package._CANONICAL_QA_SCHEMA,
        "stage": "PREPACKAGE",
        "decision": "PREPACKAGE_PASS",
        "collection_complete": True,
        "status": "PASS",
        "project_root": str(repo.resolve()),
        "inputs": {
            "manuscript_dir": manuscript.relative_to(repo).as_posix(),
            "response_dir": response.relative_to(repo).as_posix(),
            "test_evidence": {
                "project_relative": source_test_evidence_path.relative_to(
                    repo
                ).as_posix(),
                "sha256": sha256(source_test_evidence_path),
            },
        },
        "gates": {
            name: True for name in sorted(package._CANONICAL_QA_GATES)
        },
        "definition_of_done": definition_of_done,
        "definition_of_done_schema": package.DEFINITION_OF_DONE_SCHEMA,
        "definition_of_done_sha256": package._records_sha256(
            definition_of_done
        ),
        "semantic_prepackage_ready": True,
        "latex": {
            "clean_manuscript": {"status": "PASS"},
            "marked_manuscript": {"status": "PASS"},
            "reviewer_response": {"status": "PASS"},
        },
        "placeholder_findings": [],
        "provenance": {
            "status": "PASS",
            "findings": [],
            "missing_required_occurrences": [],
        },
        "asset_reconciliation": {"status": "PASS", "errors": []},
        "test_evidence": {
            "status": "PASS",
            "errors": [],
            "commands": qa_commands,
            "command_chain_sha256": command_chain_sha256,
            "repository_snapshot": repository_snapshot,
            "evidence_sha256": sha256(source_test_evidence_path),
        },
        "release_verification": {
            "status": "PASS",
            "tag": release_tag,
            "url": release_url,
            "zip_sha256": sha256(release_zip),
            "receipt_sha256": sha256(receipt),
            "published": True,
            "verified": True,
            "archive_validation_status": "PASS",
            "receipt_validation_status": "PASS",
            "github_release_verification_status": "PASS",
        },
        "pdf_qa": {
            "status": "PASS",
            "every_page_rendered": True,
            "visual_inspection_attestation": {
                "provided": True,
                "status": "PASS",
                "errors": [],
                "missing_records": [],
                "unexpected_records": [],
                "duplicate_records": [],
                "expected_page_count": 3,
                "declared_page_count": 3,
            },
            "documents": {
                document_id: {
                    "status": "PASS",
                    "source_project_relative": path.relative_to(repo).as_posix(),
                    "sha256": sha256(path),
                    "size_bytes": path.stat().st_size,
                    "pypdf_page_count": 1,
                    "pdfinfo_page_count": 1,
                    "rendered_pages": [{"page": 1, "sha256": "e" * 64}],
                }
                for document_id, path in pdf_records.items()
            },
        },
    }
    qa_report_path = _write(
        repo
        / "revision_work"
        / "v13_submission_qa"
        / "v13_submission_prepackage_qa.json",
        json.dumps(qa_report, sort_keys=True),
    )
    all_pass = [
        {"id": item_id, "status": "PASS", "evidence": f"gate {item_id} passed"}
        for item_id in range(1, 52)
    ]
    specification: dict[str, object] = {
        "schema_version": package.SCHEMA_VERSION,
        "submission_id": package.SUBMISSION_ID,
        "prepared_date": "2026-07-23",
        "repository": {
            "root": str(repo.resolve()),
            "branch": "codex/package-test",
            "remote": "origin",
            "code_commit": commit,
            "public_commit": commit,
            "protocol_commit": commit,
            "execution_commit": commit,
        },
        "pdfs": {
            "clean_manuscript": str(clean_pdf.resolve()),
            "response": str(response_pdf.resolve()),
            "marked_manuscript": str(marked_pdf.resolve()),
        },
        "qa": {
            "report_path": str(qa_report_path.resolve()),
            "report_sha256": sha256(qa_report_path),
        },
        "latex_source": {"files": latex_entries},
        "supplementary": {"files": supplementary_entries},
        "release": {
            "tag": release_tag,
            "url": release_url,
            "zip_path": str(release_zip.resolve()),
            "receipt_path": str(receipt.resolve()),
            "zip_sha256": sha256(release_zip),
            "receipt_sha256": sha256(receipt),
            "published": True,
            "verified": True,
        },
        "readiness": {
            "selected_confirmatory_seed": package.CONFIRMATORY_SEED,
            "confirmatory_run_id": "v13-confirmatory-202611-test",
            "final_access": {
                "status": "PASS",
                "evidence": "single authorized access recorded and sealed",
                "ledger_sha256": "b" * 64,
            },
            "final_model": "calibrated_logistic_regression",
            "selected_hyperparameters": {"C": 1.0, "class_weight": "balanced"},
            "principal_metrics": {
                "pr_auc": 0.81,
                "pr_auc_definition": (
                    "sklearn_average_precision_score_non_interpolated"
                ),
            },
            "historical_analysis": {
                "status": "PASS",
                "evidence": "all corrected scenarios reconciled",
                "seed_count": 5,
                "scenario_count": 10,
                "aggregate_run_id": historical_aggregate_run_id,
            },
            "leakage_audits": [
                {
                    "gate": "categorical provenance",
                    "status": "PASS",
                    "evidence": "zero blocked model-visible values",
                },
                {
                    "gate": "transformed matrix scan",
                    "status": "PASS",
                    "evidence": "zero prohibited predictors",
                },
            ],
            "test_outcomes": [
                {
                    "command": "python -m pytest",
                    "passed": 12,
                    "failed": 0,
                    "skipped": 3,
                    "warnings": {"reference_data_unavailable": 3},
                    "status": "PASS",
                },
                {
                    "command": "ruff check .",
                    "passed": 1,
                    "failed": 0,
                    "skipped": 0,
                    "warnings": {},
                    "status": "PASS",
                },
                {
                    "command": (
                        "python -m pytest -q tests/test_v12_*.py "
                        "tests/test_v13_*.py"
                    ),
                    "passed": 8,
                    "failed": 0,
                    "skipped": 1,
                    "warnings": {},
                    "status": "PASS",
                },
                {
                    "command": "python tests/run_quality_checks.py",
                    "passed": 6,
                    "failed": 0,
                    "skipped": 0,
                    "warnings": {},
                    "status": "PASS",
                },
                {
                    "command": "jclaims smoke --config configs/smoke.yaml",
                    "passed": 1,
                    "failed": 0,
                    "skipped": 0,
                    "warnings": {},
                    "status": "PASS",
                },
            ],
            "data_boundary": {
                "confidential_or_real_claim_data_included": False,
                "row_level_claim_data_included": False,
                "row_level_identifiers_included": False,
                "row_level_scores_or_predictions_included": False,
                "fold_assignments_included": False,
                "statement": (
                    "Only synthetic aggregate evidence and public provenance "
                    "are included; no employer data were used."
                ),
            },
            "remaining_limitations": [
                "The benchmark uses synthetic claims and is not a deployment study."
            ],
            "manuscript_or_response_committed": False,
            "definition_of_done": all_pass,
        },
    }
    return repo, specification


def _fixture(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    """Build a closed, internally reconciled v13 package fixture."""

    def write_json(path: Path, payload: object) -> Path:
        return _write(
            path,
            (
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            ),
        )

    repo = tmp_path / "project"
    repo.mkdir()
    _git(repo, "init", "-b", "codex/package-test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Package Test")
    _write(
        repo / ".gitignore",
        "jdsa_manuscript_v13_final/\n"
        "revision_response_v13/\n"
        "revision_work/\n",
    )
    for relative in (
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "main.py",
        package.CONFIRMATORY_PROTOCOL_PATH,
        *(
            path
            for path in package.POST_EXECUTION_ALLOWED_CHANGED_PATHS
            if path != "docs/ARCHITECTURE_AND_ML_PROCESS.md"
        ),
    ):
        _write(repo / relative, f"execution fixture for {relative}\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "freeze fixture protocol")
    protocol_commit = _git(repo, "rev-parse", "HEAD")
    _write(repo / "EXECUTION_MARKER", "execution identity\n")
    _git(repo, "add", "EXECUTION_MARKER")
    _git(repo, "commit", "-m", "fixture execution")
    execution_commit = _git(repo, "rev-parse", "HEAD")
    execution_git_tree = _git(repo, "rev-parse", "HEAD^{tree}")
    for relative in package.POST_EXECUTION_ALLOWED_CHANGED_PATHS:
        _write(repo / relative, f"public fixture for {relative}\n")
    _git(repo, "add", *package.POST_EXECUTION_ALLOWED_CHANGED_PATHS)
    _git(repo, "commit", "-m", "fixture public descendant")
    commit = _git(repo, "rev-parse", "HEAD")
    git_tree = _git(repo, "rev-parse", "HEAD^{tree}")
    remote = tmp_path / "remote.git"
    subprocess.run(
        ["git", "init", "--bare", str(remote)],
        check=True,
        capture_output=True,
        text=True,
    )
    github_remote = "https://github.com/example-org/example-repo.git"
    _git(
        repo,
        "config",
        f"url.file://{remote}.insteadOf",
        github_remote,
    )
    _git(repo, "remote", "add", "origin", github_remote)
    _git(repo, "push", "-u", "origin", "codex/package-test")

    manuscript = repo / "jdsa_manuscript_v13_final"
    response = repo / "revision_response_v13"
    clean_pdf = _write_pdf(manuscript / "manuscript.pdf", "Clean manuscript")
    marked_pdf = _write_pdf(
        manuscript / "manuscript_marked.pdf", "Marked manuscript"
    )
    response_pdf = _write_pdf(
        response / "response_to_reviewers.pdf", "Reviewer response"
    )
    figure_lines = "\n".join(
        f"\\includegraphics{{figures/{asset_id}}}"
        for asset_id in package.CANONICAL_FIGURE_IDS
    )
    table_lines = "\n".join(
        f"\\input{{tables/{asset_id}.tex}}"
        for asset_id in package.CANONICAL_TABLE_IDS
    )
    main_tex = _write(
        manuscript / "manuscript.tex",
        (
            "\\documentclass{sn-jnl}\n"
            "\\begin{document}\n"
            f"{figure_lines}\n"
            f"{table_lines}\n"
            "\\bibliography{references}\n"
            "\\end{document}\n"
        ),
    )
    _write(
        manuscript / "manuscript_marked.tex",
        main_tex.read_text(encoding="utf-8"),
    )
    _write(
        response / "response_to_reviewers.tex",
        "\\documentclass{article}\\begin{document}Response\\end{document}\n",
    )
    latex_entries = [
        _mapping(main_tex, "manuscript.tex", "final_clean_source"),
        _mapping(
            _write(manuscript / "references.bib", "@misc{safe,title={Safe}}\n"),
            "references.bib",
            "bibliography",
        ),
        _mapping(
            _write(manuscript / "sn-jnl.cls", "\\NeedsTeXFormat{LaTeX2e}\n"),
            "sn-jnl.cls",
            "journal_class_or_style",
        ),
        _mapping(
            _write(
                manuscript / "plot_figures.py",
                "def main():\n    return 0\n",
            ),
            "plot_figures.py",
            "figure_generation_entry_point",
        ),
    ]
    generated_files: dict[str, dict[str, object]] = {}
    png_payload = bytes.fromhex(
        "89504e470d0a1a0a0000000d494844520000000100000001"
        "08060000001f15c4890000000d4944415408d763f8cfc0f0"
        "1f00050001ff89993d1d0000000049454e44ae426082"
    )
    for asset_id in package.CANONICAL_FIGURE_IDS:
        paths = {
            f"figures/{asset_id}.png": _write(
                manuscript / "figures" / f"{asset_id}.png",
                png_payload,
            ),
            f"figures/{asset_id}.pdf": _write_pdf(
                manuscript / "figures" / f"{asset_id}.pdf",
                asset_id,
            ),
            f"figures/source_data/{asset_id}_source.csv": _write(
                manuscript
                / "figures"
                / "source_data"
                / f"{asset_id}_source.csv",
                "series,value\nobserved,0.81\n",
            ),
            f"figures/captions/{asset_id}_caption.json": write_json(
                manuscript
                / "figures"
                / "captions"
                / f"{asset_id}_caption.json",
                {
                    "schema_version": "v13-figure-caption-v1",
                    "figure_id": asset_id,
                    "caption": f"Aggregate-only evidence for {asset_id}.",
                },
            ),
        }
        for relative, path in paths.items():
            role = (
                "final_figure"
                if path.suffix in {".png", ".pdf"}
                else "figure_source_csv"
                if path.suffix == ".csv"
                else "caption_metadata"
            )
            latex_entries.append(_mapping(path, relative, role))
            generated_files[relative] = {
                "sha256": package._sha256(path),
                "size_bytes": path.stat().st_size,
            }
    table_source_paths: dict[str, Path] = {}
    for asset_id in package.CANONICAL_TABLE_IDS:
        table_source = (
            manuscript
            / "tables"
            / "source_data"
            / f"{asset_id}_source.csv"
        )
        if asset_id == "Table1_fraud_accounting":
            table_source = _write_csv(
                table_source,
                package._SUPPLEMENTARY_ROLE_SCHEMAS[
                    "fraud_reconciliation"
                ]["columns"],
                [
                    {
                        "fraud_mechanism": f"mechanism_{index:02d}",
                        "requested_unit_definition": "mutation_event",
                        "requested_count": 10 + index,
                        "planned_count": 10 + index,
                        "successful_mutation_event_count": 10 + index,
                        "inserted_claim_count": index,
                        "unique_affected_claim_count": 10 + index,
                        "final_label_row_count": 10 + index,
                        "independently_recomputed_delta_yen": (
                            100000 + index
                        ),
                        "reconciliation_status": "PASS",
                    }
                    for index in range(1, 10)
                ],
            )
        elif asset_id == "Table3_quantitative_validation":
            quantitative_rows = []
            for index in range(300):
                quantitative_rows.append(
                    {
                        "evidence_class": (
                            "internal_structural_integrity"
                        ),
                        "metric_or_check": (
                            f"validation_check_{index:03d}"
                        ),
                        "dataset_scope": (
                            "clean" if index < 140 else "fraud_injected"
                        ),
                        "numerator": 1,
                        "denominator": 1,
                        "value": 1,
                        "reference_source": "configured software rules",
                        "configured_threshold": 1,
                        "status": "PASS",
                        "warning_count": 0,
                        "failure_count": 0,
                        "expected_fraud_signal_count": "",
                        "unjustified_failure_count": "",
                        "rows_failed": 0,
                        "interpretation": (
                            "Verified aggregate validation fixture."
                        ),
                        "directly_targeted": False,
                    }
                )
            table_source = _write_csv(
                table_source,
                package._SUPPLEMENTARY_ROLE_SCHEMAS[
                    "quantitative_validation_source"
                ]["columns"],
                quantitative_rows,
            )
        else:
            table_source = _write(
                table_source,
                "metric,value\npr_auc,0.81\n",
            )
        table_source_paths[asset_id] = table_source
        paths = {
            f"tables/{asset_id}.tex": _write(
                manuscript / "tables" / f"{asset_id}.tex",
                "\\begin{tabular}{lr}Metric & Value\\\\\\end{tabular}\n",
            ),
            f"tables/source_data/{asset_id}_source.csv": table_source,
        }
        for relative, path in paths.items():
            role = "latex_include" if path.suffix == ".tex" else "table_source_csv"
            latex_entries.append(_mapping(path, relative, role))
            generated_files[relative] = {
                "sha256": package._sha256(path),
                "size_bytes": path.stat().st_size,
            }
    assert set(generated_files) == set(package.CANONICAL_ASSET_PATHS)
    source_root_records = {}
    for root_key in (
        "v12_historical_run",
        "v13_historical_aggregate",
        "primary_diagnostic_scenario",
        "confirmatory_public_evidence",
        "confirmatory_scenario",
        "v13_overlay_assets",
    ):
        root = repo / "revision_work" / "v13" / "source_roots" / root_key
        root.mkdir(parents=True, exist_ok=True)
        source_root_records[root_key] = {
            "project_relative": root.relative_to(repo).as_posix(),
            "run_ids": {"fixture": "verified"},
        }
    asset_manifest = write_json(
        manuscript / "provenance" / "v13_complete_asset_manifest.json",
        {
            "schema_version": "v13-manuscript-assets-v1",
            "validation_status": "PASS",
            "generated_files": generated_files,
            "source_roots": source_root_records,
        },
    )
    latex_entries.append(
        _mapping(
            asset_manifest,
            "provenance/v13_complete_asset_manifest.json",
            "asset_manifest",
        )
    )

    confirmatory_run_ids = {
        "generation_run_id": "generation-confirmatory-202611-test",
        "model_experiment_id": "model-confirmatory-test",
        "combined_run_id": (
            "generation-confirmatory-202611-test:model-confirmatory-test"
        ),
    }
    confirmatory_run_id = confirmatory_run_ids["combined_run_id"]
    historical_aggregate_run_id = "v13-corrected-historical-test"
    primary_diagnostic_run_ids = {
        "generation_run_id": "generation-primary-202604-test",
        "model_experiment_id": "model-primary-test",
        "combined_run_id": "generation-primary-202604-test:model-primary-test",
    }

    evidence_root = repo / "revision_work" / "v13" / "submission_evidence"
    contents: dict[str, str] = {
        "confirmatory_result": (
            "scenario_id,scenario_seed,combined_run_id,selected_model,pr_auc,"
            "pr_auc_definition,final_test_access_count,"
            "final_test_access_limit,final_test_access_ledger_sha256\n"
            "confirmatory_seed_202611,202611,"
            f"{confirmatory_run_id},logistic,0.81,"
            "sklearn_average_precision_score_non_interpolated,1,1,"
            f"{'c' * 64}\n"
        ),
        "development_model_comparison": (
            "run_id,scenario_id,model,selection_metric\n"
            f"{confirmatory_run_id},confirmatory_seed_202611,logistic,"
            "fraud_amount_recovered_at_1pct\n"
        ),
        "fold_summary": (
            "run_id,fold,pr_auc\n"
            f"{confirmatory_run_id},1,0.80\n"
            f"{confirmatory_run_id},2,0.82\n"
        ),
        "selected_hyperparameters": json.dumps(
            {
                "run_id": confirmatory_run_id,
                "scenario_seed": package.CONFIRMATORY_SEED,
                "selected_model": "logistic",
                "hyperparameters": {
                    "C": 1.0,
                    "class_weight": "balanced",
                },
            },
            sort_keys=True,
        ),
        "threshold_metrics": (
            "run_id,threshold,precision,recall\n"
            f"{confirmatory_run_id},0.5,0.8,0.7\n"
        ),
        "top_k_curve": (
            "run_id,k_fraction,precision,recall\n"
            f"{confirmatory_run_id},0.01,0.8,0.4\n"
        ),
        "calibration_curve": (
            "run_id,bin,mean_predicted_probability,observed_prevalence\n"
            f"{confirmatory_run_id},1,0.1,0.12\n"
        ),
        "feature_contract_summary": json.dumps(
            {
                "run_id": confirmatory_run_id,
                "status": "PASS",
                "blocked_value_count": 0,
            },
            sort_keys=True,
        ),
        "corrected_historical_five_seed_summary": (
            "aggregate_run_id,seed,pr_auc,pr_auc_definition\n"
            + "".join(
                f"{historical_aggregate_run_id},{seed},"
                f"{0.76 + index / 100:.2f},"
                f"{package.V13_PR_AUC_DEFINITION}\n"
                for index, seed in enumerate(
                    (202604, 202605, 202606, 202607, 202608)
                )
            )
        ),
        "corrected_ten_scenario_summary": (
            "aggregate_run_id,scenario_id,seed,pr_auc,"
            "pr_auc_definition\n"
            + "".join(
                f"{historical_aggregate_run_id},{scenario_id},"
                f"{package._HISTORICAL_SEED_BY_SCENARIO[scenario_id]},"
                f"{0.70 + index / 100:.2f},"
                f"{package.V13_PR_AUC_DEFINITION}\n"
                for index, scenario_id in enumerate(
                    package.V13_HISTORICAL_SCENARIO_IDS,
                    start=1,
                )
            )
        ),
        "corrected_scenario_sensitivity_summary": (
            "aggregate_run_id,scenario_id,metric,metric_unit,"
            "metric_definition,value\n"
            f"{historical_aggregate_run_id},rate_01_seed_202604,pr_auc,"
            f"unitless,{package.V13_PR_AUC_DEFINITION},0.78\n"
        ),
        "mechanism_summary": (
            "aggregate_run_id,mechanism,metric,metric_unit,"
            "metric_definition,value\n"
            f"{historical_aggregate_run_id},upcoding,pr_auc,unitless,"
            f"{package.V13_PR_AUC_DEFINITION},0.77\n"
        ),
        "subtype_summary": (
            "aggregate_run_id,subtype,metric,metric_unit,"
            "metric_definition,value\n"
            f"{historical_aggregate_run_id},billing,requested_count,count,"
            "mean_across_five_primary_seeds_of_requested_count,10\n"
        ),
        "corrected_ablation_source": (
            "aggregate_run_id,ablation,metric,metric_unit,"
            "metric_definition,value\n"
            f"{historical_aggregate_run_id},amount_blind,mean_pr_auc,"
            f"unitless,mean_outer_fold_{package.V13_PR_AUC_DEFINITION},0.70\n"
        ),
        "quantitative_validation_source": (
            "aggregate_run_id,metric,value\n"
            f"{historical_aggregate_run_id},aggregate_count,1000\n"
        ),
        "fraud_reconciliation": (
            "aggregate_run_id,metric,value\n"
            f"{historical_aggregate_run_id},fraud_count,10\n"
        ),
    }
    source_map_rows = [
        (
            (
                f"figures/source_data/{asset_id}_source.csv"
                if asset_id in package.CANONICAL_FIGURE_IDS
                else f"tables/source_data/{asset_id}_source.csv"
            ),
            asset_id,
        )
        for asset_id in (
            *package.CANONICAL_FIGURE_IDS,
            *package.CANONICAL_TABLE_IDS,
        )
    ]
    contents["source_to_table_figure_map"] = (
        "source_artifact,manuscript_artifact,source_sha256,"
        "confirmatory_run_id,historical_aggregate_run_id\n"
        + "".join(
            f"{source},{asset_id},{generated_files[source]['sha256']},"
            f"{confirmatory_run_id},{historical_aggregate_run_id}\n"
            for source, asset_id in source_map_rows
        )
    )
    supplementary_entries = []
    for role in sorted(package.SUPPLEMENTARY_ROLES - {"hashes_and_run_ids"}):
        schema = package._SUPPLEMENTARY_ROLE_SCHEMAS[role]
        suffix = str(schema["suffix"])
        archive_path = f"evidence/{role}{suffix}"
        asset_authority_path = (
            package.SUPPLEMENTARY_ASSET_AUTHORITY_PATHS.get(role)
        )
        if asset_authority_path is None:
            source = _write(
                evidence_root / f"{role}{suffix}",
                contents[role],
            )
        else:
            source = manuscript / asset_authority_path
        supplementary_entries.append(
            _mapping(
                source,
                archive_path,
                role,
                package._SUPPLEMENTARY_ROLE_AGGREGATION_LEVEL[role],
            )
        )
    artifact_hashes = {
        str(entry["archive_path"]): package._sha256(Path(str(entry["source"])))
        for entry in supplementary_entries
    }
    hashes_source = write_json(
        evidence_root / "hashes_and_run_ids.json",
        {
            "confirmatory_run_id": confirmatory_run_id,
            "historical_aggregate_run_id": historical_aggregate_run_id,
            "artifact_sha256": artifact_hashes,
        },
    )
    supplementary_entries.append(
        _mapping(
            hashes_source,
            "evidence/hashes_and_run_ids.json",
            "hashes_and_run_ids",
            package._SUPPLEMENTARY_ROLE_AGGREGATION_LEVEL[
                "hashes_and_run_ids"
            ],
        )
    )

    release_tag = "jdsa-v13-confirmatory-202611-test"
    release_url = (
        "https://github.com/example-org/example-repo/releases/tag/"
        f"{release_tag}"
    )
    previous_tag = "jdsa-v12-corrected-historical-test"
    previous_url = (
        "https://github.com/example-org/example-repo/releases/tag/"
        f"{previous_tag}"
    )
    release_input = repo / "revision_work" / "v13" / "release_input"
    release_items, release_sources = _production_release_items(
        release_input,
        repository=repo,
        release_tag=release_tag,
        release_url=release_url,
        previous_tag=previous_tag,
        previous_url=previous_url,
        code_commit=commit,
        git_tree=git_tree,
        protocol_commit=protocol_commit,
        execution_commit=execution_commit,
        execution_git_tree=execution_git_tree,
        confirmatory_run_ids=confirmatory_run_ids,
        historical_aggregate_run_id=historical_aggregate_run_id,
        primary_diagnostic_run_ids=primary_diagnostic_run_ids,
    )
    confirmatory_manifest = Path(
        release_sources["confirmatory_manifest"]
    )
    historical_manifest = Path(release_sources["historical_manifest"])
    release_zip = (
        repo
        / "revision_work"
        / "v13"
        / "release"
        / f"{release_tag}.zip"
    )
    release_result = build_revision_release(
        repo / "revision_work" / "v13" / "release" / "tree",
        release_zip,
        release_items,
        release_id=release_tag,
    )
    second_release_zip = (
        repo
        / "revision_work"
        / "v13"
        / "release_second"
        / f"{release_tag}.zip"
    )
    build_revision_release(
        repo / "revision_work" / "v13" / "release_second" / "tree",
        second_release_zip,
        release_items,
        release_id=release_tag,
    )
    assert release_zip.read_bytes() == second_release_zip.read_bytes()
    projected_payloads, _ = (
        package._project_release_supplementary_authorities(
            release_zip,
            confirmatory_run_id=confirmatory_run_id,
            historical_aggregate_run_id=historical_aggregate_run_id,
            primary_diagnostic_run_id=primary_diagnostic_run_ids[
                "combined_run_id"
            ],
            confirmatory_access_ledger_sha256=str(
                release_sources["access_sha256"]
            ),
        )
    )
    supplementary_by_role = {
        str(entry["role"]): entry for entry in supplementary_entries
    }
    for role, payload in projected_payloads.items():
        Path(str(supplementary_by_role[role]["source"])).write_bytes(payload)
    artifact_hashes = {
        str(entry["archive_path"]): package._sha256(
            Path(str(entry["source"]))
        )
        for entry in supplementary_entries
        if entry["role"] != "hashes_and_run_ids"
    }
    write_json(
        hashes_source,
        {
            "confirmatory_run_id": confirmatory_run_id,
            "historical_aggregate_run_id": historical_aggregate_run_id,
            "artifact_sha256": artifact_hashes,
        },
    )
    receipt = Path(release_result["receipt_path"])
    receipt_payload = json.loads(receipt.read_text(encoding="utf-8"))
    release_digest = package._sha256(release_zip)
    receipt_payload["double_build_verification"] = {
        "performed": True,
        "byte_identical": True,
        "tree_identical": True,
        "first_zip_sha256": release_digest,
        "second_zip_sha256": release_digest,
    }
    write_json(receipt, receipt_payload)
    _git(repo, "tag", release_tag, commit)
    _git(repo, "push", "origin", f"refs/tags/{release_tag}")

    api_url = (
        "https://api.github.com/repos/example-org/example-repo/releases/tags/"
        f"{release_tag}"
    )
    previous_api_url = (
        "https://api.github.com/repos/example-org/example-repo/releases/tags/"
        f"{previous_tag}"
    )
    zip_download_url = (
        "https://github.com/example-org/example-repo/releases/download/"
        f"{release_tag}/{release_zip.name}"
    )
    receipt_download_url = (
        "https://github.com/example-org/example-repo/releases/download/"
        f"{release_tag}/{receipt.name}"
    )
    REMOTE_RELEASES.update(
        {
            "json": {
                api_url: {
                    "tag_name": release_tag,
                    "html_url": release_url,
                    "target_commitish": commit,
                    "draft": False,
                    "published_at": "2026-07-23T00:00:00Z",
                    "assets": [
                        {
                            "name": release_zip.name,
                            "browser_download_url": zip_download_url,
                            "state": "uploaded",
                            "size": release_zip.stat().st_size,
                        },
                        {
                            "name": receipt.name,
                            "browser_download_url": receipt_download_url,
                            "state": "uploaded",
                            "size": receipt.stat().st_size,
                        },
                    ],
                },
                previous_api_url: {
                    "tag_name": previous_tag,
                    "html_url": previous_url,
                    "draft": False,
                    "published_at": "2026-07-01T00:00:00Z",
                    "body": (
                        f"This release is superseded by {release_tag} at "
                        f"{release_url}."
                    ),
                },
            },
            "assets": {
                zip_download_url: release_zip.read_bytes(),
                receipt_download_url: receipt.read_bytes(),
            },
        }
    )
    repository_spec = {
        "root": str(repo.resolve()),
        "branch": "codex/package-test",
        "remote": "origin",
        "code_commit": commit,
        "public_commit": commit,
        "protocol_commit": protocol_commit,
        "execution_commit": execution_commit,
    }
    release_spec = {
        "tag": release_tag,
        "url": release_url,
        "zip_path": str(release_zip.resolve()),
        "receipt_path": str(receipt.resolve()),
        "zip_sha256": package._sha256(release_zip),
        "receipt_sha256": package._sha256(receipt),
        "published": True,
        "verified": True,
    }
    published_release_spec = write_json(
        repo / "revision_work" / "v13" / "published_release_spec.json",
        {
            "schema_version": "v13-published-release-spec-v1",
            "repository": repository_spec,
            "release": release_spec,
        },
    )
    provenance_policy = write_json(
        repo / "revision_work" / "v13" / "provenance_policy.json",
        {},
    )

    qa_root = repo / "revision_work" / "v13_submission_qa"
    qa_commands: dict[str, dict[str, object]] = {}
    source_commands = []
    for sequence, command_name in enumerate(
        sorted(package._CANONICAL_QA_COMMANDS),
        start=1,
    ):
        log = _write(
            qa_root / f"{command_name}.log",
            f"{command_name}: PASS\n",
        )
        argv = ["python", "-m", "pytest", "-q", command_name]
        pytest_outcome = {
            "passed": 1,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
        }
        warning_inventory = {"category_counts": {}}
        source_record: dict[str, object] = {
            "sequence": sequence,
            "name": command_name,
            "argv": argv,
            "exit_code": 0,
            "execution_error": None,
            "semantic_status": "PASS",
            "status": "PASS",
            "pytest_outcome": pytest_outcome,
            "pytest_skip_inventory": None,
            "warning_inventory": warning_inventory,
            "log_project_relative": log.relative_to(repo).as_posix(),
            "log_sha256": package._sha256(log),
            "log_size_bytes": log.stat().st_size,
            "produced_outputs": [],
            "started_at_unix_ns": sequence,
            "completed_at_unix_ns": sequence,
        }
        validation_record: dict[str, object] = {
            "argv": argv,
            "log_project_relative": log.relative_to(repo).as_posix(),
            "log_sha256": package._sha256(log),
            "log_size_bytes": log.stat().st_size,
            "pytest_outcome": pytest_outcome,
            "pytest_skip_inventory": None,
            "reporting_token": f"{command_name}: PASS",
            "warning_inventory": warning_inventory,
            "unresolved_log_patterns": [],
        }
        if command_name.startswith("compile_"):
            tectonic_log = _write(
                qa_root / f"{command_name}.tectonic.log",
                f"{command_name}: Tectonic PASS\n",
            )
            validation_record.update(
                {
                    "tectonic_log_project_relative": (
                        tectonic_log.relative_to(repo).as_posix()
                    ),
                    "tectonic_log_sha256": package._sha256(tectonic_log),
                    "tectonic_log_warning_inventory": {
                        "category_counts": {}
                    },
                }
            )
        qa_commands[command_name] = {
            "source_record": source_record,
            "validation": validation_record,
        }
        source_commands.append(source_record)
    repository_snapshot = package._repository_snapshot(repo)
    command_chain_sha256 = package._records_sha256(source_commands)
    source_test_evidence = {
        "schema_version": "v13-submission-test-evidence-v1",
        "profile": "required_v13_submission_checks",
        "status": "PASS",
        "collection_complete": True,
        "all_commands_succeeded": True,
        "exact_required_profile": True,
        "source_inputs_unchanged": True,
        "repository_state_unchanged": True,
        "command_count": len(source_commands),
        "commands": source_commands,
        "command_chain_sha256": command_chain_sha256,
        "repository_snapshot": repository_snapshot,
        "repository_snapshot_sha256": package._records_sha256(
            repository_snapshot
        ),
    }
    source_test_evidence_path = write_json(
        qa_root / "v13_submission_test_evidence.json",
        source_test_evidence,
    )
    source_tree_paths = [
        asset_manifest,
        published_release_spec,
        confirmatory_manifest,
        historical_manifest,
        *[
            manuscript / relative
            for relative in sorted(package.CANONICAL_ASSET_PATHS)
        ],
    ]
    source_tree_files = {
        path.relative_to(repo).as_posix(): {
            "sha256": package._sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(set(source_tree_paths))
    }
    source_tree = {
        "sha256": package._records_sha256(source_tree_files),
        "file_count": len(source_tree_files),
        "files": source_tree_files,
    }
    repository_identity = package._verify_repository_identity(repository_spec)
    validated_release = package._validate_release(
        release_spec,
        repository=repository_identity,
    )
    test_evidence_record = {
        "status": "PASS",
        "errors": [],
        "commands": qa_commands,
        "command_chain_sha256": command_chain_sha256,
        "repository_snapshot": repository_snapshot,
        "evidence_sha256": package._sha256(source_test_evidence_path),
    }
    asset_reconciliation_record = {
        "status": "PASS",
        "errors": [],
        "manifest_project_relative": asset_manifest.relative_to(repo).as_posix(),
        "manifest_sha256": package._sha256(asset_manifest),
        "asset_root_project_relative": manuscript.relative_to(repo).as_posix(),
        "generated_files": generated_files,
        "source_tree": source_tree,
    }
    published_release_payload = json.loads(
        published_release_spec.read_text(encoding="utf-8")
    )
    derived_allowlists = package._derive_provenance_allowlists(
        repository_root=repo,
        repository_identity=repository_identity,
        repository_snapshot=repository_snapshot,
        asset_manifest=json.loads(asset_manifest.read_text(encoding="utf-8")),
        asset_manifest_path=asset_manifest,
        source_test_evidence=source_test_evidence,
        test_evidence_path=source_test_evidence_path,
        release_spec_payload=published_release_payload,
        release_spec_path=published_release_spec,
        asset_reconciliation=asset_reconciliation_record,
        test_result=test_evidence_record,
        release_result=validated_release,
    )
    write_json(
        provenance_policy,
        {
            "schema_version": "v13-submission-qa-policy-v1",
            "current_confirmatory_seed": package.CONFIRMATORY_SEED,
            **derived_allowlists,
            "forbidden_literals": [],
            "superseded_seed_context_patterns": [],
            "scan_files": [],
            "required_occurrences": {},
            "required_test_command_names": sorted(
                package._CANONICAL_QA_COMMANDS
            ),
            "test_reporting_files": [],
        },
    )
    pdf_records = {
        "clean_manuscript": clean_pdf,
        "marked_manuscript": marked_pdf,
        "reviewer_response": response_pdf,
    }
    definition_of_done = {}
    for item_id, definition in enumerate(package.DEFINITION_OF_DONE, start=1):
        status = (
            "DEFERRED"
            if item_id in {42, 43, 44, 45, 51}
            else "PASS"
        )
        details = {
            "summary": (
                f"Semantic validator {item_id} reconciled its exact "
                "authoritative inputs."
                if status == "PASS"
                else (
                    f"Package-final validator {item_id} is deferred until the "
                    "deterministic candidate exists."
                )
            ),
            "artifact_sha256": {
                "canonical_test_evidence": package._sha256(
                    source_test_evidence_path
                ),
                "canonical_asset_manifest": package._sha256(asset_manifest),
            },
        }
        definition_of_done[str(item_id)] = {
            "definition": definition,
            "status": status,
            "details": details,
            "evidence_sha256": package.definition_evidence_sha256(
                item_id,
                definition,
                status,
                details,
            ),
        }
    qa_report = {
        "schema_version": package._CANONICAL_QA_SCHEMA,
        "stage": "PREPACKAGE",
        "decision": "PREPACKAGE_PASS",
        "collection_complete": True,
        "status": "PASS",
        "project_root": str(repo.resolve()),
        "inputs": {
            "manuscript_dir": manuscript.relative_to(repo).as_posix(),
            "response_dir": response.relative_to(repo).as_posix(),
            "asset_root": manuscript.relative_to(repo).as_posix(),
            "asset_manifest": {
                "project_relative": asset_manifest.relative_to(repo).as_posix(),
                "sha256": package._sha256(asset_manifest),
            },
            "test_evidence": {
                "project_relative": source_test_evidence_path.relative_to(
                    repo
                ).as_posix(),
                "sha256": package._sha256(source_test_evidence_path),
            },
            "provenance_policy": {
                "project_relative": provenance_policy.relative_to(repo).as_posix(),
                "sha256": package._sha256(provenance_policy),
            },
            "release_spec": {
                "project_relative": published_release_spec.relative_to(
                    repo
                ).as_posix(),
                "sha256": package._sha256(published_release_spec),
            },
        },
        "gates": {
            name: True for name in sorted(package._CANONICAL_QA_GATES)
        },
        "definition_of_done": definition_of_done,
        "definition_of_done_schema": package.DEFINITION_OF_DONE_SCHEMA,
        "definition_of_done_sha256": package._records_sha256(
            definition_of_done
        ),
        "semantic_prepackage_ready": True,
        "latex": {
            "clean_manuscript": {"status": "PASS"},
            "marked_manuscript": {"status": "PASS"},
            "reviewer_response": {"status": "PASS"},
        },
        "placeholder_findings": [],
        "provenance": {
            "status": "PASS",
            "findings": [],
            "missing_required_occurrences": [],
        },
        "asset_reconciliation": asset_reconciliation_record,
        "test_evidence": test_evidence_record,
        "release_verification": {
            "status": "PASS",
            **validated_release,
        },
        "pdf_qa": {
            "status": "PASS",
            "every_page_rendered": True,
            "visual_inspection_attestation": {
                "provided": True,
                "status": "PASS",
                "errors": [],
                "missing_records": [],
                "unexpected_records": [],
                "duplicate_records": [],
                "expected_page_count": 3,
                "declared_page_count": 3,
            },
            "documents": {
                document_id: {
                    "status": "PASS",
                    "source_project_relative": path.relative_to(repo).as_posix(),
                    "sha256": package._sha256(path),
                    "size_bytes": path.stat().st_size,
                    "pypdf_page_count": 1,
                    "pdfinfo_page_count": 1,
                    "rendered_pages": [{"page": 1, "sha256": "e" * 64}],
                }
                for document_id, path in pdf_records.items()
            },
        },
    }
    qa_report_path = write_json(
        qa_root / "v13_submission_prepackage_qa.json",
        qa_report,
    )
    specification: dict[str, object] = {
        "schema_version": package.SCHEMA_VERSION,
        "submission_id": package.SUBMISSION_ID,
        "prepared_date": "2026-07-23",
        "repository": repository_spec,
        "pdfs": {
            "clean_manuscript": str(clean_pdf.resolve()),
            "response": str(response_pdf.resolve()),
            "marked_manuscript": str(marked_pdf.resolve()),
        },
        "qa": {
            "report_path": str(qa_report_path.resolve()),
            "report_sha256": package._sha256(qa_report_path),
        },
        "latex_source": {"files": latex_entries},
        "supplementary": {"files": supplementary_entries},
        "release": release_spec,
        "readiness": {
            "selected_confirmatory_seed": package.CONFIRMATORY_SEED,
            "confirmatory_run_id": confirmatory_run_id,
            "final_access": {
                "status": "PASS",
                "evidence": "single authorized access recorded and sealed",
                "ledger_sha256": "c" * 64,
            },
            "final_model": "logistic",
            "selected_hyperparameters": {
                "C": 1.0,
                "class_weight": "balanced",
            },
            "principal_metrics": {
                "pr_auc": 0.81,
                "pr_auc_definition": (
                    "sklearn_average_precision_score_non_interpolated"
                ),
            },
            "historical_analysis": {
                "status": "PASS",
                "evidence": "all corrected scenarios reconciled",
                "seed_count": 5,
                "scenario_count": 10,
                "aggregate_run_id": historical_aggregate_run_id,
            },
            "data_boundary": {
                "confidential_or_real_claim_data_included": False,
                "row_level_claim_data_included": False,
                "row_level_identifiers_included": False,
                "row_level_scores_or_predictions_included": False,
                "fold_assignments_included": False,
                "statement": (
                    "Only synthetic aggregate evidence and public provenance "
                    "are included; no employer data were used."
                ),
            },
            "remaining_limitations": [
                "The benchmark uses synthetic claims and is not a deployment study."
            ],
            "manuscript_or_response_committed": False,
        },
    }
    return repo, specification


def _write_spec(tmp_path: Path, specification: dict[str, object]) -> Path:
    repository_root = Path(str(specification["repository"]["root"]))
    return _write(
        repository_root / "revision_work" / "v13" / "package_spec.json",
        json.dumps(specification, indent=2),
    )


def _refresh_supplementary_ledger(
    specification: dict[str, object],
) -> None:
    entries = specification["supplementary"]["files"]
    ledger = next(
        entry for entry in entries if entry["role"] == "hashes_and_run_ids"
    )
    payload = json.loads(Path(ledger["source"]).read_text(encoding="utf-8"))
    payload["artifact_sha256"] = {
        str(entry["archive_path"]): package._sha256(
            Path(str(entry["source"]))
        )
        for entry in entries
        if entry["role"] != "hashes_and_run_ids"
    }
    _write_json(Path(ledger["source"]), payload)


def test_v13_package_is_complete_public_safe_and_byte_identical(tmp_path):
    _, specification = _fixture(tmp_path)
    spec_path = _write_spec(tmp_path, specification)
    first_output = tmp_path / "submission_ready_v13"

    result = package.build_v13_submission_package(spec_path, first_output)

    assert result["status"] == "PASS"
    assert result["readiness_decision"] == "GO"
    assert result["double_build_verification"]["byte_identical"] is True
    receipt_path = Path(result["build_receipt_path"])
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert result["build_receipt_sha256"] == package._sha256(receipt_path)
    assert receipt["schema_version"] == package.BUILD_RECEIPT_SCHEMA
    assert receipt["full_package_byte_identical"] is True
    assert receipt["package_file_count"] == 8
    assert {
        "public_commit",
        "public_git_tree",
        "execution_git_tree",
        "post_execution_change_audit_sha256",
    }.issubset(receipt["repository_identity"])
    assert (
        receipt["repository_identity"]["code_commit"]
        == receipt["repository_identity"]["public_commit"]
    )
    assert (
        receipt["repository_identity"][
            "post_execution_change_audit_sha256"
        ]
        == receipt["evidence_chain"]["authoritative_release"][
            "post_execution_change_audit_sha256"
        ]
    )
    assert set(receipt["evidence_chain"]) == {
        "package_spec",
        "prepackage_report",
        "test_evidence",
        "asset_manifest",
        "asset_source_tree",
        "release_spec",
        "authoritative_release",
        "derived_readiness",
    }
    assert (
        receipt["evidence_chain"]["package_spec"]["sha256"]
        == package._sha256(spec_path)
    )
    assert (
        receipt["evidence_chain"]["prepackage_report"]["sha256"]
        == specification["qa"]["report_sha256"]
    )
    assert receipt["evidence_chain"]["asset_source_tree"]["file_count"] >= 48
    assert all(
        receipt["evidence_chain"]["derived_readiness"][name] is True
        for name in (
            "all_tests_passed",
            "all_leakage_audits_passed",
            "all_definition_of_done_passed",
        )
    )
    assert (
        receipt["first_candidate_tree_sha256"]
        == receipt["second_candidate_tree_sha256"]
        == receipt["installed_tree_sha256"]
    )
    assert {
        path.name for path in first_output.iterdir() if path.is_file()
    } == set(package.PACKAGE_FILES)
    assert len(package.JOURNAL_UPLOAD_FILES) == 6
    assert package.OUTER_CHECKSUMS in package.JOURNAL_UPLOAD_FILES
    report = (first_output / package.READINESS_REPORT).read_text(encoding="utf-8")
    assert "## Final decision: GO" in report
    assert "No manuscript or reviewer-response file was committed." in report
    assert all(name in report for name in package.JOURNAL_UPLOAD_FILES)
    assert str(tmp_path) not in report
    guide = (first_output / package.UPLOAD_GUIDE).read_text(encoding="utf-8")
    assert f"6. Upload `{package.OUTER_CHECKSUMS}`" in guide
    outer_names = {
        line.split("  ", maxsplit=1)[1]
        for line in (first_output / package.OUTER_CHECKSUMS)
        .read_text(encoding="utf-8")
        .splitlines()
    }
    assert outer_names == set(package.PACKAGE_FILES) - {package.OUTER_CHECKSUMS}

    with zipfile.ZipFile(first_output / package.SUPPLEMENTARY_ZIP) as archive:
        names = set(archive.namelist())
        assert (
            f"{package.SUPPLEMENTARY_ROOT}/{package.INTERNAL_MANIFEST}" in names
        )
        assert (
            f"{package.SUPPLEMENTARY_ROOT}/{package.INTERNAL_CHECKSUMS}" in names
        )
        assert not any("claim_id" in name or "fold_assignment" in name for name in names)
        for name in names:
            if Path(name).suffix in {".csv", ".json", ".md", ".txt"}:
                assert str(tmp_path).encode() not in archive.read(name)

    second_output = tmp_path / "submission_ready_v13_second"
    package.build_v13_submission_package(spec_path, second_output)
    assert package._directory_payloads(first_output) == package._directory_payloads(
        second_output
    )
    assert package.main(["verify", "--output-dir", str(first_output)]) == 0


def test_v13_package_ignores_mutable_github_api_counters(
    tmp_path,
    monkeypatch,
):
    _, specification = _fixture(tmp_path)
    call_counts: dict[str, int] = {}

    def mutating_github_json(url):
        call_counts[url] = call_counts.get(url, 0) + 1
        call_count = call_counts[url]
        payload = json.loads(json.dumps(REMOTE_RELEASES["json"][url]))
        payload["updated_at"] = f"volatile-response-{call_count}"
        assets = payload.get("assets", [])
        if assets and call_count == 2:
            assets.reverse()
        for asset in assets:
            asset["download_count"] = call_count
            asset["updated_at"] = f"volatile-asset-{call_count}"
        if "v12" in url:
            payload["body"] += f"\nEditorial note {call_count}."
        else:
            payload["body"] = f"Current editorial note {call_count}."
        return payload

    monkeypatch.setattr(package, "_github_json", mutating_github_json)
    spec_path = _write_spec(tmp_path, specification)

    result = package.build_v13_submission_package(
        spec_path,
        tmp_path / "submission_ready_v13",
    )

    assert result["status"] == "PASS"
    assert set(call_counts.values()) == {2}


def test_validate_release_hashes_only_closed_stable_projection(tmp_path):
    repo, specification = _fixture(tmp_path)
    repository = package._verify_repository_identity(
        specification["repository"]
    )

    result = package._validate_release(
        specification["release"],
        repository=repository,
    )

    current = REMOTE_RELEASES["json"][result["github_api_url"]]
    previous = REMOTE_RELEASES["json"][
        result["github_v12_release_api_url"]
    ]
    stable_current = {
        "schema_version": "v13-github-release-stable-projection-v1",
        "tag_name": current["tag_name"],
        "html_url": current["html_url"],
        "target_commitish": current["target_commitish"],
        "draft": current["draft"],
        "published_at": current["published_at"],
        "assets": [
            {
                "name": asset["name"],
                "browser_download_url": asset["browser_download_url"],
                "state": asset["state"],
                "size": asset["size"],
            }
            for asset in sorted(current["assets"], key=lambda item: item["name"])
        ],
    }
    stable_previous = {
        "schema_version": (
            "v13-github-superseded-release-stable-projection-v1"
        ),
        "tag_name": previous["tag_name"],
        "html_url": previous["html_url"],
        "draft": previous["draft"],
        "published_at": previous["published_at"],
        "supersession_status": "PASS",
        "replacement_tag": specification["release"]["tag"],
        "replacement_url": specification["release"]["url"],
    }

    assert result["github_release_response_sha256"] == package._records_sha256(
        {
            "v13_release": stable_current,
            "v12_superseded_release": stable_previous,
        }
    )
    assert result[
        "github_v12_release_response_sha256"
    ] == package._records_sha256(stable_previous)


def test_v13_package_rejects_release_republication_between_checks(
    tmp_path,
    monkeypatch,
):
    _, specification = _fixture(tmp_path)
    call_counts: dict[str, int] = {}

    def republished_github_json(url):
        call_counts[url] = call_counts.get(url, 0) + 1
        payload = json.loads(json.dumps(REMOTE_RELEASES["json"][url]))
        if "v13" in url and call_counts[url] == 2:
            payload["published_at"] = "2026-07-24T00:00:00Z"
        return payload

    monkeypatch.setattr(package, "_github_json", republished_github_json)
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(
        ValueError,
        match="authoritative release response changed",
    ):
        package.build_v13_submission_package(
            spec_path,
            tmp_path / "submission_ready_v13",
        )


def test_v13_package_rejects_caller_failed_gate_against_verified_pass(tmp_path):
    _, specification = _fixture(tmp_path)
    specification["readiness"]["final_access"]["status"] = "FAIL"
    specification["readiness"]["final_access"][
        "evidence"
    ] = "single-access ledger did not pass"
    spec_path = _write_spec(tmp_path, specification)
    with pytest.raises(
        ValueError,
        match="Caller readiness fields differ",
    ):
        package.build_v13_submission_package(
            spec_path,
            tmp_path / "submission_ready_v13",
        )


def test_v13_package_rejects_unpublished_release_before_prepackage_pass(
    tmp_path,
):
    _, specification = _fixture(tmp_path)
    specification["release"]["published"] = False
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="exact published release"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_row_level_supplementary_content(tmp_path):
    _, specification = _fixture(tmp_path)
    confirmatory = next(
        entry
        for entry in specification["supplementary"]["files"]
        if entry["role"] == "confirmatory_result"
    )
    Path(confirmatory["source"]).write_text(
        "claim_id,prediction\nCLM-SECRET,0.9\n",
        encoding="utf-8",
    )
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="prohibited row-level field"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "../outside.csv",
        ".hidden/source.csv",
        "cache/source.csv",
        "evidence\\windows.csv",
    ],
)
def test_v13_package_rejects_unsafe_archive_paths(tmp_path, unsafe_path):
    _, specification = _fixture(tmp_path)
    specification["supplementary"]["files"][0]["archive_path"] = unsafe_path
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="path|hidden|cache|POSIX"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_detects_outer_digest_tampering(tmp_path):
    _, specification = _fixture(tmp_path)
    spec_path = _write_spec(tmp_path, specification)
    output = tmp_path / "submission_ready_v13"
    package.build_v13_submission_package(spec_path, output)
    _write_pdf(output / package.CLEAN_PDF, "Tampered manuscript")

    with pytest.raises(ValueError, match="Outer SHA-256 mismatch"):
        package.verify_submission_package(output)


def test_v13_package_rejects_committed_manuscript_sources(tmp_path):
    repo, specification = _fixture(tmp_path)
    relative_manuscript = "jdsa_manuscript_v13_final/manuscript.tex"
    _git(repo, "add", "-f", relative_manuscript)
    _git(repo, "commit", "-m", "incorrectly track manuscript")
    new_commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "push", "origin", "codex/package-test")
    for key in (
        "code_commit",
        "public_commit",
        "protocol_commit",
        "execution_commit",
    ):
        specification["repository"][key] = new_commit
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="committed to Git"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_noncanonical_or_unpublished_github_url(tmp_path):
    _, specification = _fixture(tmp_path)
    specification["release"]["url"] = (
        "https://github.example.invalid/releases/tag/"
        f"{specification['release']['tag']}"
    )
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="canonical public github.com"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_remote_release_asset_byte_mismatch(tmp_path):
    _, specification = _fixture(tmp_path)
    first_url = next(iter(REMOTE_RELEASES["assets"]))
    REMOTE_RELEASES["assets"][first_url] = b"not-the-published-release"
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="asset bytes differ"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_untracked_repository_code(tmp_path):
    repo, specification = _fixture(tmp_path)
    _write(repo / "scripts" / "uncommitted_packager_change.py", "VALUE = 2\n")
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="Untracked repository code/config/test"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_commit_not_pushed_to_remote_branch(tmp_path):
    repo, specification = _fixture(tmp_path)
    _write(repo / "src" / "example.py", "VALUE = 2\n")
    _git(repo, "add", "src/example.py")
    _git(repo, "commit", "-m", "local-only change")
    local_commit = _git(repo, "rev-parse", "HEAD")
    for key in (
        "code_commit",
        "public_commit",
        "protocol_commit",
        "execution_commit",
    ):
        specification["repository"][key] = local_commit
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="exact pushed remote branch head"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_committed_response_source(tmp_path):
    repo, specification = _fixture(tmp_path)
    response_source = "revision_response_v13/response_to_reviewers.tex"
    _git(repo, "add", "-f", response_source)
    _git(repo, "commit", "-m", "incorrectly track response source")
    new_commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "push", "origin", "codex/package-test")
    for key in (
        "code_commit",
        "public_commit",
        "protocol_commit",
        "execution_commit",
    ):
        specification["repository"][key] = new_commit
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="response.*committed to Git"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_failed_canonical_qa_gate(tmp_path):
    _, specification = _fixture(tmp_path)
    report_path = Path(specification["qa"]["report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["gates"]["pdf_render_and_manual_visual_attestation"] = False
    report_path.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    specification["qa"]["report_sha256"] = package._sha256(report_path)
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="does not pass every fixed gate"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_unparseable_pdf_even_with_pdf_markers(tmp_path):
    _, specification = _fixture(tmp_path)
    Path(specification["pdfs"]["clean_manuscript"]).write_bytes(
        b"%PDF-1.4\nnot a real page tree\n%%EOF\n"
    )
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="strictly parseable PDF"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


@pytest.mark.parametrize(
    "unsafe_column",
    ["claim_number", "member_key", "model_probability", "raw_score_value", "fold_id"],
)
def test_v13_package_rejects_semantic_row_level_column_aliases(
    tmp_path, unsafe_column
):
    _, specification = _fixture(tmp_path)
    confirmatory = next(
        entry
        for entry in specification["supplementary"]["files"]
        if entry["role"] == "confirmatory_result"
    )
    source = Path(confirmatory["source"])
    header, row = source.read_text(encoding="utf-8").splitlines()
    source.write_text(
        f"{header},{unsafe_column}\n{row},12345\n",
        encoding="utf-8",
    )
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="prohibited row-level field"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_non_home_local_absolute_paths(tmp_path):
    _, specification = _fixture(tmp_path)
    source_map = next(
        entry
        for entry in specification["supplementary"]["files"]
        if entry["role"] == "source_to_table_figure_map"
    )
    path = Path(source_map["source"])
    original = path.read_text(encoding="utf-8")
    canonical_source = (
        "figures/source_data/Fig1_pipeline_flow_source.csv"
    )
    assert canonical_source in original
    path.write_text(
        original.replace(
            canonical_source,
            "/Volumes/confidential/Fig1_pipeline_flow_source.csv",
        ),
        encoding="utf-8",
    )
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="local absolute path"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_release_inventory_rejects_readme_only_archive(tmp_path):
    release_tag = "jdsa-v13-confirmatory-202611-incomplete"
    readme = _write(tmp_path / "README.md", "Incomplete public release.\n")
    release_zip = tmp_path / f"{release_tag}.zip"
    build_revision_release(
        tmp_path / "release_tree",
        release_zip,
        [ReleaseItem(readme, "README.md")],
        release_id=release_tag,
    )

    with pytest.raises(ValueError, match="omits required inventory"):
        package._validate_v13_release_inventory(
            release_zip,
            tag=release_tag,
            url=(
                "https://github.com/example-org/example-repo/releases/tag/"
                f"{release_tag}"
            ),
            repository={
                "root": tmp_path,
                "code_commit": "a" * 40,
                "public_commit": "a" * 40,
                "public_git_tree": "b" * 40,
                "protocol_commit": "c" * 40,
                "execution_commit": "d" * 40,
                "execution_git_tree": "e" * 40,
            },
        )


def test_post_execution_audit_rejects_missing_record_and_identity_swap(
    tmp_path,
):
    repo, specification = _fixture(tmp_path)
    repository = package._verify_repository_identity(
        specification["repository"]
    )
    with zipfile.ZipFile(specification["release"]["zip_path"]) as archive:
        inventory = json.loads(
            archive.read(package.V13_RELEASE_INVENTORY_PATH).decode("utf-8")
        )
    audit = inventory["post_execution_change_audit"]
    arguments = {
        "repository_root": repo,
        "protocol_commit": repository["protocol_commit"],
        "execution_commit": repository["execution_commit"],
        "execution_git_tree": repository["execution_git_tree"],
        "public_commit": repository["public_commit"],
        "public_git_tree": repository["public_git_tree"],
    }
    assert package._validate_post_execution_change_audit(
        audit,
        **arguments,
    )["status"] == "PASS"

    missing = dict(audit)
    missing.pop("changed_files")
    with pytest.raises(ValueError, match="closed schema"):
        package._validate_post_execution_change_audit(
            missing,
            **arguments,
        )

    swapped = dict(audit)
    swapped["public_commit"] = repository["execution_commit"]
    with pytest.raises(ValueError, match="exact closed"):
        package._validate_post_execution_change_audit(
            swapped,
            **arguments,
        )


@pytest.mark.parametrize("mutation", ["tamper_source", "remove_source"])
def test_public_code_payload_rejects_nonexact_source_graph(
    tmp_path,
    mutation,
):
    repo, specification = _fixture(tmp_path)
    source_zip = Path(str(specification["release"]["zip_path"]))
    mutated_zip = tmp_path / f"{mutation}.zip"
    with zipfile.ZipFile(source_zip) as source, zipfile.ZipFile(
        mutated_zip,
        "w",
    ) as destination:
        for info in source.infolist():
            if (
                mutation == "remove_source"
                and info.filename
                == (
                    "code/src/japan_claims_anti_fraud/experiments/"
                    "aggregate_revision.py"
                )
            ):
                continue
            payload = source.read(info.filename)
            if mutation == "tamper_source" and info.filename == "code/README.md":
                payload = b"tampered public source\n"
            destination.writestr(info, payload)
    with zipfile.ZipFile(mutated_zip) as archive, pytest.raises(
        ValueError,
        match=(
            "source projection differs"
            if mutation == "tamper_source"
            else "code inventory differs"
        ),
    ):
        package._validate_public_code_payload(
            archive,
            repository_root=repo,
            public_commit=str(specification["repository"]["public_commit"]),
        )


def test_v13_package_rejects_remote_api_targeting_execution_commit(
    tmp_path,
):
    _, specification = _fixture(tmp_path)
    api_url = next(
        url
        for url in REMOTE_RELEASES["json"]
        if "v13" in url
    )
    REMOTE_RELEASES["json"][api_url]["target_commitish"] = specification[
        "repository"
    ]["execution_commit"]
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="publication state is invalid"):
        package.build_v13_submission_package(
            spec_path,
            tmp_path / "submission_ready_v13",
        )


def test_v13_package_rejects_remote_tag_target_mismatch(tmp_path):
    repo, specification = _fixture(tmp_path)
    commit = str(specification["repository"]["code_commit"])
    tree = _git(repo, "rev-parse", f"{commit}^{{tree}}")
    alternate = _git(repo, "commit-tree", tree, "-m", "alternate tag target")
    release_tag = str(specification["release"]["tag"])
    _git(repo, "tag", "-f", release_tag, alternate)
    _git(
        repo,
        "push",
        "--force",
        "origin",
        f"refs/tags/{release_tag}",
    )
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="tag target"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_v12_release_without_supersession(tmp_path):
    _, specification = _fixture(tmp_path)
    previous_url = next(
        url
        for url in REMOTE_RELEASES["json"]
        if "v12" in url
    )
    REMOTE_RELEASES["json"][previous_url]["body"] = (
        "Historical release retained for reference."
    )
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="do not mark.*superseded"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_safe_but_undeclared_supplementary_column(
    tmp_path,
):
    _, specification = _fixture(tmp_path)
    confirmatory = next(
        entry
        for entry in specification["supplementary"]["files"]
        if entry["role"] == "confirmatory_result"
    )
    source = Path(confirmatory["source"])
    header, row = source.read_text(encoding="utf-8").splitlines()
    source.write_text(
        f"{header},unexpected_group\n{row},aggregate\n",
        encoding="utf-8",
    )
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="exact closed role schema"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_wrong_five_seed_cardinality(tmp_path):
    _, specification = _fixture(tmp_path)
    five_seed = next(
        entry
        for entry in specification["supplementary"]["files"]
        if entry["role"] == "corrected_historical_five_seed_summary"
    )
    source = Path(five_seed["source"])
    lines = source.read_text(encoding="utf-8").splitlines()
    source.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="closed role cardinality"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_stale_supplementary_asset_source_hash(tmp_path):
    _, specification = _fixture(tmp_path)
    source_map = next(
        entry
        for entry in specification["supplementary"]["files"]
        if entry["role"] == "source_to_table_figure_map"
    )
    source_map_path = Path(source_map["source"])
    lines = source_map_path.read_text(encoding="utf-8").splitlines()
    fields = lines[1].split(",")
    fields[2] = "0" * 64
    lines[1] = ",".join(fields)
    source_map_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ledger = next(
        entry
        for entry in specification["supplementary"]["files"]
        if entry["role"] == "hashes_and_run_ids"
    )
    ledger_path = Path(ledger["source"])
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    payload["artifact_sha256"][source_map["archive_path"]] = package._sha256(
        source_map_path
    )
    ledger_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="does not reconcile"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_latex_zip_missing_one_canonical_asset(tmp_path):
    _, specification = _fixture(tmp_path)
    omitted = "figures/Fig8_ablation.png"
    specification["latex_source"]["files"] = [
        entry
        for entry in specification["latex_source"]["files"]
        if entry["archive_path"] != omitted
    ]
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="omits canonical QA-bound asset"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_stale_canonical_asset_bytes(tmp_path):
    _, specification = _fixture(tmp_path)
    figure_source = next(
        entry
        for entry in specification["latex_source"]["files"]
        if entry["archive_path"]
        == "figures/source_data/Fig1_pipeline_flow_source.csv"
    )
    Path(figure_source["source"]).write_text(
        "series,value\nobserved,0.79\n",
        encoding="utf-8",
    )
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="asset graph is stale"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_extracted_latex_compile_mismatch(
    tmp_path,
    monkeypatch,
):
    _, specification = _fixture(tmp_path)
    spec_path = _write_spec(tmp_path, specification)

    def reject_compile(_archive_path, *, expected_clean_pdf):
        del expected_clean_pdf
        raise ValueError(
            "Extracted LaTeX ZIP compilation differs from the final clean "
            "manuscript PDF."
        )

    monkeypatch.setattr(
        package,
        "_compile_extracted_latex_archive",
        reject_compile,
    )
    with pytest.raises(ValueError, match="compilation differs"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


@pytest.mark.parametrize(
    "caller_field",
    ["test_outcomes", "leakage_audits", "definition_of_done"],
)
def test_v13_package_rejects_caller_asserted_pass_evidence(
    tmp_path,
    caller_field,
):
    _, specification = _fixture(tmp_path)
    specification["readiness"][caller_field] = [
        {"status": "PASS", "evidence": "caller asserted"}
    ]
    spec_path = _write_spec(tmp_path, specification)

    with pytest.raises(ValueError, match="readiness keys differ"):
        package.build_v13_submission_package(
            spec_path, tmp_path / "submission_ready_v13"
        )


def test_v13_package_rejects_thousand_row_unique_aggregate_exfiltration(
    tmp_path,
):
    _, specification = _fixture(tmp_path)
    entry = next(
        item
        for item in specification["supplementary"]["files"]
        if item["role"] == "quantitative_validation_source"
    )
    _write_csv(
        Path(entry["source"]),
        package._SUPPLEMENTARY_ROLE_SCHEMAS[
            "quantitative_validation_source"
        ]["columns"],
        [
            {
                "evidence_class": "internal_structural_integrity",
                "metric_or_check": f"unique_metric_{index:04d}",
                "dataset_scope": (
                    "clean" if index < 500 else "fraud_injected"
                ),
                "numerator": 1,
                "denominator": 1,
                "value": index,
                "reference_source": "configured software rules",
                "configured_threshold": 1,
                "status": "PASS",
                "warning_count": 0,
                "failure_count": 0,
                "expected_fraud_signal_count": "",
                "unjustified_failure_count": "",
                "rows_failed": 0,
                "interpretation": "Aggregate-only exfiltration fixture.",
                "directly_targeted": False,
            }
            for index in range(1000)
        ],
    )
    _refresh_supplementary_ledger(specification)

    with pytest.raises(ValueError, match="closed role cardinality"):
        package.build_v13_submission_package(
            _write_spec(tmp_path, specification),
            tmp_path / "submission_ready_v13",
        )


def test_v13_package_rejects_rehashed_threshold_precision_substitution(
    tmp_path,
):
    _, specification = _fixture(tmp_path)
    entry = next(
        item
        for item in specification["supplementary"]["files"]
        if item["role"] == "threshold_metrics"
    )
    source = Path(entry["source"])
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        columns = tuple(reader.fieldnames)
        rows = list(reader)
    selected = next(
        row
        for row in rows
        if row["threshold_strategy"] == "cost_sensitive"
    )
    selected["precision"] = "0.79"
    _write_csv(source, columns, rows)
    _refresh_supplementary_ledger(specification)

    with pytest.raises(
        ValueError,
        match="differs from the deterministic projection",
    ):
        package.build_v13_submission_package(
            _write_spec(tmp_path, specification),
            tmp_path / "submission_ready_v13",
        )


def test_v13_package_rejects_stale_semantic_definition_evidence(tmp_path):
    _, specification = _fixture(tmp_path)
    report_path = Path(specification["qa"]["report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["definition_of_done"]["6"]["details"]["summary"] = (
        "Caller replaced item-specific semantic evidence."
    )
    _write_json(report_path, report)
    specification["qa"]["report_sha256"] = package._sha256(report_path)

    with pytest.raises(ValueError, match="item 6 evidence hash is stale"):
        package.build_v13_submission_package(
            _write_spec(tmp_path, specification),
            tmp_path / "submission_ready_v13",
        )


def test_v13_package_rejects_rehashed_failed_definition_evidence(tmp_path):
    _, specification = _fixture(tmp_path)
    report_path = Path(specification["qa"]["report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    record = report["definition_of_done"]["6"]
    record["status"] = "FAIL"
    record["details"]["summary"] = "Semantic validator found a failure."
    record["evidence_sha256"] = package.definition_evidence_sha256(
        6,
        record["definition"],
        record["status"],
        record["details"],
    )
    report["definition_of_done_sha256"] = package._records_sha256(
        report["definition_of_done"]
    )
    report["semantic_prepackage_ready"] = True
    _write_json(report_path, report)
    specification["qa"]["report_sha256"] = package._sha256(report_path)

    with pytest.raises(ValueError, match="does not pass every prepackage"):
        package.build_v13_submission_package(
            _write_spec(tmp_path, specification),
            tmp_path / "submission_ready_v13",
        )


def test_v13_package_rejects_command_record_different_from_sealed_source(
    tmp_path,
):
    _, specification = _fixture(tmp_path)
    report_path = Path(specification["qa"]["report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["test_evidence"]["commands"]["full_pytest_suite"][
        "source_record"
    ]["argv"].append("--caller-injected")
    _write_json(report_path, report)
    specification["qa"]["report_sha256"] = package._sha256(report_path)

    with pytest.raises(ValueError, match="differs field-for-field"):
        package.build_v13_submission_package(
            _write_spec(tmp_path, specification),
            tmp_path / "submission_ready_v13",
        )


@pytest.mark.parametrize(
    ("field", "stale_value"),
    [
        ("allowed_commit_ids", "f" * 40),
        ("allowed_sha256", "f" * 64),
        (
            "allowed_urls",
            "https://github.com/example-org/example-repo/releases/tag/stale-v11",
        ),
    ],
)
def test_v13_package_rejects_caller_added_stale_provenance_identity(
    tmp_path,
    field,
    stale_value,
):
    _, specification = _fixture(tmp_path)
    report_path = Path(specification["qa"]["report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    repository_root = Path(specification["repository"]["root"])
    policy_path = (
        repository_root
        / report["inputs"]["provenance_policy"]["project_relative"]
    )
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy[field].append(stale_value)
    _write_json(policy_path, policy)
    report["inputs"]["provenance_policy"]["sha256"] = package._sha256(
        policy_path
    )
    _write_json(report_path, report)
    specification["qa"]["report_sha256"] = package._sha256(report_path)

    with pytest.raises(ValueError, match=field):
        package.build_v13_submission_package(
            _write_spec(tmp_path, specification),
            tmp_path / "submission_ready_v13",
        )


@pytest.mark.parametrize(
    ("field", "stale_value"),
    [
        ("final_model", "caller_selected_model"),
        ("principal_metrics", {"pr_auc": 0.999}),
        ("selected_hyperparameters", {"C": 999.0}),
    ],
)
def test_v13_package_rejects_stale_caller_readiness_fields(
    tmp_path,
    field,
    stale_value,
):
    _, specification = _fixture(tmp_path)
    specification["readiness"][field] = stale_value

    with pytest.raises(ValueError, match="Caller readiness fields differ"):
        package.build_v13_submission_package(
            _write_spec(tmp_path, specification),
            tmp_path / "submission_ready_v13",
        )


@pytest.mark.parametrize("mutation", ["path", "hash"])
def test_v13_package_rejects_stale_release_authority_binding(
    tmp_path,
    monkeypatch,
    mutation,
):
    _, specification = _fixture(tmp_path)
    original_validate_release = package._validate_release

    def tampered_validate_release(*args, **kwargs):
        result = original_validate_release(*args, **kwargs)
        result = json.loads(json.dumps(result))
        record = result["supplementary_authorities"][
            "confirmatory_result"
        ][0]
        if mutation == "path":
            record["archive_path"] = (
                "confirmatory/evidence/stale_confirmatory_result.csv"
            )
        else:
            record["public_sha256"] = "f" * 64
        return result

    monkeypatch.setattr(
        package,
        "_validate_release",
        tampered_validate_release,
    )
    with pytest.raises(
        ValueError,
        match="allowed_sha256|hash-sealed supplementary authority",
    ):
        package.build_v13_submission_package(
            _write_spec(tmp_path, specification),
            tmp_path / "submission_ready_v13",
        )


def test_build_cli_returns_nonzero_for_no_go(monkeypatch, capsys):
    monkeypatch.setattr(
        package,
        "build_v13_submission_package",
        lambda _spec, _output_dir: {
            "status": "PASS",
            "readiness_decision": "NO-GO",
        },
    )

    assert (
        package.main(
            [
                "build",
                "--spec",
                "specification.json",
                "--output-dir",
                "submission_ready_v13",
            ]
        )
        == 1
    )
    assert '"readiness_decision": "NO-GO"' in capsys.readouterr().out
