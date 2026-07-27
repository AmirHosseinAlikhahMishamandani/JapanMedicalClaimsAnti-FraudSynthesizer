#!/usr/bin/env python3
"""Build the compact dual-provenance journal submission release twice."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402

from japan_claims_anti_fraud.experiments.aggregate_revision import (  # noqa: E402
    CORRECTED_HISTORICAL_AGGREGATE_SCHEMA,
    CORRECTED_HISTORICAL_COMPARISON_METRIC_UNITS,
    CORRECTED_HISTORICAL_SCENARIO_IDS,
    CORRECTED_HISTORICAL_SUMMARY_COUNT_FIELD,
    CORRECTED_PR_AUC_DEFINITION,
    validate_aggregate_artifacts,
    validate_aggregate_source_hashes,
)
from japan_claims_anti_fraud.experiments.confirmatory_export import (  # noqa: E402
    export_confirmatory_evidence,
)
from japan_claims_anti_fraud.release_builder import (  # noqa: E402
    ReleaseItem,
    _is_forbidden,
    build_revision_release,
    validate_release_archive,
    validate_release_receipt,
)


HISTORICAL_SCENARIOS = CORRECTED_HISTORICAL_SCENARIO_IDS
CONFIRMATORY_SCENARIO = "confirmatory_seed_202611"
RELEASE_ID_PATTERN = re.compile(
    r"jdsa-404d6841-v13-confirmatory-202611-[0-9]{8}"
    r"(?:-r[1-9][0-9]*)?"
)
RELEASE_INVENTORY_SCHEMA = "v13-public-release-inventory-v3"
RELEASE_PAYLOAD_GRAPH_SCHEMA = "v13-release-payload-graph-v1"
EXECUTION_INPUT_AUDIT_SCHEMA = "v13-execution-input-audit-v1"
EXECUTION_INPUT_AUDIT_PATH = "provenance/execution_input_audit.json"
POST_EXECUTION_CHANGE_AUDIT_SCHEMA = (
    "v13-post-execution-derived-change-audit-v1"
)
RELEASE_INVENTORY_PATH = "provenance/v13_release_inventory.json"
V12_SUPERSESSION_NOTICE_PATH = "V12_SUPERSESSION_NOTICE.md"
RELEASE_TRANSFORM_MANIFEST_PATH = (
    "provenance/release_transform_manifest.json"
)
RELEASE_MANIFEST_PATH = "release_manifest.json"
GITHUB_RELEASE_BASE_URL = (
    "https://github.com/AmirHosseinAlikhahMishamandani/"
    "JapanMedicalClaimsAnti-FraudSynthesizer/releases/tag"
)
SUPERSEDED_V12_RELEASE_TAG = (
    "jdsa-404d6841-v12-confirmatory-20260723"
)
SUPERSEDED_V12_RELEASE_URL = (
    f"{GITHUB_RELEASE_BASE_URL}/{SUPERSEDED_V12_RELEASE_TAG}"
)
HISTORICAL_PRIMARY_AGGREGATE_FILES = (
    "multi_seed_summary.csv",
    "multi_seed_values.csv",
    "multi_seed_exclusions.csv",
    "multi_seed_fidelity_summary.csv",
    "multi_seed_fidelity_values.csv",
    "multi_seed_fraud_mechanism_summary.csv",
    "multi_seed_fraud_mechanism_values.csv",
    "multi_seed_fraud_subtype_summary.csv",
    "multi_seed_fraud_subtype_values.csv",
    "multi_seed_per_mechanism_summary.csv",
    "multi_seed_per_mechanism_values.csv",
    "multi_seed_manifest.json",
)
HISTORICAL_CORRECTED_AGGREGATE_FILES = (
    "ten_scenario_corrected_values.csv",
    "ten_scenario_corrected_summary.csv",
    "ten_scenario_per_mechanism_values.csv",
    "ten_scenario_per_mechanism_summary.csv",
    "ten_scenario_corrected_manifest.json",
    "old_vs_corrected_leakage_comparison.csv",
    "old_vs_corrected_leakage_comparison.json",
    "primary_corrected_model_attribution.csv",
    "primary_corrected_permutation_importance.csv",
    "primary_corrected_ablation_summary.csv",
    "primary_corrected_diagnostic_metadata.json",
)
HISTORICAL_AGGREGATE_FILES = (
    *HISTORICAL_PRIMARY_AGGREGATE_FILES,
    *HISTORICAL_CORRECTED_AGGREGATE_FILES,
)
CONFIRMATORY_EVIDENCE_FILES = (
    "confirmatory_calibration_curve.csv",
    "confirmatory_development_model_comparison.csv",
    "confirmatory_evidence_manifest.json",
    "confirmatory_result.csv",
    "confirmatory_threshold_metrics.csv",
    "confirmatory_top_k_curve.csv",
    "confirmatory_development_fold_metrics.csv",
    "confirmatory_development_ablation_summary.csv",
    "confirmatory_selected_hyperparameters.json",
)
CONFIRMATORY_PUBLIC_FEATURE_CONTRACT_FILES = (
    "final_feature_contract_audit.json",
    "model_categorical_value_provenance.csv",
    "clean_vs_injected_categorical_vocabulary.csv",
    "fraud_created_model_value_audit.csv",
    "episode_semantics_remediation_summary.json",
    "fitted_transformed_feature_audit.csv",
    "fitted_transformed_feature_contract.json",
)
PUBLIC_MODEL_FILES = (
    "experiment_manifest.json",
    "frozen_policy.json",
    "final_test_access.json",
    "split_manifest.json",
    "final_test_partition_evidence.json",
    "metrics_summary.csv",
    "bootstrap_confidence_intervals.csv",
    "model_comparison.csv",
    "nested_cv_summary.csv",
    "fold_metrics.csv",
    "inner_cv_trials.csv",
    "final_model_inner_cv_trials.csv",
    "top_k_metrics.csv",
    "threshold_metrics.csv",
    "calibration_metrics.csv",
    "calibration_curve.csv",
    "per_mechanism_metrics.csv",
    "amount_blind_metrics.csv",
    "amount_blind_top_k_metrics.csv",
    "amount_matched_metrics.csv",
    "final_selected_vs_simple_comparator.csv",
    "statistical_tests.csv",
    "model_feature_importance.csv",
    "permutation_importance.csv",
    "ablation_metrics.csv",
    "ablation_delta_vs_baseline.csv",
    "resolved_ml_config.json",
    "final_feature_contract_audit.json",
    "model_categorical_value_provenance.csv",
    "clean_vs_injected_categorical_vocabulary.csv",
    "fraud_created_model_value_audit.csv",
    "episode_semantics_remediation_summary.json",
    "fitted_transformed_feature_audit.csv",
    "fitted_transformed_feature_contract.json",
)
PUBLIC_PRIMARY_RECONCILIATION_FILES = (
    "fraud_injection_plan.csv",
    "fraud_mechanism_reconciliation.csv",
    "fraud_subtype_reconciliation.csv",
    "fraud_prevalence_reconciliation.json",
)
POST_EXECUTION_ALLOWED_CHANGED_PATHS = (
    "README.md",
    "docs/ARCHITECTURE_AND_ML_PROCESS.md",
    "docs/DATA_SOURCES_AND_RIGHTS.md",
    "docs/RUNBOOK.md",
    "scripts/assemble_v13_complete_manuscript_assets.py",
    "scripts/build_submission_release.py",
    "scripts/build_v13_submission_package.py",
    "scripts/generate_v12_manuscript_assets.py",
    "scripts/generate_v13_manuscript_assets.py",
    "scripts/validate_v13_submission.py",
    "src/japan_claims_anti_fraud/experiments/aggregate_revision.py",
    "src/japan_claims_anti_fraud/experiments/confirmatory_export.py",
    "tests/test_assemble_v13_complete_manuscript_assets.py",
    "tests/test_build_submission_release.py",
    "tests/test_build_v13_submission_package.py",
    "tests/test_confirmatory_export.py",
    "tests/test_generate_v12_manuscript_assets.py",
    "tests/test_generate_v13_manuscript_assets.py",
    "tests/test_prepare_v12_manuscript_artifacts.py",
    "tests/test_v12_multi_seed_aggregate.py",
    "tests/test_v12_release_builder.py",
    "tests/test_v13_corrected_historical.py",
    "tests/test_validate_v13_submission.py",
)
DERIVED_TOOL_PATHS = (
    "scripts/assemble_v13_complete_manuscript_assets.py",
    "scripts/generate_v12_manuscript_assets.py",
    "scripts/generate_v13_manuscript_assets.py",
    "src/japan_claims_anti_fraud/experiments/aggregate_revision.py",
    "src/japan_claims_anti_fraud/experiments/confirmatory_export.py",
)


def build_submission_release(
    project_root: str | Path,
    historical_output_root: str | Path,
    confirmatory_output_root: str | Path,
    confirmatory_evidence_dir: str | Path,
    release_dir: str | Path,
    release_zip: str | Path,
    *,
    release_id: str,
    release_url: str | None = None,
    protocol_commit: str | None = None,
    superseded_release_tag: str = SUPERSEDED_V12_RELEASE_TAG,
    superseded_release_url: str = SUPERSEDED_V12_RELEASE_URL,
) -> dict[str, object]:
    project_root = Path(project_root).resolve()
    historical_root = Path(historical_output_root).resolve()
    confirmatory_root = Path(confirmatory_output_root).resolve()
    confirmatory_evidence = Path(confirmatory_evidence_dir).resolve()
    release_dir = Path(release_dir).resolve()
    release_zip = Path(release_zip).resolve()
    if RELEASE_ID_PATTERN.fullmatch(str(release_id)) is None:
        raise ValueError(
            "Release ID must include the v13 confirmatory seed and date: "
            "jdsa-404d6841-v13-confirmatory-202611-YYYYMMDD"
            " with an optional immutable -rN revision suffix"
        )
    current_release_url = release_url or (
        f"{GITHUB_RELEASE_BASE_URL}/{release_id}"
    )
    _validate_release_urls(
        release_id=release_id,
        release_url=current_release_url,
        superseded_release_tag=superseded_release_tag,
        superseded_release_url=superseded_release_url,
    )
    _validate_confirmatory_evidence_allowlist(confirmatory_evidence)

    historical_identity = _read_json(historical_root / "execution_identity.json")
    confirmatory_identity = _read_json(confirmatory_root / "execution_identity.json")
    release_code_identity = _validate_release_code_identity(
        project_root,
        historical_identity,
        confirmatory_identity,
        protocol_commit=protocol_commit,
    )
    _validate_corrected_historical_scenarios(
        historical_root,
        expected_input_fingerprint=str(
            historical_identity["fingerprint_sha256"]
        ),
    )
    _validate_confirmatory_export_against_run(
        project_root,
        confirmatory_evidence,
        confirmatory_root,
    )
    confirmatory_manifest = _read_json(
        confirmatory_evidence / "confirmatory_evidence_manifest.json"
    )
    historical_manifest_path = (
        historical_root
        / "aggregate_corrected_historical"
        / "ten_scenario_corrected_manifest.json"
    )
    historical_manifest = _read_json(historical_manifest_path)
    confirmatory_result = pd.read_csv(confirmatory_evidence / "confirmatory_result.csv")
    if len(confirmatory_result) != 1:
        raise ValueError("Expected exactly one exported confirmatory result.")
    result = confirmatory_result.iloc[0]
    if (
        confirmatory_manifest.get("validation_status") != "PASS"
        or confirmatory_manifest.get("scenario_id") != CONFIRMATORY_SCENARIO
        or str(result["scenario_id"]) != CONFIRMATORY_SCENARIO
        or str(result["pooling_policy"]) != "excluded_from_primary_multiseed_aggregate"
        or confirmatory_manifest.get("code_commit")
        != confirmatory_identity.get("git_commit")
    ):
        raise ValueError(
            "Confirmatory export identity or non-pooling contract is invalid."
        )
    work = Path(tempfile.mkdtemp(prefix="submission-release-inputs-"))
    try:
        overview = work / "README.md"
        overview.write_text(
            _release_overview(
                release_id,
                current_release_url,
                release_code_identity,
                historical_identity,
                confirmatory_identity,
                historical_manifest,
                confirmatory_manifest,
                result,
            ),
            encoding="utf-8",
        )
        provenance = work / "dual_provenance_manifest.json"
        provenance.write_bytes(
            _json_bytes(
                {
                    "schema_version": "jdsa-dual-provenance-release-v3",
                    "release_id": release_id,
                    "public_code": {
                        "code_commit": release_code_identity["code_commit"],
                        "public_commit": release_code_identity["public_commit"],
                        "git_tree": release_code_identity["public_git_tree"],
                        "protocol_commit": release_code_identity[
                            "protocol_commit"
                        ],
                        "execution_commit": release_code_identity[
                            "execution_commit"
                        ],
                        "execution_git_tree": release_code_identity[
                            "execution_git_tree"
                        ],
                        "post_execution_change_audit_sha256": (
                            release_code_identity[
                                "post_execution_change_audit"
                            ]["audit_payload_sha256"]
                        ),
                        "derived_tool_sha256": release_code_identity[
                            "derived_tool_sha256"
                        ],
                    },
                    "historical_corrected": {
                        "evidence_role": "corrected_diagnostic_supporting_with_prior_campaign_access",
                        "code_commit": historical_identity["git_commit"],
                        "git_tree": historical_identity["git_tree"],
                        "execution_fingerprint_sha256": historical_identity[
                            "fingerprint_sha256"
                        ],
                        "scenario_ids": list(HISTORICAL_SCENARIOS),
                    },
                    "confirmatory": {
                        "evidence_role": "independent_precommitted_confirmatory",
                        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
                        "code_commit": confirmatory_identity["git_commit"],
                        "git_tree": confirmatory_identity["git_tree"],
                        "execution_fingerprint_sha256": confirmatory_identity[
                            "fingerprint_sha256"
                        ],
                        "scenario_id": CONFIRMATORY_SCENARIO,
                        "protocol_sha256": str(result["protocol_sha256"]),
                        "freeze_sha256": str(result["freeze_sha256"]),
                        "access_ledger_sha256": str(
                            result["final_test_access_ledger_sha256"]
                        ),
                        "evidence_manifest_sha256": _sha256(
                            confirmatory_evidence
                            / "confirmatory_evidence_manifest.json"
                        ),
                    },
                    "confidential_or_real_claim_data_included": False,
                    "row_level_synthetic_data_included": False,
                    "rights_unresolved_reference_data_included": False,
                    "manuscript_or_reviewer_response_included": False,
                }
            )
        )
        execution_input_audit = work / "execution_input_audit.json"
        execution_input_audit.write_bytes(
            _json_bytes(release_code_identity["execution_input_audit"])
        )
        supersession_notice = work / V12_SUPERSESSION_NOTICE_PATH
        supersession_notice.write_text(
            _v12_supersession_notice(
                previous_tag=superseded_release_tag,
                previous_url=superseded_release_url,
                replacement_tag=release_id,
                replacement_url=current_release_url,
            ),
            encoding="utf-8",
        )
        release_inventory = work / "v13_release_inventory.json"
        # The inventory lists its own archive path, so create the source before
        # expanding the exact producer allowlist.  Its bytes are written only
        # after the non-recursive path graph has been fixed.
        release_inventory.write_bytes(b"{}\n")
        items = _release_items(
            project_root,
            historical_root,
            confirmatory_root,
            confirmatory_evidence,
            overview,
            provenance,
            execution_input_audit,
            supersession_notice,
            release_inventory,
        )
        archive_paths = _expanded_release_archive_paths(items)
        release_inventory.write_bytes(
            _json_bytes(
                _v13_release_inventory(
                    release_id=release_id,
                    release_url=current_release_url,
                    historical_identity=historical_identity,
                    confirmatory_identity=confirmatory_identity,
                    release_code_identity=release_code_identity,
                    historical_manifest=historical_manifest,
                    historical_manifest_path=historical_manifest_path,
                    confirmatory_manifest=confirmatory_manifest,
                    confirmatory_manifest_path=(
                        confirmatory_evidence
                        / "confirmatory_evidence_manifest.json"
                    ),
                    archive_paths=archive_paths,
                    superseded_release_tag=superseded_release_tag,
                    superseded_release_url=superseded_release_url,
                    supersession_notice=supersession_notice,
                )
            )
        )
        metadata = {
            "release_id": release_id,
            "release_url": current_release_url,
            "historical_execution_commit": historical_identity["git_commit"],
            "confirmatory_execution_commit": confirmatory_identity["git_commit"],
            "code_commit": release_code_identity["code_commit"],
            "public_commit": release_code_identity["public_commit"],
            "public_git_tree": release_code_identity["public_git_tree"],
            "protocol_commit": release_code_identity["protocol_commit"],
            "execution_commit": release_code_identity["execution_commit"],
            "execution_git_tree": release_code_identity[
                "execution_git_tree"
            ],
            "post_execution_change_audit_sha256": release_code_identity[
                "post_execution_change_audit"
            ]["audit_payload_sha256"],
            "derived_tool_sha256": release_code_identity[
                "derived_tool_sha256"
            ],
            "execution_input_audit_private_source_sha256": _sha256(
                execution_input_audit
            ),
            "confirmatory_scenario_id": CONFIRMATORY_SCENARIO,
            "confirmatory_pooling_policy": (
                "excluded_from_primary_multiseed_aggregate"
            ),
            "confidential_or_real_claim_data_included": False,
            "row_level_synthetic_data_included": False,
            "rights_unresolved_reference_data_included": False,
            "manuscript_or_reviewer_response_included": False,
            "v13_release_inventory_schema": RELEASE_INVENTORY_SCHEMA,
            "v13_release_inventory_sha256": _sha256(release_inventory),
            "superseded_v12_release_tag": superseded_release_tag,
            "superseded_v12_release_url": superseded_release_url,
        }
        first = build_revision_release(
            release_dir,
            release_zip,
            items,
            release_id=release_id,
            metadata=metadata,
            public_path_roots={
                "project": project_root,
                "historical-run": historical_root,
                "confirmatory-run": confirmatory_root,
            },
        )
        second_root = Path(
            tempfile.mkdtemp(
                prefix=f".{release_dir.name}.verification-",
                dir=release_dir.parent,
            )
        )
        try:
            second_dir = second_root / "release"
            second_zip = second_root / "release.zip"
            second = build_revision_release(
                second_dir,
                second_zip,
                items,
                release_id=release_id,
                metadata=metadata,
                public_path_roots={
                    "project": project_root,
                    "historical-run": historical_root,
                    "confirmatory-run": confirmatory_root,
                },
            )
            if release_zip.read_bytes() != second_zip.read_bytes() or _tree_hash(
                release_dir
            ) != _tree_hash(second_dir):
                raise ValueError("Independent submission-release builds differ.")
            receipt_path = Path(str(first["receipt_path"]))
            receipt = _read_json(receipt_path)
            receipt["double_build_verification"] = {
                "performed": True,
                "byte_identical": True,
                "tree_identical": True,
                "first_zip_sha256": first["release_zip_sha256"],
                "second_zip_sha256": second["release_zip_sha256"],
            }
            receipt_path.write_bytes(_json_bytes(receipt))
            validate_release_receipt(
                release_zip,
                receipt_path,
                require_double_build=True,
            )
            validation = validate_release_archive(release_zip)
            return {
                **first,
                "receipt": receipt,
                "double_build_verification": receipt["double_build_verification"],
                "archive_validation": validation,
                "release_url": current_release_url,
                "code_commit": release_code_identity["code_commit"],
                "public_commit": release_code_identity["public_commit"],
                "public_git_tree": release_code_identity["public_git_tree"],
                "protocol_commit": release_code_identity["protocol_commit"],
                "execution_commit": release_code_identity[
                    "execution_commit"
                ],
                "execution_git_tree": release_code_identity[
                    "execution_git_tree"
                ],
                "post_execution_change_audit": release_code_identity[
                    "post_execution_change_audit"
                ],
                "execution_input_audit": release_code_identity[
                    "execution_input_audit"
                ],
                "v13_release_inventory_sha256": _sha256(
                    release_inventory
                ),
                "v12_supersession_notice_sha256": _sha256(
                    supersession_notice
                ),
            }
        finally:
            shutil.rmtree(second_root, ignore_errors=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _release_items(
    project: Path,
    historical: Path,
    confirmatory: Path,
    confirmatory_evidence: Path,
    overview: Path,
    provenance: Path,
    execution_input_audit: Path,
    supersession_notice: Path,
    release_inventory: Path,
) -> list[ReleaseItem]:
    items = [
        ReleaseItem(overview, "README.md", "release_readme"),
        ReleaseItem(
            supersession_notice,
            V12_SUPERSESSION_NOTICE_PATH,
            "supersession_notice",
        ),
        ReleaseItem(provenance, "provenance/dual_provenance_manifest.json"),
        ReleaseItem(
            execution_input_audit,
            EXECUTION_INPUT_AUDIT_PATH,
            "execution_input_audit",
        ),
        ReleaseItem(
            release_inventory,
            RELEASE_INVENTORY_PATH,
            "release_inventory",
        ),
        ReleaseItem(project / "README.md", "code/README.md"),
        ReleaseItem(project / "LICENSE", "code/LICENSE"),
        ReleaseItem(project / "pyproject.toml", "code/pyproject.toml"),
        ReleaseItem(project / "requirements.txt", "code/requirements.txt"),
        ReleaseItem(
            project / "requirements-dev.txt",
            "code/requirements-dev.txt",
        ),
        ReleaseItem(project / "src", "code/src"),
        ReleaseItem(project / "main.py", "code/main.py"),
        ReleaseItem(project / "configs", "code/configs"),
        ReleaseItem(project / "scripts", "code/scripts"),
        ReleaseItem(project / "docs", "code/docs"),
        ReleaseItem(
            historical / "execution_identity.json",
            "historical_corrected/provenance/execution_identity.json",
        ),
        ReleaseItem(
            confirmatory_evidence,
            "confirmatory/evidence",
        ),
        ReleaseItem(
            confirmatory / "execution_identity.json",
            "confirmatory/provenance/execution_identity.json",
        ),
        ReleaseItem(
            confirmatory / "confirmatory_preaccess_attestation.json",
            "confirmatory/provenance/preaccess_attestation.json",
        ),
        ReleaseItem(
            confirmatory / "orchestration_plan.json",
            "confirmatory/provenance/orchestration_plan.json",
        ),
        ReleaseItem(
            confirmatory / "orchestration_completion.json",
            "confirmatory/provenance/orchestration_completion.json",
        ),
    ]
    for name in HISTORICAL_PRIMARY_AGGREGATE_FILES:
        source = historical / "aggregate_primary" / name
        if not source.is_file():
            raise FileNotFoundError(source)
        items.append(
            ReleaseItem(
                source,
                f"historical_corrected/aggregate_primary/{name}",
            )
        )
    for name in HISTORICAL_CORRECTED_AGGREGATE_FILES:
        source = historical / "aggregate_corrected_historical" / name
        if not source.is_file():
            raise FileNotFoundError(source)
        items.append(
            ReleaseItem(
                source,
                f"historical_corrected/aggregate_ten_scenario/{name}",
            )
        )
    for scenario_id in HISTORICAL_SCENARIOS:
        scenario = historical / scenario_id
        items.extend(
            [
                ReleaseItem(
                    scenario / "scenario_manifest.json",
                    f"historical_corrected/scenarios/{scenario_id}/scenario_manifest.json",
                ),
                ReleaseItem(
                    scenario / "scenario_completion.json",
                    f"historical_corrected/scenarios/{scenario_id}/scenario_completion.json",
                ),
            ]
        )
        for name in PUBLIC_MODEL_FILES:
            source = scenario / "model" / name
            if not source.is_file():
                raise FileNotFoundError(source)
            items.append(
                ReleaseItem(
                    source,
                    f"historical_corrected/scenarios/{scenario_id}/model/{name}",
                )
            )
        if scenario_id == "primary_seed_202604":
            reconciliation_root = (
                scenario / "generate" / "fraud_injected"
            )
            for name in PUBLIC_PRIMARY_RECONCILIATION_FILES:
                source = reconciliation_root / name
                if not source.is_file():
                    raise FileNotFoundError(source)
                items.append(
                    ReleaseItem(
                        source,
                        "historical_corrected/scenarios/"
                        f"{scenario_id}/generation_reconciliation/{name}",
                    )
                )
    confirmatory_scenario = confirmatory / CONFIRMATORY_SCENARIO
    for source, archive_path in [
        (
            confirmatory_scenario / "scenario_manifest.json",
            "confirmatory/provenance/scenario_manifest.json",
        ),
        (
            confirmatory_scenario / "scenario_completion.json",
            "confirmatory/provenance/scenario_completion.json",
        ),
        (
            confirmatory_scenario / "model" / "frozen_policy.json",
            "confirmatory/provenance/frozen_policy.json",
        ),
        (
            confirmatory_scenario / "model" / "final_test_access.json",
            "confirmatory/provenance/final_test_access.json",
        ),
        (
            confirmatory_scenario / "model" / "experiment_manifest.json",
            "confirmatory/provenance/experiment_manifest.json",
        ),
        (
            confirmatory_scenario / "model" / "split_manifest.json",
            "confirmatory/provenance/split_manifest.json",
        ),
        (
            confirmatory_scenario / "model" / "final_test_partition_evidence.json",
            "confirmatory/provenance/final_test_partition_evidence.json",
        ),
    ]:
        items.append(ReleaseItem(source, archive_path))
    for name in CONFIRMATORY_PUBLIC_FEATURE_CONTRACT_FILES:
        source = confirmatory_scenario / "model" / name
        if not source.is_file():
            raise FileNotFoundError(source)
        items.append(
            ReleaseItem(
                source,
                f"confirmatory/feature_contract/{name}",
            )
        )
    return items


def _expanded_release_archive_paths(
    items: list[ReleaseItem],
) -> tuple[str, ...]:
    """Return the exact archive graph produced by ``build_revision_release``."""

    paths: set[str] = set()
    for item in items:
        source = Path(item.source)
        if source.is_dir():
            for path in sorted(source.rglob("*")):
                relative = path.relative_to(source)
                if path.is_file() and not _is_forbidden(relative):
                    archive_path = (
                        Path(item.archive_path) / relative
                    ).as_posix()
                    if archive_path in paths:
                        raise ValueError(
                            f"Duplicate expanded release path: {archive_path}"
                        )
                    paths.add(archive_path)
        elif source.is_file():
            if item.archive_path in paths:
                raise ValueError(
                    f"Duplicate expanded release path: {item.archive_path}"
                )
            paths.add(item.archive_path)
        else:
            raise FileNotFoundError(source)
    paths.update(
        {
            RELEASE_TRANSFORM_MANIFEST_PATH,
            RELEASE_MANIFEST_PATH,
        }
    )
    return tuple(sorted(paths))


def _records_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _require_run_ids(
    value: object,
    *,
    context: str,
) -> dict[str, str]:
    expected = {
        "generation_run_id",
        "model_experiment_id",
        "combined_run_id",
    }
    if (
        not isinstance(value, dict)
        or set(value) != expected
        or any(
            not isinstance(item, str) or not item
            for item in value.values()
        )
    ):
        raise ValueError(f"{context} lacks the exact three run identities.")
    return {key: str(value[key]) for key in sorted(expected)}


def _v13_release_inventory(
    *,
    release_id: str,
    release_url: str,
    historical_identity: dict[str, object],
    confirmatory_identity: dict[str, object],
    release_code_identity: dict[str, object],
    historical_manifest: dict[str, object],
    historical_manifest_path: Path,
    confirmatory_manifest: dict[str, object],
    confirmatory_manifest_path: Path,
    archive_paths: tuple[str, ...],
    superseded_release_tag: str,
    superseded_release_url: str,
    supersession_notice: Path,
) -> dict[str, object]:
    confirmatory_run_ids = _require_run_ids(
        confirmatory_manifest.get("run_ids"),
        context="Confirmatory evidence manifest",
    )
    primary_diagnostic_run_ids = _require_run_ids(
        historical_manifest.get("primary_diagnostic_run_ids"),
        context="Corrected historical aggregate manifest",
    )
    historical_aggregate_run_id = historical_manifest.get(
        "aggregate_run_id"
    )
    if (
        confirmatory_manifest.get("schema_version")
        != "confirmatory-evidence-export-v2"
        or confirmatory_manifest.get("validation_status") != "PASS"
        or confirmatory_manifest.get("scenario_id")
        != CONFIRMATORY_SCENARIO
        or confirmatory_manifest.get("code_commit")
        != confirmatory_identity.get("git_commit")
        or historical_manifest.get("schema_version")
        != CORRECTED_HISTORICAL_AGGREGATE_SCHEMA
        or historical_manifest.get("status") != "COMPLETE"
        or historical_manifest.get("pr_auc_definition")
        != CORRECTED_PR_AUC_DEFINITION
        or historical_manifest.get("summary_count_field")
        != CORRECTED_HISTORICAL_SUMMARY_COUNT_FIELD
        or historical_manifest.get("comparison_metric_units")
        != CORRECTED_HISTORICAL_COMPARISON_METRIC_UNITS
        or historical_manifest.get("scenario_ids")
        != list(HISTORICAL_SCENARIOS)
        or not isinstance(historical_aggregate_run_id, str)
        or not historical_aggregate_run_id
    ):
        raise ValueError(
            "Release inventory source manifests are incomplete or stale."
        )
    protocol_sha256 = str(confirmatory_manifest.get("protocol_sha256", ""))
    freeze_sha256 = str(confirmatory_manifest.get("freeze_sha256", ""))
    access_sha256 = str(
        confirmatory_manifest.get(
            "final_test_access_ledger_sha256",
            "",
        )
    )
    if any(
        re.fullmatch(r"[0-9a-f]{64}", digest) is None
        for digest in (protocol_sha256, freeze_sha256, access_sha256)
    ):
        raise ValueError(
            "Confirmatory manifest lacks protocol/freeze/access hashes."
        )
    if (
        RELEASE_INVENTORY_PATH not in archive_paths
        or V12_SUPERSESSION_NOTICE_PATH not in archive_paths
        or RELEASE_TRANSFORM_MANIFEST_PATH not in archive_paths
        or RELEASE_MANIFEST_PATH not in archive_paths
        or len(archive_paths) != len(set(archive_paths))
    ):
        raise ValueError("The v13 release archive graph is incomplete.")
    return {
        "schema_version": RELEASE_INVENTORY_SCHEMA,
        "release_tag": release_id,
        "release_url": release_url,
        "code_commit": release_code_identity["code_commit"],
        "public_commit": release_code_identity["public_commit"],
        "git_tree": release_code_identity["public_git_tree"],
        "protocol_commit": release_code_identity["protocol_commit"],
        "execution_commit": release_code_identity["execution_commit"],
        "execution_git_tree": release_code_identity[
            "execution_git_tree"
        ],
        "post_execution_change_audit": release_code_identity[
            "post_execution_change_audit"
        ],
        "derived_tool_sha256": release_code_identity[
            "derived_tool_sha256"
        ],
        "confirmatory": {
            "path": (
                "confirmatory/evidence/"
                "confirmatory_evidence_manifest.json"
            ),
            "private_source_sha256": _sha256(
                confirmatory_manifest_path
            ),
            "seed": 202611,
            "run_ids": confirmatory_run_ids,
            "protocol_sha256": protocol_sha256,
            "freeze_sha256": freeze_sha256,
            "final_test_access_ledger_sha256": access_sha256,
        },
        "historical": {
            "path": (
                "historical_corrected/aggregate_ten_scenario/"
                "ten_scenario_corrected_manifest.json"
            ),
            "private_source_sha256": _sha256(
                historical_manifest_path
            ),
            "aggregate_run_id": historical_aggregate_run_id,
            "primary_diagnostic_run_ids": primary_diagnostic_run_ids,
            "scenario_ids": list(HISTORICAL_SCENARIOS),
        },
        "archive_graph": {
            "schema_version": RELEASE_PAYLOAD_GRAPH_SCHEMA,
            "archive_paths": list(archive_paths),
            "archive_file_count": len(archive_paths),
            "path_set_sha256": _records_sha256(list(archive_paths)),
        },
        "v12_supersession": {
            "status": "SUPERSEDED_BY_V13",
            "previous_tag": superseded_release_tag,
            "previous_url": superseded_release_url,
            "replacement_tag": release_id,
            "replacement_url": release_url,
            "notice_path": V12_SUPERSESSION_NOTICE_PATH,
            "private_source_sha256": _sha256(supersession_notice),
        },
    }


def _validate_release_urls(
    *,
    release_id: str,
    release_url: str,
    superseded_release_tag: str,
    superseded_release_url: str,
) -> None:
    if release_url != f"{GITHUB_RELEASE_BASE_URL}/{release_id}":
        raise ValueError(
            "release_url must be the canonical GitHub URL for release_id."
        )
    if (
        "v12" not in superseded_release_tag.casefold()
        or superseded_release_url
        != f"{GITHUB_RELEASE_BASE_URL}/{superseded_release_tag}"
        or superseded_release_tag == release_id
    ):
        raise ValueError(
            "The superseded v12 tag/URL identity is not canonical."
        )


def _v12_supersession_notice(
    *,
    previous_tag: str,
    previous_url: str,
    replacement_tag: str,
    replacement_url: str,
) -> str:
    return f"""# Supersession notice

The preserved v12 release `{previous_tag}` ({previous_url}) is superseded for
current manuscript evidence by `{replacement_tag}` ({replacement_url}).

The v12 record remains public as historical audit evidence. It must not be used
as the principal or current evidence because its fitted feature matrix included
a fraud-created episode-category target proxy. The v13 release contains the
leakage-safe replacement evidence.
"""


def _release_overview(
    release_id: str,
    release_url: str,
    release_code_identity: dict[str, object],
    historical_identity: dict[str, object],
    confirmatory_identity: dict[str, object],
    historical_manifest: dict[str, object],
    confirmatory_manifest: dict[str, object],
    result: pd.Series,
) -> str:
    confirmatory_run_ids = _require_run_ids(
        confirmatory_manifest.get("run_ids"),
        context="Confirmatory evidence manifest",
    )
    historical_run_id = str(historical_manifest.get("aggregate_run_id", ""))
    if not historical_run_id:
        raise ValueError("Historical aggregate run ID is missing.")
    return f"""# {release_id}

This is the manuscript-specific, aggregate-only reproducibility companion for revision `jdsa-404d6841`.

- Public release URL: {release_url}
- Public packaged-code and tag commit: `{release_code_identity["public_commit"]}`
- Public packaged-code Git tree: `{release_code_identity["public_git_tree"]}`
- Protocol commit: `{release_code_identity["protocol_commit"]}`
- Scenario execution commit: `{release_code_identity["execution_commit"]}`
- Scenario execution Git tree: `{release_code_identity["execution_git_tree"]}`
- Confirmatory combined run ID: `{confirmatory_run_ids["combined_run_id"]}`
- Corrected historical aggregate run ID: `{historical_run_id}`

## Evidence roles

- Corrected historical diagnostics: ten scenarios executed under the v13 leakage-safe feature contract at execution commit `{historical_identity["git_commit"]}`. Their deterministic final partitions had prior diagnostic-campaign access and are not described as never-seen holdouts.
- Precommitted confirmation: `{CONFIRMATORY_SCENARIO}` at execution commit `{confirmatory_identity["git_commit"]}`, generated only after the protocol commit and evaluated once after model, calibrator, and threshold freeze according to the included process attestation and access ledger.
- Aggregate/export/release derivation uses the public descendant commit `{release_code_identity["public_commit"]}`. Its exact post-execution path-and-blob audit is sealed in `provenance/v13_release_inventory.json`; no evaluation-affecting execution path changed.
- The confirmatory seed is intentionally excluded from the corrected historical five-seed aggregate and ten-scenario sensitivity table.
- The v12 release and seed-202609 confirmation are retained only as superseded historical audit records; neither supplies current manuscript evidence.

The confirmatory final result was PR AUC {float(result["pr_auc"]):.6f} (95% percentile-bootstrap interval {float(result["pr_auc_ci_low"]):.6f}–{float(result["pr_auc_ci_high"]):.6f}), ROC AUC {float(result["roc_auc"]):.6f}, Brier score {float(result["brier_score"]):.6f}, and ECE {float(result["ece"]):.6f}. At the predeclared 1% review budget, precision was {float(result["top_1pct_precision"]):.6f}, recall {float(result["top_1pct_recall"]):.6f}, and recovered injected amount {float(result["top_1pct_fraud_amount_recovered_yen"]):.0f} synthetic yen.

## Data boundary

No confidential, employer-held, insurer-held, or other real claim-level data are included. No generated patient-, provider-, episode-, claim-, feature-, score-, prediction-, fold-, or identifier-level tables are included. Rights-unresolved third-party reference tables under the local `data/` directory are also excluded. Manuscript/article text and the reviewer response are excluded and are delivered only through the journal submission system. The archive contains code/configuration, public-safe documentation, aggregate evidence, sanitized provenance, and hashes only.

The findings are internal to a designed synthetic benchmark. They are not estimates of Japanese fraud prevalence, real-world detection performance, collectible savings, provider misconduct, or deployment readiness.

## Verification

Keep the ZIP and its adjacent `.receipt.json` file together, then run:

```bash
python scripts/check_release_zip.py RELEASE.zip --aggregate-only --receipt RELEASE.zip.receipt.json --require-double-build
```

The aggregate-only profile verifies the embedded manifest, content hygiene, external receipt, and deterministic byte-identical double build without expecting journal-only manuscript artifacts.
"""


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _validate_confirmatory_evidence_allowlist(root: Path) -> None:
    actual = {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    }
    expected = set(CONFIRMATORY_EVIDENCE_FILES)
    if actual != expected:
        raise ValueError(
            "Confirmatory evidence directory differs from the public allowlist: "
            f"missing={sorted(expected - actual)} extra={sorted(actual - expected)}"
        )


def _git_bytes(project_root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", *args],
        cwd=project_root,
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise ValueError(
            "Git identity command failed: "
            f"git {' '.join(args)}: "
            f"{result.stderr.decode('utf-8', errors='replace').strip()}"
        )
    return result.stdout


def _git_text(project_root: Path, *args: str) -> str:
    return _git_bytes(project_root, *args).decode(
        "utf-8",
        errors="strict",
    ).strip()


def _git_blob_at(
    project_root: Path,
    revision: str,
    relative: str,
    *,
    required: bool,
) -> bytes | None:
    tree_entry = _git_bytes(
        project_root,
        "ls-tree",
        "-z",
        revision,
        "--",
        relative,
    )
    if not tree_entry:
        if required:
            raise ValueError(
                f"Required Git blob is absent at {revision}:{relative}"
            )
        return None
    records = [record for record in tree_entry.split(b"\0") if record]
    if len(records) != 1:
        raise ValueError(
            f"Git tree lookup is ambiguous at {revision}:{relative}"
        )
    try:
        metadata, raw_path = records[0].split(b"\t", maxsplit=1)
        raw_mode, raw_type, raw_object = metadata.split(b" ", maxsplit=2)
    except ValueError as exc:
        raise ValueError(
            f"Git tree lookup is malformed at {revision}:{relative}"
        ) from exc
    if (
        raw_path.decode("utf-8", errors="surrogateescape") != relative
        or raw_type != b"blob"
        or raw_mode not in {b"100644", b"100755"}
    ):
        raise ValueError(
            "Symlink, submodule, tree, or unsupported Git mode is not "
            f"permitted at {revision}:{relative}"
        )
    return _git_bytes(
        project_root,
        "cat-file",
        "blob",
        raw_object.decode("ascii"),
    )


def _tracked_ignore_policy(
    project_root: Path,
    relative: str,
    *,
    execution_commit: str,
    public_commit: str,
) -> dict[str, str]:
    completed = subprocess.run(
        [
            "git",
            "check-ignore",
            "--verbose",
            "--no-index",
            "--stdin",
            "-z",
        ],
        cwd=project_root,
        input=relative.encode("utf-8") + b"\0",
        check=False,
        capture_output=True,
    )
    fields = completed.stdout.split(b"\0")
    if fields and fields[-1] == b"":
        fields.pop()
    if completed.returncode != 0 or len(fields) != 4:
        raise ValueError(
            "External execution input is not ignored by repository policy: "
            f"{relative}"
        )
    source_raw, line_raw, pattern_raw, reported_raw = fields
    try:
        source = source_raw.decode("utf-8", errors="strict")
        line = line_raw.decode("ascii", errors="strict")
        pattern = pattern_raw.decode("utf-8", errors="strict")
        reported = reported_raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "External execution input has a malformed Git-ignore record."
        ) from exc
    source_path = Path(source)
    if (
        reported != relative
        or not line.isdigit()
        or int(line) <= 0
        or not pattern
        or source_path.is_absolute()
        or ".." in source_path.parts
        or "\\" in source
        or source_path.as_posix() != source
        or source_path.name != ".gitignore"
    ):
        raise ValueError(
            "External execution input is not covered by a tracked "
            f"repository .gitignore rule: {relative}"
        )
    execution_policy = _git_blob_at(
        project_root,
        execution_commit,
        source,
        required=True,
    )
    public_policy = _git_blob_at(
        project_root,
        public_commit,
        source,
        required=True,
    )
    if (
        execution_policy is None
        or public_policy is None
        or execution_policy != public_policy
    ):
        raise ValueError(
            "External execution input Git-ignore policy is not identical at "
            "the execution and public commits."
        )
    return {
        "source": source,
        "sha256": hashlib.sha256(execution_policy).hexdigest(),
    }


def _validate_execution_inputs(
    project_root: Path,
    declared: dict[object, object],
    *,
    execution_commit: str,
    public_commit: str,
) -> dict[str, object]:
    tracked_records: list[dict[str, str]] = []
    external_records: list[dict[str, str]] = []
    ignore_policy_records: dict[str, str] = {}
    observed_paths: set[str] = set()
    for raw_relative, raw_digest in sorted(
        declared.items(),
        key=lambda item: str(item[0]),
    ):
        relative_text = str(raw_relative)
        relative = Path(relative_text)
        digest = str(raw_digest)
        if (
            not isinstance(raw_relative, str)
            or not isinstance(raw_digest, str)
            or not relative_text
            or relative_text in observed_paths
            or relative.is_absolute()
            or ".." in relative.parts
            or "\\" in relative_text
            or relative.as_posix() != relative_text
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise ValueError(
                f"Unsafe execution-identity input record: {raw_relative}"
            )
        observed_paths.add(relative_text)
        execution_payload = _git_blob_at(
            project_root,
            execution_commit,
            relative_text,
            required=False,
        )
        if execution_payload is not None:
            if hashlib.sha256(execution_payload).hexdigest() != digest:
                raise ValueError(
                    "Execution commit blob differs from its sealed input "
                    f"hash: {relative_text}"
                )
            tracked_records.append(
                {"path": relative_text, "sha256": digest}
            )
            continue

        if (
            _git_blob_at(
                project_root,
                public_commit,
                relative_text,
                required=False,
            )
            is not None
        ):
            raise ValueError(
                "External execution input must remain absent from both the "
                f"execution and public commits: {relative_text}"
            )
        local_path = project_root / relative
        try:
            resolved_local = local_path.resolve(strict=True)
        except FileNotFoundError as exc:
            raise ValueError(
                f"External execution input is missing locally: {relative_text}"
            ) from exc
        if (
            local_path.is_symlink()
            or not resolved_local.is_file()
            or not resolved_local.is_relative_to(project_root.resolve())
        ):
            raise ValueError(
                "External execution input must be a regular file inside the "
                f"repository worktree: {relative_text}"
            )
        if hashlib.sha256(resolved_local.read_bytes()).hexdigest() != digest:
            raise ValueError(
                "External execution input differs from its sealed SHA-256: "
                f"{relative_text}"
            )
        ignore_policy = _tracked_ignore_policy(
            project_root,
            relative_text,
            execution_commit=execution_commit,
            public_commit=public_commit,
        )
        ignore_policy_records[ignore_policy["source"]] = ignore_policy[
            "sha256"
        ]
        external_records.append(
            {"path": relative_text, "sha256": digest}
        )

    audit: dict[str, object] = {
        "schema_version": EXECUTION_INPUT_AUDIT_SCHEMA,
        "status": "PASS",
        "declared_input_count": len(observed_paths),
        "tracked_git_blob_input_count": len(tracked_records),
        "external_ignored_input_count": len(external_records),
        "tracked_input_records_sha256": _records_sha256(tracked_records),
        "external_input_records_sha256": _records_sha256(external_records),
        "ignore_policy_source_count": len(ignore_policy_records),
        "ignore_policy_records_sha256": _records_sha256(
            ignore_policy_records
        ),
        "tracked_execution_blobs_sha256_verified": True,
        "external_inputs_local_sha256_verified": True,
        "external_inputs_absent_from_execution_commit": True,
        "external_inputs_absent_from_public_commit": True,
        "external_inputs_tracked_gitignore_policy_verified": True,
        "external_input_paths_or_content_included_in_audit": False,
    }
    audit["audit_payload_sha256"] = _records_sha256(audit)
    return audit


def _validate_release_code_identity(
    project_root: Path,
    historical_identity: dict[str, object],
    confirmatory_identity: dict[str, object],
    *,
    protocol_commit: str | None = None,
) -> dict[str, object]:
    """Seal immutable execution provenance and one narrow public descendant."""

    for label, identity in [
        ("historical", historical_identity),
        ("confirmatory", confirmatory_identity),
    ]:
        declared_fingerprint = identity.get("fingerprint_sha256")
        canonical_payload = {
            key: value
            for key, value in identity.items()
            if key != "fingerprint_sha256"
        }
        recomputed_fingerprint = hashlib.sha256(
            json.dumps(
                canonical_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if (
            identity.get("schema_version")
            != "revision-execution-identity-v2"
            or declared_fingerprint != recomputed_fingerprint
        ):
            raise ValueError(
                f"The {label} execution identity fingerprint is invalid."
            )
    identity_keys = [
        "git_commit",
        "git_tree",
        "fingerprint_sha256",
        "input_file_sha256",
    ]
    if any(
        historical_identity.get(key) != confirmatory_identity.get(key)
        for key in identity_keys
    ):
        raise ValueError(
            "Historical and confirmatory runs do not share one exact "
            "execution code/config identity."
        )
    declared = confirmatory_identity.get("input_file_sha256")
    if not isinstance(declared, dict) or not declared:
        raise ValueError("Execution identity lacks its input-file hash universe.")
    execution_commit = str(confirmatory_identity.get("git_commit", ""))
    execution_git_tree = str(confirmatory_identity.get("git_tree", ""))
    if (
        re.fullmatch(r"[0-9a-f]{40}", execution_commit) is None
        or re.fullmatch(r"[0-9a-f]{40}", execution_git_tree) is None
    ):
        raise ValueError("Execution identity lacks a canonical commit and tree.")
    observed_execution_tree = _git_text(
        project_root,
        "rev-parse",
        f"{execution_commit}^{{tree}}",
    )
    if observed_execution_tree != execution_git_tree:
        raise ValueError(
            "Execution commit does not resolve to the sealed execution Git tree."
        )
    public_commit = _git_text(project_root, "rev-parse", "--verify", "HEAD")
    public_git_tree = _git_text(project_root, "rev-parse", "HEAD^{tree}")
    execution_input_audit = _validate_execution_inputs(
        project_root,
        declared,
        execution_commit=execution_commit,
        public_commit=public_commit,
    )
    resolved_protocol_commit = str(protocol_commit or execution_commit)
    if re.fullmatch(r"[0-9a-f]{40}", resolved_protocol_commit) is None:
        raise ValueError("Protocol commit must be a full lowercase Git commit.")
    _git_text(
        project_root,
        "cat-file",
        "-e",
        f"{resolved_protocol_commit}^{{commit}}",
    )
    for ancestor, descendant, label in (
        (
            resolved_protocol_commit,
            execution_commit,
            "protocol commit is not an ancestor of the execution commit",
        ),
        (
            execution_commit,
            public_commit,
            "execution commit is not an ancestor of the public code commit",
        ),
    ):
        result = subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, descendant],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise ValueError(label)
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
        raise ValueError(
            "Public packaged-code repository must be completely clean: "
            f"{status.stdout.strip() or status.stderr.strip()}"
        )
    changed_status = _git_bytes(
        project_root,
        "diff",
        "--name-status",
        "-z",
        f"{execution_commit}..{public_commit}",
    )
    fields = changed_status.split(b"\0")
    if fields and fields[-1] == b"":
        fields.pop()
    changed: dict[str, str] = {}
    position = 0
    while position < len(fields):
        raw_status = fields[position].decode("ascii", errors="strict")
        position += 1
        if position >= len(fields):
            raise ValueError("Public descendant Git diff is malformed.")
        raw_path = fields[position].decode(
            "utf-8",
            errors="surrogateescape",
        )
        position += 1
        if raw_status.startswith(("R", "C")):
            if position < len(fields):
                position += 1
            raise ValueError(
                "Post-execution renames or copies are not permitted."
            )
        if raw_status not in {"A", "M"}:
            raise ValueError(
                "Post-execution deletion/type/submodule/unsafe status is not "
                f"permitted: {raw_status} {raw_path}"
            )
        path = Path(raw_path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in raw_path
            or path.as_posix() != raw_path
            or raw_path in changed
        ):
            raise ValueError(f"Unsafe post-execution changed path: {raw_path}")
        changed[raw_path] = raw_status
    allowed_paths = list(POST_EXECUTION_ALLOWED_CHANGED_PATHS)
    observed_paths = sorted(changed)
    if observed_paths != allowed_paths:
        raise ValueError(
            "Public descendant differs from the exact post-execution "
            "derived-tooling/docs/test path set: "
            f"missing={sorted(set(allowed_paths) - set(observed_paths))} "
            f"extra={sorted(set(observed_paths) - set(allowed_paths))}"
        )
    changed_files: dict[str, dict[str, object]] = {}
    for relative in observed_paths:
        base_payload = _git_blob_at(
            project_root,
            execution_commit,
            relative,
            required=changed[relative] == "M",
        )
        public_payload = _git_blob_at(
            project_root,
            public_commit,
            relative,
            required=True,
        )
        if public_payload is None or (
            changed[relative] == "A" and base_payload is not None
        ):
            raise ValueError(
                f"Post-execution Git status does not match blobs for {relative}."
            )
        changed_files[relative] = {
            "status": changed[relative],
            "execution_blob_sha256": (
                hashlib.sha256(base_payload).hexdigest()
                if base_payload is not None
                else None
            ),
            "public_blob_sha256": hashlib.sha256(
                public_payload
            ).hexdigest(),
        }
    audit_payload: dict[str, object] = {
        "schema_version": POST_EXECUTION_CHANGE_AUDIT_SCHEMA,
        "status": "PASS",
        "protocol_commit": resolved_protocol_commit,
        "execution_commit": execution_commit,
        "execution_git_tree": execution_git_tree,
        "code_commit": public_commit,
        "public_commit": public_commit,
        "public_git_tree": public_git_tree,
        "allowed_changed_paths": allowed_paths,
        "observed_changed_paths": observed_paths,
        "changed_path_set_sha256": _records_sha256(observed_paths),
        "changed_files": changed_files,
        "changed_file_records_sha256": _records_sha256(changed_files),
        "evaluation_affecting_path_changed": False,
    }
    audit_payload["audit_payload_sha256"] = _records_sha256(audit_payload)
    derived_tool_sha256 = {
        relative: hashlib.sha256(
            _git_blob_at(
                project_root,
                public_commit,
                relative,
                required=True,
            )
            or b""
        ).hexdigest()
        for relative in DERIVED_TOOL_PATHS
    }
    return {
        "code_commit": public_commit,
        "public_commit": public_commit,
        "public_git_tree": public_git_tree,
        "protocol_commit": resolved_protocol_commit,
        "execution_commit": execution_commit,
        "execution_git_tree": execution_git_tree,
        "execution_input_audit": execution_input_audit,
        "post_execution_change_audit": audit_payload,
        "derived_tool_sha256": derived_tool_sha256,
    }


def _validate_confirmatory_export_against_run(
    project_root: Path,
    evidence_root: Path,
    confirmatory_root: Path,
) -> None:
    """Recompute the export payload and every declared run-source binding."""

    manifest = _read_json(
        evidence_root / "confirmatory_evidence_manifest.json"
    )
    exported = manifest.get("exported_files")
    if not isinstance(exported, dict) or not exported:
        raise ValueError("Confirmatory export lacks file hashes and sizes.")
    actual_names = {
        path.name
        for path in evidence_root.iterdir()
        if path.is_file()
        and path.name != "confirmatory_evidence_manifest.json"
    }
    if actual_names != set(exported):
        raise ValueError("Confirmatory exported-file inventory is stale.")
    for name, record in exported.items():
        if not isinstance(record, dict):
            raise ValueError(f"Invalid confirmatory export record: {name}")
        path = evidence_root / name
        if (
            _sha256(path) != record.get("sha256")
            or path.stat().st_size != int(record.get("size_bytes", -1))
        ):
            raise ValueError(f"Confirmatory exported file is stale: {name}")

    scenario = confirmatory_root / CONFIRMATORY_SCENARIO
    model = scenario / "model"
    source_paths = {
        "execution_identity.json": confirmatory_root / "execution_identity.json",
        "confirmatory_preaccess_attestation.json": confirmatory_root
        / "confirmatory_preaccess_attestation.json",
        "scenario_manifest.json": scenario / "scenario_manifest.json",
        "scenario_completion.json": scenario / "scenario_completion.json",
        "generation_manifest.json": scenario / "generate" / "manifest.json",
        "frozen_policy.json": model / "frozen_policy.json",
        "final_test_access.json": model / "final_test_access.json",
        "durable_final_test_access.json": scenario
        / "checkpoints"
        / "final_test_access.json",
        "experiment_manifest.json": model / "experiment_manifest.json",
        "metrics_summary.csv": model / "metrics_summary.csv",
        "bootstrap_confidence_intervals.csv": model
        / "bootstrap_confidence_intervals.csv",
        "top_k_metrics.csv": model / "top_k_metrics.csv",
        "threshold_metrics.csv": model / "threshold_metrics.csv",
        "model_comparison.csv": model / "model_comparison.csv",
        "fold_metrics.csv": model / "fold_metrics.csv",
        "inner_cv_trials.csv": model / "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv": model
        / "final_model_inner_cv_trials.csv",
        "calibration_curve.csv": model / "calibration_curve.csv",
        "ablation_metrics.csv": model / "ablation_metrics.csv",
        "ablation_delta_vs_baseline.csv": model
        / "ablation_delta_vs_baseline.csv",
        "resolved_ml_config.json": model / "resolved_ml_config.json",
        "frozen_feature_list.json": model / "frozen_feature_list.json",
        "final_test_partition_evidence.json": model
        / "final_test_partition_evidence.json",
        "final_feature_contract_audit.json": model
        / "final_feature_contract_audit.json",
        "model_categorical_value_provenance.csv": model
        / "model_categorical_value_provenance.csv",
        "clean_vs_injected_categorical_vocabulary.csv": model
        / "clean_vs_injected_categorical_vocabulary.csv",
        "fraud_created_model_value_audit.csv": model
        / "fraud_created_model_value_audit.csv",
        "episode_semantics_remediation_audit.csv": model
        / "episode_semantics_remediation_audit.csv",
        "episode_semantics_remediation_summary.json": model
        / "episode_semantics_remediation_summary.json",
        "fitted_transformed_feature_audit.csv": model
        / "fitted_transformed_feature_audit.csv",
        "fitted_transformed_feature_contract.json": model
        / "fitted_transformed_feature_contract.json",
    }
    current = {
        name: _sha256(path)
        for name, path in sorted(source_paths.items())
        if path.is_file()
    }
    if current != manifest.get("source_artifact_sha256"):
        raise ValueError(
            "Confirmatory export source hashes do not match the run."
        )

    regeneration_workspace = Path(
        tempfile.mkdtemp(prefix="confirmatory-export-regeneration-")
    )
    try:
        regenerated = regeneration_workspace / "evidence"
        export_confirmatory_evidence(
            project_root,
            confirmatory_root,
            regenerated,
        )
        supplied_tree = {
            path.relative_to(evidence_root).as_posix(): _sha256(path)
            for path in sorted(evidence_root.rglob("*"))
            if path.is_file()
        }
        regenerated_tree = {
            path.relative_to(regenerated).as_posix(): _sha256(path)
            for path in sorted(regenerated.rglob("*"))
            if path.is_file()
        }
        if supplied_tree != regenerated_tree:
            raise ValueError(
                "Confirmatory public evidence is not the deterministic "
                "projection of the bound private run."
            )
    finally:
        shutil.rmtree(regeneration_workspace, ignore_errors=True)


def _validate_public_primary_reconciliation(scenario: Path) -> None:
    """Validate the aggregate-only fraud accounting exported for review."""

    root = scenario / "generate" / "fraud_injected"
    frames = {
        name: pd.read_csv(root / name)
        for name in PUBLIC_PRIMARY_RECONCILIATION_FILES
        if name.endswith(".csv")
    }
    required_columns = {
        "fraud_injection_plan.csv": {
            "fraud_mechanism",
            "requested_count",
            "eligible_count",
            "planned_count",
            "skipped_count",
            "attempted_mutation_count",
            "successful_mutation_event_count",
            "failed_mutation_count",
            "inserted_claim_count",
            "actual_unique_claim_count",
            "actual_unique_patient_count",
            "actual_unique_provider_count",
            "actual_label_count",
            "independently_recomputed_delta_yen",
            "reconciliation_status",
        },
        "fraud_mechanism_reconciliation.csv": {
            "fraud_mechanism",
            "configured_subtypes",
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
            "independently_recomputed_delta_yen",
            "reconciliation_status",
        },
        "fraud_subtype_reconciliation.csv": {
            "fraud_mechanism",
            "fraud_subtype",
            "requested_count",
            "eligible_count",
            "eligible_count_scope",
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
            "independently_recomputed_delta_yen",
            "reconciliation_status",
        },
    }
    prohibited_columns = {
        "claim_id",
        "patient_id",
        "provider_id",
        "episode_id",
        "score",
        "prediction",
        "fold_assignment",
    }
    expected_rows = {
        "fraud_injection_plan.csv": 9,
        "fraud_mechanism_reconciliation.csv": 9,
        "fraud_subtype_reconciliation.csv": 15,
    }
    for name, frame in frames.items():
        missing = required_columns[name] - set(frame.columns)
        if missing:
            raise ValueError(
                f"{name} lacks required reconciliation columns: "
                f"{sorted(missing)}."
            )
        if prohibited_columns & set(frame.columns):
            raise ValueError(
                f"{name} contains row-level or model-output columns."
            )
        if len(frame) != expected_rows[name]:
            raise ValueError(
                f"{name} has {len(frame)} rows; expected "
                f"{expected_rows[name]}."
            )
        if not frame["reconciliation_status"].eq("PASS").all():
            raise ValueError(f"{name} contains a non-PASS reconciliation.")

    mechanism = frames["fraud_mechanism_reconciliation.csv"]
    subtype = frames["fraud_subtype_reconciliation.csv"]
    if (
        mechanism["fraud_mechanism"].nunique() != len(mechanism)
        or subtype[["fraud_mechanism", "fraud_subtype"]]
        .duplicated()
        .any()
    ):
        raise ValueError(
            "Public fraud reconciliation has duplicate mechanism/subtype rows."
        )

    prevalence = _read_json(
        root / "fraud_prevalence_reconciliation.json"
    )
    required_prevalence_keys = {
        "requested_mutation_event_count",
        "requested_mutation_event_denominator",
        "requested_mutation_event_rate",
        "planned_mutation_event_count",
        "successful_mutation_event_count",
        "unique_affected_clean_claim_count",
        "inserted_claim_count",
        "clean_claim_count",
        "final_claim_count",
        "final_unique_labeled_claim_count",
        "final_unique_labeled_claim_prevalence",
        "label_row_count",
        "label_row_rate",
        "affected_provider_count",
        "final_provider_count",
        "by_mechanism",
    }
    missing = required_prevalence_keys - set(prevalence)
    if missing:
        raise ValueError(
            "fraud_prevalence_reconciliation.json lacks required fields: "
            f"{sorted(missing)}."
        )
    by_mechanism = prevalence.get("by_mechanism")
    if not isinstance(by_mechanism, list) or len(by_mechanism) != 9:
        raise ValueError(
            "Public prevalence reconciliation must contain nine mechanisms."
        )


def _validate_corrected_historical_scenarios(
    root: Path,
    *,
    expected_input_fingerprint: str,
) -> None:
    """Require ten complete leakage-safe historical diagnostic rebuilds."""

    scenario_dirs = [root / scenario_id for scenario_id in HISTORICAL_SCENARIOS]
    primary_manifest = _read_json(
        root / "aggregate_primary" / "multi_seed_manifest.json"
    )
    validate_aggregate_source_hashes(
        primary_manifest,
        scenario_dirs[:5],
        expected_input_fingerprint=expected_input_fingerprint,
    )
    validate_aggregate_artifacts(
        primary_manifest,
        root / "aggregate_primary",
    )
    corrected_manifest = _read_json(
        root
        / "aggregate_corrected_historical"
        / "ten_scenario_corrected_manifest.json"
    )
    validate_aggregate_source_hashes(
        corrected_manifest,
        scenario_dirs,
        expected_input_fingerprint=expected_input_fingerprint,
    )
    validate_aggregate_artifacts(
        corrected_manifest,
        root / "aggregate_corrected_historical",
    )
    _validate_public_primary_reconciliation(root / "primary_seed_202604")
    if (
        corrected_manifest.get("status") != "COMPLETE"
        or corrected_manifest.get("scenario_ids")
        != list(HISTORICAL_SCENARIOS)
        or corrected_manifest.get("confirmatory_scenario_included") is not False
    ):
        raise ValueError("Corrected ten-scenario aggregate contract is invalid.")

    for scenario_id in HISTORICAL_SCENARIOS:
        scenario = root / scenario_id
        completion = _read_json(scenario / "scenario_completion.json")
        readiness = _read_json(
            scenario / "readiness" / "readiness_report.json"
        )
        model = scenario / "model"
        feature_contract_path = model / "final_feature_contract_audit.json"
        transformed_contract_path = (
            model / "fitted_transformed_feature_contract.json"
        )
        transformed_audit_path = model / "fitted_transformed_feature_audit.csv"
        feature_contract = _read_json(feature_contract_path)
        transformed_contract = _read_json(transformed_contract_path)
        remediation_audit_path = (
            model / "episode_semantics_remediation_audit.csv"
        )
        remediation_summary_path = (
            model / "episode_semantics_remediation_summary.json"
        )
        remediation_summary = _read_json(remediation_summary_path)
        freeze = _read_json(model / "frozen_policy.json")
        experiment = _read_json(model / "experiment_manifest.json")
        access = _read_json(model / "final_test_access.json")
        if (
            completion.get("status") != "COMPLETE"
            or readiness.get("readiness_status") != "PASS"
            or feature_contract.get("status") != "PASS"
            or feature_contract.get(
                "feature_retention_decision_uses_final_period_labels"
            )
            is not False
            or feature_contract.get(
                "evaluation_target_column_read_for_contract_decision"
            )
            is not False
            or remediation_summary.get("status") != "PASS"
            or remediation_summary.get(
                "target_or_evaluation_labels_used"
            )
            is not False
            or remediation_summary.get(
                "row_level_identifiers_in_public_summary"
            )
            is not False
            or transformed_contract.get("status") != "PASS"
            or int(
                transformed_contract.get(
                    "blocked_transformed_feature_count", -1
                )
            )
            != 0
            or access.get("status") != "FINAL_TEST_EVALUATED_ONCE"
            or access.get("access_count") != 1
            or access.get("access_limit") != 1
        ):
            raise ValueError(
                f"Historical corrected scenario is incomplete or unsafe: {scenario_id}"
            )
        expected_hashes = {
            "final_feature_contract_sha256": feature_contract_path,
            "episode_semantics_remediation_audit_sha256": (
                remediation_audit_path
            ),
            "episode_semantics_remediation_summary_sha256": (
                remediation_summary_path
            ),
            "fitted_transformed_feature_audit_sha256": transformed_audit_path,
            "fitted_transformed_feature_contract_sha256": (
                transformed_contract_path
            ),
        }
        for key, path in expected_hashes.items():
            digest = _sha256(path)
            if (
                freeze.get(key) != digest
                or experiment.get(key) != digest
                or access.get(key) != digest
            ):
                raise ValueError(
                    f"Historical corrected scenario has a stale {key}: {scenario_id}"
                )
        transformed = pd.read_csv(transformed_audit_path)
        if (
            transformed.empty
            or not transformed[
                "field_or_value_leakage_scan_status"
            ]
            .astype(str)
            .eq("PASS")
            .all()
        ):
            raise ValueError(
                "Historical fitted transformed-feature audit is empty or "
                f"blocked: {scenario_id}"
            )
        forbidden = (
            "phantom_short_episode",
            "adjacent_month_duplicate_episode",
        )
        for evidence_name in [
            "model_feature_importance.csv",
            "permutation_importance.csv",
        ]:
            evidence = pd.read_csv(model / evidence_name)
            if evidence.empty or "feature" not in evidence.columns:
                raise ValueError(
                    "Historical feature evidence is empty: "
                    f"{scenario_id}/{evidence_name}"
                )
            labels = evidence["feature"].astype(str)
            if any(
                labels.str.contains(value, regex=False).any()
                for value in forbidden
            ):
                raise ValueError(
                    "Historical feature evidence retains a forbidden value: "
                    f"{scenario_id}/{evidence_name}"
                )


def _json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hash(root: Path) -> str:
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            records.append((path.relative_to(root).as_posix(), _sha256(path)))
    return hashlib.sha256(_json_bytes(records)).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--historical-output-root", required=True)
    parser.add_argument("--confirmatory-output-root", required=True)
    parser.add_argument("--confirmatory-evidence-dir", required=True)
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--release-zip", required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument(
        "--release-url",
        help=(
            "Canonical GitHub release URL. Defaults to the configured "
            "repository release URL for --release-id."
        ),
    )
    parser.add_argument(
        "--protocol-commit",
        help=(
            "Full commit containing the pre-execution protocol. Defaults to "
            "the sealed execution commit."
        ),
    )
    parser.add_argument(
        "--superseded-release-tag",
        default=SUPERSEDED_V12_RELEASE_TAG,
    )
    parser.add_argument(
        "--superseded-release-url",
        default=SUPERSEDED_V12_RELEASE_URL,
    )
    args = parser.parse_args(argv)
    result = build_submission_release(
        args.project_root,
        args.historical_output_root,
        args.confirmatory_output_root,
        args.confirmatory_evidence_dir,
        args.release_dir,
        args.release_zip,
        release_id=args.release_id,
        release_url=args.release_url,
        protocol_commit=args.protocol_commit,
        superseded_release_tag=args.superseded_release_tag,
        superseded_release_url=args.superseded_release_url,
    )
    print(
        f"release_id={result['release_id']} "
        f"zip_sha256={result['release_zip_sha256']} "
        f"receipt={result['receipt_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
