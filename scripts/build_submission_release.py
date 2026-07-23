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
    CORRECTED_HISTORICAL_SCENARIO_IDS,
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
CONFIRMATORY_SCENARIO = "confirmatory_seed_202610"
RELEASE_ID_PATTERN = re.compile(
    r"jdsa-404d6841-v13-confirmatory-202610-[0-9]{8}"
)
RELEASE_INVENTORY_SCHEMA = "v13-public-release-inventory-v2"
RELEASE_PAYLOAD_GRAPH_SCHEMA = "v13-release-payload-graph-v1"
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
            "jdsa-404d6841-v13-confirmatory-202610-YYYYMMDD"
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
    _validate_release_code_identity(
        project_root,
        historical_identity,
        confirmatory_identity,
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
                    "schema_version": "jdsa-dual-provenance-release-v2",
                    "release_id": release_id,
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
            "historical_code_commit": historical_identity["git_commit"],
            "confirmatory_code_commit": confirmatory_identity["git_commit"],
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
        != "ten-scenario-corrected-aggregate-v1"
        or historical_manifest.get("status") != "COMPLETE"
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
        "code_commit": confirmatory_identity["git_commit"],
        "git_tree": confirmatory_identity["git_tree"],
        "confirmatory": {
            "path": (
                "confirmatory/evidence/"
                "confirmatory_evidence_manifest.json"
            ),
            "private_source_sha256": _sha256(
                confirmatory_manifest_path
            ),
            "seed": 202610,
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
- Confirmatory combined run ID: `{confirmatory_run_ids["combined_run_id"]}`
- Corrected historical aggregate run ID: `{historical_run_id}`

## Evidence roles

- Corrected historical diagnostics: ten scenarios rebuilt under the v13 leakage-safe feature contract at commit `{historical_identity["git_commit"]}`. Their deterministic final partitions had prior diagnostic-campaign access and are not described as never-seen holdouts.
- Precommitted confirmation: `{CONFIRMATORY_SCENARIO}` at commit `{confirmatory_identity["git_commit"]}`, generated only after the protocol commit and evaluated once after model, calibrator, and threshold freeze according to the included process attestation and access ledger.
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


def _validate_release_code_identity(
    project_root: Path,
    historical_identity: dict[str, object],
    confirmatory_identity: dict[str, object],
) -> None:
    """Require packaged code to be the exact shared execution commit."""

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
    for raw_relative, raw_digest in declared.items():
        relative = Path(str(raw_relative))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe execution-identity path: {raw_relative}")
        path = project_root / relative
        if not path.is_file() or _sha256(path) != str(raw_digest):
            raise ValueError(
                f"Packaged project differs from execution input: {raw_relative}"
            )
    for revision, expected in [
        ("HEAD", confirmatory_identity.get("git_commit")),
        ("HEAD^{tree}", confirmatory_identity.get("git_tree")),
    ]:
        result = subprocess.run(
            ["git", "rev-parse", revision],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or result.stdout.strip() != expected:
            raise ValueError(
                f"Packaged project revision differs from execution {revision}."
            )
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
            "Packaged repository differs from its committed execution state: "
            f"{status.stdout.strip() or status.stderr.strip()}"
        )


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
        "inner_cv_trials.csv": model / "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv": model
        / "final_model_inner_cv_trials.csv",
        "calibration_curve.csv": model / "calibration_curve.csv",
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
