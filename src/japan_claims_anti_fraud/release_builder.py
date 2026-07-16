"""Deterministic, public-safe revision release assembly."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4
import zipfile


FORBIDDEN_NAMES = {
    ".DS_Store",
    "__MACOSX",
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".env",
    "__pycache__",
    "outputs",
    "data",
    "raw",
    "raw_data",
}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".prof", ".pstats"}
FORBIDDEN_DATASET_NAMES = {
    "patients.csv",
    "providers.csv",
    "provider_specialties.csv",
    "episodes.csv",
    "claims.csv",
    "claim_diagnoses.csv",
    "claim_procedures.csv",
    "claim_drugs.csv",
    "claim_dpc.csv",
    "feature_mart_claim_level.csv",
    "feature_mart_provider_level.csv",
    "feature_mart_patient_level.csv",
    "calibrated_scores.csv",
    "calibration_fit_scores.csv",
    "outer_fold_predictions.csv",
    "simple_rule_predictions.csv",
    "selected_claim_explanations.csv",
    "provider_risk_explanations.csv",
    "fold_assignment.csv",
}
DEFAULT_REPRODUCIBLE_TIMESTAMP = "1980-01-01T00:00:00+00:00"
REQUIRED_V12_SCENARIO_IDS = (
    "primary_seed_202604",
    "primary_seed_202605",
    "primary_seed_202606",
    "primary_seed_202607",
    "primary_seed_202608",
    "rate_01_seed_202604",
    "rate_05_seed_202604",
    "composition_longitudinal_challenge_seed_202604",
    "legacy_compatible_seed_202604",
    "marginal_comparator_seed_202604",
)
REQUIRED_MANUSCRIPT_ARTIFACT_KINDS = {
    "v12_config",
    "scenario_manifest",
    "dependency_versions",
    "code_commit",
    "clean_inventory",
    "injected_inventory",
    "table_hashes",
    "reference_hashes",
    "fraud_reconciliation",
    "clean_validation",
    "injected_validation",
    "fidelity_report",
    "privacy_linkage",
    "feature_lineage",
    "split_freeze_manifest",
    "nested_cv_output",
    "final_test_output",
    "per_mechanism_result",
    "sensitivity_result",
    "comparator_result",
    "multi_seed_summary",
    "figure_source_data",
    "generated_table",
    "artifact_provenance",
    "runtime_storage_report",
    "dataset_card",
    "known_limitations",
    "release_readme",
    "clean_manuscript_pdf",
    "marked_manuscript_pdf",
    "reviewer_response_pdf",
}
SCENARIO_COVERAGE_ARTIFACT_KINDS = {
    "scenario_manifest",
    "table_hashes",
    "reference_hashes",
    "clean_inventory",
    "injected_inventory",
    "fraud_reconciliation",
    "clean_validation",
    "injected_validation",
    "fidelity_report",
    "privacy_linkage",
    "feature_lineage",
    "split_freeze_manifest",
    "nested_cv_output",
    "final_test_output",
    "per_mechanism_result",
    "runtime_storage_report",
    "dataset_card",
}
ARTIFACT_KIND_SUFFIXES = {
    "v12_config": {".yaml", ".yml"},
    "scenario_manifest": {".json"},
    "dependency_versions": {".txt", ".json", ".lock", ".toml"},
    "code_commit": {".txt", ".json", ".md"},
    "clean_inventory": {".json", ".csv"},
    "injected_inventory": {".json", ".csv"},
    "table_hashes": {".json", ".csv"},
    "reference_hashes": {".json", ".csv"},
    "fraud_reconciliation": {".json", ".csv"},
    "clean_validation": {".json", ".csv", ".md"},
    "injected_validation": {".json", ".csv", ".md"},
    "fidelity_report": {".csv", ".json", ".md"},
    "privacy_linkage": {".csv", ".json", ".md"},
    "feature_lineage": {".csv", ".json", ".md"},
    "split_freeze_manifest": {".json"},
    "nested_cv_output": {".csv", ".json"},
    "final_test_output": {".csv", ".json"},
    "per_mechanism_result": {".csv", ".json"},
    "sensitivity_result": {".csv", ".json", ".md"},
    "comparator_result": {".csv", ".json", ".md"},
    "multi_seed_summary": {".csv", ".json", ".md"},
    "figure_source_data": {".csv", ".json"},
    "generated_table": {".csv", ".tex", ".json"},
    "artifact_provenance": {".json"},
    "runtime_storage_report": {".csv", ".json", ".md"},
    "dataset_card": {".json", ".md"},
    "known_limitations": {".md", ".txt", ".json"},
    "release_readme": {".md", ".txt"},
    "clean_manuscript_pdf": {".pdf"},
    "marked_manuscript_pdf": {".pdf"},
    "reviewer_response_pdf": {".pdf"},
}
REQUIRED_SCENARIO_ARTIFACT_PATHS = {
    "scenario_manifest": {"scenario_manifest.json"},
    "table_hashes": {"generate/file_hashes_data.json"},
    "reference_hashes": {"generate/manifest.json"},
    "clean_inventory": {"generate/clean_row_inventory.json"},
    "injected_inventory": {"generate/injected_row_inventory.json"},
    "fraud_reconciliation": {
        "generate/fraud_injected/fraud_prevalence_reconciliation.json",
        "generate/fraud_injected/fraud_mechanism_reconciliation.csv",
        "generate/fraud_injected/fraud_subtype_reconciliation.csv",
    },
    "clean_validation": {
        "generate/validation_clean/dataset_manifest.json",
        "generate/validation_clean/validation_report_v2.json",
        "generate/validation_clean/validation_report_v2.csv",
    },
    "injected_validation": {
        "generate/validation_injected/dataset_manifest.json",
        "generate/validation_injected/validation_report_v2.json",
        "generate/validation_injected/validation_report_v2.csv",
    },
    "fidelity_report": {
        "generate/validation_clean/reference_fidelity_report.csv",
        "generate/validation_injected/reference_fidelity_report.csv",
    },
    "privacy_linkage": {
        "generate/validation_clean/privacy_report.csv",
        "generate/validation_injected/privacy_report.csv",
        "generate/provider_linkage_diagnostics.csv",
        "generate/provider_linkage_manifest.json",
    },
    "feature_lineage": {"features/feature_lineage.csv"},
    "split_freeze_manifest": {
        "model/split_manifest.json",
        "model/frozen_policy.json",
        "model/resolved_ml_config.json",
    },
    "nested_cv_output": {
        "model/nested_cv_summary.csv",
        "model/fold_metrics.csv",
        "model/inner_cv_trials.csv",
    },
    "final_test_output": {
        "model/metrics_summary.csv",
        "model/top_k_metrics.csv",
        "model/final_test_partition_evidence.json",
        "model/final_test_access.json",
        "checkpoints/final_test_access.json",
    },
    "per_mechanism_result": {"model/per_mechanism_metrics.csv"},
    "runtime_storage_report": {
        "scenario_completion.json",
        "generate/performance_report.json",
        "checkpoints/generate.json",
        "checkpoints/features.json",
        "checkpoints/model.json",
        "checkpoints/report.json",
        "checkpoints/readiness.json",
    },
    "dataset_card": {
        "readiness/dataset_card.json",
        "readiness/dataset_card.md",
    },
}
REQUIRED_V12_CONFIG_NAMES = {
    "manuscript_generation_v12.yaml",
    "manuscript_fraud_v12.yaml",
    "ml_manuscript_v12.yaml",
    "validation_config_v12.yaml",
    "revision_fraud_rate_01.yaml",
    "revision_fraud_rate_05.yaml",
    "revision_fraud_challenge.yaml",
    "revision_fraud_legacy_compatible.yaml",
}
REQUIRED_DEPENDENCY_FILES = {"pyproject.toml", "requirements.txt", "requirements-dev.txt"}
MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA = "manuscript-artifact-provenance-v1"
DERIVED_MANUSCRIPT_ARTIFACT_FILES = {
    "sensitivity_result": "sensitivity_results.csv",
    "comparator_result": "comparator_results.csv",
    "figure_source_data": "figure_source_data.json",
    "generated_table": "generated_table.tex",
}
MANUSCRIPT_ARTIFACT_PROVENANCE_FILE = "artifact_provenance.json"
REQUIRED_SENSITIVITY_SCENARIO_IDS = (
    "primary_seed_202604",
    "rate_01_seed_202604",
    "rate_05_seed_202604",
    "composition_longitudinal_challenge_seed_202604",
)
REQUIRED_COMPARATOR_SCENARIO_IDS = (
    "primary_seed_202604",
    "marginal_comparator_seed_202604",
)


@dataclass(frozen=True)
class ReleaseItem:
    source: Path
    archive_path: str


def build_revision_release(
    release_dir: str | Path,
    release_zip: str | Path,
    items: list[ReleaseItem],
    *,
    release_id: str,
    metadata: dict[str, object] | None = None,
    created_at: str = DEFAULT_REPRODUCIBLE_TIMESTAMP,
) -> dict[str, object]:
    """Copy an explicit allowlist and write a byte-reproducible ZIP archive.

    ``created_at`` is caller-controlled so rebuilding identical content does
    not silently change the archive.  The default is the ZIP epoch, not a
    claim about wall-clock build time.
    """

    release_dir = Path(release_dir)
    release_zip = Path(release_zip)
    receipt_path = release_zip.with_name(f"{release_zip.name}.receipt.json")
    if release_dir.exists() or release_zip.exists() or receipt_path.exists():
        raise FileExistsError("Refusing to overwrite an existing release directory, archive, or receipt.")
    if not release_id:
        raise ValueError("release_id must not be empty")
    release_dir.parent.mkdir(parents=True, exist_ok=True)
    release_zip.parent.mkdir(parents=True, exist_ok=True)
    staging = release_dir.parent / f".{release_dir.name}.inprogress-{uuid4().hex[:8]}"
    staging.mkdir(parents=False, exist_ok=False)
    try:
        seen_destinations: set[str] = set()
        for item in sorted(items, key=lambda entry: entry.archive_path):
            source = Path(item.source)
            destination_root = _safe_destination(staging, item.archive_path)
            if item.archive_path in seen_destinations:
                raise ValueError(f"Duplicate release destination: {item.archive_path}")
            seen_destinations.add(item.archive_path)
            if source.is_dir():
                for path in sorted(source.rglob("*")):
                    relative = path.relative_to(source)
                    if not path.is_file() or _is_forbidden(relative):
                        continue
                    destination = destination_root / relative
                    relative_destination = destination.relative_to(staging).as_posix()
                    if relative_destination in seen_destinations:
                        raise ValueError(f"Duplicate release destination: {relative_destination}")
                    seen_destinations.add(relative_destination)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, destination)
            elif source.is_file():
                if _is_forbidden(Path(source.name)):
                    raise ValueError(f"Explicit release item is forbidden: {source}")
                destination_root.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination_root)
            else:
                raise FileNotFoundError(str(source))
        _assert_public_hygiene(staging)
        file_inventory = _tree_inventory(staging)
        manifest = {
            "schema_version": "revision-release-v2",
            "release_id": release_id,
            "created_at": str(created_at),
            "created_at_semantics": "caller-controlled reproducibility field; not independently measured wall-clock time",
            "allowlist_item_count": len(items),
            "released_payload_file_count": len(file_inventory),
            "released_payload_size_bytes": sum(
                int(record["size_bytes"]) for record in file_inventory.values()
            ),
            "files": file_inventory,
            "metadata": metadata or {},
            "confidential_claim_data_included": False,
            "confidential_data_check": "explicit allowlist plus path/name hygiene; file contents are not automatically classified",
            "hygiene_status": "PASS",
        }
        (staging / "release_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(staging, release_dir)
        _write_deterministic_zip(release_dir, release_zip)
        validation = validate_release_archive(release_zip)
        _assert_archive_matches_directory(release_dir, release_zip)
        receipt = {
            "schema_version": "revision-release-receipt-v1",
            "release_id": release_id,
            "release_manifest_sha256": _sha256(release_dir / "release_manifest.json"),
            "release_zip_name": release_zip.name,
            "release_zip_size_bytes": release_zip.stat().st_size,
            "release_zip_sha256": _sha256(release_zip),
            "archive_validation": validation,
        }
        receipt_path.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return {
            **manifest,
            "release_zip_name": receipt["release_zip_name"],
            "release_zip_size_bytes": receipt["release_zip_size_bytes"],
            "release_zip_sha256": receipt["release_zip_sha256"],
            "archive_validation": validation,
            "release_directory_size_bytes": _directory_size(release_dir),
            "receipt_path": str(receipt_path),
            "receipt": receipt,
        }
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        if release_dir.exists():
            shutil.rmtree(release_dir, ignore_errors=True)
        release_zip.unlink(missing_ok=True)
        receipt_path.unlink(missing_ok=True)
        raise


def build_manuscript_revision_release(
    project_root: str | Path,
    output_root: str | Path,
    artifact_registry: str | Path,
    release_dir: str | Path,
    release_zip: str | Path,
    *,
    revision_id: str,
) -> dict[str, object]:
    """Build the v12 manuscript release only after all evidence is hash-bound.

    The registry is deliberately explicit.  Each artifact record must contain
    ``source``, ``archive_path``, ``artifact_kind``, ``sha256``, and
    ``size_bytes``.  This prevents a convenience glob from silently admitting
    raw row-level tables or evidence from a different run.
    """

    from japan_claims_anti_fraud.experiments.aggregate_revision import (
        validate_aggregate_artifacts,
        validate_aggregate_source_hashes,
    )

    project_root = Path(project_root).resolve()
    output_root = Path(output_root).resolve()
    registry_path = Path(artifact_registry).resolve()
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("schema_version") != "manuscript-release-registry-v1":
        raise ValueError("Artifact registry schema must be manuscript-release-registry-v1")
    if str(registry.get("revision_id", "")) != str(revision_id):
        raise ValueError("Artifact registry revision_id does not match the requested release")

    required_ids = list(REQUIRED_V12_SCENARIO_IDS)
    if list(registry.get("required_scenario_ids", [])) != required_ids:
        raise ValueError("Artifact registry does not list the exact ordered v12 scenario set")
    completion = _read_json(output_root / "orchestration_completion.json")
    if completion.get("status") != "COMPLETE_ALL_REQUIRED_SCENARIOS":
        raise ValueError("All ten required v12 scenarios must be complete before release assembly")
    if completion.get("missing_or_incomplete_required_scenarios") not in ([], None):
        raise ValueError("Orchestration completion still lists missing required scenarios")

    execution_identity = _read_json(output_root / "execution_identity.json")
    execution_fingerprint = str(execution_identity.get("fingerprint_sha256", ""))
    code_commit = str(execution_identity.get("git_commit", ""))
    if not execution_fingerprint or execution_fingerprint != str(
        registry.get("execution_fingerprint_sha256", "")
    ):
        raise ValueError("Artifact registry execution fingerprint does not match the run root")
    if not code_commit or code_commit in {"UNAVAILABLE", "UNKNOWN"} or code_commit != str(
        registry.get("code_commit", "")
    ):
        raise ValueError("Artifact registry code commit does not match the run root")

    declared_run_ids = registry.get("run_ids", {})
    if not isinstance(declared_run_ids, dict) or set(declared_run_ids) != set(required_ids):
        raise ValueError("Artifact registry must bind generation and model run IDs for every scenario")
    for scenario_id in required_ids:
        scenario_dir = output_root / scenario_id
        _validate_release_scenario(scenario_dir)
        generation_manifest = _read_json(scenario_dir / "generate" / "manifest.json")
        model_manifest = _read_json(scenario_dir / "model" / "experiment_manifest.json")
        expected = {
            "generation_run_id": str(generation_manifest.get("run_id", "")),
            "model_experiment_id": str(model_manifest.get("experiment_id", "")),
        }
        if declared_run_ids.get(scenario_id) != expected or not all(expected.values()):
            raise ValueError(f"Artifact registry run IDs do not match {scenario_id}")
    _validate_comparator_source_binding(output_root)

    primary_dirs = [output_root / scenario_id for scenario_id in required_ids[:5]]
    aggregate_manifest = _read_json(output_root / "aggregate_primary" / "multi_seed_manifest.json")
    if aggregate_manifest.get("status") != "COMPLETE":
        raise ValueError("Primary multi-seed aggregate must be COMPLETE")
    validate_aggregate_source_hashes(aggregate_manifest, primary_dirs)
    validate_aggregate_artifacts(aggregate_manifest, output_root / "aggregate_primary")
    _validate_manuscript_artifact_provenance(
        output_root,
        execution_fingerprint=execution_fingerprint,
        code_commit=code_commit,
        run_ids=declared_run_ids,
        aggregate_manifest=aggregate_manifest,
    )

    raw_artifacts = registry.get("artifacts", [])
    if not isinstance(raw_artifacts, list) or not raw_artifacts:
        raise ValueError("Artifact registry has no release artifacts")
    kinds = {str(record.get("artifact_kind", "")) for record in raw_artifacts if isinstance(record, dict)}
    missing_kinds = sorted(REQUIRED_MANUSCRIPT_ARTIFACT_KINDS - kinds)
    unknown_kinds = sorted(kinds - REQUIRED_MANUSCRIPT_ARTIFACT_KINDS)
    if missing_kinds:
        raise ValueError(f"Artifact registry lacks required evidence kinds: {missing_kinds}")
    if unknown_kinds:
        raise ValueError(f"Artifact registry contains unknown evidence kinds: {unknown_kinds}")

    items: list[ReleaseItem] = []
    seen_sources: set[Path] = set()
    seen_archive_paths: set[str] = set()
    scenario_coverage: dict[str, set[str]] = {
        kind: set() for kind in SCENARIO_COVERAGE_ARTIFACT_KINDS
    }
    scenario_paths: dict[str, dict[str, set[str]]] = {
        scenario_id: {kind: set() for kind in SCENARIO_COVERAGE_ARTIFACT_KINDS}
        for scenario_id in required_ids
    }
    v12_config_names: set[str] = set()
    dependency_names: set[str] = set()
    canonical_manuscript_artifact_kinds: set[str] = set()
    aggregate_result_paths: set[str] = set()
    for record in raw_artifacts:
        if not isinstance(record, dict):
            raise ValueError("Artifact registry entries must be mappings")
        source = Path(str(record.get("source", "")))
        source = source if source.is_absolute() else project_root / source
        source = source.resolve()
        try:
            source.relative_to(project_root)
        except ValueError as exc:
            raise ValueError(f"Release source is outside the project root: {source}") from exc
        if not source.is_file():
            raise FileNotFoundError(str(source))
        if source in seen_sources:
            raise ValueError(
                f"A single source file may not nominally satisfy multiple release evidence kinds: {source}"
            )
        seen_sources.add(source)
        kind = str(record.get("artifact_kind", ""))
        allowed_suffixes = ARTIFACT_KIND_SUFFIXES[kind]
        if source.suffix.lower() not in allowed_suffixes:
            raise ValueError(
                f"Artifact kind {kind} does not permit source suffix {source.suffix}: {source}"
            )
        archive_path = str(record.get("archive_path", ""))
        if archive_path in seen_archive_paths:
            raise ValueError(f"Duplicate artifact-registry archive path: {archive_path}")
        seen_archive_paths.add(archive_path)
        if Path(archive_path).suffix.lower() != source.suffix.lower():
            raise ValueError(f"Release archive path changes the source suffix: {archive_path}")
        if _sha256(source) != str(record.get("sha256", "")):
            raise ValueError(f"Artifact registry checksum mismatch: {source}")
        if source.stat().st_size != int(record.get("size_bytes", -1)):
            raise ValueError(f"Artifact registry size mismatch: {source}")
        if kind in SCENARIO_COVERAGE_ARTIFACT_KINDS:
            scenario_id = str(record.get("scenario_id", ""))
            if scenario_id not in REQUIRED_V12_SCENARIO_IDS:
                raise ValueError(f"Artifact kind {kind} lacks a valid scenario_id: {source}")
            scenario_root = (output_root / scenario_id).resolve()
            try:
                source.relative_to(scenario_root)
            except ValueError as exc:
                raise ValueError(
                    f"Scenario-bound artifact is outside its declared scenario: {source}"
                ) from exc
            scenario_coverage[kind].add(scenario_id)
            scenario_paths[scenario_id][kind].add(source.relative_to(scenario_root).as_posix())
            if kind == "scenario_manifest" and source != scenario_root / "scenario_manifest.json":
                raise ValueError(f"Scenario manifest source is not canonical: {source}")
            if not _scenario_artifact_is_run_bound(kind, source, scenario_root):
                raise ValueError(
                    f"Scenario artifact is not a canonical checkpoint-bound {kind}: {source}"
                )
        if kind in {"clean_manuscript_pdf", "marked_manuscript_pdf", "reviewer_response_pdf"}:
            if not source.read_bytes().startswith(b"%PDF-"):
                raise ValueError(f"Artifact kind {kind} is not a PDF file: {source}")
        if kind == "v12_config" and source.parent.name != "configs":
            raise ValueError(f"v12 configuration is not sourced from configs/: {source}")
        if kind == "v12_config":
            if source != (project_root / "configs" / source.name).resolve():
                raise ValueError(f"v12 configuration is not the canonical project config: {source}")
            v12_config_names.add(source.name)
        if kind == "dependency_versions":
            if source != (project_root / source.name).resolve():
                raise ValueError(f"Dependency artifact is not a canonical project file: {source}")
            dependency_names.add(source.name)
        if kind == "code_commit" and source != (output_root / "execution_identity.json").resolve():
            raise ValueError("code_commit evidence must be the run-root execution_identity.json")
        if kind == "release_readme" and source != (project_root / "README.md").resolve():
            raise ValueError("release_readme must be the canonical project README.md")
        if kind == "known_limitations" and source != (
            project_root / "revision_work" / "known_limitations.md"
        ).resolve():
            raise ValueError("known_limitations must be revision_work/known_limitations.md")
        canonical_filename = DERIVED_MANUSCRIPT_ARTIFACT_FILES.get(kind)
        if kind == "artifact_provenance":
            canonical_filename = MANUSCRIPT_ARTIFACT_PROVENANCE_FILE
        if canonical_filename is not None:
            expected = (output_root / "manuscript_artifacts" / canonical_filename).resolve()
            if source != expected:
                raise ValueError(
                    f"Artifact kind {kind} is not the canonical run-bound manuscript artifact: {source}"
                )
            canonical_manuscript_artifact_kinds.add(kind)
        if kind == "multi_seed_summary":
            aggregate_root = (output_root / "aggregate_primary").resolve()
            try:
                relative = source.relative_to(aggregate_root).as_posix()
            except ValueError as exc:
                raise ValueError(f"Multi-seed summary is outside aggregate_primary: {source}") from exc
            aggregate_result_paths.add(relative)
        items.append(ReleaseItem(source, archive_path))
    incomplete_coverage = {
        kind: sorted(set(required_ids) - scenario_ids)
        for kind, scenario_ids in scenario_coverage.items()
        if scenario_ids != set(required_ids)
    }
    if incomplete_coverage:
        raise ValueError(
            "Artifact registry lacks per-scenario evidence coverage: "
            f"{incomplete_coverage}"
        )
    incomplete_path_sets = {
        f"{scenario_id}:{kind}": sorted(required_paths - scenario_paths[scenario_id][kind])
        for scenario_id in required_ids
        for kind, required_paths in REQUIRED_SCENARIO_ARTIFACT_PATHS.items()
        if not required_paths.issubset(scenario_paths[scenario_id][kind])
    }
    if incomplete_path_sets:
        raise ValueError(
            "Artifact registry omits required canonical run artifacts: "
            f"{incomplete_path_sets}"
        )
    if v12_config_names != REQUIRED_V12_CONFIG_NAMES:
        raise ValueError(
            "Artifact registry does not contain the exact v12 configuration set: "
            f"missing={sorted(REQUIRED_V12_CONFIG_NAMES - v12_config_names)}, "
            f"extras={sorted(v12_config_names - REQUIRED_V12_CONFIG_NAMES)}"
        )
    if dependency_names != REQUIRED_DEPENDENCY_FILES:
        raise ValueError(
            "Artifact registry does not contain the canonical dependency specification set: "
            f"missing={sorted(REQUIRED_DEPENDENCY_FILES - dependency_names)}, "
            f"extras={sorted(dependency_names - REQUIRED_DEPENDENCY_FILES)}"
        )
    required_canonical_kinds = set(DERIVED_MANUSCRIPT_ARTIFACT_FILES) | {
        "artifact_provenance"
    }
    if canonical_manuscript_artifact_kinds != required_canonical_kinds:
        raise ValueError(
            "Artifact registry lacks canonical derived-artifact coverage: "
            f"{sorted(required_canonical_kinds - canonical_manuscript_artifact_kinds)}"
        )
    declared_aggregate_paths = set(str(name) for name in aggregate_manifest.get("artifact_sha256", {}))
    required_aggregate_paths = declared_aggregate_paths | {"multi_seed_manifest.json"}
    if aggregate_result_paths != required_aggregate_paths:
        raise ValueError(
            "Artifact registry lacks the exact checksummed multi-seed aggregate set: "
            f"missing={sorted(required_aggregate_paths - aggregate_result_paths)}, "
            f"extras={sorted(aggregate_result_paths - required_aggregate_paths)}"
        )
    items.append(ReleaseItem(registry_path, "provenance/artifact_registry.json"))

    return build_revision_release(
        release_dir,
        release_zip,
        items,
        release_id=revision_id,
        metadata={
            "revision_id": revision_id,
            "code_commit": code_commit,
            "git_tree": execution_identity.get("git_tree", ""),
            "execution_fingerprint_sha256": execution_fingerprint,
            "required_scenario_ids": required_ids,
            "run_ids": declared_run_ids,
            "aggregate_manifest_sha256": _sha256(
                output_root / "aggregate_primary" / "multi_seed_manifest.json"
            ),
            "artifact_registry_sha256": _sha256(registry_path),
            "all_required_scenarios_complete": True,
            "raw_patient_or_claim_level_tables_included": False,
        },
    )


def validate_release_archive(path: str | Path) -> dict[str, object]:
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        forbidden = [name for name in names if _archive_name_forbidden(name)]
        unsafe = [name for name in names if name.startswith("/") or ".." in Path(name).parts]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if forbidden or unsafe or duplicates:
            raise ValueError(
                f"Release ZIP hygiene failed: forbidden={forbidden}, unsafe={unsafe}, duplicates={duplicates}"
            )
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"Release ZIP CRC validation failed for {corrupt}")
        if "release_manifest.json" not in names:
            raise ValueError("Release ZIP is missing release_manifest.json")
        manifest = json.loads(archive.read("release_manifest.json").decode("utf-8"))
        if manifest.get("schema_version") != "revision-release-v2":
            raise ValueError("Release ZIP has an unsupported content-manifest schema")
        declared = manifest.get("files", {})
        if not isinstance(declared, dict):
            raise ValueError("Release content manifest files field must be a mapping")
        expected_names = set(str(name) for name in declared) | {"release_manifest.json"}
        actual_names = set(names)
        if actual_names != expected_names:
            raise ValueError(
                "Release ZIP entries differ from the embedded content manifest: "
                f"missing={sorted(expected_names - actual_names)}, extras={sorted(actual_names - expected_names)}"
            )
        for name, raw_record in declared.items():
            if not isinstance(raw_record, dict):
                raise ValueError(f"Release manifest record for {name} is not a mapping")
            payload = archive.read(str(name))
            observed_hash = hashlib.sha256(payload).hexdigest()
            observed_size = len(payload)
            if observed_hash != str(raw_record.get("sha256", "")) or observed_size != int(
                raw_record.get("size_bytes", -1)
            ):
                raise ValueError(f"Release ZIP payload does not match embedded checksum/size: {name}")
    return {
        "status": "PASS",
        "file_count": len(names),
        "payload_file_count": len(names) - 1,
        "release_id": str(manifest.get("release_id", "")),
        "archive_size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "crc_status": "PASS",
        "embedded_checksum_status": "PASS",
    }


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _validate_release_scenario(scenario_dir: Path) -> None:
    completion_path = scenario_dir / "scenario_completion.json"
    completion = _read_json(completion_path)
    if completion.get("status") != "COMPLETE":
        raise ValueError(f"Scenario is not COMPLETE: {scenario_dir.name}")
    scenario_manifest = _read_json(scenario_dir / "scenario_manifest.json")
    scenario = scenario_manifest.get("scenario", {})
    if not isinstance(scenario, dict) or str(scenario.get("scenario_id", "")) != scenario_dir.name:
        raise ValueError(f"Scenario identity mismatch: {scenario_dir.name}")
    stages = completion.get("stages", [])
    checkpoint_hashes = completion.get("stage_checkpoint_sha256", {})
    required_stage_order = ["generate", "features", "model", "report", "readiness"]
    if stages != required_stage_order or not isinstance(checkpoint_hashes, dict):
        raise ValueError(f"Scenario completion lacks checkpoint evidence: {scenario_dir.name}")
    if int(completion.get("stage_count", -1)) != len(stages):
        raise ValueError(f"Scenario completion stage count mismatch: {scenario_dir.name}")
    for raw_stage in stages:
        stage = str(raw_stage)
        checkpoint_path = scenario_dir / "checkpoints" / f"{stage}.json"
        checkpoint = _read_json(checkpoint_path)
        if checkpoint.get("status") != "COMPLETE":
            raise ValueError(f"Scenario checkpoint is not COMPLETE: {scenario_dir.name}/{stage}")
        if _sha256(checkpoint_path) != str(checkpoint_hashes.get(stage, "")):
            raise ValueError(f"Scenario checkpoint hash mismatch: {scenario_dir.name}/{stage}")
        stage_dir = scenario_dir / stage
        if checkpoint.get("output_hashes") != _tree_hashes(stage_dir):
            raise ValueError(f"Scenario stage tree hash mismatch: {scenario_dir.name}/{stage}")
    model_manifest_path = scenario_dir / "model" / "experiment_manifest.json"
    if not model_manifest_path.is_file():
        raise FileNotFoundError(str(model_manifest_path))
    model_manifest = _read_json(model_manifest_path)
    if model_manifest.get("protocol_version") != "v12_frozen_temporal":
        raise ValueError(f"Scenario does not use the required frozen v12 protocol: {scenario_dir.name}")
    access_path = scenario_dir / "model" / "final_test_access.json"
    access = _read_json(access_path)
    if int(access.get("access_limit", -1)) != 1 or int(access.get("access_count", -1)) != 1:
        raise ValueError(f"Final-test access count is not exactly one: {scenario_dir.name}")
    if access.get("status") != "FINAL_TEST_EVALUATED_ONCE" or not str(
        access.get("evaluation_completed_at", "")
    ):
        raise ValueError(f"Final-test evaluation is not durably complete: {scenario_dir.name}")
    if _sha256(access_path) != str(model_manifest.get("final_test_access_sha256", "")):
        raise ValueError(f"Final-test mirror hash mismatch: {scenario_dir.name}")
    ledger_path = Path(str(model_manifest.get("durable_final_test_ledger_file", "")))
    expected_ledger_path = (scenario_dir / "checkpoints" / "final_test_access.json").resolve()
    if ledger_path.resolve() != expected_ledger_path:
        raise ValueError(f"Durable final-test ledger path is not scenario-bound: {scenario_dir.name}")
    if not ledger_path.is_file() or _sha256(ledger_path) != str(
        model_manifest.get("durable_final_test_ledger_sha256", "")
    ):
        raise ValueError(f"Durable final-test ledger hash mismatch: {scenario_dir.name}")
    if _read_json(ledger_path) != access:
        raise ValueError(f"Durable final-test ledger and mirror differ: {scenario_dir.name}")


def _scenario_artifact_is_run_bound(kind: str, source: Path, scenario_root: Path) -> bool:
    relative = source.relative_to(scenario_root).as_posix()
    if relative not in REQUIRED_SCENARIO_ARTIFACT_PATHS.get(kind, set()):
        return False
    if relative in {"scenario_manifest.json", "scenario_completion.json"}:
        return True
    if relative == "checkpoints/final_test_access.json":
        model_manifest = _read_json(scenario_root / "model" / "experiment_manifest.json")
        return _sha256(source) == str(model_manifest.get("durable_final_test_ledger_sha256", ""))
    if relative.startswith("checkpoints/"):
        stage = Path(relative).stem
        completion = _read_json(scenario_root / "scenario_completion.json")
        hashes = completion.get("stage_checkpoint_sha256", {})
        return isinstance(hashes, dict) and hashes.get(stage) == _sha256(source)
    return _scenario_artifact_checkpoint_bound(source, scenario_root)


def _scenario_artifact_checkpoint_bound(source: Path, scenario_root: Path) -> bool:
    try:
        relative = source.resolve().relative_to(scenario_root.resolve()).as_posix()
    except ValueError:
        return False
    if "/" not in relative:
        return False
    stage, stage_relative = relative.split("/", 1)
    checkpoint_path = scenario_root / "checkpoints" / f"{stage}.json"
    if not checkpoint_path.is_file():
        return False
    checkpoint = _read_json(checkpoint_path)
    hashes = checkpoint.get("output_hashes", {})
    return isinstance(hashes, dict) and hashes.get(stage_relative) == _sha256(source)


def _validate_manuscript_artifact_provenance(
    output_root: Path,
    *,
    execution_fingerprint: str,
    code_commit: str,
    run_ids: dict[str, object],
    aggregate_manifest: dict[str, object],
) -> None:
    """Validate the non-self-referential provenance for derived manuscript files.

    The provenance document binds each derived file to its bytes and to one or
    more immutable scenario-checkpoint or aggregate inputs.  The provenance
    document itself is checksum-bound by the release registry, avoiding an
    impossible self-hash while still closing the release chain.
    """

    provenance_path = output_root / "manuscript_artifacts" / MANUSCRIPT_ARTIFACT_PROVENANCE_FILE
    provenance = _read_json(provenance_path)
    if provenance.get("schema_version") != MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA:
        raise ValueError("Derived manuscript artifact provenance has an unsupported schema")
    if provenance.get("execution_fingerprint_sha256") != execution_fingerprint:
        raise ValueError("Derived manuscript artifact provenance execution fingerprint mismatch")
    if provenance.get("code_commit") != code_commit:
        raise ValueError("Derived manuscript artifact provenance code commit mismatch")
    if provenance.get("required_scenario_ids") != list(REQUIRED_V12_SCENARIO_IDS):
        raise ValueError("Derived manuscript artifact provenance scenario universe mismatch")
    if provenance.get("run_ids") != run_ids:
        raise ValueError("Derived manuscript artifact provenance run IDs mismatch")

    raw_derived = provenance.get("derived_artifacts")
    if not isinstance(raw_derived, dict):
        raise ValueError("Derived manuscript artifact provenance lacks an artifact mapping")
    expected = {
        f"manuscript_artifacts/{filename}": kind
        for kind, filename in DERIVED_MANUSCRIPT_ARTIFACT_FILES.items()
    }
    if set(raw_derived) != set(expected):
        raise ValueError(
            "Derived manuscript artifact provenance must contain the exact canonical artifact set: "
            f"missing={sorted(set(expected) - set(raw_derived))}, "
            f"extras={sorted(set(raw_derived) - set(expected))}"
        )

    exact_scenario_coverage = {
        "sensitivity_result": list(REQUIRED_SENSITIVITY_SCENARIO_IDS),
        "comparator_result": list(REQUIRED_COMPARATOR_SCENARIO_IDS),
    }
    for relative_name, kind in expected.items():
        record = raw_derived[relative_name]
        if not isinstance(record, dict) or record.get("artifact_kind") != kind:
            raise ValueError(f"Derived manuscript artifact kind mismatch: {relative_name}")
        artifact_path = (output_root / relative_name).resolve()
        try:
            artifact_path.relative_to(output_root.resolve())
        except ValueError as exc:  # pragma: no cover - fixed canonical names guard this
            raise ValueError(f"Derived manuscript artifact escapes the run root: {relative_name}") from exc
        if not artifact_path.is_file():
            raise FileNotFoundError(str(artifact_path))
        if record.get("sha256") != _sha256(artifact_path) or int(
            record.get("size_bytes", -1)
        ) != artifact_path.stat().st_size:
            raise ValueError(f"Derived manuscript artifact hash/size mismatch: {relative_name}")

        scenario_ids = record.get("scenario_ids")
        if not isinstance(scenario_ids, list) or not scenario_ids:
            raise ValueError(f"Derived manuscript artifact lacks scenario coverage: {relative_name}")
        if len(scenario_ids) != len(set(str(value) for value in scenario_ids)):
            raise ValueError(f"Derived manuscript artifact repeats scenario coverage: {relative_name}")
        if any(str(value) not in REQUIRED_V12_SCENARIO_IDS for value in scenario_ids):
            raise ValueError(f"Derived manuscript artifact declares an unknown scenario: {relative_name}")
        normalized_scenario_ids = [
            scenario_id for scenario_id in REQUIRED_V12_SCENARIO_IDS if scenario_id in scenario_ids
        ]
        if scenario_ids != normalized_scenario_ids:
            raise ValueError(f"Derived manuscript artifact scenario coverage is not canonical: {relative_name}")
        required_coverage = exact_scenario_coverage.get(kind)
        if required_coverage is not None and scenario_ids != required_coverage:
            raise ValueError(
                f"Derived manuscript artifact lacks exact {kind} scenario coverage: {relative_name}"
            )

        dependencies = record.get("source_dependencies")
        if not isinstance(dependencies, dict) or not dependencies:
            raise ValueError(f"Derived manuscript artifact has no source dependencies: {relative_name}")
        dependency_scenarios: set[str] = set()
        for raw_dependency, dependency_record in dependencies.items():
            if not isinstance(raw_dependency, str) or not isinstance(dependency_record, dict):
                raise ValueError(f"Malformed derived source dependency: {relative_name}")
            dependency = Path(raw_dependency)
            if (
                dependency.is_absolute()
                or not dependency.parts
                or ".." in dependency.parts
                or dependency.as_posix() != raw_dependency
            ):
                raise ValueError(f"Unsafe derived source dependency: {raw_dependency}")
            dependency_path = (output_root / dependency).resolve()
            try:
                dependency_path.relative_to(output_root.resolve())
            except ValueError as exc:
                raise ValueError(f"Derived source dependency escapes the run root: {raw_dependency}") from exc
            if not dependency_path.is_file():
                raise FileNotFoundError(str(dependency_path))
            if dependency_record.get("sha256") != _sha256(dependency_path) or int(
                dependency_record.get("size_bytes", -1)
            ) != dependency_path.stat().st_size:
                raise ValueError(f"Derived source dependency hash/size mismatch: {raw_dependency}")
            dependency_scenarios.update(
                _run_bound_dependency_scenarios(
                    dependency_path,
                    dependency,
                    output_root,
                    aggregate_manifest,
                )
            )
        if dependency_scenarios != set(str(value) for value in scenario_ids):
            raise ValueError(
                f"Derived source dependencies do not substantiate scenario coverage: {relative_name}"
            )


def _run_bound_dependency_scenarios(
    source: Path,
    relative: Path,
    output_root: Path,
    aggregate_manifest: dict[str, object],
) -> set[str]:
    """Return scenarios bound by a checkpointed or aggregate-derived source."""

    root_name = relative.parts[0]
    if root_name in REQUIRED_V12_SCENARIO_IDS:
        scenario_root = output_root / root_name
        if not _scenario_artifact_checkpoint_bound(source, scenario_root):
            raise ValueError(f"Derived source dependency is not checkpoint-bound: {relative.as_posix()}")
        return {root_name}
    if root_name == "aggregate_primary" and len(relative.parts) > 1:
        aggregate_relative = Path(*relative.parts[1:]).as_posix()
        artifact_hashes = aggregate_manifest.get("artifact_sha256", {})
        if not isinstance(artifact_hashes, dict) or artifact_hashes.get(aggregate_relative) != _sha256(
            source
        ):
            raise ValueError(f"Derived source dependency is not aggregate-bound: {relative.as_posix()}")
        source_hashes = aggregate_manifest.get("source_scenario_completion_sha256", {})
        if not isinstance(source_hashes, dict) or set(source_hashes) != set(
            REQUIRED_V12_SCENARIO_IDS[:5]
        ):
            raise ValueError("Aggregate-derived manuscript source has invalid scenario provenance")
        return set(str(value) for value in source_hashes)
    raise ValueError(
        f"Derived source dependency is neither checkpoint-bound nor aggregate-bound: {relative.as_posix()}"
    )


def _validate_comparator_source_binding(output_root: Path) -> None:
    primary = output_root / "primary_seed_202604"
    generation = primary / "generate"
    completion_path = primary / "scenario_completion.json"
    checkpoint_path = primary / "checkpoints" / "generate.json"
    required_tables = [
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
    for name in required_tables:
        path = generation / name
        if not path.is_file():
            raise FileNotFoundError(f"Primary comparator source is missing {name}")
        table_hashes[name] = _sha256(path)
    tree = _tree_hashes(generation)
    canonical_tree = json.dumps(tree, sort_keys=True, separators=(",", ":"))
    current = {
        "scenario_id": "primary_seed_202604",
        "scenario_completion_sha256": _sha256(completion_path),
        "generate_checkpoint_sha256": _sha256(checkpoint_path),
        "generate_tree_sha256": hashlib.sha256(canonical_tree.encode("utf-8")).hexdigest(),
        "clean_source_table_sha256": table_hashes,
    }
    comparator_generation = output_root / "marginal_comparator_seed_202604" / "generate"
    declared = _read_json(comparator_generation / "comparator_source_binding.json")
    if declared != current:
        raise ValueError("Marginal comparator source binding no longer matches the primary source")
    comparator_manifest = _read_json(comparator_generation / "marginal_generator_manifest.json")
    if comparator_manifest.get("primary_source_binding") != current:
        raise ValueError("Marginal comparator manifest does not bind the current primary source")


def _write_deterministic_zip(directory: Path, output: Path) -> None:
    temporary = output.with_name(f".{output.name}.tmp-{uuid4().hex[:8]}")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(directory).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    os.replace(temporary, output)
    validate_release_archive(output)


def _safe_destination(root: Path, archive_path: str) -> Path:
    relative = Path(archive_path)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Unsafe release destination: {archive_path!r}")
    if _is_forbidden(relative):
        raise ValueError(f"Forbidden release destination: {archive_path!r}")
    return root / relative


def _is_forbidden(path: Path) -> bool:
    return (
        any(part in FORBIDDEN_NAMES for part in path.parts)
        or path.name in FORBIDDEN_DATASET_NAMES
        or path.suffix.lower() in FORBIDDEN_SUFFIXES
    )


def _archive_name_forbidden(name: str) -> bool:
    path = Path(name)
    return _is_forbidden(path)


def _assert_public_hygiene(directory: Path) -> None:
    forbidden = [
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if _is_forbidden(path.relative_to(directory))
    ]
    if forbidden:
        raise ValueError(f"Forbidden release artifacts: {forbidden}")


def _tree_hashes(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): _sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _tree_inventory(directory: Path) -> dict[str, dict[str, object]]:
    return {
        path.relative_to(directory).as_posix(): {
            "sha256": _sha256(path),
            "size_bytes": int(path.stat().st_size),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _assert_archive_matches_directory(directory: Path, archive_path: Path) -> None:
    directory_inventory = _tree_inventory(directory)
    with zipfile.ZipFile(archive_path) as archive:
        archive_names = set(archive.namelist())
        if archive_names != set(directory_inventory):
            raise ValueError("Release directory and ZIP entry sets differ")
        for name, record in directory_inventory.items():
            payload = archive.read(name)
            if len(payload) != int(record["size_bytes"]):
                raise ValueError(f"Release directory and ZIP sizes differ for {name}")
            if hashlib.sha256(payload).hexdigest() != str(record["sha256"]):
                raise ValueError(f"Release directory and ZIP hashes differ for {name}")


def _directory_size(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
