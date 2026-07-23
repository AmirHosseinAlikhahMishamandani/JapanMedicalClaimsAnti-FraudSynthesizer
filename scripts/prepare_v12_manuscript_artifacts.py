#!/usr/bin/env python3
"""Prepare hash-bound v12 manuscript tables and the complete release registry."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from japan_claims_anti_fraud.experiments.aggregate_revision import (  # noqa: E402
    validate_aggregate_artifacts,
    validate_aggregate_source_hashes,
)
from japan_claims_anti_fraud.release_builder import (  # noqa: E402
    CANONICAL_MANUSCRIPT_PDFS,
    COMPARATOR_SOURCE_BINDING_FILES,
    DERIVED_MANUSCRIPT_ARTIFACT_FILES,
    DERIVED_SCENARIO_SOURCE_DEPENDENCIES,
    MANUSCRIPT_ARTIFACT_PROVENANCE_FILE,
    MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA,
    MANUSCRIPT_ASSET_KINDS,
    MANUSCRIPT_ASSET_SCHEMA,
    REQUIRED_COMPARATOR_SCENARIO_IDS,
    REQUIRED_DEPENDENCY_FILES,
    REQUIRED_MANUSCRIPT_ARTIFACT_KINDS,
    REQUIRED_SCENARIO_ARTIFACT_PATHS,
    REQUIRED_SENSITIVITY_SCENARIO_IDS,
    REQUIRED_V12_CONFIG_NAMES,
    REQUIRED_V12_SCENARIO_IDS,
    SCENARIO_COVERAGE_ARTIFACT_KINDS,
    _validate_comparator_source_binding,
    _validate_manuscript_artifact_provenance,
    _validate_release_scenario,
)


SUMMARY_COLUMNS = [
    "scenario_id",
    "generation_run_id",
    "model_experiment_id",
    "target_requested_mutation_event_rate",
    "requested_mutation_event_count",
    "requested_mutation_event_denominator",
    "requested_mutation_event_rate",
    "planned_mutation_event_count",
    "successful_mutation_event_count",
    "successful_mutation_event_rate",
    "unique_affected_clean_claim_count",
    "inserted_claim_count",
    "clean_claim_count",
    "final_claim_count",
    "final_unique_labeled_claim_count",
    "final_unique_labeled_claim_prevalence",
    "label_row_count",
    "label_row_rate",
    "inserted_claim_prevalence",
    "affected_provider_count",
    "final_provider_count",
    "provider_level_prevalence",
    "mutation_audit_row_count",
    "pr_auc",
    "roc_auc",
    "brier_score",
    "ece",
    "precision_at_1pct",
    "recall_at_1pct",
    "fraud_amount_recovered_at_1pct",
]
COUNT_FIELDS = [
    "requested_mutation_event_count",
    "requested_mutation_event_denominator",
    "planned_mutation_event_count",
    "successful_mutation_event_count",
    "unique_affected_clean_claim_count",
    "inserted_claim_count",
    "clean_claim_count",
    "final_claim_count",
    "final_unique_labeled_claim_count",
    "label_row_count",
    "affected_provider_count",
    "final_provider_count",
    "mutation_audit_row_count",
]
RATE_BINDINGS = {
    "requested_mutation_event_rate": (
        "requested_mutation_event_count",
        "requested_mutation_event_denominator",
    ),
    "successful_mutation_event_rate": (
        "successful_mutation_event_count",
        "requested_mutation_event_denominator",
    ),
    "final_unique_labeled_claim_prevalence": (
        "final_unique_labeled_claim_count",
        "final_claim_count",
    ),
    "label_row_rate": ("label_row_count", "final_claim_count"),
    "inserted_claim_prevalence": ("inserted_claim_count", "final_claim_count"),
    "provider_level_prevalence": ("affected_provider_count", "final_provider_count"),
}
METRIC_FIELDS = ["pr_auc", "roc_auc", "brier_score", "ece"]
TOP_K_FIELDS = [
    "precision_at_k",
    "recall_at_k",
    "fraud_amount_recovered_at_k",
]
PRIMARY_AGGREGATE_METRICS = ["pr_auc", "roc_auc", "brier_score", "ece"]


def prepare_manuscript_artifacts(
    project_root: str | Path,
    output_root: str | Path,
    *,
    revision_id: str,
    clean_manuscript_pdf: str | Path,
    marked_manuscript_pdf: str | Path,
    reviewer_response_pdf: str | Path,
    readme: str | Path,
    known_limitations: str | Path,
    manuscript_asset_manifest: str | Path,
    artifact_registry: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Create the canonical derived artifacts and a release-builder-compatible registry."""

    project_root = Path(project_root).resolve()
    output_root = _resolve_from(project_root, output_root)
    _require_within(output_root, project_root, "output root")
    if not revision_id:
        raise ValueError("revision_id must not be empty")
    manuscript_dir = output_root / "manuscript_artifacts"
    registry_path = (
        _resolve_from(project_root, artifact_registry)
        if artifact_registry is not None
        else manuscript_dir / "artifact_registry.json"
    )
    _require_within(registry_path, project_root, "artifact registry")

    supplied = {
        "clean_manuscript_pdf": _resolve_from(project_root, clean_manuscript_pdf),
        "marked_manuscript_pdf": _resolve_from(project_root, marked_manuscript_pdf),
        "reviewer_response_pdf": _resolve_from(project_root, reviewer_response_pdf),
        "project_readme": _resolve_from(project_root, readme),
        "known_limitations": _resolve_from(project_root, known_limitations),
        "manuscript_asset_manifest": _resolve_from(
            project_root, manuscript_asset_manifest
        ),
    }
    for kind, path in supplied.items():
        _require_within(path, project_root, kind)
        _require_file(path)
    if supplied["project_readme"] != (project_root / "README.md").resolve():
        raise ValueError("--readme must identify the canonical project README.md")
    if (
        supplied["known_limitations"]
        != (project_root / "revision_work" / "known_limitations.md").resolve()
    ):
        raise ValueError(
            "--known-limitations must identify revision_work/known_limitations.md"
        )
    expected_asset_manifest = (
        output_root / "manuscript_assets" / "manuscript_asset_manifest.json"
    ).resolve()
    if supplied["manuscript_asset_manifest"] != expected_asset_manifest:
        raise ValueError(
            "--manuscript-asset-manifest must identify the canonical run-bound asset manifest"
        )
    for kind in [
        "clean_manuscript_pdf",
        "marked_manuscript_pdf",
        "reviewer_response_pdf",
    ]:
        if not supplied[kind].read_bytes().startswith(b"%PDF-"):
            raise ValueError(f"{kind} is not a PDF: {supplied[kind]}")
        expected_relative, _ = CANONICAL_MANUSCRIPT_PDFS[kind]
        if supplied[kind] != (project_root / expected_relative).resolve():
            raise ValueError(f"{kind} must identify {expected_relative}")

    execution_identity, run_ids, aggregate_manifest = _validate_completed_output_root(
        output_root
    )
    all_scenario_rows = {
        scenario_id: _read_scenario_row(output_root, scenario_id)
        for scenario_id in REQUIRED_V12_SCENARIO_IDS
    }
    sensitivity_rows = [
        all_scenario_rows[scenario_id]
        for scenario_id in REQUIRED_SENSITIVITY_SCENARIO_IDS
    ]
    comparator_rows = []
    for scenario_id, role in zip(
        REQUIRED_COMPARATOR_SCENARIO_IDS,
        ["corrected_primary_generator", "marginal_independent_generator"],
        strict=True,
    ):
        comparator_rows.append(
            {"comparison_role": role, **all_scenario_rows[scenario_id]}
        )
    aggregate_rows = _read_primary_aggregate_summary(
        output_root / "aggregate_primary" / "multi_seed_summary.csv"
    )

    sensitivity_bytes = _csv_bytes(SUMMARY_COLUMNS, sensitivity_rows)
    comparator_columns = ["comparison_role", *SUMMARY_COLUMNS]
    comparator_bytes = _csv_bytes(comparator_columns, comparator_rows)
    figure_payload = {
        "schema_version": "v12-figure-source-data-v2",
        "execution_fingerprint_sha256": execution_identity["fingerprint_sha256"],
        "code_commit": execution_identity["git_commit"],
        "sensitivity_results": sensitivity_rows,
        "comparator_results": comparator_rows,
        "primary_multi_seed_summary": aggregate_rows,
        "all_scenario_results": [
            all_scenario_rows[scenario_id] for scenario_id in REQUIRED_V12_SCENARIO_IDS
        ],
    }
    figure_bytes = _json_bytes(figure_payload)
    table_bytes = _generated_table_bytes(
        [all_scenario_rows[scenario_id] for scenario_id in REQUIRED_V12_SCENARIO_IDS],
        comparator_rows,
        aggregate_rows,
    )
    derived_bytes = {
        "sensitivity_result": sensitivity_bytes,
        "comparator_result": comparator_bytes,
        "figure_source_data": figure_bytes,
        "generated_table": table_bytes,
    }

    sensitivity_dependencies = _scenario_dependency_paths(
        REQUIRED_SENSITIVITY_SCENARIO_IDS
    )
    comparator_dependencies = _scenario_dependency_paths(
        REQUIRED_COMPARATOR_SCENARIO_IDS
    )
    comparator_dependencies.extend(
        [
            "marginal_comparator_seed_202604/generate/comparator_source_binding.json",
            "marginal_comparator_seed_202604/generate/marginal_generator_manifest.json",
        ]
    )
    aggregate_dependency = "aggregate_primary/multi_seed_summary.csv"
    all_scenario_dependencies = _scenario_dependency_paths(REQUIRED_V12_SCENARIO_IDS)
    all_figure_dependencies = list(
        dict.fromkeys(
            [
                *all_scenario_dependencies,
                *comparator_dependencies,
                aggregate_dependency,
            ]
        )
    )
    figure_scenarios = list(REQUIRED_V12_SCENARIO_IDS)
    provenance_dependencies = {
        "sensitivity_result": sensitivity_dependencies,
        "comparator_result": comparator_dependencies,
        "figure_source_data": all_figure_dependencies,
        "generated_table": all_figure_dependencies,
    }
    provenance_coverage = {
        "sensitivity_result": list(REQUIRED_SENSITIVITY_SCENARIO_IDS),
        "comparator_result": list(REQUIRED_COMPARATOR_SCENARIO_IDS),
        "figure_source_data": figure_scenarios,
        "generated_table": figure_scenarios,
    }
    derived_records: dict[str, object] = {}
    for kind, filename in DERIVED_MANUSCRIPT_ARTIFACT_FILES.items():
        relative = f"manuscript_artifacts/{filename}"
        payload = derived_bytes[kind]
        derived_records[relative] = {
            "artifact_kind": kind,
            "sha256": _sha256_bytes(payload),
            "size_bytes": len(payload),
            "scenario_ids": provenance_coverage[kind],
            "source_dependencies": _dependency_records(
                output_root, provenance_dependencies[kind]
            ),
        }
    provenance_payload = {
        "schema_version": MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA,
        "execution_fingerprint_sha256": execution_identity["fingerprint_sha256"],
        "code_commit": execution_identity["git_commit"],
        "required_scenario_ids": list(REQUIRED_V12_SCENARIO_IDS),
        "run_ids": run_ids,
        "derived_artifacts": derived_records,
    }
    provenance_bytes = _json_bytes(provenance_payload)
    runbook_bytes = _release_runbook_bytes(
        revision_id,
        execution_identity=execution_identity,
    )

    try:
        registry_relative = registry_path.relative_to(manuscript_dir)
    except ValueError:
        registry_relative = None
    collisions = []
    if manuscript_dir.exists():
        collisions.append(str(manuscript_dir))
    if registry_relative is None and registry_path.exists():
        collisions.append(str(registry_path))
    if collisions and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing manuscript artifacts: "
            + ", ".join(collisions)
        )

    token = uuid4().hex
    staging_dir = output_root / f".manuscript_artifacts.stage-{token}"
    backup_dir = output_root / f".manuscript_artifacts.backup-{token}"
    external_staging = registry_path.with_name(f".{registry_path.name}.stage-{token}")
    external_backup = registry_path.with_name(f".{registry_path.name}.backup-{token}")
    staging_dir.mkdir(parents=False, exist_ok=False)
    targets = {
        staging_dir / DERIVED_MANUSCRIPT_ARTIFACT_FILES[kind]: payload
        for kind, payload in derived_bytes.items()
    }
    targets[staging_dir / MANUSCRIPT_ARTIFACT_PROVENANCE_FILE] = provenance_bytes
    targets[staging_dir / "README.md"] = runbook_bytes
    try:
        for path, payload in targets.items():
            _write_bytes_atomic(path, payload)
        _validate_manuscript_artifact_provenance(
            output_root,
            execution_fingerprint=str(execution_identity["fingerprint_sha256"]),
            code_commit=str(execution_identity["git_commit"]),
            run_ids=run_ids,
            aggregate_manifest=aggregate_manifest,
            manuscript_dir=staging_dir,
        )
        registry_payload = _build_registry(
            project_root,
            output_root,
            revision_id=revision_id,
            execution_identity=execution_identity,
            run_ids=run_ids,
            aggregate_manifest=aggregate_manifest,
            supplied=supplied,
            manuscript_dir=staging_dir,
            registered_manuscript_dir=manuscript_dir,
        )
        staged_registry = (
            staging_dir / registry_relative
            if registry_relative is not None
            else external_staging
        )
        _write_bytes_atomic(staged_registry, _json_bytes(registry_payload))

        try:
            if manuscript_dir.exists():
                os.replace(manuscript_dir, backup_dir)
            if registry_relative is None and registry_path.exists():
                os.replace(registry_path, external_backup)
            os.replace(staging_dir, manuscript_dir)
            if registry_relative is None:
                registry_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(external_staging, registry_path)
        except Exception:
            shutil.rmtree(manuscript_dir, ignore_errors=True)
            if backup_dir.exists():
                os.replace(backup_dir, manuscript_dir)
            if registry_relative is None:
                registry_path.unlink(missing_ok=True)
                if external_backup.exists():
                    os.replace(external_backup, registry_path)
            raise
        shutil.rmtree(backup_dir, ignore_errors=True)
        external_backup.unlink(missing_ok=True)
        return registry_path
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        shutil.rmtree(backup_dir, ignore_errors=True)
        external_staging.unlink(missing_ok=True)
        external_backup.unlink(missing_ok=True)


def _validate_completed_output_root(
    output_root: Path,
) -> tuple[dict[str, object], dict[str, dict[str, str]], dict[str, object]]:
    completion = _read_json(output_root / "orchestration_completion.json")
    if completion.get("status") != "COMPLETE_ALL_REQUIRED_SCENARIOS" or completion.get(
        "missing_or_incomplete_required_scenarios"
    ) not in ([], None):
        raise ValueError(
            "The v12 output root is not complete for all required scenarios"
        )
    plan = _read_json(output_root / "orchestration_plan.json")
    if plan.get("all_required_scenarios") != list(REQUIRED_V12_SCENARIO_IDS):
        raise ValueError(
            "The orchestration plan does not declare the exact v12 scenario set"
        )
    execution_identity = _read_json(output_root / "execution_identity.json")
    fingerprint = str(execution_identity.get("fingerprint_sha256", ""))
    code_commit = str(execution_identity.get("git_commit", ""))
    if not fingerprint or not code_commit or code_commit in {"UNKNOWN", "UNAVAILABLE"}:
        raise ValueError("Execution identity lacks a usable fingerprint or code commit")
    if plan.get("execution_fingerprint_sha256") != fingerprint:
        raise ValueError(
            "Orchestration plan and execution identity fingerprints differ"
        )

    run_ids: dict[str, dict[str, str]] = {}
    for scenario_id in REQUIRED_V12_SCENARIO_IDS:
        scenario_root = output_root / scenario_id
        _validate_release_scenario(scenario_root)
        generation = _read_json(scenario_root / "generate" / "manifest.json")
        model = _read_json(scenario_root / "model" / "experiment_manifest.json")
        generation_run_id = str(generation.get("run_id", ""))
        model_experiment_id = str(model.get("experiment_id", ""))
        if not generation_run_id or not model_experiment_id:
            raise ValueError(f"Scenario lacks generation/model run IDs: {scenario_id}")
        run_ids[scenario_id] = {
            "generation_run_id": generation_run_id,
            "model_experiment_id": model_experiment_id,
        }
    _validate_comparator_source_binding(output_root)

    aggregate_root = output_root / "aggregate_primary"
    aggregate_manifest = _read_json(aggregate_root / "multi_seed_manifest.json")
    if aggregate_manifest.get("status") != "COMPLETE":
        raise ValueError("Primary multi-seed aggregate is not COMPLETE")
    primary_roots = [
        output_root / scenario_id for scenario_id in REQUIRED_V12_SCENARIO_IDS[:5]
    ]
    validate_aggregate_source_hashes(aggregate_manifest, primary_roots)
    validate_aggregate_artifacts(aggregate_manifest, aggregate_root)
    return execution_identity, run_ids, aggregate_manifest


def _read_scenario_row(output_root: Path, scenario_id: str) -> dict[str, object]:
    scenario_root = output_root / scenario_id
    generation_manifest = _read_json(scenario_root / "generate" / "manifest.json")
    experiment_manifest = _read_json(
        scenario_root / "model" / "experiment_manifest.json"
    )
    reconciliation = _read_json(
        scenario_root
        / "generate"
        / "fraud_injected"
        / "fraud_prevalence_reconciliation.json"
    )
    counts = {name: _required_int(reconciliation, name) for name in COUNT_FIELDS}
    if counts["final_claim_count"] < counts["clean_claim_count"]:
        raise ValueError(f"Final claim count is below clean claim count: {scenario_id}")
    target_rate = _required_float(
        reconciliation, "target_requested_mutation_event_rate"
    )
    if not 0.0 <= target_rate <= 1.0:
        raise ValueError(
            f"Requested mutation-event target is outside [0, 1]: {scenario_id}"
        )
    rates: dict[str, float] = {}
    for rate_name, (numerator_name, denominator_name) in RATE_BINDINGS.items():
        rates[rate_name] = _required_rate(
            reconciliation,
            rate_name,
            expected_numerator=counts[numerator_name],
            expected_denominator=counts[denominator_name],
        )

    metric_rows = _read_csv(scenario_root / "model" / "metrics_summary.csv")
    if len(metric_rows) != 1:
        raise ValueError(
            f"metrics_summary.csv must contain exactly one row: {scenario_id}"
        )
    metrics = {
        name: _csv_required_float(metric_rows[0], name, scenario_id)
        for name in METRIC_FIELDS
    }
    for name, value in metrics.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Metric {name} is outside [0, 1]: {scenario_id}")
    top_k_rows = _read_csv(scenario_root / "model" / "top_k_metrics.csv")
    matching_top_k = [
        row
        for row in top_k_rows
        if math.isclose(
            _csv_required_float(row, "k", scenario_id),
            0.01,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ]
    if len(matching_top_k) != 1:
        raise ValueError(
            f"top_k_metrics.csv must contain exactly one k=0.01 row: {scenario_id}"
        )
    top_k = {
        name: _csv_required_float(matching_top_k[0], name, scenario_id)
        for name in TOP_K_FIELDS
    }
    if (
        not 0.0 <= top_k["precision_at_k"] <= 1.0
        or not 0.0 <= top_k["recall_at_k"] <= 1.0
    ):
        raise ValueError(f"Top-k probability metric is outside [0, 1]: {scenario_id}")
    if top_k["fraud_amount_recovered_at_k"] < 0:
        raise ValueError(f"Recovered fraud amount is negative: {scenario_id}")

    generation_run_id = str(generation_manifest.get("run_id", ""))
    model_experiment_id = str(experiment_manifest.get("experiment_id", ""))
    if not generation_run_id or not model_experiment_id:
        raise ValueError(f"Scenario lacks generation/model run IDs: {scenario_id}")
    return {
        "scenario_id": scenario_id,
        "generation_run_id": generation_run_id,
        "model_experiment_id": model_experiment_id,
        "target_requested_mutation_event_rate": target_rate,
        **counts,
        **rates,
        **metrics,
        "precision_at_1pct": top_k["precision_at_k"],
        "recall_at_1pct": top_k["recall_at_k"],
        "fraud_amount_recovered_at_1pct": top_k["fraud_amount_recovered_at_k"],
    }


def _read_primary_aggregate_summary(path: Path) -> list[dict[str, object]]:
    raw_rows = _read_csv(path)
    if not raw_rows:
        raise ValueError("Primary multi-seed summary is empty")
    required_columns = [
        "metric",
        "n_seeds",
        "mean",
        "standard_deviation",
        "minimum",
        "maximum",
        "median",
    ]
    rows: list[dict[str, object]] = []
    seen_metrics: set[str] = set()
    for raw in raw_rows:
        metric = str(raw.get("metric", "")).strip()
        if not metric or metric in seen_metrics:
            raise ValueError(
                "Primary multi-seed summary has an empty or duplicate metric"
            )
        seen_metrics.add(metric)
        parsed: dict[str, object] = {"metric": metric}
        parsed["n_seeds"] = _strict_csv_int(raw, "n_seeds", "aggregate_primary")
        if parsed["n_seeds"] <= 0:
            raise ValueError(f"Primary multi-seed metric has no seeds: {metric}")
        for name in required_columns[2:]:
            parsed[name] = _csv_required_float(raw, name, "aggregate_primary")
        rows.append(parsed)
    missing = sorted(set(PRIMARY_AGGREGATE_METRICS) - seen_metrics)
    if missing:
        raise ValueError(
            f"Primary multi-seed summary lacks required metrics: {missing}"
        )
    return rows


def _build_registry(
    project_root: Path,
    output_root: Path,
    *,
    revision_id: str,
    execution_identity: dict[str, object],
    run_ids: dict[str, dict[str, str]],
    aggregate_manifest: dict[str, object],
    supplied: dict[str, Path],
    manuscript_dir: Path | None = None,
    registered_manuscript_dir: Path | None = None,
) -> dict[str, object]:
    artifacts: list[dict[str, object]] = []
    seen_sources: set[Path] = set()
    seen_archives: set[str] = set()

    def add(
        kind: str,
        source: Path,
        archive_path: str,
        *,
        scenario_id: str | None = None,
        registered_source: Path | None = None,
    ) -> None:
        source = source.resolve()
        _require_within(source, project_root, kind)
        _require_file(source)
        registered_source = (
            source if registered_source is None else registered_source.resolve()
        )
        _require_within(registered_source, project_root, kind)
        if registered_source in seen_sources:
            raise ValueError(
                f"Registry source is reused for multiple artifact kinds: {registered_source}"
            )
        if archive_path in seen_archives:
            raise ValueError(f"Registry archive path is duplicated: {archive_path}")
        seen_sources.add(registered_source)
        seen_archives.add(archive_path)
        record: dict[str, object] = {
            "source_project_relative": registered_source.relative_to(
                project_root
            ).as_posix(),
            "archive_path": archive_path,
            "artifact_kind": kind,
            "source_sha256": _sha256(source),
            "source_size_bytes": source.stat().st_size,
            "public_transform": "deterministic-public-projection-v1",
        }
        if scenario_id is not None:
            record["scenario_id"] = scenario_id
        artifacts.append(record)

    for kind in sorted(SCENARIO_COVERAGE_ARTIFACT_KINDS):
        for scenario_id in REQUIRED_V12_SCENARIO_IDS:
            for relative in sorted(REQUIRED_SCENARIO_ARTIFACT_PATHS[kind]):
                add(
                    kind,
                    output_root / scenario_id / relative,
                    f"scenarios/{scenario_id}/{relative}",
                    scenario_id=scenario_id,
                )
    for name in sorted(REQUIRED_V12_CONFIG_NAMES):
        add("v12_config", project_root / "configs" / name, f"configs/{name}")
    for name in sorted(REQUIRED_DEPENDENCY_FILES):
        add("dependency_versions", project_root / name, f"dependencies/{name}")
    comparator_id = "marginal_comparator_seed_202604"
    for relative in sorted(COMPARATOR_SOURCE_BINDING_FILES):
        add(
            "comparator_source_binding",
            output_root / comparator_id / relative,
            f"scenarios/{comparator_id}/{relative}",
        )
    add(
        "code_commit",
        output_root / "execution_identity.json",
        "provenance/execution_identity.json",
    )
    manuscript_dir = (
        output_root / "manuscript_artifacts"
        if manuscript_dir is None
        else manuscript_dir
    )
    registered_manuscript_dir = (
        output_root / "manuscript_artifacts"
        if registered_manuscript_dir is None
        else registered_manuscript_dir
    )
    for kind, filename in DERIVED_MANUSCRIPT_ARTIFACT_FILES.items():
        add(
            kind,
            manuscript_dir / filename,
            f"manuscript_artifacts/{filename}",
            registered_source=registered_manuscript_dir / filename,
        )
    add(
        "artifact_provenance",
        manuscript_dir / MANUSCRIPT_ARTIFACT_PROVENANCE_FILE,
        f"manuscript_artifacts/{MANUSCRIPT_ARTIFACT_PROVENANCE_FILE}",
        registered_source=(
            registered_manuscript_dir / MANUSCRIPT_ARTIFACT_PROVENANCE_FILE
        ),
    )
    asset_manifest_path = supplied["manuscript_asset_manifest"]
    asset_manifest = _read_json(asset_manifest_path)
    if asset_manifest.get("schema_version") != MANUSCRIPT_ASSET_SCHEMA:
        raise ValueError("Manuscript asset manifest has an unsupported schema")
    if any(
        [
            asset_manifest.get("execution_fingerprint_sha256")
            != execution_identity["fingerprint_sha256"],
            asset_manifest.get("code_commit") != execution_identity["git_commit"],
            asset_manifest.get("required_scenario_ids")
            != list(REQUIRED_V12_SCENARIO_IDS),
            asset_manifest.get("run_ids") != run_ids,
        ]
    ):
        raise ValueError("Manuscript asset manifest does not match the completed run")
    add(
        "manuscript_asset_manifest",
        asset_manifest_path,
        "manuscript_assets/manuscript_asset_manifest.json",
    )
    raw_asset_descriptors = asset_manifest.get("artifacts")
    if not isinstance(raw_asset_descriptors, list) or not raw_asset_descriptors:
        raise ValueError("Manuscript asset manifest lacks artifact descriptors")
    asset_kinds: set[str] = set()
    for descriptor in raw_asset_descriptors:
        if not isinstance(descriptor, dict):
            raise ValueError("Manuscript asset descriptors must be mappings")
        kind = str(descriptor.get("artifact_kind", ""))
        source_relative = Path(str(descriptor.get("source_project_relative", "")))
        archive_path = str(descriptor.get("archive_path", ""))
        if kind not in MANUSCRIPT_ASSET_KINDS:
            raise ValueError(f"Unsupported manuscript asset kind: {kind}")
        if (
            source_relative.is_absolute()
            or not source_relative.parts
            or ".." in source_relative.parts
            or source_relative.as_posix()
            != str(descriptor.get("source_project_relative", ""))
        ):
            raise ValueError("Unsafe manuscript asset source path")
        source = project_root / source_relative
        _require_file(source)
        if (
            descriptor.get("sha256") != _sha256(source)
            or int(descriptor.get("size_bytes", -1)) != source.stat().st_size
        ):
            raise ValueError(
                f"Manuscript asset descriptor hash/size mismatch: {source}"
            )
        add(kind, source, archive_path)
        asset_kinds.add(kind)
    if asset_kinds != MANUSCRIPT_ASSET_KINDS:
        raise ValueError("Manuscript asset manifest lacks exact artifact-kind coverage")
    aggregate_hashes = aggregate_manifest.get("artifact_sha256", {})
    if not isinstance(aggregate_hashes, dict) or not aggregate_hashes:
        raise ValueError("Aggregate manifest lacks artifact hashes")
    aggregate_root = output_root / "aggregate_primary"
    add(
        "multi_seed_summary",
        aggregate_root / "multi_seed_manifest.json",
        "aggregate/multi_seed_manifest.json",
    )
    for relative in sorted(str(name) for name in aggregate_hashes):
        add(
            "multi_seed_summary",
            aggregate_root / relative,
            f"aggregate/{relative}",
        )
    add("known_limitations", supplied["known_limitations"], "docs/known_limitations.md")
    add(
        "release_readme",
        manuscript_dir / "README.md",
        "README.md",
        registered_source=registered_manuscript_dir / "README.md",
    )
    add(
        "clean_manuscript_pdf",
        supplied["clean_manuscript_pdf"],
        "manuscript/manuscript_clean.pdf",
    )
    add(
        "marked_manuscript_pdf",
        supplied["marked_manuscript_pdf"],
        "manuscript/manuscript_marked.pdf",
    )
    add(
        "reviewer_response_pdf",
        supplied["reviewer_response_pdf"],
        "manuscript/reviewer_response.pdf",
    )
    observed_kinds = {str(record["artifact_kind"]) for record in artifacts}
    if observed_kinds != REQUIRED_MANUSCRIPT_ARTIFACT_KINDS:
        raise ValueError(
            "Internal registry construction does not cover the exact release contract: "
            f"missing={sorted(REQUIRED_MANUSCRIPT_ARTIFACT_KINDS - observed_kinds)}, "
            f"extras={sorted(observed_kinds - REQUIRED_MANUSCRIPT_ARTIFACT_KINDS)}"
        )
    return {
        "schema_version": "manuscript-release-registry-v2",
        "revision_id": revision_id,
        "required_scenario_ids": list(REQUIRED_V12_SCENARIO_IDS),
        "execution_fingerprint_sha256": execution_identity["fingerprint_sha256"],
        "code_commit": execution_identity["git_commit"],
        "run_ids": run_ids,
        "artifacts": artifacts,
    }


def _scenario_dependency_paths(scenario_ids: tuple[str, ...]) -> list[str]:
    return [
        f"{scenario_id}/{relative}"
        for scenario_id in scenario_ids
        for relative in DERIVED_SCENARIO_SOURCE_DEPENDENCIES
    ]


def _dependency_records(output_root: Path, relatives: list[str]) -> dict[str, object]:
    records: dict[str, object] = {}
    for relative in relatives:
        path = output_root / relative
        _require_file(path)
        records[relative] = {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
    return records


def _release_runbook_bytes(
    revision_id: str,
    *,
    execution_identity: dict[str, object],
) -> bytes:
    installed_versions = execution_identity.get("installed_distribution_versions")
    if not isinstance(installed_versions, dict):
        raise ValueError(
            "Execution identity lacks the installed distribution versions required by the runbook"
        )
    normalized_versions = {
        str(name).strip().lower(): str(version).strip()
        for name, version in installed_versions.items()
        if str(name).strip() and str(version).strip()
    }
    required_build_tools = ("pip", "setuptools", "wheel")
    missing_build_tools = [
        name for name in required_build_tools if name not in normalized_versions
    ]
    if missing_build_tools:
        raise ValueError(
            f"Execution identity lacks exact build-tool versions: {missing_build_tools}"
        )
    build_tool_pins = {name: normalized_versions[name] for name in required_build_tools}
    scenario_commands = [
        (
            "python scripts/run_revision_experiments.py "
            '--project-root "${PROJECT_ROOT}" --output-root "${OUTPUT_ROOT}" '
            f"--scenario {scenario_id}"
        )
        for scenario_id in REQUIRED_V12_SCENARIO_IDS
    ]
    release_asset_command = (
        'python scripts/generate_v12_manuscript_assets.py --project-root "${PROJECT_ROOT}" '
        '--output-root "${OUTPUT_ROOT}" --manuscript-dir '
        '"${PROJECT_ROOT}/jdsa_manuscript_v12_revision" --overwrite '
        '--manuscript-source "${PROJECT_ROOT}/jdsa_manuscript_v11_final/manuscript.tex" '
        '--manuscript-source "${PROJECT_ROOT}/jdsa_manuscript_v12_revision/manuscript.tex" '
        '--manuscript-source "${PROJECT_ROOT}/jdsa_manuscript_v12_revision/manuscript_marked.tex" '
        '--manuscript-source "${PROJECT_ROOT}/jdsa_manuscript_v12_revision/references.bib" '
        '--manuscript-source "${PROJECT_ROOT}/jdsa_manuscript_v12_revision/sn-jnl.cls" '
        '--manuscript-source "${PROJECT_ROOT}/jdsa_manuscript_v12_revision/sn-basic.bst" '
        '--manuscript-source "${PROJECT_ROOT}/revision_response/response_to_reviewers.tex" '
        "--test-evidence "
        '"${PROJECT_ROOT}/revision_work/revision_test_evidence/revision_test_evidence.json" '
        '--pdf-qa-report "${PROJECT_ROOT}/revision_work/pdf_qa/pdf_qa.json" '
        '--submitted-source "${PROJECT_ROOT}/jdsa_manuscript_v11_final/manuscript.tex" '
        '--revised-source "${PROJECT_ROOT}/jdsa_manuscript_v12_revision/manuscript.tex" '
        '--marked-source "${PROJECT_ROOT}/jdsa_manuscript_v12_revision/manuscript_marked.tex"'
    )
    verify_asset_command = release_asset_command.replace(
        " --overwrite ",
        " --verify-existing ",
    )
    lines = [
        f"# {revision_id} reproducibility runbook",
        "",
        "This public bundle contains aggregate and configuration evidence only; it does not contain "
        "patient- or claim-level generated tables.",
        "",
        "## Bound execution identity",
        "",
        f"- experiment commit: `{execution_identity['git_commit']}`",
        f"- experiment tree: `{execution_identity['git_tree']}`",
        f"- execution fingerprint: `{execution_identity['fingerprint_sha256']}`",
        f"- Python version: `{execution_identity['python_version']}`",
        "- required scenario count: `10`",
        "",
        "Verify the exact commit, tree, and clean execution-input scope before creating the run root:",
        "",
        "```bash",
        'test -n "${PROJECT_ROOT}"',
        f'export EXPECTED_GIT_COMMIT="{execution_identity["git_commit"]}"',
        f'export EXPECTED_GIT_TREE="{execution_identity["git_tree"]}"',
        'test "$(git -C "${PROJECT_ROOT}" rev-parse HEAD)" = "${EXPECTED_GIT_COMMIT}"',
        (
            'test "$(git -C "${PROJECT_ROOT}" rev-parse HEAD^{tree})" = '
            '"${EXPECTED_GIT_TREE}"'
        ),
        (
            "SOURCE_SCOPE=(src configs data scripts tests pyproject.toml "
            "requirements.txt requirements-dev.txt)"
        ),
        (
            'test -z "$(git -C "${PROJECT_ROOT}" status --porcelain=v1 '
            "--untracked-files=all -- "
            '"${SOURCE_SCOPE[@]}")"'
        ),
        "```",
        "",
        "## Environment",
        "",
        "```bash",
        'cd "${PROJECT_ROOT}"',
        'test -n "${VENV_DIR}"',
        'python -m venv "${VENV_DIR}"',
        'source "${VENV_DIR}/bin/activate"',
        (
            "python -m pip install "
            + " ".join(
                f'"{name}=={version}"' for name, version in build_tool_pins.items()
            )
        ),
        "python -m pip install --requirement requirements-dev.txt",
        ('python -m pip install --no-build-isolation -e "${PROJECT_ROOT}[boosting]"'),
        "python -m pip check",
        "python - <<'PY'",
        "from importlib.metadata import version",
        "from pathlib import Path",
        "import platform",
        "import re",
        "import tomllib",
        "",
        "root = Path.cwd()",
        f"expected_python = {execution_identity['python_version']!r}",
        "if platform.python_version() != expected_python:",
        "    raise SystemExit(f'Python mismatch: expected {expected_python}, observed {platform.python_version()}')",
        "declared = []",
        "for name in ('requirements.txt', 'requirements-dev.txt'):",
        "    for raw in (root / name).read_text(encoding='utf-8').splitlines():",
        "        item = raw.strip()",
        "        if item and not item.startswith(('#', '-')):",
        "            declared.append(item)",
        "project = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))",
        "declared.extend(project['project']['dependencies'])",
        "for group in ('dev', 'parquet', 'boosting'):",
        "    declared.extend(project['project']['optional-dependencies'][group])",
        "expected = {}",
        f"expected.update({build_tool_pins!r})",
        "for requirement in declared:",
        "    match = re.fullmatch(r'([A-Za-z0-9_.-]+)==([^;\\s]+)', requirement)",
        "    if match is None:",
        "        raise SystemExit(f'Declared dependency is not exactly pinned: {requirement}')",
        "    name, pinned = match.groups()",
        "    key = re.sub(r'[-_.]+', '-', name).lower()",
        "    if key in expected and expected[key] != pinned:",
        "        raise SystemExit(f'Conflicting pins for {name}: {expected[key]} and {pinned}')",
        "    expected[key] = pinned",
        "mismatches = {name: (pinned, version(name)) for name, pinned in expected.items() if version(name) != pinned}",
        "if mismatches:",
        "    raise SystemExit(f'Installed dependency versions differ from exact pins: {mismatches}')",
        "print(f'exact dependency pins verified: {len(expected)}')",
        "PY",
        "python -m pytest --version",
        "python -m ruff --version",
        "tectonic --version",
        "latexdiff --version",
        'export OUTPUT_ROOT="${PROJECT_ROOT}/outputs/revision_runs/jdsa-v12"',
        f'export REVISION_ID="{revision_id}"',
        'export RELEASE_DIR="${PROJECT_ROOT}/release/${REVISION_ID}"',
        'export RELEASE_ZIP="${PROJECT_ROOT}/release/${REVISION_ID}.zip"',
        "```",
        "",
        "## Fresh-process scenario execution",
        "",
        "Run each command in a fresh process and in the following order:",
        "",
        "```bash",
        *scenario_commands,
        "```",
        "",
        "Then execute the pure resumability check without `--scenario`:",
        "",
        "```bash",
        (
            'python scripts/run_revision_experiments.py --project-root "${PROJECT_ROOT}" '
            '--output-root "${OUTPUT_ROOT}"'
        ),
        "```",
        "",
        "The runner creates the five-seed aggregate automatically after all primary scenarios are complete.",
        "Every scenario must end with `scenario_completion.json` status `COMPLETE`; the run root must end "
        "with `orchestration_completion.json` status `COMPLETE_ALL_REQUIRED_SCENARIOS`.",
        "",
        "## Manuscript artifacts and release",
        "",
        "Bootstrap the run-bound figure/table inputs, then complete two evidence/asset passes so "
        "the final compile-input closure and caption-generation arguments are both current:",
        "",
        "```bash",
        (
            'python scripts/generate_v12_manuscript_assets.py --project-root "${PROJECT_ROOT}" '
            '--output-root "${OUTPUT_ROOT}" --manuscript-dir '
            '"${PROJECT_ROOT}/jdsa_manuscript_v12_revision" --overwrite '
            "--allow-incomplete-supporting-evidence"
        ),
        (
            "latexdiff --no-label "
            "jdsa_manuscript_v11_final/manuscript.tex "
            "jdsa_manuscript_v12_revision/manuscript.tex > "
            "jdsa_manuscript_v12_revision/manuscript_marked.tex"
        ),
        (
            'env PYTHONPATH="${PROJECT_ROOT}/src" python '
            'scripts/collect_revision_test_evidence.py --cwd "${PROJECT_ROOT}" '
            '--output-dir "${PROJECT_ROOT}/revision_work/revision_test_evidence" '
            '--execution-identity "${OUTPUT_ROOT}/execution_identity.json"'
        ),
        (
            'cp "${PROJECT_ROOT}/revision_work/revision_test_evidence/latex_compile/'
            'clean_manuscript/manuscript.pdf" '
            '"${PROJECT_ROOT}/jdsa_manuscript_v12_revision/manuscript.pdf"'
        ),
        (
            'cp "${PROJECT_ROOT}/revision_work/revision_test_evidence/latex_compile/'
            'marked_manuscript/manuscript_marked.pdf" '
            '"${PROJECT_ROOT}/jdsa_manuscript_v12_revision/manuscript_marked.pdf"'
        ),
        (
            'cp "${PROJECT_ROOT}/revision_work/revision_test_evidence/latex_compile/'
            'reviewer_response/response_to_reviewers.pdf" '
            '"${PROJECT_ROOT}/revision_response/response_to_reviewers.pdf"'
        ),
        (
            'python scripts/render_v12_pdfs_for_qa.py --project-root "${PROJECT_ROOT}" '
            '--output-dir "${PROJECT_ROOT}/revision_work/pdf_qa" '
            '--execution-identity "${OUTPUT_ROOT}/execution_identity.json"'
        ),
        "```",
        "",
        "The first PDF-QA command intentionally reports `FAIL` after rendering every page. Inspect every "
        "rendered PNG, then create `revision_work/pdf_qa/inspection_attestation.json` with schema "
        "`pdf-visual-inspection-attestation-v1` and the exact source/page/render-hash records from "
        "`pdf_qa.json`. No script may self-attest visual inspection. Then run:",
        "",
        "```bash",
        (
            'python scripts/render_v12_pdfs_for_qa.py --project-root "${PROJECT_ROOT}" '
            '--output-dir "${PROJECT_ROOT}/revision_work/pdf_qa" '
            '--execution-identity "${OUTPUT_ROOT}/execution_identity.json" '
            "--inspection-attestation "
            '"${PROJECT_ROOT}/revision_work/pdf_qa/inspection_attestation.json"'
        ),
        release_asset_command,
        (
            'env PYTHONPATH="${PROJECT_ROOT}/src" python '
            'scripts/collect_revision_test_evidence.py --cwd "${PROJECT_ROOT}" '
            '--output-dir "${PROJECT_ROOT}/revision_work/revision_test_evidence" '
            '--execution-identity "${OUTPUT_ROOT}/execution_identity.json"'
        ),
        (
            'cp "${PROJECT_ROOT}/revision_work/revision_test_evidence/latex_compile/'
            'clean_manuscript/manuscript.pdf" '
            '"${PROJECT_ROOT}/jdsa_manuscript_v12_revision/manuscript.pdf"'
        ),
        (
            'cp "${PROJECT_ROOT}/revision_work/revision_test_evidence/latex_compile/'
            'marked_manuscript/manuscript_marked.pdf" '
            '"${PROJECT_ROOT}/jdsa_manuscript_v12_revision/manuscript_marked.pdf"'
        ),
        (
            'cp "${PROJECT_ROOT}/revision_work/revision_test_evidence/latex_compile/'
            'reviewer_response/response_to_reviewers.pdf" '
            '"${PROJECT_ROOT}/revision_response/response_to_reviewers.pdf"'
        ),
        (
            'python scripts/render_v12_pdfs_for_qa.py --project-root "${PROJECT_ROOT}" '
            '--output-dir "${PROJECT_ROOT}/revision_work/pdf_qa" '
            '--execution-identity "${OUTPUT_ROOT}/execution_identity.json"'
        ),
        "```",
        "",
        "The second PDF-QA render intentionally reports `FAIL`. Inspect every final rendered page again, "
        "replace the attestation with the exact new ordered page/hash records, and require the attested "
        "QA pass before regenerating the final assets:",
        "",
        "```bash",
        (
            'python scripts/render_v12_pdfs_for_qa.py --project-root "${PROJECT_ROOT}" '
            '--output-dir "${PROJECT_ROOT}/revision_work/pdf_qa" '
            '--execution-identity "${OUTPUT_ROOT}/execution_identity.json" '
            "--inspection-attestation "
            '"${PROJECT_ROOT}/revision_work/pdf_qa/inspection_attestation.json"'
        ),
        release_asset_command,
        verify_asset_command,
        (
            'python scripts/prepare_v12_manuscript_artifacts.py --project-root "${PROJECT_ROOT}" '
            '--output-root "${OUTPUT_ROOT}" --revision-id "${REVISION_ID}" '
            '--clean-manuscript-pdf "${PROJECT_ROOT}/jdsa_manuscript_v12_revision/manuscript.pdf" '
            '--marked-manuscript-pdf "${PROJECT_ROOT}/jdsa_manuscript_v12_revision/manuscript_marked.pdf" '
            '--reviewer-response-pdf "${PROJECT_ROOT}/revision_response/response_to_reviewers.pdf" '
            '--readme "${PROJECT_ROOT}/README.md" '
            '--known-limitations "${PROJECT_ROOT}/revision_work/known_limitations.md" '
            "--manuscript-asset-manifest "
            '"${OUTPUT_ROOT}/manuscript_assets/manuscript_asset_manifest.json"'
        ),
        (
            'python scripts/build_v12_release.py --project-root "${PROJECT_ROOT}" '
            '--output-root "${OUTPUT_ROOT}" '
            '--artifact-registry "${OUTPUT_ROOT}/manuscript_artifacts/artifact_registry.json" '
            '--release-dir "${RELEASE_DIR}" --release-zip "${RELEASE_ZIP}" '
            '--revision-id "${REVISION_ID}"'
        ),
        (
            'python scripts/check_release_zip.py "${RELEASE_ZIP}" '
            '--receipt "${RELEASE_ZIP}.receipt.json" --require-double-build'
        ),
        "```",
        "",
        "The embedded transform manifest bridges the private checkpoint-bound source hashes to public, "
        "sanitized payload hashes. Host paths, row exemplars, and non-standard JSON constants are not "
        "included in the public projection.",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _generated_table_bytes(
    all_scenario_rows: list[dict[str, object]],
    comparator_rows: list[dict[str, object]],
    aggregate_rows: list[dict[str, object]],
) -> bytes:
    lines = [
        "% Generated only from hash-bound v12 run artifacts.",
        "\\begin{tabular}{lrrrrrr}",
        "Scenario & Requested & Successful & Final prevalence & PR--AUC & ROC--AUC & Brier \\\\",
        "\\hline",
    ]
    for row in all_scenario_rows:
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                _tex_escape(str(row["scenario_id"])),
                row["requested_mutation_event_count"],
                row["successful_mutation_event_count"],
                _format_number(row["final_unique_labeled_claim_prevalence"]),
                _format_number(row["pr_auc"]),
                _format_number(row["roc_auc"]),
                _format_number(row["brier_score"]),
            )
        )
    lines.extend(["\\end{tabular}", "", "\\begin{tabular}{lrrrr}"])
    lines.append("Generator & Final claims & Final prevalence & PR--AUC & ECE \\\\")
    lines.append("\\hline")
    for row in comparator_rows:
        lines.append(
            "{} & {} & {} & {} & {} \\\\".format(
                _tex_escape(str(row["comparison_role"])),
                row["final_claim_count"],
                _format_number(row["final_unique_labeled_claim_prevalence"]),
                _format_number(row["pr_auc"]),
                _format_number(row["ece"]),
            )
        )
    aggregate_by_metric = {str(row["metric"]): row for row in aggregate_rows}
    lines.extend(["\\end{tabular}", "", "\\begin{tabular}{lrr}"])
    lines.append("Primary metric & Mean & Sample SD \\\\")
    lines.append("\\hline")
    for metric in PRIMARY_AGGREGATE_METRICS:
        row = aggregate_by_metric[metric]
        lines.append(
            "{} & {} & {} \\\\".format(
                _tex_escape(metric),
                _format_number(row["mean"]),
                _format_number(row["standard_deviation"]),
            )
        )
    lines.extend(["\\end{tabular}", ""])
    return "\n".join(lines).encode("utf-8")


def _required_rate(
    payload: dict[str, object],
    name: str,
    *,
    expected_numerator: int,
    expected_denominator: int,
) -> float:
    raw = payload.get(name)
    if not isinstance(raw, dict):
        raise ValueError(f"Required prevalence/rate payload is missing: {name}")
    numerator = _required_int(raw, "numerator")
    denominator = _required_int(raw, "denominator")
    value = _required_float(raw, "value")
    if numerator != expected_numerator or denominator != expected_denominator:
        raise ValueError(f"Rate/count reconciliation mismatch: {name}")
    if denominator <= 0:
        raise ValueError(f"Rate denominator must be positive: {name}")
    expected_value = numerator / denominator
    if not math.isclose(value, expected_value, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Rate value is inconsistent with numerator/denominator: {name}"
        )
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Rate is outside [0, 1]: {name}")
    return value


def _required_int(payload: dict[str, object], name: str) -> int:
    if name not in payload:
        raise ValueError(f"Required count is missing: {name}")
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Required count is not numeric: {name}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
        raise ValueError(f"Required count is not a non-negative integer: {name}")
    return int(numeric)


def _required_float(payload: dict[str, object], name: str) -> float:
    if name not in payload:
        raise ValueError(f"Required numeric field is missing: {name}")
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Required numeric field is invalid: {name}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Required numeric field is not finite: {name}")
    return numeric


def _csv_required_float(row: dict[str, str], name: str, context: str) -> float:
    if name not in row or str(row[name]).strip() == "":
        raise ValueError(f"Required CSV metric {name} is missing: {context}")
    try:
        value = float(row[name])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Required CSV metric {name} is not numeric: {context}"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(f"Required CSV metric {name} is not finite: {context}")
    return value


def _strict_csv_int(row: dict[str, str], name: str, context: str) -> int:
    value = _csv_required_float(row, name, context)
    if value < 0 or not value.is_integer():
        raise ValueError(
            f"Required CSV field {name} is not a non-negative integer: {context}"
        )
    return int(value)


def _read_csv(path: Path) -> list[dict[str, str]]:
    _require_file(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return [dict(row) for row in reader]


def _read_json(path: Path) -> dict[str, object]:
    _require_file(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _csv_bytes(fieldnames: list[str], rows: list[dict[str, object]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=fieldnames,
        extrasaction="raise",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _json_bytes(payload: dict[str, object]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex[:8]}")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _resolve_from(root: Path, path: str | Path) -> Path:
    candidate = Path(path)
    return (candidate if candidate.is_absolute() else root / candidate).resolve()


def _require_within(path: Path, root: Path, label: str) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} must be inside the project root: {path}") from exc


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(str(path))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _format_number(value: object) -> str:
    return format(float(value), ".10g")


def _tex_escape(value: str) -> str:
    return value.replace("\\", "\\textbackslash{}").replace("_", "\\_")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--revision-id", required=True)
    parser.add_argument("--clean-manuscript-pdf", required=True)
    parser.add_argument("--marked-manuscript-pdf", required=True)
    parser.add_argument("--reviewer-response-pdf", required=True)
    parser.add_argument("--readme", required=True)
    parser.add_argument("--known-limitations", required=True)
    parser.add_argument("--manuscript-asset-manifest", required=True)
    parser.add_argument("--artifact-registry")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    registry = prepare_manuscript_artifacts(
        args.project_root,
        args.output_root,
        revision_id=args.revision_id,
        clean_manuscript_pdf=args.clean_manuscript_pdf,
        marked_manuscript_pdf=args.marked_manuscript_pdf,
        reviewer_response_pdf=args.reviewer_response_pdf,
        readme=args.readme,
        known_limitations=args.known_limitations,
        manuscript_asset_manifest=args.manuscript_asset_manifest,
        artifact_registry=args.artifact_registry,
        overwrite=args.overwrite,
    )
    print(f"artifact_registry={registry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
