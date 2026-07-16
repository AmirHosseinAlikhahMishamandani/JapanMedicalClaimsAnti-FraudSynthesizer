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
    DERIVED_MANUSCRIPT_ARTIFACT_FILES,
    MANUSCRIPT_ARTIFACT_PROVENANCE_FILE,
    MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA,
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
SCENARIO_SOURCE_DEPENDENCIES = (
    "generate/manifest.json",
    "generate/fraud_injected/fraud_prevalence_reconciliation.json",
    "model/experiment_manifest.json",
    "model/metrics_summary.csv",
    "model/top_k_metrics.csv",
)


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
        "release_readme": _resolve_from(project_root, readme),
        "known_limitations": _resolve_from(project_root, known_limitations),
    }
    for kind, path in supplied.items():
        _require_within(path, project_root, kind)
        _require_file(path)
    if supplied["release_readme"] != (project_root / "README.md").resolve():
        raise ValueError("--readme must identify the canonical project README.md")
    if supplied["known_limitations"] != (
        project_root / "revision_work" / "known_limitations.md"
    ).resolve():
        raise ValueError(
            "--known-limitations must identify revision_work/known_limitations.md"
        )
    for kind in [
        "clean_manuscript_pdf",
        "marked_manuscript_pdf",
        "reviewer_response_pdf",
    ]:
        if not supplied[kind].read_bytes().startswith(b"%PDF-"):
            raise ValueError(f"{kind} is not a PDF: {supplied[kind]}")

    execution_identity, run_ids, aggregate_manifest = _validate_completed_output_root(
        output_root
    )
    sensitivity_rows = [
        _read_scenario_row(output_root, scenario_id)
        for scenario_id in REQUIRED_SENSITIVITY_SCENARIO_IDS
    ]
    comparator_rows = []
    for scenario_id, role in zip(
        REQUIRED_COMPARATOR_SCENARIO_IDS,
        ["corrected_primary_generator", "marginal_independent_generator"],
        strict=True,
    ):
        comparator_rows.append({"comparison_role": role, **_read_scenario_row(output_root, scenario_id)})
    aggregate_rows = _read_primary_aggregate_summary(
        output_root / "aggregate_primary" / "multi_seed_summary.csv"
    )

    sensitivity_bytes = _csv_bytes(SUMMARY_COLUMNS, sensitivity_rows)
    comparator_columns = ["comparison_role", *SUMMARY_COLUMNS]
    comparator_bytes = _csv_bytes(comparator_columns, comparator_rows)
    figure_payload = {
        "schema_version": "v12-figure-source-data-v1",
        "execution_fingerprint_sha256": execution_identity["fingerprint_sha256"],
        "code_commit": execution_identity["git_commit"],
        "sensitivity_results": sensitivity_rows,
        "comparator_results": comparator_rows,
        "primary_multi_seed_summary": aggregate_rows,
    }
    figure_bytes = _json_bytes(figure_payload)
    table_bytes = _generated_table_bytes(
        sensitivity_rows, comparator_rows, aggregate_rows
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
    all_figure_dependencies = list(
        dict.fromkeys(
            [
                *sensitivity_dependencies,
                *comparator_dependencies,
                aggregate_dependency,
            ]
        )
    )
    figure_scenarios = [
        scenario_id
        for scenario_id in REQUIRED_V12_SCENARIO_IDS
        if scenario_id
        in set(REQUIRED_SENSITIVITY_SCENARIO_IDS)
        | set(REQUIRED_COMPARATOR_SCENARIO_IDS)
        | set(REQUIRED_V12_SCENARIO_IDS[:5])
    ]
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

    targets = {
        manuscript_dir / DERIVED_MANUSCRIPT_ARTIFACT_FILES[kind]: payload
        for kind, payload in derived_bytes.items()
    }
    targets[manuscript_dir / MANUSCRIPT_ARTIFACT_PROVENANCE_FILE] = provenance_bytes
    target_paths = [*targets, registry_path]
    collisions = [str(path) for path in target_paths if path.exists()]
    if collisions and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing manuscript artifacts: " + ", ".join(collisions)
        )
    manuscript_dir.mkdir(parents=True, exist_ok=True)
    for path, payload in targets.items():
        _write_bytes_atomic(path, payload)

    _validate_manuscript_artifact_provenance(
        output_root,
        execution_fingerprint=str(execution_identity["fingerprint_sha256"]),
        code_commit=str(execution_identity["git_commit"]),
        run_ids=run_ids,
        aggregate_manifest=aggregate_manifest,
    )
    registry_payload = _build_registry(
        project_root,
        output_root,
        revision_id=revision_id,
        execution_identity=execution_identity,
        run_ids=run_ids,
        aggregate_manifest=aggregate_manifest,
        supplied=supplied,
    )
    _write_bytes_atomic(registry_path, _json_bytes(registry_payload))
    return registry_path


def _validate_completed_output_root(
    output_root: Path,
) -> tuple[dict[str, object], dict[str, dict[str, str]], dict[str, object]]:
    completion = _read_json(output_root / "orchestration_completion.json")
    if completion.get("status") != "COMPLETE_ALL_REQUIRED_SCENARIOS" or completion.get(
        "missing_or_incomplete_required_scenarios"
    ) not in ([], None):
        raise ValueError("The v12 output root is not complete for all required scenarios")
    plan = _read_json(output_root / "orchestration_plan.json")
    if plan.get("all_required_scenarios") != list(REQUIRED_V12_SCENARIO_IDS):
        raise ValueError("The orchestration plan does not declare the exact v12 scenario set")
    execution_identity = _read_json(output_root / "execution_identity.json")
    fingerprint = str(execution_identity.get("fingerprint_sha256", ""))
    code_commit = str(execution_identity.get("git_commit", ""))
    if not fingerprint or not code_commit or code_commit in {"UNKNOWN", "UNAVAILABLE"}:
        raise ValueError("Execution identity lacks a usable fingerprint or code commit")
    if plan.get("execution_fingerprint_sha256") != fingerprint:
        raise ValueError("Orchestration plan and execution identity fingerprints differ")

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
    primary_roots = [output_root / scenario_id for scenario_id in REQUIRED_V12_SCENARIO_IDS[:5]]
    validate_aggregate_source_hashes(aggregate_manifest, primary_roots)
    validate_aggregate_artifacts(aggregate_manifest, aggregate_root)
    return execution_identity, run_ids, aggregate_manifest


def _read_scenario_row(output_root: Path, scenario_id: str) -> dict[str, object]:
    scenario_root = output_root / scenario_id
    generation_manifest = _read_json(scenario_root / "generate" / "manifest.json")
    experiment_manifest = _read_json(scenario_root / "model" / "experiment_manifest.json")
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
        raise ValueError(f"Requested mutation-event target is outside [0, 1]: {scenario_id}")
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
        raise ValueError(f"metrics_summary.csv must contain exactly one row: {scenario_id}")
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
        raise ValueError(f"top_k_metrics.csv must contain exactly one k=0.01 row: {scenario_id}")
    top_k = {
        name: _csv_required_float(matching_top_k[0], name, scenario_id)
        for name in TOP_K_FIELDS
    }
    if not 0.0 <= top_k["precision_at_k"] <= 1.0 or not 0.0 <= top_k[
        "recall_at_k"
    ] <= 1.0:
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
            raise ValueError("Primary multi-seed summary has an empty or duplicate metric")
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
        raise ValueError(f"Primary multi-seed summary lacks required metrics: {missing}")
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
    ) -> None:
        source = source.resolve()
        _require_within(source, project_root, kind)
        _require_file(source)
        if source in seen_sources:
            raise ValueError(f"Registry source is reused for multiple artifact kinds: {source}")
        if archive_path in seen_archives:
            raise ValueError(f"Registry archive path is duplicated: {archive_path}")
        seen_sources.add(source)
        seen_archives.add(archive_path)
        record: dict[str, object] = {
            "source": str(source),
            "archive_path": archive_path,
            "artifact_kind": kind,
            "sha256": _sha256(source),
            "size_bytes": source.stat().st_size,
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
    add(
        "code_commit",
        output_root / "execution_identity.json",
        "provenance/execution_identity.json",
    )
    manuscript_dir = output_root / "manuscript_artifacts"
    for kind, filename in DERIVED_MANUSCRIPT_ARTIFACT_FILES.items():
        add(kind, manuscript_dir / filename, f"manuscript_artifacts/{filename}")
    add(
        "artifact_provenance",
        manuscript_dir / MANUSCRIPT_ARTIFACT_PROVENANCE_FILE,
        f"manuscript_artifacts/{MANUSCRIPT_ARTIFACT_PROVENANCE_FILE}",
    )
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
    add("release_readme", supplied["release_readme"], "README.md")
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
        "schema_version": "manuscript-release-registry-v1",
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
        for relative in SCENARIO_SOURCE_DEPENDENCIES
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


def _generated_table_bytes(
    sensitivity_rows: list[dict[str, object]],
    comparator_rows: list[dict[str, object]],
    aggregate_rows: list[dict[str, object]],
) -> bytes:
    lines = [
        "% Generated only from hash-bound v12 run artifacts.",
        "\\begin{tabular}{lrrrrrr}",
        "Scenario & Requested & Successful & Final prevalence & PR--AUC & ROC--AUC & Brier \\\\",
        "\\hline",
    ]
    for row in sensitivity_rows:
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
        raise ValueError(f"Rate value is inconsistent with numerator/denominator: {name}")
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
        raise ValueError(f"Required CSV metric {name} is not numeric: {context}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Required CSV metric {name} is not finite: {context}")
    return value


def _strict_csv_int(row: dict[str, str], name: str, context: str) -> int:
    value = _csv_required_float(row, name, context)
    if value < 0 or not value.is_integer():
        raise ValueError(f"Required CSV field {name} is not a non-negative integer: {context}")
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
    temporary.write_bytes(payload)
    os.replace(temporary, path)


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
        artifact_registry=args.artifact_registry,
        overwrite=args.overwrite,
    )
    print(f"artifact_registry={registry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
