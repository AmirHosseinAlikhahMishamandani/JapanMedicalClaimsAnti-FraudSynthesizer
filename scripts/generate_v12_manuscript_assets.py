#!/usr/bin/env python3
"""Generate deterministic, provenance-bound v12 manuscript figures and tables.

This entry point intentionally consumes only aggregate or report-level artifacts.
It never reads row-level predictions, fold assignments, or claim identifiers.  The
resulting source CSVs, plots, table fragments, caption metadata, and manifest are
therefore suitable for the public reproducibility release after the release
builder's independent hygiene checks.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
import csv
from dataclasses import dataclass
from hashlib import sha256
import importlib.metadata
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from typing import Any
import zlib

_SCRIPT_STARTUP_PATH = Path(__file__).resolve()
_SCRIPT_STARTUP_BYTES = _SCRIPT_STARTUP_PATH.read_bytes()

_CACHE_ROOT = Path(tempfile.gettempdir()) / "jclaims-manuscript-render-cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pypdf import PdfReader  # noqa: E402


MANIFEST_SCHEMA = "manuscript-assets-v1"
CAPTION_SCHEMA = "manuscript-figure-caption-v1"
FORBIDDEN_EXPLAINABILITY_TERMS = (
    "fraud",
    "duplicate",
    "near_duplicate",
    "phantom",
    "collusion",
    "upcoding",
    "unbundling",
    "overprescribing",
    "excessive_testing",
    "injected",
    "injection",
    "mutation",
    "label",
    "target",
    "simulator",
    "duplicate_billing",
    "duplicate_near_claim",
    "drug_overprescribing",
    "dpc_severity_upcoding",
    "phantom_billing",
    "provider_collusion",
    "exact_duplicate",
    "same_family_duplicate",
    "adjacent_month_duplicate",
    "near_duplicate_claim",
    "higher_cost_same_family",
    "provider_level_peer_outlier",
    "excess_days_supply",
    "early_refill",
    "duplicate_therapeutic_class",
    "high_cost_substitution",
    "diagnosis_incompatible_prescribing",
    "valid_dpc_table_transition",
    "artificial_short_episode",
    "bundle_to_components",
    "shared_patient_cluster",
    "phantom_short_episode",
    "adjacent_month_duplicate_episode",
)
REQUIRED_SCENARIO_IDS = (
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
PRIMARY_SCENARIO_IDS = REQUIRED_SCENARIO_IDS[:5]
PRIMARY_SCENARIO_ID = REQUIRED_SCENARIO_IDS[0]
MARGINAL_COMPARATOR_SCENARIO_ID = "marginal_comparator_seed_202604"
LEGACY_FINAL_SCOPE = "untouched_final_temporal_interval"
PUBLIC_FINAL_SCOPE = (
    "corrected_historical_diagnostic_final_interval_previously_accessed"
)
STAGE_ORDER = ("generate", "features", "model", "report", "readiness")
SCRIPT_PROJECT_RELATIVE = "scripts/generate_v12_manuscript_assets.py"
SCRIPT_ARCHIVE_PATH = "scripts/generate_v12_manuscript_assets.py"
FIGURE_PLOT_FUNCTION_BY_ID = {
    "Fig1_pipeline_flow": "_plot_pipeline",
    "Fig2_model_comparison": "_plot_model_comparison",
    "Fig3_top1pct_amount": "_plot_top1_amount",
    "Fig4_feature_importance": "_plot_feature_importance",
    "Fig5_permutation_importance": "_plot_permutation",
    "Fig6_topk_recovery_curve": "_plot_topk",
    "Fig7_calibration_curve": "_plot_calibration",
    "Fig8_ablation": "_plot_ablation",
}
TABLE_RENDER_FUNCTION_BY_ID = {
    "Table1_fraud_accounting": "_tex_fraud",
    "Table2_scale_runtime_multiseed": "_tex_scale",
    "Table3_quantitative_validation": "_tex_validation",
    "Table4_temporal_model_evaluation": "_tex_model",
    "Table5_operational_thresholds": "_tex_operational",
    "Table6_mechanism_challenge": "_tex_mechanism",
    "Table7_sensitivity_comparator": "_tex_sensitivity",
    "Table8_temporal_ablation": "_tex_ablation",
}
ASSET_KINDS = {
    "figure_generation_script",
    "figure_source_csv",
    "figure_png",
    "figure_pdf",
    "figure_caption_metadata",
    "table_source_data",
    "table_tex",
    "manuscript_source",
    "test_evidence",
    "pdf_qa_report",
}
GENERATED_ASSET_KINDS = {
    "figure_source_csv",
    "figure_png",
    "figure_pdf",
    "figure_caption_metadata",
    "table_source_data",
    "table_tex",
}
SUPPORT_SUFFIXES = {
    "manuscript_source": {".tex", ".bib", ".cls", ".bst", ".sty", ".bbl"},
    "test_evidence": {".json", ".txt", ".xml", ".log", ".pdf"},
    "pdf_qa_report": {".json", ".md", ".png"},
}


def _external_tool_version(argv: Sequence[str]) -> str:
    try:
        completed = subprocess.run(
            list(argv),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError:
        return "UNAVAILABLE"
    lines = (completed.stdout or completed.stderr).strip().splitlines()
    return lines[0] if completed.returncode == 0 and lines else "UNAVAILABLE"


INK = "#172033"
MUTED = "#5E6A7D"
GRID = "#DCE2EA"
BLUE = "#2864A8"
BLUE_LIGHT = "#A9C9E8"
GOLD = "#D79A24"
ORANGE = "#D4662A"
OLIVE = "#687D35"
PINK = "#B6577A"
PALETTE = (BLUE, GOLD, ORANGE, OLIVE, PINK)

EXPECTED_SOURCE_COLUMNS: dict[str, tuple[str, ...]] = {
    "Fig1_pipeline_flow": (
        "stage_order",
        "stage",
        "evidence_count",
        "evidence_unit",
        "source_scope",
    ),
    "Fig2_model_comparison": (
        "model",
        "selection_metric",
        "selection_mean",
        "selection_std",
        "outer_folds",
        "mean_pr_auc",
        "std_pr_auc",
        "evaluation_scope",
    ),
    "Fig3_top1pct_amount": (
        "analysis",
        "model",
        "amount_recovered_at_1pct",
        "pr_auc",
        "evaluation_scope",
    ),
    "Fig4_feature_importance": (
        "feature",
        "importance",
        "method",
        "status",
    ),
    "Fig5_permutation_importance": (
        "feature",
        "importance",
        "importance_std",
        "n_repeats",
        "baseline_metric",
        "baseline_metric_name",
        "score_scale",
        "method",
        "evaluation_scope",
        "calibration_status",
        "baseline_reconciles_with_final_pr_auc",
    ),
    "Fig6_topk_recovery_curve": (
        "analysis",
        "model",
        "k",
        "reviewed_claims",
        "precision_at_k",
        "recall_at_k",
        "fraud_amount_recovered_at_k",
        "false_positives_at_k",
        "evaluation_scope",
    ),
    "Fig7_calibration_curve": (
        "bin",
        "mean_predicted_probability",
        "observed_fraction",
        "count",
        "evaluation_scope",
    ),
    "Fig8_ablation": (
        "ablation_group",
        "outer_folds",
        "feature_count",
        "mean_pr_auc",
        "std_pr_auc",
        "mean_amount_recovered_at_1pct",
        "std_amount_recovered_at_1pct",
        "evaluation_scope",
        "normalized_amount_recovered_at_1pct",
        "amount_delta_vs_all_features",
        "pr_auc_delta_vs_all_features",
        "normalization_denominator_value_yen",
        "normalization_denominator_metric",
        "amount_recovery_metric",
        "selection_metric",
        "selection_metric_unit",
        "score_scale",
        "raw_or_calibrated_scores",
        "method",
        "metric_fallback_permitted",
    ),
    "Table1_fraud_accounting": (
        "fraud_mechanism",
        "requested_unit_definition",
        "requested_count",
        "planned_count",
        "successful_mutation_event_count",
        "inserted_claim_count",
        "unique_affected_claim_count",
        "final_label_row_count",
        "independently_recomputed_delta_yen",
        "reconciliation_status",
    ),
    "Table2_scale_runtime_multiseed": (
        "scenario_id",
        "seed",
        "actual_patient_count",
        "actual_episode_count",
        "clean_claim_count",
        "final_claim_count",
        "scenario_total_stage_runtime_seconds",
        "scenario_published_stage_size_bytes",
        "process_lifetime_peak_memory_mb",
        "pr_auc",
        "roc_auc",
        "brier_score",
        "ece",
        "precision_at_1pct",
        "recall_at_1pct",
        "fraud_amount_recovered_at_1pct",
        "final_unique_labeled_claim_prevalence",
    ),
    "Table3_quantitative_validation": (
        "evidence_class",
        "metric_or_check",
        "dataset_scope",
        "numerator",
        "denominator",
        "value",
        "reference_source",
        "configured_threshold",
        "status",
        "warning_count",
        "failure_count",
        "expected_fraud_signal_count",
        "unjustified_failure_count",
        "rows_failed",
        "interpretation",
        "directly_targeted",
    ),
    "Table4_temporal_model_evaluation": (
        "evaluation_phase",
        "model",
        "selection_metric",
        "selection_mean",
        "selection_std",
        "outer_folds",
        "pr_auc",
        "pr_auc_std",
        "roc_auc",
        "precision",
        "recall",
        "amount_recovered_at_1pct",
        "pr_auc_ci_low",
        "pr_auc_ci_high",
        "evaluation_scope",
    ),
    "Table5_operational_thresholds": (
        "row_type",
        "strategy",
        "model",
        "review_budget",
        "reviewed_claims",
        "threshold",
        "selected_for_operation",
        "derived_on",
        "precision",
        "recall",
        "false_positives",
        "fraud_amount_recovered_yen",
        "cost_sensitive_utility_yen",
        "evaluation_scope",
    ),
    "Table6_mechanism_challenge": (
        "evidence_type",
        "label",
        "status",
        "positive_claims",
        "test_rows",
        "pr_auc",
        "roc_auc",
        "precision_at_1pct",
        "amount_recovered_at_1pct",
        "pr_auc_delta_vs_observed",
        "evaluation_scope",
    ),
    "Table7_sensitivity_comparator": (
        "scenario_id",
        "scenario_role",
        "generator_mode",
        "seed",
        "requested_mutation_event_rate",
        "realized_unique_labeled_claim_prevalence",
        "clean_claim_count",
        "final_claim_count",
        "selected_model",
        "pr_auc",
        "roc_auc",
        "brier_score",
        "ece",
        "precision",
        "recall",
        "amount_recovered_at_1pct",
        "generation_runtime_seconds",
        "evaluation_scope",
    ),
    "Table8_temporal_ablation": (
        "ablation_group",
        "outer_folds",
        "feature_count",
        "mean_pr_auc",
        "std_pr_auc",
        "mean_amount_recovered_at_1pct",
        "std_amount_recovered_at_1pct",
        "evaluation_scope",
        "normalized_amount_recovered_at_1pct",
        "amount_delta_vs_all_features",
        "pr_auc_delta_vs_all_features",
        "normalization_denominator_value_yen",
        "normalization_denominator_metric",
        "amount_recovery_metric",
        "selection_metric",
        "selection_metric_unit",
        "score_scale",
        "raw_or_calibrated_scores",
        "method",
        "metric_fallback_permitted",
    ),
}
EXPECTED_SOURCE_ROW_RANGES: dict[str, tuple[int, int]] = {
    "Fig1_pipeline_flow": (9, 9),
    "Fig2_model_comparison": (1, 9),
    "Fig3_top1pct_amount": (3, 3),
    "Fig4_feature_importance": (1, 15),
    "Fig5_permutation_importance": (1, 15),
    "Fig6_topk_recovery_curve": (18, 18),
    "Fig7_calibration_curve": (10, 10),
    "Fig8_ablation": (9, 9),
    "Table1_fraud_accounting": (9, 9),
    "Table2_scale_runtime_multiseed": (5, 5),
    "Table3_quantitative_validation": (300, 300),
    "Table4_temporal_model_evaluation": (2, 10),
    "Table5_operational_thresholds": (7, 7),
    "Table6_mechanism_challenge": (35, 35),
    "Table7_sensitivity_comparator": (10, 10),
    "Table8_temporal_ablation": (9, 9),
}
VALIDATION_TABLE_DISPLAY_LIMIT = 24
VALIDATION_TABLE_REPRESENTATIVES: tuple[tuple[str, str, str], ...] = (
    (
        "clean",
        "internal_clinical_rule_consistency",
        "age-diagnosis compatibility",
    ),
    (
        "clean",
        "directly_calibrated_external",
        "patient_age_distribution: js_divergence",
    ),
    (
        "fraud_injected",
        "directly_calibrated_external",
        "patient_age_distribution: js_divergence",
    ),
    (
        "clean",
        "indirectly_constrained_external",
        "diagnosis_chapter_distribution: js_divergence",
    ),
    (
        "fraud_injected",
        "indirectly_constrained_external",
        "diagnosis_chapter_distribution: js_divergence",
    ),
    (
        "clean",
        "synthetic_only_diagnostic",
        "procedure_longitudinal_continuity: continuity_rate",
    ),
    (
        "fraud_injected",
        "synthetic_only_diagnostic",
        "procedure_longitudinal_continuity: continuity_rate",
    ),
)


@dataclass(frozen=True)
class RunContext:
    project_root: Path
    output_root: Path
    manuscript_dir: Path
    manifest_path: Path
    execution_fingerprint: str
    code_commit: str
    run_ids: dict[str, dict[str, str]]
    aggregate_manifest: dict[str, object]
    generation_argv: list[str]
    run_dependency_snapshot: Mapping[str, RunDependencySnapshot]


@dataclass(frozen=True)
class RunDependencySnapshot:
    relative_path: str
    sha256: str
    size_bytes: int
    device: int
    inode: int
    mode: int
    modified_ns: int
    changed_ns: int


@dataclass(frozen=True)
class Payload:
    artifact_kind: str
    target: Path
    archive_path: str
    data: bytes


@dataclass(frozen=True)
class FigureBuild:
    figure_id: str
    manuscript_label: str
    stem: str
    title: str
    caption: str
    frame: pd.DataFrame
    scenario_ids: tuple[str, ...]
    dependency_paths: tuple[str, ...]
    renderer: Callable[[pd.DataFrame], Figure]


@dataclass(frozen=True)
class TableBuild:
    table_id: str
    manuscript_label: str
    stem: str
    frame: pd.DataFrame
    scenario_ids: tuple[str, ...]
    dependency_paths: tuple[str, ...]
    tex_renderer: Callable[[pd.DataFrame], str]


def _duplicate_rejecting_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"Non-finite JSON number is forbidden: {value}")


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_duplicate_rejecting_object,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid strict JSON document: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON document must contain an object: {path}")
    return payload


def _json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot_run_dependency(
    output_root: Path,
    raw_relative: str,
) -> RunDependencySnapshot:
    """Capture one regular, canonical run input without accepting a mixed-time read."""

    output_root = output_root.resolve()
    relative = _safe_relative(raw_relative, "run-source dependency")
    path = output_root / relative
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(
            f"Missing run-source dependency: {relative.as_posix()}"
        ) from exc
    if resolved != path or not resolved.is_relative_to(output_root):
        raise ValueError(
            "Run-source dependency must be a non-symlink path inside the output root: "
            f"{relative.as_posix()}"
        )
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(
            f"Run-source dependency is not a regular file: {relative.as_posix()}"
        )
    data = path.read_bytes()
    after = path.lstat()
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if identity_before != identity_after or len(data) != before.st_size:
        raise ValueError(
            f"Run-source dependency changed while it was read: {relative.as_posix()}"
        )
    return RunDependencySnapshot(
        relative_path=relative.as_posix(),
        sha256=_sha256_bytes(data),
        size_bytes=len(data),
        device=before.st_dev,
        inode=before.st_ino,
        mode=before.st_mode,
        modified_ns=before.st_mtime_ns,
        changed_ns=before.st_ctime_ns,
    )


def _snapshot_run_dependencies(
    output_root: Path,
    relative_paths: Sequence[str],
) -> dict[str, RunDependencySnapshot]:
    if not relative_paths or len(relative_paths) != len(set(relative_paths)):
        raise ValueError(
            "Canonical run-source dependency paths must be non-empty and unique"
        )
    return {
        relative: _snapshot_run_dependency(output_root, relative)
        for relative in relative_paths
    }


def _snapshot_startup_script(
    project_root: Path,
    script_path: Path,
) -> dict[str, RunDependencySnapshot]:
    if script_path.resolve() != _SCRIPT_STARTUP_PATH:
        raise ValueError(
            "Canonical generator path differs from the executing process script"
        )
    snapshot = _snapshot_run_dependencies(
        project_root,
        (SCRIPT_PROJECT_RELATIVE,),
    )
    record = snapshot[SCRIPT_PROJECT_RELATIVE]
    if record.sha256 != _sha256_bytes(
        _SCRIPT_STARTUP_BYTES
    ) or record.size_bytes != len(_SCRIPT_STARTUP_BYTES):
        raise ValueError(
            "Canonical generator bytes differ from the executing-process startup bytes"
        )
    return snapshot


def _require_run_dependencies_unchanged(
    output_root: Path,
    snapshot: Mapping[str, RunDependencySnapshot],
    context: str,
) -> None:
    if not snapshot:
        raise ValueError("Run-source dependency snapshot may not be empty")
    changed: list[str] = []
    for relative, expected in snapshot.items():
        try:
            observed = _snapshot_run_dependency(output_root, relative)
        except (OSError, ValueError) as exc:
            changed.append(f"{relative} ({exc})")
            continue
        if observed != expected:
            changed.append(relative)
    if changed:
        raise ValueError(
            f"Run-source dependencies changed {context}: " + ", ".join(changed)
        )


def _require_dependency_guards_unchanged(
    guards: Sequence[tuple[Path, Mapping[str, RunDependencySnapshot]]],
    context: str,
) -> None:
    seen: set[tuple[Path, str]] = set()
    for raw_root, snapshot in guards:
        root = raw_root.resolve()
        keys = {(root, relative) for relative in snapshot}
        if seen & keys:
            raise ValueError("Immutable dependency guards contain duplicate paths")
        seen.update(keys)
        _require_run_dependencies_unchanged(root, snapshot, context)


def _require_hex(value: object, length: int, context: str) -> str:
    normalized = str(value)
    if not re.fullmatch(rf"[0-9a-f]{{{length}}}", normalized):
        raise ValueError(f"{context} must be a lowercase {length}-character hex digest")
    return normalized


def _require_within(path: Path, root: Path, context: str) -> Path:
    path = path.resolve()
    root = root.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{context} must remain inside {root}: {path}") from exc
    return path


def _safe_relative(raw: str, context: str) -> Path:
    relative = Path(raw)
    if (
        not raw
        or relative.is_absolute()
        or ".." in relative.parts
        or "\\" in raw
        or any(part in {"", "."} for part in relative.parts)
    ):
        raise ValueError(f"Unsafe {context}: {raw!r}")
    return relative


def _read_csv(path: Path, required_columns: Iterable[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    text = path.read_text(encoding="utf-8-sig")
    header = next(csv.reader(StringIO(text)), [])
    if not header or len(header) != len(set(header)):
        raise ValueError(f"CSV has an empty or duplicate header: {path}")
    try:
        frame = pd.read_csv(StringIO(text))
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid CSV document: {path}") from exc
    if frame.empty:
        raise ValueError(f"CSV contains no data rows: {path}")
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"CSV lacks required columns {missing}: {path}")
    return frame


def _strict_float(value: object, context: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    return result


def _strict_int(value: object, context: str) -> int:
    number = _strict_float(value, context)
    if not number.is_integer():
        raise ValueError(f"{context} must be an integer")
    return int(number)


def _strict_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"Expected strict boolean, got {value!r}")


def _nonempty(value: object, context: str) -> str:
    result = str(value).strip()
    if not result:
        raise ValueError(f"{context} must be non-empty")
    return result


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    if frame.empty or frame.columns.empty:
        raise ValueError("Generated manuscript source data may not be empty")
    if len(frame.columns) != len(set(str(column) for column in frame.columns)):
        raise ValueError("Generated manuscript source data has duplicate columns")
    work = frame.copy()
    work.columns = [str(column) for column in work.columns]
    for column in work.columns:
        for value in work[column].tolist():
            if isinstance(value, str) and value == LEGACY_FINAL_SCOPE:
                raise ValueError(
                    "Generated public manuscript source data uses the superseded "
                    "campaign-wide final-scope label"
                )
            if isinstance(value, (float, np.floating)) and not math.isfinite(
                float(value)
            ):
                raise ValueError(
                    f"Generated source column {column!r} contains a non-finite number"
                )
            if isinstance(value, str) and "\x00" in value:
                raise ValueError(
                    f"Generated source column {column!r} contains a NUL byte"
                )
    work = work.where(pd.notna(work), "")
    text = work.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.12g",
    )
    return text.encode("utf-8")


def _public_evaluation_scope(value: object) -> str:
    scope = str(value)
    return PUBLIC_FINAL_SCOPE if scope == LEGACY_FINAL_SCOPE else scope


def _validate_exact_source_schema(identifier: str, frame: pd.DataFrame) -> None:
    expected = EXPECTED_SOURCE_COLUMNS.get(identifier)
    row_range = EXPECTED_SOURCE_ROW_RANGES.get(identifier)
    if expected is None or row_range is None:
        raise ValueError(f"No canonical source schema is registered for {identifier}")
    observed = tuple(str(column) for column in frame.columns)
    if observed != expected:
        raise ValueError(
            f"Canonical source schema mismatch for {identifier}: "
            f"expected={list(expected)}, observed={list(observed)}"
        )
    minimum_rows, maximum_rows = row_range
    if not minimum_rows <= len(frame) <= maximum_rows:
        raise ValueError(
            f"Canonical source row count mismatch for {identifier}: "
            f"expected={minimum_rows}..{maximum_rows}, observed={len(frame)}"
        )


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            handle.write(data)
            handle.flush()
            temporary = Path(handle.name)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _payload_matches_disk(payload: Payload) -> bool:
    return (
        payload.target.is_file()
        and payload.target.stat().st_size == len(payload.data)
        and _sha256_file(payload.target) == _sha256_bytes(payload.data)
    )


def _require_exact_file_bytes(path: Path, expected: bytes, context: str) -> None:
    """Compare a regular file without writing, normalizing, or following a leaf symlink."""

    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or non-regular {context}: {path}")
    observed = path.read_bytes()
    if observed != expected:
        raise ValueError(
            f"Existing {context} differs byte-for-byte: {path}; "
            f"expected_sha256={_sha256_bytes(expected)}, "
            f"observed_sha256={_sha256_bytes(observed)}"
        )


def _verify_existing_bundle(
    *,
    project_root: Path,
    generated_payloads: Sequence[Payload],
    read_only_payloads: Sequence[Payload],
    manifest_path: Path,
    manifest_data: bytes,
    generated_roots: Sequence[Path],
    dependency_guards: Sequence[tuple[Path, Mapping[str, RunDependencySnapshot]]] = (),
) -> None:
    """Read-only, byte-exact verification of a fully regenerated asset bundle.

    ``generated_payloads`` and ``manifest_data`` have already been regenerated in
    memory by the same strict input-validation path used for publication.  This
    function deliberately contains no directory creation, temporary files,
    replacement, metadata normalization, or other write operation.
    """

    project_root = project_root.resolve()
    manifest_path = _require_within(manifest_path, project_root, "manifest target")
    roots = tuple(
        _require_within(root, project_root, "generated asset root")
        for root in generated_roots
    )
    if not roots or len(roots) != len(set(roots)):
        raise ValueError("Generated asset roots must be non-empty and unique")
    if any(root == project_root for root in roots):
        raise ValueError("The project root cannot be treated as a generated asset root")

    ordered_payloads = sorted(
        generated_payloads,
        key=lambda payload: payload.target.relative_to(project_root).as_posix(),
    )
    expected_targets = [payload.target for payload in ordered_payloads]
    if len(expected_targets) != len(set(expected_targets)):
        raise ValueError(
            "Verified manuscript bundle contains duplicate generated targets"
        )
    outside_roots = [
        str(target)
        for target in expected_targets
        if not any(target.is_relative_to(root) for root in roots)
    ]
    if outside_roots:
        raise ValueError(
            "Generated manuscript targets fall outside their managed roots: "
            + ", ".join(outside_roots)
        )
    if manifest_path in set(expected_targets):
        raise ValueError("The manifest cannot also be a generated payload target")

    if dependency_guards:
        _require_dependency_guards_unchanged(
            dependency_guards,
            "before existing-bundle verification",
        )

    expected_managed_paths = set(expected_targets) | {manifest_path}
    managed_roots = (*roots, manifest_path.parent)
    unexpected: list[str] = []
    for root in managed_roots:
        if root.is_symlink():
            raise ValueError(f"Generated asset root may not be a symlink: {root}")
        if not root.exists():
            continue
        if not root.is_dir():
            raise ValueError(f"Generated asset root is not a directory: {root}")
        for path in root.rglob("*"):
            if path in expected_managed_paths or (
                path.is_dir() and not path.is_symlink()
            ):
                continue
            unexpected.append(str(path))
    if unexpected:
        raise ValueError(
            "Unexpected files exist in the generated manuscript bundle: "
            + ", ".join(sorted(set(unexpected)))
        )

    for payload in ordered_payloads:
        _require_exact_file_bytes(
            payload.target,
            payload.data,
            f"generated {payload.artifact_kind}",
        )
    _require_exact_file_bytes(manifest_path, manifest_data, "manuscript asset manifest")
    for payload in read_only_payloads:
        _require_exact_file_bytes(
            payload.target,
            payload.data,
            f"read-only {payload.artifact_kind}",
        )
    if dependency_guards:
        _require_dependency_guards_unchanged(
            dependency_guards,
            "during existing-bundle verification",
        )

    # Repeat the comparison after the complete walk so concurrent replacement of
    # an expected file cannot yield a successful mixed-time verification.
    for payload in ordered_payloads:
        _require_exact_file_bytes(
            payload.target,
            payload.data,
            f"generated {payload.artifact_kind}",
        )
    _require_exact_file_bytes(manifest_path, manifest_data, "manuscript asset manifest")
    for payload in read_only_payloads:
        _require_exact_file_bytes(
            payload.target,
            payload.data,
            f"read-only {payload.artifact_kind}",
        )
    if dependency_guards:
        _require_dependency_guards_unchanged(
            dependency_guards,
            "after existing-bundle verification",
        )


def _publish_bundle(
    *,
    project_root: Path,
    generated_payloads: Sequence[Payload],
    read_only_payloads: Sequence[Payload],
    manifest_path: Path,
    manifest_data: bytes,
    overwrite: bool,
    dependency_guards: Sequence[tuple[Path, Mapping[str, RunDependencySnapshot]]] = (),
) -> None:
    """Stage a complete bundle and publish it with rollback and manifest-last semantics."""

    project_root = project_root.resolve()
    manifest_path = _require_within(manifest_path, project_root, "manifest target")
    ordered_payloads = sorted(
        generated_payloads,
        key=lambda payload: payload.target.relative_to(project_root).as_posix(),
    )
    targets = [payload.target.resolve() for payload in ordered_payloads]
    targets.append(manifest_path)
    if len(targets) != len(set(targets)):
        raise ValueError("Transactional manuscript bundle contains duplicate targets")
    non_files = [str(path) for path in targets if path.exists() and not path.is_file()]
    if non_files:
        raise ValueError(
            "Manuscript asset targets must be regular files: " + ", ".join(non_files)
        )
    collisions = [str(path) for path in targets if path.exists()]
    if collisions and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing manuscript assets: " + ", ".join(collisions)
        )
    changed_inputs = [
        str(payload.target)
        for payload in read_only_payloads
        if not _payload_matches_disk(payload)
    ]
    if changed_inputs:
        raise ValueError(
            "Read-only manuscript bundle inputs changed during generation: "
            + ", ".join(changed_inputs)
        )
    if dependency_guards:
        _require_dependency_guards_unchanged(
            dependency_guards,
            "before manuscript asset publication",
        )

    staging_root = Path(
        tempfile.mkdtemp(prefix=".manuscript-assets.inprogress-", dir=project_root)
    )
    staged: list[tuple[Path, Path, bytes]] = []
    committed: list[tuple[Path, Path | None, bool]] = []
    try:
        for payload in ordered_payloads:
            relative = payload.target.relative_to(project_root)
            staged_path = staging_root / "new" / relative
            _write_bytes_atomic(staged_path, payload.data)
            if _sha256_file(staged_path) != _sha256_bytes(payload.data):
                raise ValueError(
                    f"Staged manuscript asset failed hash verification: {relative}"
                )
            staged.append((staged_path, payload.target, payload.data))
        staged_manifest = staging_root / "new-manifest.json"
        _write_bytes_atomic(staged_manifest, manifest_data)
        if _sha256_file(staged_manifest) != _sha256_bytes(manifest_data):
            raise ValueError(
                "Staged manuscript asset manifest failed hash verification"
            )
        staged.append((staged_manifest, manifest_path, manifest_data))

        for index, (staged_path, target, _data) in enumerate(staged):
            target.parent.mkdir(parents=True, exist_ok=True)
            backup: Path | None = None
            if target.exists():
                if not overwrite:
                    raise FileExistsError(
                        f"Manuscript asset target appeared during staging: {target}"
                    )
                backup = staging_root / "old" / target.relative_to(project_root)
                backup.parent.mkdir(parents=True, exist_ok=True)
                target.replace(backup)
            committed.append((target, backup, False))
            staged_path.replace(target)
            committed[-1] = (target, backup, True)

            # The manifest is deliberately the final committed file.  Recheck
            # immutable inputs immediately before publishing it.
            if index == len(staged) - 2:
                changed_inputs = [
                    str(payload.target)
                    for payload in read_only_payloads
                    if not _payload_matches_disk(payload)
                ]
                if changed_inputs:
                    raise ValueError(
                        "Read-only manuscript bundle inputs changed before manifest publication: "
                        + ", ".join(changed_inputs)
                    )
                if dependency_guards:
                    _require_dependency_guards_unchanged(
                        dependency_guards,
                        "before manuscript asset manifest publication",
                    )

        for _staged_path, target, data in staged:
            if (
                not target.is_file()
                or target.stat().st_size != len(data)
                or _sha256_file(target) != _sha256_bytes(data)
            ):
                raise ValueError(
                    f"Published manuscript asset failed hash verification: {target}"
                )
        changed_inputs = [
            str(payload.target)
            for payload in read_only_payloads
            if not _payload_matches_disk(payload)
        ]
        if changed_inputs:
            raise ValueError(
                "Read-only manuscript bundle inputs changed during publication: "
                + ", ".join(changed_inputs)
            )
        if dependency_guards:
            _require_dependency_guards_unchanged(
                dependency_guards,
                "during manuscript asset publication",
            )
    except Exception as exc:
        rollback_errors: list[str] = []
        for target, backup, installed in reversed(committed):
            try:
                if installed and target.exists():
                    target.unlink()
                if backup is not None and backup.exists():
                    backup.replace(target)
            except OSError as rollback_exc:
                rollback_errors.append(f"{target}: {rollback_exc}")
        if rollback_errors:
            raise RuntimeError(
                "Manuscript asset publication failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from exc
        raise
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def _bound_execution_fingerprint(
    execution_fingerprint: str,
    source_binding: Mapping[str, object],
) -> str:
    canonical = json.dumps(
        {
            "execution_fingerprint": execution_fingerprint,
            "source_binding": source_binding,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _scenario_execution_fingerprint(
    scenario_root: Path,
    scenario_id: str,
    execution_fingerprint: str,
) -> str:
    if scenario_id != MARGINAL_COMPARATOR_SCENARIO_ID:
        return execution_fingerprint

    reuse_path = (
        scenario_root
        / "generate"
        / "historical_generation_reuse_manifest.json"
    )
    if reuse_path.is_file():
        reuse = _read_json(reuse_path)
        expected_reuse_keys = {
            "schema_version",
            "status",
            "evidence_role",
            "source_scenario_dir",
            "source_generate_checkpoint_sha256",
            "source_scenario_completion_sha256",
            "verified_source_artifact_count",
            "source_output_hash_set_sha256",
            "copy_mode",
            "downstream_reuse_permitted",
            "rebuild_scope",
        }
        source_scenario = Path(str(reuse.get("source_scenario_dir", "")))
        sha_fields = (
            "source_generate_checkpoint_sha256",
            "source_scenario_completion_sha256",
            "source_output_hash_set_sha256",
        )
        if (
            set(reuse) != expected_reuse_keys
            or reuse.get("schema_version")
            != "historical-generation-reuse-v1"
            or reuse.get("status") != "PASS"
            or reuse.get("evidence_role")
            != "corrected_historical_diagnostic_supporting"
            or source_scenario.name != MARGINAL_COMPARATOR_SCENARIO_ID
            or any(
                re.fullmatch(r"[0-9a-f]{64}", str(reuse.get(field, "")))
                is None
                for field in sha_fields
            )
            or _strict_int(
                reuse.get("verified_source_artifact_count"),
                "historical_generation_reuse.verified_source_artifact_count",
            )
            <= 0
            or reuse.get("copy_mode") not in {"apfs_clone_copy", "copy"}
            or reuse.get("downstream_reuse_permitted") is not False
            or reuse.get("rebuild_scope")
            != (
                "features,lineage,categorical_provenance,model_selection,"
                "calibration,thresholds,final_diagnostic_evaluation,report,"
                "readiness"
            )
        ):
            raise ValueError(
                "Marginal comparator historical-generation reuse contract "
                "is incomplete or malformed"
            )
        # The current scenario was orchestrated under the corrected execution
        # identity. Its copied generation stage remains independently bound to
        # the older comparator through the hash-checked reuse manifest.
        return execution_fingerprint

    source_binding = _read_json(
        scenario_root / "generate" / "comparator_source_binding.json"
    )
    expected_binding_keys = {
        "scenario_id",
        "scenario_completion_sha256",
        "generate_checkpoint_sha256",
        "generate_tree_sha256",
        "clean_source_table_sha256",
    }
    comparator_manifest = _read_json(
        scenario_root / "generate" / "marginal_generator_manifest.json"
    )
    if (
        set(source_binding) != expected_binding_keys
        or source_binding.get("scenario_id") != PRIMARY_SCENARIO_ID
        or comparator_manifest.get("primary_source_binding") != source_binding
    ):
        raise ValueError(
            "Marginal comparator execution fingerprint lacks its exact primary-source binding"
        )
    return _bound_execution_fingerprint(execution_fingerprint, source_binding)


def _validate_scenario(
    output_root: Path,
    scenario_id: str,
    execution_fingerprint: str,
) -> dict[str, str]:
    scenario_root = output_root / scenario_id
    scenario_fingerprint = _scenario_execution_fingerprint(
        scenario_root,
        scenario_id,
        execution_fingerprint,
    )
    manifest = _read_json(scenario_root / "scenario_manifest.json")
    if manifest.get("schema_version") != "revision-orchestration-v2":
        raise ValueError(f"Unsupported scenario manifest schema: {scenario_id}")
    scenario = manifest.get("scenario")
    if not isinstance(scenario, dict) or scenario.get("scenario_id") != scenario_id:
        raise ValueError(f"Scenario identity mismatch: {scenario_id}")
    if _strict_int(scenario.get("n_patients"), f"{scenario_id}.n_patients") != 50_000:
        raise ValueError(f"Scenario patient count is not 50,000: {scenario_id}")
    if _strict_int(scenario.get("n_episodes"), f"{scenario_id}.n_episodes") != 150_000:
        raise ValueError(f"Scenario episode count is not 150,000: {scenario_id}")
    if manifest.get("stage_order") != list(STAGE_ORDER):
        raise ValueError(f"Scenario stage order mismatch: {scenario_id}")
    stage_fingerprints = manifest.get("stage_input_fingerprints")
    if not isinstance(stage_fingerprints, dict) or stage_fingerprints != {
        stage: scenario_fingerprint for stage in STAGE_ORDER
    }:
        raise ValueError(f"Scenario stage fingerprints mismatch: {scenario_id}")

    completion_path = scenario_root / "scenario_completion.json"
    completion = _read_json(completion_path)
    if (
        completion.get("scenario_id") != scenario_id
        or completion.get("status") != "COMPLETE"
        or completion.get("stages") != list(STAGE_ORDER)
        or _strict_int(completion.get("stage_count"), "scenario_completion.stage_count")
        != len(STAGE_ORDER)
    ):
        raise ValueError(f"Scenario completion is incomplete: {scenario_id}")
    declared_checkpoint_hashes = completion.get("stage_checkpoint_sha256")
    if not isinstance(declared_checkpoint_hashes, dict):
        raise ValueError(f"Scenario completion lacks checkpoint hashes: {scenario_id}")
    actual_checkpoint_hashes: dict[str, str] = {}
    for stage in STAGE_ORDER:
        checkpoint_path = scenario_root / "checkpoints" / f"{stage}.json"
        checkpoint = _read_json(checkpoint_path)
        if (
            checkpoint.get("status") != "COMPLETE"
            or checkpoint.get("input_fingerprint") != scenario_fingerprint
            or not isinstance(checkpoint.get("output_hashes"), dict)
        ):
            raise ValueError(
                f"Scenario checkpoint is not complete and bound: {scenario_id}/{stage}"
            )
        actual_checkpoint_hashes[stage] = _sha256_file(checkpoint_path)
    if actual_checkpoint_hashes != {
        str(key): str(value) for key, value in declared_checkpoint_hashes.items()
    }:
        raise ValueError(
            f"Scenario completion checkpoint hashes are stale: {scenario_id}"
        )

    generation = _read_json(scenario_root / "generate" / "manifest.json")
    experiment = _read_json(scenario_root / "model" / "experiment_manifest.json")
    generation_run_id = _nonempty(
        generation.get("run_id"), f"{scenario_id}.generation_run_id"
    )
    experiment_id = _nonempty(
        experiment.get("experiment_id"), f"{scenario_id}.experiment_id"
    )
    return {
        "generation_run_id": generation_run_id,
        "model_experiment_id": experiment_id,
    }


def _validate_run_root(
    project_root: Path,
    output_root: Path,
) -> tuple[str, str, dict[str, dict[str, str]], dict[str, object]]:
    identity = _read_json(output_root / "execution_identity.json")
    if identity.get("schema_version") != "revision-execution-identity-v2":
        raise ValueError("Execution identity must use revision-execution-identity-v2")
    fingerprint = _require_hex(
        identity.get("fingerprint_sha256"), 64, "execution fingerprint"
    )
    code_commit = _require_hex(identity.get("git_commit"), 40, "code commit")

    plan = _read_json(output_root / "orchestration_plan.json")
    if (
        plan.get("all_required_scenarios") != list(REQUIRED_SCENARIO_IDS)
        or plan.get("execution_fingerprint_sha256") != fingerprint
    ):
        raise ValueError(
            "Orchestration plan does not bind the exact ordered v12 scenario set"
        )
    completion = _read_json(output_root / "orchestration_completion.json")
    if completion.get("status") != "COMPLETE_ALL_REQUIRED_SCENARIOS" or completion.get(
        "missing_or_incomplete_required_scenarios"
    ) not in ([], None):
        raise ValueError("All ten required scenarios must be complete")

    run_ids = {
        scenario_id: _validate_scenario(output_root, scenario_id, fingerprint)
        for scenario_id in REQUIRED_SCENARIO_IDS
    }
    aggregate_root = output_root / "aggregate_primary"
    aggregate = _read_json(aggregate_root / "multi_seed_manifest.json")
    if (
        aggregate.get("schema_version") != "multi-seed-aggregate-v3"
        or aggregate.get("status") != "COMPLETE"
        or _strict_int(aggregate.get("included_seed_count"), "included_seed_count") != 5
        or _strict_int(aggregate.get("excluded_seed_count"), "excluded_seed_count") != 0
    ):
        raise ValueError("Primary multi-seed aggregate is not complete")
    source_hashes = aggregate.get("source_scenario_completion_sha256")
    if not isinstance(source_hashes, dict) or list(source_hashes) != list(
        PRIMARY_SCENARIO_IDS
    ):
        raise ValueError(
            "Primary aggregate does not bind the exact ordered primary scenarios"
        )
    for scenario_id in PRIMARY_SCENARIO_IDS:
        expected = _sha256_file(output_root / scenario_id / "scenario_completion.json")
        if source_hashes.get(scenario_id) != expected:
            raise ValueError(f"Primary aggregate source hash is stale: {scenario_id}")
    artifact_hashes = aggregate.get("artifact_sha256")
    if not isinstance(artifact_hashes, dict) or not artifact_hashes:
        raise ValueError("Primary aggregate lacks artifact hashes")
    for raw_relative, expected_hash in artifact_hashes.items():
        relative = _safe_relative(str(raw_relative), "aggregate artifact path")
        path = aggregate_root / relative
        if _sha256_file(path) != str(expected_hash):
            raise ValueError(f"Primary aggregate artifact hash is stale: {relative}")

    _require_within(output_root, project_root, "output root")
    return fingerprint, code_commit, run_ids, aggregate


def _dependency_records(
    context: RunContext,
    relative_paths: Sequence[str],
) -> dict[str, dict[str, object]]:
    if not relative_paths or len(relative_paths) != len(set(relative_paths)):
        raise ValueError("Source dependency paths must be non-empty and unique")
    records: dict[str, dict[str, object]] = {}
    aggregate_hashes = context.aggregate_manifest.get("artifact_sha256")
    if not isinstance(aggregate_hashes, dict):
        raise ValueError("Aggregate manifest lacks artifact hashes")
    for raw_relative in relative_paths:
        relative = _safe_relative(raw_relative, "source dependency")
        expected = context.run_dependency_snapshot.get(relative.as_posix())
        if expected is None:
            raise ValueError(
                f"Source dependency was not captured before asset generation: {raw_relative}"
            )
        observed = _snapshot_run_dependency(context.output_root, relative.as_posix())
        if observed != expected:
            raise ValueError(
                f"Run-source dependency changed while deriving assets: {raw_relative}"
            )
        digest = expected.sha256
        root_name = relative.parts[0]
        if root_name in REQUIRED_SCENARIO_IDS:
            if len(relative.parts) < 3 or relative.parts[1] not in STAGE_ORDER:
                raise ValueError(
                    f"Scenario dependency is not stage-bound: {raw_relative}"
                )
            stage = relative.parts[1]
            stage_relative = Path(*relative.parts[2:]).as_posix()
            checkpoint = _read_json(
                context.output_root / root_name / "checkpoints" / f"{stage}.json"
            )
            output_hashes = checkpoint.get("output_hashes")
            if (
                not isinstance(output_hashes, dict)
                or output_hashes.get(stage_relative) != digest
            ):
                raise ValueError(
                    f"Scenario dependency is not checkpoint-bound: {raw_relative}"
                )
        elif root_name == "aggregate_primary" and len(relative.parts) >= 2:
            aggregate_relative = Path(*relative.parts[1:]).as_posix()
            if aggregate_hashes.get(aggregate_relative) != digest:
                raise ValueError(
                    f"Aggregate dependency is not manifest-bound: {raw_relative}"
                )
        else:
            raise ValueError(f"Unsupported source dependency root: {raw_relative}")
        records[relative.as_posix()] = {
            "sha256": digest,
            "size_bytes": expected.size_bytes,
        }
    return records


def _dependency_scenarios(paths: Sequence[str]) -> set[str]:
    scenarios: set[str] = set()
    for raw in paths:
        root_name = Path(raw).parts[0]
        if root_name in REQUIRED_SCENARIO_IDS:
            scenarios.add(root_name)
        elif root_name == "aggregate_primary":
            scenarios.update(PRIMARY_SCENARIO_IDS)
    return scenarios


def _validate_declared_coverage(
    scenario_ids: Sequence[str], dependencies: Sequence[str]
) -> None:
    expected = {
        scenario_id
        for scenario_id in REQUIRED_SCENARIO_IDS
        if scenario_id in scenario_ids
    }
    if list(scenario_ids) != [
        scenario_id
        for scenario_id in REQUIRED_SCENARIO_IDS
        if scenario_id in scenario_ids
    ]:
        raise ValueError("Scenario coverage is not in canonical order")
    if expected != _dependency_scenarios(dependencies):
        raise ValueError(
            "Declared scenario coverage does not match run-bound source dependencies: "
            f"declared={sorted(expected)}, dependencies={sorted(_dependency_scenarios(dependencies))}"
        )


def _scenario_run_ids(
    context: RunContext,
    scenario_ids: Sequence[str],
) -> dict[str, dict[str, str]]:
    return {scenario_id: context.run_ids[scenario_id] for scenario_id in scenario_ids}


def _path(context: RunContext, relative: str) -> Path:
    return context.output_root / _safe_relative(relative, "run artifact path")


def _numeric_column(frame: pd.DataFrame, column: str, context: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{context}.{column} contains missing or non-finite values")
    return values.astype(float)


def _reject_forbidden_explainability_labels(
    values: pd.Series,
    context: str,
) -> None:
    normalized_terms = {
        re.sub(r"[^0-9a-z]+", "_", value.lower()).strip("_")
        for value in FORBIDDEN_EXPLAINABILITY_TERMS
    }
    blocked = []
    for raw_value in values.astype(str):
        normalized = re.sub(
            r"[^0-9a-z]+", "_", raw_value.lower()
        ).strip("_")
        if any(
            re.search(
                rf"(?:^|_){re.escape(term)}(?:_|$)",
                normalized,
            )
            for term in normalized_terms
        ):
            blocked.append(raw_value)
    if blocked:
        raise ValueError(
            f"{context} contains fraud/simulator descriptors: {blocked[:10]}"
        )


def _primary_relative(relative: str) -> str:
    return f"{PRIMARY_SCENARIO_ID}/{relative}"


def _primary_protocol_dependencies() -> tuple[str, ...]:
    return (
        _primary_relative("model/experiment_manifest.json"),
        _primary_relative("model/frozen_policy.json"),
        _primary_relative("model/final_test_access.json"),
    )


def _validate_final_test_access(
    context: RunContext,
    scenario_id: str = PRIMARY_SCENARIO_ID,
) -> dict[str, object]:
    access_path = _path(context, f"{scenario_id}/model/final_test_access.json")
    access = _read_json(access_path)
    if any(
        [
            access.get("schema_version") != "final-test-access-ledger-v2",
            access.get("protocol_version") != "v12_frozen_temporal",
            access.get("status") != "FINAL_TEST_EVALUATED_ONCE",
            _strict_int(access.get("access_limit"), f"{scenario_id}.access_limit") != 1,
            _strict_int(access.get("access_count"), f"{scenario_id}.access_count") != 1,
            not str(access.get("evaluation_completed_at", "")),
        ]
    ):
        raise ValueError(
            f"Final-test access ledger is not a single completed access: {scenario_id}"
        )
    experiment = _read_json(
        _path(context, f"{scenario_id}/model/experiment_manifest.json")
    )
    if any(
        [
            experiment.get("protocol_version") != "v12_frozen_temporal",
            _strict_int(
                experiment.get("final_test_access_count"),
                f"{scenario_id}.experiment final access count",
            )
            != 1,
            experiment.get("final_test_evaluation_scope")
            != "untouched_final_temporal_interval",
            experiment.get("final_test_access_sha256") != _sha256_file(access_path),
        ]
    ):
        raise ValueError(
            "Experiment manifest does not bind one run-scoped post-freeze "
            f"final-test access: {scenario_id}"
        )
    return access


def _primary_frozen_protocol(
    context: RunContext,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    experiment_path = _path(
        context, _primary_relative("model/experiment_manifest.json")
    )
    frozen_path = _path(context, _primary_relative("model/frozen_policy.json"))
    experiment = _read_json(experiment_path)
    frozen = _read_json(frozen_path)
    access = _validate_final_test_access(context)
    config = frozen.get("resolved_ml_config")
    if not isinstance(config, dict):
        raise ValueError("Frozen policy lacks the resolved ML configuration")
    if any(
        [
            frozen.get("protocol_version") != "v12_frozen_temporal",
            access.get("freeze_sha256") != _sha256_file(frozen_path),
            experiment.get("freeze_sha256") != _sha256_file(frozen_path),
            config.get("outer_strategy") != "temporal_blocked",
            _strict_int(config.get("outer_folds"), "frozen outer_folds") != 5,
            config.get("inner_strategy") != "temporal_blocked",
            config.get("calibration_enabled") is not True,
            config.get("calibration_method") != "platt",
            config.get("threshold_strategy") != "cost_sensitive",
            _strict_int(config.get("final_test_access_limit"), "frozen access limit")
            != 1,
            frozen.get("calibration_status") != "CALIBRATED",
            "pre-final calibration interval"
            not in str(frozen.get("calibration_reason", "")),
            frozen.get("stable_tie_breaker") != "claim_id",
        ]
    ):
        raise ValueError(
            "Frozen primary protocol does not substantiate manuscript semantics"
        )
    return experiment, frozen, access


def _build_pipeline_source(context: RunContext) -> pd.DataFrame:
    generation = _read_json(_path(context, _primary_relative("generate/manifest.json")))
    experiment = _read_json(
        _path(context, _primary_relative("model/experiment_manifest.json"))
    )
    access = _validate_final_test_access(context)
    reconciliation = _read_json(
        _path(
            context,
            _primary_relative(
                "generate/fraud_injected/fraud_prevalence_reconciliation.json"
            ),
        )
    )
    quantitative_validation = _build_validation_table_source(context)
    validation_scope_counts = {
        str(scope): int(count)
        for scope, count in quantitative_validation[
            "dataset_scope"
        ].value_counts().items()
    }
    internal_reconciliation_privacy = quantitative_validation[
        quantitative_validation["evidence_class"].astype(str).map(
            lambda value: value.startswith("internal_")
            or value
            in {
                "fraud_plan_mutation_reconciliation",
                "privacy_release_governance",
            }
        )
    ]
    if (
        validation_scope_counts != {"fraud_injected": 160, "clean": 140}
        or len(quantitative_validation) != 300
        or len(internal_reconciliation_privacy) != 136
    ):
        raise ValueError(
            "Pipeline validation counts must be 300 total (140 clean and "
            "160 injected), including the exact 136-row "
            "internal/reconciliation/privacy subset"
        )
    table_rows = generation.get("table_rows")
    target_rows = generation.get("target_table_rows")
    if not isinstance(table_rows, dict) or not isinstance(target_rows, dict):
        raise ValueError(
            "Generation manifest lacks clean/injected table row inventories"
        )
    model_list = experiment.get("model_list")
    if not isinstance(model_list, list) or not model_list:
        raise ValueError("Experiment manifest lacks the candidate model list")
    rows = [
        (1, "Patients", table_rows.get("patients"), "rows", "clean generation"),
        (2, "Episodes", table_rows.get("episodes"), "rows", "clean generation"),
        (3, "Clean claims", table_rows.get("claims"), "rows", "clean generation"),
        (4, "Injected claims", target_rows.get("claims"), "rows", "fraud-injected"),
        (
            5,
            "Fraud mechanisms",
            len(reconciliation.get("by_mechanism", [])),
            "configured mechanisms",
            "fraud accounting",
        ),
        (
            6,
            "Corrected features",
            experiment.get("feature_count"),
            "features",
            "model input",
        ),
        (7, "Candidate models", len(model_list), "models", "nested temporal CV"),
        (
            8,
            "Quantitative checks",
            len(quantitative_validation),
            "validation rows",
            "140 clean + 160 injected; 136 internal/governance",
        ),
        (
            9,
            "Frozen final model",
            _strict_int(access.get("access_count"), "final-test access count"),
            "run-scoped post-freeze evaluation",
            "final interval",
        ),
    ]
    result = pd.DataFrame(
        rows,
        columns=[
            "stage_order",
            "stage",
            "evidence_count",
            "evidence_unit",
            "source_scope",
        ],
    )
    _numeric_column(result, "stage_order", "pipeline source")
    counts = _numeric_column(result, "evidence_count", "pipeline source")
    if (counts < 0).any():
        raise ValueError("Pipeline source contains a negative evidence count")
    return result


def _build_model_comparison_source(context: RunContext) -> pd.DataFrame:
    experiment, frozen, _ = _primary_frozen_protocol(context)
    frame = _read_csv(
        _path(context, _primary_relative("report/model_comparison.csv")),
        {
            "model",
            "selection_metric",
            "selection_mean",
            "selection_std",
            "outer_folds",
            "mean_pr_auc",
            "std_pr_auc",
            "selection_objective_requested",
            "evaluation_scope",
        },
    ).copy()
    for column in [
        "selection_mean",
        "selection_std",
        "outer_folds",
        "mean_pr_auc",
        "std_pr_auc",
    ]:
        frame[column] = _numeric_column(frame, column, "model comparison")
    if frame["model"].astype(str).duplicated().any():
        raise ValueError("Model comparison contains duplicate model rows")
    expected_models = experiment.get("model_list")
    skipped_models = experiment.get("skipped_models")
    if not isinstance(expected_models, list) or not isinstance(skipped_models, list):
        raise ValueError("Experiment manifest lacks model-list/skip provenance")
    expected_ran = set(str(value) for value in expected_models) - set(
        str(value) for value in skipped_models
    )
    config = frozen.get("resolved_ml_config")
    assert isinstance(config, dict)
    if any(
        [
            set(frame["model"].astype(str)) != expected_ran,
            set(frame["selection_metric"].astype(str))
            != {"fraud_amount_recovered_at_1pct"},
            set(
                frame.get("selection_objective_requested", pd.Series(dtype=str)).astype(
                    str
                )
            )
            != {"fraud_amount_recovered_at_1pct"},
            set(frame["evaluation_scope"].astype(str))
            != {"development_nested_temporal_cv"},
            set(frame["outer_folds"].astype(int)) != {int(config["outer_folds"])},
        ]
    ):
        raise ValueError(
            "Model comparison does not match the frozen nested-temporal protocol"
        )
    return frame[
        [
            "model",
            "selection_metric",
            "selection_mean",
            "selection_std",
            "outer_folds",
            "mean_pr_auc",
            "std_pr_auc",
            "evaluation_scope",
        ]
    ].sort_values(["selection_mean", "model"], ascending=[False, True], kind="stable")


def _build_top1_amount_source(context: RunContext) -> pd.DataFrame:
    experiment, frozen, _ = _primary_frozen_protocol(context)
    selected = _read_csv(
        _path(context, _primary_relative("report/metrics_summary.csv")),
        {
            "model",
            "amount_recovered_at_1pct",
            "pr_auc",
            "evaluation_scope",
            "selection_source",
            "calibration_source",
            "threshold_source",
        },
    )
    if len(selected) != 1:
        raise ValueError("Selected-model metrics must contain exactly one row")
    blind = _read_csv(
        _path(context, _primary_relative("report/amount_blind_metrics.csv")),
        {
            "model",
            "amount_recovered_at_1pct",
            "pr_auc",
            "evaluation_scope",
            "evaluation",
            "used_for_model_selection",
        },
    )
    if len(blind) != 1:
        raise ValueError("Amount-blind metrics must contain exactly one row")
    comparator = _read_csv(
        _path(
            context, _primary_relative("report/final_selected_vs_simple_comparator.csv")
        ),
        {
            "model",
            "amount_recovered_at_1pct",
            "pr_auc",
            "evaluation_scope",
            "selection_source",
        },
    )
    simple = comparator.loc[
        comparator["model"].astype(str).eq("AuditableRuleComparator")
    ]
    if len(simple) != 1:
        raise ValueError(
            "Comparator result lacks exactly one AuditableRuleComparator row"
        )
    selected_row = selected.iloc[0]
    blind_row = blind.iloc[0]
    simple_row = simple.iloc[0]
    if any(
        [
            str(selected_row["model"]) != str(experiment.get("best_model")),
            str(selected_row["evaluation_scope"])
            != "untouched_final_temporal_interval",
            str(selected_row["selection_source"]) != "development_nested_temporal_cv",
            str(selected_row["calibration_source"]) != "pre_final_calibration_interval",
            str(selected_row["threshold_source"]) != "pre_final_calibration_interval",
            str(blind_row["evaluation_scope"]) != "untouched_final_temporal_interval",
            str(blind_row["evaluation"])
            != "amount_blind_same_family_same_hyperparameters",
            str(blind_row["used_for_model_selection"]).lower() != "false",
            frozen.get("amount_blind_calibration_status") != "CALIBRATED",
            str(simple_row["evaluation_scope"]) != "untouched_final_temporal_interval",
            str(simple_row["selection_source"]) != "predeclared_label_free_comparator",
        ]
    ):
        raise ValueError(
            "Top-1% analysis rows do not match their declared final-test semantics"
        )
    rows = [
        {
            "analysis": "Selected ML model",
            "model": str(selected.iloc[0]["model"]),
            "amount_recovered_at_1pct": _strict_float(
                selected.iloc[0]["amount_recovered_at_1pct"], "selected amount"
            ),
            "pr_auc": _strict_float(selected.iloc[0]["pr_auc"], "selected pr_auc"),
            "evaluation_scope": _public_evaluation_scope(
                selected.iloc[0]["evaluation_scope"]
            ),
        },
        {
            "analysis": "Amount-blind same-family model",
            "model": str(blind.iloc[0]["model"]),
            "amount_recovered_at_1pct": _strict_float(
                blind.iloc[0]["amount_recovered_at_1pct"], "amount-blind amount"
            ),
            "pr_auc": _strict_float(blind.iloc[0]["pr_auc"], "amount-blind pr_auc"),
            "evaluation_scope": _public_evaluation_scope(
                blind.iloc[0]["evaluation_scope"]
            ),
        },
        {
            "analysis": "Auditable rule comparator",
            "model": str(simple.iloc[0]["model"]),
            "amount_recovered_at_1pct": _strict_float(
                simple.iloc[0]["amount_recovered_at_1pct"], "comparator amount"
            ),
            "pr_auc": _strict_float(simple.iloc[0]["pr_auc"], "comparator pr_auc"),
            "evaluation_scope": _public_evaluation_scope(
                simple.iloc[0]["evaluation_scope"]
            ),
        },
    ]
    return pd.DataFrame(rows)


def _build_feature_importance_source(context: RunContext) -> pd.DataFrame:
    columns = ["feature", "importance", "method", "status"]
    frame = _read_csv(
        _path(context, _primary_relative("report/model_feature_importance.csv")),
        columns,
    )[columns].copy()
    frame = frame.loc[frame["status"].astype(str).eq("AVAILABLE")]
    frame["importance"] = _numeric_column(frame, "importance", "feature importance")
    if frame.empty or (frame["importance"] < 0).any():
        raise ValueError("Fitted-model feature attribution is empty or negative")
    methods = set(frame["method"].astype(str))
    supported_methods = {
        "native_feature_importance",
        "absolute_model_coefficient",
    }
    if len(methods) != 1:
        raise ValueError("Feature attribution mixes fitted-model methods")
    if not methods.issubset(supported_methods):
        raise ValueError("Feature attribution uses an unsupported fitted-model method")
    if frame["feature"].astype(str).duplicated().any():
        raise ValueError("Feature attribution repeats transformed feature names")
    transformed = _read_csv(
        _path(
            context,
            _primary_relative(
                "model/fitted_transformed_feature_audit.csv"
            ),
        ),
        {
            "transformed_feature_name",
            "field_or_value_leakage_scan_status",
            "final_disposition",
        },
    )
    if (
        transformed.empty
        or transformed["transformed_feature_name"].astype(str).duplicated().any()
        or not transformed[
            "field_or_value_leakage_scan_status"
        ]
        .astype(str)
        .eq("PASS")
        .all()
        or not transformed["final_disposition"]
        .astype(str)
        .eq("MODEL_VISIBLE")
        .all()
        or set(frame["feature"].astype(str))
        != set(transformed["transformed_feature_name"].astype(str))
    ):
        raise ValueError(
            "Feature attribution does not exactly match the leakage-safe fitted "
            "preprocessing output."
        )
    _reject_forbidden_explainability_labels(
        frame["feature"],
        "fitted-model feature attribution",
    )
    return frame.sort_values(
        ["importance", "feature"], ascending=[False, True], kind="stable"
    ).head(15)


def _build_permutation_source(context: RunContext) -> pd.DataFrame:
    _, frozen, _ = _primary_frozen_protocol(context)
    columns = [
        "feature",
        "importance",
        "importance_std",
        "n_repeats",
        "baseline_metric",
        "baseline_metric_name",
        "score_scale",
        "method",
        "evaluation_scope",
        "calibration_status",
        "baseline_reconciles_with_final_pr_auc",
    ]
    frame = _read_csv(
        _path(context, _primary_relative("report/permutation_importance.csv")),
        columns,
    )[columns].copy()
    for column in ["importance", "importance_std", "n_repeats", "baseline_metric"]:
        frame[column] = _numeric_column(frame, column, "permutation importance")
    if (frame["importance_std"] < 0).any() or frame["feature"].astype(
        str
    ).duplicated().any():
        raise ValueError(
            "Permutation importance contains invalid uncertainty or duplicate features"
        )
    config = frozen.get("resolved_ml_config")
    assert isinstance(config, dict)
    if any(
        [
            set(frame["method"].astype(str)) != {"repeated_permutation_pr_auc_delta"},
            set(frame["baseline_metric_name"].astype(str))
            != {"sklearn_average_precision_score"},
            set(frame["score_scale"].astype(str))
            != {"frozen_calibrated_probability"},
            set(frame["evaluation_scope"].astype(str))
            != {"untouched_final_temporal_interval"},
            set(frame["n_repeats"].astype(int)) != {int(config["permutation_repeats"])},
            not frame["baseline_metric"].between(0, 1).all(),
            not frame["baseline_reconciles_with_final_pr_auc"]
            .map(_strict_bool)
            .all(),
        ]
    ):
        raise ValueError(
            "Permutation importance does not match the frozen final-test protocol"
        )
    final_metrics = _read_csv(
        _path(context, _primary_relative("report/metrics_summary.csv")),
        {"pr_auc"},
    )
    if len(final_metrics) != 1 or not np.allclose(
        frame["baseline_metric"],
        _strict_float(
            final_metrics.iloc[0]["pr_auc"],
            "permutation baseline final PR AUC",
        ),
        rtol=0.0,
        atol=1e-15,
    ):
        raise ValueError(
            "Calibrated permutation baseline does not reconcile with final PR AUC."
        )
    _reject_forbidden_explainability_labels(
        frame["feature"],
        "repeated permutation importance",
    )
    frame["evaluation_scope"] = frame["evaluation_scope"].map(
        _public_evaluation_scope
    )
    return frame.sort_values(
        ["importance", "feature"], ascending=[False, True], kind="stable"
    ).head(15)


def _build_topk_source(context: RunContext) -> pd.DataFrame:
    _, frozen, _ = _primary_frozen_protocol(context)
    config = frozen.get("resolved_ml_config")
    assert isinstance(config, dict)
    expected_k = [float(value) for value in config.get("top_k_values", [])]
    if not expected_k:
        raise ValueError("Frozen protocol lacks predeclared top-k review budgets")
    specifications = [
        ("Selected ML model", "report/top_k_metrics.csv"),
        ("Amount-blind same-family model", "report/amount_blind_top_k_metrics.csv"),
        ("Auditable rule comparator", "report/simple_rule_top_k_metrics.csv"),
    ]
    frames: list[pd.DataFrame] = []
    for analysis, relative in specifications:
        frame = _read_csv(
            _path(context, _primary_relative(relative)),
            {
                "model",
                "k",
                "reviewed_claims",
                "precision_at_k",
                "recall_at_k",
                "fraud_amount_recovered_at_k",
                "false_positives_at_k",
            },
        ).copy()
        for column in [
            "k",
            "reviewed_claims",
            "precision_at_k",
            "recall_at_k",
            "fraud_amount_recovered_at_k",
            "false_positives_at_k",
        ]:
            frame[column] = _numeric_column(frame, column, f"top-k {analysis}")
        if (
            frame["k"].duplicated().any()
            or not frame["k"].between(0, 1, inclusive="right").all()
        ):
            raise ValueError(f"Top-k review budgets are invalid for {analysis}")
        observed_k = frame.sort_values("k", kind="stable")["k"].astype(float).tolist()
        if observed_k != sorted(expected_k):
            raise ValueError(
                f"Top-k review budgets differ from the frozen policy for {analysis}"
            )
        if "evaluation_scope" in frame.columns:
            evaluation_scope = frame["evaluation_scope"].fillna("").astype(str)
        elif "evaluation" in frame.columns:
            evaluation_scope = frame["evaluation"].fillna("").astype(str)
        else:
            raise ValueError(f"Top-k result lacks an evaluation scope for {analysis}")
        if evaluation_scope.str.strip().eq("").any():
            raise ValueError(
                f"Top-k result has an empty evaluation scope for {analysis}"
            )
        if analysis == "Amount-blind same-family model":
            if set(evaluation_scope) != {
                "amount_blind_same_family_same_hyperparameters"
            }:
                raise ValueError(
                    "Amount-blind top-k rows do not declare the same-family analysis"
                )
            evaluation_scope = pd.Series(
                "untouched_final_temporal_interval", index=frame.index, dtype=str
            )
        elif set(evaluation_scope) != {"untouched_final_temporal_interval"}:
            raise ValueError(
                f"Top-k result is not final-interval evidence for {analysis}"
            )
        if "tie_breaker" in frame.columns and set(frame["tie_breaker"].astype(str)) != {
            str(frozen.get("stable_tie_breaker"))
        }:
            raise ValueError(
                f"Top-k tie breaker differs from the frozen policy for {analysis}"
            )
        frame["evaluation_scope"] = evaluation_scope.map(_public_evaluation_scope)
        frame.insert(0, "analysis", analysis)
        frames.append(
            frame[
                [
                    "analysis",
                    "model",
                    "k",
                    "reviewed_claims",
                    "precision_at_k",
                    "recall_at_k",
                    "fraud_amount_recovered_at_k",
                    "false_positives_at_k",
                    "evaluation_scope",
                ]
            ]
        )
    return pd.concat(frames, ignore_index=True, sort=False).sort_values(
        ["analysis", "k"], kind="stable"
    )


def _build_calibration_source(context: RunContext) -> pd.DataFrame:
    _, frozen, _ = _primary_frozen_protocol(context)
    columns = [
        "bin",
        "mean_predicted_probability",
        "observed_fraction",
        "count",
        "evaluation_scope",
    ]
    frame = _read_csv(
        _path(context, _primary_relative("report/calibration_curve.csv")),
        columns,
    )[columns].copy()
    for column in ["mean_predicted_probability", "observed_fraction", "count"]:
        frame[column] = _numeric_column(frame, column, "calibration curve")
    if (
        not frame["mean_predicted_probability"].between(0, 1).all()
        or not frame["observed_fraction"].between(0, 1).all()
        or (frame["count"] <= 0).any()
    ):
        raise ValueError(
            "Calibration curve contains invalid probabilities or bin counts"
        )
    if set(frame["evaluation_scope"].astype(str)) != {
        "untouched_final_temporal_interval"
    }:
        raise ValueError(
            "Calibration curve is not declared corrected historical "
            "final-interval evidence"
        )
    if any(
        [
            frozen.get("calibration_method") != "platt",
            frozen.get("calibration_status") != "CALIBRATED",
            "pre-final calibration interval"
            not in str(frozen.get("calibration_reason", "")),
        ]
    ):
        raise ValueError(
            "Calibration curve lacks pre-final frozen calibration provenance"
        )
    frame["evaluation_scope"] = frame["evaluation_scope"].map(
        _public_evaluation_scope
    )
    return frame.sort_values("mean_predicted_probability", kind="stable")


def _build_ablation_source(context: RunContext) -> pd.DataFrame:
    _, frozen, _ = _primary_frozen_protocol(context)
    frame = _read_csv(
        _path(context, _primary_relative("report/ablation_metrics.csv")),
        {
            "ablation_group",
            "outer_fold",
            "feature_count",
            "evaluation_scope",
            "pr_auc",
            "amount_recovered_at_1pct",
            "fraud_amount_recovered_at_1pct",
        },
    ).copy()
    for column in [
        "outer_fold",
        "feature_count",
        "pr_auc",
        "amount_recovered_at_1pct",
        "fraud_amount_recovered_at_1pct",
    ]:
        frame[column] = _numeric_column(frame, column, "ablation metrics")
    if not np.allclose(
        frame["amount_recovered_at_1pct"],
        frame["fraud_amount_recovered_at_1pct"],
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "Ablation amount recovery does not reconcile with the exact top-1% "
            "metric."
        )
    if frame.duplicated(["ablation_group", "outer_fold"]).any():
        raise ValueError("Ablation metrics repeat a group/fold pair")
    config = frozen.get("resolved_ml_config")
    assert isinstance(config, dict)
    selection_metric = str(config.get("selection_objective", ""))
    selection_unit = str(frozen.get("selection_metric_unit", ""))
    plan = frozen.get("declared_ablation_plan")
    if (
        selection_metric != "fraud_amount_recovered_at_1pct"
        or selection_unit != "JPY"
        or not isinstance(plan, dict)
        or plan.get("declared_before_final_test_access") is not True
        or plan.get("executed_before_final_test_access") is not True
        or plan.get("selection_metric") != selection_metric
        or plan.get("selection_metric_unit") != selection_unit
    ):
        raise ValueError(
            "Ablation does not use the requested exact amount-recovery metric "
            "under the pre-final frozen plan."
        )
    expected_ablation_folds = _strict_int(
        config.get("ablation_outer_folds"), "frozen ablation outer folds"
    )
    rows: list[dict[str, object]] = []
    for group_name, group in frame.groupby("ablation_group", sort=True):
        feature_counts = sorted(set(int(value) for value in group["feature_count"]))
        scopes = sorted(set(str(value) for value in group["evaluation_scope"]))
        if len(feature_counts) != 1 or scopes != ["development_temporal_outer_fold"]:
            raise ValueError(
                f"Ablation group has inconsistent feature count/scope: {group_name}"
            )
        if int(group["outer_fold"].nunique()) != expected_ablation_folds:
            raise ValueError(
                f"Ablation group lacks the frozen temporal folds: {group_name}"
            )
        rows.append(
            {
                "ablation_group": str(group_name),
                "outer_folds": int(group["outer_fold"].nunique()),
                "feature_count": feature_counts[0],
                "mean_pr_auc": float(group["pr_auc"].mean()),
                "std_pr_auc": float(group["pr_auc"].std(ddof=1)),
                "mean_amount_recovered_at_1pct": float(
                    group["amount_recovered_at_1pct"].mean()
                ),
                "std_amount_recovered_at_1pct": float(
                    group["amount_recovered_at_1pct"].std(ddof=1)
                ),
                "evaluation_scope": "development_temporal_outer_folds",
            }
        )
    result = pd.DataFrame(rows)
    baseline = result.loc[result["ablation_group"].eq("all_features")]
    if len(baseline) != 1:
        raise ValueError("Ablation results lack exactly one all_features aggregate")
    baseline_amount = _strict_float(
        baseline.iloc[0]["mean_amount_recovered_at_1pct"], "ablation baseline amount"
    )
    if baseline_amount <= 0:
        raise ValueError("Ablation baseline amount must be positive")
    result["normalized_amount_recovered_at_1pct"] = (
        result["mean_amount_recovered_at_1pct"] / baseline_amount
    )
    result["amount_delta_vs_all_features"] = (
        result["mean_amount_recovered_at_1pct"] - baseline_amount
    )
    baseline_pr_auc = _strict_float(
        baseline.iloc[0]["mean_pr_auc"], "ablation baseline PR AUC"
    )
    result["pr_auc_delta_vs_all_features"] = result["mean_pr_auc"] - baseline_pr_auc
    result["normalization_denominator_value_yen"] = baseline_amount
    result["normalization_denominator_metric"] = (
        "all_features_mean_fraud_amount_recovered_at_1pct_yen"
    )
    result["amount_recovery_metric"] = (
        "exact_fraud_amount_recovered_at_1pct"
    )
    result["selection_metric"] = selection_metric
    result["selection_metric_unit"] = selection_unit
    result["score_scale"] = "raw_model_probability"
    result["raw_or_calibrated_scores"] = "raw"
    result["method"] = (
        "pre_final_temporal_development_feature_family_retraining"
    )
    result["metric_fallback_permitted"] = False
    order = {"all_features": 0}
    result["_order"] = result["ablation_group"].map(order).fillna(1)
    return result.sort_values(
        ["_order", "normalized_amount_recovered_at_1pct", "ablation_group"],
        ascending=[True, False, True],
        kind="stable",
    ).drop(columns="_order")


def _build_fraud_table_source(context: RunContext) -> pd.DataFrame:
    frame = _read_csv(
        _path(
            context, _primary_relative("generate/fraud_mechanism_reconciliation.csv")
        ),
        {
            "fraud_mechanism",
            "requested_unit_definition",
            "requested_count",
            "planned_count",
            "successful_mutation_event_count",
            "inserted_claim_count",
            "unique_affected_claim_count",
            "final_label_row_count",
            "independently_recomputed_delta_yen",
            "reconciliation_status",
        },
    ).copy()
    numeric = [
        "requested_count",
        "planned_count",
        "successful_mutation_event_count",
        "inserted_claim_count",
        "unique_affected_claim_count",
        "final_label_row_count",
        "independently_recomputed_delta_yen",
    ]
    for column in numeric:
        frame[column] = _numeric_column(frame, column, "fraud reconciliation")
    if not frame["reconciliation_status"].astype(str).eq("PASS").all():
        raise ValueError("Fraud reconciliation contains a non-PASS mechanism")
    return frame[
        [
            "fraud_mechanism",
            "requested_unit_definition",
            *numeric,
            "reconciliation_status",
        ]
    ].sort_values("fraud_mechanism", kind="stable")


def _build_scale_table_source(context: RunContext) -> pd.DataFrame:
    columns = [
        "scenario_id",
        "seed",
        "actual_patient_count",
        "actual_episode_count",
        "clean_claim_count",
        "final_claim_count",
        "scenario_total_stage_runtime_seconds",
        "scenario_published_stage_size_bytes",
        "process_lifetime_peak_memory_mb",
        "pr_auc",
        "roc_auc",
        "brier_score",
        "ece",
        "precision_at_1pct",
        "recall_at_1pct",
        "fraud_amount_recovered_at_1pct",
        "final_unique_labeled_claim_prevalence",
    ]
    frame = _read_csv(
        _path(context, "aggregate_primary/multi_seed_values.csv"),
        columns,
    )[columns].copy()
    if frame["scenario_id"].astype(str).tolist() != list(PRIMARY_SCENARIO_IDS):
        raise ValueError(
            "Multi-seed values do not list the exact ordered primary scenarios"
        )
    for column in frame.columns:
        if column != "scenario_id":
            frame[column] = _numeric_column(frame, column, "multi-seed values")
    return frame


def _clean_optional_number(value: object) -> float | str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return number if math.isfinite(number) else ""


def _clean_optional_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def _directly_targeted(value: object) -> bool:
    normalized = _clean_optional_text(value).lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(
        "Quantitative validation directly_targeted values must be explicit booleans"
    )


def _validate_quantitative_validation_rows(frame: pd.DataFrame) -> None:
    for _, row in frame.iterrows():
        status = _clean_optional_text(row.get("status")).upper()
        scope = _clean_optional_text(row.get("dataset_scope"))
        evidence_class = _clean_optional_text(row.get("evidence_class"))
        identity = f"{scope}/{_clean_optional_text(row.get('metric_or_check'))}"
        directly_targeted = _directly_targeted(row.get("directly_targeted"))
        if directly_targeted != (evidence_class == "directly_calibrated_external"):
            raise ValueError(
                "Quantitative validation evidence class/direct-targeting mismatch: "
                f"{identity}"
            )
        if status == "WARN":
            invalid_numeric = [
                field
                for field in ["numerator", "denominator", "value"]
                if _clean_optional_number(row.get(field)) == ""
            ]
            denominator = _clean_optional_number(row.get("denominator"))
            if denominator != "" and float(denominator) <= 0:
                invalid_numeric.append("denominator")
            if invalid_numeric:
                raise ValueError(
                    "WARN quantitative validation evidence lacks finite numeric "
                    "semantics with a positive denominator: "
                    f"{identity} ({sorted(set(invalid_numeric))})"
                )
            threshold = _clean_optional_text(row.get("configured_threshold"))
            if threshold.lower() in {"", "nan", "none", "null"}:
                raise ValueError(
                    "WARN quantitative validation evidence lacks a configured "
                    f"threshold: {identity}"
                )
        if status == "EXPECTED_FRAUD_SIGNAL":
            numeric_fields = [
                "numerator",
                "denominator",
                "value",
                "rows_failed",
                "expected_fraud_signal_count",
                "unjustified_failure_count",
            ]
            numeric = {
                field: _clean_optional_number(row.get(field))
                for field in numeric_fields
            }
            invalid_fields = [field for field, value in numeric.items() if value == ""]
            if invalid_fields:
                raise ValueError(
                    "EXPECTED_FRAUD_SIGNAL evidence lacks complete finite numeric "
                    f"semantics: {identity} ({invalid_fields})"
                )
            threshold = _clean_optional_text(row.get("configured_threshold"))
            if not threshold:
                raise ValueError(
                    "EXPECTED_FRAUD_SIGNAL evidence lacks a configured threshold: "
                    f"{identity}"
                )
            expected_count = float(numeric["expected_fraud_signal_count"])
            unjustified_count = float(numeric["unjustified_failure_count"])
            rows_failed = float(numeric["rows_failed"])
            denominator = float(numeric["denominator"])
            if (
                scope != "fraud_injected"
                or denominator <= 0
                or not expected_count.is_integer()
                or expected_count <= 0
                or expected_count > denominator
                or not unjustified_count.is_integer()
                or unjustified_count != 0
                or not rows_failed.is_integer()
                or rows_failed != 0
            ):
                raise ValueError(
                    "EXPECTED_FRAUD_SIGNAL evidence must be fraud-injected, have "
                    "a positive integer expected count, zero unjustified counts, "
                    f"and zero failed rows: {identity}"
                )


def _build_validation_table_source(context: RunContext) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scope in ["clean", "fraud_injected"]:
        directory = f"validation_{'injected' if scope == 'fraud_injected' else 'clean'}"
        validation_relative = _primary_relative(
            f"generate/{directory}/validation_report_v2.csv"
        )
        validation = _read_csv(
            _path(context, validation_relative),
            {"evidence_class", "status", "dataset_scope", "directly_targeted"},
        )
        observed_scopes = {
            _clean_optional_text(value) for value in validation["dataset_scope"]
        }
        if observed_scopes != {scope}:
            raise ValueError(
                "Validation report dataset scope does not match its declared file: "
                f"expected {scope!r}, observed {sorted(observed_scopes)!r}"
            )
        fidelity_relative = _primary_relative(
            f"generate/{directory}/reference_fidelity_report.csv"
        )
        fidelity = _read_csv(
            _path(context, fidelity_relative),
            {
                "dimension",
                "metric",
                "metric_name",
                "reference_source",
                "value",
                "numerator",
                "denominator",
                "evidence_class",
                "directly_targeted",
                "threshold",
                "interpretation",
                "status",
            },
        )
        for source_kind, frame in [
            ("validation_report", validation),
            ("reference_fidelity", fidelity),
        ]:
            for _, raw in frame.iterrows():
                status = _clean_optional_text(raw.get("status")).upper()
                if status not in {
                    "PASS",
                    "WARN",
                    "FAIL",
                    "INFO",
                    "EXPECTED_FRAUD_SIGNAL",
                }:
                    raise ValueError(
                        "Quantitative validation evidence contains unsupported "
                        f"status: {status!r}"
                    )
                if source_kind == "reference_fidelity":
                    dimension = _clean_optional_text(raw.get("dimension"))
                    metric = _clean_optional_text(
                        raw.get("metric_name")
                    ) or _clean_optional_text(raw.get("metric"))
                    check = ": ".join(part for part in [dimension, metric] if part)
                    metric_value = _clean_optional_number(raw.get("value"))
                    rows_failed: float | str = ""
                    expected_fraud_signal_count: float | str = ""
                    unjustified_failure_count: float | str = ""
                else:
                    check = _clean_optional_text(
                        raw.get("metric")
                    ) or _clean_optional_text(raw.get("check"))
                    metric_value = _clean_optional_number(raw.get("metric_value"))
                    if metric_value == "":
                        metric_value = _clean_optional_number(raw.get("value"))
                    if metric_value == "":
                        metric_value = _clean_optional_number(raw.get("rows_failed"))
                    rows_failed = _clean_optional_number(raw.get("rows_failed"))
                    expected_fraud_signal_count = _clean_optional_number(
                        raw.get("expected_fraud_signal_rows")
                    )
                    unjustified_failure_count = _clean_optional_number(
                        raw.get("unjustified_rows_failed")
                    )
                evidence_class = _clean_optional_text(raw.get("evidence_class"))
                if not check or not evidence_class:
                    raise ValueError(
                        "Quantitative validation evidence contains an unnamed check or evidence class"
                    )
                reference_source = _clean_optional_text(raw.get("reference_source"))
                if not reference_source:
                    reference_source = (
                        "generated relational tables and configured software rules"
                    )
                rows.append(
                    {
                        "evidence_class": evidence_class,
                        "metric_or_check": check,
                        "dataset_scope": scope,
                        "numerator": _clean_optional_number(raw.get("numerator")),
                        "denominator": _clean_optional_number(raw.get("denominator")),
                        "value": metric_value,
                        "reference_source": reference_source,
                        "configured_threshold": _clean_optional_text(
                            raw.get("threshold")
                        ),
                        "status": status,
                        "warning_count": int(status == "WARN"),
                        "failure_count": int(status == "FAIL"),
                        "expected_fraud_signal_count": expected_fraud_signal_count,
                        "unjustified_failure_count": unjustified_failure_count,
                        "rows_failed": rows_failed,
                        "interpretation": _clean_optional_text(
                            raw.get("interpretation")
                        ),
                        "directly_targeted": _directly_targeted(
                            raw.get("directly_targeted")
                        ),
                    }
                )
    result = pd.DataFrame(rows)
    if result.empty or not set(result["dataset_scope"]) == {"clean", "fraud_injected"}:
        raise ValueError("Validation table source lacks clean and injected scopes")
    _validate_quantitative_validation_rows(result)
    return result.sort_values(
        ["dataset_scope", "evidence_class", "metric_or_check"], kind="stable"
    )


def _build_model_table_source(context: RunContext) -> pd.DataFrame:
    nested = _build_model_comparison_source(context)
    final = _read_csv(
        _path(context, _primary_relative("report/metrics_summary.csv")),
        {
            "model",
            "pr_auc",
            "roc_auc",
            "precision",
            "recall",
            "amount_recovered_at_1pct",
            "evaluation_scope",
        },
    )
    bootstrap = _read_csv(
        _path(context, _primary_relative("report/bootstrap_confidence_intervals.csv")),
        {"metric", "value", "ci_low", "ci_high", "method", "evaluation_scope"},
    )
    if len(final) != 1:
        raise ValueError("Final model table requires exactly one selected-model row")
    pr_interval = bootstrap.loc[bootstrap["metric"].astype(str).eq("pr_auc")]
    if len(pr_interval) != 1:
        raise ValueError(
            "Bootstrap evidence lacks exactly one PR AUC confidence interval"
        )
    if any(
        [
            str(final.iloc[0]["evaluation_scope"])
            != "untouched_final_temporal_interval",
            str(pr_interval.iloc[0]["evaluation_scope"])
            != "untouched_final_temporal_interval",
            str(pr_interval.iloc[0]["method"]) != "predeclared_percentile_bootstrap",
        ]
    ):
        raise ValueError(
            "Final metrics/bootstrap rows do not match declared corrected "
            "historical final-test semantics"
        )
    rows: list[dict[str, object]] = []
    for _, row in nested.iterrows():
        rows.append(
            {
                "evaluation_phase": "development_nested_temporal_cv",
                "model": str(row["model"]),
                "selection_metric": str(row["selection_metric"]),
                "selection_mean": _strict_float(
                    row["selection_mean"], "nested selection mean"
                ),
                "selection_std": _strict_float(
                    row["selection_std"], "nested selection std"
                ),
                "outer_folds": _strict_int(row["outer_folds"], "nested outer folds"),
                "pr_auc": _strict_float(row["mean_pr_auc"], "nested PR AUC"),
                "pr_auc_std": _strict_float(row["std_pr_auc"], "nested PR AUC std"),
                "roc_auc": "",
                "precision": "",
                "recall": "",
                "amount_recovered_at_1pct": "",
                "pr_auc_ci_low": "",
                "pr_auc_ci_high": "",
                "evaluation_scope": _public_evaluation_scope(
                    row["evaluation_scope"]
                ),
            }
        )
    row = final.iloc[0]
    interval = pr_interval.iloc[0]
    rows.append(
        {
            "evaluation_phase": (
                "corrected_historical_final_postfreeze_diagnostic"
            ),
            "model": str(row["model"]),
            "selection_metric": "frozen_from_development",
            "selection_mean": "",
            "selection_std": "",
            "outer_folds": "",
            "pr_auc": _strict_float(row["pr_auc"], "final PR AUC"),
            "pr_auc_std": "",
            "roc_auc": _strict_float(row["roc_auc"], "final ROC AUC"),
            "precision": _strict_float(row["precision"], "final precision"),
            "recall": _strict_float(row["recall"], "final recall"),
            "amount_recovered_at_1pct": _strict_float(
                row["amount_recovered_at_1pct"], "final recovered amount"
            ),
            "pr_auc_ci_low": _strict_float(interval["ci_low"], "PR AUC CI low"),
            "pr_auc_ci_high": _strict_float(interval["ci_high"], "PR AUC CI high"),
            "evaluation_scope": _public_evaluation_scope(row["evaluation_scope"]),
        }
    )
    return pd.DataFrame(rows)


def _build_operational_table_source(context: RunContext) -> pd.DataFrame:
    _, frozen, _ = _primary_frozen_protocol(context)
    topk = _read_csv(
        _path(context, _primary_relative("report/top_k_metrics.csv")),
        {
            "model",
            "k",
            "reviewed_claims",
            "precision_at_k",
            "recall_at_k",
            "false_positives_at_k",
            "fraud_amount_recovered_at_k",
            "cost_sensitive_utility_at_k",
            "evaluation_scope",
        },
    )
    threshold = _read_csv(
        _path(context, _primary_relative("report/threshold_metrics.csv")),
        {
            "threshold_strategy",
            "threshold",
            "selected_for_operation",
            "derived_on",
            "evaluation_scope",
            "precision",
            "recall",
            "false_positives",
            "fraud_amount_recovered_yen",
        },
    )
    expected_top_k = [float(value) for value in frozen.get("top_k_values", [])]
    if any(
        [
            sorted(pd.to_numeric(topk["k"], errors="raise").astype(float).tolist())
            != sorted(expected_top_k),
            set(topk["evaluation_scope"].astype(str))
            != {"untouched_final_temporal_interval"},
            set(topk.get("tie_breaker", pd.Series(dtype=str)).astype(str))
            != {str(frozen.get("stable_tie_breaker"))},
            set(threshold["derived_on"].astype(str))
            != {"pre_final_calibration_interval"},
            set(threshold["evaluation_scope"].astype(str))
            != {"untouched_final_temporal_interval"},
        ]
    ):
        raise ValueError(
            "Operational metrics do not match the frozen threshold/top-k protocol"
        )
    rows: list[dict[str, object]] = []
    for _, row in topk.iterrows():
        rows.append(
            {
                "row_type": "predeclared_review_budget",
                "strategy": f"top_{_strict_float(row['k'], 'top-k k'):.3g}",
                "model": str(row["model"]),
                "review_budget": _strict_float(row["k"], "top-k k"),
                "reviewed_claims": _strict_int(
                    row["reviewed_claims"], "reviewed claims"
                ),
                "threshold": "",
                "selected_for_operation": False,
                "derived_on": "predeclared",
                "precision": _strict_float(row["precision_at_k"], "top-k precision"),
                "recall": _strict_float(row["recall_at_k"], "top-k recall"),
                "false_positives": _strict_int(row["false_positives_at_k"], "top-k FP"),
                "fraud_amount_recovered_yen": _strict_float(
                    row["fraud_amount_recovered_at_k"], "top-k amount"
                ),
                "cost_sensitive_utility_yen": _strict_float(
                    row["cost_sensitive_utility_at_k"], "top-k utility"
                ),
                "evaluation_scope": _public_evaluation_scope(
                    row["evaluation_scope"]
                ),
            }
        )
    selected_mask = (
        threshold["selected_for_operation"].astype(str).str.lower().eq("true")
    )
    selected = threshold.loc[selected_mask]
    if len(selected) != 1:
        raise ValueError(
            "Threshold metrics must identify exactly one frozen operating threshold"
        )
    row = selected.iloc[0]
    if str(row["threshold_strategy"]) != str(
        frozen.get("threshold_strategy")
    ) or not math.isclose(
        _strict_float(row["threshold"], "operating threshold"),
        _strict_float(
            frozen.get("operational_threshold"), "frozen operating threshold"
        ),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("Selected operating threshold differs from the frozen policy")
    rows.append(
        {
            "row_type": "frozen_operating_threshold",
            "strategy": str(row["threshold_strategy"]),
            "model": str(topk.iloc[0]["model"]),
            "review_budget": "",
            "reviewed_claims": "",
            "threshold": _strict_float(row["threshold"], "operating threshold"),
            "selected_for_operation": True,
            "derived_on": str(row["derived_on"]),
            "precision": _strict_float(row["precision"], "threshold precision"),
            "recall": _strict_float(row["recall"], "threshold recall"),
            "false_positives": _strict_int(row["false_positives"], "threshold FP"),
            "fraud_amount_recovered_yen": _strict_float(
                row["fraud_amount_recovered_yen"], "threshold amount"
            ),
            "cost_sensitive_utility_yen": "",
            "evaluation_scope": _public_evaluation_scope(row["evaluation_scope"]),
        }
    )
    return pd.DataFrame(rows)


def _build_mechanism_table_source(context: RunContext) -> pd.DataFrame:
    _primary_frozen_protocol(context)
    mechanisms = _read_csv(
        _path(context, _primary_relative("report/per_mechanism_metrics.csv")),
        {
            "label_level",
            "label_value",
            "positive_claims",
            "comparison_nonfraud_claims",
            "status",
            "pr_auc",
            "roc_auc",
            "precision_at_1pct",
            "amount_recovered_at_1pct",
            "evaluation_scope",
        },
    )
    unseen = _read_csv(
        _path(context, _primary_relative("report/challenge_unseen_fraud_type.csv")),
        {
            "fraud_type",
            "status",
            "test_rows",
            "heldout_type_test_positives",
            "pr_auc",
            "roc_auc",
            "precision_at_1pct",
            "evaluation_scope",
        },
    )
    shifted = _read_csv(
        _path(context, _primary_relative("report/challenge_shifted_distribution.csv")),
        {
            "scenario",
            "status",
            "test_rows",
            "pr_auc",
            "roc_auc",
            "precision_at_1pct",
            "pr_auc_delta_vs_observed",
            "evaluation_scope",
        },
    )
    if any(
        [
            set(mechanisms["evaluation_scope"].astype(str))
            != {"untouched_final_temporal_interval"},
            set(unseen["evaluation_scope"].astype(str))
            != {"development_late_temporal_fold"},
            set(shifted["evaluation_scope"].astype(str))
            != {"development_late_temporal_fold"},
            set(unseen["status"].astype(str)) != {"RUN"},
            set(shifted["status"].astype(str)) != {"RUN"},
        ]
    ):
        raise ValueError(
            "Mechanism/challenge rows do not match their declared evaluation scopes"
        )
    rows: list[dict[str, object]] = []
    for _, row in mechanisms.iterrows():
        if str(row["status"]) != "RUN":
            raise ValueError(
                f"Final-test mechanism/subtype lacks support: {row['label_level']}/{row['label_value']}"
            )
        rows.append(
            {
                "evidence_type": f"final_test_{row['label_level']}",
                "label": str(row["label_value"]),
                "status": str(row["status"]),
                "positive_claims": _strict_int(
                    row["positive_claims"], "mechanism positives"
                ),
                "test_rows": _strict_int(row["positive_claims"], "mechanism positives")
                + _strict_int(row["comparison_nonfraud_claims"], "mechanism nonfraud"),
                "pr_auc": _strict_float(row["pr_auc"], "mechanism PR AUC"),
                "roc_auc": _strict_float(row["roc_auc"], "mechanism ROC AUC"),
                "precision_at_1pct": _strict_float(
                    row["precision_at_1pct"], "mechanism precision"
                ),
                "amount_recovered_at_1pct": _strict_float(
                    row["amount_recovered_at_1pct"], "mechanism amount"
                ),
                "pr_auc_delta_vs_observed": "",
                "evaluation_scope": _public_evaluation_scope(
                    row["evaluation_scope"]
                ),
            }
        )
    for _, row in unseen.iterrows():
        rows.append(
            {
                "evidence_type": "development_unseen_mechanism_challenge",
                "label": str(row["fraud_type"]),
                "status": str(row["status"]),
                "positive_claims": _strict_int(
                    row["heldout_type_test_positives"], "unseen positives"
                ),
                "test_rows": _strict_int(row["test_rows"], "unseen test rows"),
                "pr_auc": _strict_float(row["pr_auc"], "unseen PR AUC"),
                "roc_auc": _strict_float(row["roc_auc"], "unseen ROC AUC"),
                "precision_at_1pct": _strict_float(
                    row["precision_at_1pct"], "unseen precision"
                ),
                "amount_recovered_at_1pct": "",
                "pr_auc_delta_vs_observed": "",
                "evaluation_scope": _public_evaluation_scope(
                    row["evaluation_scope"]
                ),
            }
        )
    for _, row in shifted.iterrows():
        rows.append(
            {
                "evidence_type": "development_covariate_shift_challenge",
                "label": str(row["scenario"]),
                "status": str(row["status"]),
                "positive_claims": "",
                "test_rows": _strict_int(row["test_rows"], "shifted test rows"),
                "pr_auc": _strict_float(row["pr_auc"], "shifted PR AUC"),
                "roc_auc": _strict_float(row["roc_auc"], "shifted ROC AUC"),
                "precision_at_1pct": _strict_float(
                    row["precision_at_1pct"], "shifted precision"
                ),
                "amount_recovered_at_1pct": "",
                "pr_auc_delta_vs_observed": _strict_float(
                    row["pr_auc_delta_vs_observed"], "shift PR AUC delta"
                ),
                "evaluation_scope": _public_evaluation_scope(
                    row["evaluation_scope"]
                ),
            }
        )
    return pd.DataFrame(rows)


def _reconciliation_rate(payload: dict[str, object], key: str) -> float:
    raw = payload.get(key)
    if not isinstance(raw, dict):
        raise ValueError(
            f"Reconciliation rate lacks numerator/denominator object: {key}"
        )
    numerator = _strict_float(raw.get("numerator"), f"{key}.numerator")
    denominator = _strict_float(raw.get("denominator"), f"{key}.denominator")
    value = _strict_float(raw.get("value"), f"{key}.value")
    expected = numerator / denominator if denominator else 0.0
    if not math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Reconciliation rate does not equal numerator/denominator: {key}"
        )
    return value


def _scenario_role(scenario_id: str) -> str:
    if scenario_id.startswith("primary_seed_"):
        return "primary_multi_seed"
    if scenario_id.startswith("rate_"):
        return "requested_rate_sensitivity"
    if scenario_id.startswith("composition_"):
        return "composition_and_difficulty_challenge"
    if scenario_id.startswith("legacy_"):
        return "legacy_compatibility"
    if scenario_id.startswith("marginal_"):
        # The legacy scenario identifier is retained for provenance, but the
        # implementation permutes providers within clinical strata.  It is not
        # a fully independent marginal-only generator.
        return "provider_permutation_comparator"
    raise ValueError(f"Unrecognized scenario role: {scenario_id}")


def _scenario_generator_mode(scenario_id: str) -> str:
    if scenario_id == "composition_longitudinal_challenge_seed_202604":
        return "harder_challenge"
    if scenario_id == "legacy_compatible_seed_202604":
        return "legacy"
    if scenario_id == "marginal_comparator_seed_202604":
        return "marginal_comparator"
    if scenario_id in REQUIRED_SCENARIO_IDS:
        return "corrected_primary"
    raise ValueError(f"Unrecognized scenario generator mode: {scenario_id}")


def _build_sensitivity_table_source(context: RunContext) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scenario_id in REQUIRED_SCENARIO_IDS:
        _validate_final_test_access(context, scenario_id)
        metrics = _read_csv(
            _path(context, f"{scenario_id}/report/metrics_summary.csv"),
            {
                "model",
                "pr_auc",
                "roc_auc",
                "brier_score",
                "ece",
                "precision",
                "recall",
                "amount_recovered_at_1pct",
                "evaluation_scope",
            },
        )
        if len(metrics) != 1:
            raise ValueError(
                f"Scenario metrics summary must contain one row: {scenario_id}"
            )
        reconciliation = _read_json(
            _path(
                context,
                f"{scenario_id}/generate/fraud_injected/fraud_prevalence_reconciliation.json",
            )
        )
        performance = _read_json(
            _path(context, f"{scenario_id}/generate/performance_report.json")
        )
        row = metrics.iloc[0]
        if str(row["evaluation_scope"]) != "untouched_final_temporal_interval":
            raise ValueError(
                "Scenario metrics are not declared corrected historical final "
                f"evidence: {scenario_id}"
            )
        rows.append(
            {
                "scenario_id": scenario_id,
                "scenario_role": _scenario_role(scenario_id),
                "generator_mode": _scenario_generator_mode(scenario_id),
                "seed": int(scenario_id.rsplit("_", 1)[-1]),
                "requested_mutation_event_rate": _strict_float(
                    reconciliation.get("target_requested_mutation_event_rate"),
                    f"{scenario_id}.requested rate",
                ),
                "realized_unique_labeled_claim_prevalence": _reconciliation_rate(
                    reconciliation, "final_unique_labeled_claim_prevalence"
                ),
                "clean_claim_count": _strict_int(
                    reconciliation.get("clean_claim_count"),
                    f"{scenario_id}.clean claims",
                ),
                "final_claim_count": _strict_int(
                    reconciliation.get("final_claim_count"),
                    f"{scenario_id}.final claims",
                ),
                "selected_model": str(row["model"]),
                "pr_auc": _strict_float(row["pr_auc"], f"{scenario_id}.pr_auc"),
                "roc_auc": _strict_float(row["roc_auc"], f"{scenario_id}.roc_auc"),
                "brier_score": _strict_float(
                    row["brier_score"], f"{scenario_id}.brier"
                ),
                "ece": _strict_float(row["ece"], f"{scenario_id}.ece"),
                "precision": _strict_float(
                    row["precision"], f"{scenario_id}.precision"
                ),
                "recall": _strict_float(row["recall"], f"{scenario_id}.recall"),
                "amount_recovered_at_1pct": _strict_float(
                    row["amount_recovered_at_1pct"], f"{scenario_id}.amount"
                ),
                "generation_runtime_seconds": _strict_float(
                    performance.get("total_runtime_seconds"), f"{scenario_id}.runtime"
                ),
                "evaluation_scope": _public_evaluation_scope(
                    row["evaluation_scope"]
                ),
            }
        )
    return pd.DataFrame(rows)


def _style_axis(ax: Any, *, grid_axis: str = "x") -> None:
    ax.set_facecolor("white")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(MUTED)
        ax.spines[spine].set_linewidth(0.8)


def _title(fig: Figure, title: str, subtitle: str) -> None:
    fig.suptitle(
        title,
        x=0.08,
        y=0.98,
        ha="left",
        va="top",
        fontsize=12,
        color=INK,
        weight="bold",
    )
    fig.text(0.08, 0.935, subtitle, ha="left", va="top", fontsize=8.2, color=MUTED)


def _render_pipeline(frame: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(10.2, 5.7))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.axis("off")
    _title(
        fig,
        "Corrected benchmark evidence pipeline",
        "Manuscript profile: 50,000 patients, 150,000 episodes; frozen temporal evaluation",
    )
    for position, (_, row) in enumerate(frame.iterrows()):
        grid_row, grid_col = divmod(position, 3)
        x = 0.12 + grid_col * 0.98
        y = 2.55 - grid_row * 0.83
        color = PALETTE[grid_row % len(PALETTE)]
        box = FancyBboxPatch(
            (x, y - 0.48),
            0.78,
            0.48,
            boxstyle="round,pad=0.025,rounding_size=0.035",
            linewidth=1.1,
            edgecolor=color,
            facecolor="white",
        )
        ax.add_patch(box)
        ax.text(
            x + 0.05,
            y - 0.10,
            f"{int(row['stage_order'])}. {row['stage']}",
            color=INK,
            fontsize=9,
            weight="bold",
            va="top",
        )
        count = float(row["evidence_count"])
        count_label = f"{count:,.0f}" if count >= 1 else f"{count:.3g}"
        ax.text(
            x + 0.05,
            y - 0.25,
            f"{count_label} {row['evidence_unit']}",
            color=color,
            fontsize=8.4,
            va="top",
        )
        ax.text(
            x + 0.05,
            y - 0.38,
            str(row["source_scope"]),
            color=MUTED,
            fontsize=6.7,
            va="top",
        )
        if position < len(frame) - 1:
            next_row, next_col = divmod(position + 1, 3)
            if next_row == grid_row:
                ax.annotate(
                    "",
                    xy=(x + 0.96, y - 0.24),
                    xytext=(x + 0.80, y - 0.24),
                    arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.0},
                )
            else:
                ax.annotate(
                    "",
                    xy=(0.51, y - 0.76),
                    xytext=(2.86, y - 0.52),
                    arrowprops={
                        "arrowstyle": "->",
                        "color": MUTED,
                        "lw": 1.0,
                        "connectionstyle": "angle3,angleA=0,angleB=90",
                    },
                )
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.04, top=0.88)
    return fig


def _render_model_comparison(frame: pd.DataFrame) -> Figure:
    work = frame.sort_values("selection_mean", ascending=True, kind="stable")
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    y = np.arange(len(work))
    ax.barh(y, work["selection_mean"], color=BLUE, edgecolor=INK, linewidth=0.5)
    ax.errorbar(
        work["selection_mean"],
        y,
        xerr=work["selection_std"],
        fmt="none",
        ecolor=INK,
        elinewidth=0.9,
        capsize=2,
    )
    ax.set_yticks(y, work["model"].astype(str))
    ax.set_xlabel(
        "Mean injected amount recovered at 1% (JPY; outer-fold SD bars)", color=INK
    )
    _style_axis(ax)
    _title(
        fig,
        "Development model comparison",
        (
            "Five outer temporal folds; model selection excludes the corrected "
            "historical final interval"
        ),
    )
    fig.subplots_adjust(left=0.25, right=0.96, bottom=0.15, top=0.86)
    return fig


def _render_top1_amount(frame: pd.DataFrame) -> Figure:
    work = frame.sort_values("amount_recovered_at_1pct", ascending=True, kind="stable")
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y = np.arange(len(work))
    colors = [BLUE_LIGHT, BLUE, GOLD]
    ax.barh(
        y,
        work["amount_recovered_at_1pct"],
        color=colors[: len(work)],
        edgecolor=INK,
        linewidth=0.6,
    )
    ax.set_yticks(y, work["analysis"].astype(str))
    ax.set_xlabel("Injected amount recovered at 1% review budget (JPY)", color=INK)
    for position, value in enumerate(work["amount_recovered_at_1pct"].astype(float)):
        ax.text(
            value,
            position,
            f"  {value / 1_000_000:.2f}M",
            va="center",
            fontsize=8,
            color=INK,
        )
    _style_axis(ax)
    _title(
        fig,
        "Operational amount recovery at a fixed review budget",
        (
            "Corrected historical diagnostic final interval; analysis variants "
            "share the same 1% capacity"
        ),
    )
    fig.subplots_adjust(left=0.33, right=0.93, bottom=0.17, top=0.84)
    return fig


def _feature_label(value: object) -> str:
    label = str(value).replace("num__", "").replace("cat__", "")
    return label.replace("_", " ")


def _feature_importance_presentation(
    frame: pd.DataFrame,
) -> tuple[str, str, str, str]:
    method = str(frame["method"].iloc[0])
    if method == "absolute_model_coefficient":
        return (
            "Selected-model transformed-feature coefficients",
            "Top 15 absolute coefficients on the preprocessed design matrix",
            "Absolute fitted coefficient magnitude",
            (
                "Top transformed predictors ranked by absolute fitted coefficient magnitude for the selected "
                "linear model. Numeric predictors were median-imputed and standardized; categorical predictors "
                "were most-frequent-imputed and one-hot encoded. Absolute values omit coefficient direction and "
                "are model-scale associations, not SHAP values or causal effects."
            ),
        )
    if method == "native_feature_importance":
        return (
            "Selected-model transformed-feature importance",
            "Top 15 estimator-reported values on the preprocessed design matrix",
            "Estimator-native feature importance",
            (
                "Top transformed predictors ranked by the selected tree model's estimator-reported feature "
                "importance. Feature names are those emitted by the preprocessing pipeline. Values are "
                "estimator-specific and are not directly comparable across model families; they are not "
                "permutation importance, SHAP values, or causal effects."
            ),
        )
    raise ValueError(f"Unsupported feature-attribution method: {method}")


def _render_feature_importance(frame: pd.DataFrame) -> Figure:
    work = frame.sort_values("importance", ascending=True, kind="stable")
    title, subtitle, axis_label, _ = _feature_importance_presentation(work)
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    y = np.arange(len(work))
    ax.barh(y, work["importance"], color=BLUE, edgecolor=INK, linewidth=0.45)
    ax.set_yticks(y, [_feature_label(value) for value in work["feature"]])
    ax.set_xlabel(axis_label, color=INK)
    _style_axis(ax)
    _title(
        fig,
        title,
        subtitle,
    )
    fig.subplots_adjust(left=0.39, right=0.96, bottom=0.12, top=0.88)
    return fig


def _render_permutation(frame: pd.DataFrame) -> Figure:
    work = frame.sort_values("importance", ascending=True, kind="stable")
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    y = np.arange(len(work))
    ax.barh(y, work["importance"], color=GOLD, edgecolor=INK, linewidth=0.45)
    ax.errorbar(
        work["importance"],
        y,
        xerr=work["importance_std"],
        fmt="none",
        ecolor=INK,
        elinewidth=0.8,
        capsize=2,
    )
    ax.axvline(0.0, color=INK, linewidth=0.8)
    ax.set_yticks(y, [_feature_label(value) for value in work["feature"]])
    ax.set_xlabel("PR AUC decrease after permutation (mean ± SD)", color=INK)
    _style_axis(ax)
    _title(
        fig,
        "Repeated permutation importance",
        (
            "Corrected final interval; frozen calibrated probabilities; "
            f"AP baseline={float(work['baseline_metric'].iloc[0]):.4f}; "
            f"{int(work['n_repeats'].iloc[0])} repeats"
        ),
    )
    fig.subplots_adjust(left=0.39, right=0.96, bottom=0.12, top=0.88)
    return fig


def _render_topk(frame: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    line_styles = ["-", "--", ":"]
    markers = ["o", "s", "^"]
    for index, (analysis, group) in enumerate(frame.groupby("analysis", sort=False)):
        group = group.sort_values("k", kind="stable")
        ax.plot(
            group["k"] * 100,
            group["fraud_amount_recovered_at_k"] / 1_000_000,
            color=PALETTE[index],
            linestyle=line_styles[index],
            marker=markers[index],
            markersize=4,
            linewidth=1.6,
            label=str(analysis),
        )
    ax.set_xlabel("Claims reviewed (%)", color=INK)
    ax.set_ylabel("Injected amount recovered (million JPY)", color=INK)
    _style_axis(ax, grid_axis="both")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    _title(
        fig,
        "Review-budget recovery curves",
        (
            "Corrected historical diagnostic final interval; stable "
            "score-descending, claim-key tie handling"
        ),
    )
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.14, top=0.86)
    return fig


def _render_calibration(frame: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    counts = frame["count"].astype(float)
    sizes = 22 + 100 * np.sqrt(counts / counts.max())
    ax.plot(
        [0, 1],
        [0, 1],
        color=INK,
        linestyle="--",
        linewidth=1.0,
        label="Ideal calibration",
    )
    ax.plot(
        frame["mean_predicted_probability"],
        frame["observed_fraction"],
        color=BLUE,
        linewidth=1.4,
        zorder=2,
    )
    ax.scatter(
        frame["mean_predicted_probability"],
        frame["observed_fraction"],
        s=sizes,
        facecolor="white",
        edgecolor=BLUE,
        linewidth=1.2,
        zorder=3,
        label="Observed bins",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Mean calibrated probability", color=INK)
    ax.set_ylabel("Observed fraud fraction", color=INK)
    _style_axis(ax, grid_axis="both")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _title(
        fig,
        "Final-interval calibration",
        "Calibration fitted before final-test access; marker area reflects bin count",
    )
    fig.subplots_adjust(left=0.16, right=0.95, bottom=0.13, top=0.84)
    return fig


def _render_ablation(frame: pd.DataFrame) -> Figure:
    work = frame.sort_values(
        "normalized_amount_recovered_at_1pct", ascending=True, kind="stable"
    )
    fig, (ax_amount, ax_pr) = plt.subplots(1, 2, figsize=(10.4, 6.2), sharey=True)
    y = np.arange(len(work))
    colors = [
        BLUE if name == "all_features" else BLUE_LIGHT
        for name in work["ablation_group"]
    ]
    ax_amount.barh(
        y,
        work["normalized_amount_recovered_at_1pct"],
        color=colors,
        edgecolor=INK,
        linewidth=0.45,
    )
    ax_amount.axvline(1.0, color=INK, linestyle="--", linewidth=0.9)
    ax_amount.set_yticks(y, [_feature_label(value) for value in work["ablation_group"]])
    ax_amount.set_xlabel("Normalized amount recovered at 1%", color=INK)
    _style_axis(ax_amount)
    ax_pr.errorbar(
        work["mean_pr_auc"],
        y,
        xerr=work["std_pr_auc"],
        fmt="o",
        color=GOLD,
        ecolor=INK,
        markersize=4,
        capsize=2,
    )
    ax_pr.set_xlabel("Development PR AUC (mean ± SD)", color=INK)
    _style_axis(ax_pr)
    _title(
        fig,
        "Temporal feature-family ablation",
        (
            "Pre-final corrected development folds; separate AP and exact "
            f"top-1% amount (denominator="
            f"{float(work['normalization_denominator_value_yen'].iloc[0]):,.0f} JPY)"
        ),
    )
    fig.subplots_adjust(left=0.29, right=0.97, bottom=0.12, top=0.86, wspace=0.12)
    return fig


def _png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Rendered PNG lacks the PNG signature")
    chunks: list[tuple[bytes, bytes]] = []
    offset = 8
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError("Rendered PNG has a truncated chunk")
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        end = offset + 12 + length
        if end > len(data):
            raise ValueError("Rendered PNG chunk exceeds the file length")
        payload = data[offset + 8 : offset + 8 + length]
        declared_crc = struct.unpack(">I", data[offset + 8 + length : end])[0]
        actual_crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
        if declared_crc != actual_crc:
            raise ValueError("Rendered PNG has an invalid chunk CRC")
        chunks.append((chunk_type, payload))
        offset = end
        if chunk_type == b"IEND":
            break
    if offset != len(data) or not chunks or chunks[-1][0] != b"IEND":
        raise ValueError("Rendered PNG has trailing data or lacks IEND")
    return chunks


def _strip_png_metadata(data: bytes) -> bytes:
    forbidden = {b"tEXt", b"zTXt", b"iTXt", b"tIME", b"eXIf"}
    rebuilt = bytearray(b"\x89PNG\r\n\x1a\n")
    for chunk_type, payload in _png_chunks(data):
        if chunk_type in forbidden:
            continue
        rebuilt.extend(struct.pack(">I", len(payload)))
        rebuilt.extend(chunk_type)
        rebuilt.extend(payload)
        rebuilt.extend(struct.pack(">I", zlib.crc32(chunk_type + payload) & 0xFFFFFFFF))
    result = bytes(rebuilt)
    chunks = _png_chunks(result)
    if any(chunk_type in forbidden for chunk_type, _ in chunks):
        raise ValueError("Rendered PNG retains metadata chunks")
    if chunks[0][0] != b"IHDR" or len(chunks[0][1]) != 13:
        raise ValueError("Rendered PNG lacks a valid IHDR chunk")
    width, height = struct.unpack(">II", chunks[0][1][:8])
    if width < 300 or height < 300:
        raise ValueError("Rendered PNG is below the manuscript resolution floor")
    return result


def _render_figure_bytes(fig: Figure) -> tuple[bytes, bytes]:
    png_buffer = BytesIO()
    pdf_buffer = BytesIO()
    try:
        fig.savefig(
            png_buffer,
            format="png",
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            metadata={"Software": None},
        )
        fig.savefig(
            pdf_buffer,
            format="pdf",
            facecolor="white",
            bbox_inches="tight",
            metadata={
                "Title": None,
                "Author": None,
                "Subject": None,
                "Keywords": None,
                "Creator": None,
                "Producer": None,
                "CreationDate": None,
                "ModDate": None,
            },
        )
    finally:
        plt.close(fig)
    png = _strip_png_metadata(png_buffer.getvalue())
    pdf = pdf_buffer.getvalue()
    if not pdf.startswith(b"%PDF-"):
        raise ValueError("Rendered PDF lacks the PDF signature")
    reader = PdfReader(BytesIO(pdf), strict=True)
    if reader.is_encrypted or len(reader.pages) != 1:
        raise ValueError(
            "Each rendered figure PDF must be an unencrypted single-page document"
        )
    return png, pdf


def _write_reproducible_figure(
    frame: pd.DataFrame,
    png: Path,
    pdf: Path,
    renderer: Callable[[pd.DataFrame], Figure],
) -> None:
    """Render one canonical figure pair from its public source CSV frame."""

    png_bytes, pdf_bytes = _render_figure_bytes(renderer(frame.copy()))
    png.parent.mkdir(parents=True, exist_ok=True)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    png.write_bytes(png_bytes)
    pdf.write_bytes(pdf_bytes)


def _plot_pipeline(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    _write_reproducible_figure(frame, png, pdf, _render_pipeline)


def _plot_model_comparison(
    frame: pd.DataFrame,
    png: Path,
    pdf: Path,
) -> None:
    _write_reproducible_figure(frame, png, pdf, _render_model_comparison)


def _plot_top1_amount(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    _write_reproducible_figure(frame, png, pdf, _render_top1_amount)


def _plot_feature_importance(
    frame: pd.DataFrame,
    png: Path,
    pdf: Path,
) -> None:
    _write_reproducible_figure(frame, png, pdf, _render_feature_importance)


def _plot_permutation(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    _write_reproducible_figure(frame, png, pdf, _render_permutation)


def _plot_topk(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    _write_reproducible_figure(frame, png, pdf, _render_topk)


def _plot_calibration(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    _write_reproducible_figure(frame, png, pdf, _render_calibration)


def _plot_ablation(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    _write_reproducible_figure(frame, png, pdf, _render_ablation)


def _latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
        "|": r"\textbar{}",
    }
    return "".join(replacements.get(character, character) for character in text)


def _fmt_number(value: object, *, digits: int = 3) -> str:
    if value == "" or value is None:
        return "--"
    number = _strict_float(value, "table value")
    if abs(number) >= 1_000_000:
        return f"{number / 1_000_000:.2f}M"
    if abs(number) >= 1_000:
        return f"{number:,.0f}"
    if number.is_integer() and abs(number) >= 10:
        return f"{number:,.0f}"
    return f"{number:.{digits}f}"


def _table_environment(
    *,
    caption: str,
    label: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    alignment: str,
    notes: str,
) -> str:
    if not rows:
        raise ValueError(f"LaTeX table has no rows: {label}")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{_latex_escape(caption)}}}\\label{{{label}}}",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{alignment}}}",
        r"\hline",
        " & ".join(_latex_escape(header) for header in headers) + r" \\",
        r"\hline",
    ]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}%",
            r"}",
            f"\\begin{{minipage}}{{0.98\\textwidth}}\\footnotesize {_latex_escape(notes)}\\end{{minipage}}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def _tex_fraud(frame: pd.DataFrame) -> str:
    rows = [
        [
            _latex_escape(row["fraud_mechanism"]),
            _latex_escape(row["requested_unit_definition"]),
            _fmt_number(row["requested_count"], digits=0),
            _fmt_number(row["successful_mutation_event_count"], digits=0),
            _fmt_number(row["inserted_claim_count"], digits=0),
            _fmt_number(row["final_label_row_count"], digits=0),
            _fmt_number(row["independently_recomputed_delta_yen"], digits=0),
            _latex_escape(row["reconciliation_status"]),
        ]
        for _, row in frame.iterrows()
    ]
    return _table_environment(
        caption=(
            "Fraud-mechanism accounting for the corrected historical "
            "primary-seed-202604 diagnostic/supporting scenario."
        ),
        label="tab:fraud_types",
        headers=[
            "Mechanism",
            "Requested unit",
            "Requested",
            "Successful",
            "Inserted",
            "Label rows",
            "Delta JPY",
            "Status",
        ],
        rows=rows,
        alignment="llrrrrrl",
        notes=(
            "Requested mutation events, inserted claims, and final label rows are distinct quantities. "
            "Monetary deltas are independently recomputed from clean and injected relational tables."
        ),
    )


def _tex_scale(frame: pd.DataFrame) -> str:
    rows = [
        [
            _latex_escape(row["scenario_id"]),
            _fmt_number(row["actual_patient_count"], digits=0),
            _fmt_number(row["actual_episode_count"], digits=0),
            _fmt_number(row["clean_claim_count"], digits=0),
            _fmt_number(row["final_claim_count"], digits=0),
            _fmt_number(row["scenario_total_stage_runtime_seconds"] / 60, digits=1),
            _fmt_number(
                row["scenario_published_stage_size_bytes"] / (1024**3), digits=2
            ),
            _fmt_number(row["process_lifetime_peak_memory_mb"], digits=0),
            _fmt_number(row["pr_auc"], digits=3),
        ]
        for _, row in frame.iterrows()
    ]
    return _table_environment(
        caption="Primary-seed scale, resource measurements, and final-interval PR AUC.",
        label="tab:scale",
        headers=[
            "Scenario",
            "Patients",
            "Episodes",
            "Clean claims",
            "Final claims",
            "Runtime min",
            "Published GiB",
            "Peak MiB",
            "PR AUC",
        ],
        rows=rows,
        alignment="lrrrrrrrr",
        notes=(
            "Runtime is the sum of checkpointed scenario stages; published size covers the stage outputs. "
            "Peak memory is the process-lifetime high-water measurement recorded by the fresh process."
        ),
    )


def _validation_tex_selection(frame: pd.DataFrame) -> pd.DataFrame:
    priority = frame.loc[
        frame["status"].isin(["WARN", "FAIL", "EXPECTED_FRAUD_SIGNAL"])
    ]
    selected_indexes = [int(index) for index in priority.index]
    for scope, evidence_class, metric_or_check in VALIDATION_TABLE_REPRESENTATIVES:
        representative = frame.loc[
            frame["dataset_scope"].eq(scope)
            & frame["evidence_class"].eq(evidence_class)
            & frame["metric_or_check"].eq(metric_or_check)
        ]
        if len(representative) != 1:
            raise ValueError(
                "Validation table lacks exactly one predeclared representative: "
                f"{(scope, evidence_class, metric_or_check)!r}"
            )
        index = int(representative.index[0])
        if index not in selected_indexes:
            selected_indexes.append(index)
    if len(selected_indexes) > VALIDATION_TABLE_DISPLAY_LIMIT:
        raise ValueError(
            "Validation priority disclosures and predeclared representatives exceed "
            f"the {VALIDATION_TABLE_DISPLAY_LIMIT}-row display limit"
        )
    return frame.loc[selected_indexes]


def _tex_validation(frame: pd.DataFrame) -> str:
    selected = _validation_tex_selection(frame)
    class_labels = {
        "internal_billing_consistency": "Internal billing consistency",
        "internal_clinical_rule_consistency": "Internal clinical-rule consistency",
        "privacy_release_governance": "Privacy release governance",
        "directly_calibrated_external": "Directly calibrated external",
        "indirectly_constrained_external": "Indirectly constrained external",
        "synthetic_only_diagnostic": "Synthetic-only diagnostic",
    }
    metric_labels = {
        "peer-group amount z-score outliers": "peer-group amount z-score outliers",
        "city_suppression_small_cell_count": "city-suppression small-cell count",
        "claim_detailed_rare_combination_risk": "detailed rare-combination risk",
        "detailed_small_cell_count": "detailed small-cell count",
        "provider_small_cell_risk": "provider small-cell risk",
        "provider_source_nearest_distance_min": (
            "nearest provider--source distance, minimum"
        ),
        "provider_source_nearest_distance_p05": (
            "nearest provider--source distance, fifth percentile"
        ),
        "quasi_identifier_uniqueness": "quasi-identifier uniqueness",
        "diagnosis-drug compatibility": "diagnosis--drug compatibility",
        "age-diagnosis compatibility": "age--diagnosis compatibility",
        "patient_age_distribution: js_divergence": (
            "patient-age distribution, Jensen--Shannon divergence"
        ),
        "diagnosis_chapter_distribution: js_divergence": (
            "diagnosis-chapter distribution, Jensen--Shannon divergence"
        ),
        "procedure_longitudinal_continuity: continuity_rate": (
            "procedure longitudinal continuity rate"
        ),
    }
    criteria = {
        "peer-group amount z-score outliers": (
            r"Row flag: $|z|>6$; WARN if count $>0$"
        ),
        "city_suppression_small_cell_count": (
            r"WARN if cells $>0$; cell size $<5$"
        ),
        "claim_detailed_rare_combination_risk": (
            r"WARN if singleton cells $>0$; cell size $=1$"
        ),
        "detailed_small_cell_count": r"WARN if cells $>0$; cell size $<5$",
        "provider_small_cell_risk": r"WARN if cells $>0$; cell size $<5$",
        "provider_source_nearest_distance_min": r"WARN if distance $<0.02$",
        "provider_source_nearest_distance_p05": r"WARN if distance $<0.02$",
        "quasi_identifier_uniqueness": r"WARN if value $>0.05$",
        "diagnosis-drug compatibility": "Required value: 1.0",
        "age-diagnosis compatibility": "Required value: 1.0",
        "patient_age_distribution: js_divergence": (
            r"WARN $\geq 0.1$; FAIL $\geq 0.2$"
        ),
        "diagnosis_chapter_distribution: js_divergence": (
            "Descriptive; no threshold"
        ),
        "procedure_longitudinal_continuity: continuity_rate": (
            "Descriptive; no threshold"
        ),
    }

    row_map: dict[tuple[str, str, str], pd.Series] = {}
    priority_keys: list[tuple[str, str]] = []
    representative_keys: list[tuple[str, str]] = []
    priority_statuses = {"WARN", "FAIL", "EXPECTED_FRAUD_SIGNAL"}
    for _, row in frame.iterrows():
        evidence_class = str(row["evidence_class"])
        metric = str(row["metric_or_check"])
        scope = str(row["dataset_scope"])
        map_key = (scope, evidence_class, metric)
        if map_key in row_map:
            raise ValueError(
                "Validation table contains a duplicate scope/class/metric row: "
                f"{map_key!r}"
            )
        row_map[map_key] = row

    for _, row in selected.iterrows():
        evidence_class = str(row["evidence_class"])
        metric = str(row["metric_or_check"])
        key = (evidence_class, metric)
        destination = (
            priority_keys
            if str(row["status"]) in priority_statuses
            else representative_keys
        )
        if key not in destination:
            destination.append(key)

    def evidence_cell(row: pd.Series | None) -> str:
        if row is None:
            return "--"
        numerator_value = _strict_float(row["numerator"], "validation numerator")
        denominator_value = _strict_float(
            row["denominator"], "validation denominator"
        )
        numerator = _fmt_number(
            numerator_value,
            digits=0 if numerator_value.is_integer() else 6,
        )
        denominator = _fmt_number(
            denominator_value,
            digits=0 if denominator_value.is_integer() else 6,
        )
        value_number = _strict_float(row["value"], "validation value")
        value = _fmt_number(value_number, digits=6 if abs(value_number) < 0.01 else 3)
        return f"{numerator}/{denominator} ({value})"

    def integer_count(row: pd.Series, field: str) -> int:
        value = _clean_optional_number(row.get(field))
        return 0 if value == "" else int(float(value))

    def outcome(
        clean: pd.Series | None,
        injected: pd.Series | None,
        *,
        representative: bool,
    ) -> str:
        if injected is not None and str(injected["status"]) == "EXPECTED_FRAUD_SIGNAL":
            return (
                "Injected: expected signal; W/F/E/U = "
                f"{integer_count(injected, 'warning_count')}/"
                f"{integer_count(injected, 'failure_count')}/"
                f"{integer_count(injected, 'expected_fraud_signal_count')}/"
                f"{integer_count(injected, 'unjustified_failure_count')}"
            )
        rows = [row for row in (clean, injected) if row is not None]
        statuses = "/".join(str(row["status"]) for row in rows)
        count_text = "/".join(
            str(integer_count(row, "warning_count"))
            + "/"
            + str(integer_count(row, "failure_count"))
            for row in rows
        )
        if len(rows) == 2 and count_text.split("/")[:2] == count_text.split("/")[2:]:
            count_text = "/".join(count_text.split("/")[:2]) + " each"
        result = f"{statuses}; W/F = {count_text}"
        if len(rows) == 1:
            scope = "Clean" if clean is not None else "Injected"
            result = f"{scope}: {result}"
        if representative:
            targeted = any(bool(row["directly_targeted"]) for row in rows)
            result += "; targeted" if targeted else "; not targeted"
        return result

    def panel(title: str, keys: list[tuple[str, str]], *, representative: bool) -> list[str]:
        lines = [
            f"\\textbf{{{title}}}\\par\\smallskip",
            r"\begin{tabular}{",
            r"  >{\raggedright\arraybackslash}p{0.275\textwidth}",
            r"  >{\raggedright\arraybackslash}p{0.155\textwidth}",
            r"  >{\raggedright\arraybackslash}p{0.155\textwidth}",
            r"  >{\raggedright\arraybackslash}p{0.205\textwidth}",
            r"  >{\raggedright\arraybackslash}p{0.125\textwidth}}",
            r"\toprule",
            (
                r"Evidence class and metric/check & Clean $n/N$ (value) & "
                r"Fraud-injected $n/N$ (value) & Criterion & Outcome by scope \\"
            ),
            r"\midrule",
        ]
        for evidence_class, metric in keys:
            clean = row_map.get(("clean", evidence_class, metric))
            injected = row_map.get(("fraud_injected", evidence_class, metric))
            label = (
                class_labels.get(evidence_class, evidence_class.replace("_", " "))
                + ": "
                + metric_labels.get(metric, metric.replace("_", " "))
            )
            threshold = clean if clean is not None else injected
            if threshold is None:
                raise ValueError(f"Validation table row unexpectedly missing: {metric}")
            criterion = criteria.get(
                metric,
                _latex_escape(threshold["configured_threshold"] or "per-check"),
            )
            lines.extend(
                [
                    _latex_escape(label),
                    f"& {evidence_cell(clean)}",
                    f"& {evidence_cell(injected)}",
                    f"& {criterion}",
                    f"& {outcome(clean, injected, representative=representative)} \\\\",
                    "",
                ]
            )
        lines.extend([r"\bottomrule", r"\end{tabular}"])
        return lines

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Quantitative validation evidence for the corrected "
            r"historical primary-seed-202604 diagnostic/supporting scenario.}"
            r"\label{tab:validation}"
        ),
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        "",
        *panel(
            "Panel A: All warnings and the expected injected fraud signal",
            priority_keys,
            representative=False,
        ),
        "",
        r"\medskip",
        *panel(
            "Panel B: Predeclared representative non-warning evidence",
            representative_keys,
            representative=True,
        ),
        "",
        r"\begin{minipage}{0.98\textwidth}\scriptsize",
        r"\vspace{2pt}",
        (
            "W/F/E/U denote warning, failure, expected-fraud-signal, and "
            "unjustified-failure counts, respectively. Unless marked ``targeted,'' "
            "rows were not directly targeted by calibration. The rendered panels "
            "include every warning, failure, and expected fraud signal, followed by "
            "predeclared clean/injected representatives for strict clinical "
            "consistency, directly calibrated external aggregates, indirectly "
            "constrained external aggregates, and synthetic-only longitudinal "
            "diagnostics. The complete source CSV retains all 300 rows with reference "
            "sources, interpretations, thresholds, numerators, denominators, and "
            "targeting roles. INFO rows without thresholds are descriptive; they are "
            "neither passes nor held-out validation."
        ),
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def _tex_model(frame: pd.DataFrame) -> str:
    rows = [
        [
            _latex_escape(row["evaluation_phase"]),
            _latex_escape(row["model"]),
            _fmt_number(row["outer_folds"], digits=0),
            _fmt_number(row["selection_mean"]),
            _fmt_number(row["selection_std"]),
            _fmt_number(row["pr_auc"]),
            _fmt_number(row["pr_auc_std"]),
            _fmt_number(row["roc_auc"]),
            _fmt_number(row["amount_recovered_at_1pct"]),
        ]
        for _, row in frame.iterrows()
    ]
    return _table_environment(
        caption=(
            "Development nested-temporal model comparison and separate "
            "corrected historical final-test result."
        ),
        label="tab:model_comparison",
        headers=[
            "Evaluation phase",
            "Model",
            "Folds",
            "Selection mean",
            "Selection SD",
            "PR AUC",
            "PR AUC SD",
            "ROC AUC",
            "Amount @1%",
        ],
        rows=rows,
        alignment="llrrrrrrr",
        notes=(
            "Development rows report outer-fold summaries. The corrected historical final row was evaluated "
            "after model, calibration, and operating threshold were frozen and was excluded from development "
            "selection; its "
            "bootstrap PR AUC interval is retained in the source CSV. The run-scoped access ledger does "
            "not establish campaign-wide non-access."
        ),
    )


def _tex_operational(frame: pd.DataFrame) -> str:
    selected = frame.loc[
        frame["row_type"].eq("frozen_operating_threshold")
        | pd.to_numeric(frame["review_budget"], errors="coerce").isin(
            [0.001, 0.01, 0.05, 0.1]
        )
    ]
    rows = [
        [
            _latex_escape(row["row_type"]),
            _latex_escape(row["strategy"]),
            _fmt_number(row["review_budget"]),
            _fmt_number(row["threshold"]),
            _fmt_number(row["precision"]),
            _fmt_number(row["recall"]),
            _fmt_number(row["false_positives"], digits=0),
            _fmt_number(row["fraud_amount_recovered_yen"]),
        ]
        for _, row in selected.iterrows()
    ]
    return _table_environment(
        caption="Frozen operating threshold and predeclared review-budget results.",
        label="tab:top1",
        headers=[
            "Row type",
            "Strategy",
            "Review budget",
            "Threshold",
            "Precision",
            "Recall",
            "False positives",
            "Recovered JPY",
        ],
        rows=rows,
        alignment="llrrrrrr",
        notes=(
            "Threshold derivation uses the pre-final calibration interval. Review budgets are predeclared and "
            "reported on the corrected historical diagnostic final interval, which was excluded from policy "
            "fitting, with deterministic "
            "score ties."
        ),
    )


def _tex_mechanism(frame: pd.DataFrame) -> str:
    selected = frame.loc[
        frame["evidence_type"].eq("final_test_mechanism")
        | frame["evidence_type"].eq("development_covariate_shift_challenge")
    ]
    rows = [
        [
            _latex_escape(row["evidence_type"]),
            _latex_escape(row["label"]),
            _fmt_number(row["positive_claims"], digits=0),
            _fmt_number(row["test_rows"], digits=0),
            _fmt_number(row["pr_auc"]),
            _fmt_number(row["roc_auc"]),
            _fmt_number(row["precision_at_1pct"]),
            _fmt_number(row["amount_recovered_at_1pct"]),
            _fmt_number(row["pr_auc_delta_vs_observed"]),
        ]
        for _, row in selected.iterrows()
    ]
    return _table_environment(
        caption=(
            "Per-mechanism corrected historical prior-access final-interval "
            "performance and development-only challenge evidence."
        ),
        label="tab:mechanism_challenge",
        headers=[
            "Evidence",
            "Mechanism/scenario",
            "Positives",
            "Rows",
            "PR AUC",
            "ROC AUC",
            "Precision @1%",
            "Amount @1%",
            "PR AUC delta",
        ],
        rows=rows,
        alignment="llrrrrrrr",
        notes=(
            "Mechanism rows use the corrected historical diagnostic final interval and were not used for model "
            "selection. Unseen-mechanism "
            "and full subtype results remain in the source CSV; challenge rows use a declared development fold."
        ),
    )


def _tex_sensitivity(frame: pd.DataFrame) -> str:
    rows = [
        [
            _latex_escape(row["scenario_id"]),
            _latex_escape(row["scenario_role"]),
            _fmt_number(row["requested_mutation_event_rate"]),
            _fmt_number(row["realized_unique_labeled_claim_prevalence"]),
            _latex_escape(row["selected_model"]),
            _fmt_number(row["pr_auc"]),
            _fmt_number(row["ece"]),
            _fmt_number(row["amount_recovered_at_1pct"]),
        ]
        for _, row in frame.iterrows()
    ]
    return _table_environment(
        caption=(
            "Ten-scenario robustness, sensitivity, legacy, and clinically stratified "
            "provider-permutation results."
        ),
        label="tab:sensitivity",
        headers=[
            "Scenario",
            "Role",
            "Requested rate",
            "Realized prevalence",
            "Selected model",
            "PR AUC",
            "ECE",
            "Amount @1%",
        ],
        rows=rows,
        alignment="llrrlrrr",
        notes=(
            "Requested mutation-event rate and realized unique labeled-claim prevalence use different explicit "
            "denominators. The nine ordinary corrected scenario executions reuse independently generated and "
            "fraud-injected relational source tables only after hash-validated checkpoints; their feature "
            "marts, leakage/provenance audits, modeling, and reports were rebuilt. The comparator is a "
            "separately executed clinically "
            "stratified provider permutation derived from and cryptographically bound to the "
            "primary-seed-202604 clean source, not a fully independent simpler generator."
        ),
    )


def _tex_ablation(frame: pd.DataFrame) -> str:
    rows = [
        [
            _latex_escape(row["ablation_group"]),
            _fmt_number(row["feature_count"], digits=0),
            _fmt_number(row["outer_folds"], digits=0),
            _fmt_number(row["mean_pr_auc"]),
            _fmt_number(row["std_pr_auc"]),
            _fmt_number(row["mean_amount_recovered_at_1pct"]),
            _fmt_number(row["normalized_amount_recovered_at_1pct"]),
            _fmt_number(row["amount_delta_vs_all_features"]),
        ]
        for _, row in frame.iterrows()
    ]
    return _table_environment(
        caption="Feature-family ablation under the development temporal protocol.",
        label="tab:ablation",
        headers=[
            "Feature group",
            "Features",
            "Folds",
            "PR AUC mean",
            "PR AUC SD",
            "Amount @1% mean",
            "Normalized amount",
            "Amount delta",
        ],
        rows=rows,
        alignment="lrrrrrrr",
        notes=(
            "Every row uses the same development outer temporal folds. Normalized recovery divides the exact "
            "amount-recovery metric by the all-features mean; no metric-name fallback is permitted."
        ),
    )


def _all_scenario_dependencies(*relative_paths: str) -> tuple[str, ...]:
    return tuple(
        f"{scenario_id}/{relative}"
        for scenario_id in REQUIRED_SCENARIO_IDS
        for relative in relative_paths
    )


def _figure_dependency_plan() -> dict[str, tuple[str, ...]]:
    protocol = _primary_protocol_dependencies()
    return {
        "Fig1_pipeline_flow": (
            _primary_relative("generate/manifest.json"),
            _primary_relative(
                "generate/fraud_injected/fraud_prevalence_reconciliation.json"
            ),
            _primary_relative("generate/validation_clean/validation_report_v2.csv"),
            _primary_relative(
                "generate/validation_clean/reference_fidelity_report.csv"
            ),
            _primary_relative("generate/validation_injected/validation_report_v2.csv"),
            _primary_relative(
                "generate/validation_injected/reference_fidelity_report.csv"
            ),
            *protocol,
        ),
        "Fig2_model_comparison": (
            _primary_relative("report/model_comparison.csv"),
            *protocol,
        ),
        "Fig3_top1pct_amount": (
            _primary_relative("report/metrics_summary.csv"),
            _primary_relative("report/amount_blind_metrics.csv"),
            _primary_relative("report/final_selected_vs_simple_comparator.csv"),
            *protocol,
        ),
        "Fig4_feature_importance": (
            _primary_relative("report/model_feature_importance.csv"),
            _primary_relative(
                "model/fitted_transformed_feature_audit.csv"
            ),
        ),
        "Fig5_permutation_importance": (
            _primary_relative("report/permutation_importance.csv"),
            _primary_relative("report/metrics_summary.csv"),
            *protocol,
        ),
        "Fig6_topk_recovery_curve": (
            _primary_relative("report/top_k_metrics.csv"),
            _primary_relative("report/amount_blind_top_k_metrics.csv"),
            _primary_relative("report/simple_rule_top_k_metrics.csv"),
            *protocol,
        ),
        "Fig7_calibration_curve": (
            _primary_relative("report/calibration_curve.csv"),
            *protocol,
        ),
        "Fig8_ablation": (
            _primary_relative("report/ablation_metrics.csv"),
            *protocol,
        ),
    }


def _table_dependency_plan() -> dict[str, tuple[str, ...]]:
    protocol = _primary_protocol_dependencies()
    return {
        "Table1_fraud_accounting": (
            _primary_relative("generate/fraud_mechanism_reconciliation.csv"),
        ),
        "Table2_scale_runtime_multiseed": ("aggregate_primary/multi_seed_values.csv",),
        "Table3_quantitative_validation": (
            _primary_relative("generate/validation_clean/validation_report_v2.csv"),
            _primary_relative(
                "generate/validation_clean/reference_fidelity_report.csv"
            ),
            _primary_relative("generate/validation_injected/validation_report_v2.csv"),
            _primary_relative(
                "generate/validation_injected/reference_fidelity_report.csv"
            ),
        ),
        "Table4_temporal_model_evaluation": (
            _primary_relative("report/model_comparison.csv"),
            _primary_relative("report/metrics_summary.csv"),
            _primary_relative("report/bootstrap_confidence_intervals.csv"),
            *protocol,
        ),
        "Table5_operational_thresholds": (
            _primary_relative("report/top_k_metrics.csv"),
            _primary_relative("report/threshold_metrics.csv"),
            *protocol,
        ),
        "Table6_mechanism_challenge": (
            _primary_relative("report/per_mechanism_metrics.csv"),
            _primary_relative("report/challenge_unseen_fraud_type.csv"),
            _primary_relative("report/challenge_shifted_distribution.csv"),
            *protocol,
        ),
        "Table7_sensitivity_comparator": _all_scenario_dependencies(
            "report/metrics_summary.csv",
            "generate/fraud_injected/fraud_prevalence_reconciliation.json",
            "generate/performance_report.json",
            "model/experiment_manifest.json",
            "model/final_test_access.json",
        ),
        "Table8_temporal_ablation": (
            _primary_relative("report/ablation_metrics.csv"),
            *protocol,
        ),
    }


def _canonical_run_source_dependency_paths() -> tuple[str, ...]:
    plans = (*_figure_dependency_plan().values(), *_table_dependency_plan().values())
    return tuple(sorted({relative for paths in plans for relative in paths}))


def _canonical_run_context_dependency_paths() -> tuple[str, ...]:
    """Files whose validated identities decide whether and how assets are emitted."""

    paths = {
        "execution_identity.json",
        "orchestration_plan.json",
        "orchestration_completion.json",
        "aggregate_primary/multi_seed_manifest.json",
    }
    aggregate_names = (
        "multi_seed_values.csv",
        "multi_seed_summary.csv",
        "multi_seed_exclusions.csv",
        "multi_seed_per_mechanism_values.csv",
        "multi_seed_per_mechanism_summary.csv",
        "multi_seed_fraud_mechanism_values.csv",
        "multi_seed_fraud_mechanism_summary.csv",
        "multi_seed_fraud_subtype_values.csv",
        "multi_seed_fraud_subtype_summary.csv",
        "multi_seed_fidelity_values.csv",
        "multi_seed_fidelity_summary.csv",
    )
    paths.update(f"aggregate_primary/{name}" for name in aggregate_names)
    for scenario_id in REQUIRED_SCENARIO_IDS:
        paths.update(
            {
                f"{scenario_id}/scenario_manifest.json",
                f"{scenario_id}/scenario_completion.json",
                f"{scenario_id}/generate/manifest.json",
                f"{scenario_id}/model/experiment_manifest.json",
            }
        )
        paths.update(f"{scenario_id}/checkpoints/{stage}.json" for stage in STAGE_ORDER)
    return tuple(sorted(paths))


def _figure_builds(context: RunContext) -> list[FigureBuild]:
    primary = (PRIMARY_SCENARIO_ID,)
    dependencies = _figure_dependency_plan()
    feature_importance = _build_feature_importance_source(context)
    feature_title, _, _, feature_caption = _feature_importance_presentation(
        feature_importance
    )
    return [
        FigureBuild(
            "Fig1_pipeline_flow",
            "fig:pipeline",
            "Fig1_pipeline_flow",
            "Corrected benchmark evidence pipeline",
            (
                "End-to-end corrected evidence pipeline. Counts are read from the checkpointed primary generation, "
                "validation, and frozen-model manifests. Quantitative validation contains 300 rows (140 clean and 160 "
                "fraud-injected), of which 136 are the internal integrity, reconciliation, or privacy-governance subset; "
                "each historical diagnostic final interval has one post-freeze access within its isolated execution."
            ),
            _build_pipeline_source(context),
            primary,
            dependencies["Fig1_pipeline_flow"],
            _render_pipeline,
        ),
        FigureBuild(
            "Fig2_model_comparison",
            "fig:model_comparison",
            "Fig2_model_comparison",
            "Development model comparison",
            (
                "Model selection on five outer temporal folds, shown as mean injected amount recovered at the "
                "1% review budget with fold-to-fold standard deviation. The final interval is excluded."
            ),
            _build_model_comparison_source(context),
            primary,
            dependencies["Fig2_model_comparison"],
            _render_model_comparison,
        ),
        FigureBuild(
            "Fig3_top1pct_amount",
            "fig:top1pct",
            "Fig3_top1pct_amount",
            "Operational amount recovery at a fixed review budget",
            (
                "Injected amount recovered at the predeclared top-1% review budget on the corrected historical final temporal "
                "interval, which was excluded from model selection, for the selected model, its "
                "amount-blind counterpart, and an auditable rule comparator."
            ),
            _build_top1_amount_source(context),
            primary,
            dependencies["Fig3_top1pct_amount"],
            _render_top1_amount,
        ),
        FigureBuild(
            "Fig4_feature_importance",
            "fig:feature_importance",
            "Fig4_feature_importance",
            feature_title,
            feature_caption,
            feature_importance,
            primary,
            dependencies["Fig4_feature_importance"],
            _render_feature_importance,
        ),
        FigureBuild(
            "Fig5_permutation_importance",
            "fig:perm_importance",
            "Fig5_permutation_importance",
            "Repeated permutation importance",
            (
                "Top raw feature families by average-precision decrease under repeated permutations on the corrected "
                "historical final temporal interval using frozen calibrated probabilities. The source states the "
                "baseline, repeat count, score scale, and scope; error bars are repeat standard deviations."
            ),
            _build_permutation_source(context),
            primary,
            dependencies["Fig5_permutation_importance"],
            _render_permutation,
        ),
        FigureBuild(
            "Fig6_topk_recovery_curve",
            "fig:topk_curve",
            "Fig6_topk_recovery_curve",
            "Review-budget recovery curves",
            (
                "Recovered injected amount as review capacity increases from 0.1% to 10% of final-interval "
                "claims for the selected model, amount-blind analysis, and auditable rule comparator."
            ),
            _build_topk_source(context),
            primary,
            dependencies["Fig6_topk_recovery_curve"],
            _render_topk,
        ),
        FigureBuild(
            "Fig7_calibration_curve",
            "fig:calibration",
            "Fig7_calibration_curve",
            "Final-interval calibration",
            (
                "Reliability curve for probabilities calibrated on the pre-final calibration interval and "
                "evaluated on the corrected historical final temporal interval. Marker area is proportional to bin count."
            ),
            _build_calibration_source(context),
            primary,
            dependencies["Fig7_calibration_curve"],
            _render_calibration,
        ),
        FigureBuild(
            "Fig8_ablation",
            "fig:ablation",
            "Fig8_ablation",
            "Temporal feature-family ablation",
            (
                "Feature-family ablation on frozen pre-final development temporal folds. "
                "Panels report non-interpolated average precision and exact injected-amount recovery at the 1% "
                "review budget separately; amount is normalized by the all-features mean over the same folds, "
                "with the denominator stated in the source CSV."
            ),
            _build_ablation_source(context),
            primary,
            dependencies["Fig8_ablation"],
            _render_ablation,
        ),
    ]


def _table_builds(context: RunContext, ablation: pd.DataFrame) -> list[TableBuild]:
    primary = (PRIMARY_SCENARIO_ID,)
    dependencies = _table_dependency_plan()
    return [
        TableBuild(
            "Table1_fraud_accounting",
            "tab:fraud_types",
            "Table1_fraud_accounting",
            _build_fraud_table_source(context),
            primary,
            dependencies["Table1_fraud_accounting"],
            _tex_fraud,
        ),
        TableBuild(
            "Table2_scale_runtime_multiseed",
            "tab:scale",
            "Table2_scale_runtime_multiseed",
            _build_scale_table_source(context),
            PRIMARY_SCENARIO_IDS,
            dependencies["Table2_scale_runtime_multiseed"],
            _tex_scale,
        ),
        TableBuild(
            "Table3_quantitative_validation",
            "tab:validation",
            "Table3_quantitative_validation",
            _build_validation_table_source(context),
            primary,
            dependencies["Table3_quantitative_validation"],
            _tex_validation,
        ),
        TableBuild(
            "Table4_temporal_model_evaluation",
            "tab:model_comparison",
            "Table4_temporal_model_evaluation",
            _build_model_table_source(context),
            primary,
            dependencies["Table4_temporal_model_evaluation"],
            _tex_model,
        ),
        TableBuild(
            "Table5_operational_thresholds",
            "tab:top1",
            "Table5_operational_thresholds",
            _build_operational_table_source(context),
            primary,
            dependencies["Table5_operational_thresholds"],
            _tex_operational,
        ),
        TableBuild(
            "Table6_mechanism_challenge",
            "tab:mechanism_challenge",
            "Table6_mechanism_challenge",
            _build_mechanism_table_source(context),
            primary,
            dependencies["Table6_mechanism_challenge"],
            _tex_mechanism,
        ),
        TableBuild(
            "Table7_sensitivity_comparator",
            "tab:sensitivity",
            "Table7_sensitivity_comparator",
            _build_sensitivity_table_source(context),
            REQUIRED_SCENARIO_IDS,
            dependencies["Table7_sensitivity_comparator"],
            _tex_sensitivity,
        ),
        TableBuild(
            "Table8_temporal_ablation",
            "tab:ablation",
            "Table8_temporal_ablation",
            ablation.copy(),
            primary,
            dependencies["Table8_temporal_ablation"],
            _tex_ablation,
        ),
    ]


def _payload_descriptor(context: RunContext, payload: Payload) -> dict[str, object]:
    relative = _require_within(
        payload.target, context.project_root, payload.artifact_kind
    ).relative_to(context.project_root)
    _safe_relative(payload.archive_path, "archive path")
    return {
        "artifact_kind": payload.artifact_kind,
        "source_project_relative": relative.as_posix(),
        "archive_path": payload.archive_path,
        "sha256": _sha256_bytes(payload.data),
        "size_bytes": len(payload.data),
    }


def _support_payloads(
    context: RunContext,
    kind: str,
    paths: Sequence[Path],
) -> list[Payload]:
    allowed = SUPPORT_SUFFIXES[kind]
    payloads: list[Payload] = []
    for path in paths:
        path = _require_within(path, context.project_root, kind)
        if not path.is_file() or path.suffix.lower() not in allowed:
            raise ValueError(f"Unsupported or missing {kind} file: {path}")
        relative = path.relative_to(context.project_root).as_posix()
        # Preserve the project-relative layout.  In particular, journal class,
        # bibliography style, bibliography, figure, and table paths must resolve
        # exactly as they do in the clean-room source tree.
        payloads.append(Payload(kind, path, relative, path.read_bytes()))
    return payloads


def _validate_support_reference(
    *,
    project_root: Path,
    allowed_sources: set[str],
    relative_value: object,
    sha256_value: object,
    size_value: object,
    context: str,
) -> None:
    source = _resolve_support_reference(
        project_root=project_root,
        relative_value=relative_value,
        sha256_value=sha256_value,
        size_value=size_value,
        context=context,
    )
    relative_text = source.relative_to(project_root).as_posix()
    if relative_text not in allowed_sources:
        raise ValueError(f"{context} is omitted from its supporting-artifact registry")


def _resolve_support_reference(
    *,
    project_root: Path,
    relative_value: object,
    sha256_value: object,
    size_value: object,
    context: str,
) -> Path:
    relative_text = str(relative_value)
    relative = _safe_relative(relative_text, context)
    if relative.as_posix() != relative_text:
        raise ValueError(f"{context} is not a canonical project-relative path")
    source = _require_within(project_root / relative, project_root, context)
    if (
        not source.is_file()
        or _require_hex(sha256_value, 64, f"{context}.sha256") != _sha256_file(source)
        or _strict_int(size_value, f"{context}.size_bytes") != source.stat().st_size
    ):
        raise ValueError(f"{context} hash/size does not match the registered file")
    return source


def _expand_supporting_evidence(
    project_root: Path,
    normalized_support: dict[str, tuple[Path, ...]],
) -> dict[str, tuple[Path, ...]]:
    """Auto-register files transitively referenced by canonical evidence reports."""

    expanded = {kind: set(paths) for kind, paths in normalized_support.items()}
    test_reports = [
        path
        for path in normalized_support["test_evidence"]
        if path.suffix.lower() == ".json"
        and _read_json(path).get("schema_version") == "revision-test-evidence-v1"
    ]
    qa_reports = [
        path
        for path in normalized_support["pdf_qa_report"]
        if path.suffix.lower() == ".json"
        and _read_json(path).get("schema_version") == "pdf-qa-v1"
    ]
    if len(test_reports) > 1 or len(qa_reports) > 1:
        raise ValueError("Supporting evidence contains duplicate canonical reports")

    if test_reports:
        report = _read_json(test_reports[0])
        commands = report.get("commands")
        if not isinstance(commands, list) or not commands:
            raise ValueError("Canonical test evidence lacks command records")
        for command_index, command in enumerate(commands, start=1):
            if not isinstance(command, dict):
                raise ValueError(
                    "Canonical test evidence contains a malformed command record"
                )
            references = [
                (
                    command.get("log_project_relative"),
                    command.get("log_sha256"),
                    command.get("log_size_bytes"),
                    f"test command {command_index} log",
                )
            ]
            outputs = command.get("produced_outputs", [])
            if not isinstance(outputs, list):
                raise ValueError(
                    "Canonical test evidence has malformed produced outputs"
                )
            for output_index, output in enumerate(outputs, start=1):
                if not isinstance(output, dict):
                    raise ValueError(
                        "Canonical test evidence contains a malformed output record"
                    )
                references.append(
                    (
                        output.get("project_relative"),
                        output.get("sha256"),
                        output.get("size_bytes"),
                        f"test command {command_index} output {output_index}",
                    )
                )
            for relative, digest, size, context in references:
                source = _resolve_support_reference(
                    project_root=project_root,
                    relative_value=relative,
                    sha256_value=digest,
                    size_value=size,
                    context=context,
                )
                if source.suffix.lower() not in SUPPORT_SUFFIXES["test_evidence"]:
                    raise ValueError(
                        f"Unsupported transitive test-evidence file: {source}"
                    )
                expanded["test_evidence"].add(source)

    if qa_reports:
        report = _read_json(qa_reports[0])
        references = [
            (
                report.get("inspection_attestation_project_relative"),
                report.get("inspection_attestation_sha256"),
                report.get("inspection_attestation_size_bytes"),
                "PDF-QA inspection attestation",
            )
        ]
        pdfs = report.get("pdfs")
        if not isinstance(pdfs, list) or not pdfs:
            raise ValueError("Canonical PDF-QA evidence lacks PDF records")
        for pdf_index, pdf in enumerate(pdfs, start=1):
            if not isinstance(pdf, dict):
                raise ValueError(
                    "Canonical PDF-QA evidence contains a malformed PDF record"
                )
            pages = pdf.get("rendered_pages")
            if not isinstance(pages, list) or not pages:
                raise ValueError(
                    "Canonical PDF-QA evidence lacks rendered-page records"
                )
            for page_index, page in enumerate(pages, start=1):
                if not isinstance(page, dict):
                    raise ValueError(
                        "Canonical PDF-QA evidence contains a malformed page record"
                    )
                references.append(
                    (
                        page.get("render_project_relative"),
                        page.get("render_sha256"),
                        page.get("render_size_bytes"),
                        f"PDF-QA PDF {pdf_index} page {page_index}",
                    )
                )
        for relative, digest, size, context in references:
            source = _resolve_support_reference(
                project_root=project_root,
                relative_value=relative,
                sha256_value=digest,
                size_value=size,
                context=context,
            )
            if source.suffix.lower() not in SUPPORT_SUFFIXES["pdf_qa_report"]:
                raise ValueError(f"Unsupported transitive PDF-QA file: {source}")
            expanded["pdf_qa_report"].add(source)

    return {
        kind: tuple(
            sorted(paths, key=lambda path: path.relative_to(project_root).as_posix())
        )
        for kind, paths in expanded.items()
    }


def _validate_support_reference_closure(
    project_root: Path,
    normalized_support: dict[str, tuple[Path, ...]],
) -> None:
    """Require every log, compiled PDF, attestation, and rendered page in the reports."""

    registered = {
        kind: {path.relative_to(project_root).as_posix() for path in paths}
        for kind, paths in normalized_support.items()
    }
    test_reports = [
        path
        for path in normalized_support["test_evidence"]
        if path.suffix.lower() == ".json"
        and _read_json(path).get("schema_version") == "revision-test-evidence-v1"
    ]
    qa_reports = [
        path
        for path in normalized_support["pdf_qa_report"]
        if path.suffix.lower() == ".json"
        and _read_json(path).get("schema_version") == "pdf-qa-v1"
    ]
    if len(test_reports) != 1 or len(qa_reports) != 1:
        raise ValueError(
            "Supporting-evidence closure requires one canonical test and PDF-QA report"
        )

    test_report = _read_json(test_reports[0])
    commands = test_report.get("commands")
    if not isinstance(commands, list) or not commands:
        raise ValueError("Canonical test evidence lacks command records")
    for command_index, command in enumerate(commands, start=1):
        if not isinstance(command, dict):
            raise ValueError(
                "Canonical test evidence contains a malformed command record"
            )
        _validate_support_reference(
            project_root=project_root,
            allowed_sources=registered["test_evidence"],
            relative_value=command.get("log_project_relative"),
            sha256_value=command.get("log_sha256"),
            size_value=command.get("log_size_bytes"),
            context=f"test command {command_index} log",
        )
        outputs = command.get("produced_outputs", [])
        if not isinstance(outputs, list):
            raise ValueError("Canonical test evidence has malformed produced outputs")
        for output_index, output in enumerate(outputs, start=1):
            if not isinstance(output, dict):
                raise ValueError(
                    "Canonical test evidence contains a malformed output record"
                )
            _validate_support_reference(
                project_root=project_root,
                allowed_sources=registered["test_evidence"],
                relative_value=output.get("project_relative"),
                sha256_value=output.get("sha256"),
                size_value=output.get("size_bytes"),
                context=f"test command {command_index} output {output_index}",
            )

    qa_report = _read_json(qa_reports[0])
    _validate_support_reference(
        project_root=project_root,
        allowed_sources=registered["pdf_qa_report"],
        relative_value=qa_report.get("inspection_attestation_project_relative"),
        sha256_value=qa_report.get("inspection_attestation_sha256"),
        size_value=qa_report.get("inspection_attestation_size_bytes"),
        context="PDF-QA inspection attestation",
    )
    pdfs = qa_report.get("pdfs")
    if not isinstance(pdfs, list) or not pdfs:
        raise ValueError("Canonical PDF-QA evidence lacks PDF records")
    for pdf_index, pdf in enumerate(pdfs, start=1):
        if not isinstance(pdf, dict):
            raise ValueError(
                "Canonical PDF-QA evidence contains a malformed PDF record"
            )
        pages = pdf.get("rendered_pages")
        if not isinstance(pages, list) or not pages:
            raise ValueError("Canonical PDF-QA evidence lacks rendered-page records")
        for page_index, page in enumerate(pages, start=1):
            if not isinstance(page, dict):
                raise ValueError(
                    "Canonical PDF-QA evidence contains a malformed page record"
                )
            _validate_support_reference(
                project_root=project_root,
                allowed_sources=registered["pdf_qa_report"],
                relative_value=page.get("render_project_relative"),
                sha256_value=page.get("render_sha256"),
                size_value=page.get("render_size_bytes"),
                context=f"PDF-QA PDF {pdf_index} page {page_index}",
            )


def _marked_source_provenance(
    project_root: Path,
    sources: dict[str, Path | None],
    *,
    allow_incomplete: bool,
) -> dict[str, object]:
    if any(path is None for path in sources.values()):
        if not allow_incomplete:
            raise ValueError("Marked-source provenance lacks a required source")
        return {
            "generator": "UNAVAILABLE_DEVELOPMENT_ONLY",
            "submitted_source_project_relative": "",
            "submitted_source_sha256": "",
            "revised_source_project_relative": "",
            "revised_source_sha256": "",
            "marked_source_project_relative": "",
            "marked_source_sha256": "",
            "generation_argv": [],
        }
    submitted = sources["submitted"]
    revised = sources["revised"]
    marked = sources["marked"]
    assert submitted is not None and revised is not None and marked is not None
    for label, path in [
        ("submitted", submitted),
        ("revised", revised),
        ("marked", marked),
    ]:
        if not path.is_file() or path.suffix.lower() != ".tex":
            raise ValueError(
                f"{label} marked-source provenance input must be a TeX file: {path}"
            )
    revised_text = revised.read_text(encoding="utf-8")
    marked_text = marked.read_text(encoding="utf-8")
    if re.search(r"\\DIF(?:add|del|addbegin|delbegin)", revised_text):
        raise ValueError("The clean revised manuscript contains latexdiff markup")
    if not re.search(r"\\DIF(?:add|del|addbegin|delbegin)", marked_text):
        raise ValueError("The marked manuscript source contains no latexdiff markup")
    if revised.read_bytes() == marked.read_bytes():
        raise ValueError("The clean and marked manuscript sources are byte-identical")
    submitted_relative = submitted.relative_to(project_root).as_posix()
    revised_relative = revised.relative_to(project_root).as_posix()
    marked_relative = marked.relative_to(project_root).as_posix()
    command = ["latexdiff", "--no-label", submitted_relative, revised_relative]
    try:
        completed = subprocess.run(
            command,
            cwd=project_root,
            check=False,
            capture_output=True,
        )
    except OSError as exc:
        raise ValueError(
            "Unable to execute latexdiff for marked-source verification"
        ) from exc
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"latexdiff marked-source verification failed: {stderr}")
    if completed.stdout != marked.read_bytes():
        raise ValueError(
            "Marked manuscript bytes are not the exact output of the declared latexdiff command"
        )
    return {
        "generator": "latexdiff",
        "submitted_source_project_relative": submitted_relative,
        "submitted_source_sha256": _sha256_file(submitted),
        "revised_source_project_relative": revised_relative,
        "revised_source_sha256": _sha256_file(revised),
        "marked_source_project_relative": marked_relative,
        "marked_source_sha256": _sha256_file(marked),
        "generation_argv": [
            *command,
            ">",
            marked_relative,
        ],
    }


def _canonical_generation_argv(
    project_root: Path,
    output_root: Path,
    manuscript_dir: Path,
    manuscript_sources: Sequence[Path],
    test_evidence: Sequence[Path],
    pdf_qa_reports: Sequence[Path],
    submitted_source: Path | None,
    revised_source: Path | None,
    marked_source: Path | None,
    *,
    allow_incomplete_supporting_evidence: bool,
) -> list[str]:
    argv = [
        "python",
        SCRIPT_PROJECT_RELATIVE,
        "--project-root",
        ".",
        "--output-root",
        output_root.relative_to(project_root).as_posix(),
        "--manuscript-dir",
        manuscript_dir.relative_to(project_root).as_posix(),
        "--overwrite",
    ]
    for flag, paths in [
        ("--manuscript-source", manuscript_sources),
        ("--test-evidence", test_evidence),
        ("--pdf-qa-report", pdf_qa_reports),
    ]:
        for path in sorted(paths, key=lambda item: item.as_posix()):
            argv.extend([flag, path.relative_to(project_root).as_posix()])
    if allow_incomplete_supporting_evidence:
        argv.append("--allow-incomplete-supporting-evidence")
    for flag, path in [
        ("--submitted-source", submitted_source),
        ("--revised-source", revised_source),
        ("--marked-source", marked_source),
    ]:
        if path is not None:
            argv.extend([flag, path.relative_to(project_root).as_posix()])
    return argv


def generate_assets(
    *,
    project_root: Path,
    output_root: Path,
    manuscript_dir: Path,
    manifest_path: Path | None,
    manuscript_sources: Sequence[Path],
    test_evidence: Sequence[Path],
    pdf_qa_reports: Sequence[Path],
    submitted_source: Path | None,
    revised_source: Path | None,
    marked_source: Path | None,
    selected_figure_ids: Sequence[str] = (),
    selected_table_ids: Sequence[str] = (),
    overwrite: bool,
    verify_existing: bool = False,
    allow_incomplete_supporting_evidence: bool,
) -> Path:
    project_root = project_root.resolve()
    output_root = _require_within(output_root, project_root, "output root")
    manuscript_dir = _require_within(
        manuscript_dir, project_root, "manuscript directory"
    )
    canonical_manifest = (
        output_root / "manuscript_assets" / "manuscript_asset_manifest.json"
    )
    manifest_path = (
        canonical_manifest if manifest_path is None else manifest_path.resolve()
    )
    if manifest_path != canonical_manifest:
        raise ValueError(
            "The manuscript asset manifest must use the canonical output-root path: "
            f"{canonical_manifest}"
        )
    script_path = (project_root / SCRIPT_PROJECT_RELATIVE).resolve()
    if Path(__file__).resolve() != script_path or not script_path.is_file():
        raise ValueError(
            f"Generator must run from the canonical project script: {script_path}"
        )
    script_dependency_snapshot = _snapshot_startup_script(project_root, script_path)

    normalized_support = {
        "manuscript_source": tuple(
            _require_within(path.resolve(), project_root, "manuscript source")
            for path in manuscript_sources
        ),
        "test_evidence": tuple(
            _require_within(path.resolve(), project_root, "test evidence")
            for path in test_evidence
        ),
        "pdf_qa_report": tuple(
            _require_within(path.resolve(), project_root, "PDF QA report")
            for path in pdf_qa_reports
        ),
    }
    requested_support = normalized_support
    normalized_support = _expand_supporting_evidence(project_root, normalized_support)
    normalized_marked_sources: dict[str, Path | None] = {}
    for name, path in [
        ("submitted", submitted_source),
        ("revised", revised_source),
        ("marked", marked_source),
    ]:
        normalized_marked_sources[name] = (
            None
            if path is None
            else _require_within(
                path.resolve(), project_root, f"{name} manuscript source"
            )
        )
    if not allow_incomplete_supporting_evidence:
        missing = [kind for kind, paths in normalized_support.items() if not paths]
        if missing:
            raise ValueError(
                "Release-ready generation requires at least one supporting file for every kind; "
                f"missing={missing}. Use --allow-incomplete-supporting-evidence only for pre-manuscript development."
            )
        missing_marked = [
            name for name, path in normalized_marked_sources.items() if path is None
        ]
        if missing_marked:
            raise ValueError(
                "Release-ready generation requires submitted, revised, and marked manuscript sources; "
                f"missing={missing_marked}"
            )
        registered_sources = set(normalized_support["manuscript_source"])
        unregistered_marked = [
            name
            for name, path in normalized_marked_sources.items()
            if path not in registered_sources
        ]
        if unregistered_marked:
            raise ValueError(
                "Submitted/revised/marked provenance sources must also be registered as manuscript_source "
                f"artifacts: {unregistered_marked}"
            )
        source_suffixes = {path.suffix.lower() for path in registered_sources}
        missing_local_dependencies = sorted(
            {".tex", ".bib", ".cls", ".bst"} - source_suffixes
        )
        if missing_local_dependencies:
            raise ValueError(
                "Release-ready manuscript sources lack local LaTeX dependencies: "
                f"{missing_local_dependencies}"
            )
        registered_source_relatives = {
            path.relative_to(project_root).as_posix() for path in registered_sources
        }
        canonical_sources = {
            "jdsa_manuscript_v12_revision/manuscript.tex",
            "jdsa_manuscript_v12_revision/manuscript_marked.tex",
            "jdsa_manuscript_v12_revision/references.bib",
            "jdsa_manuscript_v12_revision/sn-basic.bst",
            "jdsa_manuscript_v12_revision/sn-jnl.cls",
            "revision_response/response_to_reviewers.tex",
        }
        missing_canonical_sources = sorted(
            canonical_sources - registered_source_relatives
        )
        if missing_canonical_sources:
            raise ValueError(
                "Release-ready manuscript sources omit canonical TeX files: "
                f"{missing_canonical_sources}"
            )
        submitted_relative = (
            normalized_marked_sources["submitted"].relative_to(project_root).as_posix()
        )
        revised_relative = (
            normalized_marked_sources["revised"].relative_to(project_root).as_posix()
        )
        marked_relative = (
            normalized_marked_sources["marked"].relative_to(project_root).as_posix()
        )
        if (
            not submitted_relative.startswith("jdsa_manuscript_v11_final/")
            or revised_relative != "jdsa_manuscript_v12_revision/manuscript.tex"
            or marked_relative != "jdsa_manuscript_v12_revision/manuscript_marked.tex"
        ):
            raise ValueError("Marked-source provenance paths are not canonical")
        canonical_support_schemas = {
            "test_evidence": "revision-test-evidence-v1",
            "pdf_qa_report": "pdf-qa-v1",
        }
        for kind, schema in canonical_support_schemas.items():
            matching = [
                path
                for path in normalized_support[kind]
                if path.suffix.lower() == ".json"
                and _read_json(path).get("schema_version") == schema
            ]
            if len(matching) != 1:
                raise ValueError(
                    f"Release-ready {kind} must include exactly one {schema} JSON report"
                )
            if _read_json(matching[0]).get("status") != "PASS":
                raise ValueError(
                    f"Release-ready {kind} canonical report does not declare PASS"
                )
        _validate_support_reference_closure(project_root, normalized_support)

    canonical_asset_dependencies = _canonical_run_source_dependency_paths()
    canonical_run_dependencies = tuple(
        sorted(
            set(canonical_asset_dependencies)
            | set(_canonical_run_context_dependency_paths())
        )
    )
    run_dependency_snapshot = _snapshot_run_dependencies(
        output_root,
        canonical_run_dependencies,
    )
    dependency_guards = (
        (output_root, run_dependency_snapshot),
        (project_root, script_dependency_snapshot),
    )
    fingerprint, code_commit, run_ids, aggregate = _validate_run_root(
        project_root, output_root
    )
    generation_argv = _canonical_generation_argv(
        project_root,
        output_root,
        manuscript_dir,
        requested_support["manuscript_source"],
        requested_support["test_evidence"],
        requested_support["pdf_qa_report"],
        normalized_marked_sources["submitted"],
        normalized_marked_sources["revised"],
        normalized_marked_sources["marked"],
        allow_incomplete_supporting_evidence=allow_incomplete_supporting_evidence,
    )
    context = RunContext(
        project_root=project_root,
        output_root=output_root,
        manuscript_dir=manuscript_dir,
        manifest_path=manifest_path,
        execution_fingerprint=fingerprint,
        code_commit=code_commit,
        run_ids=run_ids,
        aggregate_manifest=aggregate,
        generation_argv=generation_argv,
        run_dependency_snapshot=run_dependency_snapshot,
    )

    figure_builds = _figure_builds(context)
    ablation_source = next(
        build.frame for build in figure_builds if build.figure_id == "Fig8_ablation"
    )
    table_builds = _table_builds(context, ablation_source)
    declared_run_dependencies = tuple(
        sorted(
            {
                relative
                for build in (*figure_builds, *table_builds)
                for relative in build.dependency_paths
            }
        )
    )
    if declared_run_dependencies != canonical_asset_dependencies:
        raise ValueError(
            "Asset registry dependencies differ from the canonical pre-build snapshot"
        )
    known_figure_ids = {build.figure_id for build in figure_builds}
    known_table_ids = {build.table_id for build in table_builds}
    if (
        known_figure_ids != set(FIGURE_PLOT_FUNCTION_BY_ID)
        or known_table_ids != set(TABLE_RENDER_FUNCTION_BY_ID)
    ):
        raise ValueError(
            "Figure/table regeneration function registry is incomplete"
        )
    registered_ids = known_figure_ids | known_table_ids
    if registered_ids != set(EXPECTED_SOURCE_COLUMNS) or registered_ids != set(
        EXPECTED_SOURCE_ROW_RANGES
    ):
        raise ValueError("Figure/table registry and canonical source schemas differ")
    for build in figure_builds:
        _validate_exact_source_schema(build.figure_id, build.frame)
    for build in table_builds:
        _validate_exact_source_schema(build.table_id, build.frame)
    unknown_figures = sorted(set(selected_figure_ids) - known_figure_ids)
    unknown_tables = sorted(set(selected_table_ids) - known_table_ids)
    if unknown_figures or unknown_tables:
        raise ValueError(
            "Unknown manuscript asset selector: "
            f"figures={unknown_figures}, tables={unknown_tables}"
        )
    payloads: list[Payload] = [
        Payload(
            "figure_generation_script",
            script_path,
            SCRIPT_ARCHIVE_PATH,
            _SCRIPT_STARTUP_BYTES,
        )
    ]
    figure_records: list[dict[str, object]] = []
    table_records: list[dict[str, object]] = []

    for build in figure_builds:
        _validate_declared_coverage(build.scenario_ids, build.dependency_paths)
        dependencies = _dependency_records(context, build.dependency_paths)
        figure_dir = manuscript_dir / "figures"
        source_target = figure_dir / "source_data" / f"{build.stem}_source.csv"
        png_target = figure_dir / f"{build.stem}.png"
        pdf_target = figure_dir / f"{build.stem}.pdf"
        caption_target = figure_dir / "captions" / f"{build.stem}_caption.json"
        source_archive = source_target.relative_to(project_root).as_posix()
        png_archive = png_target.relative_to(project_root).as_posix()
        pdf_archive = pdf_target.relative_to(project_root).as_posix()
        caption_archive = caption_target.relative_to(project_root).as_posix()
        record_argv = [*generation_argv, "--figure-id", build.figure_id]
        source_data = _csv_bytes(build.frame)
        png_data, pdf_data = _render_figure_bytes(build.renderer(build.frame.copy()))
        caption_payload = {
            "schema_version": CAPTION_SCHEMA,
            "figure_id": build.figure_id,
            "manuscript_label": build.manuscript_label,
            "latex_path": f"figures/{build.stem}.pdf",
            "title": build.title,
            "caption": build.caption,
            "source_csv_archive_path": source_archive,
            "source_columns": [str(column) for column in build.frame.columns],
            "source_row_count": len(build.frame),
            "generation_script_archive_path": SCRIPT_ARCHIVE_PATH,
            "generation_script": SCRIPT_PROJECT_RELATIVE,
            "plot_function": FIGURE_PLOT_FUNCTION_BY_ID[build.figure_id],
            "scenario_ids": list(build.scenario_ids),
            "run_ids": _scenario_run_ids(context, build.scenario_ids),
            "source_dependencies": dependencies,
            "generation_argv": record_argv,
        }
        caption_data = _json_bytes(caption_payload)
        payloads.extend(
            [
                Payload(
                    "figure_source_csv", source_target, source_archive, source_data
                ),
                Payload("figure_png", png_target, png_archive, png_data),
                Payload("figure_pdf", pdf_target, pdf_archive, pdf_data),
                Payload(
                    "figure_caption_metadata",
                    caption_target,
                    caption_archive,
                    caption_data,
                ),
            ]
        )
        figure_records.append(
            {
                "figure_id": build.figure_id,
                "manuscript_label": build.manuscript_label,
                "latex_path": f"figures/{build.stem}.pdf",
                "source_csv_archive_path": source_archive,
                "source_columns": [str(column) for column in build.frame.columns],
                "source_row_count": len(build.frame),
                "generation_script_archive_path": SCRIPT_ARCHIVE_PATH,
                "generation_script": SCRIPT_PROJECT_RELATIVE,
                "plot_function": FIGURE_PLOT_FUNCTION_BY_ID[
                    build.figure_id
                ],
                "png_archive_path": png_archive,
                "pdf_archive_path": pdf_archive,
                "caption_metadata_archive_path": caption_archive,
                "generation_argv": record_argv,
                "scenario_ids": list(build.scenario_ids),
                "run_ids": _scenario_run_ids(context, build.scenario_ids),
                "source_dependencies": dependencies,
            }
        )

    for build in table_builds:
        _validate_declared_coverage(build.scenario_ids, build.dependency_paths)
        dependencies = _dependency_records(context, build.dependency_paths)
        table_dir = manuscript_dir / "tables"
        source_target = table_dir / "source_data" / f"{build.stem}_source.csv"
        tex_target = table_dir / f"{build.stem}.tex"
        source_archive = source_target.relative_to(project_root).as_posix()
        tex_archive = tex_target.relative_to(project_root).as_posix()
        record_argv = [*generation_argv, "--table-id", build.table_id]
        source_data = _csv_bytes(build.frame)
        tex_data = build.tex_renderer(build.frame.copy()).encode("utf-8")
        payloads.extend(
            [
                Payload(
                    "table_source_data", source_target, source_archive, source_data
                ),
                Payload("table_tex", tex_target, tex_archive, tex_data),
            ]
        )
        table_records.append(
            {
                "table_id": build.table_id,
                "manuscript_label": build.manuscript_label,
                "latex_path": f"tables/{build.stem}.tex",
                "source_data_archive_path": source_archive,
                "source_columns": [str(column) for column in build.frame.columns],
                "source_row_count": len(build.frame),
                "generation_script_archive_path": SCRIPT_ARCHIVE_PATH,
                "generation_script": SCRIPT_PROJECT_RELATIVE,
                "render_function": TABLE_RENDER_FUNCTION_BY_ID[
                    build.table_id
                ],
                "generated_tex_archive_path": tex_archive,
                "generation_argv": record_argv,
                "scenario_ids": list(build.scenario_ids),
                "run_ids": _scenario_run_ids(context, build.scenario_ids),
                "source_dependencies": dependencies,
            }
        )

    _require_dependency_guards_unchanged(
        dependency_guards,
        "while building and rendering manuscript assets",
    )

    for kind, paths in normalized_support.items():
        payloads.extend(_support_payloads(context, kind, paths))
    if not allow_incomplete_supporting_evidence:
        # Close the report-to-side-file relation again after capturing every
        # read-only payload, eliminating a report/input TOCTOU window.
        _validate_support_reference_closure(project_root, normalized_support)

    source_targets = [payload.target.resolve() for payload in payloads]
    archive_paths = [payload.archive_path for payload in payloads]
    if len(source_targets) != len(set(source_targets)):
        raise ValueError(
            "A physical asset source is reused by multiple flat descriptors"
        )
    if len(archive_paths) != len(set(archive_paths)):
        raise ValueError("An asset archive path is duplicated")
    if manifest_path.resolve() in set(source_targets):
        raise ValueError("The manifest cannot list itself as a flat artifact")
    observed_kinds = {payload.artifact_kind for payload in payloads}
    allowed_kinds = (
        ASSET_KINDS
        if not allow_incomplete_supporting_evidence
        else ASSET_KINDS
        - {kind for kind, paths in normalized_support.items() if not paths}
    )
    if observed_kinds != allowed_kinds:
        raise ValueError(
            "Generated asset kinds do not match the expected contract: "
            f"missing={sorted(allowed_kinds - observed_kinds)}, extras={sorted(observed_kinds - allowed_kinds)}"
        )

    descriptors = sorted(
        (_payload_descriptor(context, payload) for payload in payloads),
        key=lambda record: str(record["archive_path"]),
    )
    descriptor_by_archive = {
        str(record["archive_path"]): record for record in descriptors
    }
    if len(descriptor_by_archive) != len(descriptors):
        raise ValueError("Flat descriptor archive paths are not unique")
    for figure in figure_records:
        expected_kinds = {
            figure["source_csv_archive_path"]: "figure_source_csv",
            figure["generation_script_archive_path"]: "figure_generation_script",
            figure["png_archive_path"]: "figure_png",
            figure["pdf_archive_path"]: "figure_pdf",
            figure["caption_metadata_archive_path"]: "figure_caption_metadata",
        }
        for archive_path, kind in expected_kinds.items():
            if (
                descriptor_by_archive.get(str(archive_path), {}).get("artifact_kind")
                != kind
            ):
                raise ValueError(
                    f"Figure reference does not resolve to {kind}: {archive_path}"
                )
    for table in table_records:
        expected_kinds = {
            table["source_data_archive_path"]: "table_source_data",
            table["generation_script_archive_path"]: "figure_generation_script",
            table["generated_tex_archive_path"]: "table_tex",
        }
        for archive_path, kind in expected_kinds.items():
            if (
                descriptor_by_archive.get(str(archive_path), {}).get("artifact_kind")
                != kind
            ):
                raise ValueError(
                    f"Table reference does not resolve to {kind}: {archive_path}"
                )

    support_archive_paths = {
        kind: [
            str(record["archive_path"])
            for record in descriptors
            if record["artifact_kind"] == kind
        ]
        for kind in SUPPORT_SUFFIXES
    }
    marked_provenance = _marked_source_provenance(
        project_root,
        normalized_marked_sources,
        allow_incomplete=allow_incomplete_supporting_evidence,
    )
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "execution_fingerprint_sha256": fingerprint,
        "code_commit": code_commit,
        "required_scenario_ids": list(REQUIRED_SCENARIO_IDS),
        "run_ids": run_ids,
        "tool_versions": {
            "python": platform.python_version(),
            "numpy": importlib.metadata.version("numpy"),
            "pandas": importlib.metadata.version("pandas"),
            "matplotlib": importlib.metadata.version("matplotlib"),
            "pypdf": importlib.metadata.version("pypdf"),
            "latexdiff": _external_tool_version(["latexdiff", "--version"]),
        },
        "artifacts": descriptors,
        "figures": figure_records,
        "tables": table_records,
        "manuscript_source_archive_paths": support_archive_paths["manuscript_source"],
        "test_evidence_archive_paths": support_archive_paths["test_evidence"],
        "pdf_qa_report_archive_paths": support_archive_paths["pdf_qa_report"],
        "marked_source_provenance": marked_provenance,
    }
    manifest_data = _json_bytes(manifest)

    generated_payloads = [
        payload
        for payload in payloads
        if payload.artifact_kind in GENERATED_ASSET_KINDS
    ]
    read_only_payloads = [
        payload
        for payload in payloads
        if payload.artifact_kind not in GENERATED_ASSET_KINDS
    ]
    if verify_existing:
        if overwrite:
            raise ValueError("--verify-existing cannot be combined with --overwrite")
        _verify_existing_bundle(
            project_root=project_root,
            generated_payloads=generated_payloads,
            read_only_payloads=read_only_payloads,
            manifest_path=manifest_path,
            manifest_data=manifest_data,
            generated_roots=(manuscript_dir / "figures", manuscript_dir / "tables"),
            dependency_guards=dependency_guards,
        )
    else:
        _publish_bundle(
            project_root=project_root,
            generated_payloads=generated_payloads,
            read_only_payloads=read_only_payloads,
            manifest_path=manifest_path,
            manifest_data=manifest_data,
            overwrite=overwrite,
            dependency_guards=dependency_guards,
        )

    _require_exact_file_bytes(
        manifest_path,
        manifest_data,
        "manuscript asset manifest readback",
    )
    reread = _read_json(manifest_path)
    if reread != manifest:
        raise ValueError(
            "Manuscript asset manifest failed semantic readback verification"
        )
    for payload in payloads:
        _require_exact_file_bytes(
            payload.target,
            payload.data,
            f"{payload.artifact_kind} readback",
        )
    _require_dependency_guards_unchanged(
        dependency_guards,
        "after manuscript asset publication or verification",
    )
    return manifest_path


def _resolve_cli_path(project_root: Path, raw: str) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--manuscript-dir",
        type=Path,
        default=Path("jdsa_manuscript_v12_revision"),
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        help=(
            "Canonical path defaults to "
            "<output-root>/manuscript_assets/manuscript_asset_manifest.json."
        ),
    )
    parser.add_argument("--manuscript-source", type=Path, action="append", default=[])
    parser.add_argument("--test-evidence", type=Path, action="append", default=[])
    parser.add_argument("--pdf-qa-report", type=Path, action="append", default=[])
    parser.add_argument("--submitted-source", type=Path)
    parser.add_argument("--revised-source", type=Path)
    parser.add_argument("--marked-source", type=Path)
    parser.add_argument(
        "--figure-id",
        action="append",
        default=[],
        help="Identify a figure for a reproducible per-entry invocation; the full bound bundle is rebuilt.",
    )
    parser.add_argument(
        "--table-id",
        action="append",
        default=[],
        help="Identify a table for a reproducible per-entry invocation; the full bound bundle is rebuilt.",
    )
    publication_mode = parser.add_mutually_exclusive_group()
    publication_mode.add_argument("--overwrite", action="store_true")
    publication_mode.add_argument(
        "--verify-existing",
        action="store_true",
        help=(
            "Regenerate the complete expected bundle in memory, require every generated "
            "asset and the manifest to match byte-for-byte, reject unexpected bundle "
            "files, and perform no filesystem writes."
        ),
    )
    parser.add_argument(
        "--allow-incomplete-supporting-evidence",
        action="store_true",
        help=(
            "Generate figures/tables before manuscript, test, and PDF-QA files exist. "
            "The resulting manifest is intentionally not release-ready."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    project_root = args.project_root.resolve()
    output_root = _resolve_cli_path(project_root, str(args.output_root))
    manuscript_dir = _resolve_cli_path(project_root, str(args.manuscript_dir))
    manifest_path = (
        None
        if args.manifest_path is None
        else _resolve_cli_path(project_root, str(args.manifest_path))
    )
    manuscript_sources = [
        _resolve_cli_path(project_root, str(path)) for path in args.manuscript_source
    ]
    test_evidence = [
        _resolve_cli_path(project_root, str(path)) for path in args.test_evidence
    ]
    pdf_qa_reports = [
        _resolve_cli_path(project_root, str(path)) for path in args.pdf_qa_report
    ]
    submitted_source = (
        None
        if args.submitted_source is None
        else _resolve_cli_path(project_root, str(args.submitted_source))
    )
    revised_source = (
        None
        if args.revised_source is None
        else _resolve_cli_path(project_root, str(args.revised_source))
    )
    marked_source = (
        None
        if args.marked_source is None
        else _resolve_cli_path(project_root, str(args.marked_source))
    )
    manifest = generate_assets(
        project_root=project_root,
        output_root=output_root,
        manuscript_dir=manuscript_dir,
        manifest_path=manifest_path,
        manuscript_sources=manuscript_sources,
        test_evidence=test_evidence,
        pdf_qa_reports=pdf_qa_reports,
        submitted_source=submitted_source,
        revised_source=revised_source,
        marked_source=marked_source,
        selected_figure_ids=args.figure_id,
        selected_table_ids=args.table_id,
        overwrite=args.overwrite,
        verify_existing=args.verify_existing,
        allow_incomplete_supporting_evidence=args.allow_incomplete_supporting_evidence,
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
