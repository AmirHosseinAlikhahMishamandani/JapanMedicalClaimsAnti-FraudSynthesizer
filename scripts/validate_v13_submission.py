#!/usr/bin/env python3
"""Collect and validate fail-closed QA evidence for the v13 submission.

The validator is deliberately independent of experiment evaluation and package
construction.  It accepts explicit manuscript, response, submission, asset,
test-evidence, and provenance-policy inputs.  It renders every page of the
three canonical PDFs, but it does not claim that rendering is visual
inspection: PASS requires a separate attestation containing the exact rendered
page hashes.

The optional ``--collect-test-evidence`` mode runs the fixed v13 test/compile
profile and records the exact observed outcomes.  Validation never substitutes
hard-coded test counts for that evidence.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Sequence

from pypdf import PdfReader
from pypdf.errors import PyPdfError


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from japan_claims_anti_fraud.validation.v13_dod_contract import (  # noqa: E402
    DEFINITION_OF_DONE,
    DEFINITION_OF_DONE_SCHEMA,
    definition_evidence_sha256,
    records_sha256 as dod_records_sha256,
    validate_definition_of_done_records,
)

QA_SCHEMA = "v13-submission-prepackage-qa-v1"
POSTPACKAGE_SCHEMA = "v13-submission-postpackage-verification-v2"
POLICY_SCHEMA = "v13-submission-qa-policy-v1"
TEST_EVIDENCE_SCHEMA = "v13-submission-test-evidence-v1"
VISUAL_ATTESTATION_SCHEMA = "v13-pdf-visual-inspection-attestation-v1"
ASSET_MANIFEST_SCHEMA = "v13-manuscript-assets-v1"
HISTORICAL_AGGREGATE_SCHEMA = "ten-scenario-corrected-aggregate-v2"
DEFAULT_MANUSCRIPT_DIR = ROOT / "jdsa_manuscript_v13_final"
DEFAULT_RESPONSE_DIR = ROOT / "revision_response_v13"
DEFAULT_SUBMISSION_DIR = ROOT / "submission_ready_v13"
DEFAULT_QA_DIR = ROOT / "revision_work" / "v13_submission_prepackage_qa"
CANONICAL_DOCUMENT_NAMES = {
    "clean_manuscript": ("manuscript.tex", "manuscript.pdf"),
    "marked_manuscript": ("manuscript_marked.tex", "manuscript_marked.pdf"),
    "reviewer_response": ("response_to_reviewers.tex", "response_to_reviewers.pdf"),
}
REQUIRED_POLICY_KEYS = frozenset(
    {
        "schema_version",
        "current_confirmatory_seed",
        "allowed_commit_ids",
        "allowed_sha256",
        "allowed_urls",
        "allowed_artifact_path_prefixes",
        "forbidden_literals",
        "superseded_seed_context_patterns",
        "scan_files",
        "required_occurrences",
        "required_test_command_names",
        "test_reporting_files",
    }
)
REQUIRED_TEST_COMMANDS = (
    "full_pytest_suite",
    "v12_v13_regression_suite",
    "repository_quality_checks",
    "ruff_static_checks",
    "cli_smoke_workflow",
    "compile_clean_manuscript",
    "compile_marked_manuscript",
    "compile_reviewer_response",
)
COMPILE_COMMAND_DOCUMENT = {
    "compile_clean_manuscript": "clean_manuscript",
    "compile_marked_manuscript": "marked_manuscript",
    "compile_reviewer_response": "reviewer_response",
}
PLACEHOLDER_PATTERNS = (
    re.compile(r"\bTODO\b", re.IGNORECASE),
    re.compile(r"\bPENDING\b", re.IGNORECASE),
    re.compile(r"\bFIXME\b", re.IGNORECASE),
    re.compile(r"\bPLACEHOLDER\b", re.IGNORECASE),
    re.compile(r"(?<!\?)\?\?(?!\?)"),
    re.compile(
        r"\b(?:insert|add)\s+(?:text|citation|reference|figure|table)\s+here\b",
        re.IGNORECASE,
    ),
)
MANDATORY_SCAN_FILES = frozenset(
    {
        "jdsa_manuscript_v13_final/manuscript.tex",
        "jdsa_manuscript_v13_final/manuscript_marked.tex",
        "revision_response_v13/response_to_reviewers.tex",
    }
)
MANDATORY_FORBIDDEN_LITERALS = frozenset(
    {
        "preregistered",
        "obsolete-principal-result",
    }
)
PR_AUC_DEFINITION = "sklearn_average_precision_score_non_interpolated"
CANONICAL_FIGURE_IDS = (
    "Fig1_pipeline_flow",
    "Fig2_model_comparison",
    "Fig3_top1pct_amount",
    "Fig4_feature_importance",
    "Fig5_permutation_importance",
    "Fig6_topk_recovery_curve",
    "Fig7_calibration_curve",
    "Fig8_ablation",
)
CANONICAL_TABLE_IDS = (
    "Table1_fraud_accounting",
    "Table2_scale_runtime_multiseed",
    "Table3_quantitative_validation",
    "Table4_temporal_model_evaluation",
    "Table5_operational_thresholds",
    "Table6_mechanism_challenge",
    "Table7_sensitivity_comparator",
    "Table8_temporal_ablation",
)
ALLOWED_ASSET_GENERATION_SCRIPTS = frozenset(
    {
        "scripts/generate_v12_manuscript_assets.py",
        "scripts/generate_v13_manuscript_assets.py",
    }
)
EXPECTED_FIGURE_REGENERATORS = {
    "Fig1_pipeline_flow": (
        "scripts/generate_v12_manuscript_assets.py",
        "_plot_pipeline",
    ),
    "Fig2_model_comparison": (
        "scripts/generate_v13_manuscript_assets.py",
        "_plot_development",
    ),
    "Fig3_top1pct_amount": (
        "scripts/generate_v12_manuscript_assets.py",
        "_plot_top1_amount",
    ),
    "Fig4_feature_importance": (
        "scripts/generate_v13_manuscript_assets.py",
        "_plot_model_attribution",
    ),
    "Fig5_permutation_importance": (
        "scripts/generate_v13_manuscript_assets.py",
        "_plot_permutation_importance",
    ),
    "Fig6_topk_recovery_curve": (
        "scripts/generate_v12_manuscript_assets.py",
        "_plot_topk",
    ),
    "Fig7_calibration_curve": (
        "scripts/generate_v13_manuscript_assets.py",
        "_plot_calibration",
    ),
    "Fig8_ablation": (
        "scripts/generate_v13_manuscript_assets.py",
        "_plot_ablation",
    ),
}
EXPECTED_TABLE_REGENERATORS = {
    "Table1_fraud_accounting": (
        "scripts/generate_v12_manuscript_assets.py",
        "_tex_fraud",
    ),
    "Table2_scale_runtime_multiseed": (
        "scripts/generate_v12_manuscript_assets.py",
        "_tex_scale",
    ),
    "Table3_quantitative_validation": (
        "scripts/generate_v12_manuscript_assets.py",
        "_tex_validation",
    ),
    "Table4_temporal_model_evaluation": (
        "scripts/generate_v13_manuscript_assets.py",
        "_confirmatory_tex",
    ),
    "Table5_operational_thresholds": (
        "scripts/generate_v13_manuscript_assets.py",
        "_operational_tex",
    ),
    "Table6_mechanism_challenge": (
        "scripts/generate_v12_manuscript_assets.py",
        "_tex_mechanism",
    ),
    "Table7_sensitivity_comparator": (
        "scripts/generate_v12_manuscript_assets.py",
        "_tex_sensitivity",
    ),
    "Table8_temporal_ablation": (
        "scripts/generate_v13_manuscript_assets.py",
        "_ablation_tex",
    ),
}
SOURCE_ROOT_KEYS = (
    "v12_historical_run",
    "v13_historical_aggregate",
    "primary_diagnostic_scenario",
    "confirmatory_public_evidence",
    "confirmatory_scenario",
    "v13_overlay_assets",
)
SOURCE_ARTIFACT_KEYS = (
    "historical_asset_manifest",
    "overlay_manifest",
    "historical_aggregate_manifest",
    "primary_diagnostic_metadata",
    "confirmatory_manifest",
)
EXPECTED_ASSET_SOURCE_ROOTS = {
    "Fig1_pipeline_flow": "v12_historical_run",
    "Fig2_model_comparison": "confirmatory_scenario",
    "Fig3_top1pct_amount": "v12_historical_run",
    "Fig4_feature_importance": "primary_diagnostic_scenario",
    "Fig5_permutation_importance": "primary_diagnostic_scenario",
    "Fig6_topk_recovery_curve": "v12_historical_run",
    "Fig7_calibration_curve": "confirmatory_scenario",
    "Fig8_ablation": "primary_diagnostic_scenario",
    "Table1_fraud_accounting": "v12_historical_run",
    "Table2_scale_runtime_multiseed": "v12_historical_run",
    "Table3_quantitative_validation": "v12_historical_run",
    "Table4_temporal_model_evaluation": "confirmatory_scenario",
    "Table5_operational_thresholds": "confirmatory_scenario",
    "Table6_mechanism_challenge": "v12_historical_run",
    "Table7_sensitivity_comparator": "v12_historical_run",
    "Table8_temporal_ablation": "primary_diagnostic_scenario",
}
EXPECTED_SOURCE_ARTIFACT_ROOTS = {
    "historical_asset_manifest": "v12_historical_run",
    "overlay_manifest": "v13_overlay_assets",
    "historical_aggregate_manifest": "v13_historical_aggregate",
    "primary_diagnostic_metadata": "v13_historical_aggregate",
    "confirmatory_manifest": "confirmatory_public_evidence",
}
OVERLAY_ASSET_IDS = frozenset(
    {
        "Fig2_model_comparison",
        "Fig4_feature_importance",
        "Fig5_permutation_importance",
        "Fig7_calibration_curve",
        "Fig8_ablation",
        "Table4_temporal_model_evaluation",
        "Table5_operational_thresholds",
        "Table8_temporal_ablation",
    }
)
V13_FRAME_BY_ASSET_ID = {
    "Fig2_model_comparison": "development",
    "Fig4_feature_importance": "attribution",
    "Fig5_permutation_importance": "permutation",
    "Fig7_calibration_curve": "calibration",
    "Fig8_ablation": "ablation",
    "Table4_temporal_model_evaluation": "confirmatory",
    "Table5_operational_thresholds": "operational",
    "Table8_temporal_ablation": "ablation",
}
V13_SOURCE_ARTIFACT_KEYS = {
    "Fig2_model_comparison": (
        "model_comparison.csv",
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
        "frozen_policy.json",
    ),
    "Fig4_feature_importance": (
        "model/model_feature_importance.csv",
        "model/fitted_transformed_feature_audit.csv",
        "model/fitted_transformed_feature_contract.json",
        "model/experiment_manifest.json",
        "checkpoints/model.json",
    ),
    "Fig5_permutation_importance": (
        "model/permutation_importance.csv",
        "model/metrics_summary.csv",
        "model/frozen_policy.json",
        "model/experiment_manifest.json",
        "checkpoints/model.json",
    ),
    "Fig7_calibration_curve": (
        "calibration_curve.csv",
        "metrics_summary.csv",
        "final_test_partition_evidence.json",
        "final_test_access.json",
    ),
    "Fig8_ablation": (
        "model/ablation_metrics.csv",
        "model/ablation_delta_vs_baseline.csv",
        "model/frozen_feature_list.json",
        "model/frozen_policy.json",
        "model/resolved_ml_config.json",
        "checkpoints/model.json",
    ),
    "Table4_temporal_model_evaluation": (
        "metrics_summary.csv",
        "bootstrap_confidence_intervals.csv",
        "frozen_policy.json",
        "final_test_access.json",
    ),
    "Table5_operational_thresholds": (
        "threshold_metrics.csv",
        "frozen_policy.json",
        "final_test_access.json",
    ),
    "Table8_temporal_ablation": (
        "model/ablation_metrics.csv",
        "model/ablation_delta_vs_baseline.csv",
        "model/frozen_feature_list.json",
        "model/frozen_policy.json",
        "model/resolved_ml_config.json",
        "checkpoints/model.json",
    ),
}
VISUAL_CHECKLIST_KEYS = frozenset(
    {
        "text_legible",
        "no_clipping_or_overlap",
        "figures_and_tables_legible",
        "cross_references_rendered",
        "page_orientation_and_margins_correct",
    }
)
UNRESOLVED_LOG_PATTERNS = (
    re.compile(r"undefined references?", re.IGNORECASE),
    re.compile(r"citation .+ undefined", re.IGNORECASE),
    re.compile(r"reference .+ undefined", re.IGNORECASE),
    re.compile(r"multiply[- ]defined labels?", re.IGNORECASE),
    re.compile(r"there were undefined", re.IGNORECASE),
    re.compile(r"rerun to get cross-references right", re.IGNORECASE),
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
HEX40 = re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", re.IGNORECASE)
HEX64 = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", re.IGNORECASE)
SHORT_COMMIT_PATTERN = re.compile(
    r"\b(?:commit|tree|revision)\s*(?:id|sha)?\s*[:=#]?\s*"
    r"(?P<value>[0-9a-f]{7,40})\b",
    re.IGNORECASE,
)
URL_PATTERN = re.compile(
    r"https://github\.com/[^\s<>{}\\\"')\]]+",
    re.IGNORECASE,
)
ARTIFACT_PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"(?:outputs/revision_runs|revision_work|revision_release|release)/"
    r"[A-Za-z0-9_.@/+:-]+"
)
PYTEST_SUMMARY_PATTERN = re.compile(
    r"(?P<count>\d+)\s+"
    r"(?P<kind>passed|failed|errors?|skipped|xfailed|xpassed|warnings?)\b",
    re.IGNORECASE,
)
PYTEST_SKIP_REASON_PATTERN = re.compile(
    r"^SKIPPED\s+\[(?P<count>\d+)\]\s+"
    r"(?P<location>.+?:\d+):\s*(?P<reason>.+)$"
)


@dataclass(frozen=True)
class CommandSpec:
    """One fixed v13 evidence command."""

    name: str
    argv: tuple[str, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(_json_bytes(payload))
    os.replace(temporary, path)


def _load_script_module(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load required verifier module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _git_output(
    project_root: Path, *arguments: str, binary: bool = False
) -> bytes | str:
    completed = subprocess.run(
        ["git", "-C", str(project_root), *arguments],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Git repository-state query failed: "
            f"git {' '.join(arguments)}: "
            f"{completed.stderr.decode('utf-8', errors='replace').strip()[:500]}"
        )
    if binary:
        return completed.stdout
    return completed.stdout.decode("utf-8", errors="strict").strip()


def _tracked_worktree_snapshot(project_root: Path) -> tuple[str, int]:
    raw_paths = _git_output(project_root, "ls-files", "-z", binary=True)
    assert isinstance(raw_paths, bytes)
    paths = [value for value in raw_paths.split(b"\0") if value]
    digest = hashlib.sha256()
    for raw_path in paths:
        relative = raw_path.decode("utf-8", errors="surrogateescape")
        path = project_root / relative
        if path.is_symlink():
            payload = os.readlink(path).encode("utf-8", errors="surrogateescape")
        elif path.is_file():
            payload = path.read_bytes()
        else:
            raise ValueError(f"Tracked worktree path is missing: {relative}")
        digest.update(len(raw_path).to_bytes(8, "big"))
        digest.update(raw_path)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(hashlib.sha256(payload).digest())
    return digest.hexdigest(), len(paths)


def _repository_snapshot(project_root: Path) -> dict[str, Any]:
    status = _git_output(
        project_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )
    assert isinstance(status, str)
    if status:
        raise ValueError(
            "Repository must be clean, including non-ignored untracked files, "
            f"before QA evidence is valid: {status.splitlines()[:20]}"
        )
    head = _git_output(project_root, "rev-parse", "--verify", "HEAD")
    head_tree = _git_output(project_root, "rev-parse", "HEAD^{tree}")
    branch = _git_output(project_root, "rev-parse", "--abbrev-ref", "HEAD")
    index = _git_output(project_root, "ls-files", "--stage", "-z", binary=True)
    assert isinstance(head, str)
    assert isinstance(head_tree, str)
    assert isinstance(branch, str)
    assert isinstance(index, bytes)
    worktree_sha256, tracked_count = _tracked_worktree_snapshot(project_root)
    return {
        "head_commit": head,
        "head_tree": head_tree,
        "branch": branch,
        "index_sha256": _sha256_bytes(index),
        "tracked_worktree_sha256": worktree_sha256,
        "tracked_file_count": tracked_count,
        "status_porcelain_sha256": _sha256_bytes(status.encode("utf-8")),
        "clean": True,
    }


def _read_json(path: Path, context: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{context} is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{context} is not valid UTF-8 JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{context} must contain a JSON object: {path}")
    return payload


def _project_path(
    project_root: Path,
    value: str | Path,
    context: str,
    *,
    must_exist: bool = True,
) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if not path.is_relative_to(project_root):
        raise ValueError(f"{context} must be inside project_root: {path}")
    if must_exist and not path.exists():
        raise FileNotFoundError(f"{context} is missing: {path}")
    if path.is_symlink():
        raise ValueError(f"{context} cannot be a symlink: {path}")
    return path


def _relative(path: Path, project_root: Path) -> str:
    return path.resolve().relative_to(project_root).as_posix()


def _safe_relative(value: object, context: str) -> str:
    text = str(value)
    path = Path(text)
    if (
        not text
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != text
        or text.startswith("./")
    ):
        raise ValueError(f"{context} must be a canonical project-relative path")
    return text


def _validate_hex_list(
    value: object,
    *,
    length: int,
    context: str,
    require_nonempty: bool = True,
) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or (require_nonempty and not value)
        or any(not isinstance(item, str) for item in value)
    ):
        raise ValueError(f"{context} must be a nonempty list of strings")
    pattern = re.compile(rf"[0-9a-f]{{{length}}}")
    items = tuple(value)
    if len(set(items)) != len(items) or any(
        not pattern.fullmatch(item) for item in items
    ):
        raise ValueError(f"{context} contains a duplicate or malformed digest")
    return items


def _load_policy(path: Path, project_root: Path) -> dict[str, Any]:
    policy = _read_json(path, "v13 QA policy")
    if set(policy) != REQUIRED_POLICY_KEYS:
        raise ValueError(
            "v13 QA policy key set is invalid: "
            f"missing={sorted(REQUIRED_POLICY_KEYS - set(policy))}, "
            f"extras={sorted(set(policy) - REQUIRED_POLICY_KEYS)}"
        )
    if (
        policy["schema_version"] != POLICY_SCHEMA
        or policy["current_confirmatory_seed"] != 202611
    ):
        raise ValueError("v13 QA policy schema/current seed identity is invalid")
    _validate_hex_list(
        policy["allowed_commit_ids"],
        length=40,
        context="allowed_commit_ids",
    )
    _validate_hex_list(
        policy["allowed_sha256"],
        length=64,
        context="allowed_sha256",
    )
    for key in (
        "allowed_urls",
        "allowed_artifact_path_prefixes",
        "scan_files",
        "required_test_command_names",
    ):
        value = policy[key]
        if (
            not isinstance(value, list)
            or not value
            or any(not isinstance(item, str) or not item for item in value)
            or len(value) != len(set(value))
        ):
            raise ValueError(f"{key} must be a nonempty unique string list")
    reporting_files = policy["test_reporting_files"]
    if (
        not isinstance(reporting_files, list)
        or any(not isinstance(item, str) or not item for item in reporting_files)
        or len(reporting_files) != len(set(reporting_files))
    ):
        raise ValueError("test_reporting_files must be a unique string list")
    if any(
        not url.startswith("https://github.com/") or any(char.isspace() for char in url)
        for url in policy["allowed_urls"]
    ):
        raise ValueError("allowed_urls must contain canonical HTTPS GitHub URLs")
    for prefix in policy["allowed_artifact_path_prefixes"]:
        _safe_relative(prefix, "allowed artifact path prefix")
    for key in ("scan_files", "test_reporting_files"):
        for relative in policy[key]:
            _project_path(project_root, _safe_relative(relative, key), key)
    missing_scan_files = MANDATORY_SCAN_FILES - set(policy["scan_files"])
    if missing_scan_files:
        raise ValueError(
            "scan_files omits mandatory final submission sources: "
            f"{sorted(missing_scan_files)}"
        )
    if tuple(policy["required_test_command_names"]) != REQUIRED_TEST_COMMANDS:
        raise ValueError(
            "required_test_command_names must exactly equal the ordered fixed v13 profile"
        )
    if not isinstance(policy["forbidden_literals"], list) or any(
        not isinstance(item, str) or not item for item in policy["forbidden_literals"]
    ):
        raise ValueError("forbidden_literals must be a string list")
    normalized_forbidden = {
        str(value).strip().lower() for value in policy["forbidden_literals"]
    }
    if not MANDATORY_FORBIDDEN_LITERALS.issubset(normalized_forbidden):
        raise ValueError(
            "forbidden_literals omits mandatory stale-claim terms: "
            f"{sorted(MANDATORY_FORBIDDEN_LITERALS - normalized_forbidden)}"
        )
    patterns = policy["superseded_seed_context_patterns"]
    if (
        not isinstance(patterns, list)
        or not patterns
        or any(not isinstance(item, str) or not item for item in patterns)
    ):
        raise ValueError(
            "superseded_seed_context_patterns must be a nonempty regex list"
        )
    for pattern in patterns:
        try:
            re.compile(pattern, re.IGNORECASE)
        except re.error as error:
            raise ValueError(
                f"Invalid superseded seed context regex: {pattern!r}"
            ) from error
    occurrences = policy["required_occurrences"]
    if not isinstance(occurrences, dict) or not occurrences:
        raise ValueError("required_occurrences must be a nonempty object")
    for literal, relatives in occurrences.items():
        if (
            not isinstance(literal, str)
            or not literal
            or not isinstance(relatives, list)
            or not relatives
            or any(not isinstance(item, str) for item in relatives)
        ):
            raise ValueError("required_occurrences entries are malformed")
        for relative in relatives:
            _project_path(
                project_root,
                _safe_relative(relative, "required occurrence path"),
                "required occurrence path",
            )
    return policy


def _strip_tex_comments(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        kept: list[str] = []
        escaped = False
        for character in line:
            if character == "%" and not escaped:
                break
            kept.append(character)
            if character == "\\":
                escaped = not escaped
            else:
                escaped = False
        lines.append("".join(kept))
    return "\n".join(lines)


def _resolve_tex_dependency(
    source: Path,
    value: str,
    project_root: Path,
    *,
    suffix: str,
    context: str,
) -> Path:
    candidate = Path(value.strip())
    if not candidate.suffix:
        candidate = candidate.with_suffix(suffix)
    return _project_path(project_root, source.parent / candidate, context)


def _latex_closure(entry: Path, project_root: Path) -> tuple[Path, ...]:
    pending = [entry.resolve()]
    observed: set[Path] = set()
    while pending:
        source = pending.pop()
        if source in observed:
            continue
        if not source.is_file():
            raise FileNotFoundError(f"LaTeX dependency is missing: {source}")
        if not source.is_relative_to(project_root):
            raise ValueError(f"LaTeX dependency escaped project_root: {source}")
        observed.add(source)
        text = _strip_tex_comments(source.read_text(encoding="utf-8"))
        for match in re.finditer(
            r"\\(?:input|include)\s*\{([^{}]+)\}",
            text,
        ):
            dependency = _resolve_tex_dependency(
                source,
                match.group(1),
                project_root,
                suffix=".tex",
                context="LaTeX input",
            )
            pending.append(dependency)
    return tuple(sorted(observed))


def _bibliography_paths(
    closure: Sequence[Path],
    project_root: Path,
) -> tuple[Path, ...]:
    paths: set[Path] = set()
    for source in closure:
        text = _strip_tex_comments(source.read_text(encoding="utf-8"))
        for match in re.finditer(r"\\bibliography\s*\{([^{}]+)\}", text):
            for value in match.group(1).split(","):
                paths.add(
                    _resolve_tex_dependency(
                        source,
                        value,
                        project_root,
                        suffix=".bib",
                        context="bibliography file",
                    )
                )
        for match in re.finditer(
            r"\\addbibresource(?:\[[^\]]*\])?\s*\{([^{}]+)\}",
            text,
        ):
            paths.add(
                _resolve_tex_dependency(
                    source,
                    match.group(1),
                    project_root,
                    suffix=".bib",
                    context="bibliography file",
                )
            )
    return tuple(sorted(paths))


def _citation_keys(closure: Sequence[Path]) -> set[str]:
    keys: set[str] = set()
    for source in closure:
        text = _strip_tex_comments(source.read_text(encoding="utf-8"))
        for match in re.finditer(
            r"\\(?:cite|citep|citet|citealp|citealt|citeauthor|citeyear|parencite|textcite|autocite|nocite)\*?"
            r"(?:\[[^\]]*\]){0,2}\s*\{([^{}]+)\}",
            text,
        ):
            for value in match.group(1).split(","):
                key = value.strip()
                if key and key != "*":
                    keys.add(key)
    return keys


def _bib_inventory(paths: Sequence[Path]) -> dict[str, Any]:
    key_locations: dict[str, list[str]] = {}
    doi_locations: dict[str, list[str]] = {}
    title_locations: dict[str, list[str]] = {}
    for path in paths:
        text = path.read_text(encoding="utf-8")
        starts = list(
            re.finditer(
                r"@\s*[A-Za-z]+\s*[\{\(]\s*([^,\s]+)\s*,",
                text,
            )
        )
        for index, match in enumerate(starts):
            key = match.group(1).strip()
            location = f"{path.as_posix()}:{text.count(chr(10), 0, match.start()) + 1}"
            key_locations.setdefault(key, []).append(location)
            end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
            entry = text[match.end() : end]
            for field_name, inventory in (
                ("doi", doi_locations),
                ("title", title_locations),
            ):
                field = re.search(
                    rf"(?is)\b{field_name}\s*=\s*(?:\{{([^}}]+)\}}|\"([^\"]+)\")",
                    entry,
                )
                if field is None:
                    continue
                value = field.group(1) or field.group(2)
                normalized = re.sub(r"[^a-z0-9]+", "", value.lower())
                if normalized:
                    inventory.setdefault(normalized, []).append(location)
    return {
        "keys": key_locations,
        "duplicate_keys": {
            key: locations
            for key, locations in key_locations.items()
            if len(locations) > 1
        },
        "duplicate_dois": {
            key: locations
            for key, locations in doi_locations.items()
            if len(locations) > 1
        },
        "duplicate_titles": {
            key: locations
            for key, locations in title_locations.items()
            if len(locations) > 1
        },
    }


def _reference_inventory(closure: Sequence[Path]) -> dict[str, Any]:
    labels: dict[str, list[str]] = {}
    references: dict[str, list[str]] = {}
    for source in closure:
        text = _strip_tex_comments(source.read_text(encoding="utf-8"))
        for match in re.finditer(r"\\label\s*\{([^{}]+)\}", text):
            key = match.group(1).strip()
            location = (
                f"{source.as_posix()}:{text.count(chr(10), 0, match.start()) + 1}"
            )
            labels.setdefault(key, []).append(location)
        for match in re.finditer(
            r"\\(?:ref|pageref|autoref|cref|Cref|eqref)\*?\s*\{([^{}]+)\}",
            text,
        ):
            location = (
                f"{source.as_posix()}:{text.count(chr(10), 0, match.start()) + 1}"
            )
            for value in match.group(1).split(","):
                key = value.strip()
                if key:
                    references.setdefault(key, []).append(location)
    return {
        "labels": labels,
        "references": references,
        "duplicate_labels": {
            key: locations for key, locations in labels.items() if len(locations) > 1
        },
        "unresolved_references": {
            key: locations for key, locations in references.items() if key not in labels
        },
    }


def _validate_latex_sources(
    entries: dict[str, Path],
    project_root: Path,
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for document_id, entry in entries.items():
        closure = _latex_closure(entry, project_root)
        bib_paths = _bibliography_paths(closure, project_root)
        citations = _citation_keys(closure)
        bibliography = _bib_inventory(bib_paths)
        references = _reference_inventory(closure)
        missing_citations = sorted(citations - set(bibliography["keys"]))
        errors: list[str] = []
        if citations and not bib_paths:
            errors.append("citations are present but no bibliography is declared")
        if missing_citations:
            errors.append(f"missing citation keys: {missing_citations}")
        for key in ("duplicate_keys", "duplicate_dois", "duplicate_titles"):
            if bibliography[key]:
                errors.append(f"{key}: {sorted(bibliography[key])}")
        if references["duplicate_labels"]:
            errors.append(f"duplicate labels: {sorted(references['duplicate_labels'])}")
        if references["unresolved_references"]:
            errors.append(
                f"unresolved references: {sorted(references['unresolved_references'])}"
            )
        records[document_id] = {
            "entry_project_relative": _relative(entry, project_root),
            "source_closure": [_relative(path, project_root) for path in closure],
            "bibliography_files": [_relative(path, project_root) for path in bib_paths],
            "cited_keys": sorted(citations),
            "bibliography_key_count": len(bibliography["keys"]),
            "missing_citation_keys": missing_citations,
            "duplicate_bibliography_keys": bibliography["duplicate_keys"],
            "duplicate_bibliography_dois": bibliography["duplicate_dois"],
            "duplicate_bibliography_titles": bibliography["duplicate_titles"],
            "duplicate_labels": references["duplicate_labels"],
            "unresolved_references": references["unresolved_references"],
            "errors": errors,
            "status": "PASS" if not errors else "FAIL",
        }
    return records


def _scan_placeholders(
    paths: Iterable[Path], project_root: Path
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for path in sorted(set(paths)):
        text = path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            for pattern in PLACEHOLDER_PATTERNS:
                if pattern.search(line):
                    findings.append(
                        {
                            "path": _relative(path, project_root),
                            "line": line_number,
                            "pattern": pattern.pattern,
                            "excerpt_sha256": _sha256_bytes(
                                line.strip().encode("utf-8")
                            ),
                        }
                    )
    return findings


def _scan_provenance(
    policy: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    allowed_commits = set(policy["allowed_commit_ids"])
    allowed_hashes = set(policy["allowed_sha256"])
    allowed_urls = set(policy["allowed_urls"])
    prefixes = tuple(policy["allowed_artifact_path_prefixes"])
    seed_patterns = [
        re.compile(pattern, re.IGNORECASE)
        for pattern in policy["superseded_seed_context_patterns"]
    ]
    findings: list[dict[str, Any]] = []
    scanned: dict[str, dict[str, Any]] = {}
    for relative in policy["scan_files"]:
        path = _project_path(project_root, relative, "provenance scan file")
        text = path.read_text(encoding="utf-8")
        text_lower = text.lower()
        scanned[relative] = {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for literal in policy["forbidden_literals"]:
            if literal.lower() in text_lower:
                findings.append(
                    {"path": relative, "kind": "forbidden_literal", "value": literal}
                )
        for line_number, line in enumerate(text.splitlines(), start=1):
            seed_mentions = list(re.finditer(r"202609", line))
            context_spans = [
                match.span()
                for pattern in seed_patterns
                for match in pattern.finditer(line)
            ]
            for mention in seed_mentions:
                if any(
                    start <= mention.start() and end >= mention.end()
                    for start, end in context_spans
                ):
                    continue
                findings.append(
                    {
                        "path": relative,
                        "line": line_number,
                        "kind": "stale_seed_without_superseded_context",
                        "value": "202609",
                    }
                )
        full_commits = {value.lower() for value in HEX40.findall(text)}
        for value in sorted(full_commits - allowed_commits):
            findings.append(
                {"path": relative, "kind": "unapproved_commit_id", "value": value}
            )
        for match in SHORT_COMMIT_PATTERN.finditer(text):
            value = match.group("value").lower()
            if not any(commit.startswith(value) for commit in allowed_commits):
                findings.append(
                    {
                        "path": relative,
                        "kind": "unapproved_short_commit_id",
                        "value": value,
                    }
                )
        for value in sorted(
            {item.lower() for item in HEX64.findall(text)} - allowed_hashes
        ):
            findings.append(
                {"path": relative, "kind": "unapproved_sha256", "value": value}
            )
        observed_urls = {value.rstrip(".,;:") for value in URL_PATTERN.findall(text)}
        for value in sorted(observed_urls - allowed_urls):
            findings.append(
                {"path": relative, "kind": "unapproved_github_url", "value": value}
            )
        for value in sorted(set(ARTIFACT_PATH_PATTERN.findall(text))):
            normalized_value = value.rstrip(".,;:")
            if not any(
                normalized_value == prefix.rstrip("/")
                or normalized_value.startswith(f"{prefix.rstrip('/')}/")
                for prefix in prefixes
            ):
                findings.append(
                    {
                        "path": relative,
                        "kind": "unapproved_artifact_path",
                        "value": normalized_value,
                    }
                )
    missing_occurrences: list[dict[str, str]] = []
    for literal, relatives in policy["required_occurrences"].items():
        for relative in relatives:
            path = _project_path(project_root, relative, "required occurrence file")
            if literal not in path.read_text(encoding="utf-8"):
                missing_occurrences.append({"literal": literal, "path": relative})
    return {
        "scanned_files": scanned,
        "findings": findings,
        "missing_required_occurrences": missing_occurrences,
        "status": "PASS" if not findings and not missing_occurrences else "FAIL",
    }


def _recursive_hex_values(value: object, *, length: int) -> set[str]:
    pattern = re.compile(rf"[0-9a-f]{{{length}}}")
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            found.update(_recursive_hex_values(key, length=length))
            found.update(_recursive_hex_values(child, length=length))
    elif isinstance(value, (list, tuple)):
        for child in value:
            found.update(_recursive_hex_values(child, length=length))
    elif isinstance(value, str):
        found.update(match.group(0) for match in pattern.finditer(value.lower()))
    return found


def _derived_provenance_allowlists(
    *,
    project_root: Path,
    repository_snapshot: dict[str, Any],
    asset_manifest_path: Path,
    test_evidence_path: Path,
    release_spec_path: Path,
    asset_reconciliation: dict[str, Any],
    test_result: dict[str, Any],
    release_result: dict[str, Any],
) -> dict[str, list[str]]:
    """Derive the only provenance values admissible in final reporting.

    Caller-authored policy values are expectations, not authority.  Every
    commit, tree, hash, URL, and artifact prefix in the resulting allowlists is
    recovered from a repository/release/source object that has already passed
    its independent validator.
    """

    manifest = _read_json(
        asset_manifest_path,
        "verified v13 manuscript asset manifest",
    )
    sealed_test_evidence = _read_json(
        test_evidence_path,
        "verified v13 submission test evidence",
    )
    release_spec = _read_json(
        release_spec_path,
        "verified v13 published release specification",
    )
    repository_identity = release_result.get("repository_identity")
    if not isinstance(repository_identity, dict):
        raise ValueError(
            "Published-release validation lacks repository identity."
        )
    commit_values = {
        str(repository_snapshot["head_commit"]),
        str(repository_snapshot["head_tree"]),
    }
    for key in (
        "code_commit",
        "public_commit",
        "protocol_commit",
        "execution_commit",
        "public_git_tree",
        "execution_git_tree",
    ):
        value = repository_identity.get(key)
        if not isinstance(value, str) or re.fullmatch(
            r"[0-9a-f]{40}",
            value,
        ) is None:
            raise ValueError(
                f"Published-release repository identity lacks {key}."
            )
        commit_values.add(value)
    for key in ("release_git_tree", "git_tree"):
        value = release_result.get(key)
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value):
            commit_values.add(value)

    release_url = release_result.get("url")
    superseded_url = release_result.get("v12_superseded_url")
    if (
        not isinstance(release_url, str)
        or not release_url.startswith("https://github.com/")
        or not isinstance(superseded_url, str)
        or not superseded_url.startswith("https://github.com/")
        or release_url == superseded_url
    ):
        raise ValueError(
            "Verified release result lacks exact current/v12 superseded URLs."
        )

    trusted_hash_sources = {
        "asset_manifest": manifest,
        "test_evidence": sealed_test_evidence,
        "asset_reconciliation": asset_reconciliation,
        "validated_test_result": test_result,
        "published_release": release_result,
        "repository_snapshot": repository_snapshot,
    }
    hashes = _recursive_hex_values(trusted_hash_sources, length=64)
    for path in (
        asset_manifest_path,
        test_evidence_path,
        release_spec_path,
    ):
        hashes.add(_sha256(path))
    if not hashes:
        raise ValueError(
            "Verified provenance sources did not yield SHA-256 identities."
        )

    prefixes: set[str] = set()
    source_roots = manifest.get("source_roots")
    if not isinstance(source_roots, dict) or not source_roots:
        raise ValueError(
            "Verified asset manifest lacks source-root provenance."
        )
    for key, raw_record in source_roots.items():
        if not isinstance(raw_record, dict):
            raise ValueError(f"Asset source root is malformed: {key}")
        relative = _safe_relative(
            raw_record.get("project_relative"),
            f"asset source root {key}",
        )
        _project_path(
            project_root,
            relative,
            f"asset source root {key}",
        )
        if ARTIFACT_PATH_PATTERN.search(relative):
            prefixes.add(relative.rstrip("/"))
    raw_release = release_spec.get("release")
    if not isinstance(raw_release, dict):
        raise ValueError("Verified release specification lacks release paths.")
    for key in ("zip_path", "receipt_path"):
        raw_path = raw_release.get(key)
        if not isinstance(raw_path, str):
            raise ValueError(
                f"Verified release specification lacks release.{key}."
            )
        path = _project_path(
            project_root,
            raw_path,
            f"verified release {key}",
        )
        relative = _relative(path, project_root)
        if ARTIFACT_PATH_PATTERN.search(relative):
            prefixes.add(relative)
    for path in (
        asset_manifest_path,
        test_evidence_path,
        release_spec_path,
    ):
        relative = _relative(path, project_root)
        if ARTIFACT_PATH_PATTERN.search(relative):
            prefixes.add(relative)
    if not prefixes:
        raise ValueError(
            "Verified provenance sources did not yield artifact-path prefixes."
        )

    return {
        "allowed_commit_ids": sorted(commit_values),
        "allowed_sha256": sorted(hashes),
        "allowed_urls": sorted({release_url, superseded_url}),
        "allowed_artifact_path_prefixes": sorted(prefixes),
    }


def _bind_policy_to_derived_provenance(
    policy: dict[str, Any],
    derived: dict[str, list[str]],
) -> dict[str, Any]:
    for key in (
        "allowed_commit_ids",
        "allowed_sha256",
        "allowed_urls",
        "allowed_artifact_path_prefixes",
    ):
        if policy.get(key) != derived[key]:
            raise ValueError(
                f"{key} must exactly equal identities derived from verified "
                "repository/release/source evidence."
            )
    return {
        "schema_version": "v13-derived-provenance-allowlists-v1",
        **derived,
        "identity_sha256": _records_sha256(derived),
    }


def _definition_record(
    *,
    item_id: int,
    status: str,
    summary: str,
    artifact_sha256: dict[str, str],
) -> dict[str, Any]:
    definition = DEFINITION_OF_DONE[item_id - 1]
    details = {
        "summary": summary,
        "artifact_sha256": dict(sorted(artifact_sha256.items())),
    }
    return {
        "definition": definition,
        "status": status,
        "details": details,
        "evidence_sha256": definition_evidence_sha256(
            item_id,
            definition,
            status,
            details,
        ),
    }


def _derive_definition_of_done(
    *,
    repository_snapshot: dict[str, Any],
    manifest_path: Path,
    evidence_path: Path,
    policy_path: Path,
    release_spec_path: Path,
    latex: dict[str, Any],
    placeholders: list[dict[str, Any]],
    provenance: dict[str, Any],
    asset_reconciliation: dict[str, Any],
    test_result: dict[str, Any],
    release_result: dict[str, Any],
    render_result: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Derive an explicit semantic evidence record for each DoD item."""

    repository_sha = _records_sha256(repository_snapshot)
    asset_manifest_sha = _sha256(manifest_path)
    asset_tree = asset_reconciliation.get("source_tree")
    asset_tree_sha = (
        str(asset_tree.get("sha256"))
        if isinstance(asset_tree, dict)
        and _valid_sha256(asset_tree.get("sha256"))
        else _records_sha256(asset_reconciliation)
    )
    test_evidence_sha = _sha256(evidence_path)
    policy_sha = _sha256(policy_path)
    release_spec_sha = _sha256(release_spec_path)
    latex_sha = _records_sha256(latex)
    provenance_sha = _records_sha256(provenance)
    pdf_qa_sha = _records_sha256(render_result)
    release_zip_sha = str(release_result.get("zip_sha256", ""))
    release_receipt_sha = str(release_result.get("receipt_sha256", ""))
    release_inventory_sha = str(
        release_result.get("v13_inventory_sha256", "")
    )
    confirmatory_manifest_sha = str(
        release_result.get("confirmatory_manifest_sha256", "")
    )
    historical_manifest_sha = str(
        release_result.get("historical_aggregate_manifest_sha256", "")
    )
    for label, value in {
        "release_zip": release_zip_sha,
        "release_receipt": release_receipt_sha,
        "release_inventory": release_inventory_sha,
        "confirmatory_manifest": confirmatory_manifest_sha,
        "historical_manifest": historical_manifest_sha,
    }.items():
        if not _valid_sha256(value):
            raise ValueError(
                f"Published-release evidence lacks {label} SHA-256."
            )
    manifest = _read_json(
        manifest_path,
        "v13 manuscript asset manifest for semantic DoD",
    )
    asset_ok = asset_reconciliation.get("status") == "PASS"
    test_ok = test_result.get("status") == "PASS"
    release_ok = (
        release_result.get("status") == "PASS"
        and release_result.get("published") is True
        and release_result.get("verified") is True
        and release_result.get("github_release_verification_status")
        == "PASS"
    )
    post_execution_audit = release_result.get(
        "post_execution_change_audit"
    )
    post_execution_audit_sha = str(
        release_result.get("post_execution_change_audit_sha256", "")
    )
    post_execution_ok = (
        isinstance(post_execution_audit, dict)
        and post_execution_audit.get("status") == "PASS"
        and post_execution_audit.get(
            "evaluation_affecting_path_changed"
        )
        is False
        and post_execution_audit.get("audit_payload_sha256")
        == post_execution_audit_sha
        and _valid_sha256(post_execution_audit_sha)
    )
    provenance_ok = provenance.get("status") == "PASS"
    latex_ok = all(
        isinstance(record, dict) and record.get("status") == "PASS"
        for record in latex.values()
    )
    pdf_ok = render_result.get("status") == "PASS"
    no_placeholders = not placeholders
    seed_ok = manifest.get("confirmatory_seed") == 202611
    pr_auc_ok = manifest.get("pr_auc_definition") == PR_AUC_DEFINITION
    historical_ok = (
        isinstance(manifest.get("historical_aggregate_run_id"), str)
        and bool(manifest["historical_aggregate_run_id"])
        and isinstance(manifest.get("primary_diagnostic_run_ids"), dict)
        and bool(manifest["primary_diagnostic_run_ids"])
    )
    confirmatory_ok = (
        isinstance(manifest.get("confirmatory_run_ids"), dict)
        and bool(manifest["confirmatory_run_ids"])
        and seed_ok
    )
    source_reconciliation = asset_reconciliation.get(
        "experiment_source_reconciliation",
    )
    source_ok = (
        isinstance(source_reconciliation, dict)
        and source_reconciliation.get("status") == "PASS"
    )
    repository_identity = release_result.get("repository_identity")
    pushed_ok = (
        isinstance(repository_identity, dict)
        and repository_identity.get("remote_branch_reachability") == "PASS"
    )
    manuscript_untracked_ok = (
        isinstance(repository_identity, dict)
        and repository_identity.get("manuscript_response_git_exclusion")
        == "PASS"
    )
    command_records = test_result.get("commands")
    if not isinstance(command_records, dict):
        raise ValueError("Semantic DoD lacks sealed command evidence.")

    def command_passed(name: str) -> bool:
        record = command_records.get(name)
        if not isinstance(record, dict):
            return False
        source = record.get("source_record")
        validation = record.get("validation")
        return (
            isinstance(source, dict)
            and source.get("status") == "PASS"
            and source.get("semantic_status") == "PASS"
            and source.get("exit_code") == 0
            and isinstance(validation, dict)
            and validation.get("unresolved_log_patterns") in ([], None)
        )

    full_pytest_ok = command_passed("full_pytest_suite")
    regression_ok = command_passed("v12_v13_regression_suite")
    ruff_ok = command_passed("ruff_static_checks")

    anchors = {
        "repository": {"repository_snapshot": repository_sha},
        "asset": {
            "asset_manifest": asset_manifest_sha,
            "asset_source_tree": asset_tree_sha,
        },
        "test": {"sealed_test_evidence": test_evidence_sha},
        "policy": {
            "provenance_policy": policy_sha,
            "provenance_scan": provenance_sha,
        },
        "release": {
            "release_spec": release_spec_sha,
            "release_zip": release_zip_sha,
            "release_receipt": release_receipt_sha,
            "release_inventory": release_inventory_sha,
            "post_execution_change_audit": post_execution_audit_sha,
        },
        "confirmatory": {
            "confirmatory_manifest": confirmatory_manifest_sha,
            "asset_manifest": asset_manifest_sha,
        },
        "historical": {
            "historical_manifest": historical_manifest_sha,
            "asset_source_tree": asset_tree_sha,
        },
        "latex": {
            "latex_validation": latex_sha,
            "asset_manifest": asset_manifest_sha,
        },
        "pdf": {
            "pdf_visual_qa": pdf_qa_sha,
            "sealed_test_evidence": test_evidence_sha,
        },
    }
    specs: tuple[tuple[bool | None, str, dict[str, str]], ...] = (
        (asset_ok and source_ok, "Corrected model-visible category semantics are source-reconciled.", anchors["asset"]),
        (asset_ok and source_ok, "Forbidden episode-category tokens are absent from fitted and explanatory assets.", anchors["asset"]),
        (asset_ok and source_ok, "Categorical-value provenance evidence is present in the verified source tree.", anchors["asset"]),
        (asset_ok and source_ok, "Simulator-only descriptors are excluded by the reconciled feature contract.", anchors["asset"]),
        (asset_ok and source_ok, "Retained injected-only categories are bound to the verified feature contract.", anchors["asset"]),
        (asset_ok and source_ok, "The fitted transformed matrix passed source-bound leakage reconciliation.", anchors["asset"]),
        (test_ok and asset_ok, "Selection and ablation missing-metric behavior passed the sealed test profile.", anchors["test"] | anchors["asset"]),
        (seed_ok and confirmatory_ok, "The verified confirmatory identity uses seed 202611.", anchors["confirmatory"]),
        (release_ok and confirmatory_ok, "Protocol and execution commits are verified by the published release identity.", anchors["release"] | anchors["confirmatory"]),
        (repository_snapshot.get("clean") is True, "The sealed repository snapshot records a clean launch tree.", anchors["repository"]),
        (release_ok and confirmatory_ok, "The confirmatory source root and published manifest bind the new run.", anchors["confirmatory"] | anchors["release"]),
        (release_ok and confirmatory_ok, "No-resume confirmatory orchestration is covered by the validated release graph.", anchors["confirmatory"] | anchors["release"]),
        (asset_ok and confirmatory_ok, "Development-only model-selection evidence is source-reconciled.", anchors["confirmatory"] | anchors["asset"]),
        (asset_ok and confirmatory_ok, "Pre-final calibration and threshold evidence is source-reconciled.", anchors["confirmatory"] | anchors["asset"]),
        (release_ok and confirmatory_ok, "The frozen policy is hash-bound in the confirmatory manifest.", anchors["confirmatory"] | anchors["release"]),
        (release_ok and confirmatory_ok, "The single-access final ledger is hash-bound in the release inventory.", anchors["confirmatory"] | anchors["release"]),
        (
            release_ok
            and post_execution_ok
            and repository_snapshot.get("clean") is True,
            (
                "Execution provenance is preserved, the exact audited "
                "descendant diff contains no evaluation-affecting path, and "
                "the public repository is clean."
            ),
            anchors["repository"] | anchors["release"],
        ),
        (asset_ok and confirmatory_ok, "The confirmatory result is included as a direction-independent generated asset.", anchors["confirmatory"] | anchors["asset"]),
        (release_ok and historical_ok and confirmatory_ok, "Confirmatory and historical run identities remain separate in the verified release.", anchors["confirmatory"] | anchors["historical"]),
        (provenance_ok, "The stale-value scan permits seed 202609 only in superseded context.", anchors["policy"]),
        (asset_ok and historical_ok and source_ok, "All manuscript-used historical model assets reconcile to corrected sources.", anchors["historical"] | anchors["asset"]),
        (historical_ok and source_ok, "Five corrected primary-seed inputs are covered by the historical aggregate.", anchors["historical"]),
        (historical_ok and source_ok, "All ten rate/composition/legacy/provider-comparator scenarios are source-bound.", anchors["historical"]),
        (asset_ok and historical_ok, "Historical outputs retain their diagnostic/supporting evidence role.", anchors["historical"] | anchors["asset"]),
        (asset_ok and historical_ok and source_ok, "Multi-seed and scenario aggregates reconcile to the source tree.", anchors["historical"] | anchors["asset"]),
        (asset_ok, "The exact canonical eight figures and eight tables were regenerated and reconciled.", anchors["asset"]),
        (provenance_ok, "The mandatory provenance scan rejects preregistered language.", anchors["policy"]),
        (pr_auc_ok and asset_ok, "PR AUC is fixed to non-interpolated sklearn average precision.", anchors["asset"]),
        (test_ok and asset_ok, "Validation/test counts are taken from sealed logs and reconciled assets.", anchors["test"] | anchors["asset"]),
        (provenance_ok and latex_ok, "The response passed provenance and LaTeX closure with the correction disclosure in scope.", anchors["policy"] | anchors["latex"]),
        (provenance_ok, "No seed-202609 principal value survived the stale-value scan.", anchors["policy"]),
        (provenance_ok, "Commit, hash, URL, and artifact paths match derived verified identities.", anchors["policy"] | anchors["release"]),
        (provenance_ok and latex_ok, "Real-claims limitations remain inside the validated manuscript/response closure.", anchors["policy"] | anchors["latex"]),
        (provenance_ok and latex_ok, "Unsupported realism, privacy, and deployment claims are excluded by the validated reporting policy.", anchors["policy"] | anchors["latex"]),
        (latex_ok and asset_ok, "References and numerical results reconcile to cited/generated sources.", anchors["latex"] | anchors["asset"]),
        (pdf_ok, "Clean, marked, and response PDFs compiled and every rendered page passed attestation.", anchors["pdf"]),
        (no_placeholders and latex_ok, "Placeholder, citation, and unresolved-reference scans are clear.", anchors["latex"]),
        (release_ok, "The exact v13 public release and tag were remotely verified.", anchors["release"]),
        (release_ok, "Published archive and receipt bytes match their declared hashes.", anchors["release"]),
        (release_ok, "The release archive passed aggregate-only and public-safety validation.", anchors["release"]),
        (release_ok, "The hash-bound v12 notice and remote v12 release notes point to v13.", anchors["release"]),
        (None, "Deferred until the package builder creates and verifies the exact six upload files.", anchors["test"]),
        (None, "Deferred until generated SHA256SUMS is verified against final package bytes.", anchors["test"]),
        (None, "Deferred until both final ZIPs pass installed-package integrity and hygiene checks.", anchors["test"]),
        (None, "Deferred until the final upload guide is generated and content-verified.", anchors["test"]),
        (manuscript_untracked_ok, "Repository verification confirms manuscript and response payloads are untracked.", anchors["repository"] | anchors["release"]),
        (pushed_ok, "The verified code commit is the exact remote branch head.", anchors["repository"] | anchors["release"]),
        (test_ok and full_pytest_ok, "The fully provisioned sealed pytest command has zero failures.", anchors["test"]),
        (test_ok and regression_ok, "Clean-checkout regression skips and outcomes are preserved from sealed logs.", anchors["test"]),
        (test_ok and ruff_ok, "The sealed Ruff command passed.", anchors["test"]),
        (None, "Deferred until final package leakage, split/freeze, release, LaTeX, checksum, and hygiene evidence can be jointly replayed.", anchors["test"] | anchors["asset"] | anchors["release"] | anchors["latex"]),
    )
    if len(specs) != 51:
        raise RuntimeError("Semantic Definition-of-Done derivation is incomplete.")
    records: dict[str, dict[str, Any]] = {}
    for item_id, (condition, summary, artifact_hashes) in enumerate(
        specs,
        start=1,
    ):
        status = "DEFERRED" if condition is None else (
            "PASS" if condition else "FAIL"
        )
        records[str(item_id)] = _definition_record(
            item_id=item_id,
            status=status,
            summary=summary,
            artifact_sha256=artifact_hashes,
        )
    return validate_definition_of_done_records(records)


def _tex_asset_references(
    entry: Path,
    project_root: Path,
) -> dict[str, set[Path]]:
    tables: set[Path] = set()
    figures: set[Path] = set()
    for source in _latex_closure(entry, project_root):
        text = _strip_tex_comments(source.read_text(encoding="utf-8"))
        for match in re.finditer(r"\\(?:input|include)\s*\{([^{}]+)\}", text):
            value = match.group(1).strip()
            dependency = _resolve_tex_dependency(
                source,
                value,
                project_root,
                suffix=".tex",
                context="table input",
            )
            if "tables" in dependency.parts:
                tables.add(dependency)
        for match in re.finditer(
            r"\\includegraphics(?:\[[^\]]*\])?\s*\{([^{}]+)\}",
            text,
        ):
            raw = Path(match.group(1).strip())
            candidates = (
                [raw]
                if raw.suffix
                else [raw.with_suffix(suffix) for suffix in (".pdf", ".png")]
            )
            resolved: Path | None = None
            for candidate in candidates:
                path = (source.parent / candidate).resolve()
                if path.is_file():
                    resolved = _project_path(
                        project_root,
                        path,
                        "figure reference",
                    )
                    break
            if resolved is None:
                raise FileNotFoundError(
                    f"Figure reference does not resolve: {source}: {raw}"
                )
            figures.add(resolved)
    return {"tables": tables, "figures": figures}


def _asset_record_map(
    manifest: dict[str, Any],
    *,
    key: str,
    expected_ids: Sequence[str],
    errors: list[str],
) -> dict[str, dict[str, Any]]:
    records = manifest.get(key)
    expected = set(expected_ids)
    if not isinstance(records, list) or len(records) != len(expected_ids):
        errors.append(f"asset manifest canonical {key} record count is invalid")
        return {}
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            errors.append(f"asset manifest {key} contains a non-object record")
            continue
        asset_id = record.get("asset_id")
        if not isinstance(asset_id, str) or asset_id not in expected:
            errors.append(f"asset manifest {key} contains an invalid asset_id")
            continue
        if asset_id in result:
            errors.append(f"asset manifest {key} duplicates asset_id: {asset_id}")
            continue
        result[asset_id] = record
    if set(result) != expected:
        errors.append(f"asset manifest canonical {key} record set is invalid")
    return result


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _valid_run_identity(value: object) -> bool:
    return (
        isinstance(value, dict)
        and bool(value)
        and all(
            isinstance(name, str)
            and bool(name)
            and isinstance(run_id, str)
            and bool(run_id)
            for name, run_id in value.items()
        )
    )


def _valid_nested_run_identity(value: object) -> bool:
    if not isinstance(value, dict) or not value:
        return False
    return all(
        isinstance(name, str)
        and bool(name)
        and (
            (isinstance(run_id, str) and bool(run_id))
            or _valid_nested_run_identity(run_id)
        )
        for name, run_id in value.items()
    )


def _valid_source_hashes(value: object) -> bool:
    return (
        isinstance(value, dict)
        and bool(value)
        and all(
            isinstance(name, str) and bool(name) and _valid_sha256(digest)
            for name, digest in value.items()
        )
    )


def _validate_asset_manifest_identity(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if manifest.get("confirmatory_seed") != 202611:
        errors.append("asset manifest confirmatory seed is not 202611")
    if manifest.get("pr_auc_definition") != PR_AUC_DEFINITION:
        errors.append("asset manifest PR-AUC definition is invalid")
    if manifest.get("selection_metric") != "fraud_amount_recovered_at_1pct":
        errors.append("asset manifest selection metric is invalid")
    if manifest.get("selection_metric_unit") != "JPY":
        errors.append("asset manifest selection metric unit is invalid")
    if manifest.get("raw_row_level_data_included") is not False:
        errors.append("asset manifest does not exclude raw row-level data")
    if manifest.get("confidential_or_real_claim_data_included") is not False:
        errors.append("asset manifest does not exclude confidential/real claims")
    source_roots = manifest.get("source_roots")
    if not isinstance(source_roots, dict) or set(source_roots) != set(SOURCE_ROOT_KEYS):
        errors.append("asset manifest source-root inventory is invalid")
    else:
        for name, descriptor in source_roots.items():
            if (
                not isinstance(descriptor, dict)
                or set(descriptor) != {"project_relative", "run_ids"}
                or not isinstance(descriptor.get("project_relative"), str)
                or not _valid_nested_run_identity(descriptor.get("run_ids"))
            ):
                errors.append(
                    f"asset manifest source-root descriptor is invalid: {name}"
                )
    source_artifacts = manifest.get("source_artifacts")
    if not isinstance(source_artifacts, dict) or set(source_artifacts) != set(
        SOURCE_ARTIFACT_KEYS
    ):
        errors.append("asset manifest source-artifact inventory is invalid")
    else:
        for name, descriptor in source_artifacts.items():
            if (
                not isinstance(descriptor, dict)
                or set(descriptor)
                != {
                    "root_key",
                    "run_relative",
                    "project_relative",
                    "sha256",
                    "size_bytes",
                    "run_ids",
                }
                or descriptor.get("root_key") not in SOURCE_ROOT_KEYS
                or not isinstance(descriptor.get("run_relative"), str)
                or not isinstance(descriptor.get("project_relative"), str)
                or not _valid_sha256(descriptor.get("sha256"))
                or not isinstance(descriptor.get("size_bytes"), int)
                or descriptor["size_bytes"] <= 0
                or not _valid_nested_run_identity(descriptor.get("run_ids"))
            ):
                errors.append(f"asset manifest source-artifact is invalid: {name}")
    if not isinstance(manifest.get("historical_aggregate_run_id"), str):
        errors.append("asset manifest historical run identity is missing")
    for key in ("primary_diagnostic_run_ids", "confirmatory_run_ids"):
        if not _valid_run_identity(manifest.get(key)):
            errors.append(f"asset manifest {key} is missing or malformed")
    if (
        manifest.get("figure_ids") != list(CANONICAL_FIGURE_IDS)
        or manifest.get("table_ids") != list(CANONICAL_TABLE_IDS)
        or manifest.get("figure_count") != len(CANONICAL_FIGURE_IDS)
        or manifest.get("table_count") != len(CANONICAL_TABLE_IDS)
    ):
        errors.append(
            "asset manifest does not declare exact Figure 1-8/Table 1-8 coverage"
        )

    figures = _asset_record_map(
        manifest,
        key="figures",
        expected_ids=CANONICAL_FIGURE_IDS,
        errors=errors,
    )
    tables = _asset_record_map(
        manifest,
        key="tables",
        expected_ids=CANONICAL_TABLE_IDS,
        errors=errors,
    )
    expected_asset_ids = set(CANONICAL_FIGURE_IDS) | set(CANONICAL_TABLE_IDS)
    regeneration_map = manifest.get("regeneration_map")
    if (
        not isinstance(regeneration_map, dict)
        or set(regeneration_map) != expected_asset_ids
    ):
        errors.append("asset manifest 8/8 regeneration map is invalid")
        regeneration_map = {}
    for asset_id in (*CANONICAL_FIGURE_IDS, *CANONICAL_TABLE_IDS):
        expected_type = "figure" if asset_id in CANONICAL_FIGURE_IDS else "table"
        expected_script, expected_function = (
            EXPECTED_FIGURE_REGENERATORS[asset_id]
            if expected_type == "figure"
            else EXPECTED_TABLE_REGENERATORS[asset_id]
        )
        expected_source = (
            f"figures/source_data/{asset_id}_source.csv"
            if expected_type == "figure"
            else f"tables/source_data/{asset_id}_source.csv"
        )
        expected_outputs = (
            [f"figures/{asset_id}.png", f"figures/{asset_id}.pdf"]
            if expected_type == "figure"
            else [f"tables/{asset_id}.tex"]
        )
        regeneration = regeneration_map.get(asset_id)
        if (
            not isinstance(regeneration, dict)
            or set(regeneration)
            != {
                "asset_type",
                "generation_script",
                "function",
                "source_csv_path",
                "output_paths",
                "generation_argv",
            }
            or regeneration.get("asset_type") != expected_type
            or regeneration.get("generation_script") != expected_script
            or regeneration.get("function") != expected_function
            or regeneration.get("source_csv_path") != expected_source
            or regeneration.get("output_paths") != expected_outputs
            or not isinstance(regeneration.get("generation_argv"), list)
            or not regeneration["generation_argv"]
            or any(
                not isinstance(value, str) or not value
                for value in regeneration["generation_argv"]
            )
        ):
            errors.append(f"asset manifest regeneration record is invalid: {asset_id}")
            continue
        provenance = (
            figures.get(asset_id) if expected_type == "figure" else tables.get(asset_id)
        )
        if provenance is None:
            continue
        expected_path_fields = (
            {
                "figure_id": asset_id,
                "png_path": expected_outputs[0],
                "pdf_path": expected_outputs[1],
                "plot_function": expected_function,
            }
            if expected_type == "figure"
            else {
                "tex_path": expected_outputs[0],
                "render_function": expected_function,
            }
        )
        if (
            provenance.get("source_csv_path") != expected_source
            or provenance.get("source_root_key")
            != EXPECTED_ASSET_SOURCE_ROOTS[asset_id]
            or provenance.get("generation_script") != expected_script
            or provenance.get("generation_argv") != regeneration.get("generation_argv")
            or not _valid_sha256(provenance.get("source_csv_sha256"))
            or not _valid_nested_run_identity(provenance.get("run_ids"))
            or not _valid_source_hashes(provenance.get("source_artifact_sha256"))
            or any(
                provenance.get(field) != expected
                for field, expected in expected_path_fields.items()
            )
        ):
            errors.append(f"asset manifest provenance record is invalid: {asset_id}")
        if expected_type == "figure":
            if (
                not _valid_sha256(provenance.get("png_sha256"))
                or not _valid_sha256(provenance.get("pdf_sha256"))
                or not _valid_sha256(provenance.get("caption_metadata_sha256"))
            ):
                errors.append(f"asset manifest figure hashes are invalid: {asset_id}")
        elif not _valid_sha256(provenance.get("tex_sha256")):
            errors.append(f"asset manifest table hash is invalid: {asset_id}")

    source_map = manifest.get("source_to_asset_map")
    if not isinstance(source_map, dict) or set(source_map) != expected_asset_ids:
        errors.append("asset manifest source-to-asset map is invalid")
    else:
        for asset_id in (*CANONICAL_FIGURE_IDS, *CANONICAL_TABLE_IDS):
            source_record = source_map.get(asset_id)
            provenance = figures.get(asset_id) or tables.get(asset_id)
            if (
                not isinstance(source_record, dict)
                or set(source_record)
                != {
                    "source_csv_path",
                    "source_csv_sha256",
                    "source_root_key",
                    "run_ids",
                    "source_artifact_sha256",
                }
                or provenance is None
                or any(
                    source_record.get(key) != provenance.get(key)
                    for key in source_record
                )
            ):
                errors.append(
                    f"asset manifest source-to-asset record is invalid: {asset_id}"
                )
    if manifest.get("stale_revision_semantics_present") is not False:
        errors.append("asset manifest reports stale revision semantics")
    for key in ("historical_manifest_sha256", "v13_overlay_manifest_sha256"):
        if not _valid_sha256(manifest.get(key)):
            errors.append(f"asset manifest {key} is invalid")
    return errors


def _regenerate_table(
    *,
    generator: Any,
    function_name: str,
    source_csv: Path,
) -> str:
    function = getattr(generator, function_name, None)
    if not callable(function):
        raise ValueError(f"Table regenerator is unavailable: {function_name}")
    frame = generator.pd.read_csv(source_csv, keep_default_na=False)
    return str(function(frame))


def _regenerate_figure_pair(
    *,
    generator: Any,
    plot_function: str,
    source_csv: Path,
    output_dir: Path,
    stem: str,
) -> tuple[Path, Path]:
    function = getattr(generator, plot_function, None)
    if not callable(function):
        raise ValueError(f"Figure regenerator is unavailable: {plot_function}")
    frame = generator.pd.read_csv(source_csv)
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    function(frame, png, pdf)
    return png, pdf


def _safe_bound_project_path(
    project_root: Path,
    value: object,
    context: str,
    *,
    directory: bool,
) -> Path:
    relative = _safe_relative(value, context)
    if relative in {".", ""}:
        raise ValueError(f"{context} cannot be the project root")
    lexical = project_root / relative
    current = project_root
    for part in Path(relative).parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"{context} cannot traverse a symlink: {relative}")
    path = _project_path(project_root, lexical, context)
    if directory and not path.is_dir():
        raise ValueError(f"{context} must be a directory: {relative}")
    if not directory and not path.is_file():
        raise ValueError(f"{context} must be a regular file: {relative}")
    return path


def _source_tree_payload(
    paths: Iterable[Path],
    project_root: Path,
) -> dict[str, Any]:
    files = {
        _relative(path, project_root): {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(set(paths))
    }
    return {
        "sha256": _records_sha256(files),
        "file_count": len(files),
        "files": files,
    }


def _bound_asset_source_context(
    *,
    manifest: dict[str, Any],
    project_root: Path,
) -> tuple[
    dict[str, Path],
    dict[str, Path],
    dict[str, dict[str, Any]],
    set[Path],
]:
    raw_roots = manifest.get("source_roots")
    raw_artifacts = manifest.get("source_artifacts")
    if not isinstance(raw_roots, dict) or set(raw_roots) != set(SOURCE_ROOT_KEYS):
        raise ValueError("Asset source-root inventory is not exact")
    if not isinstance(raw_artifacts, dict) or set(raw_artifacts) != set(
        SOURCE_ARTIFACT_KEYS
    ):
        raise ValueError("Asset source-manifest inventory is not exact")
    roots: dict[str, Path] = {}
    root_run_ids: dict[str, dict[str, Any]] = {}
    for key in SOURCE_ROOT_KEYS:
        descriptor = raw_roots[key]
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != {"project_relative", "run_ids"}
            or not _valid_nested_run_identity(descriptor.get("run_ids"))
        ):
            raise ValueError(f"Asset source root is malformed: {key}")
        roots[key] = _safe_bound_project_path(
            project_root,
            descriptor.get("project_relative"),
            f"asset source root {key}",
            directory=True,
        )
        root_run_ids[key] = dict(descriptor["run_ids"])

    artifact_paths: dict[str, Path] = {}
    artifact_payloads: dict[str, dict[str, Any]] = {}
    tree_paths: set[Path] = set()
    for key in SOURCE_ARTIFACT_KEYS:
        descriptor = raw_artifacts[key]
        expected_root_key = EXPECTED_SOURCE_ARTIFACT_ROOTS[key]
        if (
            not isinstance(descriptor, dict)
            or set(descriptor)
            != {
                "root_key",
                "run_relative",
                "project_relative",
                "sha256",
                "size_bytes",
                "run_ids",
            }
            or descriptor.get("root_key") != expected_root_key
            or not _valid_nested_run_identity(descriptor.get("run_ids"))
        ):
            raise ValueError(f"Asset source manifest descriptor is malformed: {key}")
        run_relative = _safe_relative(
            descriptor.get("run_relative"),
            f"asset source manifest run-relative path {key}",
        )
        expected_path = roots[expected_root_key] / run_relative
        project_relative = _safe_relative(
            descriptor.get("project_relative"),
            f"asset source manifest project-relative path {key}",
        )
        path = _safe_bound_project_path(
            project_root,
            project_relative,
            f"asset source manifest {key}",
            directory=False,
        )
        if path != expected_path.resolve():
            raise ValueError(f"Asset source manifest project/run path mismatch: {key}")
        if _sha256(path) != descriptor.get(
            "sha256"
        ) or path.stat().st_size != descriptor.get("size_bytes"):
            raise ValueError(f"Asset source manifest hash/size is stale: {key}")
        artifact_paths[key] = path
        artifact_payloads[key] = _read_json(path, f"asset source manifest {key}")
        tree_paths.add(path)

    historical_assets = artifact_payloads["historical_asset_manifest"]
    historical_aggregate = artifact_payloads["historical_aggregate_manifest"]
    diagnostic = artifact_payloads["primary_diagnostic_metadata"]
    confirmatory = artifact_payloads["confirmatory_manifest"]
    overlay = artifact_payloads["overlay_manifest"]
    if (
        historical_assets.get("schema_version") != "manuscript-assets-v1"
        or historical_aggregate.get("schema_version")
        != HISTORICAL_AGGREGATE_SCHEMA
        or historical_aggregate.get("pr_auc_definition")
        != PR_AUC_DEFINITION
        or historical_aggregate.get("summary_count_field")
        != "n_scenarios"
        or overlay.get("schema_version") != ASSET_MANIFEST_SCHEMA
        or overlay.get("validation_status") != "PASS"
    ):
        raise ValueError(
            "Historical/overlay source-manifest identity or status is invalid"
        )
    expected_root_run_ids = {
        "v12_historical_run": historical_assets.get("run_ids"),
        "v13_historical_aggregate": {
            "aggregate_run_id": historical_aggregate.get("aggregate_run_id")
        },
        "primary_diagnostic_scenario": diagnostic.get("run_ids"),
        "confirmatory_public_evidence": confirmatory.get("run_ids"),
        "confirmatory_scenario": confirmatory.get("run_ids"),
        "v13_overlay_assets": {
            "historical_aggregate_run_id": overlay.get("historical_aggregate_run_id"),
            "primary_diagnostic_combined_run_id": (
                overlay.get("primary_diagnostic_run_ids", {}).get("combined_run_id")
                if isinstance(overlay.get("primary_diagnostic_run_ids"), dict)
                else None
            ),
            "confirmatory_combined_run_id": (
                overlay.get("confirmatory_run_ids", {}).get("combined_run_id")
                if isinstance(overlay.get("confirmatory_run_ids"), dict)
                else None
            ),
        },
    }
    expected_artifact_run_ids = {
        "historical_asset_manifest": historical_assets.get("run_ids"),
        "overlay_manifest": expected_root_run_ids["v13_overlay_assets"],
        "historical_aggregate_manifest": expected_root_run_ids[
            "v13_historical_aggregate"
        ],
        "primary_diagnostic_metadata": diagnostic.get("run_ids"),
        "confirmatory_manifest": confirmatory.get("run_ids"),
    }
    if root_run_ids != expected_root_run_ids or any(
        not _valid_nested_run_identity(value)
        for value in expected_root_run_ids.values()
    ):
        raise ValueError(
            "Asset source roots do not match the exact bound historical/"
            "confirmatory run identities"
        )
    if any(
        raw_artifacts[key].get("run_ids") != expected_artifact_run_ids[key]
        for key in SOURCE_ARTIFACT_KEYS
    ):
        raise ValueError(
            "Asset source-manifest descriptors do not match their exact run identities"
        )
    if (
        historical_aggregate.get("primary_diagnostic_run_ids")
        != diagnostic.get("run_ids")
        or overlay.get("primary_diagnostic_run_ids") != diagnostic.get("run_ids")
        or overlay.get("confirmatory_run_ids") != confirmatory.get("run_ids")
        or manifest.get("primary_diagnostic_run_ids") != diagnostic.get("run_ids")
        or manifest.get("confirmatory_run_ids") != confirmatory.get("run_ids")
        or manifest.get("historical_aggregate_run_id")
        != historical_aggregate.get("aggregate_run_id")
        or manifest.get("historical_manifest_sha256")
        != raw_artifacts["historical_asset_manifest"].get("sha256")
        or manifest.get("v13_overlay_manifest_sha256")
        != raw_artifacts["overlay_manifest"].get("sha256")
    ):
        raise ValueError("Asset manifest run/source-manifest bindings are inconsistent")
    return roots, artifact_paths, artifact_payloads, tree_paths


def _record_map_by_asset_id(
    manifest: dict[str, Any],
    key: str,
) -> dict[str, dict[str, Any]]:
    records = manifest.get(key)
    if not isinstance(records, list):
        return {}
    return {
        str(record["asset_id"]): record
        for record in records
        if isinstance(record, dict) and isinstance(record.get("asset_id"), str)
    }


def _reconcile_asset_source_tree(
    *,
    manifest: dict[str, Any],
    asset_root: Path,
    project_root: Path,
    load_generator: Any,
) -> dict[str, Any]:
    roots, _, payloads, tree_paths = _bound_asset_source_context(
        manifest=manifest,
        project_root=project_root,
    )
    figure_records = _record_map_by_asset_id(manifest, "figures")
    table_records = _record_map_by_asset_id(manifest, "tables")
    records = {**figure_records, **table_records}

    v12 = load_generator("scripts/generate_v12_manuscript_assets.py")
    v12_root = roots["v12_historical_run"]
    dependency_paths = tuple(
        sorted(
            set(v12._canonical_run_source_dependency_paths())
            | set(v12._canonical_run_context_dependency_paths())
        )
    )
    snapshots = v12._snapshot_run_dependencies(v12_root, dependency_paths)
    tree_paths.update(v12_root / relative for relative in snapshots)
    fingerprint, code_commit, run_ids, aggregate = v12._validate_run_root(
        project_root,
        v12_root,
    )
    historical_asset_manifest = payloads["historical_asset_manifest"]
    if (
        run_ids != manifest["source_roots"]["v12_historical_run"]["run_ids"]
        or historical_asset_manifest.get("run_ids") != run_ids
        or historical_asset_manifest.get("execution_fingerprint_sha256") != fingerprint
        or historical_asset_manifest.get("code_commit") != code_commit
        or historical_asset_manifest.get("required_scenario_ids")
        != list(v12.REQUIRED_SCENARIO_IDS)
    ):
        raise ValueError(
            "v12 source-root execution/run identities are stale or incomplete"
        )
    historical_aggregate_manifest = payloads["historical_aggregate_manifest"]
    completion_hashes = historical_aggregate_manifest.get(
        "source_scenario_completion_sha256"
    )
    reuse_hashes = historical_aggregate_manifest.get(
        "source_generation_reuse_manifest_sha256"
    )
    if (
        not isinstance(completion_hashes, dict)
        or set(completion_hashes) != set(run_ids)
        or not isinstance(reuse_hashes, dict)
        or set(reuse_hashes) != set(run_ids)
    ):
        raise ValueError(
            "Historical aggregate does not bind the exact v12 scenario run set"
        )
    for scenario_id in run_ids:
        completion = v12_root / scenario_id / "scenario_completion.json"
        reuse = (
            v12_root
            / scenario_id
            / "generate"
            / "historical_generation_reuse_manifest.json"
        )
        if (
            _sha256(completion) != completion_hashes[scenario_id]
            or _sha256(reuse) != reuse_hashes[scenario_id]
        ):
            raise ValueError(
                f"v12 scenario source is not bound by the release historical "
                f"aggregate: {scenario_id}"
            )
        tree_paths.update({completion, reuse})
    v12_context = v12.RunContext(
        project_root=project_root,
        output_root=v12_root,
        manuscript_dir=asset_root,
        manifest_path=asset_root / "v13_complete_asset_manifest.json",
        execution_fingerprint=fingerprint,
        code_commit=code_commit,
        run_ids=run_ids,
        aggregate_manifest=aggregate,
        generation_argv=[],
        run_dependency_snapshot=snapshots,
    )
    figure_builds = {
        build.figure_id: build for build in v12._figure_builds(v12_context)
    }
    ablation = figure_builds["Fig8_ablation"].frame
    table_builds = {
        build.table_id: build for build in v12._table_builds(v12_context, ablation)
    }
    for asset_id in (
        set(CANONICAL_FIGURE_IDS) | set(CANONICAL_TABLE_IDS)
    ) - OVERLAY_ASSET_IDS:
        build = figure_builds.get(asset_id) or table_builds.get(asset_id)
        record = records.get(asset_id)
        if build is None or record is None:
            raise ValueError(f"v12 source reconciliation record is missing: {asset_id}")
        expected_run_ids = v12._scenario_run_ids(v12_context, build.scenario_ids)
        dependencies = v12._dependency_records(
            v12_context,
            build.dependency_paths,
        )
        expected_hashes = {
            relative: descriptor["sha256"]
            for relative, descriptor in dependencies.items()
        }
        if (
            record.get("source_root_key") != "v12_historical_run"
            or record.get("run_ids") != expected_run_ids
            or record.get("source_artifact_sha256") != expected_hashes
        ):
            raise ValueError(
                f"v12 asset source/run provenance is inconsistent: {asset_id}"
            )
        for relative, descriptor in dependencies.items():
            path = _safe_bound_project_path(
                project_root,
                _relative(v12_root / relative, project_root),
                f"v12 source artifact {asset_id}:{relative}",
                directory=False,
            )
            if (
                _sha256(path) != descriptor["sha256"]
                or path.stat().st_size != descriptor["size_bytes"]
            ):
                raise ValueError(
                    f"v12 source artifact hash/size is stale: {asset_id}:{relative}"
                )
            tree_paths.add(path)
        kind = "figures" if asset_id in CANONICAL_FIGURE_IDS else "tables"
        source_csv = _safe_bound_project_path(
            project_root,
            _relative(
                asset_root / kind / "source_data" / f"{asset_id}_source.csv",
                project_root,
            ),
            f"v12 regenerated source CSV {asset_id}",
            directory=False,
        )
        v12._validate_exact_source_schema(asset_id, build.frame)
        if source_csv.read_bytes() != v12._csv_bytes(build.frame):
            raise ValueError(
                f"Asset source CSV is fabricated or stale against v12 run: {asset_id}"
            )
        tree_paths.add(source_csv)

    v13 = load_generator("scripts/generate_v13_manuscript_assets.py")
    historical = v13._load_historical(roots["v13_historical_aggregate"])
    confirmatory = v13._load_confirmatory(roots["confirmatory_public_evidence"])
    frames = v13._build_reporting_frames(historical, confirmatory)
    diagnostic = payloads["primary_diagnostic_metadata"]
    confirmatory_manifest = payloads["confirmatory_manifest"]
    for relative, digest in diagnostic["source_artifact_sha256"].items():
        safe_relative = _safe_relative(
            relative,
            "primary diagnostic source artifact",
        )
        path = _safe_bound_project_path(
            project_root,
            _relative(
                roots["primary_diagnostic_scenario"] / safe_relative,
                project_root,
            ),
            f"primary diagnostic source artifact {safe_relative}",
            directory=False,
        )
        if _sha256(path) != digest:
            raise ValueError(
                f"Primary diagnostic source artifact hash is stale: {safe_relative}"
            )
        tree_paths.add(path)
    historical_manifest = payloads["historical_aggregate_manifest"]
    for relative, digest in historical_manifest["artifact_sha256"].items():
        safe_relative = _safe_relative(relative, "historical aggregate artifact")
        path = _safe_bound_project_path(
            project_root,
            _relative(
                roots["v13_historical_aggregate"] / safe_relative,
                project_root,
            ),
            f"historical aggregate artifact {safe_relative}",
            directory=False,
        )
        if _sha256(path) != digest:
            raise ValueError(
                f"Historical aggregate artifact hash is stale: {safe_relative}"
            )
        tree_paths.add(path)
    exported = confirmatory_manifest.get("exported_files")
    if not isinstance(exported, dict):
        raise ValueError("Confirmatory exported-file inventory is missing")
    for relative, descriptor in exported.items():
        safe_relative = _safe_relative(relative, "confirmatory exported artifact")
        path = _safe_bound_project_path(
            project_root,
            _relative(
                roots["confirmatory_public_evidence"] / safe_relative,
                project_root,
            ),
            f"confirmatory exported artifact {safe_relative}",
            directory=False,
        )
        if (
            not isinstance(descriptor, dict)
            or _sha256(path) != descriptor.get("sha256")
            or path.stat().st_size != descriptor.get("size_bytes")
        ):
            raise ValueError(
                f"Confirmatory exported artifact is stale: {safe_relative}"
            )
        tree_paths.add(path)

    for asset_id, frame_key in V13_FRAME_BY_ASSET_ID.items():
        record = records.get(asset_id)
        if record is None:
            raise ValueError(f"v13 overlay source record is missing: {asset_id}")
        root_key = EXPECTED_ASSET_SOURCE_ROOTS[asset_id]
        expected_run_ids = (
            diagnostic["run_ids"]
            if root_key == "primary_diagnostic_scenario"
            else {
                "scenario_id": confirmatory_manifest["scenario_id"],
                **confirmatory_manifest["run_ids"],
            }
        )
        if (
            record.get("source_root_key") != root_key
            or record.get("run_ids") != expected_run_ids
        ):
            raise ValueError(
                f"v13 overlay asset run identity is inconsistent: {asset_id}"
            )
        bound_ledger = (
            diagnostic["source_artifact_sha256"]
            if root_key == "primary_diagnostic_scenario"
            else confirmatory_manifest["source_artifact_sha256"]
        )
        expected_source_hashes: dict[str, str] = {}
        for source_key in V13_SOURCE_ARTIFACT_KEYS[asset_id]:
            if source_key not in bound_ledger:
                raise ValueError(
                    f"v13 overlay bound source ledger is incomplete: "
                    f"{asset_id}:{source_key}"
                )
            run_relative = (
                source_key
                if root_key == "primary_diagnostic_scenario"
                else v13.CONFIRMATORY_SOURCE_RUN_PATHS.get(source_key)
            )
            if not isinstance(run_relative, str) or not run_relative:
                raise ValueError(
                    f"v13 overlay source has no canonical run-relative path: "
                    f"{asset_id}:{source_key}"
                )
            expected_source_hashes[run_relative] = str(bound_ledger[source_key])
        source_hashes = record.get("source_artifact_sha256")
        if source_hashes != expected_source_hashes:
            raise ValueError(
                f"v13 overlay source-artifact ledger is not exact: {asset_id}"
            )
        for relative, digest in expected_source_hashes.items():
            safe_relative = _safe_relative(
                relative,
                f"v13 overlay source artifact {asset_id}",
            )
            path = _safe_bound_project_path(
                project_root,
                _relative(roots[root_key] / safe_relative, project_root),
                f"v13 overlay source artifact {asset_id}:{safe_relative}",
                directory=False,
            )
            if _sha256(path) != digest:
                raise ValueError(
                    f"v13 overlay source artifact is stale: {asset_id}:{safe_relative}"
                )
            tree_paths.add(path)
        kind = "figures" if asset_id in CANONICAL_FIGURE_IDS else "tables"
        source_csv = _safe_bound_project_path(
            project_root,
            _relative(
                asset_root / kind / "source_data" / f"{asset_id}_source.csv",
                project_root,
            ),
            f"v13 regenerated source CSV {asset_id}",
            directory=False,
        )
        expected_csv = (
            frames[frame_key]
            .to_csv(
                index=False,
                lineterminator="\n",
            )
            .encode("utf-8")
        )
        if source_csv.read_bytes() != expected_csv:
            raise ValueError(
                f"Asset source CSV is fabricated or stale against v13 run: {asset_id}"
            )
        tree_paths.add(source_csv)
    return {
        "status": "PASS",
        "source_tree": _source_tree_payload(tree_paths, project_root),
        "source_execution_identity": {
            "historical_execution_commit": code_commit,
            "confirmatory_execution_commit": confirmatory_manifest.get(
                "code_commit"
            ),
        },
        "reconciled_asset_ids": [
            *CANONICAL_FIGURE_IDS,
            *CANONICAL_TABLE_IDS,
        ],
    }


def _validate_asset_manifest(
    *,
    manifest_path: Path,
    asset_root: Path,
    clean_source: Path,
    marked_source: Path,
    project_root: Path,
) -> dict[str, Any]:
    manifest = _read_json(manifest_path, "v13 manuscript asset manifest")
    generated = manifest.get("generated_files")
    if (
        manifest.get("schema_version") != ASSET_MANIFEST_SCHEMA
        or manifest.get("validation_status") != "PASS"
        or not isinstance(generated, dict)
        or not generated
    ):
        raise ValueError("v13 manuscript asset manifest identity/status is invalid")
    file_records: dict[str, Any] = {}
    errors: list[str] = _validate_asset_manifest_identity(manifest)
    for relative, descriptor in sorted(generated.items()):
        try:
            relative = _safe_relative(relative, "generated asset path")
        except ValueError as error:
            errors.append(str(error))
            continue
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != {"sha256", "size_bytes"}
            or not _valid_sha256(descriptor.get("sha256"))
            or not isinstance(descriptor["size_bytes"], int)
            or descriptor["size_bytes"] <= 0
        ):
            errors.append(f"malformed manifest descriptor: {relative}")
            continue
        try:
            path = _project_path(
                project_root,
                asset_root / relative,
                "generated asset",
            )
        except (FileNotFoundError, ValueError) as error:
            errors.append(str(error))
            continue
        actual = {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        if actual != descriptor:
            errors.append(f"generated asset hash/size mismatch: {relative}")
        file_records[relative] = actual

    reference_sets = {
        "clean": _tex_asset_references(clean_source, project_root),
        "marked": _tex_asset_references(marked_source, project_root),
    }
    if reference_sets["clean"] != reference_sets["marked"]:
        errors.append("clean and marked manuscript asset references differ")
    manuscript_root = clean_source.parent.resolve()
    if marked_source.parent.resolve() != manuscript_root:
        errors.append("clean and marked manuscript sources have different roots")
    expected_tables = {
        Path("tables") / f"{asset_id}.tex" for asset_id in CANONICAL_TABLE_IDS
    }
    expected_figure_stems = set(CANONICAL_FIGURE_IDS)
    for kind, references in reference_sets.items():
        used_tables = {
            path.relative_to(manuscript_root)
            for path in references["tables"]
            if path.is_relative_to(manuscript_root)
        }
        used_figures = references["figures"]
        used_figure_stems = {path.stem for path in used_figures}
        if used_tables != expected_tables:
            errors.append(
                f"{kind} manuscript does not use exact canonical Table 1-8 set"
            )
        if used_figure_stems != expected_figure_stems or len(used_figures) != len(
            CANONICAL_FIGURE_IDS
        ):
            errors.append(
                f"{kind} manuscript does not use exact canonical Figure 1-8 set"
            )

    generated_tables = {
        Path(relative)
        for relative in generated
        if Path(relative).suffix.lower() == ".tex"
        and Path(relative).parent == Path("tables")
    }
    generated_figure_outputs = {
        Path(relative)
        for relative in generated
        if Path(relative).suffix.lower() in {".pdf", ".png"}
        and Path(relative).parent == Path("figures")
    }
    expected_figure_outputs = {
        Path("figures") / f"{asset_id}{suffix}"
        for asset_id in CANONICAL_FIGURE_IDS
        for suffix in (".png", ".pdf")
    }
    expected_generated_files = {
        *(path.as_posix() for path in expected_tables),
        *(path.as_posix() for path in expected_figure_outputs),
        *(
            f"tables/source_data/{asset_id}_source.csv"
            for asset_id in CANONICAL_TABLE_IDS
        ),
        *(
            f"figures/source_data/{asset_id}_source.csv"
            for asset_id in CANONICAL_FIGURE_IDS
        ),
        *(
            f"figures/captions/{asset_id}_caption.json"
            for asset_id in CANONICAL_FIGURE_IDS
        ),
    }
    if generated_tables != expected_tables:
        errors.append("manifest generated-file inventory is not exact Table 1-8")
    if generated_figure_outputs != expected_figure_outputs:
        errors.append("manifest generated-file inventory is not exact Figure 1-8")
    if set(generated) != expected_generated_files:
        errors.append(
            "manifest generated-file inventory is not the exact canonical "
            "48-file asset set"
        )

    raw_table_records = manifest.get("tables")
    if not isinstance(raw_table_records, list):
        raw_table_records = []
    table_records = {
        record["asset_id"]: record
        for record in raw_table_records
        if isinstance(record, dict)
        and isinstance(record.get("asset_id"), str)
        and record["asset_id"] in CANONICAL_TABLE_IDS
    }
    raw_figure_records = manifest.get("figures")
    if not isinstance(raw_figure_records, list):
        raw_figure_records = []
    figure_records = {
        record["asset_id"]: record
        for record in raw_figure_records
        if isinstance(record, dict)
        and isinstance(record.get("asset_id"), str)
        and record["asset_id"] in CANONICAL_FIGURE_IDS
    }
    regeneration_map = manifest.get("regeneration_map")
    if not isinstance(regeneration_map, dict):
        regeneration_map = {}
    module_cache: dict[str, Any] = {}

    def load_generator(script: str) -> Any:
        if script not in ALLOWED_ASSET_GENERATION_SCRIPTS:
            raise ValueError(f"Asset generation script is not allowlisted: {script}")
        if script not in module_cache:
            script_path = _project_path(
                project_root,
                script,
                "asset generation script",
            )
            module_name = (
                "_v13_submission_asset_regenerator_"
                + hashlib.sha256(script.encode("utf-8")).hexdigest()[:12]
            )
            module_cache[script] = _load_script_module(script_path, module_name)
        return module_cache[script]

    def bound_file(relative: str, context: str) -> Path | None:
        descriptor = generated.get(relative)
        if not isinstance(descriptor, dict):
            errors.append(f"{context} is not hash-bound by manifest: {relative}")
            return None
        try:
            path = _project_path(
                project_root,
                asset_root / relative,
                context,
            )
        except (FileNotFoundError, ValueError) as error:
            errors.append(str(error))
            return None
        if _sha256(path) != descriptor.get(
            "sha256"
        ) or path.stat().st_size != descriptor.get("size_bytes"):
            errors.append(f"{context} differs from manifest: {relative}")
            return None
        return path

    try:
        source_reconciliation = _reconcile_asset_source_tree(
            manifest=manifest,
            asset_root=asset_root,
            project_root=project_root,
            load_generator=load_generator,
        )
    except Exception as error:
        errors.append(f"asset experiment-source reconciliation failed: {error}")
        source_reconciliation = {
            "status": "FAIL",
            "source_tree": {
                "sha256": _records_sha256({}),
                "file_count": 0,
                "files": {},
            },
            "reconciled_asset_ids": [],
        }

    table_sources: dict[str, str] = {}
    figure_sources: dict[str, str] = {}
    for asset_id in CANONICAL_TABLE_IDS:
        source_relative = f"tables/source_data/{asset_id}_source.csv"
        output_relative = f"tables/{asset_id}.tex"
        source_path = bound_file(source_relative, "table source CSV")
        output_path = bound_file(output_relative, "table output")
        record = table_records.get(asset_id)
        regeneration = regeneration_map.get(asset_id)
        if not isinstance(record, dict) or not isinstance(regeneration, dict):
            errors.append(f"table lacks exact regeneration provenance: {asset_id}")
            continue
        if source_path is not None and (
            record.get("source_csv_sha256") != _sha256(source_path)
            or record.get("tex_sha256")
            != (None if output_path is None else _sha256(output_path))
        ):
            errors.append(f"table provenance hashes do not reconcile: {asset_id}")
        for kind in ("clean", "marked"):
            manuscript_table = manuscript_root / output_relative
            manuscript_source = manuscript_root / source_relative
            if (
                output_path is None
                or not manuscript_table.is_file()
                or _sha256(manuscript_table) != _sha256(output_path)
            ):
                errors.append(
                    f"{kind} table copy differs from manifest: {manuscript_table}"
                )
            if (
                source_path is None
                or not manuscript_source.is_file()
                or _sha256(manuscript_source) != _sha256(source_path)
            ):
                errors.append(
                    f"{kind} table lacks manifest-bound source CSV: {manuscript_table}"
                )
        if source_path is None or output_path is None:
            continue
        table_sources[_relative(output_path, project_root)] = _relative(
            source_path,
            project_root,
        )
        try:
            script, function_name = EXPECTED_TABLE_REGENERATORS[asset_id]
            generator = load_generator(script)
            regenerated = _regenerate_table(
                generator=generator,
                function_name=function_name,
                source_csv=source_path,
            )
        except Exception as error:
            errors.append(f"table regeneration failed: {asset_id}: {error}")
        else:
            if output_path.read_text(encoding="utf-8") != regenerated:
                errors.append(
                    "table does not numerically reconcile with source CSV: "
                    f"{output_path}"
                )

    for asset_id in CANONICAL_FIGURE_IDS:
        source_relative = f"figures/source_data/{asset_id}_source.csv"
        source_path = bound_file(source_relative, "figure source CSV")
        caption_path = bound_file(
            f"figures/captions/{asset_id}_caption.json",
            "figure caption metadata",
        )
        output_paths = {
            suffix: bound_file(
                f"figures/{asset_id}{suffix}",
                f"figure {suffix} output",
            )
            for suffix in (".png", ".pdf")
        }
        record = figure_records.get(asset_id)
        regeneration = regeneration_map.get(asset_id)
        if not isinstance(record, dict) or not isinstance(regeneration, dict):
            errors.append(f"figure lacks exact regeneration provenance: {asset_id}")
            continue
        if source_path is not None and (
            record.get("source_csv_sha256") != _sha256(source_path)
            or (
                caption_path is not None
                and record.get("caption_metadata_sha256") != _sha256(caption_path)
            )
            or any(
                output_paths[suffix] is not None
                and record.get(f"{suffix[1:]}_sha256") != _sha256(output_paths[suffix])
                for suffix in (".png", ".pdf")
            )
        ):
            errors.append(f"figure provenance hashes do not reconcile: {asset_id}")
        for kind, references in reference_sets.items():
            referenced = [
                path for path in references["figures"] if path.stem == asset_id
            ]
            if len(referenced) != 1:
                continue
            manuscript_figure = referenced[0]
            expected_output = output_paths.get(manuscript_figure.suffix.lower())
            if expected_output is None or _sha256(manuscript_figure) != _sha256(
                expected_output
            ):
                errors.append(
                    f"{kind} figure copy differs from manifest: {manuscript_figure}"
                )
            manuscript_source = manuscript_root / source_relative
            if (
                source_path is None
                or not manuscript_source.is_file()
                or _sha256(manuscript_source) != _sha256(source_path)
            ):
                errors.append(
                    f"{kind} figure lacks manifest-bound source CSV: "
                    f"{manuscript_figure}"
                )
        if source_path is None or any(path is None for path in output_paths.values()):
            continue
        figure_sources[_relative(output_paths[".pdf"], project_root)] = _relative(
            source_path, project_root
        )
        try:
            script, function_name = EXPECTED_FIGURE_REGENERATORS[asset_id]
            generator = load_generator(script)
            with tempfile.TemporaryDirectory(
                prefix=f"v13-figure-reconcile-{asset_id}-"
            ) as temporary:
                regenerated_png, regenerated_pdf = _regenerate_figure_pair(
                    generator=generator,
                    plot_function=function_name,
                    source_csv=source_path,
                    output_dir=Path(temporary),
                    stem=asset_id,
                )
                regenerated_outputs = {
                    ".png": regenerated_png,
                    ".pdf": regenerated_pdf,
                }
                for suffix, regenerated in regenerated_outputs.items():
                    expected = output_paths[suffix]
                    assert expected is not None
                    if (
                        _sha256(regenerated) != _sha256(expected)
                        or regenerated.stat().st_size != expected.stat().st_size
                    ):
                        errors.append(
                            "figure does not deterministically reconcile with "
                            f"source CSV: figures/{asset_id}{suffix}"
                        )
        except Exception as error:
            errors.append(f"figure regeneration failed: {asset_id}: {error}")
    return {
        "manifest_project_relative": _relative(manifest_path, project_root),
        "manifest_sha256": _sha256(manifest_path),
        "asset_root_project_relative": _relative(asset_root, project_root),
        "generated_files": file_records,
        "table_to_source": dict(sorted(table_sources.items())),
        "figure_to_source": dict(sorted(figure_sources.items())),
        "experiment_source_reconciliation": source_reconciliation,
        "source_tree": source_reconciliation["source_tree"],
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }


def _pytest_outcome(log_text: str) -> dict[str, int] | None:
    lines = [
        line.strip()
        for line in log_text.splitlines()
        if PYTEST_SUMMARY_PATTERN.search(line)
    ]
    if not lines:
        return None
    terminal = lines[-1]
    outcomes: dict[str, int] = {}
    for match in PYTEST_SUMMARY_PATTERN.finditer(terminal):
        key = match.group("kind").lower()
        key = {
            "error": "errors",
            "warning": "warnings",
        }.get(key, key)
        outcomes[key] = int(match.group("count"))
    return dict(sorted(outcomes.items()))


def _warning_inventory(log_text: str) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    category_counts: dict[str, int] = {}
    for line_number, line in enumerate(log_text.splitlines(), start=1):
        normalized = line.strip().lower()
        category: str | None = None
        if any(pattern.search(line) for pattern in UNRESOLVED_LOG_PATTERNS):
            category = "unresolved_reference_or_citation"
        elif "overfull \\hbox" in normalized or "overfull \\vbox" in normalized:
            category = "overfull_box"
        elif "underfull \\hbox" in normalized or "underfull \\vbox" in normalized:
            category = "underfull_box"
        elif "warning:" in normalized or normalized.startswith("warning"):
            category = "other_explicit_warning"
        if category is None:
            continue
        category_counts[category] = category_counts.get(category, 0) + 1
        records.append(
            {
                "line": line_number,
                "category": category,
                "line_sha256": _sha256_bytes(line.strip().encode("utf-8")),
            }
        )
    return {
        "total": len(records),
        "category_counts": dict(sorted(category_counts.items())),
        "records": records,
        "blocking_categories": (
            ["unresolved_reference_or_citation"]
            if "unresolved_reference_or_citation" in category_counts
            else []
        ),
    }


def _pytest_skip_inventory(log_text: str) -> dict[str, Any]:
    reasons: list[dict[str, Any]] = []
    for line in log_text.splitlines():
        match = PYTEST_SKIP_REASON_PATTERN.match(line.strip())
        if match is None:
            continue
        reasons.append(
            {
                "count": int(match.group("count")),
                "location": match.group("location"),
                "reason": match.group("reason"),
            }
        )
    return {
        "total": sum(record["count"] for record in reasons),
        "reasons": reasons,
        "inventory_sha256": _records_sha256(reasons),
    }


def _is_pytest_argv(argv: object) -> bool:
    return isinstance(argv, list | tuple) and any(
        str(argument) == "pytest" for argument in argv
    )


def _reporting_token(
    name: str,
    exit_code: int,
    pytest_outcome: dict[str, int] | None,
) -> str:
    if pytest_outcome is None:
        return f"{name}: PASS (exit {exit_code})"
    summary = ", ".join(
        f"{count} {kind}" for kind, count in sorted(pytest_outcome.items())
    )
    return f"{name}: PASS (exit {exit_code}; {summary})"


def _records_sha256(records: object) -> str:
    return _sha256_bytes(
        json.dumps(
            records,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )


def _validate_test_evidence(
    *,
    evidence_path: Path,
    policy: dict[str, Any],
    documents: dict[str, dict[str, Path]],
    project_root: Path,
) -> dict[str, Any]:
    evidence = _read_json(evidence_path, "v13 submission test evidence")
    commands = evidence.get("commands")
    source_files = evidence.get("source_input_files")
    repository_snapshot = _repository_snapshot(project_root)
    expected_source_tree = _source_tree_snapshot(
        project_root,
        documents["clean_manuscript"]["tex"].parent,
        documents["reviewer_response"]["tex"].parent,
    )
    expected_source_tree_sha256 = _sha256_bytes(
        json.dumps(
            expected_source_tree,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    if (
        evidence.get("schema_version") != TEST_EVIDENCE_SCHEMA
        or evidence.get("profile") != "required_v13_submission_checks"
        or evidence.get("status") != "PASS"
        or evidence.get("collection_complete") is not True
        or evidence.get("all_commands_succeeded") is not True
        or not isinstance(commands, list)
        or evidence.get("command_count") != len(commands)
        or evidence.get("exact_required_profile") is not True
        or evidence.get("source_inputs_unchanged") is not True
        or source_files != expected_source_tree
        or evidence.get("source_input_tree_sha256") != expected_source_tree_sha256
        or evidence.get("repository_snapshot") != repository_snapshot
        or evidence.get("repository_state_unchanged") is not True
        or evidence.get("repository_snapshot_sha256")
        != _records_sha256(repository_snapshot)
        or evidence.get("command_chain_sha256") != _records_sha256(commands)
    ):
        raise ValueError("v13 submission test evidence identity/status is invalid")
    names = [record.get("name") for record in commands if isinstance(record, dict)]
    required_names = policy["required_test_command_names"]
    if (
        len(names) != len(commands)
        or len(set(names)) != len(names)
        or names != required_names
    ):
        raise ValueError("test evidence command inventory differs from policy")
    expected_core = {
        command.name: list(command.argv)
        for command in required_v13_commands(
            project_root=project_root,
            manuscript_dir=documents["clean_manuscript"]["tex"].parent,
            response_dir=documents["reviewer_response"]["tex"].parent,
        )
    }
    command_records: dict[str, Any] = {}
    errors: list[str] = []
    for record in commands:
        name = str(record["name"])
        started_at = record.get("started_at_unix_ns")
        completed_at = record.get("completed_at_unix_ns")
        if (
            record.get("status") != "PASS"
            or record.get("semantic_status") != "PASS"
            or record.get("exit_code") != 0
            or record.get("execution_error") is not None
            or not isinstance(started_at, int)
            or not isinstance(completed_at, int)
            or started_at <= 0
            or completed_at < started_at
        ):
            errors.append(f"command did not pass semantically: {name}")
            continue
        if name in expected_core and record.get("argv") != expected_core[name]:
            errors.append(f"canonical command argv mismatch: {name}")
            continue
        log_path = _project_path(
            project_root,
            _safe_relative(record.get("log_project_relative"), "command log"),
            "command log",
        )
        if _sha256(log_path) != record.get(
            "log_sha256"
        ) or log_path.stat().st_size != record.get("log_size_bytes"):
            errors.append(f"command log hash/size mismatch: {name}")
            continue
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        warnings = _warning_inventory(log_text)
        unresolved = [
            pattern.pattern
            for pattern in UNRESOLVED_LOG_PATTERNS
            if pattern.search(log_text)
        ]
        if name.startswith("compile_") and unresolved:
            errors.append(f"compile log contains unresolved-reference warnings: {name}")
        argv = record.get("argv")
        is_pytest = _is_pytest_argv(argv)
        outcome = _pytest_outcome(log_text) if is_pytest else None
        skip_inventory = _pytest_skip_inventory(log_text) if is_pytest else None
        if (
            record.get("pytest_outcome") != outcome
            or record.get("pytest_skip_inventory") != skip_inventory
            or record.get("warning_inventory") != warnings
        ):
            errors.append(
                f"sealed command fields differ from recomputed log evidence: {name}"
            )
        if is_pytest and (
            outcome is None
            or outcome.get("passed", 0) <= 0
            or outcome.get("failed", 0) > 0
            or outcome.get("errors", 0) > 0
            or (
                outcome.get("skipped", 0) > 0
                and (
                    skip_inventory is None
                    or skip_inventory["total"] != outcome["skipped"]
                )
            )
        ):
            errors.append(f"pytest terminal outcome is absent or failing: {name}")
        token = _reporting_token(name, 0, outcome)
        validation_record = {
            "argv": record.get("argv"),
            "log_project_relative": _relative(log_path, project_root),
            "log_sha256": _sha256(log_path),
            "log_size_bytes": log_path.stat().st_size,
            "pytest_outcome": outcome,
            "pytest_skip_inventory": skip_inventory,
            "reporting_token": token,
            "warning_inventory": warnings,
            "unresolved_log_patterns": unresolved,
        }
        if name in COMPILE_COMMAND_DOCUMENT:
            document_id = COMPILE_COMMAND_DOCUMENT[name]
            document = documents[document_id]
            argv = record.get("argv")
            outputs = record.get("produced_outputs")
            expected_source = _relative(document["tex"], project_root)
            if (
                not isinstance(argv, list)
                or expected_source not in argv
                or not isinstance(outputs, list)
                or len(outputs) != 2
                or any(not isinstance(output, dict) for output in outputs)
            ):
                errors.append(f"compile evidence shape is invalid: {name}")
                continue
            output_by_kind = {str(output.get("kind")): output for output in outputs}
            if set(output_by_kind) != {"compiled_pdf", "tectonic_tex_log"}:
                errors.append(f"compile output inventory is invalid: {name}")
                continue
            output = output_by_kind["compiled_pdf"]
            tex_log_output = output_by_kind["tectonic_tex_log"]
            pdf = document["pdf"]
            tex_log = document["tex"].with_suffix(".log")
            if (
                output.get("project_relative") != _relative(pdf, project_root)
                or Path(str(argv[0])).name != "tectonic"
                or "--keep-logs" not in argv
                or "--outdir" not in argv
                or expected_source != argv[-1]
                or output.get("sha256") != _sha256(pdf)
                or output.get("size_bytes") != pdf.stat().st_size
                or output.get("page_count") != len(PdfReader(pdf, strict=True).pages)
                or output.get("created_after_clean_start") is not True
                or tex_log_output.get("project_relative")
                != _relative(tex_log, project_root)
                or not tex_log.is_file()
                or tex_log_output.get("sha256") != _sha256(tex_log)
                or tex_log_output.get("size_bytes") != tex_log.stat().st_size
                or tex_log_output.get("created_after_clean_start") is not True
            ):
                errors.append(f"compile output does not match final PDF: {name}")
                continue
            tex_log_text = tex_log.read_text(encoding="utf-8", errors="replace")
            tex_log_unresolved = [
                pattern.pattern
                for pattern in UNRESOLVED_LOG_PATTERNS
                if pattern.search(tex_log_text)
            ]
            if tex_log_unresolved:
                errors.append(
                    f"actual Tectonic log contains unresolved-reference warnings: {name}"
                )
            validation_record["tectonic_log_project_relative"] = _relative(
                tex_log,
                project_root,
            )
            validation_record["tectonic_log_sha256"] = _sha256(tex_log)
            validation_record["tectonic_log_warning_inventory"] = (
                _warning_inventory(tex_log_text)
            )
        command_records[name] = {
            "source_record": json.loads(
                json.dumps(record, ensure_ascii=False, allow_nan=False)
            ),
            "validation": validation_record,
        }

    evidence_sha256 = _sha256(evidence_path)
    evidence_token = f"Test evidence SHA-256: {evidence_sha256}"
    reporting_errors: list[str] = []
    reporting_records: dict[str, Any] = {}
    expected_tokens = [
        command_records[name]["validation"]["reporting_token"]
        for name in required_names
        if name in command_records
    ]
    for relative in policy["test_reporting_files"]:
        path = _project_path(project_root, relative, "test reporting file")
        text = path.read_text(encoding="utf-8")
        missing = [
            token for token in [evidence_token, *expected_tokens] if token not in text
        ]
        if missing:
            reporting_errors.append(
                f"{relative} omits exact evidence tokens: {missing}"
            )
        reporting_records[relative] = {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
            "missing_tokens": missing,
        }
    errors.extend(reporting_errors)
    return {
        "evidence_project_relative": _relative(evidence_path, project_root),
        "evidence_sha256": evidence_sha256,
        "commands": command_records,
        "command_chain_sha256": evidence["command_chain_sha256"],
        "repository_snapshot": repository_snapshot,
        "reporting_files": reporting_records,
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }


def _validated_pdf_page_count(path: Path) -> int:
    reader = PdfReader(path, strict=True)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not accepted")
    count = len(reader.pages)
    if count <= 0:
        raise ValueError("PDF has no pages")
    for page_number, page in enumerate(reader.pages, start=1):
        if float(page.mediabox.width) <= 0 or float(page.mediabox.height) <= 0:
            raise ValueError(f"PDF page {page_number} has an invalid media box")
    return count


def _pdfinfo_page_count(executable: str, path: Path) -> int:
    completed = subprocess.run(
        [executable, str(path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "LANG": "C", "LC_ALL": "C"},
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"pdfinfo failed for {path}: "
            f"{(completed.stderr or completed.stdout).strip()[:500]}"
        )
    match = re.search(r"^Pages:\s*(\d+)\s*$", completed.stdout, re.MULTILINE)
    if match is None or int(match.group(1)) <= 0:
        raise RuntimeError(f"pdfinfo did not report a positive page count: {path}")
    return int(match.group(1))


def _png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) != 24 or not header.startswith(PNG_SIGNATURE):
        raise ValueError(f"Rendered page is not a valid PNG: {path}")
    width, height = struct.unpack(">II", header[16:24])
    if width <= 0 or height <= 0:
        raise ValueError(f"Rendered page dimensions are invalid: {path}")
    return width, height


def _render_page(
    executable: str,
    source: Path,
    destination: Path,
    *,
    page_number: int,
    dpi: int,
) -> tuple[int, int]:
    prefix = destination.with_name(f".{destination.stem}.rendering")
    temporary = Path(f"{prefix}.png")
    temporary.unlink(missing_ok=True)
    completed = subprocess.run(
        [
            executable,
            "-f",
            str(page_number),
            "-l",
            str(page_number),
            "-r",
            str(dpi),
            "-png",
            "-singlefile",
            str(source),
            str(prefix),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        env={**os.environ, "LANG": "C", "LC_ALL": "C"},
    )
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"pdftoppm failed for {source} page {page_number}: "
            f"{completed.stderr.decode('utf-8', errors='replace').strip()[:500]}"
        )
    if not temporary.is_file() or temporary.stat().st_size <= 0:
        raise RuntimeError(f"pdftoppm created no page for {source} page {page_number}")
    dimensions = _png_dimensions(temporary)
    os.replace(temporary, destination)
    return dimensions


def _inspection_record(
    source_project_relative: str,
    page_number: int,
    render_sha256: str,
) -> dict[str, Any]:
    return {
        "source_project_relative": source_project_relative,
        "page_number": page_number,
        "render_sha256": render_sha256,
    }


def _validate_visual_attestation(
    path: Path | None,
    expected: list[dict[str, Any]],
    project_root: Path,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "provided": path is not None,
        "project_relative": None,
        "sha256": None,
        "size_bytes": None,
        "expected_page_count": len(expected),
        "declared_page_count": 0,
        "missing_records": expected,
        "unexpected_records": [],
        "duplicate_records": [],
        "errors": [],
        "status": "FAIL",
    }
    if path is None:
        record["errors"] = [
            "No visual inspection attestation was provided; rendering alone is not inspection"
        ]
        return record
    try:
        path = _project_path(project_root, path, "visual inspection attestation")
        payload = _read_json(path, "visual inspection attestation")
    except (FileNotFoundError, ValueError) as error:
        record["errors"] = [str(error)]
        return record
    record.update(
        {
            "project_relative": _relative(path, project_root),
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
    )
    entries = payload.get("inspected_pages")
    if (
        set(payload)
        != {
            "schema_version",
            "inspection_completed",
            "inspector",
            "inspector_type",
            "inspection_method",
            "manual_review_declaration",
            "inspection_started_at_utc",
            "inspection_completed_at_utc",
            "defects_found",
            "inspected_pages",
        }
        or payload.get("schema_version") != VISUAL_ATTESTATION_SCHEMA
        or payload.get("inspection_completed") is not True
        or not isinstance(payload.get("inspector"), str)
        or len(payload["inspector"].strip()) < 3
        or payload.get("inspector_type") != "human"
        or payload.get("inspection_method")
        != "manual_page_by_page_render_review_at_100_percent"
        or payload.get("manual_review_declaration")
        != (
            "I manually inspected every listed rendered page at 100% zoom and "
            "recorded the page-specific observations below."
        )
        or re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
            str(payload.get("inspection_started_at_utc", "")),
        )
        is None
        or re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
            str(payload.get("inspection_completed_at_utc", "")),
        )
        is None
        or payload.get("inspection_started_at_utc")
        >= payload.get("inspection_completed_at_utc")
        or payload.get("defects_found") != []
        or not isinstance(entries, list)
    ):
        record["errors"] = ["Visual inspection attestation schema is invalid"]
        return record
    record["declared_page_count"] = len(entries)
    page_errors: list[str] = []
    identities: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {
            "source_project_relative",
            "page_number",
            "render_sha256",
            "reviewed_at_utc",
            "visual_status",
            "checklist",
            "observations",
        }:
            page_errors.append(f"page record {index + 1} has an invalid schema")
            continue
        checklist = entry.get("checklist")
        if (
            entry.get("visual_status") != "PASS"
            or not isinstance(checklist, dict)
            or set(checklist) != VISUAL_CHECKLIST_KEYS
            or any(value is not True for value in checklist.values())
            or re.fullmatch(
                r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                str(entry.get("reviewed_at_utc", "")),
            )
            is None
            or not isinstance(entry.get("observations"), str)
            or len(entry["observations"].strip()) < 20
        ):
            page_errors.append(
                f"page record {index + 1} lacks a substantive manual PASS checklist"
            )
        identities.append(
            _inspection_record(
                str(entry.get("source_project_relative", "")),
                (
                    entry.get("page_number")
                    if isinstance(entry.get("page_number"), int)
                    else 0
                ),
                str(entry.get("render_sha256", "")),
            )
        )
    canonical_entries = [
        json.dumps(entry, sort_keys=True, separators=(",", ":")) for entry in identities
    ]
    expected_entries = [
        json.dumps(entry, sort_keys=True, separators=(",", ":")) for entry in expected
    ]
    declared_set = set(canonical_entries)
    expected_set = set(expected_entries)
    duplicates = sorted(
        value for value in declared_set if canonical_entries.count(value) > 1
    )
    missing = [json.loads(value) for value in sorted(expected_set - declared_set)]
    unexpected = [json.loads(value) for value in sorted(declared_set - expected_set)]
    record["missing_records"] = missing
    record["unexpected_records"] = unexpected
    record["duplicate_records"] = [json.loads(value) for value in duplicates]
    if (
        page_errors
        or len(canonical_entries) != len(entries)
        or identities != expected
        or duplicates
        or missing
        or unexpected
        or not expected
    ):
        record["errors"] = [
            "Attestation must contain the ordered rendered-page inventory and a "
            f"substantive human checklist for every page: {page_errors}"
        ]
        return record
    record["status"] = "PASS"
    return record


def _tool_version(argv: list[str]) -> str:
    try:
        completed = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            text=True,
        )
    except OSError:
        return "UNAVAILABLE"
    lines = (completed.stdout or completed.stderr).strip().splitlines()
    return lines[0] if completed.returncode == 0 and lines else "UNAVAILABLE"


def _render_pdfs(
    *,
    documents: dict[str, dict[str, Path]],
    output_dir: Path,
    project_root: Path,
    visual_attestation: Path | None,
    dpi: int,
    pdfinfo_executable: str | None,
    pdftoppm_executable: str | None,
) -> dict[str, Any]:
    pdfinfo = pdfinfo_executable or shutil.which("pdfinfo")
    pdftoppm = pdftoppm_executable or shutil.which("pdftoppm")
    if pdfinfo is None or pdftoppm is None:
        raise RuntimeError("pdfinfo and pdftoppm are required for v13 PDF QA")
    records: dict[str, Any] = {}
    expected_attestation: list[dict[str, Any]] = []
    for document_id, paths in documents.items():
        pdf = paths["pdf"]
        pypdf_count = _validated_pdf_page_count(pdf)
        pdfinfo_count = _pdfinfo_page_count(pdfinfo, pdf)
        errors: list[str] = []
        if pypdf_count != pdfinfo_count:
            errors.append(
                f"pypdf/pdfinfo page-count mismatch: {pypdf_count} != {pdfinfo_count}"
            )
        render_dir = output_dir / "renders" / document_id
        render_dir.mkdir(parents=True, exist_ok=True)
        pages: list[dict[str, Any]] = []
        for page_number in range(1, pypdf_count + 1):
            destination = render_dir / f"page-{page_number:04d}.png"
            width, height = _render_page(
                pdftoppm,
                pdf,
                destination,
                page_number=page_number,
                dpi=dpi,
            )
            digest = _sha256(destination)
            expected_attestation.append(
                _inspection_record(
                    _relative(pdf, project_root),
                    page_number,
                    digest,
                )
            )
            pages.append(
                {
                    "page_number": page_number,
                    "render_project_relative": _relative(destination, project_root),
                    "render_sha256": digest,
                    "render_size_bytes": destination.stat().st_size,
                    "width_pixels": width,
                    "height_pixels": height,
                }
            )
        expected_names = {
            f"page-{number:04d}.png" for number in range(1, pypdf_count + 1)
        }
        observed_names = {path.name for path in render_dir.glob("page-*.png")}
        stale = sorted(observed_names - expected_names)
        if stale:
            errors.append(f"stale rendered pages are present: {stale}")
        records[document_id] = {
            "source_project_relative": _relative(pdf, project_root),
            "sha256": _sha256(pdf),
            "size_bytes": pdf.stat().st_size,
            "pypdf_page_count": pypdf_count,
            "pdfinfo_page_count": pdfinfo_count,
            "rendered_pages": pages,
            "errors": errors,
            "status": "PASS" if not errors and len(pages) == pypdf_count else "FAIL",
        }
    attestation = _validate_visual_attestation(
        visual_attestation,
        expected_attestation,
        project_root,
    )
    return {
        "dpi": dpi,
        "documents": records,
        "every_page_rendered": all(
            record["status"] == "PASS" for record in records.values()
        ),
        "visual_inspection_attestation": attestation,
        "inspection_claim_basis": (
            "external exact page-hash attestation; the validator does not inspect pixels"
        ),
        "toolchain": {
            "pypdf": importlib.metadata.version("pypdf"),
            "pdfinfo": _tool_version([pdfinfo, "-v"]),
            "pdftoppm": _tool_version([pdftoppm, "-v"]),
        },
        "status": (
            "PASS"
            if all(record["status"] == "PASS" for record in records.values())
            and attestation["status"] == "PASS"
            else "FAIL"
        ),
    }


def _document_paths(
    *,
    project_root: Path,
    manuscript_dir: Path,
    response_dir: Path,
) -> dict[str, dict[str, Path]]:
    documents: dict[str, dict[str, Path]] = {}
    for document_id, (tex_name, pdf_name) in CANONICAL_DOCUMENT_NAMES.items():
        directory = (
            response_dir if document_id == "reviewer_response" else manuscript_dir
        )
        documents[document_id] = {
            "tex": _project_path(
                project_root,
                directory / tex_name,
                f"{document_id} TeX",
            ),
            "pdf": _project_path(
                project_root,
                directory / pdf_name,
                f"{document_id} PDF",
            ),
        }
    return documents


def _validate_published_release(
    *,
    project_root: Path,
    release_spec: Path,
) -> dict[str, Any]:
    package = _load_script_module(
        ROOT / "scripts" / "build_v13_submission_package.py",
        "_v13_published_release_verifier",
    )
    raw = _read_json(release_spec, "v13 published release specification")
    if (
        set(raw) != {"schema_version", "repository", "release"}
        or raw.get("schema_version") != "v13-published-release-spec-v1"
    ):
        raise ValueError("v13 published release specification schema is invalid")
    if not isinstance(raw["repository"], dict) or not isinstance(raw["release"], dict):
        raise ValueError("v13 published release repository/release records are invalid")
    repository = package._verify_repository_identity(raw["repository"])
    release = package._validate_release(raw["release"], repository=repository)
    if (
        release.get("published") is not True
        or release.get("verified") is not True
        or release.get("archive_validation_status") != "PASS"
        or release.get("receipt_validation_status") != "PASS"
        or release.get("github_release_verification_status") != "PASS"
    ):
        raise ValueError("Published release did not pass every local and remote gate")
    return {
        "status": "PASS",
        "release_spec_project_relative": _relative(release_spec, project_root),
        "release_spec_sha256": _sha256(release_spec),
        "repository_identity": {
            key: repository[key]
            for key in (
                "branch",
                "remote",
                "remote_url",
                "code_commit",
                "public_commit",
                "protocol_commit",
                "execution_commit",
                "public_git_tree",
                "execution_git_tree",
                "manuscript_response_git_exclusion",
                "remote_branch_reachability",
            )
        },
        **release,
    }


def _bind_asset_sources_to_published_release(
    *,
    asset_manifest: Path,
    asset_reconciliation: dict[str, Any],
    release_result: dict[str, Any],
) -> None:
    manifest = _read_json(asset_manifest, "v13 manuscript asset manifest")
    source_artifacts = manifest.get("source_artifacts")
    errors: list[str] = []
    if not isinstance(source_artifacts, dict):
        errors.append("asset source-manifest descriptors are missing")
    else:
        expected = {
            "historical_aggregate_manifest": release_result.get(
                "historical_aggregate_manifest_private_source_sha256"
            ),
            "confirmatory_manifest": release_result.get(
                "confirmatory_manifest_private_source_sha256"
            ),
        }
        for key, digest in expected.items():
            descriptor = source_artifacts.get(key)
            if (
                not _valid_sha256(digest)
                or not isinstance(descriptor, dict)
                or descriptor.get("sha256") != digest
            ):
                errors.append(
                    f"asset source manifest is not byte-bound to published release: "
                    f"{key}"
                )
    for field in (
        "historical_aggregate_run_id",
        "primary_diagnostic_run_ids",
        "confirmatory_run_ids",
    ):
        if manifest.get(field) != release_result.get(field):
            errors.append(f"asset/release run identity is inconsistent: {field}")
    source_execution = asset_reconciliation.get(
        "experiment_source_reconciliation",
        {},
    ).get("source_execution_identity")
    repository_identity = release_result.get("repository_identity")
    if (
        not isinstance(source_execution, dict)
        or not isinstance(repository_identity, dict)
        or source_execution.get("historical_execution_commit")
        != repository_identity.get("execution_commit")
        or source_execution.get("confirmatory_execution_commit")
        != repository_identity.get("execution_commit")
    ):
        errors.append(
            "asset source execution commits do not match the published "
            "execution/release commits"
        )
    binding = {
        "historical_aggregate_manifest_sha256": release_result.get(
            "historical_aggregate_manifest_sha256"
        ),
        "confirmatory_manifest_sha256": release_result.get(
            "confirmatory_manifest_sha256"
        ),
        "historical_aggregate_manifest_private_source_sha256": release_result.get(
            "historical_aggregate_manifest_private_source_sha256"
        ),
        "confirmatory_manifest_private_source_sha256": release_result.get(
            "confirmatory_manifest_private_source_sha256"
        ),
        "historical_aggregate_run_id": release_result.get(
            "historical_aggregate_run_id"
        ),
        "primary_diagnostic_run_ids": release_result.get("primary_diagnostic_run_ids"),
        "confirmatory_run_ids": release_result.get("confirmatory_run_ids"),
        "source_execution_identity": source_execution,
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }
    asset_reconciliation["published_release_binding"] = binding
    if errors:
        asset_reconciliation.setdefault("errors", []).extend(errors)
        asset_reconciliation["status"] = "FAIL"


def validate_v13_submission(
    *,
    project_root: str | Path,
    manuscript_dir: str | Path,
    response_dir: str | Path,
    asset_root: str | Path,
    asset_manifest: str | Path,
    test_evidence: str | Path,
    provenance_policy: str | Path,
    release_spec: str | Path,
    output_dir: str | Path,
    visual_attestation: str | Path | None = None,
    dpi: int = 150,
    pdfinfo_executable: str | None = None,
    pdftoppm_executable: str | None = None,
) -> dict[str, Any]:
    """Validate the explicit v13 submission inputs and write a fail-closed report."""

    if dpi <= 0:
        raise ValueError("dpi must be positive")
    project = Path(project_root).resolve()
    manuscript = _project_path(project, manuscript_dir, "v13 manuscript directory")
    response = _project_path(project, response_dir, "v13 response directory")
    assets = _project_path(project, asset_root, "v13 asset root")
    manifest_path = _project_path(project, asset_manifest, "v13 asset manifest")
    evidence_path = _project_path(project, test_evidence, "v13 test evidence")
    policy_path = _project_path(project, provenance_policy, "v13 provenance policy")
    release_spec_path = _project_path(
        project,
        release_spec,
        "v13 published release specification",
    )
    destination = _project_path(
        project,
        output_dir,
        "v13 QA output directory",
        must_exist=False,
    )
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "v13_submission_prepackage_qa.json"
    _atomic_write_json(
        report_path,
        {
            "schema_version": QA_SCHEMA,
            "stage": "PREPACKAGE",
            "decision": "PREPACKAGE_FAIL",
            "collection_complete": False,
            "status": "FAIL",
        },
    )
    documents = _document_paths(
        project_root=project,
        manuscript_dir=manuscript,
        response_dir=response,
    )
    policy = _load_policy(policy_path, project)
    source_entries = {
        document_id: record["tex"] for document_id, record in documents.items()
    }
    latex = _validate_latex_sources(source_entries, project)
    latex_closure = {
        path
        for entry in source_entries.values()
        for path in _latex_closure(entry, project)
    }
    scan_paths = {
        _project_path(project, relative, "configured scan file")
        for relative in policy["scan_files"]
    }
    placeholders = _scan_placeholders(latex_closure | scan_paths, project)
    asset_reconciliation = _validate_asset_manifest(
        manifest_path=manifest_path,
        asset_root=assets,
        clean_source=documents["clean_manuscript"]["tex"],
        marked_source=documents["marked_manuscript"]["tex"],
        project_root=project,
    )
    test_result = _validate_test_evidence(
        evidence_path=evidence_path,
        policy=policy,
        documents=documents,
        project_root=project,
    )
    release_result = _validate_published_release(
        project_root=project,
        release_spec=release_spec_path,
    )
    _bind_asset_sources_to_published_release(
        asset_manifest=manifest_path,
        asset_reconciliation=asset_reconciliation,
        release_result=release_result,
    )
    derived_allowlists = _derived_provenance_allowlists(
        project_root=project,
        repository_snapshot=test_result["repository_snapshot"],
        asset_manifest_path=manifest_path,
        test_evidence_path=evidence_path,
        release_spec_path=release_spec_path,
        asset_reconciliation=asset_reconciliation,
        test_result=test_result,
        release_result=release_result,
    )
    derived_provenance = _bind_policy_to_derived_provenance(
        policy,
        derived_allowlists,
    )
    provenance = _scan_provenance(policy, project)
    provenance["derived_allowlists"] = derived_provenance
    render_result = _render_pdfs(
        documents=documents,
        output_dir=destination,
        project_root=project,
        visual_attestation=(
            None
            if visual_attestation is None
            else _project_path(
                project,
                visual_attestation,
                "visual inspection attestation",
            )
        ),
        dpi=dpi,
        pdfinfo_executable=pdfinfo_executable,
        pdftoppm_executable=pdftoppm_executable,
    )
    definition_of_done = _derive_definition_of_done(
        repository_snapshot=test_result["repository_snapshot"],
        manifest_path=manifest_path,
        evidence_path=evidence_path,
        policy_path=policy_path,
        release_spec_path=release_spec_path,
        latex=latex,
        placeholders=placeholders,
        provenance=provenance,
        asset_reconciliation=asset_reconciliation,
        test_result=test_result,
        release_result=release_result,
        render_result=render_result,
    )
    semantic_prepackage_ready = all(
        record["status"] == "PASS"
        or (
            int(item_id) in {42, 43, 44, 45, 51}
            and record["status"] == "DEFERRED"
        )
        for item_id, record in definition_of_done.items()
    )
    gates = {
        "repository_bound_test_evidence": test_result["status"] == "PASS",
        "latex_citation_reference_closure": all(
            record["status"] == "PASS" for record in latex.values()
        ),
        "placeholder_scan": not placeholders,
        "provenance_stale_value_scan": provenance["status"] == "PASS",
        "asset_numeric_and_figure_reconciliation": (
            asset_reconciliation["status"] == "PASS"
        ),
        "published_release_verification": release_result["status"] == "PASS",
        "pdf_render_and_manual_visual_attestation": render_result["status"] == "PASS",
    }
    status = (
        "PASS"
        if all(gates.values()) and semantic_prepackage_ready
        else "FAIL"
    )
    payload = {
        "schema_version": QA_SCHEMA,
        "stage": "PREPACKAGE",
        "decision": "PREPACKAGE_PASS" if status == "PASS" else "PREPACKAGE_FAIL",
        "collection_complete": True,
        "status": status,
        "project_root": str(project),
        "inputs": {
            "manuscript_dir": _relative(manuscript, project),
            "response_dir": _relative(response, project),
            "asset_root": _relative(assets, project),
            "asset_manifest": {
                "project_relative": _relative(manifest_path, project),
                "sha256": _sha256(manifest_path),
            },
            "test_evidence": {
                "project_relative": _relative(evidence_path, project),
                "sha256": _sha256(evidence_path),
            },
            "provenance_policy": {
                "project_relative": _relative(policy_path, project),
                "sha256": _sha256(policy_path),
            },
            "release_spec": {
                "project_relative": _relative(release_spec_path, project),
                "sha256": _sha256(release_spec_path),
            },
        },
        "gates": gates,
        "definition_of_done_schema": DEFINITION_OF_DONE_SCHEMA,
        "definition_of_done": definition_of_done,
        "definition_of_done_sha256": dod_records_sha256(
            definition_of_done
        ),
        "semantic_prepackage_ready": semantic_prepackage_ready,
        "latex": latex,
        "placeholder_findings": placeholders,
        "provenance": provenance,
        "asset_reconciliation": asset_reconciliation,
        "test_evidence": test_result,
        "release_verification": release_result,
        "pdf_qa": render_result,
    }
    _atomic_write_json(report_path, payload)
    return payload


def _package_dod_records_from_prepackage_map(
    records: object,
) -> list[dict[str, Any]]:
    validated = validate_definition_of_done_records(records)
    return [
        {
            "id": item_id,
            "definition": validated[str(item_id)]["definition"],
            "status": validated[str(item_id)]["status"],
            "evidence": validated[str(item_id)]["details"]["summary"],
            "artifact_sha256": dict(
                validated[str(item_id)]["details"]["artifact_sha256"]
            ),
            "evidence_sha256": validated[str(item_id)]["evidence_sha256"],
        }
        for item_id in range(1, 52)
    ]


def _validate_final_package_dod_records(
    records: object,
) -> list[dict[str, Any]]:
    if not isinstance(records, list) or len(records) != 51:
        raise ValueError(
            "Final package Definition-of-Done records must contain 51 items."
        )
    normalized: list[dict[str, Any]] = []
    for item_id, raw in enumerate(records, start=1):
        if not isinstance(raw, dict) or set(raw) != {
            "id",
            "definition",
            "status",
            "evidence",
            "artifact_sha256",
            "evidence_sha256",
        }:
            raise ValueError(
                f"Final package Definition-of-Done item {item_id} is malformed."
            )
        evidence = raw.get("evidence")
        artifact_sha256 = raw.get("artifact_sha256")
        if (
            raw.get("id") != item_id
            or raw.get("definition") != DEFINITION_OF_DONE[item_id - 1]
            or raw.get("status") != "PASS"
            or not isinstance(evidence, str)
            or not evidence.strip()
            or not isinstance(artifact_sha256, dict)
            or not artifact_sha256
            or any(
                not isinstance(label, str)
                or not label
                or not _valid_sha256(digest)
                for label, digest in artifact_sha256.items()
            )
        ):
            raise ValueError(
                f"Final package Definition-of-Done item {item_id} is invalid."
            )
        details = {
            "summary": evidence,
            "artifact_sha256": dict(artifact_sha256),
        }
        expected = definition_evidence_sha256(
            item_id,
            DEFINITION_OF_DONE[item_id - 1],
            "PASS",
            details,
        )
        if raw.get("evidence_sha256") != expected:
            raise ValueError(
                f"Final package Definition-of-Done item {item_id} hash is stale."
            )
        normalized.append(dict(raw))
    return normalized


def verify_v13_postpackage(
    *,
    project_root: str | Path,
    submission_dir: str | Path,
    build_receipt: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Verify the installed package and its external deterministic-build receipt."""

    project = Path(project_root).resolve()
    submission = _project_path(
        project,
        submission_dir,
        "v13 submission package directory",
    )
    receipt_path = _project_path(
        project,
        build_receipt,
        "v13 submission package build receipt",
    )
    expected_receipt_path = submission.with_name(
        f"{submission.name}_BUILD_RECEIPT.json"
    )
    if receipt_path != expected_receipt_path:
        raise ValueError(
            "Build receipt must be the canonical sibling of the submission package: "
            f"{expected_receipt_path}"
        )
    destination = _project_path(
        project,
        output_dir,
        "v13 post-package QA output directory",
        must_exist=False,
    )
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "v13_submission_postpackage_verification.json"
    _atomic_write_json(
        report_path,
        {
            "schema_version": POSTPACKAGE_SCHEMA,
            "stage": "POSTPACKAGE",
            "decision": "POSTPACKAGE_FAIL",
            "collection_complete": False,
            "status": "FAIL",
        },
    )
    package = _load_script_module(
        ROOT / "scripts" / "build_v13_submission_package.py",
        "_v13_postpackage_verifier",
    )
    verification = package.verify_submission_package(submission)
    if verification.get("status") != "PASS":
        raise ValueError("Real submission package verifier did not return PASS")
    receipt = _read_json(receipt_path, "v13 package deterministic-build receipt")
    required_receipt_keys = {
        "schema_version",
        "status",
        "package_name",
        "package_inventory",
        "package_file_count",
        "first_candidate_tree_sha256",
        "second_candidate_tree_sha256",
        "installed_tree_sha256",
        "full_package_byte_identical",
        "outer_checksums_sha256",
        "latex_archive_verification",
        "supplementary_archive_verification",
        "repository_identity",
        "release_identity",
        "evidence_chain",
        "readiness_decision",
    }
    if (
        set(receipt) != required_receipt_keys
        or receipt.get("schema_version")
        != "v13-submission-package-build-receipt-v2"
        or receipt.get("package_name") != submission.name
        or receipt.get("package_file_count") != 8
        or receipt.get("full_package_byte_identical") is not True
    ):
        raise ValueError(
            "Package deterministic-build receipt identity/status is invalid"
        )
    actual_payloads = package._directory_payloads(submission)
    actual_inventory = package._payload_inventory(actual_payloads)
    actual_tree = package._inventory_tree_sha256(actual_inventory)
    if (
        receipt.get("package_inventory") != actual_inventory
        or receipt.get("first_candidate_tree_sha256") != actual_tree
        or receipt.get("second_candidate_tree_sha256") != actual_tree
        or receipt.get("installed_tree_sha256") != actual_tree
        or receipt.get("outer_checksums_sha256")
        != actual_inventory[package.OUTER_CHECKSUMS]["sha256"]
    ):
        raise ValueError(
            "Installed package bytes differ from the deterministic double-build receipt"
        )
    for receipt_key, verification_key in (
        ("latex_archive_verification", "latex_archive"),
        ("supplementary_archive_verification", "supplementary_archive"),
    ):
        recorded = receipt.get(receipt_key)
        observed = verification.get(verification_key)
        if (
            not isinstance(recorded, dict)
            or recorded.get("status") != "PASS"
            or recorded.get("double_build_byte_identical") is not True
            or not isinstance(observed, dict)
            or any(recorded.get(key) != value for key, value in observed.items())
        ):
            raise ValueError(
                f"Package archive verification receipt is stale: {receipt_key}"
            )
    repository = _repository_snapshot(project)
    receipt_repository = receipt.get("repository_identity")
    evidence_chain = receipt.get("evidence_chain")
    evidence_chain_keys = {
        "package_spec",
        "prepackage_report",
        "test_evidence",
        "asset_manifest",
        "asset_source_tree",
        "release_spec",
        "authoritative_release",
        "derived_readiness",
    }
    if (
        not isinstance(evidence_chain, dict)
        or set(evidence_chain) != evidence_chain_keys
    ):
        raise ValueError("Package build receipt evidence chain is invalid")

    def evidence_file(key: str) -> Path:
        descriptor = evidence_chain.get(key)
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != {"project_relative", "sha256", "size_bytes"}
            or not _valid_sha256(descriptor.get("sha256"))
            or not isinstance(descriptor.get("size_bytes"), int)
            or descriptor["size_bytes"] <= 0
        ):
            raise ValueError(f"Receipt evidence descriptor is invalid: {key}")
        path = _safe_bound_project_path(
            project,
            descriptor.get("project_relative"),
            f"receipt evidence file {key}",
            directory=False,
        )
        if (
            _sha256(path) != descriptor["sha256"]
            or path.stat().st_size != descriptor["size_bytes"]
        ):
            raise ValueError(f"Receipt evidence file is stale: {key}")
        return path

    spec_path = evidence_file("package_spec")
    prepackage_path = evidence_file("prepackage_report")
    test_evidence_path = evidence_file("test_evidence")
    asset_manifest_path = evidence_file("asset_manifest")
    release_spec_path = evidence_file("release_spec")
    source_tree = evidence_chain.get("asset_source_tree")
    if (
        not isinstance(source_tree, dict)
        or set(source_tree) != {"sha256", "file_count", "files"}
        or not isinstance(source_tree.get("files"), dict)
        or not source_tree["files"]
        or source_tree.get("file_count") != len(source_tree["files"])
        or source_tree.get("sha256") != _records_sha256(source_tree["files"])
    ):
        raise ValueError("Receipt asset source-tree record is invalid")
    source_tree_paths: set[Path] = set()
    for relative, descriptor in source_tree["files"].items():
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != {"sha256", "size_bytes"}
            or not _valid_sha256(descriptor.get("sha256"))
            or not isinstance(descriptor.get("size_bytes"), int)
            or descriptor["size_bytes"] <= 0
        ):
            raise ValueError(f"Receipt source-tree descriptor is invalid: {relative}")
        path = _safe_bound_project_path(
            project,
            relative,
            f"receipt source-tree file {relative}",
            directory=False,
        )
        if (
            _sha256(path) != descriptor["sha256"]
            or path.stat().st_size != descriptor["size_bytes"]
        ):
            raise ValueError(f"Receipt source-tree file is stale: {relative}")
        source_tree_paths.add(path)
    if _source_tree_payload(source_tree_paths, project) != source_tree:
        raise ValueError("Receipt source-tree hash binding is inconsistent")
    authoritative_release = evidence_chain.get("authoritative_release")
    authoritative_keys = {
        "api_url",
        "response_sha256",
        "tag_target_commit",
        "tag_ref",
        "public_commit",
        "public_git_tree",
        "execution_commit",
        "execution_git_tree",
        "post_execution_change_audit_sha256",
        "zip_asset_sha256",
        "receipt_asset_sha256",
        "v13_inventory_sha256",
        "v12_api_url",
        "v12_response_sha256",
        "confirmatory_manifest_sha256",
        "historical_aggregate_manifest_sha256",
    }
    if (
        not isinstance(authoritative_release, dict)
        or set(authoritative_release) != authoritative_keys
        or not str(authoritative_release.get("api_url", "")).startswith(
            "https://api.github.com/"
        )
        or not str(authoritative_release.get("v12_api_url", "")).startswith(
            "https://api.github.com/"
        )
        or re.fullmatch(
            r"[0-9a-f]{40}",
            str(authoritative_release.get("tag_target_commit", "")),
        )
        is None
        or not str(authoritative_release.get("tag_ref", "")).startswith("refs/tags/")
        or any(
            not _valid_sha256(authoritative_release.get(key))
            for key in authoritative_keys
            - {
                "api_url",
                "v12_api_url",
                "tag_target_commit",
                "tag_ref",
                "public_commit",
                "public_git_tree",
                "execution_commit",
                "execution_git_tree",
            }
        )
        or any(
            re.fullmatch(
                r"[0-9a-f]{40}",
                str(authoritative_release.get(key, "")),
            )
            is None
            for key in (
                "public_commit",
                "public_git_tree",
                "execution_commit",
                "execution_git_tree",
            )
        )
    ):
        raise ValueError("Receipt authoritative-release binding is invalid")

    (
        package_spec,
        repository_identity,
        _pdfs,
        _latex_entries,
        _supplementary_entries,
        release_recheck,
        prepackage_readiness,
    ) = package._load_and_validate_spec(spec_path)
    readiness = package._finalize_package_definition_of_done(
        submission,
        readiness=prepackage_readiness,
        latex_verification=receipt["latex_archive_verification"],
        supplementary_verification=receipt[
            "supplementary_archive_verification"
        ],
    )
    rebuilt_evidence_chain = package._build_evidence_chain(
        spec_path,
        package_spec,
        repository_identity,
        release_recheck,
        readiness,
    )
    if rebuilt_evidence_chain != evidence_chain:
        raise ValueError(
            "Receipt evidence chain differs from authoritative source replay"
        )
    expected_repository = {
        key: repository_identity[key]
        for key in (
            "branch",
            "code_commit",
            "public_commit",
            "public_git_tree",
            "protocol_commit",
            "execution_commit",
            "execution_git_tree",
            "remote_url",
        )
    }
    expected_repository["post_execution_change_audit_sha256"] = (
        release_recheck["post_execution_change_audit_sha256"]
    )
    if (
        receipt_repository != expected_repository
        or receipt_repository.get("branch") != repository["branch"]
        or receipt_repository.get("code_commit") != repository["head_commit"]
    ):
        raise ValueError("Package build receipt repository identity is stale")
    release_identity = receipt.get("release_identity")
    expected_release_identity = {
        "tag": release_recheck["tag"],
        "url": release_recheck["url"],
        "zip_sha256": release_recheck["zip_sha256"],
        "receipt_sha256": release_recheck["receipt_sha256"],
        "github_release_verification_status": release_recheck[
            "github_release_verification_status"
        ],
    }
    if release_identity != expected_release_identity:
        raise ValueError("Package build receipt release identity is stale")
    decision, failures = package._readiness_decision(
        release=release_recheck,
        readiness=readiness,
    )
    derived = evidence_chain.get("derived_readiness")
    derived_record_keys = {
        "test_outcome_records",
        "leakage_audit_records",
        "definition_of_done_records",
    }
    derived_hash_keys = {
        "test_outcomes_sha256",
        "leakage_audits_sha256",
        "definition_of_done_sha256",
    }
    derived_boolean_keys = {
        "all_tests_passed",
        "all_leakage_audits_passed",
        "all_definition_of_done_passed",
    }
    if (
        decision != "GO"
        or failures
        or receipt.get("readiness_decision") != decision
        or not isinstance(derived, dict)
        or set(derived)
        != derived_record_keys | derived_hash_keys | derived_boolean_keys
        or any(
            derived[key] is not True
            for key in derived_boolean_keys
        )
        or any(
            not _valid_sha256(derived.get(key))
            for key in derived_hash_keys
        )
        or any(
            not isinstance(derived.get(key), list)
            or not derived[key]
            for key in derived_record_keys
        )
        or derived["test_outcomes_sha256"]
        != _records_sha256(derived["test_outcome_records"])
        or derived["leakage_audits_sha256"]
        != _records_sha256(derived["leakage_audit_records"])
        or derived["definition_of_done_sha256"]
        != _records_sha256(derived["definition_of_done_records"])
    ):
        raise ValueError("Package readiness was not independently derived as GO")

    prepackage = _read_json(prepackage_path, "canonical PREPACKAGE QA report")
    inputs = prepackage.get("inputs")
    pdf_qa = prepackage.get("pdf_qa")
    if (
        prepackage.get("schema_version") != QA_SCHEMA
        or prepackage.get("stage") != "PREPACKAGE"
        or prepackage.get("decision") != "PREPACKAGE_PASS"
        or prepackage.get("status") != "PASS"
        or prepackage.get("collection_complete") is not True
        or not isinstance(inputs, dict)
        or not isinstance(pdf_qa, dict)
    ):
        raise ValueError("Canonical PREPACKAGE report cannot be replayed")
    prepackage_dod = _package_dod_records_from_prepackage_map(
        prepackage.get("definition_of_done")
    )
    if (
        prepackage.get("definition_of_done_schema")
        != DEFINITION_OF_DONE_SCHEMA
        or prepackage.get("definition_of_done_sha256")
        != dod_records_sha256(prepackage["definition_of_done"])
        or any(
            record["status"]
            != (
                "DEFERRED"
                if record["id"] in {42, 43, 44, 45, 51}
                else "PASS"
            )
            for record in prepackage_dod
        )
        or prepackage_readiness.get("definition_of_done")
        != prepackage_dod
    ):
        raise ValueError(
            "Canonical PREPACKAGE semantic readiness cannot be replayed."
        )
    expected_input_bindings = {
        "test_evidence": (
            test_evidence_path,
            evidence_chain["test_evidence"],
        ),
        "asset_manifest": (
            asset_manifest_path,
            evidence_chain["asset_manifest"],
        ),
        "release_spec": (
            release_spec_path,
            evidence_chain["release_spec"],
        ),
    }
    for input_key, (path, descriptor) in expected_input_bindings.items():
        source_input = inputs.get(input_key)
        if (
            not isinstance(source_input, dict)
            or source_input.get("project_relative") != descriptor["project_relative"]
            or source_input.get("sha256") != descriptor["sha256"]
            or path != project / descriptor["project_relative"]
        ):
            raise ValueError(
                f"PREPACKAGE report/evidence-chain input mismatch: {input_key}"
            )
    visual = pdf_qa.get("visual_inspection_attestation")
    if (
        not isinstance(visual, dict)
        or not isinstance(visual.get("project_relative"), str)
        or not _valid_sha256(visual.get("sha256"))
        or not isinstance(pdf_qa.get("dpi"), int)
    ):
        raise ValueError("PREPACKAGE visual attestation cannot be replayed")
    visual_path = _safe_bound_project_path(
        project,
        visual["project_relative"],
        "PREPACKAGE visual attestation",
        directory=False,
    )
    if _sha256(visual_path) != visual[
        "sha256"
    ] or visual_path.stat().st_size != visual.get("size_bytes"):
        raise ValueError("PREPACKAGE visual attestation is stale")
    with tempfile.TemporaryDirectory(
        prefix="v13-postpackage-prepackage-replay-",
        dir=destination,
    ) as replay_dir:
        replay = validate_v13_submission(
            project_root=project,
            manuscript_dir=str(inputs.get("manuscript_dir", "")),
            response_dir=str(inputs.get("response_dir", "")),
            asset_root=str(inputs.get("asset_root", "")),
            asset_manifest=asset_manifest_path,
            test_evidence=test_evidence_path,
            provenance_policy=_safe_bound_project_path(
                project,
                inputs.get("provenance_policy", {}).get("project_relative"),
                "PREPACKAGE provenance policy",
                directory=False,
            ),
            release_spec=release_spec_path,
            output_dir=Path(replay_dir),
            visual_attestation=visual_path,
            dpi=pdf_qa["dpi"],
        )
    if (
        replay.get("status") != "PASS"
        or replay.get("decision") != "PREPACKAGE_PASS"
        or not isinstance(replay.get("gates"), dict)
        or any(value is not True for value in replay["gates"].values())
        or replay.get("inputs") != inputs
        or replay.get("asset_reconciliation", {}).get("source_tree") != source_tree
        or replay.get("definition_of_done")
        != prepackage.get("definition_of_done")
        or replay.get("definition_of_done_sha256")
        != prepackage.get("definition_of_done_sha256")
        or replay.get("test_evidence", {}).get("commands")
        != prepackage.get("test_evidence", {}).get("commands")
    ):
        raise ValueError(
            "Independent POSTPACKAGE replay did not reproduce PREPACKAGE PASS"
        )
    final_dod = _validate_final_package_dod_records(
        readiness.get("definition_of_done")
    )
    if (
        derived["definition_of_done_records"] != final_dod
        or derived["test_outcome_records"]
        != readiness.get("test_outcomes")
        or derived["leakage_audit_records"]
        != readiness.get("leakage_audits")
        or any(
            final_dod[item_id - 1] != prepackage_dod[item_id - 1]
            for item_id in range(1, 52)
            if item_id not in {42, 43, 44, 45, 51}
        )
        or any(
            final_dod[item_id - 1]["status"] != "PASS"
            for item_id in {42, 43, 44, 45, 51}
        )
    ):
        raise ValueError(
            "Final package readiness differs from independent semantic replay."
        )
    scientific_readiness = {
        key: readiness[key]
        for key in (
            "selected_confirmatory_seed",
            "confirmatory_run_id",
            "final_access",
            "final_model",
            "selected_hyperparameters",
            "principal_metrics",
            "historical_analysis",
        )
    }
    scientific_readiness_sha256 = _records_sha256(scientific_readiness)
    payload = {
        "schema_version": POSTPACKAGE_SCHEMA,
        "stage": "POSTPACKAGE",
        "decision": "POSTPACKAGE_PASS",
        "collection_complete": True,
        "status": "PASS",
        "project_root": str(project),
        "submission_dir": _relative(submission, project),
        "build_receipt": {
            "project_relative": _relative(receipt_path, project),
            "sha256": _sha256(receipt_path),
            "size_bytes": receipt_path.stat().st_size,
        },
        "repository_snapshot": repository,
        "exact_package_inventory": actual_inventory,
        "installed_tree_sha256": actual_tree,
        "package_verification": verification,
        "release_identity": release_identity,
        "evidence_chain": evidence_chain,
        "final_definition_of_done": final_dod,
        "final_definition_of_done_sha256": _records_sha256(final_dod),
        "scientific_readiness_replay": scientific_readiness,
        "scientific_readiness_sha256": scientific_readiness_sha256,
        "prepackage_revalidation": {
            "status": replay["status"],
            "decision": replay["decision"],
            "gates": replay["gates"],
            "source_tree_sha256": source_tree["sha256"],
            "test_commands_sha256": _records_sha256(
                replay["test_evidence"]["commands"]
            ),
            "definition_of_done_sha256": replay[
                "definition_of_done_sha256"
            ],
        },
    }
    _atomic_write_json(report_path, payload)
    return payload


def required_v13_commands(
    *,
    project_root: Path,
    manuscript_dir: Path,
    response_dir: Path,
) -> tuple[CommandSpec, ...]:
    """Return the fixed v13 test and LaTeX compile evidence profile."""

    regression_paths = tuple(
        sorted(
            path.relative_to(project_root).as_posix()
            for pattern in ("test_v12_*.py", "test_v13_*.py")
            for path in (project_root / "tests").glob(pattern)
        )
    )
    if not regression_paths:
        raise ValueError("No v12/v13 regression tests were discovered")
    clean_source = (
        (manuscript_dir / "manuscript.tex").relative_to(project_root).as_posix()
    )
    marked_source = (
        (manuscript_dir / "manuscript_marked.tex").relative_to(project_root).as_posix()
    )
    response_source = (
        (response_dir / "response_to_reviewers.tex")
        .relative_to(project_root)
        .as_posix()
    )
    return (
        CommandSpec("full_pytest_suite", ("python", "-m", "pytest", "-ra")),
        CommandSpec(
            "v12_v13_regression_suite",
            ("python", "-m", "pytest", "-q", "-rs", *regression_paths),
        ),
        CommandSpec(
            "repository_quality_checks",
            ("python", "tests/run_quality_checks.py"),
        ),
        CommandSpec(
            "ruff_static_checks",
            ("python", "-m", "ruff", "check", "."),
        ),
        CommandSpec(
            "cli_smoke_workflow",
            (
                "python",
                "-m",
                "pytest",
                "-q",
                "-rs",
                "tests/test_cli_commands.py::test_cli_smoke_all_commands",
            ),
        ),
        CommandSpec(
            "compile_clean_manuscript",
            (
                "tectonic",
                "--keep-logs",
                "--outdir",
                manuscript_dir.relative_to(project_root).as_posix(),
                clean_source,
            ),
        ),
        CommandSpec(
            "compile_marked_manuscript",
            (
                "tectonic",
                "--keep-logs",
                "--outdir",
                manuscript_dir.relative_to(project_root).as_posix(),
                marked_source,
            ),
        ),
        CommandSpec(
            "compile_reviewer_response",
            (
                "tectonic",
                "--keep-logs",
                "--outdir",
                response_dir.relative_to(project_root).as_posix(),
                response_source,
            ),
        ),
    )


def _source_tree_snapshot(
    project_root: Path,
    manuscript_dir: Path,
    response_dir: Path,
) -> dict[str, dict[str, Any]]:
    suffixes = {".tex", ".bib", ".bst", ".cls", ".sty", ".csv", ".json", ".png", ".pdf"}
    excluded = {
        manuscript_dir / "manuscript.pdf",
        manuscript_dir / "manuscript_marked.pdf",
        response_dir / "response_to_reviewers.pdf",
    }
    files = {
        path.resolve()
        for directory in (manuscript_dir, response_dir)
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in suffixes
        and path.resolve() not in excluded
        and not path.name.startswith(".")
    }
    return {
        _relative(path, project_root): {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(files)
    }


def collect_v13_test_evidence(
    *,
    project_root: str | Path,
    manuscript_dir: str | Path,
    response_dir: str | Path,
    output_dir: str | Path,
    commands: Sequence[CommandSpec] | None = None,
) -> dict[str, Any]:
    """Run and record the fixed v13 evidence profile.

    ``commands`` is injectable only for focused unit tests.  A PASS profile
    still requires the exact canonical command specifications.
    """

    project = Path(project_root).resolve()
    manuscript = _project_path(project, manuscript_dir, "v13 manuscript directory")
    response = _project_path(project, response_dir, "v13 response directory")
    repository_before = _repository_snapshot(project)
    destination = _project_path(
        project,
        output_dir,
        "v13 test evidence output directory",
        must_exist=False,
    )
    destination.mkdir(parents=True, exist_ok=True)
    evidence_path = destination / "v13_submission_test_evidence.json"
    expected_commands = required_v13_commands(
        project_root=project,
        manuscript_dir=manuscript,
        response_dir=response,
    )
    selected_commands = tuple(commands) if commands is not None else expected_commands
    if not selected_commands:
        raise ValueError("At least one command is required")
    _atomic_write_json(
        evidence_path,
        {
            "schema_version": TEST_EVIDENCE_SCHEMA,
            "profile": "required_v13_submission_checks",
            "collection_complete": False,
            "all_commands_succeeded": False,
            "status": "FAIL",
        },
    )
    source_before = _source_tree_snapshot(project, manuscript, response)
    environment = os.environ.copy()
    environment.update(
        {
            "LANG": "C",
            "LC_ALL": "C",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONPATH": "",
            "PYTHONUTF8": "1",
            "PYTEST_ADDOPTS": "",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_PLUGINS": "",
            "TZ": "UTC",
        }
    )
    records: list[dict[str, Any]] = []
    logs_dir = destination / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    for sequence, command in enumerate(selected_commands, start=1):
        log_path = logs_dir / f"{sequence:02d}_{command.name}.log"
        document_id = COMPILE_COMMAND_DOCUMENT.get(command.name)
        compile_pdf: Path | None = None
        compile_tex_log: Path | None = None
        if document_id is not None:
            directory = response if document_id == "reviewer_response" else manuscript
            tex_name, pdf_name = CANONICAL_DOCUMENT_NAMES[document_id]
            compile_pdf = directory / pdf_name
            compile_tex_log = directory / Path(tex_name).with_suffix(".log").name
            compile_pdf.unlink(missing_ok=True)
            compile_tex_log.unlink(missing_ok=True)
        execution_error: dict[str, str] | None = None
        exit_code: int | None = None
        started_at_unix_ns = time.time_ns()
        with log_path.open("wb") as log_handle:
            try:
                argv = list(command.argv)
                if argv[0] == "python":
                    argv[0] = sys.executable
                completed = subprocess.run(
                    argv,
                    cwd=project,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                exit_code = int(completed.returncode)
            except OSError as error:
                execution_error = {
                    "error_type": type(error).__name__,
                    "message": str(error),
                }
                log_handle.write(
                    f"execution_error={type(error).__name__}: {error}\n".encode(
                        "utf-8",
                        errors="replace",
                    )
                )
        completed_at_unix_ns = time.time_ns()
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        is_pytest = _is_pytest_argv(command.argv)
        pytest_outcome = _pytest_outcome(log_text) if is_pytest else None
        pytest_skip_inventory = _pytest_skip_inventory(log_text) if is_pytest else None
        passed = exit_code == 0 and execution_error is None
        if is_pytest:
            passed = (
                passed
                and pytest_outcome is not None
                and pytest_outcome.get("passed", 0) > 0
                and pytest_outcome.get("failed", 0) == 0
                and pytest_outcome.get("errors", 0) == 0
                and (
                    pytest_outcome.get("skipped", 0) == 0
                    or (
                        pytest_skip_inventory is not None
                        and pytest_skip_inventory["total"] == pytest_outcome["skipped"]
                    )
                )
            )
        if command.name == "repository_quality_checks":
            passed = passed and "quality checks passed" in log_text.lower()
        if command.name == "ruff_static_checks":
            passed = passed and "all checks passed" in log_text.lower()
        outputs: list[dict[str, Any]] = []
        if document_id is not None:
            assert compile_pdf is not None
            assert compile_tex_log is not None
            pdf_path = compile_pdf
            try:
                page_count = _validated_pdf_page_count(pdf_path)
            except (FileNotFoundError, OSError, PyPdfError, ValueError):
                page_count = 0
            passed = (
                passed
                and page_count > 0
                and not any(
                    pattern.search(log_text) for pattern in UNRESOLVED_LOG_PATTERNS
                )
                and compile_tex_log.is_file()
                and compile_tex_log.stat().st_size > 0
            )
            if pdf_path.is_file():
                outputs.append(
                    {
                        "project_relative": _relative(pdf_path, project),
                        "sha256": _sha256(pdf_path),
                        "size_bytes": pdf_path.stat().st_size,
                        "page_count": page_count,
                        "kind": "compiled_pdf",
                        "created_after_clean_start": (
                            pdf_path.stat().st_mtime_ns >= started_at_unix_ns
                        ),
                    }
                )
            if compile_tex_log.is_file():
                tex_log_text = compile_tex_log.read_text(
                    encoding="utf-8",
                    errors="replace",
                )
                passed = passed and not any(
                    pattern.search(tex_log_text) for pattern in UNRESOLVED_LOG_PATTERNS
                )
                outputs.append(
                    {
                        "project_relative": _relative(compile_tex_log, project),
                        "sha256": _sha256(compile_tex_log),
                        "size_bytes": compile_tex_log.stat().st_size,
                        "kind": "tectonic_tex_log",
                        "created_after_clean_start": (
                            compile_tex_log.stat().st_mtime_ns >= started_at_unix_ns
                        ),
                    }
                )
            passed = passed and all(
                bool(output["created_after_clean_start"]) for output in outputs
            )
        records.append(
            {
                "sequence": sequence,
                "name": command.name,
                "argv": list(command.argv),
                "exit_code": exit_code,
                "execution_error": execution_error,
                "semantic_status": "PASS" if passed else "FAIL",
                "status": "PASS" if passed else "FAIL",
                "pytest_outcome": pytest_outcome,
                "pytest_skip_inventory": pytest_skip_inventory,
                "warning_inventory": _warning_inventory(log_text),
                "log_project_relative": _relative(log_path, project),
                "log_sha256": _sha256(log_path),
                "log_size_bytes": log_path.stat().st_size,
                "produced_outputs": outputs,
                "started_at_unix_ns": started_at_unix_ns,
                "completed_at_unix_ns": completed_at_unix_ns,
            }
        )
    source_after = _source_tree_snapshot(project, manuscript, response)
    repository_after = _repository_snapshot(project)
    exact_profile = selected_commands == expected_commands
    source_unchanged = source_before == source_after
    repository_unchanged = repository_before == repository_after
    all_succeeded = (
        exact_profile
        and source_unchanged
        and repository_unchanged
        and len(records) == len(expected_commands)
        and all(record["status"] == "PASS" for record in records)
    )
    payload = {
        "schema_version": TEST_EVIDENCE_SCHEMA,
        "profile": "required_v13_submission_checks",
        "collection_complete": True,
        "all_commands_succeeded": all_succeeded,
        "status": "PASS" if all_succeeded else "FAIL",
        "command_count": len(records),
        "commands": records,
        "exact_required_profile": exact_profile,
        "source_inputs_unchanged": source_unchanged,
        "repository_state_unchanged": repository_unchanged,
        "repository_snapshot": repository_before,
        "repository_snapshot_sha256": _records_sha256(repository_before),
        "command_chain_sha256": _records_sha256(records),
        "source_input_files": source_before,
        "source_input_tree_sha256": _sha256_bytes(
            json.dumps(
                source_before,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ),
        "toolchain": {
            "python": sys.version.split()[0],
            "pytest": importlib.metadata.version("pytest"),
            "ruff": importlib.metadata.version("ruff"),
            "tectonic": _tool_version(["tectonic", "--version"]),
        },
    }
    _atomic_write_json(evidence_path, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect or validate fail-closed v13 submission QA evidence."
    )
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--manuscript-dir", default=str(DEFAULT_MANUSCRIPT_DIR))
    parser.add_argument("--response-dir", default=str(DEFAULT_RESPONSE_DIR))
    parser.add_argument("--submission-dir", default=str(DEFAULT_SUBMISSION_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_QA_DIR))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect-test-evidence", action="store_true")
    mode.add_argument("--verify-package", action="store_true")
    parser.add_argument("--asset-root")
    parser.add_argument("--asset-manifest")
    parser.add_argument("--test-evidence")
    parser.add_argument("--provenance-policy")
    parser.add_argument("--release-spec")
    parser.add_argument("--visual-attestation")
    parser.add_argument("--build-receipt")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)

    if args.verify_package:
        disallowed = [
            name
            for name in (
                "asset_root",
                "asset_manifest",
                "test_evidence",
                "provenance_policy",
                "release_spec",
                "visual_attestation",
            )
            if getattr(args, name) is not None
        ]
        if disallowed:
            parser.error(
                "--verify-package cannot be combined with prepackage inputs: "
                f"{disallowed}"
            )
        if args.build_receipt is None:
            parser.error("--verify-package requires --build-receipt")
        payload = verify_v13_postpackage(
            project_root=args.project_root,
            submission_dir=args.submission_dir,
            build_receipt=args.build_receipt,
            output_dir=args.output_dir,
        )
        report_path = (
            Path(args.output_dir).resolve()
            / "v13_submission_postpackage_verification.json"
        )
        print(f"status={payload['status']} report={report_path}")
        return 0 if payload["status"] == "PASS" else 1

    if args.collect_test_evidence:
        disallowed = [
            name
            for name in (
                "asset_root",
                "asset_manifest",
                "test_evidence",
                "provenance_policy",
                "release_spec",
                "visual_attestation",
                "build_receipt",
            )
            if getattr(args, name) is not None
        ]
        if disallowed:
            parser.error(
                "--collect-test-evidence cannot be combined with validation inputs: "
                f"{disallowed}"
            )
        payload = collect_v13_test_evidence(
            project_root=args.project_root,
            manuscript_dir=args.manuscript_dir,
            response_dir=args.response_dir,
            output_dir=args.output_dir,
        )
        evidence_path = (
            Path(args.output_dir).resolve() / "v13_submission_test_evidence.json"
        )
        print(f"status={payload['status']} evidence={evidence_path}")
        return 0 if payload["status"] == "PASS" else 1

    if args.build_receipt is not None:
        parser.error("--build-receipt is valid only with --verify-package")
    required = {
        "--asset-root": args.asset_root,
        "--asset-manifest": args.asset_manifest,
        "--test-evidence": args.test_evidence,
        "--provenance-policy": args.provenance_policy,
        "--release-spec": args.release_spec,
    }
    missing = [flag for flag, value in required.items() if value is None]
    if missing:
        parser.error(f"validation requires explicit inputs: {missing}")
    payload = validate_v13_submission(
        project_root=args.project_root,
        manuscript_dir=args.manuscript_dir,
        response_dir=args.response_dir,
        asset_root=args.asset_root,
        asset_manifest=args.asset_manifest,
        test_evidence=args.test_evidence,
        provenance_policy=args.provenance_policy,
        release_spec=args.release_spec,
        output_dir=args.output_dir,
        visual_attestation=args.visual_attestation,
        dpi=args.dpi,
    )
    report_path = Path(args.output_dir).resolve() / "v13_submission_prepackage_qa.json"
    print(f"status={payload['status']} report={report_path}")
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
