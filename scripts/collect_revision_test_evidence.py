#!/usr/bin/env python3
"""Run the required revision checks and persist tamper-evident evidence.

The default command set is intentionally fixed: callers cannot replace the
full test suite or the repository quality runner with a smaller command while
still producing the required evidence profile.  The public collection
function accepts an explicit command list so its fail-closed behavior can be
tested without recursively launching the full suite.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any, Sequence

from pypdf import PdfReader
from japan_claims_anti_fraud.release_builder import (
    _manuscript_compile_input_closure,
    _manuscript_compile_input_tree_sha256,
)


SCHEMA_VERSION = "revision-test-evidence-v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "revision_work" / "revision_test_evidence"


@dataclass(frozen=True)
class CommandSpec:
    """One command whose exact argv and logs must be recorded."""

    name: str
    argv: tuple[str, ...]


def required_revision_commands(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[CommandSpec, ...]:
    """Return the non-overridable commands required by the revision brief."""

    compile_root = Path(output_dir).resolve() / "latex_compile"
    return (
        CommandSpec(
            name="full_pytest_suite",
            argv=("python", "-m", "pytest", "-q"),
        ),
        CommandSpec(
            name="repository_quality_checks",
            argv=("python", "tests/run_quality_checks.py"),
        ),
        CommandSpec(
            name="ruff_static_checks",
            argv=("python", "-m", "ruff", "check", "src", "tests", "scripts"),
        ),
        CommandSpec(
            name="compile_clean_manuscript",
            argv=(
                "tectonic",
                "--keep-logs",
                "--outdir",
                str(compile_root / "clean_manuscript"),
                "jdsa_manuscript_v12_revision/manuscript.tex",
            ),
        ),
        CommandSpec(
            name="compile_marked_manuscript",
            argv=(
                "tectonic",
                "--keep-logs",
                "--outdir",
                str(compile_root / "marked_manuscript"),
                "jdsa_manuscript_v12_revision/manuscript_marked.tex",
            ),
        ),
        CommandSpec(
            name="compile_reviewer_response",
            argv=(
                "tectonic",
                "--keep-logs",
                "--outdir",
                str(compile_root / "reviewer_response"),
                "revision_response/response_to_reviewers.tex",
            ),
        ),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _safe_log_stem(name: str) -> str:
    stem = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not stem:
        raise ValueError("Command names must contain an alphanumeric character.")
    return stem


def _tool_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for distribution in ["pytest", "ruff"]:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "NOT_INSTALLED"
    try:
        completed = subprocess.run(
            ["tectonic", "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            text=True,
        )
        version_text = (completed.stdout or completed.stderr).strip().splitlines()
        versions["tectonic"] = (
            version_text[0]
            if completed.returncode == 0 and version_text
            else "UNAVAILABLE"
        )
    except OSError:
        versions["tectonic"] = "UNAVAILABLE"
    return versions


def _validate_commands(commands: Sequence[CommandSpec]) -> None:
    if not commands:
        raise ValueError(
            "At least one command is required; empty evidence cannot pass."
        )
    names: set[str] = set()
    stems: set[str] = set()
    for command in commands:
        if not isinstance(command.name, str) or not command.name.strip():
            raise ValueError("Every command requires a nonempty name.")
        if command.name in names:
            raise ValueError(f"Duplicate command name: {command.name}")
        names.add(command.name)
        stem = _safe_log_stem(command.name)
        if stem in stems:
            raise ValueError(
                f"Command names collide after log-name normalization: {stem}"
            )
        stems.add(stem)
        if not command.argv or any(
            not isinstance(argument, str) or not argument for argument in command.argv
        ):
            raise ValueError(f"Command {command.name!r} requires nonempty string argv.")


def collect_revision_test_evidence(
    commands: Sequence[CommandSpec],
    *,
    cwd: str | Path,
    output_dir: str | Path,
    evidence_profile: str,
    execution_identity_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run commands sequentially and write a deterministic evidence manifest.

    No wall-clock timestamps or durations are included because they are not
    needed to establish success and make otherwise identical evidence vary.
    Both output streams are truncated before each run and hashed afterward.
    An execution error is represented explicitly with ``exit_code`` set to
    null, which can never satisfy the PASS predicate.
    """

    commands = tuple(commands)
    _validate_commands(commands)
    working_directory = Path(cwd).resolve()
    destination = Path(output_dir).resolve()
    if not destination.is_relative_to(working_directory):
        raise ValueError(
            "Test evidence output_dir must be inside cwd so logs have safe "
            "project-relative paths."
        )
    execution_identity: dict[str, Any] | None = None
    if execution_identity_path is not None:
        identity_path = Path(execution_identity_path).resolve()
        if (
            not identity_path.is_relative_to(working_directory)
            or not identity_path.is_file()
        ):
            raise ValueError(
                "Execution identity must be an existing project-local JSON file."
            )
        try:
            identity_payload = json.loads(identity_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("Execution identity is not valid JSON.") from error
        if (
            not isinstance(identity_payload, dict)
            or identity_payload.get("schema_version")
            != "revision-execution-identity-v2"
            or not re.fullmatch(
                r"[0-9a-f]{64}", str(identity_payload.get("fingerprint_sha256", ""))
            )
            or not re.fullmatch(
                r"[0-9a-f]{40}", str(identity_payload.get("git_commit", ""))
            )
            or not re.fullmatch(
                r"[0-9a-f]{40}", str(identity_payload.get("git_tree", ""))
            )
        ):
            raise ValueError(
                "Execution identity lacks canonical fingerprint/Git provenance."
            )
        execution_identity = {
            "project_relative": identity_path.relative_to(working_directory).as_posix(),
            "sha256": _sha256(identity_path),
            "size_bytes": identity_path.stat().st_size,
            "fingerprint_sha256": identity_payload["fingerprint_sha256"],
            "git_commit": identity_payload["git_commit"],
            "git_tree": identity_payload["git_tree"],
        }
    environment_overrides = {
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
    environment = os.environ.copy()
    environment.update(environment_overrides)
    tool_versions = _tool_versions()
    compile_inputs_before = _manuscript_compile_input_closure(working_directory)

    evidence_path = destination / "revision_test_evidence.json"
    _atomic_write_json(
        evidence_path,
        {
            "all_commands_succeeded": False,
            "collection_complete": False,
            "command_count": len(commands),
            "commands": [],
            "compile_input_files": compile_inputs_before,
            "compile_input_tree_sha256": _manuscript_compile_input_tree_sha256(
                compile_inputs_before
            ),
            "compile_inputs_unchanged": False,
            "cwd": str(working_directory),
            "environment_overrides": environment_overrides,
            "evidence_profile": evidence_profile,
            "execution_identity": execution_identity,
            "schema_version": SCHEMA_VERSION,
            "status": "FAIL",
            "tool_versions": tool_versions,
        },
    )
    logs_dir = destination / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    for command in commands:
        if Path(command.argv[0]).name.lower() != "tectonic":
            continue
        if "--outdir" not in command.argv:
            continue
        outdir_index = command.argv.index("--outdir") + 1
        if outdir_index >= len(command.argv):
            continue
        compile_destination = Path(command.argv[outdir_index]).resolve()
        if not compile_destination.is_relative_to(destination):
            raise ValueError(
                "Managed Tectonic output directories must be inside output_dir."
            )
        compile_destination.mkdir(parents=True, exist_ok=True)

    command_records: list[dict[str, Any]] = []
    required_profile = evidence_profile == "required_revision_checks"
    expected_required = required_revision_commands(destination)
    required_shape_valid = not required_profile or (
        commands == expected_required
        and execution_identity is not None
        and all(
            value not in {"", "NOT_INSTALLED", "UNAVAILABLE"}
            for value in tool_versions.values()
        )
        and {
            "jdsa_manuscript_v11_final/manuscript.tex",
            "jdsa_manuscript_v12_revision/manuscript.tex",
            "jdsa_manuscript_v12_revision/manuscript_marked.tex",
            "revision_response/response_to_reviewers.tex",
        }.issubset(compile_inputs_before)
    )
    for sequence, command in enumerate(commands, start=1):
        stem = _safe_log_stem(command.name)
        log_path = logs_dir / f"{sequence:02d}_{stem}.log"
        execution_error: dict[str, str] | None = None
        exit_code: int | None = None

        with log_path.open("wb") as log_handle:
            try:
                execution_argv = list(command.argv)
                if Path(execution_argv[0]).name == "python":
                    execution_argv[0] = sys.executable
                completed = subprocess.run(
                    execution_argv,
                    cwd=working_directory,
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
                diagnostic = (
                    f"execution_error={type(error).__name__}: {error}\n"
                ).encode("utf-8", errors="replace")
                log_handle.write(diagnostic)

        semantic_status = "NOT_REQUIRED"
        produced_outputs: list[dict[str, Any]] = []
        passed = exit_code == 0 and execution_error is None
        if required_profile:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            if command.name == "full_pytest_suite":
                match = re.search(r"(?:^|\s)(\d+) passed(?:,|\s|$)", log_text)
                passed = (
                    passed
                    and match is not None
                    and int(match.group(1)) > 0
                    and "deselected" not in log_text.lower()
                    and "error during collection" not in log_text.lower()
                    and "errors during collection" not in log_text.lower()
                )
            elif command.name == "repository_quality_checks":
                passed = passed and "quality checks passed" in log_text.lower()
            elif command.name == "ruff_static_checks":
                passed = passed and "all checks passed" in log_text.lower()
            elif command.name.startswith("compile_"):
                outdir_index = command.argv.index("--outdir") + 1
                compile_destination = Path(command.argv[outdir_index]).resolve()
                input_name = Path(command.argv[-1]).stem
                compiled_pdf = compile_destination / f"{input_name}.pdf"
                try:
                    page_count = len(PdfReader(compiled_pdf, strict=True).pages)
                except Exception:
                    page_count = 0
                passed = passed and compiled_pdf.is_file() and page_count > 0
                if compiled_pdf.is_file():
                    produced_outputs.append(
                        {
                            "project_relative": compiled_pdf.relative_to(
                                working_directory
                            ).as_posix(),
                            "sha256": _sha256(compiled_pdf),
                            "size_bytes": compiled_pdf.stat().st_size,
                            "page_count": page_count,
                        }
                    )
            semantic_status = "PASS" if passed else "FAIL"
        log_sha256 = _sha256(log_path)
        log_size_bytes = log_path.stat().st_size
        command_records.append(
            {
                "argv": list(command.argv),
                "execution_error": execution_error,
                "exit_code": exit_code,
                "log_project_relative": log_path.relative_to(
                    working_directory
                ).as_posix(),
                "log_sha256": log_sha256,
                "log_size_bytes": log_size_bytes,
                "logs": {
                    "combined": {
                        "path": log_path.relative_to(destination).as_posix(),
                        "sha256": log_sha256,
                        "size_bytes": log_size_bytes,
                    }
                },
                "name": command.name,
                "produced_outputs": produced_outputs,
                "sequence": sequence,
                "semantic_status": semantic_status,
                "status": "PASS" if passed else "FAIL",
            }
        )

    compile_inputs_after = _manuscript_compile_input_closure(working_directory)
    compile_inputs_unchanged = compile_inputs_after == compile_inputs_before
    all_succeeded = (
        required_shape_valid
        and compile_inputs_unchanged
        and bool(command_records)
        and all(record["status"] == "PASS" for record in command_records)
    )
    payload: dict[str, Any] = {
        "all_commands_succeeded": all_succeeded,
        "collection_complete": True,
        "command_count": len(command_records),
        "commands": command_records,
        "compile_input_files": compile_inputs_before,
        "compile_input_tree_sha256": _manuscript_compile_input_tree_sha256(
            compile_inputs_before
        ),
        "compile_inputs_unchanged": compile_inputs_unchanged,
        "cwd": str(working_directory),
        "environment_overrides": environment_overrides,
        "evidence_profile": evidence_profile,
        "execution_identity": execution_identity,
        "required_profile_shape_valid": required_shape_valid,
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if all_succeeded else "FAIL",
        "tool_versions": tool_versions,
    }
    _atomic_write_json(evidence_path, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run and hash the mandatory revision test evidence."
    )
    parser.add_argument("--cwd", default=str(ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--execution-identity", required=True)
    args = parser.parse_args(argv)

    payload = collect_revision_test_evidence(
        required_revision_commands(args.output_dir),
        cwd=args.cwd,
        output_dir=args.output_dir,
        evidence_profile="required_revision_checks",
        execution_identity_path=args.execution_identity,
    )
    evidence_path = Path(args.output_dir).resolve() / "revision_test_evidence.json"
    print(f"status={payload['status']} evidence={evidence_path}")
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
