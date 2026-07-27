import csv
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import struct
import subprocess
import zlib

import pandas as pd
import pytest
from pypdf import PdfWriter

from japan_claims_anti_fraud.experiments.aggregate_revision import (
    MULTI_SEED_EXCLUSION_COLUMNS,
)
from japan_claims_anti_fraud.release_builder import (
    CANONICAL_MANUSCRIPT_ASSET_BINDINGS,
    CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES,
    OBSERVATION_WINDOW_AUDIT_KEYS,
    OBSERVATION_WINDOW_BOUNDARY_SEMANTICS,
    OBSERVATION_WINDOW_READINESS_CHECKS,
    REQUIRED_MANUSCRIPT_ARTIFACT_KINDS,
    REQUIRED_EXPERIMENT_DEPENDENCIES,
    REQUIRED_SCENARIO_ARTIFACT_PATHS,
    REQUIRED_V12_CONFIG_NAMES,
    REQUIRED_V12_SCENARIO_IDS,
    _manuscript_compile_input_closure,
    _manuscript_compile_input_tree_sha256,
    build_manuscript_revision_release_twice,
)


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "prepare_v12_manuscript_artifacts.py"
)
SPEC = importlib.util.spec_from_file_location(
    "prepare_v12_manuscript_artifacts", SCRIPT
)
assert SPEC and SPEC.loader
preparer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preparer)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tool_version(*argv: str) -> str:
    result = subprocess.run(
        list(argv),
        check=True,
        capture_output=True,
        text=True,
    )
    return (result.stdout or result.stderr).strip().splitlines()[0]


def _write_test_pdf(path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as handle:
        writer.write(handle)


def _write_test_png(path: Path) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    payload = b"\x89PNG\r\n\x1a\n"
    payload += chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    payload += chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
    payload += chunk(b"IEND", b"")
    path.write_bytes(payload)


def _write_manuscript_asset_fixture(
    project: Path,
    output: Path,
    inputs: dict[str, Path],
    identity: dict[str, object],
) -> Path:
    asset_root = output / "manuscript_assets"
    asset_root.mkdir()
    support_root = project / "revision_work" / "fixture_evidence"
    support_root.mkdir(parents=True)
    script = project / "scripts" / "generate_v12_manuscript_assets.py"
    script.parent.mkdir()
    script.write_text("print('deterministic asset fixture')\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    subprocess.run(
        ["git", "config", "user.email", "fixture@example.invalid"],
        cwd=project,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Release Fixture"],
        cwd=project,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "add",
            "configs",
            "scripts",
            "pyproject.toml",
            "requirements.txt",
            "requirements-dev.txt",
        ],
        cwd=project,
        check=True,
    )
    subprocess.run(
        ["git", "commit", "-qm", "fixture identity"],
        cwd=project,
        check=True,
    )
    identity["git_commit"] = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    identity["git_tree"] = subprocess.run(
        ["git", "rev-parse", "HEAD^{tree}"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    identity_inputs: set[Path] = set()
    for directory_name in ["src", "configs", "data", "scripts", "tests"]:
        directory = project / directory_name
        if directory.exists():
            identity_inputs.update(
                path
                for path in directory.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix.lower() not in {".pyc", ".pyo"}
                and path.name != ".DS_Store"
            )
    identity_inputs.update(
        project / name
        for name in ["pyproject.toml", "requirements.txt", "requirements-dev.txt"]
    )
    identity["input_file_sha256"] = {
        path.relative_to(project).as_posix(): _sha(path)
        for path in sorted(identity_inputs)
    }
    identity["installed_distribution_versions"] = {
        "pip": "26.1.1",
        "pytest": importlib.metadata.version("pytest"),
        "ruff": importlib.metadata.version("ruff"),
        "setuptools": "82.0.1",
        "wheel": "0.47.0",
    }
    unsigned_identity = dict(identity)
    unsigned_identity.pop("fingerprint_sha256", None)
    identity["fingerprint_sha256"] = hashlib.sha256(
        json.dumps(
            unsigned_identity,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    _write_json(output / "execution_identity.json", identity)
    for scenario_id in REQUIRED_V12_SCENARIO_IDS:
        scenario = output / scenario_id
        manifest_path = scenario / "scenario_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["stage_input_fingerprints"] = {
            stage: identity["fingerprint_sha256"]
            for stage in ["generate", "features", "model", "report", "readiness"]
        }
        _write_json(manifest_path, manifest)
        for stage in ["generate", "features", "model", "report", "readiness"]:
            _refresh_stage_and_completion(scenario, stage)
    orchestration_plan_path = output / "orchestration_plan.json"
    orchestration_plan = json.loads(orchestration_plan_path.read_text(encoding="utf-8"))
    orchestration_plan["execution_fingerprint_sha256"] = identity["fingerprint_sha256"]
    _write_json(orchestration_plan_path, orchestration_plan)

    affected_stages: set[tuple[str, str]] = set()
    for _, _, dependency_paths in CANONICAL_MANUSCRIPT_ASSET_BINDINGS.values():
        for relative_text in dependency_paths:
            relative = Path(relative_text)
            dependency = output / relative
            if dependency.exists():
                continue
            equivalent: Path | None = None
            if (
                relative.parts[0] in REQUIRED_V12_SCENARIO_IDS
                and len(relative.parts) == 3
                and relative.parts[1] == "report"
            ):
                equivalent = output / relative.parts[0] / "model" / relative.parts[2]
            elif relative.parts[1:] == (
                "generate",
                "fraud_mechanism_reconciliation.csv",
            ):
                equivalent = (
                    output
                    / relative.parts[0]
                    / "generate"
                    / "fraud_injected"
                    / "fraud_mechanism_reconciliation.csv"
                )
            if equivalent is not None and equivalent.is_file():
                dependency.parent.mkdir(parents=True, exist_ok=True)
                dependency.write_bytes(equivalent.read_bytes())
            else:
                _write_placeholder(dependency)
            if relative.parts[0] in REQUIRED_V12_SCENARIO_IDS:
                affected_stages.add((relative.parts[0], relative.parts[1]))
    for scenario_id, stage in sorted(affected_stages):
        _refresh_stage_and_completion(output / scenario_id, stage)

    primary = output / "primary_seed_202604"
    primary_generation = primary / "generate"
    primary_tables = [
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
    primary_tree = _tree_hashes(primary_generation)
    comparator_binding = {
        "scenario_id": "primary_seed_202604",
        "scenario_completion_sha256": _sha(primary / "scenario_completion.json"),
        "generate_checkpoint_sha256": _sha(primary / "checkpoints" / "generate.json"),
        "generate_tree_sha256": hashlib.sha256(
            json.dumps(
                primary_tree,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "clean_source_table_sha256": {
            name: _sha(primary_generation / name) for name in primary_tables
        },
    }
    comparator = output / "marginal_comparator_seed_202604"
    _write_json(
        comparator / "generate" / "comparator_source_binding.json",
        comparator_binding,
    )
    _write_json(
        comparator / "generate" / "marginal_generator_manifest.json",
        {
            "schema_version": "marginal-generator-v1",
            "comparator_name": "clinically_stratified_provider_permutation",
            "source_semantics": "valid clean synthetic run",
            "fraud_injected_during_comparator_build": False,
            "requires_same_downstream_fraud_and_ml_protocol": True,
            "primary_source_binding": comparator_binding,
        },
    )
    comparator_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "execution_fingerprint": identity["fingerprint_sha256"],
                "source_binding": comparator_binding,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    comparator_manifest_path = comparator / "scenario_manifest.json"
    comparator_scenario_manifest = json.loads(
        comparator_manifest_path.read_text(encoding="utf-8")
    )
    comparator_scenario_manifest["stage_input_fingerprints"] = {
        stage: comparator_fingerprint
        for stage in ["generate", "features", "model", "report", "readiness"]
    }
    _write_json(comparator_manifest_path, comparator_scenario_manifest)
    for stage in ["generate", "features", "model", "report", "readiness"]:
        _refresh_stage_and_completion(comparator, stage)

    aggregate_manifest_path = output / "aggregate_primary" / "multi_seed_manifest.json"
    aggregate_manifest = json.loads(aggregate_manifest_path.read_text(encoding="utf-8"))
    aggregate_manifest["source_scenario_completion_sha256"] = {
        scenario_id: _sha(output / scenario_id / "scenario_completion.json")
        for scenario_id in REQUIRED_V12_SCENARIO_IDS[:5]
    }
    aggregate_manifest["artifact_sha256"] = {
        path.name: _sha(path)
        for path in sorted((output / "aggregate_primary").glob("*.csv"))
    }
    _write_json(aggregate_manifest_path, aggregate_manifest)

    manuscript = project / "jdsa_manuscript_v12_revision"
    response = project / "revision_response"
    submitted = project / "jdsa_manuscript_v11_final"
    submitted.mkdir()
    submitted_tex = submitted / "manuscript.tex"
    submitted_tex.write_text(
        "\\documentclass{article}\\begin{document}v11\\end{document}\n",
        encoding="utf-8",
    )
    figure_ids = [
        identifier
        for identifier, profile in CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES.items()
        if profile[0] == "figure_source_csv"
    ]
    table_ids = [
        identifier
        for identifier, profile in CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES.items()
        if profile[0] == "table_source_data"
    ]

    def write_profile_csv(path: Path, identifier: str) -> None:
        _, columns, _, maximum_rows = CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[
            identifier
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(columns)
            for row_number in range(maximum_rows):
                if identifier == "Table3_quantitative_validation":
                    values = {
                        "evidence_class": "internal_structural_integrity",
                        "metric_or_check": f"validation_check_{row_number}",
                        "dataset_scope": (
                            "clean"
                            if row_number < maximum_rows // 2
                            else "fraud_injected"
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
                        "interpretation": "Verified validation fixture.",
                        "directly_targeted": False,
                    }
                    writer.writerow([values[column] for column in columns])
                else:
                    writer.writerow(
                        [f"aggregate_{row_number}" for _ in columns]
                    )

    figure_assets = []
    for identifier in figure_ids:
        figure_dir = manuscript / "figures"
        figure_source = figure_dir / "source_data" / f"{identifier}_source.csv"
        figure_png = figure_dir / f"{identifier}.png"
        figure_pdf = figure_dir / f"{identifier}.pdf"
        caption = figure_dir / "captions" / f"{identifier}_caption.json"
        write_profile_csv(figure_source, identifier)
        figure_png.parent.mkdir(parents=True, exist_ok=True)
        caption.parent.mkdir(parents=True, exist_ok=True)
        _write_test_png(figure_png)
        _write_test_pdf(figure_pdf)
        figure_assets.append(
            (
                identifier,
                CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][0],
                figure_source,
                figure_png,
                figure_pdf,
                caption,
            )
        )

    table_assets = []
    for identifier in table_ids:
        table_dir = manuscript / "tables"
        table_source = table_dir / "source_data" / f"{identifier}_source.csv"
        table_tex = table_dir / f"{identifier}.tex"
        if identifier == "Table8_temporal_ablation":
            figure_ablation = next(
                asset[2] for asset in figure_assets if asset[0] == "Fig8_ablation"
            )
            table_source.parent.mkdir(parents=True, exist_ok=True)
            table_source.write_bytes(figure_ablation.read_bytes())
        else:
            write_profile_csv(table_source, identifier)
        table_tex.parent.mkdir(parents=True, exist_ok=True)
        table_tex.write_text("Metric & Value \\\\n", encoding="utf-8")
        table_assets.append(
            (
                identifier,
                CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][0],
                table_source,
                table_tex,
            )
        )

    clean_tex = manuscript / "manuscript.tex"
    marked_tex = manuscript / "manuscript_marked.tex"
    response_tex = response / "response_to_reviewers.tex"
    bibliography = manuscript / "references.bib"
    document_class = manuscript / "sn-jnl.cls"
    bibliography_style = manuscript / "sn-basic.bst"
    bibliography.write_text("@article{x, title={Verified}}\n", encoding="utf-8")
    document_class.write_text("% verified class fixture\n", encoding="utf-8")
    bibliography_style.write_text("% verified bibliography fixture\n", encoding="utf-8")
    manuscript_text = (
        "\\documentclass{sn-jnl}\n"
        "\\usepackage{graphicx}\n"
        "\\begin{document}\n"
        + "".join(
            f"\\includegraphics{{figures/{identifier}.pdf}}\\label{{{label}}}\n"
            for identifier, label, *_ in figure_assets
        )
        + "".join(
            f"\\begin{{table}}\\input{{tables/{identifier}.tex}}"
            f"\\label{{{label}}}\\end{{table}}\n"
            for identifier, label, *_ in table_assets
        )
        + "\\bibliographystyle{sn-basic}\n"
        "\\bibliography{references}\n"
        "\\end{document}\n"
    )
    clean_tex.write_text(manuscript_text, encoding="utf-8")
    marked_tex.write_text(
        manuscript_text + "\\DIFaddbegin \\DIFadd{revision}\\DIFaddend\n",
        encoding="utf-8",
    )
    response_tex.write_text(
        "\\documentclass{article}\\begin{document}Response\\end{document}\n",
        encoding="utf-8",
    )
    run_ids = {
        scenario_id: {
            "generation_run_id": f"generation-{ordinal}",
            "model_experiment_id": f"experiment-{ordinal}",
        }
        for ordinal, scenario_id in enumerate(REQUIRED_V12_SCENARIO_IDS)
    }

    def asset_dependencies(identifier: str) -> dict[str, dict[str, object]]:
        return {
            relative: {
                "sha256": _sha(output / relative),
                "size_bytes": (output / relative).stat().st_size,
            }
            for relative in CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][2]
        }

    for identifier, label, _, _, _, caption in figure_assets:
        scenario_ids = list(CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][1])
        _write_json(
            caption,
            {
                "figure_id": identifier,
                "manuscript_label": label,
                "caption": "Verified figure.",
                "scenario_ids": scenario_ids,
                "run_ids": {
                    scenario_id: run_ids[scenario_id] for scenario_id in scenario_ids
                },
                "source_dependencies": asset_dependencies(identifier),
                "source_columns": list(
                    CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][1]
                ),
                "source_row_count": CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[
                    identifier
                ][3],
            },
        )
    logs = []
    compiled_outputs = []
    commands = []
    compile_specs = [
        (
            "compile_clean_manuscript",
            "clean_manuscript",
            "jdsa_manuscript_v12_revision/manuscript.tex",
        ),
        (
            "compile_marked_manuscript",
            "marked_manuscript",
            "jdsa_manuscript_v12_revision/manuscript_marked.tex",
        ),
        (
            "compile_reviewer_response",
            "reviewer_response",
            "revision_response/response_to_reviewers.tex",
        ),
    ]
    command_specs = [
        ("full_pytest_suite", ["python", "-m", "pytest", "-q"], "5 passed\n", None),
        (
            "repository_quality_checks",
            ["python", "tests/run_quality_checks.py"],
            "quality checks passed\n",
            None,
        ),
        (
            "ruff_static_checks",
            ["python", "-m", "ruff", "check", "src", "tests", "scripts"],
            "All checks passed!\n",
            None,
        ),
    ]
    for command_name, output_name, tex_path in compile_specs:
        outdir = support_root / "latex_compile" / output_name
        outdir.mkdir(parents=True)
        compiled_pdf = outdir / f"{Path(tex_path).stem}.pdf"
        _write_test_pdf(compiled_pdf)
        compiled_outputs.append((command_name, compiled_pdf))
        command_specs.append(
            (
                command_name,
                ["tectonic", "--keep-logs", "--outdir", str(outdir), tex_path],
                "Tectonic compilation complete\n",
                compiled_pdf,
            )
        )
    for sequence, (command_name, argv, log_text, compiled_pdf) in enumerate(
        command_specs,
        start=1,
    ):
        log = support_root / f"{sequence:02d}_{command_name}.log"
        log.write_text(log_text, encoding="utf-8")
        logs.append(log)
        produced_outputs = []
        if compiled_pdf is not None:
            produced_outputs.append(
                {
                    "project_relative": compiled_pdf.relative_to(project).as_posix(),
                    "sha256": _sha(compiled_pdf),
                    "size_bytes": compiled_pdf.stat().st_size,
                    "page_count": 1,
                }
            )
        commands.append(
            {
                "argv": argv,
                "exit_code": 0,
                "log_project_relative": log.relative_to(project).as_posix(),
                "log_sha256": _sha(log),
                "log_size_bytes": log.stat().st_size,
                "name": command_name,
                "produced_outputs": produced_outputs,
                "semantic_status": "PASS",
                "sequence": sequence,
                "status": "PASS",
            }
        )
    test_evidence = support_root / "test_evidence.json"
    try:
        tectonic_version_result = subprocess.run(
            ["tectonic", "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError:
        tectonic_version = "UNAVAILABLE"
    else:
        tectonic_version_lines = (
            (tectonic_version_result.stdout or tectonic_version_result.stderr)
            .strip()
            .splitlines()
        )
        tectonic_version = (
            tectonic_version_lines[0]
            if tectonic_version_result.returncode == 0 and tectonic_version_lines
            else "UNAVAILABLE"
        )
    compile_inputs = _manuscript_compile_input_closure(project)
    _write_json(
        test_evidence,
        {
            "schema_version": "revision-test-evidence-v1",
            "status": "PASS",
            "all_commands_succeeded": True,
            "collection_complete": True,
            "command_count": len(commands),
            "commands": commands,
            "compile_input_files": compile_inputs,
            "compile_input_tree_sha256": (
                _manuscript_compile_input_tree_sha256(compile_inputs)
            ),
            "compile_inputs_unchanged": True,
            "cwd": str(project),
            "environment_overrides": {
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
            },
            "evidence_profile": "required_revision_checks",
            "execution_identity": {
                "project_relative": (output / "execution_identity.json")
                .relative_to(project)
                .as_posix(),
                "sha256": _sha(output / "execution_identity.json"),
                "size_bytes": (output / "execution_identity.json").stat().st_size,
                "fingerprint_sha256": identity["fingerprint_sha256"],
                "git_commit": identity["git_commit"],
                "git_tree": identity["git_tree"],
            },
            "required_profile_shape_valid": True,
            "tool_versions": {
                "python": identity["python_version"],
                "pytest": importlib.metadata.version("pytest"),
                "ruff": importlib.metadata.version("ruff"),
                "tectonic": tectonic_version,
            },
        },
    )
    pdf_qa = support_root / "pdf_qa.json"
    pdf_paths = [
        ("clean_manuscript", inputs["clean_manuscript_pdf"]),
        ("marked_manuscript", inputs["marked_manuscript_pdf"]),
        ("reviewer_response", inputs["reviewer_response_pdf"]),
    ]
    rendered_pages = []
    inspected_pages = []
    for document_id, path in pdf_paths:
        render = support_root / f"{path.stem}_page_001.png"
        _write_test_png(render)
        source_relative = path.relative_to(project).as_posix()
        render_hash = _sha(render)
        render_record = {
            "height_pixels": 1,
            "inspection_key": (f"{source_relative}#page=1#render_sha256={render_hash}"),
            "inspected": True,
            "page_number": 1,
            "render_project_relative": render.relative_to(project).as_posix(),
            "render_sha256": render_hash,
            "render_size_bytes": render.stat().st_size,
            "width_pixels": 1,
        }
        rendered_pages.append((document_id, path, render_record))
        inspected_pages.append(
            {
                "source_project_relative": source_relative,
                "page_number": 1,
                "render_sha256": render_hash,
            }
        )
    attestation = support_root / "inspection_attestation.json"
    _write_json(
        attestation,
        {
            "schema_version": "pdf-visual-inspection-attestation-v1",
            "inspected_pages": inspected_pages,
        },
    )
    _write_json(
        pdf_qa,
        {
            "collection_complete": True,
            "dpi": 150,
            "every_page_rendered": True,
            "every_page_rendered_and_inspected": True,
            "schema_version": "pdf-qa-v1",
            "status": "PASS",
            "inspection_claim_basis": (
                "external explicit attestation; this script performs no visual inspection"
            ),
            "inspection_attestation_project_relative": attestation.relative_to(
                project
            ).as_posix(),
            "inspection_attestation_sha256": _sha(attestation),
            "inspection_attestation_size_bytes": attestation.stat().st_size,
            "execution_identity": {
                "project_relative": (output / "execution_identity.json")
                .relative_to(project)
                .as_posix(),
                "sha256": _sha(output / "execution_identity.json"),
                "size_bytes": (output / "execution_identity.json").stat().st_size,
                "fingerprint_sha256": identity["fingerprint_sha256"],
                "git_commit": identity["git_commit"],
                "git_tree": identity["git_tree"],
            },
            "toolchain": {
                "pdfinfo_executable": "pdfinfo",
                "pdfinfo_version": _tool_version("pdfinfo", "-v"),
                "pdftoppm_executable": "pdftoppm",
                "pdftoppm_version": _tool_version("pdftoppm", "-v"),
                "pypdf_version": importlib.metadata.version("pypdf"),
            },
            "pdfs": [
                {
                    "document_id": document_id,
                    "errors": [],
                    "source_project_relative": path.relative_to(project).as_posix(),
                    "sha256": _sha(path),
                    "size_bytes": path.stat().st_size,
                    "page_count": 1,
                    "pdfinfo_page_count": 1,
                    "pypdf_page_count": 1,
                    "every_page_rendered_and_inspected": True,
                    "rendered_page_sha256": [render_record["render_sha256"]],
                    "rendered_pages": [render_record],
                }
                for document_id, path, render_record in rendered_pages
            ],
        },
    )
    artifact_files = [
        (
            "figure_generation_script",
            script,
            "scripts/generate_v12_manuscript_assets.py",
        ),
        *(
            record
            for identifier, _, source, png, pdf, caption in figure_assets
            for record in [
                (
                    "figure_source_csv",
                    source,
                    "jdsa_manuscript_v12_revision/figures/source_data/"
                    f"{identifier}_source.csv",
                ),
                (
                    "figure_png",
                    png,
                    f"jdsa_manuscript_v12_revision/figures/{identifier}.png",
                ),
                (
                    "figure_pdf",
                    pdf,
                    f"jdsa_manuscript_v12_revision/figures/{identifier}.pdf",
                ),
                (
                    "figure_caption_metadata",
                    caption,
                    "jdsa_manuscript_v12_revision/figures/captions/"
                    f"{identifier}_caption.json",
                ),
            ]
        ),
        *(
            record
            for identifier, _, source, tex in table_assets
            for record in [
                (
                    "table_source_data",
                    source,
                    "jdsa_manuscript_v12_revision/tables/source_data/"
                    f"{identifier}_source.csv",
                ),
                (
                    "table_tex",
                    tex,
                    f"jdsa_manuscript_v12_revision/tables/{identifier}.tex",
                ),
            ]
        ),
        ("manuscript_source", clean_tex, "jdsa_manuscript_v12_revision/manuscript.tex"),
        (
            "manuscript_source",
            marked_tex,
            "jdsa_manuscript_v12_revision/manuscript_marked.tex",
        ),
        (
            "manuscript_source",
            submitted_tex,
            "jdsa_manuscript_v11_final/manuscript.tex",
        ),
        (
            "manuscript_source",
            response_tex,
            "revision_response/response_to_reviewers.tex",
        ),
        (
            "manuscript_source",
            bibliography,
            "jdsa_manuscript_v12_revision/references.bib",
        ),
        (
            "manuscript_source",
            document_class,
            "jdsa_manuscript_v12_revision/sn-jnl.cls",
        ),
        (
            "manuscript_source",
            bibliography_style,
            "jdsa_manuscript_v12_revision/sn-basic.bst",
        ),
        (
            "test_evidence",
            test_evidence,
            test_evidence.relative_to(project).as_posix(),
        ),
        *(("test_evidence", log, log.relative_to(project).as_posix()) for log in logs),
        *(
            (
                "test_evidence",
                compiled_pdf,
                compiled_pdf.relative_to(project).as_posix(),
            )
            for command_name, compiled_pdf in compiled_outputs
        ),
        ("pdf_qa_report", pdf_qa, pdf_qa.relative_to(project).as_posix()),
        (
            "pdf_qa_report",
            attestation,
            attestation.relative_to(project).as_posix(),
        ),
        *(
            (
                "pdf_qa_report",
                project / render_record["render_project_relative"],
                str(render_record["render_project_relative"]),
            )
            for _, _, render_record in rendered_pages
        ),
    ]
    artifacts = [
        {
            "artifact_kind": kind,
            "source_project_relative": path.relative_to(project).as_posix(),
            "archive_path": archive_path,
            "sha256": _sha(path),
            "size_bytes": path.stat().st_size,
        }
        for kind, path, archive_path in artifact_files
    ]
    manuscript_source_archive_paths = [
        "jdsa_manuscript_v12_revision/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript_marked.tex",
        "jdsa_manuscript_v11_final/manuscript.tex",
        "revision_response/response_to_reviewers.tex",
        "jdsa_manuscript_v12_revision/references.bib",
        "jdsa_manuscript_v12_revision/sn-jnl.cls",
        "jdsa_manuscript_v12_revision/sn-basic.bst",
    ]
    test_evidence_archive_paths = [
        test_evidence.relative_to(project).as_posix(),
        *[log.relative_to(project).as_posix() for log in logs],
        *[
            compiled_pdf.relative_to(project).as_posix()
            for command_name, compiled_pdf in compiled_outputs
        ],
    ]
    pdf_qa_report_archive_paths = [
        pdf_qa.relative_to(project).as_posix(),
        attestation.relative_to(project).as_posix(),
        *[
            str(render_record["render_project_relative"])
            for _, _, render_record in rendered_pages
        ],
    ]
    descriptors_by_archive = {
        str(descriptor["archive_path"]): descriptor for descriptor in artifacts
    }
    generation_base = [
        "python",
        "scripts/generate_v12_manuscript_assets.py",
        "--project-root",
        ".",
        "--output-root",
        output.relative_to(project).as_posix(),
        "--manuscript-dir",
        "jdsa_manuscript_v12_revision",
        "--overwrite",
    ]
    for flag, archive_paths in [
        ("--manuscript-source", manuscript_source_archive_paths),
        ("--test-evidence", [test_evidence_archive_paths[0]]),
        ("--pdf-qa-report", [pdf_qa_report_archive_paths[0]]),
    ]:
        for archive_path in sorted(archive_paths):
            generation_base.extend(
                [
                    flag,
                    str(
                        descriptors_by_archive[archive_path]["source_project_relative"]
                    ),
                ]
            )
    generation_base.extend(
        [
            "--submitted-source",
            "jdsa_manuscript_v11_final/manuscript.tex",
            "--revised-source",
            "jdsa_manuscript_v12_revision/manuscript.tex",
            "--marked-source",
            "jdsa_manuscript_v12_revision/manuscript_marked.tex",
        ]
    )
    for identifier, label, _, _, _, caption in figure_assets:
        columns = list(CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][1])
        row_count = CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][3]
        scenario_ids = list(CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][1])
        _write_json(
            caption,
            {
                "schema_version": "manuscript-figure-caption-v1",
                "figure_id": identifier,
                "manuscript_label": label,
                "latex_path": f"figures/{identifier}.pdf",
                "title": "Verified figure",
                "caption": "Verified figure.",
                "source_csv_archive_path": (
                    "jdsa_manuscript_v12_revision/figures/source_data/"
                    f"{identifier}_source.csv"
                ),
                "source_columns": columns,
                "source_row_count": row_count,
                "generation_script_archive_path": (
                    "scripts/generate_v12_manuscript_assets.py"
                ),
                "scenario_ids": scenario_ids,
                "run_ids": {
                    scenario_id: run_ids[scenario_id] for scenario_id in scenario_ids
                },
                "source_dependencies": asset_dependencies(identifier),
                "generation_argv": [
                    *generation_base,
                    "--figure-id",
                    identifier,
                ],
            },
        )
        caption_relative = caption.relative_to(project).as_posix()
        descriptor = next(
            value
            for value in artifacts
            if value["source_project_relative"] == caption_relative
        )
        descriptor["sha256"] = _sha(caption)
        descriptor["size_bytes"] = caption.stat().st_size
    refreshed_test_evidence = json.loads(test_evidence.read_text(encoding="utf-8"))
    refreshed_compile_inputs = _manuscript_compile_input_closure(project)
    refreshed_test_evidence["compile_input_files"] = refreshed_compile_inputs
    refreshed_test_evidence["compile_input_tree_sha256"] = (
        _manuscript_compile_input_tree_sha256(refreshed_compile_inputs)
    )
    _write_json(test_evidence, refreshed_test_evidence)
    test_relative = test_evidence.relative_to(project).as_posix()
    test_descriptor = next(
        value
        for value in artifacts
        if value["source_project_relative"] == test_relative
    )
    test_descriptor["sha256"] = _sha(test_evidence)
    test_descriptor["size_bytes"] = test_evidence.stat().st_size
    manifest = asset_root / "manuscript_asset_manifest.json"
    _write_json(
        manifest,
        {
            "schema_version": "manuscript-assets-v1",
            "execution_fingerprint_sha256": identity["fingerprint_sha256"],
            "code_commit": identity["git_commit"],
            "required_scenario_ids": list(REQUIRED_V12_SCENARIO_IDS),
            "run_ids": run_ids,
            "tool_versions": {
                "python": identity["python_version"],
                "numpy": identity["dependency_versions"]["numpy"],
                "pandas": identity["dependency_versions"]["pandas"],
                "matplotlib": identity["dependency_versions"]["matplotlib"],
                "pypdf": identity["dependency_versions"]["pypdf"],
                "latexdiff": _tool_version("latexdiff", "--version"),
            },
            "artifacts": artifacts,
            "figures": [
                {
                    "figure_id": identifier,
                    "manuscript_label": label,
                    "latex_path": f"figures/{identifier}.pdf",
                    "source_csv_archive_path": (
                        "jdsa_manuscript_v12_revision/figures/source_data/"
                        f"{identifier}_source.csv"
                    ),
                    "generation_script_archive_path": "scripts/generate_v12_manuscript_assets.py",
                    "png_archive_path": (
                        f"jdsa_manuscript_v12_revision/figures/{identifier}.png"
                    ),
                    "pdf_archive_path": (
                        f"jdsa_manuscript_v12_revision/figures/{identifier}.pdf"
                    ),
                    "caption_metadata_archive_path": (
                        "jdsa_manuscript_v12_revision/figures/captions/"
                        f"{identifier}_caption.json"
                    ),
                    "source_columns": list(
                        CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][1]
                    ),
                    "source_row_count": CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[
                        identifier
                    ][3],
                    "generation_argv": [
                        *generation_base,
                        "--figure-id",
                        identifier,
                    ],
                    "scenario_ids": list(
                        CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][1]
                    ),
                    "run_ids": {
                        scenario_id: run_ids[scenario_id]
                        for scenario_id in CANONICAL_MANUSCRIPT_ASSET_BINDINGS[
                            identifier
                        ][1]
                    },
                    "source_dependencies": asset_dependencies(identifier),
                }
                for identifier, label, *_ in figure_assets
            ],
            "tables": [
                {
                    "table_id": identifier,
                    "manuscript_label": label,
                    "latex_path": f"tables/{identifier}.tex",
                    "source_data_archive_path": (
                        "jdsa_manuscript_v12_revision/tables/source_data/"
                        f"{identifier}_source.csv"
                    ),
                    "generation_script_archive_path": "scripts/generate_v12_manuscript_assets.py",
                    "generated_tex_archive_path": (
                        f"jdsa_manuscript_v12_revision/tables/{identifier}.tex"
                    ),
                    "source_columns": list(
                        CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][1]
                    ),
                    "source_row_count": CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[
                        identifier
                    ][3],
                    "generation_argv": [
                        *generation_base,
                        "--table-id",
                        identifier,
                    ],
                    "scenario_ids": list(
                        CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][1]
                    ),
                    "run_ids": {
                        scenario_id: run_ids[scenario_id]
                        for scenario_id in CANONICAL_MANUSCRIPT_ASSET_BINDINGS[
                            identifier
                        ][1]
                    },
                    "source_dependencies": asset_dependencies(identifier),
                }
                for identifier, label, *_ in table_assets
            ],
            "manuscript_source_archive_paths": manuscript_source_archive_paths,
            "test_evidence_archive_paths": test_evidence_archive_paths,
            "pdf_qa_report_archive_paths": pdf_qa_report_archive_paths,
            "marked_source_provenance": {
                "generator": "latexdiff",
                "submitted_source_project_relative": "jdsa_manuscript_v11_final/manuscript.tex",
                "submitted_source_sha256": _sha(submitted_tex),
                "revised_source_project_relative": "jdsa_manuscript_v12_revision/manuscript.tex",
                "revised_source_sha256": _sha(clean_tex),
                "marked_source_project_relative": "jdsa_manuscript_v12_revision/manuscript_marked.tex",
                "marked_source_sha256": _sha(marked_tex),
                "generation_argv": [
                    "latexdiff",
                    "--no-label",
                    "jdsa_manuscript_v11_final/manuscript.tex",
                    "jdsa_manuscript_v12_revision/manuscript.tex",
                    ">",
                    "jdsa_manuscript_v12_revision/manuscript_marked.tex",
                ],
            },
        },
    )
    return manifest


def _tree_hashes(path: Path) -> dict[str, str]:
    return {
        item.relative_to(path).as_posix(): _sha(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _execution_identity(project: Path) -> dict[str, object]:
    input_paths = [
        *(project / "configs" / name for name in REQUIRED_V12_CONFIG_NAMES),
        *(
            project / name
            for name in ["pyproject.toml", "requirements.txt", "requirements-dev.txt"]
        ),
    ]
    unsigned: dict[str, object] = {
        "schema_version": "revision-execution-identity-v2",
        "git_commit": "c" * 40,
        "git_tree": "d" * 40,
        "python_version": platform.python_version(),
        "platform": "test-platform",
        "dependency_versions": {
            name: (importlib.metadata.version("pypdf") if name == "pypdf" else "1.0")
            for name in sorted(REQUIRED_EXPERIMENT_DEPENDENCIES)
        },
        "installed_distribution_versions": {},
        "input_file_sha256": {
            path.relative_to(project).as_posix(): _sha(path) for path in input_paths
        },
    }
    canonical = json.dumps(
        unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return {
        **unsigned,
        "fingerprint_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def _rate(numerator: int, denominator: int) -> dict[str, object]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator,
    }


def _write_placeholder(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        path.write_text("metric,value\nx,0\n", encoding="utf-8")
    elif path.suffix == ".md":
        path.write_text("# Verified artifact\n", encoding="utf-8")
    else:
        path.write_text("{}", encoding="utf-8")


def _refresh_stage_and_completion(scenario: Path, stage: str) -> None:
    checkpoint = scenario / "checkpoints" / f"{stage}.json"
    existing_checkpoint = json.loads(checkpoint.read_text(encoding="utf-8"))
    scenario_manifest = json.loads(
        (scenario / "scenario_manifest.json").read_text(encoding="utf-8")
    )
    input_fingerprint = scenario_manifest.get("stage_input_fingerprints", {}).get(
        stage, "pending"
    )
    refreshed_checkpoint = {
        "status": "COMPLETE",
        "input_fingerprint": input_fingerprint,
        "output_hashes": _tree_hashes(scenario / stage),
    }
    if "result" in existing_checkpoint:
        refreshed_checkpoint["result"] = existing_checkpoint["result"]
    _write_json(checkpoint, refreshed_checkpoint)
    completion_path = scenario / "scenario_completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["stage_checkpoint_sha256"][stage] = _sha(checkpoint)
    _write_json(completion_path, completion)


def _write_scenario(output_root: Path, scenario_id: str, ordinal: int) -> None:
    scenario = output_root / scenario_id
    for name in ["generate", "features", "model", "report", "readiness", "checkpoints"]:
        (scenario / name).mkdir(parents=True, exist_ok=True)
    _write_json(
        scenario / "scenario_manifest.json",
        {
            "schema_version": "revision-orchestration-v2",
            "scenario": {
                "scenario_id": scenario_id,
                "seed": 202604 + ordinal,
                "n_patients": 50_000,
                "n_episodes": 150_000,
            },
            "stage_order": ["generate", "features", "model", "report", "readiness"],
            "stage_input_fingerprints": {
                stage: "pending"
                for stage in ["generate", "features", "model", "report", "readiness"]
            },
        },
    )
    for paths in REQUIRED_SCENARIO_ARTIFACT_PATHS.values():
        for relative in paths:
            path = scenario / relative
            if not path.exists():
                _write_placeholder(path)

    target_rate = 0.03
    if scenario_id == "rate_01_seed_202604":
        target_rate = 0.01
    elif scenario_id == "rate_05_seed_202604":
        target_rate = 0.05
    requested = int(target_rate * 100)
    inserted = 1
    final_claims = 101
    providers = min(requested, 2)
    reconciliation = {
        "target_requested_mutation_event_rate": target_rate,
        "requested_mutation_event_count": requested,
        "requested_mutation_event_denominator": 100,
        "requested_mutation_event_rate": _rate(requested, 100),
        "planned_mutation_event_count": requested,
        "successful_mutation_event_count": requested,
        "successful_mutation_event_rate": _rate(requested, 100),
        "unique_affected_clean_claim_count": requested - inserted,
        "inserted_claim_count": inserted,
        "clean_claim_count": 100,
        "final_claim_count": final_claims,
        "final_unique_labeled_claim_count": requested,
        "final_unique_labeled_claim_prevalence": _rate(requested, final_claims),
        "label_row_count": requested,
        "label_row_rate": _rate(requested, final_claims),
        "inserted_claim_prevalence": _rate(inserted, final_claims),
        "affected_provider_count": providers,
        "final_provider_count": 10,
        "provider_level_prevalence": _rate(providers, 10),
        "mutation_audit_row_count": requested,
        "observation_window_audit": {
            "configured_start_date": "2024-04-01",
            "configured_end_date": "2025-03-31",
            "clean_observed_start_date": "2024-04-01",
            "clean_observed_end_date": "2025-03-31",
            "final_claim_date_min": "2024-04-01",
            "final_claim_date_max": "2025-03-31",
            "out_of_window_counts": {
                key: 0 for key in sorted(OBSERVATION_WINDOW_AUDIT_KEYS)
            },
            "status": "PASS",
            "boundary_semantics": OBSERVATION_WINDOW_BOUNDARY_SEMANTICS,
        },
    }
    (scenario / "generate" / "generation_config.yaml").write_text(
        "start_date: '2024-04-01'\nend_date: '2025-03-31'\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        [{"claim_date": "2024-04-01"}, {"claim_date": "2025-03-31"}]
    ).to_csv(scenario / "generate" / "claims.csv", index=False)
    pd.DataFrame(
        [{"claim_date": "2024-04-01"}, {"claim_date": "2025-03-31"}]
    ).to_csv(
        scenario / "features" / "feature_mart_claim_level.csv",
        index=False,
    )
    injected = scenario / "generate" / "fraud_injected"
    pd.DataFrame(
        [{"claim_date": "2024-04-01"}, {"claim_date": "2025-03-31"}]
    ).to_csv(injected / "claims.csv", index=False)
    pd.DataFrame(
        [
            {
                "episode_start_date": "2024-04-01",
                "episode_end_date": "2024-04-01",
                "start_date": "2024-04-01",
                "end_date": "2024-04-01",
            },
            {
                "episode_start_date": "2025-03-31",
                "episode_end_date": "2025-03-31",
                "start_date": "2025-03-31",
                "end_date": "2025-03-31",
            },
        ]
    ).to_csv(injected / "episodes.csv", index=False)
    pd.DataFrame(
        [{"onset_date": "2024-04-01"}, {"onset_date": "2025-03-31"}]
    ).to_csv(injected / "claim_diagnoses.csv", index=False)
    pd.DataFrame(
        [{"service_date": "2024-04-01"}, {"service_date": "2025-03-31"}]
    ).to_csv(injected / "claim_procedures.csv", index=False)
    pd.DataFrame(
        [
            {"prescription_date": "2024-04-01"},
            {"prescription_date": "2025-03-31"},
        ]
    ).to_csv(injected / "claim_drugs.csv", index=False)
    pd.DataFrame(
        [
            {
                "admission_date": "2024-04-01",
                "discharge_date": "2024-04-01",
            },
            {
                "admission_date": "2025-03-31",
                "discharge_date": "2025-03-31",
            },
        ]
    ).to_csv(injected / "claim_dpc.csv", index=False)
    _write_json(
        scenario
        / "generate"
        / "fraud_injected"
        / "fraud_prevalence_reconciliation.json",
        reconciliation,
    )
    _write_json(
        scenario / "generate" / "manifest.json",
        {
            "run_id": f"generation-{ordinal}",
            "table_rows": {"claims": 100},
            "target_table_rows": {"claims": final_claims},
        },
    )
    _write_json(
        scenario / "generate" / "performance_report.json",
        {"total_runtime_seconds": 10 + ordinal},
    )
    pd.DataFrame(
        [
            {
                "pr_auc": 0.50 + ordinal / 100,
                "roc_auc": 0.70 + ordinal / 100,
                "brier_score": 0.10,
                "ece": 0.02,
            }
        ]
    ).to_csv(scenario / "model" / "metrics_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "k": 0.01,
                "precision_at_k": 0.4,
                "recall_at_k": 0.2,
                "fraud_amount_recovered_at_k": 1000 + ordinal,
            },
            {
                "k": 0.05,
                "precision_at_k": 0.3,
                "recall_at_k": 0.5,
                "fraud_amount_recovered_at_k": 2000 + ordinal,
            },
        ]
    ).to_csv(scenario / "model" / "top_k_metrics.csv", index=False)
    access = {
        "schema_version": "final-test-access-ledger-v2",
        "protocol_version": "v12_frozen_temporal",
        "access_limit": 1,
        "access_count": 1,
        "status": "FINAL_TEST_EVALUATED_ONCE",
        "evaluation_completed_at": "2026-07-16T00:00:00+00:00",
    }
    _write_json(scenario / "model" / "final_test_access.json", access)
    ledger = scenario / "checkpoints" / "final_test_access.json"
    _write_json(ledger, access)
    _write_json(
        scenario / "model" / "experiment_manifest.json",
        {
            "experiment_id": f"experiment-{ordinal}",
            "protocol_version": "v12_frozen_temporal",
            "final_test_access_count": 1,
            "final_test_evaluation_scope": "untouched_final_temporal_interval",
            "final_test_access_sha256": _sha(
                scenario / "model" / "final_test_access.json"
            ),
            "durable_final_test_ledger_file": str(ledger.resolve()),
            "durable_final_test_ledger_sha256": _sha(ledger),
        },
    )
    _write_json(
        scenario / "model" / "split_manifest.json",
        {
            "boundaries": {
                "train_end": "2024-09-30",
                "calibration_start": "2024-10-01",
                "calibration_end": "2024-12-31",
                "final_test_start": "2025-01-01",
                "final_test_end": "2025-03-31",
            }
        },
    )
    (scenario / "report" / "figure.png").write_bytes(b"png")

    if scenario_id == "primary_seed_202604":
        for name in [
            "patients.csv",
            "providers.csv",
            "provider_specialties.csv",
            "episodes.csv",
            "claims.csv",
            "claim_diagnoses.csv",
            "claim_procedures.csv",
            "claim_drugs.csv",
            "claim_dpc.csv",
        ]:
            clean_table = scenario / "generate" / name
            if not clean_table.exists():
                clean_table.write_text("id\n1\n", encoding="utf-8")
    if scenario_id == "marginal_comparator_seed_202604":
        primary = output_root / "primary_seed_202604"
        primary_generation = primary / "generate"
        tree = _tree_hashes(primary_generation)
        binding = {
            "scenario_id": "primary_seed_202604",
            "scenario_completion_sha256": _sha(primary / "scenario_completion.json"),
            "generate_checkpoint_sha256": _sha(
                primary / "checkpoints" / "generate.json"
            ),
            "generate_tree_sha256": hashlib.sha256(
                json.dumps(tree, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "clean_source_table_sha256": {
                name: _sha(primary_generation / name)
                for name in [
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
            },
        }
        _write_json(scenario / "generate" / "comparator_source_binding.json", binding)
        _write_json(
            scenario / "generate" / "marginal_generator_manifest.json",
            {
                "schema_version": "marginal-generator-v1",
                "comparator_name": "clinically_stratified_provider_permutation",
                "source_semantics": "valid clean synthetic run",
                "fraud_injected_during_comparator_build": False,
                "requires_same_downstream_fraud_and_ml_protocol": True,
                "primary_source_binding": binding,
            },
        )

    checkpoint_hashes = {}
    for stage in ["generate", "features", "model", "report", "readiness"]:
        checkpoint = scenario / "checkpoints" / f"{stage}.json"
        checkpoint_payload = {
            "status": "COMPLETE",
            "input_fingerprint": "pending",
            "output_hashes": _tree_hashes(scenario / stage),
        }
        if stage == "model":
            checkpoint_payload["result"] = {
                "observation_window_contract": {
                    "configured_start_date": "2024-04-01",
                    "configured_end_date": "2025-03-31",
                    "feature_mart_start_date": "2024-04-01",
                    "feature_mart_end_date": "2025-03-31",
                    "final_test_end_date": "2025-03-31",
                    "status": "PASS",
                }
            }
        elif stage == "readiness":
            checks = [
                {
                    "check": check,
                    "status": "PASS",
                    "severity": "critical",
                    "rows_failed": 0,
                }
                for check in sorted(OBSERVATION_WINDOW_READINESS_CHECKS)
            ]
            checks.append(
                {
                    "check": "ml_final_test_within_observation_window:claim_date",
                    "status": "PASS",
                    "severity": "critical",
                    "rows_failed": 0,
                }
            )
            checkpoint_payload["result"] = {
                "readiness_status": "PASS",
                "mode": "manuscript",
                "checks": checks,
            }
        _write_json(
            checkpoint,
            checkpoint_payload,
        )
        checkpoint_hashes[stage] = _sha(checkpoint)
    _write_json(
        scenario / "scenario_completion.json",
        {
            "scenario_id": scenario_id,
            "status": "COMPLETE",
            "stage_count": 5,
            "stages": ["generate", "features", "model", "report", "readiness"],
            "stage_checkpoint_sha256": checkpoint_hashes,
        },
    )


def _project_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, Path]]:
    project = tmp_path / "project"
    output = project / "outputs" / "revision-v12"
    output.mkdir(parents=True)
    for ordinal, scenario_id in enumerate(REQUIRED_V12_SCENARIO_IDS):
        _write_scenario(output, scenario_id, ordinal)

    aggregate = output / "aggregate_primary"
    aggregate.mkdir()
    aggregate_files = [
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
    ]
    for name in aggregate_files:
        if name == "multi_seed_summary.csv":
            pd.DataFrame(
                [
                    {
                        "metric": metric,
                        "n_seeds": 5,
                        "mean": mean,
                        "standard_deviation": 0.01,
                        "minimum": mean - 0.02,
                        "maximum": mean + 0.02,
                        "median": mean,
                    }
                    for metric, mean in [
                        ("pr_auc", 0.52),
                        ("roc_auc", 0.72),
                        ("brier_score", 0.10),
                        ("ece", 0.02),
                    ]
                ]
            ).to_csv(aggregate / name, index=False)
        elif name == "multi_seed_exclusions.csv":
            pd.DataFrame(columns=MULTI_SEED_EXCLUSION_COLUMNS).to_csv(
                aggregate / name,
                index=False,
            )
        else:
            (aggregate / name).write_text("metric,value\nx,0\n", encoding="utf-8")
    _write_json(
        aggregate / "multi_seed_manifest.json",
        {
            "schema_version": "multi-seed-aggregate-v3",
            "status": "COMPLETE",
            "required_seed_count": 5,
            "included_seed_count": 5,
            "excluded_seed_count": 0,
            "source_scenario_completion_sha256": {
                scenario_id: _sha(output / scenario_id / "scenario_completion.json")
                for scenario_id in REQUIRED_V12_SCENARIO_IDS[:5]
            },
            "artifact_sha256": {
                name: _sha(aggregate / name) for name in aggregate_files
            },
        },
    )
    _write_json(
        output / "orchestration_completion.json",
        {
            "status": "COMPLETE_ALL_REQUIRED_SCENARIOS",
            "missing_or_incomplete_required_scenarios": [],
        },
    )

    configs = project / "configs"
    configs.mkdir()
    for name in REQUIRED_V12_CONFIG_NAMES:
        content = "version: v12\n"
        if name == "manuscript_generation_v12.yaml":
            content += "start_date: '2024-04-01'\nend_date: '2025-03-31'\n"
        (configs / name).write_text(content, encoding="utf-8")
    for name in ["pyproject.toml", "requirements.txt", "requirements-dev.txt"]:
        (project / name).write_text(
            "verified dependency specification\n", encoding="utf-8"
        )
    identity = _execution_identity(project)
    _write_json(output / "execution_identity.json", identity)
    _write_json(
        output / "orchestration_plan.json",
        {
            "execution_fingerprint_sha256": identity["fingerprint_sha256"],
            "all_required_scenarios": list(REQUIRED_V12_SCENARIO_IDS),
        },
    )
    (project / "README.md").write_text("# Release\n", encoding="utf-8")
    limitations = project / "revision_work" / "known_limitations.md"
    limitations.parent.mkdir()
    limitations.write_text("# Known limitations\n", encoding="utf-8")
    manuscript = project / "jdsa_manuscript_v12_revision"
    manuscript.mkdir()
    response = project / "revision_response"
    response.mkdir()
    inputs = {
        "clean_manuscript_pdf": manuscript / "manuscript.pdf",
        "marked_manuscript_pdf": manuscript / "manuscript_marked.pdf",
        "reviewer_response_pdf": response / "response_to_reviewers.pdf",
        "readme": project / "README.md",
        "known_limitations": limitations,
    }
    for name in [
        "clean_manuscript_pdf",
        "marked_manuscript_pdf",
        "reviewer_response_pdf",
    ]:
        _write_test_pdf(inputs[name])
    inputs["manuscript_asset_manifest"] = _write_manuscript_asset_fixture(
        project,
        output,
        inputs,
        identity,
    )
    return project, output, inputs


def test_release_runbook_verifies_exact_identity_dependencies_and_asset_bytes():
    identity = {
        "git_commit": "a" * 40,
        "git_tree": "b" * 40,
        "fingerprint_sha256": "c" * 64,
        "python_version": "3.12.12",
        "installed_distribution_versions": {
            "pip": "26.1.1",
            "setuptools": "82.0.1",
            "wheel": "0.47.0",
        },
    }

    text = preparer._release_runbook_bytes(
        "revision-v12",
        execution_identity=identity,
    ).decode("utf-8")

    assert (
        'test "$(git -C "${PROJECT_ROOT}" rev-parse HEAD)" = "${EXPECTED_GIT_COMMIT}"'
    ) in text
    assert (
        'test "$(git -C "${PROJECT_ROOT}" rev-parse HEAD^{tree})" = '
        '"${EXPECTED_GIT_TREE}"'
    ) in text
    assert "status --porcelain=v1 --untracked-files=all" in text
    assert "requirements.txt requirements-dev.txt" in text
    assert "python -m pip install --requirement requirements-dev.txt" in text
    assert '"pip==26.1.1" "setuptools==82.0.1" "wheel==0.47.0"' in text
    assert "python -m pip install --no-build-isolation -e" in text
    assert "Declared dependency is not exactly pinned" in text
    assert "python -m ruff --version" in text
    assert text.count("scripts/collect_revision_test_evidence.py") == 2
    assert text.count('env PYTHONPATH="${PROJECT_ROOT}/src"') == 2
    assert text.count("--allow-incomplete-supporting-evidence") == 1
    assert "The second PDF-QA render intentionally reports `FAIL`" in text
    assert text.index("--verify-existing") < text.index(
        "python scripts/prepare_v12_manuscript_artifacts.py"
    )
    pin_verifier = text.split("python - <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    compile(pin_verifier, "<release-runbook-pin-verifier>", "exec")


def test_preparer_generates_run_bound_artifacts_and_complete_release_registry(tmp_path):
    project, output, inputs = _project_fixture(tmp_path)
    assert (
        preparer.main(
            [
                "--project-root",
                str(project),
                "--output-root",
                str(output),
                "--revision-id",
                "revision-v12",
                "--clean-manuscript-pdf",
                str(inputs["clean_manuscript_pdf"]),
                "--marked-manuscript-pdf",
                str(inputs["marked_manuscript_pdf"]),
                "--reviewer-response-pdf",
                str(inputs["reviewer_response_pdf"]),
                "--readme",
                str(inputs["readme"]),
                "--known-limitations",
                str(inputs["known_limitations"]),
                "--manuscript-asset-manifest",
                str(inputs["manuscript_asset_manifest"]),
            ]
        )
        == 0
    )

    manuscript_dir = output / "manuscript_artifacts"
    registry_path = manuscript_dir / "artifact_registry.json"
    assert registry_path == manuscript_dir / "artifact_registry.json"
    sensitivity = pd.read_csv(manuscript_dir / "sensitivity_results.csv")
    assert sensitivity["scenario_id"].tolist() == [
        "primary_seed_202604",
        "rate_01_seed_202604",
        "rate_05_seed_202604",
        "composition_longitudinal_challenge_seed_202604",
    ]
    assert {
        "requested_mutation_event_count",
        "final_unique_labeled_claim_prevalence",
        "provider_level_prevalence",
        "pr_auc",
        "precision_at_1pct",
        "fraud_amount_recovered_at_1pct",
    }.issubset(sensitivity.columns)
    comparator = pd.read_csv(manuscript_dir / "comparator_results.csv")
    assert comparator["scenario_id"].tolist() == [
        "primary_seed_202604",
        "marginal_comparator_seed_202604",
    ]
    provenance = json.loads(
        (manuscript_dir / "artifact_provenance.json").read_text(encoding="utf-8")
    )
    assert (
        provenance["derived_artifacts"]["manuscript_artifacts/sensitivity_results.csv"][
            "scenario_ids"
        ]
        == sensitivity["scenario_id"].tolist()
    )
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert {record["artifact_kind"] for record in registry["artifacts"]} == (
        REQUIRED_MANUSCRIPT_ARTIFACT_KINDS
    )

    result = build_manuscript_revision_release_twice(
        project,
        output,
        registry_path,
        project / "release",
        project / "release.zip",
        revision_id="revision-v12",
    )
    assert result["archive_validation"]["status"] == "PASS"
    assert result["double_build_verification"]["byte_identical"] is True


def test_preparer_refuses_missing_metric_without_fabricating_outputs(tmp_path):
    project, output, inputs = _project_fixture(tmp_path)
    scenario = output / "rate_01_seed_202604"
    pd.DataFrame([{"pr_auc": 0.51, "roc_auc": 0.71, "brier_score": 0.10}]).to_csv(
        scenario / "model" / "metrics_summary.csv", index=False
    )
    _refresh_stage_and_completion(scenario, "model")

    with pytest.raises(ValueError, match="Required CSV metric ece is missing"):
        preparer.prepare_manuscript_artifacts(
            project,
            output,
            revision_id="revision-v12",
            **inputs,
        )
    assert not (output / "manuscript_artifacts").exists()


def test_preparer_refuses_incomplete_orchestration_before_writing(tmp_path):
    project, output, inputs = _project_fixture(tmp_path)
    _write_json(
        output / "orchestration_completion.json",
        {
            "status": "COMPLETE_SELECTED_SCOPE_ONLY",
            "missing_or_incomplete_required_scenarios": ["primary_seed_202608"],
        },
    )
    with pytest.raises(ValueError, match="not complete for all required scenarios"):
        preparer.prepare_manuscript_artifacts(
            project,
            output,
            revision_id="revision-v12",
            **inputs,
        )
    assert not (output / "manuscript_artifacts").exists()
