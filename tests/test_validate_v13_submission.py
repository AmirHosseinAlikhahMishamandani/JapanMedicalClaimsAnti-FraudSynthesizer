from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

from pypdf import PdfWriter
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_v13_submission.py"
SPEC = importlib.util.spec_from_file_location("validate_v13_submission", SCRIPT)
assert SPEC and SPEC.loader
qa = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = qa
SPEC.loader.exec_module(qa)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as handle:
        writer.write(handle)


def _asset_manifest(asset_root: Path) -> Path:
    generated = {}
    for path in sorted(asset_root.rglob("*")):
        if not path.is_file() or path.name == "v13_manuscript_asset_manifest.json":
            continue
        relative = path.relative_to(asset_root).as_posix()
        if relative in {
            "manuscript.tex",
            "manuscript_marked.tex",
            "manuscript.pdf",
            "manuscript_marked.pdf",
            "references.bib",
        }:
            continue
        generated[relative] = {
            "sha256": _sha(path),
            "size_bytes": path.stat().st_size,
        }
    manifest = asset_root / "v13_manuscript_asset_manifest.json"
    _write_json(
        manifest,
        {
            "schema_version": qa.ASSET_MANIFEST_SCHEMA,
            "validation_status": "PASS",
            "historical_aggregate_run_id": "ten-scenario-corrected-fixture",
            "primary_diagnostic_run_ids": {"combined_run_id": "historical-fixture"},
            "confirmatory_run_ids": {"combined_run_id": "confirmatory-fixture"},
            "confirmatory_seed": 202611,
            "selection_metric": "fraud_amount_recovered_at_1pct",
            "selection_metric_unit": "JPY",
            "pr_auc_definition": qa.PR_AUC_DEFINITION,
            "raw_row_level_data_included": False,
            "confidential_or_real_claim_data_included": False,
            "source_artifacts": {
                "historical_manifest": {"sha256": "1" * 64},
                "confirmatory_manifest": {"sha256": "2" * 64},
            },
            "figures": [
                {
                    "asset_id": "Fig2_model_comparison",
                    "figure_id": "Fig2_model_comparison",
                    "source_csv_path": (
                        "figures/source_data/Fig2_model_comparison_source.csv"
                    ),
                    "source_csv_sha256": generated[
                        "figures/source_data/Fig2_model_comparison_source.csv"
                    ]["sha256"],
                    "png_path": "figures/Fig2_model_comparison.png",
                    "pdf_path": "figures/Fig2_model_comparison.pdf",
                    "png_sha256": generated["figures/Fig2_model_comparison.png"][
                        "sha256"
                    ],
                    "pdf_sha256": generated["figures/Fig2_model_comparison.pdf"][
                        "sha256"
                    ],
                    "plot_function": "_plot_development",
                    "generation_script": ("scripts/generate_v13_manuscript_assets.py"),
                    "generation_argv": ["python", "fixture-generator"],
                    "run_ids": {"combined_run_id": "confirmatory-fixture"},
                    "source_artifact_sha256": {"source.csv": "3" * 64},
                }
            ],
            "tables": [
                {
                    "asset_id": "Table4_temporal_model_evaluation",
                    "source_csv_path": (
                        "tables/source_data/Table4_temporal_model_evaluation_source.csv"
                    ),
                    "source_csv_sha256": generated[
                        "tables/source_data/Table4_temporal_model_evaluation_source.csv"
                    ]["sha256"],
                    "tex_path": "tables/Table4_temporal_model_evaluation.tex",
                    "tex_sha256": generated[
                        "tables/Table4_temporal_model_evaluation.tex"
                    ]["sha256"],
                    "render_function": "_confirmatory_tex",
                    "generation_script": ("scripts/generate_v13_manuscript_assets.py"),
                    "generation_argv": ["python", "fixture-generator"],
                    "run_ids": {"combined_run_id": "confirmatory-fixture"},
                    "source_artifact_sha256": {"source.csv": "3" * 64},
                }
            ],
            "regeneration_map": {
                "Fig2_model_comparison": {
                    "asset_type": "figure",
                    "generation_script": ("scripts/generate_v13_manuscript_assets.py"),
                    "function": "_plot_development",
                    "source_csv_path": (
                        "figures/source_data/Fig2_model_comparison_source.csv"
                    ),
                    "output_paths": [
                        "figures/Fig2_model_comparison.png",
                        "figures/Fig2_model_comparison.pdf",
                    ],
                    "generation_argv": ["python", "fixture-generator"],
                },
                "Table4_temporal_model_evaluation": {
                    "asset_type": "table",
                    "generation_script": ("scripts/generate_v13_manuscript_assets.py"),
                    "function": "_confirmatory_tex",
                    "source_csv_path": (
                        "tables/source_data/Table4_temporal_model_evaluation_source.csv"
                    ),
                    "output_paths": ["tables/Table4_temporal_model_evaluation.tex"],
                    "generation_argv": ["python", "fixture-generator"],
                },
            },
            "source_to_asset_map": {},
            "historical_manifest_sha256": "4" * 64,
            "v13_overlay_manifest_sha256": "5" * 64,
            "stale_revision_semantics_present": False,
            "generated_files": generated,
        },
    )
    return manifest


def _command_record(
    *,
    project: Path,
    sequence: int,
    name: str,
    log_text: str,
    argv: list[str],
    produced_outputs: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    log = project / "revision_work" / "evidence" / "logs" / f"{sequence:02d}_{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(log_text, encoding="utf-8")
    is_pytest = qa._is_pytest_argv(argv)
    return {
        "sequence": sequence,
        "name": name,
        "argv": argv,
        "exit_code": 0,
        "execution_error": None,
        "semantic_status": "PASS",
        "status": "PASS",
        "pytest_outcome": qa._pytest_outcome(log_text) if is_pytest else None,
        "pytest_skip_inventory": (
            qa._pytest_skip_inventory(log_text) if is_pytest else None
        ),
        "warning_inventory": qa._warning_inventory(log_text),
        "log_project_relative": log.relative_to(project).as_posix(),
        "log_sha256": _sha(log),
        "log_size_bytes": log.stat().st_size,
        "produced_outputs": produced_outputs or [],
        "started_at_unix_ns": 1,
        "completed_at_unix_ns": 2,
    }


def _fixture_project(tmp_path: Path) -> dict[str, object]:
    project = tmp_path
    manuscript = project / "jdsa_manuscript_v13_final"
    response = project / "revision_response_v13"
    submission = project / "submission_ready_v13"
    manuscript.mkdir()
    response.mkdir()
    submission.mkdir()
    tests_dir = project / "tests"
    tests_dir.mkdir()
    (project / ".gitignore").write_text(
        "\n".join(
            [
                "jdsa_manuscript_v13_final/",
                "revision_response_v13/",
                "submission_ready_v13/",
                "submission_ready_v13_BUILD_RECEIPT.json",
                "revision_work/",
                "scripts/",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (tests_dir / "test_v12_fixture.py").write_text(
        "def test_v12_fixture(): pass\n",
        encoding="utf-8",
    )
    (tests_dir / "test_v13_fixture.py").write_text(
        "def test_v13_fixture(): pass\n",
        encoding="utf-8",
    )

    current_commit = "a" * 40
    current_hash = "b" * 64
    release_url = (
        "https://github.com/example/project/releases/tag/"
        "jdsa-404d6841-v13-confirmatory-202611-test"
    )
    artifact_path = "outputs/revision_runs/v13-confirmatory-202611-test"
    shared_provenance = (
        f"Current seed 202611. Commit {current_commit}. "
        f"Protocol SHA-256 {current_hash}. "
        f"Release <{release_url}>. Artifact {artifact_path}.\n"
    )
    manuscript_source = (
        "\\documentclass{article}\n"
        "\\usepackage{graphicx}\n"
        "\\begin{document}\n"
        f"{shared_provenance}"
        "\\section{Result}\\label{sec:result}\n"
        "The result in Section~\\ref{sec:result} follows prior work~\\cite{valid}.\n"
        "\\input{tables/Table4_temporal_model_evaluation.tex}\n"
        "\\includegraphics{figures/Fig2_model_comparison.pdf}\n"
        "\\bibliographystyle{plain}\n"
        "\\bibliography{references}\n"
        "\\end{document}\n"
    )
    (manuscript / "manuscript.tex").write_text(
        manuscript_source,
        encoding="utf-8",
    )
    (manuscript / "manuscript_marked.tex").write_text(
        manuscript_source,
        encoding="utf-8",
    )
    (manuscript / "references.bib").write_text(
        (
            "@article{valid,\n"
            "  title={A Valid Reference},\n"
            "  doi={10.1000/example},\n"
            "  author={Author, A.},\n"
            "  year={2024}\n"
            "}\n"
        ),
        encoding="utf-8",
    )
    table = manuscript / "tables" / "Table4_temporal_model_evaluation.tex"
    table.parent.mkdir()
    table.write_text(
        "\\begin{tabular}{lr}Metric & Value \\\\\\end{tabular}\n",
        encoding="utf-8",
    )
    table_source = (
        manuscript
        / "tables"
        / "source_data"
        / "Table4_temporal_model_evaluation_source.csv"
    )
    table_source.parent.mkdir()
    table_source.write_text("metric,value\npr_auc,0.42\n", encoding="utf-8")
    figure = manuscript / "figures" / "Fig2_model_comparison.pdf"
    _write_pdf(figure)
    figure_png = figure.with_suffix(".png")
    figure_png.write_bytes(b"fixture-png")
    figure_source = (
        manuscript / "figures" / "source_data" / "Fig2_model_comparison_source.csv"
    )
    figure_source.parent.mkdir()
    figure_source.write_text("model,value\nmodel-a,0.42\n", encoding="utf-8")
    for name in ("manuscript.pdf", "manuscript_marked.pdf"):
        _write_pdf(manuscript / name)
    response_source = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        f"{shared_provenance}"
        "The withdrawn seed-202609 result is superseded audit evidence only.\n"
        "\\end{document}\n"
    )
    (response / "response_to_reviewers.tex").write_text(
        response_source,
        encoding="utf-8",
    )
    _write_pdf(response / "response_to_reviewers.pdf")
    scripts_dir = project / "scripts"
    scripts_dir.mkdir()
    for name in (
        "generate_v12_manuscript_assets.py",
        "generate_v13_manuscript_assets.py",
    ):
        (scripts_dir / name).write_text(
            "from pathlib import Path\n",
            encoding="utf-8",
        )
    manifest = _asset_manifest(manuscript)

    document_outputs = {
        "compile_clean_manuscript": (
            manuscript / "manuscript.tex",
            manuscript / "manuscript.pdf",
        ),
        "compile_marked_manuscript": (
            manuscript / "manuscript_marked.tex",
            manuscript / "manuscript_marked.pdf",
        ),
        "compile_reviewer_response": (
            response / "response_to_reviewers.tex",
            response / "response_to_reviewers.pdf",
        ),
    }
    commands: list[dict[str, object]] = []
    expected_commands = {
        command.name: list(command.argv)
        for command in qa.required_v13_commands(
            project_root=project,
            manuscript_dir=manuscript,
            response_dir=response,
        )
    }
    for sequence, name in enumerate(qa.REQUIRED_TEST_COMMANDS, start=1):
        produced: list[dict[str, object]] = []
        argv = expected_commands[name]
        log_text = "3 passed in 0.01s\n"
        if name == "repository_quality_checks":
            log_text = "Quality checks passed\n"
        elif name == "ruff_static_checks":
            log_text = "All checks passed!\n"
        elif name in document_outputs:
            source, pdf = document_outputs[name]
            log_text = "Compilation completed without warnings\n"
            tex_log = source.with_suffix(".log")
            tex_log.write_text(
                "Tectonic compilation completed with all references resolved.\n",
                encoding="utf-8",
            )
            produced = [
                {
                    "project_relative": pdf.relative_to(project).as_posix(),
                    "sha256": _sha(pdf),
                    "size_bytes": pdf.stat().st_size,
                    "page_count": 1,
                    "kind": "compiled_pdf",
                    "created_after_clean_start": True,
                },
                {
                    "project_relative": tex_log.relative_to(project).as_posix(),
                    "sha256": _sha(tex_log),
                    "size_bytes": tex_log.stat().st_size,
                    "kind": "tectonic_tex_log",
                    "created_after_clean_start": True,
                },
            ]
        commands.append(
            _command_record(
                project=project,
                sequence=sequence,
                name=name,
                log_text=log_text,
                argv=argv,
                produced_outputs=produced,
            )
        )
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    subprocess.run(
        ["git", "config", "user.email", "qa-fixture@example.invalid"],
        cwd=project,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "QA Fixture"],
        cwd=project,
        check=True,
    )
    subprocess.run(["git", "add", ".gitignore", "tests"], cwd=project, check=True)
    subprocess.run(
        ["git", "commit", "-qm", "fixture repository state"],
        cwd=project,
        check=True,
    )
    repository_snapshot = qa._repository_snapshot(project)
    evidence = (
        project / "revision_work" / "evidence" / "v13_submission_test_evidence.json"
    )
    source_snapshot = qa._source_tree_snapshot(project, manuscript, response)
    source_tree_sha = hashlib.sha256(
        json.dumps(
            source_snapshot,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    _write_json(
        evidence,
        {
            "schema_version": qa.TEST_EVIDENCE_SCHEMA,
            "profile": "required_v13_submission_checks",
            "collection_complete": True,
            "all_commands_succeeded": True,
            "status": "PASS",
            "command_count": len(commands),
            "commands": commands,
            "exact_required_profile": True,
            "source_inputs_unchanged": True,
            "source_input_files": source_snapshot,
            "source_input_tree_sha256": source_tree_sha,
            "repository_state_unchanged": True,
            "repository_snapshot": repository_snapshot,
            "repository_snapshot_sha256": qa._records_sha256(repository_snapshot),
            "command_chain_sha256": qa._records_sha256(commands),
            "toolchain": {
                "python": "fixture",
                "pytest": "fixture",
                "ruff": "fixture",
                "tectonic": "fixture",
            },
        },
    )
    evidence_sha = _sha(evidence)
    evidence_token = f"Test evidence SHA-256: {evidence_sha}"
    reporting_tokens = []
    for command in commands:
        log = project / str(command["log_project_relative"])
        outcome = (
            qa._pytest_outcome(log.read_text(encoding="utf-8"))
            if qa._is_pytest_argv(command["argv"])
            else None
        )
        reporting_tokens.append(qa._reporting_token(str(command["name"]), 0, outcome))
    reporting_text = (
        f"{shared_provenance}{evidence_token}\n" + "\n".join(reporting_tokens) + "\n"
    )
    upload = submission / "UPLOAD_GUIDE.md"
    readiness = submission / "FINAL_SUBMISSION_READINESS_REPORT.md"
    upload.write_text(reporting_text, encoding="utf-8")
    readiness.write_text(reporting_text, encoding="utf-8")
    (submission / "01_Manuscript_Revised_Clean.pdf").write_bytes(
        (manuscript / "manuscript.pdf").read_bytes()
    )

    scan_files = [
        "jdsa_manuscript_v13_final/manuscript.tex",
        "jdsa_manuscript_v13_final/manuscript_marked.tex",
        "revision_response_v13/response_to_reviewers.tex",
        "submission_ready_v13/UPLOAD_GUIDE.md",
        "submission_ready_v13/FINAL_SUBMISSION_READINESS_REPORT.md",
    ]
    policy = project / "revision_work" / "v13_qa_policy.json"
    _write_json(
        policy,
        {
            "schema_version": qa.POLICY_SCHEMA,
            "current_confirmatory_seed": 202611,
            "allowed_commit_ids": [current_commit],
            "allowed_sha256": [current_hash, evidence_sha],
            "allowed_urls": [release_url],
            "allowed_artifact_path_prefixes": [artifact_path],
            "forbidden_literals": [
                "obsolete-principal-result",
                "preregistered",
            ],
            "superseded_seed_context_patterns": [
                r"withdrawn\s+seed-202609",
            ],
            "scan_files": scan_files,
            "required_occurrences": {
                "202611": scan_files,
                current_commit: [
                    "submission_ready_v13/UPLOAD_GUIDE.md",
                    "submission_ready_v13/FINAL_SUBMISSION_READINESS_REPORT.md",
                ],
                release_url: [
                    "submission_ready_v13/UPLOAD_GUIDE.md",
                    "submission_ready_v13/FINAL_SUBMISSION_READINESS_REPORT.md",
                ],
            },
            "required_test_command_names": list(qa.REQUIRED_TEST_COMMANDS),
            "test_reporting_files": [
                "submission_ready_v13/UPLOAD_GUIDE.md",
                "submission_ready_v13/FINAL_SUBMISSION_READINESS_REPORT.md",
            ],
        },
    )
    release_spec = project / "revision_work" / "v13_release_spec.json"
    _write_json(release_spec, {"fixture": True})
    return {
        "project": project,
        "manuscript": manuscript,
        "response": response,
        "submission": submission,
        "manifest": manifest,
        "evidence": evidence,
        "policy": policy,
        "release_spec": release_spec,
    }


def _fake_pdf_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        qa,
        "_pdfinfo_page_count",
        lambda _executable, path: len(PdfWriterFixture(path)),
    )

    def render(
        _executable: str,
        _source: Path,
        destination: Path,
        *,
        page_number: int,
        dpi: int,
    ) -> tuple[int, int]:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(f"render-page={page_number};dpi={dpi}".encode())
        return (100, 200)

    monkeypatch.setattr(qa, "_render_page", render)
    monkeypatch.setattr(qa, "_tool_version", lambda _argv: "fixture-tool 1")


class PdfWriterFixture:
    """Tiny adapter used by the fake pdfinfo count."""

    def __init__(self, path: Path) -> None:
        from pypdf import PdfReader

        self._count = len(PdfReader(path, strict=True).pages)

    def __len__(self) -> int:
        return self._count


def _validate(
    fixture: dict[str, object],
    *,
    visual_attestation: Path | None,
) -> dict[str, object]:
    project = fixture["project"]
    assert isinstance(project, Path)
    return qa.validate_v13_submission(
        project_root=project,
        manuscript_dir=fixture["manuscript"],
        response_dir=fixture["response"],
        asset_root=fixture["manuscript"],
        asset_manifest=fixture["manifest"],
        test_evidence=fixture["evidence"],
        provenance_policy=fixture["policy"],
        release_spec=fixture["release_spec"],
        output_dir=project / "revision_work" / "qa",
        visual_attestation=visual_attestation,
        pdfinfo_executable="fixture-pdfinfo",
        pdftoppm_executable="fixture-pdftoppm",
    )


def test_v13_validator_is_fail_closed_until_exact_visual_attestation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _fixture_project(tmp_path)
    _fake_pdf_tools(monkeypatch)
    monkeypatch.setattr(
        qa,
        "_validate_asset_manifest",
        lambda **_kwargs: {
            "status": "PASS",
            "errors": [],
            "generated_files": {},
            "table_to_source": {},
            "figure_to_source": {},
            "source_tree": {
                "sha256": "1" * 64,
                "file_count": 1,
                "files": {
                    "fixture": {
                        "sha256": "1" * 64,
                        "size_bytes": 1,
                    }
                },
            },
            "experiment_source_reconciliation": {"status": "PASS"},
        },
    )
    monkeypatch.setattr(
        qa,
        "_validate_published_release",
        lambda **_kwargs: {
            "status": "PASS",
            "published": True,
            "verified": True,
            "github_release_verification_status": "PASS",
            "zip_sha256": "2" * 64,
            "receipt_sha256": "3" * 64,
            "v13_inventory_sha256": "4" * 64,
            "confirmatory_manifest_sha256": "5" * 64,
            "historical_aggregate_manifest_sha256": "6" * 64,
            "post_execution_change_audit_sha256": "7" * 64,
            "post_execution_change_audit": {
                "status": "PASS",
                "evaluation_affecting_path_changed": False,
                "audit_payload_sha256": "7" * 64,
            },
            "repository_identity": {
                "remote_branch_reachability": "PASS",
                "manuscript_response_git_exclusion": "PASS",
            },
        },
    )
    monkeypatch.setattr(
        qa,
        "_bind_asset_sources_to_published_release",
        lambda **_kwargs: None,
    )
    policy = json.loads(
        Path(fixture["policy"]).read_text(encoding="utf-8")
    )
    monkeypatch.setattr(
        qa,
        "_derived_provenance_allowlists",
        lambda **_kwargs: {
            key: policy[key]
            for key in (
                "allowed_commit_ids",
                "allowed_sha256",
                "allowed_urls",
                "allowed_artifact_path_prefixes",
            )
        },
    )

    first = _validate(fixture, visual_attestation=None)

    assert first["status"] == "FAIL"
    assert first["gates"] == {
        "repository_bound_test_evidence": True,
        "latex_citation_reference_closure": True,
        "placeholder_scan": True,
        "provenance_stale_value_scan": True,
        "asset_numeric_and_figure_reconciliation": True,
        "published_release_verification": True,
        "pdf_render_and_manual_visual_attestation": False,
    }
    expected = first["pdf_qa"]["visual_inspection_attestation"]["missing_records"]
    attestation = (
        tmp_path / "revision_work" / "qa" / "visual_inspection_attestation.json"
    )
    inspected_pages = [
        {
            **identity,
            "reviewed_at_utc": f"2026-07-23T00:00:{index:02d}Z",
            "visual_status": "PASS",
            "checklist": {key: True for key in sorted(qa.VISUAL_CHECKLIST_KEYS)},
            "observations": (
                f"Page {index} was manually reviewed; all text and visual elements "
                "are legible and correctly positioned."
            ),
        }
        for index, identity in enumerate(expected, start=1)
    ]
    _write_json(
        attestation,
        {
            "schema_version": qa.VISUAL_ATTESTATION_SCHEMA,
            "inspection_completed": True,
            "inspector": "Human QA reviewer",
            "inspector_type": "human",
            "inspection_method": "manual_page_by_page_render_review_at_100_percent",
            "manual_review_declaration": (
                "I manually inspected every listed rendered page at 100% zoom and "
                "recorded the page-specific observations below."
            ),
            "inspection_started_at_utc": "2026-07-23T00:00:00Z",
            "inspection_completed_at_utc": "2026-07-23T00:10:00Z",
            "defects_found": [],
            "inspected_pages": inspected_pages,
        },
    )

    second = _validate(fixture, visual_attestation=attestation)

    assert second["status"] == "PASS"
    assert all(second["gates"].values())
    assert second["pdf_qa"]["every_page_rendered"] is True
    assert second["pdf_qa"]["visual_inspection_attestation"]["status"] == "PASS"
    assert second["definition_of_done"]["17"]["status"] == "PASS"
    assert (
        second["definition_of_done"]["17"]["details"]["summary"]
        == (
            "Execution provenance is preserved, the exact audited descendant "
            "diff contains no evaluation-affecting path, and the public "
            "repository is clean."
        )
    )
    assert set(second["definition_of_done"]) == {
        str(item_id) for item_id in range(1, 52)
    }
    assert {
        item_id
        for item_id, record in second["definition_of_done"].items()
        if record["status"] == "DEFERRED"
    } == {"42", "43", "44", "45", "51"}
    assert len(
        {
            record["evidence_sha256"]
            for record in second["definition_of_done"].values()
        }
    ) == 51


def test_asset_reconciliation_fails_after_source_csv_tamper(tmp_path: Path) -> None:
    fixture = _fixture_project(tmp_path)
    manuscript = fixture["manuscript"]
    assert isinstance(manuscript, Path)
    asset_root = tmp_path / "revision_work" / "generated_assets"
    shutil.copytree(manuscript, asset_root)
    source = (
        manuscript
        / "tables"
        / "source_data"
        / "Table4_temporal_model_evaluation_source.csv"
    )
    source.write_text("metric,value\npr_auc,0.99\n", encoding="utf-8")

    result = qa._validate_asset_manifest(
        manifest_path=asset_root / "v13_manuscript_asset_manifest.json",
        asset_root=asset_root,
        clean_source=manuscript / "manuscript.tex",
        marked_source=manuscript / "manuscript_marked.tex",
        project_root=tmp_path,
    )

    assert result["status"] == "FAIL"
    assert any("lacks manifest-bound source CSV" in error for error in result["errors"])


def test_asset_reconciliation_rejects_rehashed_numerically_inconsistent_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _fixture_project(tmp_path)
    manuscript = fixture["manuscript"]
    manifest_path = fixture["manifest"]
    assert isinstance(manuscript, Path)
    assert isinstance(manifest_path, Path)
    table = manuscript / "tables" / "Table4_temporal_model_evaluation.tex"
    source = (
        manuscript
        / "tables"
        / "source_data"
        / "Table4_temporal_model_evaluation_source.csv"
    )
    table.write_text("deliberately inconsistent rendered value\n", encoding="utf-8")
    source.write_text("metric,value\npr_auc,0.25\n", encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, path in (
        ("tables/Table4_temporal_model_evaluation.tex", table),
        (
            "tables/source_data/Table4_temporal_model_evaluation_source.csv",
            source,
        ),
    ):
        manifest["generated_files"][relative] = {
            "sha256": _sha(path),
            "size_bytes": path.stat().st_size,
        }
    _write_json(manifest_path, manifest)

    class FakePandas:
        @staticmethod
        def read_csv(
            path: Path,
            *,
            keep_default_na: bool = True,
        ) -> Path:
            assert keep_default_na is False
            return path

    def fake_plot(_frame: object, png: Path, pdf: Path) -> None:
        png.write_bytes((manuscript / "figures/Fig2_model_comparison.png").read_bytes())
        pdf.write_bytes((manuscript / "figures/Fig2_model_comparison.pdf").read_bytes())

    fake_generator = SimpleNamespace(
        pd=FakePandas(),
        _confirmatory_tex=lambda _frame: "expected regenerated table\n",
        _plot_development=fake_plot,
    )
    monkeypatch.setattr(
        qa,
        "_load_script_module",
        lambda _path, _name: fake_generator,
    )

    result = qa._validate_asset_manifest(
        manifest_path=manifest_path,
        asset_root=manuscript,
        clean_source=manuscript / "manuscript.tex",
        marked_source=manuscript / "manuscript_marked.tex",
        project_root=tmp_path,
    )

    assert result["status"] == "FAIL"
    assert any(
        "does not numerically reconcile with source CSV" in error
        for error in result["errors"]
    )


def test_table_regeneration_preserves_intentional_blank_cells(
    tmp_path: Path,
) -> None:
    source = tmp_path / "table_source.csv"
    source.write_text("label,delta\nrow,\n", encoding="utf-8")

    generator = SimpleNamespace(
        pd=__import__("pandas"),
        _render=lambda frame: (
            "blank preserved"
            if frame.loc[0, "delta"] == ""
            else "blank converted"
        ),
    )

    assert (
        qa._regenerate_table(
            generator=generator,
            function_name="_render",
            source_csv=source,
        )
        == "blank preserved"
    )


def test_experiment_reconciliation_rejects_fabricated_rehashed_source_csv(
    tmp_path: Path,
) -> None:
    roots = {key: tmp_path / "source_roots" / key for key in qa.SOURCE_ROOT_KEYS}
    for path in roots.values():
        path.mkdir(parents=True)
    v12_run_ids = {
        "scenario-a": {
            "generation_run_id": "generation-a",
            "model_experiment_id": "experiment-a",
            "combined_run_id": "generation-a:experiment-a",
        }
    }
    diagnostic_run_ids = {
        "generation_run_id": "diagnostic-generation",
        "model_experiment_id": "diagnostic-experiment",
        "combined_run_id": "diagnostic-generation:diagnostic-experiment",
    }
    confirmatory_run_ids = {
        "generation_run_id": "confirmatory-generation",
        "model_experiment_id": "confirmatory-experiment",
        "combined_run_id": "confirmatory-generation:confirmatory-experiment",
    }
    aggregate_run_id = "ten-scenario-corrected-fixture"
    overlay_run_ids = {
        "historical_aggregate_run_id": aggregate_run_id,
        "primary_diagnostic_combined_run_id": diagnostic_run_ids["combined_run_id"],
        "confirmatory_combined_run_id": confirmatory_run_ids["combined_run_id"],
    }
    completion = roots["v12_historical_run"] / "scenario-a/scenario_completion.json"
    reuse = (
        roots["v12_historical_run"]
        / "scenario-a/generate/historical_generation_reuse_manifest.json"
    )
    dependency = roots["v12_historical_run"] / "scenario-a/report/source-input.csv"
    context_file = roots["v12_historical_run"] / "execution_identity.json"
    for path, text in (
        (completion, "{}\n"),
        (reuse, "{}\n"),
        (dependency, "metric,value\nx,1\n"),
        (context_file, "{}\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    diagnostic_source_keys = sorted(
        {
            source_key
            for asset_id, source_keys in qa.V13_SOURCE_ARTIFACT_KEYS.items()
            if qa.EXPECTED_ASSET_SOURCE_ROOTS[asset_id] == "primary_diagnostic_scenario"
            for source_key in source_keys
        }
    )
    confirmatory_source_keys = sorted(
        {
            source_key
            for asset_id, source_keys in qa.V13_SOURCE_ARTIFACT_KEYS.items()
            if qa.EXPECTED_ASSET_SOURCE_ROOTS[asset_id] == "confirmatory_scenario"
            for source_key in source_keys
        }
    )
    confirmatory_source_run_paths = {
        source_key: f"model/{source_key}" for source_key in confirmatory_source_keys
    }
    diagnostic_source_hashes = {}
    for index, relative in enumerate(diagnostic_source_keys):
        path = roots["primary_diagnostic_scenario"] / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"diagnostic_source,{index}\n",
            encoding="utf-8",
        )
        diagnostic_source_hashes[relative] = _sha(path)
    confirmatory_source_hashes = {}
    for index, alias in enumerate(confirmatory_source_keys):
        path = roots["confirmatory_scenario"] / confirmatory_source_run_paths[alias]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"confirmatory_source,{index}\n",
            encoding="utf-8",
        )
        confirmatory_source_hashes[alias] = _sha(path)
    historical_public = roots["v13_historical_aggregate"] / "historical.csv"
    historical_public.write_text("metric,value\nx,4\n", encoding="utf-8")
    confirmatory_public = roots["confirmatory_public_evidence"] / "confirmatory.csv"
    confirmatory_public.write_text("metric,value\nx,5\n", encoding="utf-8")

    artifact_payloads = {
        "historical_asset_manifest": {
            "schema_version": "manuscript-assets-v1",
            "execution_fingerprint_sha256": "f" * 64,
            "code_commit": "c" * 40,
            "required_scenario_ids": ["scenario-a"],
            "run_ids": v12_run_ids,
        },
        "overlay_manifest": {
            "schema_version": qa.ASSET_MANIFEST_SCHEMA,
            "validation_status": "PASS",
            "historical_aggregate_run_id": aggregate_run_id,
            "primary_diagnostic_run_ids": diagnostic_run_ids,
            "confirmatory_run_ids": confirmatory_run_ids,
        },
        "historical_aggregate_manifest": {
            "schema_version": qa.HISTORICAL_AGGREGATE_SCHEMA,
            "pr_auc_definition": qa.PR_AUC_DEFINITION,
            "summary_count_field": "n_scenarios",
            "aggregate_run_id": aggregate_run_id,
            "primary_diagnostic_run_ids": diagnostic_run_ids,
            "source_scenario_completion_sha256": {"scenario-a": _sha(completion)},
            "source_generation_reuse_manifest_sha256": {"scenario-a": _sha(reuse)},
            "artifact_sha256": {"historical.csv": _sha(historical_public)},
        },
        "primary_diagnostic_metadata": {
            "schema_version": "v13-primary-corrected-diagnostic-bundle-v1",
            "run_ids": diagnostic_run_ids,
            "source_artifact_sha256": diagnostic_source_hashes,
        },
        "confirmatory_manifest": {
            "schema_version": "confirmatory-evidence-export-v2",
            "scenario_id": "confirmatory_seed_202611",
            "code_commit": "c" * 40,
            "run_ids": confirmatory_run_ids,
            "source_artifact_sha256": confirmatory_source_hashes,
            "exported_files": {
                "confirmatory.csv": {
                    "sha256": _sha(confirmatory_public),
                    "size_bytes": confirmatory_public.stat().st_size,
                }
            },
        },
    }
    artifact_locations = {
        "historical_asset_manifest": (
            "v12_historical_run",
            "historical_asset_manifest.json",
        ),
        "overlay_manifest": (
            "v13_overlay_assets",
            "overlay_manifest.json",
        ),
        "historical_aggregate_manifest": (
            "v13_historical_aggregate",
            "historical_manifest.json",
        ),
        "primary_diagnostic_metadata": (
            "v13_historical_aggregate",
            "primary_diagnostic_metadata.json",
        ),
        "confirmatory_manifest": (
            "confirmatory_public_evidence",
            "confirmatory_manifest.json",
        ),
    }
    artifact_run_ids = {
        "historical_asset_manifest": v12_run_ids,
        "overlay_manifest": overlay_run_ids,
        "historical_aggregate_manifest": {"aggregate_run_id": aggregate_run_id},
        "primary_diagnostic_metadata": diagnostic_run_ids,
        "confirmatory_manifest": confirmatory_run_ids,
    }
    source_artifacts = {}
    for key, payload in artifact_payloads.items():
        root_key, run_relative = artifact_locations[key]
        path = roots[root_key] / run_relative
        _write_json(path, payload)
        source_artifacts[key] = {
            "root_key": root_key,
            "run_relative": run_relative,
            "project_relative": path.relative_to(tmp_path).as_posix(),
            "sha256": _sha(path),
            "size_bytes": path.stat().st_size,
            "run_ids": artifact_run_ids[key],
        }

    class FakeFrame:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload

        def to_csv(self, **_kwargs: object) -> str:
            return self.payload.decode("utf-8")

    asset_root = tmp_path / "assets"
    records = {}
    v12_frames = {}
    for asset_id in (*qa.CANONICAL_FIGURE_IDS, *qa.CANONICAL_TABLE_IDS):
        kind = "figures" if asset_id in qa.CANONICAL_FIGURE_IDS else "tables"
        source = asset_root / kind / "source_data" / f"{asset_id}_source.csv"
        source.parent.mkdir(parents=True, exist_ok=True)
        if asset_id in qa.OVERLAY_ASSET_IDS:
            frame_key = qa.V13_FRAME_BY_ASSET_ID[asset_id]
            payload = f"frame,value\n{frame_key},1\n".encode()
            root_key = qa.EXPECTED_ASSET_SOURCE_ROOTS[asset_id]
            run_identity = (
                diagnostic_run_ids
                if root_key == "primary_diagnostic_scenario"
                else {
                    "scenario_id": "confirmatory_seed_202611",
                    **confirmatory_run_ids,
                }
            )
            ledger = (
                {
                    source_key: diagnostic_source_hashes[source_key]
                    for source_key in qa.V13_SOURCE_ARTIFACT_KEYS[asset_id]
                }
                if root_key == "primary_diagnostic_scenario"
                else {
                    confirmatory_source_run_paths[source_key]: (
                        confirmatory_source_hashes[source_key]
                    )
                    for source_key in qa.V13_SOURCE_ARTIFACT_KEYS[asset_id]
                }
            )
        else:
            payload = f"asset,value\n{asset_id},1\n".encode()
            root_key = "v12_historical_run"
            run_identity = v12_run_ids
            ledger = {"scenario-a/report/source-input.csv": _sha(dependency)}
            v12_frames[asset_id] = FakeFrame(payload)
        source.write_bytes(payload)
        records[asset_id] = {
            "asset_id": asset_id,
            "source_root_key": root_key,
            "run_ids": run_identity,
            "source_artifact_sha256": ledger,
        }
    v13_frames = {
        key: FakeFrame(f"frame,value\n{key},1\n".encode())
        for key in set(qa.V13_FRAME_BY_ASSET_ID.values())
    }
    manifest = {
        "historical_aggregate_run_id": aggregate_run_id,
        "primary_diagnostic_run_ids": diagnostic_run_ids,
        "confirmatory_run_ids": confirmatory_run_ids,
        "historical_manifest_sha256": source_artifacts["historical_asset_manifest"][
            "sha256"
        ],
        "v13_overlay_manifest_sha256": source_artifacts["overlay_manifest"]["sha256"],
        "source_roots": {
            "v12_historical_run": {
                "project_relative": roots["v12_historical_run"]
                .relative_to(tmp_path)
                .as_posix(),
                "run_ids": v12_run_ids,
            },
            "v13_historical_aggregate": {
                "project_relative": roots["v13_historical_aggregate"]
                .relative_to(tmp_path)
                .as_posix(),
                "run_ids": {"aggregate_run_id": aggregate_run_id},
            },
            "primary_diagnostic_scenario": {
                "project_relative": roots["primary_diagnostic_scenario"]
                .relative_to(tmp_path)
                .as_posix(),
                "run_ids": diagnostic_run_ids,
            },
            "confirmatory_public_evidence": {
                "project_relative": roots["confirmatory_public_evidence"]
                .relative_to(tmp_path)
                .as_posix(),
                "run_ids": confirmatory_run_ids,
            },
            "confirmatory_scenario": {
                "project_relative": roots["confirmatory_scenario"]
                .relative_to(tmp_path)
                .as_posix(),
                "run_ids": confirmatory_run_ids,
            },
            "v13_overlay_assets": {
                "project_relative": roots["v13_overlay_assets"]
                .relative_to(tmp_path)
                .as_posix(),
                "run_ids": overlay_run_ids,
            },
        },
        "source_artifacts": source_artifacts,
        "figures": [records[asset_id] for asset_id in qa.CANONICAL_FIGURE_IDS],
        "tables": [records[asset_id] for asset_id in qa.CANONICAL_TABLE_IDS],
    }

    def make_build(asset_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            figure_id=asset_id,
            table_id=asset_id,
            frame=v12_frames.get(asset_id, FakeFrame(b"unused\n")),
            scenario_ids=("scenario-a",),
            dependency_paths=("scenario-a/report/source-input.csv",),
        )

    fake_v12 = SimpleNamespace(
        REQUIRED_SCENARIO_IDS=("scenario-a",),
        _canonical_run_source_dependency_paths=lambda: (
            "scenario-a/report/source-input.csv",
        ),
        _canonical_run_context_dependency_paths=lambda: ("execution_identity.json",),
        _snapshot_run_dependencies=lambda _root, paths: {
            path: object() for path in paths
        },
        _validate_run_root=lambda _project, _root: (
            "f" * 64,
            "c" * 40,
            v12_run_ids,
            {},
        ),
        RunContext=lambda **kwargs: SimpleNamespace(**kwargs),
        _figure_builds=lambda _context: [
            make_build(asset_id) for asset_id in qa.CANONICAL_FIGURE_IDS
        ],
        _table_builds=lambda _context, _ablation: [
            make_build(asset_id) for asset_id in qa.CANONICAL_TABLE_IDS
        ],
        _scenario_run_ids=lambda _context, _scenario_ids: v12_run_ids,
        _dependency_records=lambda _context, _paths: {
            "scenario-a/report/source-input.csv": {
                "sha256": _sha(dependency),
                "size_bytes": dependency.stat().st_size,
            }
        },
        _validate_exact_source_schema=lambda _asset_id, _frame: None,
        _csv_bytes=lambda frame: frame.payload,
    )
    fake_v13 = SimpleNamespace(
        CONFIRMATORY_SOURCE_RUN_PATHS=confirmatory_source_run_paths,
        _load_historical=lambda _root: {"fixture": "historical"},
        _load_confirmatory=lambda _root: {"fixture": "confirmatory"},
        _build_reporting_frames=lambda _historical, _confirmatory: v13_frames,
    )

    def load_generator(script: str) -> object:
        return fake_v12 if "v12" in script else fake_v13

    result = qa._reconcile_asset_source_tree(
        manifest=manifest,
        asset_root=asset_root,
        project_root=tmp_path,
        load_generator=load_generator,
    )
    assert result["status"] == "PASS"
    assert result["source_tree"]["file_count"] > 16

    inexact_ledger = json.loads(json.dumps(manifest))
    figure_record = next(
        record
        for record in inexact_ledger["figures"]
        if record["asset_id"] == "Fig2_model_comparison"
    )
    figure_record["source_artifact_sha256"].pop(
        next(iter(figure_record["source_artifact_sha256"]))
    )
    with pytest.raises(
        ValueError,
        match="source-artifact ledger is not exact",
    ):
        qa._reconcile_asset_source_tree(
            manifest=inexact_ledger,
            asset_root=asset_root,
            project_root=tmp_path,
            load_generator=load_generator,
        )

    fabricated = (
        asset_root / "tables" / "source_data" / "Table1_fraud_accounting_source.csv"
    )
    fabricated.write_text("asset,value\nfabricated,999\n", encoding="utf-8")
    with pytest.raises(
        ValueError,
        match="fabricated or stale against v12 run",
    ):
        qa._reconcile_asset_source_tree(
            manifest=manifest,
            asset_root=asset_root,
            project_root=tmp_path,
            load_generator=load_generator,
        )


def test_release_binding_rejects_source_execution_commit_mismatch(
    tmp_path: Path,
) -> None:
    run_ids = {
        "generation_run_id": "generation",
        "model_experiment_id": "experiment",
        "combined_run_id": "generation:experiment",
    }
    manifest_path = tmp_path / "v13_complete_asset_manifest.json"
    _write_json(
        manifest_path,
        {
            "historical_aggregate_run_id": "aggregate-run",
            "primary_diagnostic_run_ids": run_ids,
            "confirmatory_run_ids": run_ids,
            "source_artifacts": {
                "historical_aggregate_manifest": {"sha256": "1" * 64},
                "confirmatory_manifest": {"sha256": "2" * 64},
            },
        },
    )
    source_identity = {
        "historical_execution_commit": "3" * 40,
        "confirmatory_execution_commit": "3" * 40,
    }
    release = {
        "historical_aggregate_manifest_sha256": "8" * 64,
        "confirmatory_manifest_sha256": "9" * 64,
        "historical_aggregate_manifest_private_source_sha256": "1" * 64,
        "confirmatory_manifest_private_source_sha256": "2" * 64,
        "historical_aggregate_run_id": "aggregate-run",
        "primary_diagnostic_run_ids": run_ids,
        "confirmatory_run_ids": run_ids,
        "repository_identity": {
            "execution_commit": "3" * 40,
            "code_commit": "4" * 40,
        },
    }
    reconciliation = {
        "status": "PASS",
        "errors": [],
        "experiment_source_reconciliation": {
            "source_execution_identity": source_identity,
        },
    }

    qa._bind_asset_sources_to_published_release(
        asset_manifest=manifest_path,
        asset_reconciliation=reconciliation,
        release_result=release,
    )

    assert reconciliation["status"] == "PASS"
    assert reconciliation["published_release_binding"]["status"] == "PASS"
    assert (
        reconciliation["published_release_binding"][
            "historical_aggregate_manifest_sha256"
        ]
        == "8" * 64
    )
    assert (
        reconciliation["published_release_binding"][
            "historical_aggregate_manifest_private_source_sha256"
        ]
        == "1" * 64
    )

    private_source_mismatch = {
        "status": "PASS",
        "errors": [],
        "experiment_source_reconciliation": {
            "source_execution_identity": source_identity,
        },
    }
    qa._bind_asset_sources_to_published_release(
        asset_manifest=manifest_path,
        asset_reconciliation=private_source_mismatch,
        release_result={
            **release,
            "historical_aggregate_manifest_private_source_sha256": "5" * 64,
        },
    )

    assert private_source_mismatch["status"] == "FAIL"
    assert any(
        "historical_aggregate_manifest" in error
        for error in private_source_mismatch["errors"]
    )

    mismatched = {
        "status": "PASS",
        "errors": [],
        "experiment_source_reconciliation": {
            "source_execution_identity": {
                **source_identity,
                "historical_execution_commit": "5" * 40,
            },
        },
    }
    qa._bind_asset_sources_to_published_release(
        asset_manifest=manifest_path,
        asset_reconciliation=mismatched,
        release_result=release,
    )

    assert mismatched["status"] == "FAIL"
    assert any("execution commits" in error for error in mismatched["errors"])


def test_citation_and_duplicate_reference_audit_fails_closed(tmp_path: Path) -> None:
    fixture = _fixture_project(tmp_path)
    manuscript = fixture["manuscript"]
    assert isinstance(manuscript, Path)
    source = manuscript / "manuscript.tex"
    source.write_text(
        source.read_text(encoding="utf-8").replace(
            "\\cite{valid}",
            "\\cite{missing}",
        ),
        encoding="utf-8",
    )
    bibliography = manuscript / "references.bib"
    bibliography.write_text(
        bibliography.read_text(encoding="utf-8")
        + (
            "@article{valid,\n"
            " title={A Valid Reference},\n"
            " doi={10.1000/example},\n"
            " year={2025}\n"
            "}\n"
        ),
        encoding="utf-8",
    )

    result = qa._validate_latex_sources(
        {"clean": source},
        tmp_path,
    )["clean"]

    assert result["status"] == "FAIL"
    assert result["missing_citation_keys"] == ["missing"]
    assert "valid" in result["duplicate_bibliography_keys"]
    assert result["duplicate_bibliography_dois"]
    assert result["duplicate_bibliography_titles"]


def test_provenance_scan_rejects_seed_without_superseded_context(
    tmp_path: Path,
) -> None:
    fixture = _fixture_project(tmp_path)
    response = fixture["response"]
    assert isinstance(response, Path)
    response_source = response / "response_to_reviewers.tex"
    response_source.write_text(
        response_source.read_text(encoding="utf-8")
        + "The principal seed-202609 value is current.\n",
        encoding="utf-8",
    )
    policy_path = fixture["policy"]
    assert isinstance(policy_path, Path)
    policy = qa._load_policy(policy_path, tmp_path)

    result = qa._scan_provenance(policy, tmp_path)

    assert result["status"] == "FAIL"
    assert any(
        finding["kind"] == "stale_seed_without_superseded_context"
        for finding in result["findings"]
    )


def test_provenance_context_must_span_each_superseded_seed_mention(
    tmp_path: Path,
) -> None:
    fixture = _fixture_project(tmp_path)
    response = fixture["response"]
    assert isinstance(response, Path)
    response_source = response / "response_to_reviewers.tex"
    response_source.write_text(
        response_source.read_text(encoding="utf-8")
        + (
            "The withdrawn seed-202609 result is audit-only, but the principal "
            "seed-202609 value remains current.\n"
        ),
        encoding="utf-8",
    )
    policy_path = fixture["policy"]
    assert isinstance(policy_path, Path)

    result = qa._scan_provenance(
        qa._load_policy(policy_path, tmp_path),
        tmp_path,
    )

    stale = [
        finding
        for finding in result["findings"]
        if finding["kind"] == "stale_seed_without_superseded_context"
    ]
    assert len(stale) == 1


def test_provenance_scan_rejects_unapproved_commit_hash_url_and_artifact_path(
    tmp_path: Path,
) -> None:
    fixture = _fixture_project(tmp_path)
    response = fixture["response"]
    assert isinstance(response, Path)
    response_source = response / "response_to_reviewers.tex"
    response_source.write_text(
        response_source.read_text(encoding="utf-8")
        + (
            f"Stale commit {'c' * 40}; stale SHA {'d' * 64}; "
            "https://github.com/example/project/releases/tag/obsolete; "
            "outputs/revision_runs/obsolete-run\n"
        ),
        encoding="utf-8",
    )
    policy_path = fixture["policy"]
    assert isinstance(policy_path, Path)
    policy = qa._load_policy(policy_path, tmp_path)

    result = qa._scan_provenance(policy, tmp_path)

    kinds = {finding["kind"] for finding in result["findings"]}
    assert {
        "unapproved_commit_id",
        "unapproved_sha256",
        "unapproved_github_url",
        "unapproved_artifact_path",
    }.issubset(kinds)


def test_provenance_scan_rejects_short_uppercase_stale_commit(
    tmp_path: Path,
) -> None:
    fixture = _fixture_project(tmp_path)
    response = fixture["response"]
    policy_path = fixture["policy"]
    assert isinstance(response, Path)
    assert isinstance(policy_path, Path)
    source = response / "response_to_reviewers.tex"
    source.write_text(
        source.read_text(encoding="utf-8") + "Execution commit C0FFEE1 is stale.\n",
        encoding="utf-8",
    )

    result = qa._scan_provenance(
        qa._load_policy(policy_path, tmp_path),
        tmp_path,
    )

    assert any(
        finding["kind"] == "unapproved_short_commit_id"
        and finding["value"] == "c0ffee1"
        for finding in result["findings"]
    )


def test_placeholder_scan_reports_path_line_and_hashed_excerpt(
    tmp_path: Path,
) -> None:
    source = tmp_path / "manuscript.tex"
    source.write_text("Resolved text.\nTODO add text here.\n", encoding="utf-8")

    findings = qa._scan_placeholders([source], tmp_path)

    assert findings
    assert findings[0]["path"] == "manuscript.tex"
    assert findings[0]["line"] == 2
    assert len(findings[0]["excerpt_sha256"]) == 64


def test_warning_inventory_keeps_categories_distinct() -> None:
    inventory = qa._warning_inventory(
        "Package natbib Warning: Citation `x' undefined\n"
        "Overfull \\hbox detected\n"
        "Underfull \\vbox detected\n"
        "warning: other issue\n"
    )

    assert inventory["category_counts"] == {
        "other_explicit_warning": 1,
        "overfull_box": 1,
        "underfull_box": 1,
        "unresolved_reference_or_citation": 1,
    }
    assert inventory["blocking_categories"] == ["unresolved_reference_or_citation"]


def test_pytest_skip_inventory_preserves_exact_reference_skip_reasons() -> None:
    inventory = qa._pytest_skip_inventory(
        "SKIPPED [3] tests/test_reference.py:42: external reference assets unavailable\n"
        "SKIPPED [1] tests/test_other.py:7: optional renderer unavailable\n"
        "10 passed, 4 skipped in 1.00s\n"
    )

    assert inventory["total"] == 4
    assert inventory["reasons"][0]["reason"] == (
        "external reference assets unavailable"
    )
    assert len(inventory["inventory_sha256"]) == 64


def test_exact_test_reporting_rejects_missing_observed_token(
    tmp_path: Path,
) -> None:
    fixture = _fixture_project(tmp_path)
    submission = fixture["submission"]
    assert isinstance(submission, Path)
    upload = submission / "UPLOAD_GUIDE.md"
    upload.write_text(
        upload.read_text(encoding="utf-8").replace(
            "ruff_static_checks: PASS (exit 0)",
            "ruff_static_checks: passed",
        ),
        encoding="utf-8",
    )
    policy_path = fixture["policy"]
    assert isinstance(policy_path, Path)
    policy = qa._load_policy(policy_path, tmp_path)
    manuscript = fixture["manuscript"]
    response = fixture["response"]
    assert isinstance(manuscript, Path)
    assert isinstance(response, Path)
    documents = qa._document_paths(
        project_root=tmp_path,
        manuscript_dir=manuscript,
        response_dir=response,
    )

    result = qa._validate_test_evidence(
        evidence_path=fixture["evidence"],
        policy=policy,
        documents=documents,
        project_root=tmp_path,
    )

    assert result["status"] == "FAIL"
    assert any("omits exact evidence tokens" in error for error in result["errors"])


def test_test_evidence_rejects_canonical_argv_substitution(
    tmp_path: Path,
) -> None:
    fixture = _fixture_project(tmp_path)
    evidence_path = fixture["evidence"]
    assert isinstance(evidence_path, Path)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["commands"][0]["argv"] = ["python", "-m", "pytest", "-q", "tests"]
    evidence["command_chain_sha256"] = qa._records_sha256(evidence["commands"])
    _write_json(evidence_path, evidence)
    policy_path = fixture["policy"]
    assert isinstance(policy_path, Path)
    policy = qa._load_policy(policy_path, tmp_path)
    manuscript = fixture["manuscript"]
    response = fixture["response"]
    assert isinstance(manuscript, Path)
    assert isinstance(response, Path)
    documents = qa._document_paths(
        project_root=tmp_path,
        manuscript_dir=manuscript,
        response_dir=response,
    )

    result = qa._validate_test_evidence(
        evidence_path=evidence_path,
        policy=policy,
        documents=documents,
        project_root=tmp_path,
    )

    assert result["status"] == "FAIL"
    assert "canonical command argv mismatch: full_pytest_suite" in result["errors"]


def test_test_evidence_rejects_rehashed_sealed_field_substitution(
    tmp_path: Path,
) -> None:
    fixture = _fixture_project(tmp_path)
    evidence_path = fixture["evidence"]
    assert isinstance(evidence_path, Path)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["commands"][0]["warning_inventory"] = {
        "total": 0,
        "category_counts": {},
        "records": [],
        "blocking_categories": [],
        "forged": True,
    }
    evidence["command_chain_sha256"] = qa._records_sha256(
        evidence["commands"]
    )
    _write_json(evidence_path, evidence)
    policy_path = fixture["policy"]
    manuscript = fixture["manuscript"]
    response = fixture["response"]
    assert isinstance(policy_path, Path)
    assert isinstance(manuscript, Path)
    assert isinstance(response, Path)

    result = qa._validate_test_evidence(
        evidence_path=evidence_path,
        policy=qa._load_policy(policy_path, tmp_path),
        documents=qa._document_paths(
            project_root=tmp_path,
            manuscript_dir=manuscript,
            response_dir=response,
        ),
        project_root=tmp_path,
    )

    assert result["status"] == "FAIL"
    assert any(
        "sealed command fields differ from recomputed log evidence"
        in error
        for error in result["errors"]
    )


def test_provenance_policy_rejects_arbitrary_allowlist_extension() -> None:
    derived = {
        "allowed_commit_ids": ["1" * 40],
        "allowed_sha256": ["2" * 64],
        "allowed_urls": [
            "https://github.com/example/project/releases/tag/v13"
        ],
        "allowed_artifact_path_prefixes": [
            "outputs/revision_runs/current"
        ],
    }
    forged = {
        **derived,
        "allowed_sha256": [*derived["allowed_sha256"], "f" * 64],
    }

    with pytest.raises(
        ValueError,
        match="must exactly equal identities derived",
    ):
        qa._bind_policy_to_derived_provenance(forged, derived)


def test_test_evidence_is_bound_to_clean_current_repository_state(
    tmp_path: Path,
) -> None:
    fixture = _fixture_project(tmp_path)
    tracked_test = tmp_path / "tests" / "test_v13_fixture.py"
    tracked_test.write_text("def test_v13_fixture(): assert False\n", encoding="utf-8")
    policy_path = fixture["policy"]
    assert isinstance(policy_path, Path)
    manuscript = fixture["manuscript"]
    response = fixture["response"]
    assert isinstance(manuscript, Path)
    assert isinstance(response, Path)

    with pytest.raises(ValueError, match="Repository must be clean"):
        qa._validate_test_evidence(
            evidence_path=fixture["evidence"],
            policy=qa._load_policy(policy_path, tmp_path),
            documents=qa._document_paths(
                project_root=tmp_path,
                manuscript_dir=manuscript,
                response_dir=response,
            ),
            project_root=tmp_path,
        )


def test_test_evidence_requires_hash_bound_actual_tectonic_log(
    tmp_path: Path,
) -> None:
    fixture = _fixture_project(tmp_path)
    manuscript = fixture["manuscript"]
    response = fixture["response"]
    policy_path = fixture["policy"]
    assert isinstance(manuscript, Path)
    assert isinstance(response, Path)
    assert isinstance(policy_path, Path)
    (manuscript / "manuscript.log").unlink()

    result = qa._validate_test_evidence(
        evidence_path=fixture["evidence"],
        policy=qa._load_policy(policy_path, tmp_path),
        documents=qa._document_paths(
            project_root=tmp_path,
            manuscript_dir=manuscript,
            response_dir=response,
        ),
        project_root=tmp_path,
    )

    assert result["status"] == "FAIL"
    assert (
        "compile output does not match final PDF: compile_clean_manuscript"
        in result["errors"]
    )


def test_visual_attestation_rejects_identity_only_self_attestation(
    tmp_path: Path,
) -> None:
    expected = [
        qa._inspection_record(
            "jdsa_manuscript_v13_final/manuscript.pdf",
            1,
            "a" * 64,
        )
    ]
    attestation = tmp_path / "identity_only.json"
    _write_json(
        attestation,
        {
            "schema_version": qa.VISUAL_ATTESTATION_SCHEMA,
            "inspection_completed": True,
            "inspector": "automated fixture",
            "inspection_method": "page_by_page_render_review",
            "defects_found": [],
            "inspected_pages": expected,
        },
    )

    result = qa._validate_visual_attestation(attestation, expected, tmp_path)

    assert result["status"] == "FAIL"
    assert result["errors"] == ["Visual inspection attestation schema is invalid"]


def test_required_command_profile_uses_v13_paths(tmp_path: Path) -> None:
    manuscript = tmp_path / "jdsa_manuscript_v13_final"
    response = tmp_path / "revision_response_v13"
    tests = tmp_path / "tests"
    manuscript.mkdir()
    response.mkdir()
    tests.mkdir()
    (tests / "test_v12_fixture.py").write_text(
        "def test_v12(): pass\n", encoding="utf-8"
    )
    (tests / "test_v13_fixture.py").write_text(
        "def test_v13(): pass\n", encoding="utf-8"
    )

    commands = qa.required_v13_commands(
        project_root=tmp_path,
        manuscript_dir=manuscript,
        response_dir=response,
    )

    assert tuple(command.name for command in commands) == qa.REQUIRED_TEST_COMMANDS
    assert "tests/test_cli_commands.py::test_cli_smoke_all_commands" in commands[4].argv
    assert "jdsa_manuscript_v13_final/manuscript.tex" in commands[5].argv
    assert "jdsa_manuscript_v13_final/manuscript_marked.tex" in commands[6].argv
    assert "revision_response_v13/response_to_reviewers.tex" in commands[7].argv
    assert {
        "tests/test_v12_fixture.py",
        "tests/test_v13_fixture.py",
    }.issubset(set(commands[1].argv))


def test_prepackage_release_gate_calls_archive_receipt_and_remote_verifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = tmp_path / "release_spec.json"
    repository_payload = {
        "root": str(tmp_path),
        "branch": "codex/test",
        "remote": "origin",
        "code_commit": "1" * 40,
        "public_commit": "1" * 40,
        "protocol_commit": "1" * 40,
        "execution_commit": "1" * 40,
    }
    release_payload = {
        "tag": "jdsa-v13-confirmatory-202611-test",
        "url": "https://github.com/example/project/releases/tag/test",
    }
    _write_json(
        spec,
        {
            "schema_version": "v13-published-release-spec-v1",
            "repository": repository_payload,
            "release": release_payload,
        },
    )
    calls: list[dict[str, object]] = []
    fake_package = SimpleNamespace(
        _verify_repository_identity=lambda raw: {
            **raw,
            "public_git_tree": "2" * 40,
            "execution_git_tree": "3" * 40,
            "remote_url": "https://github.com/example/project.git",
            "manuscript_response_git_exclusion": "PASS",
            "remote_branch_reachability": "PASS",
        },
        _validate_release=lambda raw, repository: (
            calls.append(raw)
            or {
                **raw,
                "zip_sha256": "a" * 64,
                "receipt_sha256": "b" * 64,
                "published": True,
                "verified": True,
                "archive_validation_status": "PASS",
                "receipt_validation_status": "PASS",
                "github_release_verification_status": "PASS",
            }
        ),
    )
    monkeypatch.setattr(
        qa,
        "_load_script_module",
        lambda _path, _name: fake_package,
    )

    result = qa._validate_published_release(
        project_root=tmp_path,
        release_spec=spec,
    )

    assert result["status"] == "PASS"
    assert result["github_release_verification_status"] == "PASS"
    assert calls == [release_payload]


def test_postpackage_verifier_binds_exact_bytes_and_double_build_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _fixture_project(tmp_path)
    submission = fixture["submission"]
    assert isinstance(submission, Path)
    for index in range(5):
        (submission / f"artifact-{index}.txt").write_text(
            f"artifact {index}\n",
            encoding="utf-8",
        )
    actual_payloads = {
        path.name: path.read_bytes() for path in submission.iterdir() if path.is_file()
    }
    assert len(actual_payloads) == 8
    inventory = {
        name: {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        }
        for name, payload in sorted(actual_payloads.items())
    }
    tree_sha = qa._records_sha256(inventory)
    archive_observed = {
        "status": "PASS",
        "sha256": "1" * 64,
        "member_count": 5,
        "roles": ["fixture"],
    }
    repository = qa._repository_snapshot(tmp_path)
    package_spec = tmp_path / "revision_work" / "package_spec.json"
    package_spec.parent.mkdir(parents=True, exist_ok=True)
    _write_json(package_spec, {"fixture": "package-spec"})
    source_artifact = tmp_path / "revision_work" / "bound-source.txt"
    source_artifact.write_text("authoritative source\n", encoding="utf-8")
    source_tree = qa._source_tree_payload({source_artifact}, tmp_path)
    visual_attestation = tmp_path / "revision_work" / "visual.json"
    _write_json(visual_attestation, {"fixture": "visual"})
    asset_manifest = fixture["manifest"]
    test_evidence = fixture["evidence"]
    release_spec = fixture["release_spec"]
    policy = fixture["policy"]
    assert isinstance(asset_manifest, Path)
    assert isinstance(test_evidence, Path)
    assert isinstance(release_spec, Path)
    assert isinstance(policy, Path)

    def descriptor(path: Path) -> dict[str, object]:
        return {
            "project_relative": path.relative_to(tmp_path).as_posix(),
            "sha256": _sha(path),
            "size_bytes": path.stat().st_size,
        }

    inputs = {
        "manuscript_dir": "jdsa_manuscript_v13_final",
        "response_dir": "revision_response_v13",
        "asset_root": "jdsa_manuscript_v13_final",
        "asset_manifest": {
            "project_relative": asset_manifest.relative_to(tmp_path).as_posix(),
            "sha256": _sha(asset_manifest),
        },
        "test_evidence": {
            "project_relative": test_evidence.relative_to(tmp_path).as_posix(),
            "sha256": _sha(test_evidence),
        },
        "provenance_policy": {
            "project_relative": policy.relative_to(tmp_path).as_posix(),
            "sha256": _sha(policy),
        },
        "release_spec": {
            "project_relative": release_spec.relative_to(tmp_path).as_posix(),
            "sha256": _sha(release_spec),
        },
    }
    deferred_item_ids = {42, 43, 44, 45, 51}
    prepackage_dod_map: dict[str, dict[str, object]] = {}
    for item_id, definition in enumerate(qa.DEFINITION_OF_DONE, start=1):
        status = "DEFERRED" if item_id in deferred_item_ids else "PASS"
        details = {
            "summary": f"Fixture semantic evidence for item {item_id}.",
            "artifact_sha256": {
                "fixture": hashlib.sha256(
                    f"prepackage-item-{item_id}".encode()
                ).hexdigest()
            },
        }
        prepackage_dod_map[str(item_id)] = {
            "definition": definition,
            "status": status,
            "details": details,
            "evidence_sha256": qa.definition_evidence_sha256(
                item_id,
                definition,
                status,
                details,
            ),
        }
    prepackage_dod_records = qa._package_dod_records_from_prepackage_map(
        prepackage_dod_map
    )
    final_dod_records = [dict(record) for record in prepackage_dod_records]
    for item_id in deferred_item_ids:
        summary = f"Measured package-final evidence for item {item_id}."
        artifact_sha256 = {
            "fixture": hashlib.sha256(
                f"postpackage-item-{item_id}".encode()
            ).hexdigest()
        }
        details = {
            "summary": summary,
            "artifact_sha256": artifact_sha256,
        }
        final_dod_records[item_id - 1] = {
            "id": item_id,
            "definition": qa.DEFINITION_OF_DONE[item_id - 1],
            "status": "PASS",
            "evidence": summary,
            "artifact_sha256": artifact_sha256,
            "evidence_sha256": qa.definition_evidence_sha256(
                item_id,
                qa.DEFINITION_OF_DONE[item_id - 1],
                "PASS",
                details,
            ),
        }
    sealed_commands = [{"fixture": "sealed-command-envelope"}]
    prepackage = tmp_path / "revision_work" / "qa" / "v13_submission_prepackage_qa.json"
    _write_json(
        prepackage,
        {
            "schema_version": qa.QA_SCHEMA,
            "stage": "PREPACKAGE",
            "decision": "PREPACKAGE_PASS",
            "collection_complete": True,
            "status": "PASS",
            "inputs": inputs,
            "definition_of_done_schema": qa.DEFINITION_OF_DONE_SCHEMA,
            "definition_of_done": prepackage_dod_map,
            "definition_of_done_sha256": qa.dod_records_sha256(
                prepackage_dod_map
            ),
            "test_evidence": {"commands": sealed_commands},
            "pdf_qa": {
                "dpi": 150,
                "visual_inspection_attestation": {
                    **descriptor(visual_attestation),
                    "provided": True,
                    "status": "PASS",
                },
            },
        },
    )
    release_recheck = {
        "tag": "jdsa-v13-confirmatory-202611-test",
        "url": "https://github.com/example/project/releases/tag/test",
        "zip_sha256": "2" * 64,
        "receipt_sha256": "3" * 64,
        "github_release_verification_status": "PASS",
        "post_execution_change_audit_sha256": "9" * 64,
    }
    repository_identity = {
        "root": str(tmp_path),
        "branch": repository["branch"],
        "code_commit": repository["head_commit"],
        "public_commit": repository["head_commit"],
        "public_git_tree": repository["head_tree"],
        "protocol_commit": repository["head_commit"],
        "execution_commit": repository["head_commit"],
        "execution_git_tree": repository["head_tree"],
        "remote_url": "https://github.com/example/project.git",
    }
    authoritative_release = {
        "api_url": "https://api.github.com/repos/example/project/releases/tags/test",
        "response_sha256": "4" * 64,
        "tag_target_commit": repository["head_commit"],
        "tag_ref": "refs/tags/test",
        "public_commit": repository["head_commit"],
        "public_git_tree": repository["head_tree"],
        "execution_commit": repository["head_commit"],
        "execution_git_tree": repository["head_tree"],
        "post_execution_change_audit_sha256": "9" * 64,
        "zip_asset_sha256": "2" * 64,
        "receipt_asset_sha256": "3" * 64,
        "v13_inventory_sha256": "5" * 64,
        "v12_api_url": "https://api.github.com/repos/example/project/releases/tags/v12",
        "v12_response_sha256": "6" * 64,
        "confirmatory_manifest_sha256": "7" * 64,
        "historical_aggregate_manifest_sha256": "8" * 64,
    }
    test_outcomes = [{"command": "fixture", "status": "PASS", "failed": 0}]
    leakage_audits = [
        {"gate": "fixture", "status": "PASS", "evidence": "Fixture leakage audit."}
    ]
    prepackage_readiness = {
        "selected_confirmatory_seed": 202611,
        "confirmatory_run_id": "confirmatory-fixture",
        "final_access": {"status": "PASS", "count": 1, "limit": 1},
        "final_model": {"name": "fixture-model"},
        "selected_hyperparameters": {"depth": 3},
        "principal_metrics": {"pr_auc": 0.5},
        "historical_analysis": {"status": "PASS", "role": "diagnostic"},
        "test_outcomes": test_outcomes,
        "leakage_audits": leakage_audits,
        "definition_of_done": prepackage_dod_records,
    }
    final_readiness = {
        **prepackage_readiness,
        "definition_of_done": final_dod_records,
    }
    derived = {
        "test_outcome_records": test_outcomes,
        "leakage_audit_records": leakage_audits,
        "definition_of_done_records": final_dod_records,
        "test_outcomes_sha256": qa._records_sha256(test_outcomes),
        "leakage_audits_sha256": qa._records_sha256(leakage_audits),
        "definition_of_done_sha256": qa._records_sha256(final_dod_records),
        "all_tests_passed": True,
        "all_leakage_audits_passed": True,
        "all_definition_of_done_passed": True,
    }
    evidence_chain = {
        "package_spec": descriptor(package_spec),
        "prepackage_report": descriptor(prepackage),
        "test_evidence": descriptor(test_evidence),
        "asset_manifest": descriptor(asset_manifest),
        "asset_source_tree": source_tree,
        "release_spec": descriptor(release_spec),
        "authoritative_release": authoritative_release,
        "derived_readiness": derived,
    }
    receipt = tmp_path / "submission_ready_v13_BUILD_RECEIPT.json"
    receipt_payload = {
        "schema_version": "v13-submission-package-build-receipt-v2",
        "status": "PASS",
        "package_name": submission.name,
        "package_inventory": inventory,
        "package_file_count": 8,
        "first_candidate_tree_sha256": tree_sha,
        "second_candidate_tree_sha256": tree_sha,
        "installed_tree_sha256": tree_sha,
        "full_package_byte_identical": True,
        "outer_checksums_sha256": inventory["UPLOAD_GUIDE.md"]["sha256"],
        "latex_archive_verification": {
            **archive_observed,
            "double_build_byte_identical": True,
        },
        "supplementary_archive_verification": {
            **archive_observed,
            "double_build_byte_identical": True,
        },
        "repository_identity": {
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
        },
        "release_identity": {
            key: release_recheck[key]
            for key in (
                "tag",
                "url",
                "zip_sha256",
                "receipt_sha256",
                "github_release_verification_status",
            )
        },
        "evidence_chain": evidence_chain,
        "readiness_decision": "GO",
    }
    receipt_payload["repository_identity"][
        "post_execution_change_audit_sha256"
    ] = "9" * 64
    _write_json(receipt, receipt_payload)

    fake_package = SimpleNamespace(
        OUTER_CHECKSUMS="UPLOAD_GUIDE.md",
        verify_submission_package=lambda _directory: {
            "status": "PASS",
            "inventory": sorted(actual_payloads),
            "outer_sha256": {},
            "latex_archive": archive_observed,
            "supplementary_archive": archive_observed,
        },
        _directory_payloads=lambda _directory: actual_payloads,
        _payload_inventory=lambda _payloads: inventory,
        _inventory_tree_sha256=lambda _inventory: tree_sha,
        _load_and_validate_spec=lambda _path: (
            {"fixture": "package-spec"},
            repository_identity,
            {},
            [],
            [],
            release_recheck,
            prepackage_readiness,
        ),
        _finalize_package_definition_of_done=lambda *_args, **_kwargs: (
            final_readiness
        ),
        _build_evidence_chain=lambda *_args: evidence_chain,
        _readiness_decision=lambda **_kwargs: ("GO", []),
    )
    monkeypatch.setattr(
        qa,
        "_load_script_module",
        lambda _path, _name: fake_package,
    )
    monkeypatch.setattr(
        qa,
        "validate_v13_submission",
        lambda **_kwargs: {
            "status": "PASS",
            "decision": "PREPACKAGE_PASS",
            "gates": {
                name: True
                for name in (
                    "repository_bound_test_evidence",
                    "latex_citation_reference_closure",
                    "placeholder_scan",
                    "provenance_stale_value_scan",
                    "asset_numeric_and_figure_reconciliation",
                    "published_release_verification",
                    "pdf_render_and_manual_visual_attestation",
                )
            },
            "inputs": inputs,
            "asset_reconciliation": {"source_tree": source_tree},
            "definition_of_done": prepackage_dod_map,
            "definition_of_done_sha256": qa.dod_records_sha256(
                prepackage_dod_map
            ),
            "test_evidence": {"commands": sealed_commands},
        },
    )

    result = qa.verify_v13_postpackage(
        project_root=tmp_path,
        submission_dir=submission,
        build_receipt=receipt,
        output_dir=tmp_path / "revision_work" / "postpackage",
    )

    assert result["decision"] == "POSTPACKAGE_PASS"
    assert result["installed_tree_sha256"] == tree_sha
    assert len(result["exact_package_inventory"]) == 8
    assert result["prepackage_revalidation"]["status"] == "PASS"

    source_artifact.write_text("fabricated source\n", encoding="utf-8")
    tampered_chain = {
        **evidence_chain,
        "asset_source_tree": qa._source_tree_payload(
            {source_artifact},
            tmp_path,
        ),
    }
    _write_json(
        receipt,
        {
            **receipt_payload,
            "evidence_chain": tampered_chain,
        },
    )
    with pytest.raises(
        ValueError,
        match="differs from authoritative source replay",
    ):
        qa.verify_v13_postpackage(
            project_root=tmp_path,
            submission_dir=submission,
            build_receipt=receipt,
            output_dir=tmp_path / "revision_work" / "postpackage",
        )


def test_policy_requires_explicit_nonempty_provenance(tmp_path: Path) -> None:
    fixture = _fixture_project(tmp_path)
    policy_path = fixture["policy"]
    assert isinstance(policy_path, Path)
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy["allowed_commit_ids"] = []
    _write_json(policy_path, policy)

    with pytest.raises(ValueError, match="allowed_commit_ids"):
        qa._load_policy(policy_path, tmp_path)
