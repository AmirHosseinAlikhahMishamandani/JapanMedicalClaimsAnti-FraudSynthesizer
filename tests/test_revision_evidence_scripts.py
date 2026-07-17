import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest
from pypdf import PdfWriter

from scripts.collect_revision_test_evidence import (
    CommandSpec,
    collect_revision_test_evidence,
    required_revision_commands,
)
from scripts.render_v12_pdfs_for_qa import (
    CANONICAL_PDFS,
    build_pdf_qa_report,
)
from japan_claims_anti_fraud.release_builder import (
    _validate_pdf_qa_evidence,
    _validate_test_evidence,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_pdf(path: Path, page_count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=612, height=792)
    with path.open("wb") as handle:
        writer.write(handle)


def test_revision_test_evidence_hashes_logs_and_fails_closed(tmp_path):
    commands = (
        CommandSpec(
            "successful_check",
            (sys.executable, "-c", "print('deterministic success')"),
        ),
        CommandSpec(
            "failed_check",
            (
                sys.executable,
                "-c",
                "import sys; print('intentional failure'); sys.exit(7)",
            ),
        ),
    )
    output_dir = tmp_path / "evidence"
    report = collect_revision_test_evidence(
        commands,
        cwd=tmp_path,
        output_dir=output_dir,
        evidence_profile="focused_test",
    )

    assert report["schema_version"] == "revision-test-evidence-v1"
    assert report["collection_complete"] is True
    assert report["status"] == "FAIL"
    assert report["all_commands_succeeded"] is False
    assert [record["exit_code"] for record in report["commands"]] == [0, 7]
    for record, command in zip(report["commands"], commands, strict=True):
        assert record["argv"] == list(command.argv)
        log_path = tmp_path / record["log_project_relative"]
        assert log_path.is_file()
        assert record["log_sha256"] == _sha256(log_path)
        assert record["log_size_bytes"] == log_path.stat().st_size

    persisted = json.loads(
        (output_dir / "revision_test_evidence.json").read_text(encoding="utf-8")
    )
    assert persisted == report

    passing = collect_revision_test_evidence(
        commands[:1],
        cwd=tmp_path,
        output_dir=tmp_path / "passing_evidence",
        evidence_profile="focused_test",
    )
    assert passing["status"] == "PASS"
    assert passing["all_commands_succeeded"] is True


def test_required_revision_evidence_profile_cannot_omit_core_commands(tmp_path):
    commands = required_revision_commands(tmp_path / "evidence")
    command_text = [" ".join(command.argv).lower() for command in commands]

    assert any("pytest" in value for value in command_text)
    assert any("run_quality_checks" in value for value in command_text)
    assert any("ruff" in value for value in command_text)
    assert sum("tectonic" in value for value in command_text) == 3


def test_passing_test_evidence_matches_release_validator_contract(tmp_path):
    true_executable = shutil.which("true")
    if true_executable is None:
        pytest.skip("a no-op true executable is required for this contract test")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='qa-test'\n")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "run_quality_checks.py").write_text(
        "raise SystemExit(0)\n",
        encoding="utf-8",
    )
    pytest_executable = tmp_path / "pytest"
    tectonic_executable = tmp_path / "tectonic"
    pytest_executable.symlink_to(true_executable)
    tectonic_executable.symlink_to(true_executable)
    commands = (
        CommandSpec("full_pytest_suite", (str(pytest_executable),)),
        CommandSpec(
            "repository_quality_checks",
            (sys.executable, "tests/run_quality_checks.py"),
        ),
        CommandSpec("clean_room_latex", (str(tectonic_executable),)),
    )
    output_dir = tmp_path / "evidence"
    report = collect_revision_test_evidence(
        commands,
        cwd=tmp_path,
        output_dir=output_dir,
        evidence_profile="required_revision_checks",
    )

    assert report["status"] == "FAIL"
    assert report["required_profile_shape_valid"] is False
    with pytest.raises(ValueError, match="passing revision test run"):
        _validate_test_evidence(output_dir / "revision_test_evidence.json")


def test_pdf_qa_requires_exact_external_inspection_attestation(tmp_path):
    pdfinfo = shutil.which("pdfinfo")
    pdftoppm = shutil.which("pdftoppm")
    if pdfinfo is None or pdftoppm is None:
        pytest.skip("Poppler pdfinfo and pdftoppm are required for render integration")

    page_counts = {
        "clean_manuscript": 2,
        "marked_manuscript": 1,
        "reviewer_response": 2,
    }
    for document_id, relative in CANONICAL_PDFS:
        _write_pdf(tmp_path / relative, page_counts[document_id])

    output_dir = tmp_path / "revision_work" / "pdf_qa"
    pending = build_pdf_qa_report(
        project_root=tmp_path,
        output_dir=output_dir,
        dpi=36,
        pdfinfo_executable=pdfinfo,
        pdftoppm_executable=pdftoppm,
    )

    assert pending["schema_version"] == "pdf-qa-v1"
    assert pending["status"] == "FAIL"
    assert pending["every_page_rendered"] is True
    assert pending["every_page_rendered_and_inspected"] is False
    assert [record["page_count"] for record in pending["pdfs"]] == [2, 1, 2]
    assert all(
        page["inspected"] is False
        for record in pending["pdfs"]
        for page in record["rendered_pages"]
    )

    inspected_pages = [
        {
            "page_number": page["page_number"],
            "render_sha256": page["render_sha256"],
            "source_project_relative": record["source_project_relative"],
        }
        for record in pending["pdfs"]
        for page in record["rendered_pages"]
    ]
    attestation_path = tmp_path / "inspection_attestation.json"
    attestation_path.write_text(
        json.dumps(
            {
                "schema_version": "pdf-visual-inspection-attestation-v1",
                "inspected_pages": inspected_pages,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    passed = build_pdf_qa_report(
        project_root=tmp_path,
        output_dir=output_dir,
        inspection_attestation=attestation_path,
        dpi=36,
        pdfinfo_executable=pdfinfo,
        pdftoppm_executable=pdftoppm,
    )
    assert passed["status"] == "PASS"
    assert passed["every_page_rendered_and_inspected"] is True
    assert passed["inspection_attestation_project_relative"] == (
        "inspection_attestation.json"
    )
    assert passed["inspection_attestation_sha256"] == _sha256(attestation_path)
    assert passed["inspection_attestation_size_bytes"] == (
        attestation_path.stat().st_size
    )
    _validate_pdf_qa_evidence(output_dir / "pdf_qa.json", tmp_path)
    assert all(
        record["every_page_rendered_and_inspected"] is True for record in passed["pdfs"]
    )
    for record in passed["pdfs"]:
        source = tmp_path / record["source_project_relative"]
        assert record["sha256"] == _sha256(source)
        assert record["size_bytes"] == source.stat().st_size
        assert [page["page_number"] for page in record["rendered_pages"]] == list(
            range(1, record["page_count"] + 1)
        )
        assert all(page["inspected"] is True for page in record["rendered_pages"])

    attestation_path.write_text(
        json.dumps(
            {
                "schema_version": "pdf-visual-inspection-attestation-v1",
                "inspected_pages": inspected_pages[:-1],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    incomplete = build_pdf_qa_report(
        project_root=tmp_path,
        output_dir=output_dir,
        inspection_attestation=attestation_path,
        dpi=36,
        pdfinfo_executable=pdfinfo,
        pdftoppm_executable=pdftoppm,
    )
    assert incomplete["status"] == "FAIL"
    assert incomplete["every_page_rendered_and_inspected"] is False
    assert len(incomplete["inspection_attestation"]["missing_keys"]) == 1
