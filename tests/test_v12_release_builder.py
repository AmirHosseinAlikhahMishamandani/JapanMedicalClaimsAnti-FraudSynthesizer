import csv
import importlib.metadata
import json
import hashlib
from pathlib import Path
import platform
import struct
import subprocess
import zipfile
import zlib

import pytest
from pypdf import PdfWriter

from japan_claims_anti_fraud.experiments.aggregate_revision import (
    MULTI_SEED_EXCLUSION_COLUMNS,
)
from japan_claims_anti_fraud.release_builder import (
    CANONICAL_MANUSCRIPT_ASSET_BINDINGS,
    CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES,
    CANONICAL_MANUSCRIPT_PDFS,
    CANONICAL_MULTI_SEED_ARTIFACT_NAMES,
    CLEAN_COMPARATOR_SOURCE_TABLE_NAMES,
    COMPARATOR_SOURCE_BINDING_FILES,
    DERIVED_SCENARIO_SOURCE_DEPENDENCIES,
    MANUSCRIPT_ASSET_KINDS,
    MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA,
    REQUIRED_COMPARATOR_SCENARIO_IDS,
    REQUIRED_EXPERIMENT_DEPENDENCIES,
    REQUIRED_MANUSCRIPT_ARTIFACT_KINDS,
    REQUIRED_SCENARIO_ARTIFACT_PATHS,
    REQUIRED_SENSITIVITY_SCENARIO_IDS,
    REQUIRED_V12_CONFIG_NAMES,
    REQUIRED_V12_SCENARIO_IDS,
    REVISION_STAGE_ORDER,
    SCENARIO_COVERAGE_ARTIFACT_KINDS,
    ReleaseItem,
    _absolute_local_path_match,
    _manuscript_compile_input_closure,
    _manuscript_compile_input_tree_sha256,
    _validate_public_manuscript_payloads,
    _validate_release_scenario,
    _validate_aggregate_only_asset,
    _validate_canonical_manuscript_source_csv,
    _validate_test_evidence,
    build_manuscript_revision_release,
    build_revision_release,
    validate_release_archive,
)


def _write_test_pdf(path):
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as handle:
        writer.write(handle)


def _write_test_png(path):
    def chunk(kind, data):
        checksum = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    payload = b"\x89PNG\r\n\x1a\n"
    payload += chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    payload += chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
    payload += chunk(b"IEND", b"")
    path.write_bytes(payload)


def test_absolute_local_path_scanner_allows_only_first_line_shebang():
    assert _absolute_local_path_match("#!/usr/bin/env python3\nprint('ok')\n") is None
    assert _absolute_local_path_match("#!/usr/bin/env python3") is None
    assert _absolute_local_path_match("#!/Users/private/python3\n") is not None
    assert _absolute_local_path_match("print('/usr/local/private')\n") is not None
    assert (
        _absolute_local_path_match(
            "#!/usr/bin/env python3\nprint('/usr/local/private')\n"
        )
        is not None
    )


def test_release_builder_uses_explicit_allowlist_and_clean_deterministic_zip(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "code.py").write_text("print('ok')\n", encoding="utf-8")
    (source / ".DS_Store").write_text("forbidden", encoding="utf-8")
    (source / ".pytest_cache").mkdir()
    (source / ".pytest_cache" / "state").write_text("forbidden", encoding="utf-8")
    (source / "outputs").mkdir()
    (source / "outputs" / "runtime.txt").write_text("forbidden", encoding="utf-8")
    (source / "claims.csv").write_text("raw-looking table", encoding="utf-8")
    manuscript = tmp_path / "manuscript.pdf"
    _write_test_pdf(manuscript)
    generated_summary = tmp_path / "outputs" / "revision" / "multi_seed_summary.csv"
    generated_summary.parent.mkdir(parents=True)
    generated_summary.write_text("metric,mean\npr_auc,0.5\n", encoding="utf-8")

    release_dir = tmp_path / "release"
    release_zip = tmp_path / "release.zip"
    manifest = build_revision_release(
        release_dir,
        release_zip,
        [
            ReleaseItem(source, "code"),
            ReleaseItem(manuscript, "manuscript/manuscript.pdf"),
            ReleaseItem(generated_summary, "results/multi_seed_summary.csv"),
        ],
        release_id="test-v1",
    )
    validation = validate_release_archive(release_zip)

    second_dir = tmp_path / "release_second"
    second_zip = tmp_path / "release_second.zip"
    build_revision_release(
        second_dir,
        second_zip,
        [
            ReleaseItem(source, "code"),
            ReleaseItem(manuscript, "manuscript/manuscript.pdf"),
            ReleaseItem(generated_summary, "results/multi_seed_summary.csv"),
        ],
        release_id="test-v1",
    )

    assert manifest["hygiene_status"] == "PASS"
    assert validation["status"] == "PASS"
    assert not (release_dir / "code" / ".DS_Store").exists()
    assert not (release_dir / "code" / ".pytest_cache").exists()
    assert not (release_dir / "code" / "outputs").exists()
    assert not (release_dir / "code" / "claims.csv").exists()
    assert (release_dir / "results" / "multi_seed_summary.csv").exists()
    assert release_zip.read_bytes() == second_zip.read_bytes()
    persisted = json.loads(
        (release_dir / "release_manifest.json").read_text(encoding="utf-8")
    )
    receipt = json.loads(
        (tmp_path / "release.zip.receipt.json").read_text(encoding="utf-8")
    )
    assert "release_zip_sha256" not in persisted
    assert (
        receipt["release_zip_sha256"]
        == validation["sha256"]
        == manifest["release_zip_sha256"]
    )
    with zipfile.ZipFile(release_zip) as archive:
        assert (
            archive.read("release_manifest.json")
            == (release_dir / "release_manifest.json").read_bytes()
        )


def test_release_validation_recomputes_embedded_payload_hashes(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("original", encoding="utf-8")
    release_dir = tmp_path / "release"
    release_zip = tmp_path / "release.zip"
    build_revision_release(
        release_dir,
        release_zip,
        [ReleaseItem(source, "evidence/source.txt")],
        release_id="checksummed",
    )
    tampered_zip = tmp_path / "tampered.zip"
    with (
        zipfile.ZipFile(release_zip) as original,
        zipfile.ZipFile(
            tampered_zip, "w", compression=zipfile.ZIP_DEFLATED
        ) as tampered,
    ):
        for info in original.infolist():
            payload = (
                b"tampered"
                if info.filename == "evidence/source.txt"
                else original.read(info.filename)
            )
            tampered.writestr(info, payload)
    with pytest.raises(ValueError, match="embedded checksum/size"):
        validate_release_archive(tampered_zip)


def test_release_public_projection_removes_paths_exemplars_and_nonfinite_json(tmp_path):
    project = tmp_path / "project"
    run = project / "outputs" / "run-v12"
    run.mkdir(parents=True)
    report_json = run / "validation_report_v2.json"
    report_json.write_text(
        "{"
        f'"artifact_path":"{run}/evidence.csv",'
        '"example_rows":"[{\\"claim_id\\":\\"CL0000001234\\"}]",'
        '"metric":NaN}'
        "\n",
        encoding="utf-8",
    )
    report_csv = run / "validation_report_v2.csv"
    with report_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["metric", "example_rows", "artifact_path"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "metric": "diagnosis compatibility",
                "example_rows": '[{"patient_id":"P000341","provider_id":"H003217"}]',
                "artifact_path": str(run / "evidence.csv"),
            }
        )

    release_dir = tmp_path / "release"
    release_zip = tmp_path / "release.zip"
    result = build_revision_release(
        release_dir,
        release_zip,
        [
            ReleaseItem(report_json, "evidence/validation_report_v2.json"),
            ReleaseItem(report_csv, "evidence/validation_report_v2.csv"),
        ],
        release_id="public-projection",
        public_path_roots={"run": run, "project": project},
    )

    public_json = json.loads(
        (release_dir / "evidence" / "validation_report_v2.json").read_text(
            encoding="utf-8"
        )
    )
    assert public_json == {
        "artifact_path": "run://evidence.csv",
        "example_rows": None,
        "metric": None,
    }
    with (release_dir / "evidence" / "validation_report_v2.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        public_csv = next(csv.DictReader(handle))
    assert public_csv["example_rows"] == ""
    assert public_csv["artifact_path"] == "run://evidence.csv"
    transform = json.loads(
        (release_dir / "provenance" / "release_transform_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    records = {record["archive_path"]: record for record in transform["records"]}
    json_record = records["evidence/validation_report_v2.json"]
    csv_record = records["evidence/validation_report_v2.csv"]
    assert json_record["private_source_sha256"] == _sha(report_json)
    assert json_record["public_sha256"] == _sha(
        release_dir / "evidence" / "validation_report_v2.json"
    )
    assert json_record["transformations"]["nonfinite_json_values_replaced"] == 1
    assert json_record["transformations"]["row_exemplars_removed"] == 1
    assert csv_record["transformations"]["row_exemplars_removed"] == 1
    assert result["archive_validation"]["content_hygiene_status"] == "PASS"


@pytest.mark.parametrize(
    ("name", "payload", "error"),
    [
        ("duplicate.json", '{"value":1,"value":2}\n', "Duplicate JSON key"),
        ("unknown.txt", "/Users/someone/private/file.csv\n", "outside declared roots"),
        (
            "prefix-path.txt",
            "/Users/someone/project-secrets/claims.csv\n",
            "outside declared roots",
        ),
        ("row-id.txt", "claim CL0000001234\n", "row-level synthetic identifier"),
    ],
)
def test_release_public_projection_rejects_ambiguous_or_sensitive_content(
    tmp_path,
    name,
    payload,
    error,
):
    source = tmp_path / name
    source.write_text(payload, encoding="utf-8")
    roots = (
        {"project": Path("/Users/someone/project")}
        if name == "prefix-path.txt"
        else None
    )
    with pytest.raises(ValueError, match=error):
        build_revision_release(
            tmp_path / "release",
            tmp_path / "release.zip",
            [ReleaseItem(source, f"evidence/{name}")],
            release_id="reject-sensitive-content",
            public_path_roots=roots,
        )
    assert not (tmp_path / "release").exists()
    assert not (tmp_path / "release.zip").exists()


def test_release_rejects_sensitive_content_in_compressed_pdf_metadata(tmp_path):
    source = tmp_path / "benign-name.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.add_metadata({"/Subject": "/Users/someone/private/claims.csv CL0000001234"})
    with source.open("wb") as handle:
        writer.write(handle)
    with pytest.raises(ValueError, match="Release PDF contains an absolute local path"):
        build_revision_release(
            tmp_path / "release",
            tmp_path / "release.zip",
            [ReleaseItem(source, "manuscript/benign-name.pdf")],
            release_id="reject-pdf-leak",
        )


@pytest.mark.parametrize(
    "name", ["claims.parquet", "PATIENTS.CSV", "calibrated_scores.arrow"]
)
def test_release_rejects_row_level_dataset_names_across_formats(tmp_path, name):
    source = tmp_path / name
    source.write_bytes(b"opaque row-level table")
    with pytest.raises(ValueError, match="forbidden"):
        build_revision_release(
            tmp_path / "release",
            tmp_path / "release.zip",
            [ReleaseItem(source, f"evidence/{name}")],
            release_id="reject-row-table",
        )


@pytest.mark.parametrize(
    "leaked_value",
    [
        "onehot__provider_id_PRV001",
        "cat__claim_CLM000001",
        "PAT0001_extra",
        "category_123e4567-e89b-12d3-a456-426614174000_value",
    ],
)
def test_aggregate_asset_rejects_identifiers_at_underscore_delimiters(
    tmp_path,
    leaked_value,
):
    source = tmp_path / "aggregate.csv"
    source.write_text(f"feature,value\n{leaked_value},1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row-level identifiers"):
        _validate_aggregate_only_asset(source, "figure_source_csv")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {
                "status": "WARN",
                "warning_count": 1,
                "configured_threshold": "   ",
            },
            "lacks a configured threshold",
        ),
        (
            {"status": "WARN", "warning_count": 1, "numerator": ""},
            "lacks finite numeric semantics",
        ),
        (
            {"status": "WARN", "warning_count": 1, "denominator": 0},
            "positive denominator",
        ),
        (
            {
                "status": "EXPECTED_FRAUD_SIGNAL",
                "dataset_scope": "fraud_injected",
                "expected_fraud_signal_count": "",
                "unjustified_failure_count": 0,
            },
            "lacks complete finite numeric semantics",
        ),
        (
            {
                "status": "EXPECTED_FRAUD_SIGNAL",
                "dataset_scope": "fraud_injected",
                "expected_fraud_signal_count": 0,
                "unjustified_failure_count": 0,
            },
            "positive integer expected count",
        ),
        (
            {
                "status": "EXPECTED_FRAUD_SIGNAL",
                "dataset_scope": "fraud_injected",
                "expected_fraud_signal_count": 1,
                "unjustified_failure_count": 1,
            },
            "zero unjustified counts",
        ),
        (
            {
                "status": "EXPECTED_FRAUD_SIGNAL",
                "dataset_scope": "fraud_injected",
                "expected_fraud_signal_count": 1,
                "unjustified_failure_count": 0,
                "configured_threshold": "",
            },
            "lacks a configured threshold",
        ),
        (
            {"metric_or_check": "nan"},
            "unnamed evidence row",
        ),
        (
            {
                "evidence_class": "directly_calibrated_external",
                "directly_targeted": False,
            },
            "class/direct-targeting mismatch",
        ),
        (
            {"directly_targeted": "maybe"},
            "not an explicit boolean",
        ),
    ],
)
def test_release_rejects_incomplete_quantitative_validation_semantics(
    tmp_path,
    overrides,
    message,
):
    identifier = "Table3_quantitative_validation"
    kind, columns, _, row_count = CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier]
    source = tmp_path / "Table3_quantitative_validation_source.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row_number in range(row_count):
            row = {
                "evidence_class": "internal_structural_integrity",
                "metric_or_check": f"validation_check_{row_number}",
                "dataset_scope": (
                    "clean" if row_number < row_count // 2 else "fraud_injected"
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
            if row_number == 0:
                row.update(overrides)
            writer.writerow(row)

    entry = {"source_columns": list(columns), "source_row_count": row_count}
    with pytest.raises(ValueError, match=message):
        _validate_canonical_manuscript_source_csv(
            source,
            kind,
            identifier,
            entry,
        )


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tool_version(*argv):
    completed = subprocess.run(
        list(argv),
        check=True,
        capture_output=True,
        text=True,
    )
    return (completed.stdout or completed.stderr).strip().splitlines()[0]


def _tree_hashes(path):
    return {
        item.relative_to(path).as_posix(): _sha(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _execution_identity(project):
    inputs = []
    for directory_name in ["src", "configs", "data", "scripts", "tests"]:
        directory = project / directory_name
        if directory.exists():
            inputs.extend(
                path
                for path in directory.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix.lower() not in {".pyc", ".pyo"}
                and path.name != ".DS_Store"
            )
    inputs.extend(
        project / name
        for name in ["pyproject.toml", "requirements.txt", "requirements-dev.txt"]
    )
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    git_tree = subprocess.run(
        ["git", "rev-parse", "HEAD^{tree}"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    unsigned = {
        "schema_version": "revision-execution-identity-v2",
        "git_commit": git_commit,
        "git_tree": git_tree,
        "python_version": platform.python_version(),
        "platform": "test-platform",
        "dependency_versions": {
            name: (importlib.metadata.version("pypdf") if name == "pypdf" else "1.0")
            for name in sorted(REQUIRED_EXPERIMENT_DEPENDENCIES)
        },
        "installed_distribution_versions": {
            "pytest": importlib.metadata.version("pytest"),
            "ruff": importlib.metadata.version("ruff"),
        },
        "input_file_sha256": {
            path.relative_to(project).as_posix(): _sha(path) for path in sorted(inputs)
        },
    }
    canonical = json.dumps(
        unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return {
        **unsigned,
        "fingerprint_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def _write_release_asset_fixture(tmp_path, output_root, identity, run_ids):
    asset_root = output_root / "manuscript_assets"
    asset_root.mkdir()
    script = tmp_path / "scripts" / "generate_v12_manuscript_assets.py"
    script.parent.mkdir(exist_ok=True)
    script.write_text("print('asset fixture')\n", encoding="utf-8")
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

    def write_profile_csv(path, identifier):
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
                    writer.writerow([f"aggregate_{row_number}" for _ in columns])

    figure_assets = []
    for identifier in figure_ids:
        figure_dir = tmp_path / "jdsa_manuscript_v12_revision" / "figures"
        figure_source = figure_dir / "source_data" / f"{identifier}_source.csv"
        figure_png = figure_dir / f"{identifier}.png"
        figure_pdf = figure_dir / f"{identifier}.pdf"
        caption = figure_dir / "captions" / f"{identifier}_caption.json"
        write_profile_csv(figure_source, identifier)
        figure_png.parent.mkdir(parents=True, exist_ok=True)
        caption.parent.mkdir(parents=True, exist_ok=True)
        _write_test_png(figure_png)
        _write_test_pdf(figure_pdf)
        _, columns, _, row_count = CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier]
        scenario_ids = list(CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][1])
        caption.write_text(
            json.dumps(
                {
                    "figure_id": identifier,
                    "manuscript_label": CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][
                        0
                    ],
                    "caption": "Verified figure.",
                    "scenario_ids": scenario_ids,
                    "run_ids": {
                        scenario_id: run_ids[scenario_id]
                        for scenario_id in scenario_ids
                    },
                    "source_dependencies": {
                        relative: {
                            "sha256": _sha(output_root / relative),
                            "size_bytes": (output_root / relative).stat().st_size,
                        }
                        for relative in CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][
                            2
                        ]
                    },
                    "source_columns": list(columns),
                    "source_row_count": row_count,
                }
            ),
            encoding="utf-8",
        )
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
        table_dir = tmp_path / "jdsa_manuscript_v12_revision" / "tables"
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

    manuscript_dir = tmp_path / "jdsa_manuscript_v12_revision"
    response_dir = tmp_path / "revision_response"
    submitted_dir = tmp_path / "jdsa_manuscript_v11_final"
    manuscript_dir.mkdir(exist_ok=True)
    response_dir.mkdir()
    submitted_dir.mkdir()
    submitted_tex = submitted_dir / "manuscript.tex"
    submitted_tex.write_text(
        "\\documentclass{article}\\begin{document}v11\\end{document}\n",
        encoding="utf-8",
    )
    clean_pdf = manuscript_dir / "manuscript.pdf"
    marked_pdf = manuscript_dir / "manuscript_marked.pdf"
    response_pdf = response_dir / "response_to_reviewers.pdf"
    for path in [clean_pdf, marked_pdf, response_pdf]:
        _write_test_pdf(path)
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
    clean_tex = manuscript_dir / "manuscript.tex"
    marked_tex = manuscript_dir / "manuscript_marked.tex"
    response_tex = response_dir / "response_to_reviewers.tex"
    bibliography = manuscript_dir / "references.bib"
    document_class = manuscript_dir / "sn-jnl.cls"
    bibliography_style = manuscript_dir / "sn-basic.bst"
    bibliography.write_text("@article{x, title={Verified}}\n", encoding="utf-8")
    document_class.write_text("% verified class fixture\n", encoding="utf-8")
    bibliography_style.write_text("% verified bibliography fixture\n", encoding="utf-8")
    clean_tex.write_text(manuscript_text, encoding="utf-8")
    marked_tex.write_text(
        manuscript_text + "\\DIFaddbegin \\DIFadd{revision}\\DIFaddend\n",
        encoding="utf-8",
    )
    response_tex.write_text(
        "\\documentclass{article}\\begin{document}Response\\end{document}\n",
        encoding="utf-8",
    )
    logs = []
    compiled_outputs = []
    commands = []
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
    for command_name, output_name, tex_path in compile_specs:
        outdir = asset_root / "latex_compile" / output_name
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
        log = asset_root / f"{sequence:02d}_{command_name}.log"
        log.write_text(log_text, encoding="utf-8")
        logs.append(log)
        produced_outputs = []
        if compiled_pdf is not None:
            produced_outputs.append(
                {
                    "project_relative": compiled_pdf.relative_to(tmp_path).as_posix(),
                    "sha256": _sha(compiled_pdf),
                    "size_bytes": compiled_pdf.stat().st_size,
                    "page_count": 1,
                }
            )
        commands.append(
            {
                "argv": argv,
                "exit_code": 0,
                "log_project_relative": log.relative_to(tmp_path).as_posix(),
                "log_sha256": _sha(log),
                "log_size_bytes": log.stat().st_size,
                "name": command_name,
                "produced_outputs": produced_outputs,
                "semantic_status": "PASS",
                "sequence": sequence,
                "status": "PASS",
            }
        )
    test_evidence = asset_root / "test_evidence.json"
    compile_inputs = _manuscript_compile_input_closure(tmp_path)
    test_evidence.write_text(
        json.dumps(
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
                "cwd": str(tmp_path),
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
                    "project_relative": (output_root / "execution_identity.json")
                    .relative_to(tmp_path)
                    .as_posix(),
                    "sha256": _sha(output_root / "execution_identity.json"),
                    "size_bytes": (output_root / "execution_identity.json")
                    .stat()
                    .st_size,
                    "fingerprint_sha256": identity["fingerprint_sha256"],
                    "git_commit": identity["git_commit"],
                    "git_tree": identity["git_tree"],
                },
                "required_profile_shape_valid": True,
                "tool_versions": {
                    "python": platform.python_version(),
                    "pytest": importlib.metadata.version("pytest"),
                    "ruff": importlib.metadata.version("ruff"),
                    "tectonic": subprocess.run(
                        ["tectonic", "--version"],
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout.strip(),
                },
            }
        ),
        encoding="utf-8",
    )
    pdf_qa = asset_root / "pdf_qa.json"
    rendered_pages = []
    inspected_pages = []
    for document_id, path in [
        ("clean_manuscript", clean_pdf),
        ("marked_manuscript", marked_pdf),
        ("reviewer_response", response_pdf),
    ]:
        render = asset_root / f"{path.stem}_page_001.png"
        _write_test_png(render)
        source_relative = path.relative_to(tmp_path).as_posix()
        render_hash = _sha(render)
        render_record = {
            "height_pixels": 1,
            "inspection_key": (f"{source_relative}#page=1#render_sha256={render_hash}"),
            "inspected": True,
            "page_number": 1,
            "render_project_relative": render.relative_to(tmp_path).as_posix(),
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
    attestation = asset_root / "inspection_attestation.json"
    attestation.write_text(
        json.dumps(
            {
                "schema_version": "pdf-visual-inspection-attestation-v1",
                "inspected_pages": inspected_pages,
            }
        ),
        encoding="utf-8",
    )
    pdf_qa.write_text(
        json.dumps(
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
                    tmp_path
                ).as_posix(),
                "inspection_attestation_sha256": _sha(attestation),
                "inspection_attestation_size_bytes": attestation.stat().st_size,
                "execution_identity": {
                    "project_relative": (output_root / "execution_identity.json")
                    .relative_to(tmp_path)
                    .as_posix(),
                    "sha256": _sha(output_root / "execution_identity.json"),
                    "size_bytes": (output_root / "execution_identity.json")
                    .stat()
                    .st_size,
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
                        "source_project_relative": path.relative_to(
                            tmp_path
                        ).as_posix(),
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
            }
        ),
        encoding="utf-8",
    )
    files = [
        (
            "figure_generation_script",
            script,
            "scripts/generate_v12_manuscript_assets.py",
        ),
        *(
            record
            for identifier, _, source, png, pdf, caption_path in figure_assets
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
                    caption_path,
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
            test_evidence.relative_to(tmp_path).as_posix(),
        ),
        *(("test_evidence", log, log.relative_to(tmp_path).as_posix()) for log in logs),
        *(
            (
                "test_evidence",
                compiled_pdf,
                compiled_pdf.relative_to(tmp_path).as_posix(),
            )
            for command_name, compiled_pdf in compiled_outputs
        ),
        ("pdf_qa_report", pdf_qa, pdf_qa.relative_to(tmp_path).as_posix()),
        (
            "pdf_qa_report",
            attestation,
            attestation.relative_to(tmp_path).as_posix(),
        ),
        *(
            (
                "pdf_qa_report",
                tmp_path / render_record["render_project_relative"],
                str(render_record["render_project_relative"]),
            )
            for _, _, render_record in rendered_pages
        ),
    ]
    descriptors = [
        {
            "artifact_kind": kind,
            "source_project_relative": path.relative_to(tmp_path).as_posix(),
            "archive_path": archive_path,
            "sha256": _sha(path),
            "size_bytes": path.stat().st_size,
        }
        for kind, path, archive_path in files
    ]

    def asset_dependencies(identifier):
        return {
            relative: {
                "sha256": _sha(output_root / relative),
                "size_bytes": (output_root / relative).stat().st_size,
            }
            for relative in CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][2]
        }

    for identifier, label, source, _, _, caption_path in figure_assets:
        columns = list(CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][1])
        row_count = CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][3]
        scenario_ids = list(CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][1])
        dependencies = asset_dependencies(identifier)
        caption_path.write_text(
            json.dumps(
                {
                    "figure_id": identifier,
                    "manuscript_label": label,
                    "caption": "Verified figure.",
                    "scenario_ids": scenario_ids,
                    "run_ids": {
                        scenario_id: run_ids[scenario_id]
                        for scenario_id in scenario_ids
                    },
                    "source_dependencies": dependencies,
                    "source_columns": columns,
                    "source_row_count": row_count,
                }
            ),
            encoding="utf-8",
        )
        source_relative = caption_path.relative_to(tmp_path).as_posix()
        descriptor = next(
            value
            for value in descriptors
            if value["source_project_relative"] == source_relative
        )
        descriptor["sha256"] = _sha(caption_path)
        descriptor["size_bytes"] = caption_path.stat().st_size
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
        test_evidence.relative_to(tmp_path).as_posix(),
        *[log.relative_to(tmp_path).as_posix() for log in logs],
        *[
            compiled_pdf.relative_to(tmp_path).as_posix()
            for command_name, compiled_pdf in compiled_outputs
        ],
    ]
    pdf_qa_report_archive_paths = [
        pdf_qa.relative_to(tmp_path).as_posix(),
        attestation.relative_to(tmp_path).as_posix(),
        *[
            str(render_record["render_project_relative"])
            for _, _, render_record in rendered_pages
        ],
    ]
    generation_base = [
        "python",
        "scripts/generate_v12_manuscript_assets.py",
        "--project-root",
        ".",
        "--output-root",
        output_root.relative_to(tmp_path).as_posix(),
        "--manuscript-dir",
        "jdsa_manuscript_v12_revision",
        "--overwrite",
    ]
    descriptor_by_archive = {
        str(descriptor["archive_path"]): descriptor for descriptor in descriptors
    }
    for flag, archive_paths in [
        ("--manuscript-source", manuscript_source_archive_paths),
        ("--test-evidence", [test_evidence_archive_paths[0]]),
        ("--pdf-qa-report", [pdf_qa_report_archive_paths[0]]),
    ]:
        for archive_path in sorted(archive_paths):
            generation_base.extend(
                [
                    flag,
                    str(descriptor_by_archive[archive_path]["source_project_relative"]),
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
    for identifier, label, _, _, _, caption_path in figure_assets:
        columns = list(CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][1])
        row_count = CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][3]
        scenario_ids = list(CANONICAL_MANUSCRIPT_ASSET_BINDINGS[identifier][1])
        caption_path.write_text(
            json.dumps(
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
                        scenario_id: run_ids[scenario_id]
                        for scenario_id in scenario_ids
                    },
                    "source_dependencies": asset_dependencies(identifier),
                    "generation_argv": [
                        *generation_base,
                        "--figure-id",
                        identifier,
                    ],
                }
            ),
            encoding="utf-8",
        )
        source_relative = caption_path.relative_to(tmp_path).as_posix()
        descriptor = next(
            value
            for value in descriptors
            if value["source_project_relative"] == source_relative
        )
        descriptor["sha256"] = _sha(caption_path)
        descriptor["size_bytes"] = caption_path.stat().st_size
    refreshed_test_evidence = json.loads(test_evidence.read_text(encoding="utf-8"))
    refreshed_compile_inputs = _manuscript_compile_input_closure(tmp_path)
    refreshed_test_evidence["compile_input_files"] = refreshed_compile_inputs
    refreshed_test_evidence["compile_input_tree_sha256"] = (
        _manuscript_compile_input_tree_sha256(refreshed_compile_inputs)
    )
    test_evidence.write_text(
        json.dumps(refreshed_test_evidence),
        encoding="utf-8",
    )
    test_descriptor = next(
        value
        for value in descriptors
        if value["source_project_relative"]
        == test_evidence.relative_to(tmp_path).as_posix()
    )
    test_descriptor["sha256"] = _sha(test_evidence)
    test_descriptor["size_bytes"] = test_evidence.stat().st_size
    manifest = asset_root / "manuscript_asset_manifest.json"
    manifest.write_text(
        json.dumps(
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
                "artifacts": descriptors,
                "figures": [
                    {
                        "figure_id": identifier,
                        "manuscript_label": label,
                        "latex_path": f"figures/{identifier}.pdf",
                        "source_csv_archive_path": (
                            "jdsa_manuscript_v12_revision/figures/source_data/"
                            f"{identifier}_source.csv"
                        ),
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
                        "source_row_count": (
                            CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][3]
                        ),
                        "generation_argv": [
                            *generation_base,
                            "--figure-id",
                            identifier,
                        ],
                        "generation_script_archive_path": (
                            "scripts/generate_v12_manuscript_assets.py"
                        ),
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
                        "generated_tex_archive_path": (
                            f"jdsa_manuscript_v12_revision/tables/{identifier}.tex"
                        ),
                        "source_columns": list(
                            CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][1]
                        ),
                        "source_row_count": (
                            CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES[identifier][3]
                        ),
                        "generation_argv": [
                            *generation_base,
                            "--table-id",
                            identifier,
                        ],
                        "generation_script_archive_path": (
                            "scripts/generate_v12_manuscript_assets.py"
                        ),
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
            }
        ),
        encoding="utf-8",
    )
    registry_records = [
        {
            "source_project_relative": descriptor["source_project_relative"],
            "archive_path": descriptor["archive_path"],
            "artifact_kind": descriptor["artifact_kind"],
            "source_sha256": descriptor["sha256"],
            "source_size_bytes": descriptor["size_bytes"],
            "public_transform": "deterministic-public-projection-v1",
        }
        for descriptor in descriptors
    ]
    registry_records.append(
        {
            "source_project_relative": manifest.relative_to(tmp_path).as_posix(),
            "archive_path": "manuscript_assets/manuscript_asset_manifest.json",
            "artifact_kind": "manuscript_asset_manifest",
            "source_sha256": _sha(manifest),
            "source_size_bytes": manifest.stat().st_size,
            "public_transform": "deterministic-public-projection-v1",
        }
    )
    return registry_records


def test_manuscript_release_contract_requires_all_scenarios_and_registry_bindings(
    tmp_path,
):
    output_root = tmp_path / "revision_outputs"
    output_root.mkdir()
    observation_start = "2024-04-01"
    observation_end = "2025-03-31"
    generation_config_text = (
        "n_patients: 50000\n"
        "n_episodes: 150000\n"
        f'start_date: "{observation_start}"\n'
        f'end_date: "{observation_end}"\n'
    )
    observation_tables = {
        "patients.csv": "patient_id\nP1\n",
        "providers.csv": "provider_id\nH1\n",
        "provider_specialties.csv": ("provider_id,specialty\nH1,internal_medicine\n"),
        "episodes.csv": (
            "episode_id,episode_start_date,episode_end_date,start_date,end_date\n"
            f"E1,{observation_start},{observation_start},{observation_start},{observation_start}\n"
            f"E2,{observation_end},{observation_end},{observation_end},{observation_end}\n"
        ),
        "claims.csv": (
            f"claim_id,claim_date\nCL1,{observation_start}\nCL2,{observation_end}\n"
        ),
        "claim_diagnoses.csv": (
            "claim_diagnosis_id,onset_date\n"
            f"CDX1,{observation_start}\n"
            f"CDX2,{observation_end}\n"
        ),
        "claim_procedures.csv": (
            "claim_procedure_id,service_date\n"
            f"CPR1,{observation_start}\n"
            f"CPR2,{observation_end}\n"
        ),
        "claim_drugs.csv": (
            "claim_drug_id,prescription_date\n"
            f"CDR1,{observation_start}\n"
            f"CDR2,{observation_end}\n"
        ),
        "claim_dpc.csv": (
            "claim_dpc_id,admission_date,discharge_date\n"
            f"DPC1,{observation_start},{observation_start}\n"
            f"DPC2,{observation_end},{observation_end}\n"
        ),
    }
    observation_zero_counts = {
        "claims.claim_date": 0,
        "episodes.episode_start_date": 0,
        "episodes.episode_end_date": 0,
        "episodes.start_date": 0,
        "episodes.end_date": 0,
        "claim_diagnoses.onset_date": 0,
        "claim_procedures.service_date": 0,
        "claim_drugs.prescription_date": 0,
        "claim_dpc.admission_date": 0,
        "claim_dpc.discharge_date": 0,
    }
    observation_audit = {
        "configured_start_date": observation_start,
        "configured_end_date": observation_end,
        "clean_observed_start_date": observation_start,
        "clean_observed_end_date": observation_end,
        "final_claim_date_min": observation_start,
        "final_claim_date_max": observation_end,
        "out_of_window_counts": observation_zero_counts,
        "status": "PASS",
        "boundary_semantics": (
            "All injected claim and service dates remain within the configured "
            "generation window; manuscript runs additionally require clean claim "
            "support on the configured end date."
        ),
    }
    split_boundaries = {
        "train_end": "2024-09-30",
        "calibration_start": "2024-10-02",
        "calibration_end": "2024-12-31",
        "final_test_start": "2025-01-02",
        "final_test_end": observation_end,
    }
    observation_contract = {
        "configured_start_date": observation_start,
        "configured_end_date": observation_end,
        "feature_mart_start_date": observation_start,
        "feature_mart_end_date": observation_end,
        "final_test_end_date": observation_end,
        "status": "PASS",
    }
    readiness_observation_checks = [
        {
            "check": name,
            "status": "PASS",
            "severity": "critical",
            "rows_failed": 0,
            "details": "",
        }
        for name in [
            "observation_config_and_feature_mart_exist",
            "feature_mart_dates_within_generation_window",
            "fraud_observation_window_audit_reconciles",
            "ml_final_test_within_observation_window:ml",
        ]
    ]

    def stage_result(stage):
        if stage == "model":
            return {"observation_window_contract": observation_contract}
        if stage == "readiness":
            return {
                "readiness_status": "PASS",
                "mode": "manuscript",
                "checks": readiness_observation_checks,
            }
        return {}

    run_ids = {}
    completion_hashes = {}
    for index, scenario_id in enumerate(REQUIRED_V12_SCENARIO_IDS):
        scenario = output_root / scenario_id
        generate = scenario / "generate"
        features = scenario / "features"
        model = scenario / "model"
        report = scenario / "report"
        readiness = scenario / "readiness"
        checkpoints = scenario / "checkpoints"
        generate.mkdir(parents=True)
        features.mkdir()
        model.mkdir()
        report.mkdir()
        readiness.mkdir()
        checkpoints.mkdir()
        generation_run_id = f"run-{index}"
        model_run_id = f"experiment-{index}"
        (generate / "manifest.json").write_text(
            json.dumps({"run_id": generation_run_id}), encoding="utf-8"
        )
        (generate / "generation_config.yaml").write_text(
            generation_config_text,
            encoding="utf-8",
        )
        for name, content in observation_tables.items():
            (generate / name).write_text(content, encoding="utf-8")
        if scenario_id == "marginal_comparator_seed_202604":
            primary = output_root / "primary_seed_202604"
            primary_generation = primary / "generate"
            primary_tree = _tree_hashes(primary_generation)
            binding = {
                "scenario_id": "primary_seed_202604",
                "scenario_completion_sha256": _sha(
                    primary / "scenario_completion.json"
                ),
                "generate_checkpoint_sha256": _sha(
                    primary / "checkpoints" / "generate.json"
                ),
                "generate_tree_sha256": hashlib.sha256(
                    json.dumps(
                        primary_tree, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8")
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
            (generate / "comparator_source_binding.json").write_text(
                json.dumps(binding), encoding="utf-8"
            )
            (generate / "marginal_generator_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": "marginal-generator-v1",
                        "comparator_name": (
                            "clinically_stratified_provider_permutation"
                        ),
                        "source_semantics": "valid clean synthetic run",
                        "fraud_injected_during_comparator_build": False,
                        "requires_same_downstream_fraud_and_ml_protocol": True,
                        "primary_source_binding": binding,
                    }
                ),
                encoding="utf-8",
            )
        access = {
            "schema_version": "final-test-access-ledger-v2",
            "protocol_version": "v12_frozen_temporal",
            "access_limit": 1,
            "access_count": 1,
            "status": "FINAL_TEST_EVALUATED_ONCE",
            "evaluation_completed_at": "2026-01-01T00:00:00+00:00",
        }
        access_path = model / "final_test_access.json"
        access_path.write_text(json.dumps(access), encoding="utf-8")
        ledger_path = checkpoints / "final_test_access.json"
        ledger_path.write_text(json.dumps(access), encoding="utf-8")
        (model / "experiment_manifest.json").write_text(
            json.dumps(
                {
                    "experiment_id": model_run_id,
                    "protocol_version": "v12_frozen_temporal",
                    "final_test_access_count": 1,
                    "final_test_evaluation_scope": (
                        "untouched_final_temporal_interval"
                    ),
                    "final_test_access_sha256": _sha(access_path),
                    "durable_final_test_ledger_file": str(ledger_path.resolve()),
                    "durable_final_test_ledger_sha256": _sha(ledger_path),
                }
            ),
            encoding="utf-8",
        )
        (scenario / "scenario_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "revision-orchestration-v2",
                    "scenario": {
                        "scenario_id": scenario_id,
                        "n_patients": 50_000,
                        "n_episodes": 150_000,
                    },
                    "stage_order": list(REVISION_STAGE_ORDER),
                    "stage_input_fingerprints": {
                        stage: "pending" for stage in REVISION_STAGE_ORDER
                    },
                }
            ),
            encoding="utf-8",
        )
        (generate / "file_hashes_data.json").write_text("{}", encoding="utf-8")
        (generate / "clean_row_inventory.json").write_text("{}", encoding="utf-8")
        (generate / "injected_row_inventory.json").write_text("{}", encoding="utf-8")
        (generate / "performance_report.json").write_text("{}", encoding="utf-8")
        (generate / "provider_linkage_diagnostics.csv").write_text(
            "metric,value\nx,0\n", encoding="utf-8"
        )
        (generate / "provider_linkage_manifest.json").write_text("{}", encoding="utf-8")
        fraud_dir = generate / "fraud_injected"
        fraud_dir.mkdir()
        (fraud_dir / "fraud_prevalence_reconciliation.json").write_text(
            json.dumps({"observation_window_audit": observation_audit}),
            encoding="utf-8",
        )
        for name, content in observation_tables.items():
            (fraud_dir / name).write_text(content, encoding="utf-8")
        (fraud_dir / "fraud_mechanism_reconciliation.csv").write_text(
            "metric,value\nx,0\n", encoding="utf-8"
        )
        (fraud_dir / "fraud_subtype_reconciliation.csv").write_text(
            "metric,value\nx,0\n", encoding="utf-8"
        )
        for scope in ["validation_clean", "validation_injected"]:
            validation = generate / scope
            validation.mkdir()
            (validation / "dataset_manifest.json").write_text("{}", encoding="utf-8")
            (validation / "validation_report_v2.json").write_text(
                "{}", encoding="utf-8"
            )
            (validation / "validation_report_v2.csv").write_text(
                "metric,value\nx,0\n", encoding="utf-8"
            )
            (validation / "reference_fidelity_report.csv").write_text(
                "metric,value\nx,0\n", encoding="utf-8"
            )
            (validation / "privacy_report.csv").write_text(
                "metric,value\nx,0\n", encoding="utf-8"
            )
        (features / "feature_lineage.csv").write_text(
            "feature,source\nx,test\n", encoding="utf-8"
        )
        (features / "feature_mart_claim_level.csv").write_text(
            f"claim_date\n{observation_start}\n{observation_end}\n",
            encoding="utf-8",
        )
        (model / "split_manifest.json").write_text(
            json.dumps({"boundaries": split_boundaries}),
            encoding="utf-8",
        )
        (model / "frozen_policy.json").write_text("{}", encoding="utf-8")
        (model / "resolved_ml_config.json").write_text("{}", encoding="utf-8")
        (model / "nested_cv_summary.csv").write_text(
            "metric,value\nx,0\n", encoding="utf-8"
        )
        (model / "fold_metrics.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (model / "inner_cv_trials.csv").write_text(
            "metric,value\nx,0\n", encoding="utf-8"
        )
        (model / "metrics_summary.csv").write_text(
            "metric,value\nx,0\n", encoding="utf-8"
        )
        (model / "top_k_metrics.csv").write_text(
            "metric,value\nx,0\n", encoding="utf-8"
        )
        (model / "final_test_partition_evidence.json").write_text(
            "{}", encoding="utf-8"
        )
        (model / "per_mechanism_metrics.csv").write_text(
            "metric,value\nx,0\n", encoding="utf-8"
        )
        (model / "challenge_shifted_distribution.csv").write_text(
            "metric,value\nx,0\n", encoding="utf-8"
        )
        (model / "final_selected_vs_simple_comparator.csv").write_text(
            "metric,value\nx,0\n", encoding="utf-8"
        )
        (report / "figure.png").write_bytes(b"png")
        (readiness / "dataset_card.json").write_text("{}", encoding="utf-8")
        (readiness / "dataset_card.md").write_text("# Dataset card\n", encoding="utf-8")
        for required_paths in REQUIRED_SCENARIO_ARTIFACT_PATHS.values():
            for relative in required_paths:
                required_path = scenario / relative
                if required_path.exists():
                    continue
                required_path.parent.mkdir(parents=True, exist_ok=True)
                if required_path.suffix == ".csv":
                    required_path.write_text("metric,value\nx,0\n", encoding="utf-8")
                else:
                    required_path.write_text("{}", encoding="utf-8")
        canonical_asset_dependencies = {
            relative
            for _, _, dependencies in CANONICAL_MANUSCRIPT_ASSET_BINDINGS.values()
            for relative in dependencies
            if relative.startswith(f"{scenario_id}/")
        }
        for dependency_relative in canonical_asset_dependencies:
            dependency_path = output_root / dependency_relative
            if dependency_path.exists():
                continue
            dependency_path.parent.mkdir(parents=True, exist_ok=True)
            if dependency_path.suffix == ".csv":
                dependency_path.write_text("metric,value\nx,0\n", encoding="utf-8")
            else:
                dependency_path.write_text("{}", encoding="utf-8")
        checkpoint_hashes = {}
        for stage in ["generate", "features", "model", "report", "readiness"]:
            checkpoint = checkpoints / f"{stage}.json"
            checkpoint.write_text(
                json.dumps(
                    {
                        "status": "COMPLETE",
                        "input_fingerprint": "pending",
                        "output_hashes": _tree_hashes(scenario / stage),
                        "result": stage_result(stage),
                    }
                ),
                encoding="utf-8",
            )
            checkpoint_hashes[stage] = _sha(checkpoint)
        completion = scenario / "scenario_completion.json"
        completion.write_text(
            json.dumps(
                {
                    "scenario_id": scenario_id,
                    "status": "COMPLETE",
                    "stage_count": 5,
                    "stages": ["generate", "features", "model", "report", "readiness"],
                    "stage_checkpoint_sha256": checkpoint_hashes,
                }
            ),
            encoding="utf-8",
        )
        completion_hashes[scenario_id] = _sha(completion)
        run_ids[scenario_id] = {
            "generation_run_id": generation_run_id,
            "model_experiment_id": model_run_id,
        }
    aggregate = output_root / "aggregate_primary"
    aggregate.mkdir()
    aggregate_payload = aggregate / "multi_seed_summary.csv"
    aggregate_payload.write_text("metric,mean\npr_auc,0.5\n", encoding="utf-8")
    multi_seed_values = aggregate / "multi_seed_values.csv"
    multi_seed_values.write_text(
        "scenario_id,value\n"
        + "".join(
            f"{scenario_id},0\n" for scenario_id in REQUIRED_V12_SCENARIO_IDS[:5]
        ),
        encoding="utf-8",
    )
    for aggregate_name in sorted(
        CANONICAL_MULTI_SEED_ARTIFACT_NAMES
        - {"multi_seed_summary.csv", "multi_seed_values.csv"}
    ):
        if aggregate_name == "multi_seed_exclusions.csv":
            (aggregate / aggregate_name).write_text(
                ",".join(MULTI_SEED_EXCLUSION_COLUMNS) + "\n",
                encoding="utf-8",
            )
        else:
            (aggregate / aggregate_name).write_text(
                "metric,value\nx,0\n",
                encoding="utf-8",
            )
    (aggregate / "multi_seed_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "multi-seed-aggregate-v3",
                "status": "COMPLETE",
                "required_seed_count": 5,
                "included_seed_count": 5,
                "excluded_seed_count": 0,
                "source_scenario_completion_sha256": {
                    scenario_id: completion_hashes[scenario_id]
                    for scenario_id in REQUIRED_V12_SCENARIO_IDS[:5]
                },
                "artifact_sha256": {
                    name: _sha(aggregate / name)
                    for name in sorted(CANONICAL_MULTI_SEED_ARTIFACT_NAMES)
                },
            }
        ),
        encoding="utf-8",
    )
    (output_root / "orchestration_completion.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE_ALL_REQUIRED_SCENARIOS",
                "missing_or_incomplete_required_scenarios": [],
            }
        ),
        encoding="utf-8",
    )
    preferred_suffix = {
        "v12_config": ".yaml",
        "dependency_versions": ".txt",
        "code_commit": ".txt",
        "clean_manuscript_pdf": ".pdf",
        "marked_manuscript_pdf": ".pdf",
        "reviewer_response_pdf": ".pdf",
        "release_readme": ".md",
        "known_limitations": ".md",
        "sensitivity_result": ".csv",
        "comparator_result": ".csv",
        "generated_table": ".tex",
    }
    artifacts = []
    global_sources = tmp_path / "release_sources"
    global_sources.mkdir()
    configs = tmp_path / "configs"
    configs.mkdir()
    for name in REQUIRED_V12_CONFIG_NAMES:
        (configs / name).write_text(
            generation_config_text
            if name == "manuscript_generation_v12.yaml"
            else "version: v12\n",
            encoding="utf-8",
        )
    (tmp_path / "README.md").write_text("# Release\n", encoding="utf-8")
    revision_work = tmp_path / "revision_work"
    revision_work.mkdir()
    (revision_work / "known_limitations.md").write_text(
        "# Known limitations\n", encoding="utf-8"
    )
    for name in ["pyproject.toml", "requirements.txt", "requirements-dev.txt"]:
        (tmp_path / name).write_text(
            "verified dependency specification\n", encoding="utf-8"
        )
    source_root = tmp_path / "src"
    source_root.mkdir()
    (source_root / "revision_fixture.py").write_text("VALUE = 1\n", encoding="utf-8")
    scripts_root = tmp_path / "scripts"
    scripts_root.mkdir()
    (scripts_root / "generate_v12_manuscript_assets.py").write_text(
        "print('asset fixture')\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "add",
            "src",
            "configs",
            "scripts",
            "pyproject.toml",
            "requirements.txt",
            "requirements-dev.txt",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Revision Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture identity",
        ],
        cwd=tmp_path,
        check=True,
    )
    execution_identity = _execution_identity(tmp_path)
    (output_root / "execution_identity.json").write_text(
        json.dumps(execution_identity),
        encoding="utf-8",
    )
    fingerprint = execution_identity["fingerprint_sha256"]
    for scenario_id in REQUIRED_V12_SCENARIO_IDS:
        scenario = output_root / scenario_id
        scenario_manifest = json.loads(
            (scenario / "scenario_manifest.json").read_text(encoding="utf-8")
        )
        scenario_manifest["stage_input_fingerprints"] = {
            stage: fingerprint for stage in REVISION_STAGE_ORDER
        }
        (scenario / "scenario_manifest.json").write_text(
            json.dumps(scenario_manifest),
            encoding="utf-8",
        )

    def refresh_scenario_evidence(scenario_id, scenario_fingerprint=fingerprint):
        scenario = output_root / scenario_id
        checkpoint_hashes = {}
        for stage in REVISION_STAGE_ORDER:
            checkpoint = scenario / "checkpoints" / f"{stage}.json"
            checkpoint.write_text(
                json.dumps(
                    {
                        "status": "COMPLETE",
                        "input_fingerprint": scenario_fingerprint,
                        "output_hashes": _tree_hashes(scenario / stage),
                        "result": stage_result(stage),
                    }
                ),
                encoding="utf-8",
            )
            checkpoint_hashes[stage] = _sha(checkpoint)
        completion = scenario / "scenario_completion.json"
        completion.write_text(
            json.dumps(
                {
                    "scenario_id": scenario_id,
                    "status": "COMPLETE",
                    "stage_count": len(REVISION_STAGE_ORDER),
                    "stages": list(REVISION_STAGE_ORDER),
                    "stage_checkpoint_sha256": checkpoint_hashes,
                }
            ),
            encoding="utf-8",
        )
        completion_hashes[scenario_id] = _sha(completion)

    for scenario_id in REQUIRED_V12_SCENARIO_IDS:
        if scenario_id != "marginal_comparator_seed_202604":
            refresh_scenario_evidence(scenario_id)
    primary = output_root / "primary_seed_202604"
    primary_generation = primary / "generate"
    primary_tree = _tree_hashes(primary_generation)
    comparator_binding = {
        "scenario_id": "primary_seed_202604",
        "scenario_completion_sha256": _sha(primary / "scenario_completion.json"),
        "generate_checkpoint_sha256": _sha(primary / "checkpoints" / "generate.json"),
        "generate_tree_sha256": hashlib.sha256(
            json.dumps(primary_tree, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest(),
        "clean_source_table_sha256": {
            name: _sha(primary_generation / name)
            for name in sorted(CLEAN_COMPARATOR_SOURCE_TABLE_NAMES)
        },
    }
    comparator_generate = output_root / "marginal_comparator_seed_202604" / "generate"
    (comparator_generate / "comparator_source_binding.json").write_text(
        json.dumps(comparator_binding),
        encoding="utf-8",
    )
    (comparator_generate / "marginal_generator_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "marginal-generator-v1",
                "comparator_name": "clinically_stratified_provider_permutation",
                "source_semantics": "valid clean synthetic run",
                "fraud_injected_during_comparator_build": False,
                "requires_same_downstream_fraud_and_ml_protocol": True,
                "primary_source_binding": comparator_binding,
            }
        ),
        encoding="utf-8",
    )
    comparator_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "execution_fingerprint": fingerprint,
                "source_binding": comparator_binding,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    comparator_scenario = output_root / "marginal_comparator_seed_202604"
    comparator_manifest_path = comparator_scenario / "scenario_manifest.json"
    comparator_scenario_manifest = json.loads(
        comparator_manifest_path.read_text(encoding="utf-8")
    )
    comparator_scenario_manifest["stage_input_fingerprints"] = {
        stage: comparator_fingerprint for stage in REVISION_STAGE_ORDER
    }
    comparator_manifest_path.write_text(
        json.dumps(comparator_scenario_manifest),
        encoding="utf-8",
    )
    refresh_scenario_evidence(
        "marginal_comparator_seed_202604",
        comparator_fingerprint,
    )
    aggregate_manifest_path = aggregate / "multi_seed_manifest.json"
    aggregate_manifest = json.loads(aggregate_manifest_path.read_text(encoding="utf-8"))
    aggregate_manifest["source_scenario_completion_sha256"] = {
        scenario_id: completion_hashes[scenario_id]
        for scenario_id in REQUIRED_V12_SCENARIO_IDS[:5]
    }
    aggregate_manifest_path.write_text(
        json.dumps(aggregate_manifest),
        encoding="utf-8",
    )
    manuscript_artifacts = output_root / "manuscript_artifacts"
    manuscript_artifacts.mkdir()
    derived_sources = {
        "sensitivity_result": manuscript_artifacts / "sensitivity_results.csv",
        "comparator_result": manuscript_artifacts / "comparator_results.csv",
        "figure_source_data": manuscript_artifacts / "figure_source_data.json",
        "generated_table": manuscript_artifacts / "generated_table.tex",
    }
    derived_sources["sensitivity_result"].write_text(
        "scenario_id,pr_auc\n"
        + "".join(
            f"{scenario_id},0.5\n" for scenario_id in REQUIRED_SENSITIVITY_SCENARIO_IDS
        ),
        encoding="utf-8",
    )
    derived_sources["comparator_result"].write_text(
        "comparison_role,scenario_id,pr_auc\n"
        "corrected_primary_generator,primary_seed_202604,0.5\n"
        "marginal_independent_generator,marginal_comparator_seed_202604,0.4\n",
        encoding="utf-8",
    )
    derived_sources["figure_source_data"].write_text(
        json.dumps({"metric": "pr_auc", "mean": 0.5}), encoding="utf-8"
    )
    derived_sources["generated_table"].write_text(
        "\\begin{tabular}{lr}Metric & Value\\\\\\nPR--AUC & 0.5\\n\\end{tabular}\n",
        encoding="utf-8",
    )

    def dependency_records(relative_paths):
        return {
            relative: {
                "sha256": _sha(output_root / relative),
                "size_bytes": (output_root / relative).stat().st_size,
            }
            for relative in relative_paths
        }

    def scenario_dependencies(scenario_ids):
        return [
            f"{scenario_id}/{relative}"
            for scenario_id in scenario_ids
            for relative in DERIVED_SCENARIO_SOURCE_DEPENDENCIES
        ]

    sensitivity_dependencies = scenario_dependencies(REQUIRED_SENSITIVITY_SCENARIO_IDS)
    comparator_dependencies = [
        *scenario_dependencies(REQUIRED_COMPARATOR_SCENARIO_IDS),
        *[
            f"marginal_comparator_seed_202604/{relative}"
            for relative in sorted(COMPARATOR_SOURCE_BINDING_FILES)
        ],
    ]
    all_dependencies = list(
        dict.fromkeys(
            [
                *scenario_dependencies(REQUIRED_V12_SCENARIO_IDS),
                *comparator_dependencies,
                "aggregate_primary/multi_seed_summary.csv",
            ]
        )
    )
    coverage_by_kind = {
        "sensitivity_result": list(REQUIRED_SENSITIVITY_SCENARIO_IDS),
        "comparator_result": list(REQUIRED_COMPARATOR_SCENARIO_IDS),
        "figure_source_data": list(REQUIRED_V12_SCENARIO_IDS),
        "generated_table": list(REQUIRED_V12_SCENARIO_IDS),
    }
    dependencies_by_kind = {
        "sensitivity_result": sensitivity_dependencies,
        "comparator_result": comparator_dependencies,
        "figure_source_data": all_dependencies,
        "generated_table": all_dependencies,
    }
    derived_records = {}
    for kind, source in derived_sources.items():
        relative = source.relative_to(output_root).as_posix()
        derived_records[relative] = {
            "artifact_kind": kind,
            "sha256": _sha(source),
            "size_bytes": source.stat().st_size,
            "scenario_ids": coverage_by_kind[kind],
            "source_dependencies": dependency_records(dependencies_by_kind[kind]),
        }
    provenance_source = manuscript_artifacts / "artifact_provenance.json"
    provenance_payload = {
        "schema_version": MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA,
        "execution_fingerprint_sha256": execution_identity["fingerprint_sha256"],
        "code_commit": execution_identity["git_commit"],
        "required_scenario_ids": list(REQUIRED_V12_SCENARIO_IDS),
        "run_ids": run_ids,
        "derived_artifacts": derived_records,
    }
    provenance_source.write_text(json.dumps(provenance_payload), encoding="utf-8")
    artifacts.extend(
        _write_release_asset_fixture(
            tmp_path,
            output_root,
            execution_identity,
            run_ids,
        )
    )
    for kind in sorted(REQUIRED_MANUSCRIPT_ARTIFACT_KINDS):
        suffix = preferred_suffix.get(kind, ".json")
        if kind in MANUSCRIPT_ASSET_KINDS or kind == "manuscript_asset_manifest":
            continue
        if kind in SCENARIO_COVERAGE_ARTIFACT_KINDS:
            for scenario_id in REQUIRED_V12_SCENARIO_IDS:
                scenario_root = output_root / scenario_id
                for relative in sorted(REQUIRED_SCENARIO_ARTIFACT_PATHS[kind]):
                    source = scenario_root / relative
                    artifacts.append(
                        {
                            "source_project_relative": source.relative_to(
                                tmp_path
                            ).as_posix(),
                            "archive_path": f"scenarios/{scenario_id}/{relative}",
                            "artifact_kind": kind,
                            "scenario_id": scenario_id,
                            "source_sha256": _sha(source),
                            "source_size_bytes": source.stat().st_size,
                            "public_transform": "deterministic-public-projection-v1",
                        }
                    )
            continue
        if kind == "v12_config":
            for name in sorted(
                {
                    "manuscript_generation_v12.yaml",
                    "manuscript_fraud_v12.yaml",
                    "ml_manuscript_v12.yaml",
                    "validation_config_v12.yaml",
                    "revision_fraud_rate_01.yaml",
                    "revision_fraud_rate_05.yaml",
                    "revision_fraud_challenge.yaml",
                    "revision_fraud_legacy_compatible.yaml",
                }
            ):
                source = configs / name
                source.write_text(
                    generation_config_text
                    if name == "manuscript_generation_v12.yaml"
                    else "version: v12\n",
                    encoding="utf-8",
                )
                artifacts.append(
                    {
                        "source_project_relative": source.relative_to(
                            tmp_path
                        ).as_posix(),
                        "archive_path": f"configs/{name}",
                        "artifact_kind": kind,
                        "source_sha256": _sha(source),
                        "source_size_bytes": source.stat().st_size,
                        "public_transform": "deterministic-public-projection-v1",
                    }
                )
            continue
        if kind == "dependency_versions":
            for name in ["pyproject.toml", "requirements.txt", "requirements-dev.txt"]:
                source = tmp_path / name
                artifacts.append(
                    {
                        "source_project_relative": source.relative_to(
                            tmp_path
                        ).as_posix(),
                        "archive_path": f"dependencies/{name}",
                        "artifact_kind": kind,
                        "source_sha256": _sha(source),
                        "source_size_bytes": source.stat().st_size,
                        "public_transform": "deterministic-public-projection-v1",
                    }
                )
            continue
        if kind == "comparator_source_binding":
            scenario_id = "marginal_comparator_seed_202604"
            for relative in sorted(COMPARATOR_SOURCE_BINDING_FILES):
                source = output_root / scenario_id / relative
                artifacts.append(
                    {
                        "source_project_relative": source.relative_to(
                            tmp_path
                        ).as_posix(),
                        "archive_path": f"scenarios/{scenario_id}/{relative}",
                        "artifact_kind": kind,
                        "source_sha256": _sha(source),
                        "source_size_bytes": source.stat().st_size,
                        "public_transform": "deterministic-public-projection-v1",
                    }
                )
            continue
        if kind in CANONICAL_MANUSCRIPT_PDFS:
            canonical_source, canonical_archive = CANONICAL_MANUSCRIPT_PDFS[kind]
            source = tmp_path / canonical_source
            source.parent.mkdir(parents=True, exist_ok=True)
        elif kind == "code_commit":
            source = output_root / "execution_identity.json"
        elif kind == "release_readme":
            source = manuscript_artifacts / "README.md"
        elif kind == "known_limitations":
            source = revision_work / "known_limitations.md"
        elif kind in derived_sources:
            source = derived_sources[kind]
        elif kind == "artifact_provenance":
            source = provenance_source
        elif kind == "multi_seed_summary":
            for source in [
                aggregate / "multi_seed_manifest.json",
                *sorted(aggregate.glob("*.csv")),
            ]:
                artifacts.append(
                    {
                        "source_project_relative": source.relative_to(
                            tmp_path
                        ).as_posix(),
                        "archive_path": f"aggregate/{source.name}",
                        "artifact_kind": kind,
                        "source_sha256": _sha(source),
                        "source_size_bytes": source.stat().st_size,
                        "public_transform": "deterministic-public-projection-v1",
                    }
                )
            continue
        else:
            source = global_sources / f"{kind}{suffix}"
        if suffix == ".pdf" and not source.exists():
            _write_test_pdf(source)
        elif not source.exists():
            source.write_text("verified evidence\n", encoding="utf-8")
        artifacts.append(
            {
                "source_project_relative": source.relative_to(tmp_path).as_posix(),
                "archive_path": (
                    canonical_archive
                    if kind in CANONICAL_MANUSCRIPT_PDFS
                    else {
                        "code_commit": "provenance/execution_identity.json",
                        "release_readme": "README.md",
                        "known_limitations": "docs/known_limitations.md",
                        "artifact_provenance": (
                            "manuscript_artifacts/artifact_provenance.json"
                        ),
                        **{
                            derived_kind: (
                                f"manuscript_artifacts/{derived_source.name}"
                            )
                            for derived_kind, derived_source in derived_sources.items()
                        },
                    }[kind]
                ),
                "artifact_kind": kind,
                "source_sha256": _sha(source),
                "source_size_bytes": source.stat().st_size,
                "public_transform": "deterministic-public-projection-v1",
            }
        )
    registry = manuscript_artifacts / "artifact_registry.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "manuscript-release-registry-v2",
                "revision_id": "revision-v12",
                "required_scenario_ids": list(REQUIRED_V12_SCENARIO_IDS),
                "execution_fingerprint_sha256": execution_identity[
                    "fingerprint_sha256"
                ],
                "code_commit": execution_identity["git_commit"],
                "run_ids": run_ids,
                "artifacts": artifacts,
            }
        ),
        encoding="utf-8",
    )
    result = build_manuscript_revision_release(
        tmp_path,
        output_root,
        registry,
        tmp_path / "release",
        tmp_path / "release.zip",
        revision_id="revision-v12",
    )
    assert result["archive_validation"]["embedded_checksum_status"] == "PASS"
    with zipfile.ZipFile(tmp_path / "release.zip") as archive:
        public_payloads = {name: archive.read(name) for name in archive.namelist()}
    _validate_public_manuscript_payloads(public_payloads)

    private_scenario = output_root / "primary_seed_202604"
    private_model_checkpoint = private_scenario / "checkpoints" / "model.json"
    private_completion = private_scenario / "scenario_completion.json"
    original_model_checkpoint = private_model_checkpoint.read_bytes()
    original_completion = private_completion.read_bytes()
    tampered_model_checkpoint = json.loads(original_model_checkpoint.decode("utf-8"))
    tampered_model_checkpoint["result"]["observation_window_contract"][
        "final_test_end_date"
    ] = "2025-04-01"
    private_model_checkpoint.write_text(
        json.dumps(tampered_model_checkpoint),
        encoding="utf-8",
    )
    tampered_completion = json.loads(original_completion.decode("utf-8"))
    tampered_completion["stage_checkpoint_sha256"]["model"] = _sha(
        private_model_checkpoint
    )
    private_completion.write_text(json.dumps(tampered_completion), encoding="utf-8")
    with pytest.raises(ValueError, match="Observation-window release evidence"):
        _validate_release_scenario(private_scenario)
    private_model_checkpoint.write_bytes(original_model_checkpoint)
    private_completion.write_bytes(original_completion)

    private_injected_claims = (
        private_scenario / "generate" / "fraud_injected" / "claims.csv"
    )
    private_generate_checkpoint = private_scenario / "checkpoints" / "generate.json"
    original_injected_claims = private_injected_claims.read_bytes()
    original_generate_checkpoint = private_generate_checkpoint.read_bytes()
    private_injected_claims.write_text(
        f"claim_id,claim_date\nCL1,{observation_start}\nCL2,2025-04-01\n",
        encoding="utf-8",
    )
    tampered_generate_checkpoint = json.loads(
        original_generate_checkpoint.decode("utf-8")
    )
    tampered_generate_checkpoint["output_hashes"] = _tree_hashes(
        private_scenario / "generate"
    )
    private_generate_checkpoint.write_text(
        json.dumps(tampered_generate_checkpoint),
        encoding="utf-8",
    )
    tampered_completion = json.loads(original_completion.decode("utf-8"))
    tampered_completion["stage_checkpoint_sha256"]["generate"] = _sha(
        private_generate_checkpoint
    )
    private_completion.write_text(json.dumps(tampered_completion), encoding="utf-8")
    with pytest.raises(ValueError, match="Observation-window release evidence"):
        _validate_release_scenario(private_scenario)
    private_injected_claims.write_bytes(original_injected_claims)
    private_generate_checkpoint.write_bytes(original_generate_checkpoint)
    private_completion.write_bytes(original_completion)

    tampered_payloads = dict(public_payloads)
    public_assets = json.loads(
        tampered_payloads["manuscript_assets/manuscript_asset_manifest.json"].decode(
            "utf-8"
        )
    )
    public_assets["tables"][0]["source_columns"][0] = "forged_column"
    tampered_payloads["manuscript_assets/manuscript_asset_manifest.json"] = json.dumps(
        public_assets
    ).encode("utf-8")
    with pytest.raises(ValueError, match="source CSV schema"):
        _validate_public_manuscript_payloads(tampered_payloads)

    def tamper_public_json(path, mutate):
        forged = dict(public_payloads)
        payload = json.loads(forged[path].decode("utf-8"))
        mutate(payload)
        forged[path] = json.dumps(payload).encode("utf-8")
        return forged

    def tamper_public_shortened_tail():
        forged = dict(public_payloads)
        scenario_prefix = "scenarios/primary_seed_202604"
        prevalence_path = (
            f"{scenario_prefix}/generate/fraud_injected/"
            "fraud_prevalence_reconciliation.json"
        )
        prevalence = json.loads(forged[prevalence_path].decode("utf-8"))
        prevalence["observation_window_audit"]["final_claim_date_max"] = "2025-03-30"
        forged[prevalence_path] = json.dumps(prevalence).encode("utf-8")
        split_path = f"{scenario_prefix}/model/split_manifest.json"
        split = json.loads(forged[split_path].decode("utf-8"))
        split["boundaries"]["final_test_end"] = "2025-03-30"
        forged[split_path] = json.dumps(split).encode("utf-8")
        checkpoint_path = f"{scenario_prefix}/checkpoints/model.json"
        checkpoint = json.loads(forged[checkpoint_path].decode("utf-8"))
        contract = checkpoint["result"]["observation_window_contract"]
        contract["feature_mart_end_date"] = "2025-03-30"
        contract["final_test_end_date"] = "2025-03-30"
        forged[checkpoint_path] = json.dumps(checkpoint).encode("utf-8")
        return forged

    def tamper_public_head_gap():
        forged = dict(public_payloads)
        scenario_prefix = "scenarios/primary_seed_202604"
        prevalence_path = (
            f"{scenario_prefix}/generate/fraud_injected/"
            "fraud_prevalence_reconciliation.json"
        )
        prevalence = json.loads(forged[prevalence_path].decode("utf-8"))
        audit = prevalence["observation_window_audit"]
        audit["clean_observed_start_date"] = "2024-04-03"
        audit["final_claim_date_min"] = "2024-04-03"
        forged[prevalence_path] = json.dumps(prevalence).encode("utf-8")
        split_path = f"{scenario_prefix}/model/split_manifest.json"
        split = json.loads(forged[split_path].decode("utf-8"))
        split["boundaries"]["train_end"] = "2024-04-02"
        forged[split_path] = json.dumps(split).encode("utf-8")
        checkpoint_path = f"{scenario_prefix}/checkpoints/model.json"
        checkpoint = json.loads(forged[checkpoint_path].decode("utf-8"))
        checkpoint["result"]["observation_window_contract"][
            "feature_mart_start_date"
        ] = "2024-04-03"
        forged[checkpoint_path] = json.dumps(checkpoint).encode("utf-8")
        return forged

    with pytest.raises(ValueError, match="Observation-window release evidence"):
        _validate_public_manuscript_payloads(tamper_public_shortened_tail())

    with pytest.raises(ValueError, match="Observation-window release evidence"):
        _validate_public_manuscript_payloads(tamper_public_head_gap())

    with pytest.raises(ValueError, match="Observation-window release evidence"):
        _validate_public_manuscript_payloads(
            tamper_public_json(
                "scenarios/primary_seed_202604/generate/fraud_injected/"
                "fraud_prevalence_reconciliation.json",
                lambda payload: payload["observation_window_audit"].update(
                    {"boundary_semantics": "forged but nonempty semantics"}
                ),
            )
        )

    with pytest.raises(ValueError, match="Observation-window release evidence"):
        _validate_public_manuscript_payloads(
            tamper_public_json(
                "scenarios/primary_seed_202604/checkpoints/model.json",
                lambda payload: payload["result"]["observation_window_contract"].update(
                    {"unexpected_field": "forged"}
                ),
            )
        )

    with pytest.raises(ValueError, match="Observation-window release evidence"):
        _validate_public_manuscript_payloads(
            tamper_public_json(
                "scenarios/primary_seed_202604/checkpoints/model.json",
                lambda payload: payload["result"]["observation_window_contract"].update(
                    {"final_test_end_date": "2025-04-01"}
                ),
            )
        )
    with pytest.raises(ValueError, match="Observation-window release evidence"):
        _validate_public_manuscript_payloads(
            tamper_public_json(
                "scenarios/primary_seed_202604/generate/fraud_injected/"
                "fraud_prevalence_reconciliation.json",
                lambda payload: payload["observation_window_audit"][
                    "out_of_window_counts"
                ].pop("claim_dpc.discharge_date"),
            )
        )
    with pytest.raises(ValueError, match="Observation-window release evidence"):
        _validate_public_manuscript_payloads(
            tamper_public_json(
                "scenarios/primary_seed_202604/checkpoints/readiness.json",
                lambda payload: payload["result"].update({"readiness_status": "FAIL"}),
            )
        )

    with pytest.raises(ValueError, match="Public scenario identity is invalid"):
        _validate_public_manuscript_payloads(
            tamper_public_json(
                "scenarios/marginal_comparator_seed_202604/scenario_manifest.json",
                lambda payload: payload.update(
                    {
                        "stage_input_fingerprints": {
                            stage: execution_identity["fingerprint_sha256"]
                            for stage in REVISION_STAGE_ORDER
                        }
                    }
                ),
            )
        )

    with pytest.raises(ValueError, match="metadata are not identical"):
        _validate_public_manuscript_payloads(
            tamper_public_json(
                "provenance/artifact_registry.json",
                lambda payload: payload["run_ids"]["primary_seed_202604"].update(
                    {"generation_run_id": "forged-run"}
                ),
            )
        )
    with pytest.raises(ValueError, match="aggregate checksum"):
        _validate_public_manuscript_payloads(
            tamper_public_json(
                "aggregate/multi_seed_manifest.json",
                lambda payload: payload["artifact_sha256"].update(
                    {"multi_seed_summary.csv": "0" * 64}
                ),
            )
        )
    with pytest.raises(ValueError, match="derived provenance"):
        _validate_public_manuscript_payloads(
            tamper_public_json(
                "manuscript_artifacts/artifact_provenance.json",
                lambda payload: payload["derived_artifacts"][
                    "manuscript_artifacts/sensitivity_results.csv"
                ]["source_dependencies"].pop(
                    "primary_seed_202604/model/metrics_summary.csv"
                ),
            )
        )
    with pytest.raises(ValueError, match="caption metadata"):
        _validate_public_manuscript_payloads(
            tamper_public_json(
                "jdsa_manuscript_v12_revision/figures/captions/"
                "Fig1_pipeline_flow_caption.json",
                lambda payload: payload.update({"forged_extra": True}),
            )
        )

    compile_input = (
        tmp_path
        / "jdsa_manuscript_v12_revision"
        / "tables"
        / "Table1_fraud_accounting.tex"
    )
    original_compile_input = compile_input.read_bytes()
    compile_input.write_bytes(original_compile_input + b"% post-compile edit\n")
    with pytest.raises(ValueError, match="compile-input snapshot"):
        _validate_test_evidence(
            output_root / "manuscript_assets" / "test_evidence.json",
            tmp_path,
        )
    compile_input.write_bytes(original_compile_input)

    completion = json.loads(
        (output_root / "orchestration_completion.json").read_text(encoding="utf-8")
    )
    completion["status"] = "COMPLETE_SELECTED_SCOPE_ONLY"
    (output_root / "orchestration_completion.json").write_text(
        json.dumps(completion), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="All ten required"):
        build_manuscript_revision_release(
            tmp_path,
            output_root,
            registry,
            tmp_path / "release-second",
            tmp_path / "release-second.zip",
            revision_id="revision-v12",
        )

    completion["status"] = "COMPLETE_ALL_REQUIRED_SCENARIOS"
    (output_root / "orchestration_completion.json").write_text(
        json.dumps(completion), encoding="utf-8"
    )
    original_sensitivity = derived_sources["sensitivity_result"].read_bytes()
    derived_sources["sensitivity_result"].write_bytes(
        original_sensitivity + b"tampered\n"
    )
    with pytest.raises(ValueError, match="artifact hash/size mismatch"):
        build_manuscript_revision_release(
            tmp_path,
            output_root,
            registry,
            tmp_path / "release-derived-tamper",
            tmp_path / "release-derived-tamper.zip",
            revision_id="revision-v12",
        )
    derived_sources["sensitivity_result"].write_bytes(original_sensitivity)

    tampered_provenance = json.loads(provenance_source.read_text(encoding="utf-8"))
    sensitivity_record = tampered_provenance["derived_artifacts"][
        "manuscript_artifacts/sensitivity_results.csv"
    ]
    sensitivity_record["scenario_ids"] = sensitivity_record["scenario_ids"][:-1]
    provenance_source.write_text(json.dumps(tampered_provenance), encoding="utf-8")
    with pytest.raises(ValueError, match="exact sensitivity_result scenario coverage"):
        build_manuscript_revision_release(
            tmp_path,
            output_root,
            registry,
            tmp_path / "release-coverage-tamper",
            tmp_path / "release-coverage-tamper.zip",
            revision_id="revision-v12",
        )

    tampered_provenance = json.loads(json.dumps(provenance_payload))
    unbound = output_root / "execution_identity.json"
    tampered_provenance["derived_artifacts"][
        "manuscript_artifacts/figure_source_data.json"
    ]["source_dependencies"] = {
        "execution_identity.json": {
            "sha256": _sha(unbound),
            "size_bytes": unbound.stat().st_size,
        }
    }
    provenance_source.write_text(json.dumps(tampered_provenance), encoding="utf-8")
    with pytest.raises(
        ValueError, match="neither checkpoint-bound nor aggregate-bound"
    ):
        build_manuscript_revision_release(
            tmp_path,
            output_root,
            registry,
            tmp_path / "release-unbound-source",
            tmp_path / "release-unbound-source.zip",
            revision_id="revision-v12",
        )
