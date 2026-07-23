#!/usr/bin/env python3
"""Validate and render every canonical v12 PDF page for explicit QA.

Rendering is mechanical; this script never claims to have visually inspected
the output.  A PASS report requires a separate JSON attestation that names
every exact rendered page hash as inspected.  Running without that attestation
produces the renders and a fail-closed report whose inspection keys can be
used to prepare the attestation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PyPdfError


SCHEMA_VERSION = "pdf-qa-v1"
ATTESTATION_SCHEMA_VERSION = "pdf-visual-inspection-attestation-v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "revision_work" / "pdf_qa"
CANONICAL_PDFS = (
    (
        "clean_manuscript",
        "jdsa_manuscript_v12_revision/manuscript.pdf",
    ),
    (
        "marked_manuscript",
        "jdsa_manuscript_v12_revision/manuscript_marked.pdf",
    ),
    (
        "reviewer_response",
        "revision_response/response_to_reviewers.pdf",
    ),
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _external_tool_version(argv: list[str]) -> str:
    try:
        completed = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError:
        return "UNAVAILABLE"
    lines = (completed.stdout or completed.stderr).strip().splitlines()
    return lines[0] if completed.returncode == 0 and lines else "UNAVAILABLE"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _validated_pypdf_page_count(pdf_path: Path) -> int:
    reader = PdfReader(pdf_path, strict=True)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not accepted for manuscript QA.")
    page_count = len(reader.pages)
    if page_count <= 0:
        raise ValueError("PDF contains no pages.")
    for page_number, page in enumerate(reader.pages, start=1):
        width = float(page.mediabox.width)
        height = float(page.mediabox.height)
        if width <= 0 or height <= 0:
            raise ValueError(f"PDF page {page_number} has an invalid media box.")
    return page_count


def _pdfinfo_page_count(pdfinfo: str, pdf_path: Path) -> int:
    completed = subprocess.run(
        [pdfinfo, str(pdf_path)],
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
        message = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"pdfinfo failed with exit code {completed.returncode}: {message[:500]}"
        )
    match = re.search(r"^Pages:\s*(\d+)\s*$", completed.stdout, flags=re.MULTILINE)
    if match is None:
        raise RuntimeError("pdfinfo output did not contain a parseable Pages field.")
    page_count = int(match.group(1))
    if page_count <= 0:
        raise ValueError("pdfinfo reported a non-positive page count.")
    return page_count


def _png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) != 24 or not header.startswith(PNG_SIGNATURE):
        raise ValueError("Rendered page is not a valid PNG signature/IHDR prefix.")
    width, height = struct.unpack(">II", header[16:24])
    if width <= 0 or height <= 0:
        raise ValueError("Rendered page PNG has non-positive dimensions.")
    return width, height


def _render_page(
    pdftoppm: str,
    pdf_path: Path,
    destination: Path,
    *,
    page_number: int,
    dpi: int,
) -> tuple[int, int]:
    temporary_prefix = destination.with_name(f".{destination.stem}.rendering")
    temporary_png = Path(f"{temporary_prefix}.png")
    temporary_png.unlink(missing_ok=True)
    completed = subprocess.run(
        [
            pdftoppm,
            "-f",
            str(page_number),
            "-l",
            str(page_number),
            "-r",
            str(dpi),
            "-png",
            "-singlefile",
            str(pdf_path),
            str(temporary_prefix),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        env={**os.environ, "LANG": "C", "LC_ALL": "C"},
    )
    if completed.returncode != 0:
        temporary_png.unlink(missing_ok=True)
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"pdftoppm page {page_number} failed with exit code "
            f"{completed.returncode}: {message[:500]}"
        )
    if not temporary_png.is_file() or temporary_png.stat().st_size <= 0:
        temporary_png.unlink(missing_ok=True)
        raise RuntimeError(f"pdftoppm did not create page {page_number} PNG.")
    dimensions = _png_dimensions(temporary_png)
    os.replace(temporary_png, destination)
    return dimensions


def _inspection_key(
    source_project_relative: str,
    page_number: int,
    render_sha256: str,
) -> str:
    return f"{source_project_relative}#page={page_number}#render_sha256={render_sha256}"


def _attestation_entries(payload: object) -> list[object]:
    if not isinstance(payload, dict):
        raise ValueError("Inspection attestation must be a JSON object.")
    schema = payload.get("schema_version")
    if schema != ATTESTATION_SCHEMA_VERSION:
        raise ValueError(
            "Inspection attestation object must declare "
            f"schema_version={ATTESTATION_SCHEMA_VERSION!r}."
        )
    entries = payload.get("inspected_pages")
    if not isinstance(entries, list):
        raise ValueError("Inspection attestation inspected_pages must be a list.")
    return entries


def _read_attestation(
    attestation_path: Path | None,
    expected_records: list[dict[str, object]],
    project_root: Path,
) -> tuple[set[str], dict[str, Any]]:
    expected_keys = {
        _inspection_key(
            str(record["source_project_relative"]),
            int(record["page_number"]),
            str(record["render_sha256"]),
        )
        for record in expected_records
    }
    result: dict[str, Any] = {
        "declared_entry_count": 0,
        "duplicate_keys": [],
        "invalid_entries": [],
        "missing_keys": sorted(expected_keys),
        "provided": attestation_path is not None,
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "sha256": None,
        "size_bytes": None,
        "source_path": None,
        "unexpected_keys": [],
        "valid": False,
    }
    if attestation_path is None:
        return set(), result

    path = attestation_path.resolve()
    result["source_path"] = str(path)
    if not path.is_relative_to(project_root):
        result["invalid_entries"] = ["attestation file must be inside project_root"]
        return set(), result
    if not path.is_file():
        result["invalid_entries"] = ["attestation file does not exist"]
        return set(), result
    result["sha256"] = _sha256(path)
    result["size_bytes"] = path.stat().st_size
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = _attestation_entries(payload)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        result["invalid_entries"] = [f"{type(error).__name__}: {error}"]
        return set(), result

    result["declared_entry_count"] = len(entries)
    declared_keys: list[str] = []
    for index, entry in enumerate(entries):
        key: str | None = None
        if isinstance(entry, dict) and set(entry) == {
            "source_project_relative",
            "page_number",
            "render_sha256",
        }:
            source = str(entry.get("source_project_relative", ""))
            render_hash = str(entry.get("render_sha256", ""))
            try:
                page_number = int(entry.get("page_number", -1))
            except (TypeError, ValueError):
                page_number = -1
            if (
                source
                and page_number > 0
                and re.fullmatch(r"[0-9a-f]{64}", render_hash)
            ):
                key = _inspection_key(source, page_number, render_hash)
        if key is None:
            result["invalid_entries"].append(f"entry {index} is malformed")
            continue
        declared_keys.append(key)

    unique_keys = set(declared_keys)
    duplicates = sorted(key for key in unique_keys if declared_keys.count(key) > 1)
    missing = sorted(expected_keys - unique_keys)
    unexpected = sorted(unique_keys - expected_keys)
    result["duplicate_keys"] = duplicates
    result["missing_keys"] = missing
    result["unexpected_keys"] = unexpected
    result["valid"] = (
        bool(expected_keys)
        and entries == expected_records
        and not any([duplicates, missing, unexpected, result["invalid_entries"]])
    )
    return unique_keys & expected_keys, result


def build_pdf_qa_report(
    *,
    project_root: str | Path,
    output_dir: str | Path,
    inspection_attestation: str | Path | None = None,
    dpi: int = 150,
    pdfinfo_executable: str | None = None,
    pdftoppm_executable: str | None = None,
    execution_identity_path: str | Path | None = None,
) -> dict[str, Any]:
    """Render every canonical PDF page and build fail-closed QA evidence."""

    if dpi <= 0:
        raise ValueError("dpi must be positive.")
    project = Path(project_root).resolve()
    destination = Path(output_dir).resolve()
    if not destination.is_relative_to(project):
        raise ValueError("PDF QA output_dir must be inside project_root.")
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "pdf_qa.json"
    _atomic_write_json(
        report_path,
        {
            "collection_complete": False,
            "every_page_rendered": False,
            "every_page_rendered_and_inspected": False,
            "inspection_attestation_project_relative": None,
            "inspection_attestation_sha256": None,
            "inspection_attestation_size_bytes": None,
            "pdfs": [],
            "schema_version": SCHEMA_VERSION,
            "status": "FAIL",
        },
    )
    renders_root = destination / "renders"
    renders_root.mkdir(parents=True, exist_ok=True)
    pdfinfo = pdfinfo_executable or shutil.which("pdfinfo")
    pdftoppm = pdftoppm_executable or shutil.which("pdftoppm")
    execution_identity: dict[str, object] | None = None
    if execution_identity_path is not None:
        identity_path = Path(execution_identity_path).resolve()
        if not identity_path.is_relative_to(project) or not identity_path.is_file():
            raise ValueError(
                "Execution identity must be an existing project-local JSON file."
            )
        identity_payload = json.loads(identity_path.read_text(encoding="utf-8"))
        if not isinstance(identity_payload, dict):
            raise ValueError("Execution identity must contain a JSON object.")
        execution_identity = {
            "project_relative": identity_path.relative_to(project).as_posix(),
            "sha256": _sha256(identity_path),
            "size_bytes": identity_path.stat().st_size,
            "fingerprint_sha256": identity_payload.get("fingerprint_sha256"),
            "git_commit": identity_payload.get("git_commit"),
            "git_tree": identity_payload.get("git_tree"),
        }

    pdf_records: list[dict[str, Any]] = []
    expected_records: list[dict[str, object]] = []
    for document_id, source_relative in CANONICAL_PDFS:
        source = project / source_relative
        render_dir = renders_root / document_id
        render_dir.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "document_id": document_id,
            "errors": [],
            "every_page_rendered_and_inspected": False,
            "page_count": None,
            "pdfinfo_page_count": None,
            "pypdf_page_count": None,
            "rendered_page_sha256": [],
            "rendered_pages": [],
            "sha256": None,
            "size_bytes": None,
            "source_project_relative": source_relative,
        }
        if not source.is_file():
            record["errors"].append("canonical PDF is missing")
            pdf_records.append(record)
            continue
        record["sha256"] = _sha256(source)
        record["size_bytes"] = source.stat().st_size
        try:
            pypdf_count = _validated_pypdf_page_count(source)
            record["pypdf_page_count"] = pypdf_count
            if pdfinfo is None:
                raise RuntimeError("pdfinfo executable is unavailable")
            pdfinfo_count = _pdfinfo_page_count(pdfinfo, source)
            record["pdfinfo_page_count"] = pdfinfo_count
            if pypdf_count != pdfinfo_count:
                raise ValueError(
                    "pypdf/pdfinfo page-count mismatch: "
                    f"{pypdf_count} != {pdfinfo_count}"
                )
            record["page_count"] = pypdf_count
            if pdftoppm is None:
                raise RuntimeError("pdftoppm executable is unavailable")
            for page_number in range(1, pypdf_count + 1):
                render_path = render_dir / f"page-{page_number:04d}.png"
                width, height = _render_page(
                    pdftoppm,
                    source,
                    render_path,
                    page_number=page_number,
                    dpi=dpi,
                )
                render_hash = _sha256(render_path)
                key = _inspection_key(source_relative, page_number, render_hash)
                expected_records.append(
                    {
                        "source_project_relative": source_relative,
                        "page_number": page_number,
                        "render_sha256": render_hash,
                    }
                )
                record["rendered_page_sha256"].append(render_hash)
                record["rendered_pages"].append(
                    {
                        "height_pixels": height,
                        "inspected": False,
                        "inspection_key": key,
                        "page_number": page_number,
                        "render_project_relative": render_path.relative_to(
                            project
                        ).as_posix(),
                        "render_sha256": render_hash,
                        "render_size_bytes": render_path.stat().st_size,
                        "width_pixels": width,
                    }
                )
            expected_names = {
                f"page-{page_number:04d}.png"
                for page_number in range(1, pypdf_count + 1)
            }
            observed_names = {path.name for path in render_dir.glob("page-*.png")}
            extras = sorted(observed_names - expected_names)
            if extras:
                raise RuntimeError(
                    "managed render directory contains stale unexpected pages: "
                    f"{extras}"
                )
        except (OSError, PyPdfError, RuntimeError, ValueError) as error:
            record["errors"].append(f"{type(error).__name__}: {error}")
        pdf_records.append(record)

    attestation_path = (
        Path(inspection_attestation) if inspection_attestation is not None else None
    )
    attested_keys, attestation = _read_attestation(
        attestation_path,
        expected_records,
        project,
    )
    for record in pdf_records:
        for page in record["rendered_pages"]:
            page["inspected"] = page["inspection_key"] in attested_keys
        page_count = record.get("page_count")
        record["every_page_rendered_and_inspected"] = bool(
            isinstance(page_count, int)
            and page_count > 0
            and not record["errors"]
            and len(record["rendered_pages"]) == page_count
            and all(page["inspected"] is True for page in record["rendered_pages"])
        )

    every_page_rendered = bool(pdf_records) and all(
        isinstance(record.get("page_count"), int)
        and record["page_count"] > 0
        and not record["errors"]
        and len(record["rendered_pages"]) == record["page_count"]
        for record in pdf_records
    )
    every_page_rendered_and_inspected = (
        every_page_rendered
        and attestation["valid"] is True
        and all(
            record["every_page_rendered_and_inspected"] is True
            for record in pdf_records
        )
    )
    payload: dict[str, Any] = {
        "collection_complete": True,
        "dpi": dpi,
        "every_page_rendered": every_page_rendered,
        "every_page_rendered_and_inspected": every_page_rendered_and_inspected,
        "inspection_attestation": attestation,
        "inspection_attestation_project_relative": (
            attestation_path.resolve().relative_to(project).as_posix()
            if attestation_path is not None
            and attestation_path.resolve().is_relative_to(project)
            else None
        ),
        "inspection_attestation_sha256": attestation.get("sha256"),
        "inspection_attestation_size_bytes": attestation.get("size_bytes"),
        "inspection_claim_basis": (
            "external explicit attestation; this script performs no visual inspection"
        ),
        "execution_identity": execution_identity,
        "pdfs": pdf_records,
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if every_page_rendered_and_inspected else "FAIL",
        "toolchain": {
            "pdfinfo_executable": Path(pdfinfo).name if pdfinfo else "UNAVAILABLE",
            "pdfinfo_version": (
                _external_tool_version([pdfinfo, "-v"]) if pdfinfo else "UNAVAILABLE"
            ),
            "pdftoppm_executable": Path(pdftoppm).name if pdftoppm else "UNAVAILABLE",
            "pdftoppm_version": (
                _external_tool_version([pdftoppm, "-v"]) if pdftoppm else "UNAVAILABLE"
            ),
            "pypdf_version": importlib.metadata.version("pypdf"),
        },
    }
    _atomic_write_json(report_path, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render all canonical v12 PDFs and verify inspection coverage."
    )
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--inspection-attestation")
    parser.add_argument("--execution-identity", required=True)
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)

    payload = build_pdf_qa_report(
        project_root=args.project_root,
        output_dir=args.output_dir,
        inspection_attestation=args.inspection_attestation,
        execution_identity_path=args.execution_identity,
        dpi=args.dpi,
    )
    report_path = Path(args.output_dir).resolve() / "pdf_qa.json"
    print(f"status={payload['status']} report={report_path}")
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
