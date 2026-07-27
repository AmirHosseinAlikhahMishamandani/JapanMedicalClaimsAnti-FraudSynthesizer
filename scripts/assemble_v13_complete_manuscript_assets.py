#!/usr/bin/env python3
"""Assemble the complete v13 Figure 1-8 and Table 1-8 asset set."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import pandas as pd
from pypdf import PdfReader
from pypdf.errors import PdfReadError


ASSET_SCHEMA = "v13-manuscript-assets-v1"
FIGURE_IDS = (
    "Fig1_pipeline_flow",
    "Fig2_model_comparison",
    "Fig3_top1pct_amount",
    "Fig4_feature_importance",
    "Fig5_permutation_importance",
    "Fig6_topk_recovery_curve",
    "Fig7_calibration_curve",
    "Fig8_ablation",
)
TABLE_IDS = (
    "Table1_fraud_accounting",
    "Table2_scale_runtime_multiseed",
    "Table3_quantitative_validation",
    "Table4_temporal_model_evaluation",
    "Table5_operational_thresholds",
    "Table6_mechanism_challenge",
    "Table7_sensitivity_comparator",
    "Table8_temporal_ablation",
)
OVERLAY_FIGURES = {
    "Fig2_model_comparison": "Fig_v13_confirmatory_development",
    "Fig4_feature_importance": "Fig4_feature_importance",
    "Fig5_permutation_importance": "Fig5_permutation_importance",
    "Fig7_calibration_curve": "Fig_v13_confirmatory_calibration",
    "Fig8_ablation": "Fig8_ablation",
}
OVERLAY_TABLES = {
    "Table4_temporal_model_evaluation": "Table_v13_confirmatory_result",
    "Table5_operational_thresholds": "Table5_operational_thresholds",
    "Table8_temporal_ablation": "Table8_temporal_ablation",
}
EXPECTED_FIGURE_GENERATORS = {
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
EXPECTED_TABLE_GENERATORS = {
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
STALE_CAPTION_TOKENS = ("r12", "v12")
STALE_SEMANTIC_PATTERNS = (
    re.compile(r"(?i)(?<![a-z0-9])r12(?:[_ -]|$)"),
    re.compile(
        r"(?i)(?<![a-z0-9])v12[ -]+(?:final|principal|model|result|interval)"
    ),
)
TEXT_OUTPUT_SUFFIXES = frozenset(
    {".csv", ".json", ".md", ".tex", ".txt"}
)


def assemble_complete_assets(
    historical_asset_dir: str | Path,
    historical_manifest_path: str | Path,
    v13_overlay_dir: str | Path,
    output_dir: str | Path,
    *,
    project_root: str | Path | None = None,
    historical_run_root: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Merge corrected historical assets with confirmatory v13 replacements."""

    historical_dir = Path(historical_asset_dir).resolve()
    historical_manifest_path = Path(historical_manifest_path).resolve()
    overlay_dir = Path(v13_overlay_dir).resolve()
    destination = Path(output_dir).resolve()
    project = (
        Path(project_root).resolve()
        if project_root is not None
        else Path(
            os.path.commonpath(
                [
                    historical_dir,
                    historical_manifest_path,
                    overlay_dir,
                    destination.parent,
                ]
            )
        ).resolve()
    )
    historical_run = (
        Path(historical_run_root).resolve()
        if historical_run_root is not None
        else historical_dir.parent.resolve()
    )
    for label, path in (
        ("historical asset directory", historical_dir),
        ("v13 overlay directory", overlay_dir),
        ("historical run root", historical_run),
    ):
        if not path.is_dir() or not path.is_relative_to(project):
            raise ValueError(
                f"{label} must be an existing project-relative directory: {path}"
            )
    if (
        not historical_manifest_path.is_file()
        or not historical_manifest_path.is_relative_to(historical_run)
        or not destination.is_relative_to(project)
    ):
        raise ValueError(
            "Historical manifest and complete output must be bound to the "
            "declared project/run roots."
        )
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite complete v13 assets: {destination}"
        )
    historical_manifest = _read_json(historical_manifest_path)
    overlay_manifest = _read_json(
        overlay_dir / "v13_manuscript_asset_manifest.json"
    )
    historical_figures = _record_map(
        historical_manifest.get("figures"), "figure_id", FIGURE_IDS
    )
    historical_tables = _record_map(
        historical_manifest.get("tables"), "table_id", TABLE_IDS
    )
    overlay_figures = _record_subset(
        overlay_manifest.get("figures"),
        "figure_id",
        tuple(OVERLAY_FIGURES.values()),
    )
    overlay_tables = _record_subset(
        overlay_manifest.get("tables"),
        "table_id",
        tuple(OVERLAY_TABLES.values()),
    )
    if (
        historical_manifest.get("schema_version") != "manuscript-assets-v1"
        or overlay_manifest.get("schema_version") != ASSET_SCHEMA
        or overlay_manifest.get("validation_status") != "PASS"
    ):
        raise ValueError("Historical or v13 overlay manifest identity is invalid.")
    _validate_overlay_identity(overlay_manifest)
    _validate_historical_files(
        historical_dir,
        historical_manifest,
        historical_figures,
        historical_tables,
    )
    _validate_overlay_files(overlay_dir, overlay_manifest)

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.inprogress-",
            dir=destination.parent,
        )
    )
    try:
        shutil.copytree(
            historical_dir / "figures",
            staging / "figures",
            dirs_exist_ok=True,
        )
        shutil.copytree(
            historical_dir / "tables",
            staging / "tables",
            dirs_exist_ok=True,
        )
        for target, source in OVERLAY_FIGURES.items():
            _copy_figure_overlay(overlay_dir, staging, source, target)
        for target, source in OVERLAY_TABLES.items():
            _copy_table_overlay(overlay_dir, staging, source, target)

        figure_records = []
        for figure_id in FIGURE_IDS:
            historical_record = historical_figures[figure_id]
            source_root_key = (
                "confirmatory_scenario"
                if figure_id in {"Fig2_model_comparison", "Fig7_calibration_curve"}
                else "primary_diagnostic_scenario"
                if figure_id
                in {
                    "Fig4_feature_importance",
                    "Fig5_permutation_importance",
                    "Fig8_ablation",
                }
                else "v12_historical_run"
            )
            figure_records.append(
                _normalize_figure_caption(
                    staging,
                    figure_id,
                    historical_record=historical_record,
                    overlay_record=(
                        overlay_figures[OVERLAY_FIGURES[figure_id]]
                        if figure_id in OVERLAY_FIGURES
                        else None
                    ),
                    source_root_key=source_root_key,
                    source_kind=(
                        "v13_confirmatory_or_corrected_overlay"
                        if figure_id in OVERLAY_FIGURES
                        else "corrected_historical_generator"
                    ),
                )
            )
        table_records = [
            _table_record(
                staging,
                table_id,
                historical_record=historical_tables[table_id],
                overlay_record=(
                    overlay_tables[OVERLAY_TABLES[table_id]]
                    if table_id in OVERLAY_TABLES
                    else None
                ),
                source_root_key=(
                    "confirmatory_scenario"
                    if table_id
                    in {
                        "Table4_temporal_model_evaluation",
                        "Table5_operational_thresholds",
                    }
                    else "primary_diagnostic_scenario"
                    if table_id == "Table8_temporal_ablation"
                    else "v12_historical_run"
                ),
                source_kind=(
                    "v13_confirmatory_or_corrected_overlay"
                    if table_id in OVERLAY_TABLES
                    else "corrected_historical_generator"
                ),
            )
            for table_id in TABLE_IDS
        ]
        _assert_no_stale_semantics(staging)
        generated_files = {
            path.relative_to(staging).as_posix(): {
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        regeneration_map = {
            record["asset_id"]: {
                "asset_type": (
                    "figure"
                    if record["asset_id"] in FIGURE_IDS
                    else "table"
                ),
                "generation_script": record["generation_script"],
                "function": (
                    record["plot_function"]
                    if record["asset_id"] in FIGURE_IDS
                    else record["render_function"]
                ),
                "source_csv_path": record["source_csv_path"],
                "output_paths": (
                    [record["png_path"], record["pdf_path"]]
                    if record["asset_id"] in FIGURE_IDS
                    else [record["tex_path"]]
                ),
                "generation_argv": record["generation_argv"],
            }
            for record in [*figure_records, *table_records]
        }
        overlay_source_roots = overlay_manifest.get("source_roots")
        if (
            not isinstance(overlay_source_roots, dict)
            or set(overlay_source_roots)
            != {
                "v13_historical_aggregate",
                "primary_diagnostic_scenario",
                "confirmatory_public_evidence",
                "confirmatory_scenario",
                "v13_overlay_assets",
            }
        ):
            raise ValueError(
                "v13 overlay manifest lacks the exact source-root graph."
            )
        source_roots = {
            "v12_historical_run": {
                "project_relative": historical_run.relative_to(
                    project
                ).as_posix(),
                "run_ids": historical_manifest["run_ids"],
            },
            **overlay_source_roots,
        }
        if (
            source_roots["v13_overlay_assets"].get("project_relative")
            != overlay_dir.relative_to(project).as_posix()
        ):
            raise ValueError(
                "v13 overlay source root is not bound to the supplied directory."
            )

        def source_descriptor(
            *,
            root_key: str,
            root: Path,
            path: Path,
            run_ids: Any,
        ) -> dict[str, Any]:
            if not path.is_file() or not path.is_relative_to(root):
                raise ValueError(f"Source artifact is outside {root_key}: {path}")
            return {
                "root_key": root_key,
                "run_relative": path.relative_to(root).as_posix(),
                "project_relative": path.relative_to(project).as_posix(),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
                "run_ids": run_ids,
            }

        overlay_source_artifacts = overlay_manifest.get("source_artifacts")
        if (
            not isinstance(overlay_source_artifacts, dict)
            or set(overlay_source_artifacts)
            != {
                "historical_aggregate_manifest",
                "primary_diagnostic_metadata",
                "confirmatory_manifest",
            }
        ):
            raise ValueError(
                "v13 overlay source-artifact graph is incomplete."
            )
        overlay_manifest_path = (
            overlay_dir / "v13_manuscript_asset_manifest.json"
        )
        source_artifacts = {
            "historical_asset_manifest": source_descriptor(
                root_key="v12_historical_run",
                root=historical_run,
                path=historical_manifest_path,
                run_ids=historical_manifest["run_ids"],
            ),
            "overlay_manifest": source_descriptor(
                root_key="v13_overlay_assets",
                root=overlay_dir,
                path=overlay_manifest_path,
                run_ids=source_roots["v13_overlay_assets"]["run_ids"],
            ),
            **overlay_source_artifacts,
        }
        manifest = {
            "schema_version": ASSET_SCHEMA,
            "validation_status": "PASS",
            "historical_evidence_role": overlay_manifest[
                "historical_evidence_role"
            ],
            "confirmatory_evidence_role": overlay_manifest[
                "confirmatory_evidence_role"
            ],
            "confirmatory_scenario_id": overlay_manifest[
                "confirmatory_scenario_id"
            ],
            "confirmatory_seed": overlay_manifest["confirmatory_seed"],
            "historical_aggregate_run_id": overlay_manifest[
                "historical_aggregate_run_id"
            ],
            "primary_diagnostic_run_ids": overlay_manifest[
                "primary_diagnostic_run_ids"
            ],
            "confirmatory_run_ids": overlay_manifest[
                "confirmatory_run_ids"
            ],
            "selection_metric": overlay_manifest["selection_metric"],
            "selection_metric_unit": overlay_manifest[
                "selection_metric_unit"
            ],
            "pr_auc_definition": overlay_manifest["pr_auc_definition"],
            "raw_row_level_data_included": False,
            "confidential_or_real_claim_data_included": False,
            "source_roots": source_roots,
            "source_artifacts": source_artifacts,
            "figure_ids": list(FIGURE_IDS),
            "table_ids": list(TABLE_IDS),
            "figure_count": len(figure_records),
            "table_count": len(table_records),
            "figures": figure_records,
            "tables": table_records,
            "regeneration_map": regeneration_map,
            "source_to_asset_map": {
                record["asset_id"]: {
                    "source_csv_path": record["source_csv_path"],
                    "source_csv_sha256": record["source_csv_sha256"],
                    "run_ids": record["run_ids"],
                    "source_artifact_sha256": record[
                        "source_artifact_sha256"
                    ],
                    "source_root_key": record["source_root_key"],
                }
                for record in [*figure_records, *table_records]
            },
            "historical_manifest_sha256": _sha256(
                historical_manifest_path
            ),
            "v13_overlay_manifest_sha256": _sha256(
                overlay_dir / "v13_manuscript_asset_manifest.json"
            ),
            "stale_revision_semantics_present": False,
            "generated_files": generated_files,
        }
        _write_json(staging / "v13_complete_asset_manifest.json", manifest)
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(staging, destination)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _record_map(
    records: Any,
    key: str,
    expected: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    if not isinstance(records, list):
        raise ValueError(f"Historical manifest lacks {key} records.")
    result = {
        str(record.get(key)): record
        for record in records
        if isinstance(record, dict)
    }
    if set(result) != set(expected):
        raise ValueError(
            f"Historical manifest {key} coverage is incomplete: {sorted(result)}"
        )
    return result


def _record_subset(
    records: Any,
    key: str,
    expected: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    if not isinstance(records, list):
        raise ValueError(f"v13 overlay manifest lacks {key} records.")
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        record_id = str(record.get(key))
        if record_id in result:
            raise ValueError(f"v13 overlay duplicates {key}: {record_id}")
        result[record_id] = record
    missing = set(expected) - set(result)
    if missing:
        raise ValueError(
            f"v13 overlay {key} coverage is incomplete: {sorted(missing)}"
        )
    return {record_id: result[record_id] for record_id in expected}


def _validate_overlay_identity(manifest: dict[str, Any]) -> None:
    required_strings = {
        "historical_evidence_role",
        "confirmatory_evidence_role",
        "confirmatory_scenario_id",
        "historical_aggregate_run_id",
        "selection_metric",
        "selection_metric_unit",
        "pr_auc_definition",
    }
    if any(
        not isinstance(manifest.get(key), str) or not manifest[key]
        for key in required_strings
    ):
        raise ValueError("v13 overlay manifest identity fields are incomplete.")
    if manifest.get("confirmatory_seed") != 202611:
        raise ValueError("v13 overlay confirmatory seed is invalid.")
    if (
        manifest.get("selection_metric")
        != "fraud_amount_recovered_at_1pct"
        or manifest.get("selection_metric_unit") != "JPY"
        or manifest.get("pr_auc_definition")
        != "sklearn_average_precision_score_non_interpolated"
        or manifest.get("raw_row_level_data_included") is not False
        or manifest.get("confidential_or_real_claim_data_included") is not False
    ):
        raise ValueError("v13 overlay metric or privacy identity is invalid.")
    for key in ("primary_diagnostic_run_ids", "confirmatory_run_ids"):
        run_ids = manifest.get(key)
        if (
            not isinstance(run_ids, dict)
            or not run_ids
            or any(not isinstance(value, str) or not value for value in run_ids.values())
        ):
            raise ValueError(f"v13 overlay {key} is invalid.")
    source_artifacts = manifest.get("source_artifacts")
    if (
        not isinstance(source_artifacts, dict)
        or set(source_artifacts)
        != {
            "historical_aggregate_manifest",
            "primary_diagnostic_metadata",
            "confirmatory_manifest",
        }
    ):
        raise ValueError("v13 overlay source-artifact inventory is invalid.")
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
            or re.fullmatch(
                r"[0-9a-f]{64}",
                str(descriptor.get("sha256", "")),
            )
            is None
            or not isinstance(descriptor.get("size_bytes"), int)
            or descriptor["size_bytes"] <= 0
            or not isinstance(descriptor.get("run_ids"), dict)
            or not descriptor["run_ids"]
        ):
            raise ValueError(f"v13 overlay source hash is invalid: {name}")
    source_roots = manifest.get("source_roots")
    if (
        not isinstance(source_roots, dict)
        or set(source_roots)
        != {
            "v13_historical_aggregate",
            "primary_diagnostic_scenario",
            "confirmatory_public_evidence",
            "confirmatory_scenario",
            "v13_overlay_assets",
        }
        or any(
            not isinstance(record, dict)
            or set(record) != {"project_relative", "run_ids"}
            or not isinstance(record.get("project_relative"), str)
            or not record["project_relative"]
            or not isinstance(record.get("run_ids"), dict)
            or not record["run_ids"]
            for record in source_roots.values()
        )
    ):
        raise ValueError("v13 overlay source-root graph is invalid.")


def _validate_historical_files(
    directory: Path,
    manifest: dict[str, Any],
    figures: dict[str, dict[str, Any]],
    tables: dict[str, dict[str, Any]],
) -> None:
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("Historical asset manifest lacks artifact hashes.")
    hashes = {
        str(record["archive_path"]): str(record["sha256"])
        for record in artifacts
        if isinstance(record, dict)
        and "archive_path" in record
        and "sha256" in record
    }
    relatives = []
    for figure_id in figures:
        relatives.extend(
            [
                f"figures/source_data/{figure_id}_source.csv",
                f"figures/{figure_id}.png",
                f"figures/{figure_id}.pdf",
                f"figures/captions/{figure_id}_caption.json",
            ]
        )
    for table_id in tables:
        relatives.extend(
            [
                f"tables/source_data/{table_id}_source.csv",
                f"tables/{table_id}.tex",
            ]
        )
    for relative in relatives:
        path = directory / relative
        matches = [
            digest
            for archive_path, digest in hashes.items()
            if archive_path.endswith(f"/{relative}")
            or archive_path == relative
        ]
        if not path.is_file() or len(matches) != 1 or _sha256(path) != matches[0]:
            raise ValueError(
                f"Historical asset is missing or stale: {relative}"
            )
    for figure_id in figures:
        caption = _read_json(
            directory / "figures" / "captions" / f"{figure_id}_caption.json"
        )
        _reject_stale_caption(caption, figure_id)


def _validate_overlay_files(
    directory: Path,
    manifest: dict[str, Any],
) -> None:
    generated = manifest.get("generated_files")
    if not isinstance(generated, dict) or not generated:
        raise ValueError("v13 overlay manifest lacks generated-file hashes.")
    required = []
    for source in OVERLAY_FIGURES.values():
        required.extend(
            [
                f"figures/source_data/{source}_source.csv",
                f"figures/{source}.png",
                f"figures/{source}.pdf",
                f"figures/captions/{source}_caption.json",
            ]
        )
    for source in OVERLAY_TABLES.values():
        required.extend(
            [
                f"tables/source_data/{source}_source.csv",
                f"tables/{source}.tex",
            ]
        )
    for relative in required:
        record = generated.get(relative)
        path = directory / relative
        if (
            not isinstance(record, dict)
            or not path.is_file()
            or record.get("sha256") != _sha256(path)
            or record.get("size_bytes") != path.stat().st_size
        ):
            raise ValueError(f"v13 overlay asset is missing or stale: {relative}")


def _copy_figure_overlay(
    source_root: Path,
    target_root: Path,
    source_stem: str,
    target_stem: str,
) -> None:
    mappings = [
        (
            source_root
            / "figures"
            / "source_data"
            / f"{source_stem}_source.csv",
            target_root
            / "figures"
            / "source_data"
            / f"{target_stem}_source.csv",
        ),
        (
            source_root / "figures" / f"{source_stem}.png",
            target_root / "figures" / f"{target_stem}.png",
        ),
        (
            source_root / "figures" / f"{source_stem}.pdf",
            target_root / "figures" / f"{target_stem}.pdf",
        ),
        (
            source_root
            / "figures"
            / "captions"
            / f"{source_stem}_caption.json",
            target_root
            / "figures"
            / "captions"
            / f"{target_stem}_caption.json",
        ),
    ]
    for source, target in mappings:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _copy_table_overlay(
    source_root: Path,
    target_root: Path,
    source_stem: str,
    target_stem: str,
) -> None:
    for source, target in [
        (
            source_root
            / "tables"
            / "source_data"
            / f"{source_stem}_source.csv",
            target_root
            / "tables"
            / "source_data"
            / f"{target_stem}_source.csv",
        ),
        (
            source_root / "tables" / f"{source_stem}.tex",
            target_root / "tables" / f"{target_stem}.tex",
        ),
    ]:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _normalize_figure_caption(
    root: Path,
    figure_id: str,
    *,
    historical_record: dict[str, Any],
    overlay_record: dict[str, Any] | None,
    source_root_key: str,
    source_kind: str,
) -> dict[str, Any]:
    caption_path = (
        root / "figures" / "captions" / f"{figure_id}_caption.json"
    )
    caption = _read_json(caption_path)
    _reject_stale_caption(caption, figure_id)
    source_path = (
        root / "figures" / "source_data" / f"{figure_id}_source.csv"
    )
    frame = pd.read_csv(source_path)
    if overlay_record is not None:
        source_figure_id = OVERLAY_FIGURES[figure_id]
        if (
            overlay_record.get("source_csv_path")
            != f"figures/source_data/{source_figure_id}_source.csv"
            or overlay_record.get("source_csv_sha256") != _sha256(source_path)
            or overlay_record.get("png_path")
            != f"figures/{source_figure_id}.png"
            or overlay_record.get("pdf_path")
            != f"figures/{source_figure_id}.pdf"
            or overlay_record.get("source_root_key") != source_root_key
        ):
            raise ValueError(
                f"{figure_id} overlay figure provenance is stale."
            )
    source_record = overlay_record or historical_record
    run_ids = source_record.get(
        "run_ids",
        caption.get("run_ids", historical_record.get("run_ids", {})),
    )
    if not isinstance(run_ids, dict) or not run_ids:
        raise ValueError(f"{figure_id} run identity is missing.")
    source_hashes = source_record.get(
        "source_artifact_sha256",
        source_record.get(
            "source_dependencies",
            caption.get(
                "source_artifact_sha256",
                caption.get(
                    "source_dependencies",
                    historical_record.get("source_dependencies", {}),
                ),
            ),
        ),
    )
    source_hashes = _flatten_source_hashes(source_hashes)
    generation_script, plot_function, generation_argv = (
        _figure_generation_metadata(caption, historical_record, figure_id)
    )
    if (generation_script, plot_function) != EXPECTED_FIGURE_GENERATORS[
        figure_id
    ]:
        raise ValueError(
            f"{figure_id} declares an unexpected plotting entry point."
        )
    payload = {
        "schema_version": "v13-figure-caption-v1",
        "figure_id": figure_id,
        "title": str(caption.get("title", figure_id)),
        "caption": str(caption.get("caption", "")),
        "source_csv_path": (
            f"figures/source_data/{figure_id}_source.csv"
        ),
        "source_csv_sha256": _sha256(source_path),
        "source_columns": [str(value) for value in frame.columns],
        "source_row_count": len(frame),
        "png_path": f"figures/{figure_id}.png",
        "pdf_path": f"figures/{figure_id}.pdf",
        "caption_metadata_path": (
            f"figures/captions/{figure_id}_caption.json"
        ),
        "run_ids": run_ids,
        "source_artifact_sha256": source_hashes,
        "source_root_key": source_root_key,
        "source_kind": source_kind,
        "generation_script": generation_script,
        "plot_function": plot_function,
        "generation_argv": generation_argv,
    }
    _write_json(caption_path, payload)
    return {
        "asset_id": figure_id,
        **payload,
        "png_sha256": _sha256(root / payload["png_path"]),
        "pdf_sha256": _sha256(root / payload["pdf_path"]),
        "caption_metadata_sha256": _sha256(caption_path),
    }


def _table_record(
    root: Path,
    table_id: str,
    *,
    historical_record: dict[str, Any],
    overlay_record: dict[str, Any] | None,
    source_root_key: str,
    source_kind: str,
) -> dict[str, Any]:
    source_path = (
        root / "tables" / "source_data" / f"{table_id}_source.csv"
    )
    tex_path = root / "tables" / f"{table_id}.tex"
    frame = pd.read_csv(source_path)
    if overlay_record is not None:
        source_table_id = OVERLAY_TABLES[table_id]
        if (
            overlay_record.get("source_csv_path")
            != f"tables/source_data/{source_table_id}_source.csv"
            or overlay_record.get("source_csv_sha256")
            != _sha256(source_path)
            or overlay_record.get("tex_path")
            != f"tables/{source_table_id}.tex"
        ):
            raise ValueError(
                f"{table_id} overlay table provenance is stale."
            )
    source_record = overlay_record or historical_record
    run_ids = source_record.get("run_ids", {})
    if "run_id" in frame.columns:
        observed_run_ids = set(frame["run_id"].astype(str))
        if len(observed_run_ids) != 1:
            raise ValueError(f"{table_id} has inconsistent run_id values.")
        combined_run_id = next(iter(observed_run_ids))
        if isinstance(run_ids, dict) and run_ids.get("combined_run_id"):
            if str(run_ids["combined_run_id"]) != combined_run_id:
                raise ValueError(f"{table_id} combined run ID is inconsistent.")
        else:
            run_ids = {"combined_run_id": combined_run_id}
    if "combined_run_id" in frame.columns:
        observed_run_ids = set(frame["combined_run_id"].astype(str))
        if len(observed_run_ids) != 1:
            raise ValueError(
                f"{table_id} has inconsistent combined_run_id values."
            )
        combined_run_id = next(iter(observed_run_ids))
        if not isinstance(run_ids, dict):
            run_ids = {}
        if run_ids.get("combined_run_id") not in (None, combined_run_id):
            raise ValueError(f"{table_id} combined run ID is inconsistent.")
        run_ids = {**run_ids, "combined_run_id": combined_run_id}
    if not isinstance(run_ids, dict) or not run_ids:
        raise ValueError(f"{table_id} run identity is missing.")
    source_hashes = _flatten_source_hashes(
        source_record.get(
            "source_artifact_sha256",
            source_record.get("source_dependencies", {}),
        )
    )
    generation_script, render_function, generation_argv = (
        _table_generation_metadata(source_record, table_id)
    )
    if (generation_script, render_function) != EXPECTED_TABLE_GENERATORS[
        table_id
    ]:
        raise ValueError(
            f"{table_id} declares an unexpected table renderer."
        )
    return {
        "asset_id": table_id,
        "table_id": table_id,
        "schema_version": "v13-table-asset-v1",
        "source_csv_path": f"tables/source_data/{table_id}_source.csv",
        "source_csv_sha256": _sha256(source_path),
        "source_columns": [str(value) for value in frame.columns],
        "source_row_count": len(frame),
        "tex_path": f"tables/{table_id}.tex",
        "tex_sha256": _sha256(tex_path),
        "run_ids": run_ids,
        "source_artifact_sha256": source_hashes,
        "source_root_key": source_root_key,
        "source_kind": source_kind,
        "generation_script": generation_script,
        "render_function": render_function,
        "generation_argv": generation_argv,
    }


def _figure_generation_metadata(
    caption: dict[str, Any],
    historical_record: dict[str, Any],
    figure_id: str,
) -> tuple[str, str, list[str]]:
    generation_script = caption.get(
        "generation_script",
        historical_record.get("generation_script"),
    )
    plot_function = caption.get(
        "plot_function",
        historical_record.get("plot_function"),
    )
    generation_argv = caption.get(
        "generation_argv",
        caption.get(
            "generation_argv_template",
            historical_record.get("generation_argv"),
        ),
    )
    return _validated_generation_metadata(
        generation_script,
        plot_function,
        generation_argv,
        figure_id,
        function_prefix="_plot_",
    )


def _table_generation_metadata(
    record: dict[str, Any],
    table_id: str,
) -> tuple[str, str, list[str]]:
    return _validated_generation_metadata(
        record.get("generation_script"),
        record.get("render_function"),
        record.get(
            "generation_argv",
            record.get("generation_argv_template"),
        ),
        table_id,
        function_prefix="_",
    )


def _validated_generation_metadata(
    generation_script: Any,
    function: Any,
    generation_argv: Any,
    asset_id: str,
    *,
    function_prefix: str,
) -> tuple[str, str, list[str]]:
    script = str(generation_script or "")
    function_name = str(function or "")
    if (
        not script.startswith("scripts/")
        or Path(script).is_absolute()
        or ".." in Path(script).parts
        or not function_name.startswith(function_prefix)
        or not isinstance(generation_argv, list)
        or not generation_argv
        or any(not isinstance(value, str) or not value for value in generation_argv)
    ):
        raise ValueError(
            f"{asset_id} lacks a reproducible original generation entry point."
        )
    return script, function_name, list(generation_argv)


def _flatten_source_hashes(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("Asset source hashes are missing.")
    result = {}
    for name, record in value.items():
        digest = record.get("sha256") if isinstance(record, dict) else record
        digest = str(digest)
        if len(digest) != 64:
            raise ValueError(f"Invalid source hash for {name}.")
        result[str(name)] = digest
    if not result:
        raise ValueError("Asset source hashes are empty.")
    return result


def _reject_stale_caption(payload: dict[str, Any], figure_id: str) -> None:
    prose = " ".join(
        str(payload.get(key, "")) for key in ["title", "caption"]
    ).lower()
    if any(
        token in prose.split()
        or f"{token} " in prose
        or f"{token}-" in prose
        for token in STALE_CAPTION_TOKENS
    ):
        raise ValueError(
            f"Stale r12/v12 caption semantics remain in {figure_id}."
        )


def _assert_no_stale_semantics(root: Path) -> None:
    """Scan every staged output, including extracted PDF text, before publish."""

    findings = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        raw = path.read_bytes()
        fragments = [raw.decode("latin-1", errors="ignore")]
        if path.suffix.lower() in TEXT_OUTPUT_SUFFIXES:
            try:
                fragments.append(raw.decode("utf-8"))
            except UnicodeDecodeError as error:
                raise ValueError(
                    f"Text output is not valid UTF-8: {path.relative_to(root)}"
                ) from error
        elif path.suffix.lower() == ".pdf":
            try:
                reader = PdfReader(BytesIO(raw), strict=True)
                if reader.is_encrypted or not reader.pages:
                    raise ValueError("encrypted or empty PDF")
                fragments.extend(page.extract_text() or "" for page in reader.pages)
            except (PdfReadError, ValueError) as error:
                raise ValueError(
                    f"Unable to inspect final PDF content: {path.relative_to(root)}"
                ) from error
        combined = "\n".join(fragments)
        matches = [
            match.group(0)
            for pattern in STALE_SEMANTIC_PATTERNS
            for match in pattern.finditer(combined)
        ]
        if matches:
            findings.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "matches": sorted(set(matches)),
                }
            )
    if findings:
        raise ValueError(
            "Stale revision semantics remain in complete v13 assets: "
            f"{findings}"
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        (
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical-asset-dir", required=True)
    parser.add_argument("--historical-manifest", required=True)
    parser.add_argument("--historical-run-root", required=True)
    parser.add_argument("--v13-overlay-dir", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    manifest = assemble_complete_assets(
        args.historical_asset_dir,
        args.historical_manifest,
        args.v13_overlay_dir,
        args.output_dir,
        project_root=args.project_root,
        historical_run_root=args.historical_run_root,
        overwrite=args.overwrite,
    )
    print(
        f"validation_status={manifest['validation_status']} "
        f"figures={manifest['figure_count']} tables={manifest['table_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
