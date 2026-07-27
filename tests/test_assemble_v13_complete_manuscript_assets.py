import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import pandas as pd
from pypdf import PdfWriter
import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "assemble_v13_complete_manuscript_assets.py"
)
SPEC = importlib.util.spec_from_file_location("v13_complete_assets", SCRIPT)
assert SPEC and SPEC.loader
assembler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assembler)
QA_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "validate_v13_submission.py"
)
QA_SPEC = importlib.util.spec_from_file_location(
    "v13_complete_asset_qa_contract",
    QA_SCRIPT,
)
assert QA_SPEC and QA_SPEC.loader
qa = importlib.util.module_from_spec(QA_SPEC)
sys.modules[QA_SPEC.name] = qa
QA_SPEC.loader.exec_module(qa)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True),
        encoding="utf-8",
    )


def _pdf(path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as handle:
        writer.write(handle)


def _historical_fixture(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "historical_assets"
    figures = []
    tables = []
    artifacts = []
    source_artifact = tmp_path / "source.csv"
    source_artifact.write_bytes(b"historical source evidence\n")
    source_hash = _sha(source_artifact)
    historical_run_ids = {
        "primary_seed_202604": {
            "generation_run_id": "historical-generation-run",
            "model_experiment_id": "exp-test",
            "combined_run_id": "historical-run",
        }
    }
    for figure_id in assembler.FIGURE_IDS:
        paths = {
            "source": (
                root
                / "figures"
                / "source_data"
                / f"{figure_id}_source.csv"
            ),
            "png": root / "figures" / f"{figure_id}.png",
            "pdf": root / "figures" / f"{figure_id}.pdf",
            "caption": (
                root
                / "figures"
                / "captions"
                / f"{figure_id}_caption.json"
            ),
        }
        paths["source"].parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"run_id": "historical-run", "value": 1.0}]).to_csv(
            paths["source"], index=False
        )
        paths["png"].write_bytes(b"safe png")
        _pdf(paths["pdf"])
        generation_script, plot_function = (
            assembler.EXPECTED_FIGURE_GENERATORS[figure_id]
        )
        _json(
            paths["caption"],
            {
                "title": f"Corrected {figure_id}",
                "caption": "Corrected historical diagnostic evidence.",
                "run_ids": {"model_experiment_id": "exp-test"},
                "source_dependencies": {
                    "source.csv": {"sha256": source_hash}
                },
                "generation_script": generation_script,
                "plot_function": plot_function,
                "generation_argv": [
                    "python",
                    generation_script,
                    "--figure-id",
                    figure_id,
                ],
            },
        )
        figures.append(
            {
                "figure_id": figure_id,
                "run_ids": {"model_experiment_id": "exp-test"},
                "source_dependencies": {
                    "source.csv": {"sha256": source_hash}
                },
                "generation_script": generation_script,
                "plot_function": plot_function,
                "generation_argv": [
                    "python",
                    generation_script,
                    "--figure-id",
                    figure_id,
                ],
            }
        )
        for path in paths.values():
            artifacts.append(
                {
                    "archive_path": (
                        f"jdsa_manuscript_v13_final/"
                        f"{path.relative_to(root).as_posix()}"
                    ),
                    "sha256": _sha(path),
                }
            )
    for table_id in assembler.TABLE_IDS:
        source = (
            root
            / "tables"
            / "source_data"
            / f"{table_id}_source.csv"
        )
        tex = root / "tables" / f"{table_id}.tex"
        source.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"run_id": "historical-run", "value": 1.0}]).to_csv(
            source, index=False
        )
        tex.write_text("safe table\n", encoding="utf-8")
        generation_script, render_function = (
            assembler.EXPECTED_TABLE_GENERATORS[table_id]
        )
        tables.append(
            {
                "table_id": table_id,
                "run_ids": {"model_experiment_id": "exp-test"},
                "source_dependencies": {
                    "source.csv": {"sha256": source_hash}
                },
                "generation_script": generation_script,
                "render_function": render_function,
                "generation_argv": [
                    "python",
                    generation_script,
                    "--table-id",
                    table_id,
                ],
            }
        )
        for path in [source, tex]:
            artifacts.append(
                {
                    "archive_path": (
                        f"jdsa_manuscript_v13_final/"
                        f"{path.relative_to(root).as_posix()}"
                    ),
                    "sha256": _sha(path),
                }
            )
    manifest = tmp_path / "historical_manifest.json"
    _json(
        manifest,
            {
                "schema_version": "manuscript-assets-v1",
                "run_ids": historical_run_ids,
                "figures": figures,
                "tables": tables,
                "artifacts": artifacts,
            },
    )
    return root, manifest


def _overlay_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "overlay"
    generated = {}
    figures = []
    tables = []
    historical_aggregate_root = tmp_path / "historical_aggregate"
    primary_root = tmp_path / "primary_seed_202604"
    confirmatory_public_root = tmp_path / "confirmatory_public"
    confirmatory_root = tmp_path / "confirmatory_seed_202611"
    for directory in (
        historical_aggregate_root,
        primary_root,
        confirmatory_public_root,
        confirmatory_root,
        root,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    primary_run_ids = {
        "generation_run_id": "primary-generation-run",
        "model_experiment_id": "primary-model-run",
        "combined_run_id": "historical-run",
    }
    confirmatory_run_ids = {
        "generation_run_id": "generation-run",
        "model_experiment_id": "model-run",
        "combined_run_id": "overlay-run",
    }
    historical_aggregate_run_ids = {
        "aggregate_run_id": "historical-aggregate-run"
    }
    overlay_run_ids = {
        "historical_aggregate_run_id": "historical-aggregate-run",
        "primary_diagnostic_combined_run_id": "historical-run",
        "confirmatory_combined_run_id": "overlay-run",
    }
    aggregate_manifest = (
        historical_aggregate_root / "ten_scenario_corrected_manifest.json"
    )
    primary_metadata = (
        primary_root / "primary_corrected_diagnostic_metadata.json"
    )
    confirmatory_manifest = (
        confirmatory_public_root / "confirmatory_evidence_manifest.json"
    )
    _json(
        aggregate_manifest,
        {
            "schema_version": "ten-scenario-corrected-v1",
            "aggregate_run_id": "historical-aggregate-run",
        },
    )
    _json(
        primary_metadata,
        {
            "schema_version": "primary-diagnostic-v1",
            "run_ids": primary_run_ids,
        },
    )
    _json(
        confirmatory_manifest,
        {
            "schema_version": "confirmatory-evidence-v1",
            "run_ids": confirmatory_run_ids,
        },
    )
    primary_source = primary_root / "source.csv"
    confirmatory_source = confirmatory_root / "source.csv"
    primary_source.write_bytes(b"primary diagnostic source evidence\n")
    confirmatory_source.write_bytes(b"confirmatory source evidence\n")
    primary_source_hash = _sha(primary_source)
    confirmatory_source_hash = _sha(confirmatory_source)
    for stem in set(assembler.OVERLAY_FIGURES.values()):
        target = next(
            target
            for target, source in assembler.OVERLAY_FIGURES.items()
            if source == stem
        )
        generation_script, plot_function = (
            assembler.EXPECTED_FIGURE_GENERATORS[target]
        )
        files = [
            root / "figures" / "source_data" / f"{stem}_source.csv",
            root / "figures" / f"{stem}.png",
            root / "figures" / f"{stem}.pdf",
            root / "figures" / "captions" / f"{stem}_caption.json",
        ]
        files[0].parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"run_id": "overlay-run", "value": 2.0}]).to_csv(
            files[0], index=False
        )
        files[1].write_bytes(b"overlay png")
        _pdf(files[2])
        _json(
            files[3],
            {
                "title": f"Corrected {stem}",
                "caption": "Confirmatory or corrected v13 evidence.",
                "run_ids": {"combined_run_id": "overlay-run"},
                "source_artifact_sha256": {
                    "source.csv": (
                        confirmatory_source_hash
                        if target
                        in {
                            "Fig2_model_comparison",
                            "Fig7_calibration_curve",
                        }
                        else primary_source_hash
                    )
                },
                "generation_script": generation_script,
                "plot_function": plot_function,
                "generation_argv": [
                    "python",
                    generation_script,
                    "--output-dir",
                    "<output>",
                ],
            },
        )
        source_root_key = (
            "confirmatory_scenario"
            if target
            in {
                "Fig2_model_comparison",
                "Fig7_calibration_curve",
            }
            else "primary_diagnostic_scenario"
        )
        source_hash = (
            confirmatory_source_hash
            if source_root_key == "confirmatory_scenario"
            else primary_source_hash
        )
        authoritative_source_key = (
            "model/source.csv"
            if source_root_key == "confirmatory_scenario"
            else "source.csv"
        )
        figures.append(
            {
                "figure_id": stem,
                "source_csv_path": (
                    f"figures/source_data/{stem}_source.csv"
                ),
                "source_csv_sha256": _sha(files[0]),
                "png_path": f"figures/{stem}.png",
                "pdf_path": f"figures/{stem}.pdf",
                "run_ids": {"combined_run_id": "overlay-run"},
                "source_artifact_sha256": {
                    authoritative_source_key: source_hash
                },
                "source_root_key": source_root_key,
                "generation_script": generation_script,
                "plot_function": plot_function,
                "generation_argv": [
                    "python",
                    generation_script,
                    "--output-dir",
                    "<output>",
                ],
            }
        )
        for path in files:
            relative = path.relative_to(root).as_posix()
            generated[relative] = {
                "sha256": _sha(path),
                "size_bytes": path.stat().st_size,
            }
    for stem in set(assembler.OVERLAY_TABLES.values()):
        target = next(
            target
            for target, source in assembler.OVERLAY_TABLES.items()
            if source == stem
        )
        generation_script, render_function = (
            assembler.EXPECTED_TABLE_GENERATORS[target]
        )
        source = root / "tables" / "source_data" / f"{stem}_source.csv"
        tex = root / "tables" / f"{stem}.tex"
        source.parent.mkdir(parents=True, exist_ok=True)
        run_column = (
            "combined_run_id"
            if target == "Table4_temporal_model_evaluation"
            else "run_id"
        )
        pd.DataFrame([{run_column: "overlay-run", "value": 2.0}]).to_csv(
            source, index=False
        )
        tex.write_text("overlay table\n", encoding="utf-8")
        tables.append(
            {
                "table_id": stem,
                "source_csv_path": (
                    f"tables/source_data/{stem}_source.csv"
                ),
                "source_csv_sha256": _sha(source),
                "tex_path": f"tables/{stem}.tex",
                "run_ids": {
                    "generation_run_id": "generation-run",
                    "model_experiment_id": "model-run",
                    "combined_run_id": "overlay-run",
                },
                "source_artifact_sha256": {
                    "source.csv": (
                        confirmatory_source_hash
                        if target
                        in {
                            "Table4_temporal_model_evaluation",
                            "Table5_operational_thresholds",
                        }
                        else primary_source_hash
                    )
                },
                "generation_script": generation_script,
                "render_function": render_function,
                "generation_argv": [
                    "python",
                    generation_script,
                    "--output-dir",
                    "<output>",
                ],
            }
        )
        for path in [source, tex]:
            relative = path.relative_to(root).as_posix()
            generated[relative] = {
                "sha256": _sha(path),
                "size_bytes": path.stat().st_size,
            }
    _json(
        root / "v13_manuscript_asset_manifest.json",
        {
            "schema_version": "v13-manuscript-assets-v1",
            "validation_status": "PASS",
            "historical_evidence_role": (
                "corrected_historical_diagnostic_supporting"
            ),
            "confirmatory_evidence_role": (
                "independent_precommitted_confirmatory"
            ),
            "confirmatory_scenario_id": "confirmatory_seed_202611",
            "confirmatory_seed": 202611,
            "historical_aggregate_run_id": "historical-aggregate-run",
            "primary_diagnostic_run_ids": primary_run_ids,
            "confirmatory_run_ids": confirmatory_run_ids,
            "source_roots": {
                "v13_historical_aggregate": {
                    "project_relative": "historical_aggregate",
                    "run_ids": historical_aggregate_run_ids,
                },
                "primary_diagnostic_scenario": {
                    "project_relative": "primary_seed_202604",
                    "run_ids": primary_run_ids,
                },
                "confirmatory_public_evidence": {
                    "project_relative": "confirmatory_public",
                    "run_ids": confirmatory_run_ids,
                },
                "confirmatory_scenario": {
                    "project_relative": "confirmatory_seed_202611",
                    "run_ids": confirmatory_run_ids,
                },
                "v13_overlay_assets": {
                    "project_relative": "overlay",
                    "run_ids": overlay_run_ids,
                },
            },
            "selection_metric": "fraud_amount_recovered_at_1pct",
            "selection_metric_unit": "JPY",
            "pr_auc_definition": (
                "sklearn_average_precision_score_non_interpolated"
            ),
            "raw_row_level_data_included": False,
            "confidential_or_real_claim_data_included": False,
            "source_artifacts": {
                "historical_aggregate_manifest": {
                    "root_key": "v13_historical_aggregate",
                    "run_relative": "ten_scenario_corrected_manifest.json",
                    "project_relative": (
                        "historical_aggregate/"
                        "ten_scenario_corrected_manifest.json"
                    ),
                    "sha256": _sha(aggregate_manifest),
                    "size_bytes": aggregate_manifest.stat().st_size,
                    "run_ids": historical_aggregate_run_ids,
                },
                "primary_diagnostic_metadata": {
                    "root_key": "primary_diagnostic_scenario",
                    "run_relative": (
                        "primary_corrected_diagnostic_metadata.json"
                    ),
                    "project_relative": (
                        "primary_seed_202604/"
                        "primary_corrected_diagnostic_metadata.json"
                    ),
                    "sha256": _sha(primary_metadata),
                    "size_bytes": primary_metadata.stat().st_size,
                    "run_ids": primary_run_ids,
                },
                "confirmatory_manifest": {
                    "root_key": "confirmatory_public_evidence",
                    "run_relative": "confirmatory_evidence_manifest.json",
                    "project_relative": (
                        "confirmatory_public/"
                        "confirmatory_evidence_manifest.json"
                    ),
                    "sha256": _sha(confirmatory_manifest),
                    "size_bytes": confirmatory_manifest.stat().st_size,
                    "run_ids": confirmatory_run_ids,
                },
            },
            "figures": figures,
            "tables": tables,
            "generated_files": generated,
        },
    )
    return root


def test_assembler_emits_exact_complete_v13_registry(tmp_path: Path) -> None:
    historical, historical_manifest = _historical_fixture(tmp_path)
    overlay = _overlay_fixture(tmp_path)
    output = tmp_path / "complete"

    manifest = assembler.assemble_complete_assets(
        historical,
        historical_manifest,
        overlay,
        output,
    )

    assert manifest["figure_ids"] == list(assembler.FIGURE_IDS)
    assert manifest["table_ids"] == list(assembler.TABLE_IDS)
    assert manifest["figure_count"] == 8
    assert manifest["table_count"] == 8
    assert manifest["schema_version"] == assembler.ASSET_SCHEMA
    assert set(manifest["source_to_asset_map"]) == {
        *assembler.FIGURE_IDS,
        *assembler.TABLE_IDS,
    }
    assert set(manifest["regeneration_map"]) == {
        *assembler.FIGURE_IDS,
        *assembler.TABLE_IDS,
    }
    assert qa._validate_asset_manifest_identity(manifest) == []
    for figure_id in assembler.FIGURE_IDS:
        for suffix in [".png", ".pdf"]:
            assert (output / "figures" / f"{figure_id}{suffix}").is_file()
        assert (
            output
            / "figures"
            / "source_data"
            / f"{figure_id}_source.csv"
        ).is_file()
        caption = json.loads(
            (
                output
                / "figures"
                / "captions"
                / f"{figure_id}_caption.json"
            ).read_text(encoding="utf-8")
        )
        assert caption["schema_version"] == "v13-figure-caption-v1"
        assert caption["run_ids"]
        assert caption["source_artifact_sha256"]
        expected_script, expected_function = (
            assembler.EXPECTED_FIGURE_GENERATORS[figure_id]
        )
        assert caption["generation_script"] == expected_script
        assert caption["plot_function"] == expected_function
        assert caption["generation_argv"]
    for table_id in assembler.TABLE_IDS:
        assert (output / "tables" / f"{table_id}.tex").is_file()
        assert (
            output
            / "tables"
            / "source_data"
            / f"{table_id}_source.csv"
        ).is_file()
    table4 = next(
        record
        for record in manifest["tables"]
        if record["asset_id"] == "Table4_temporal_model_evaluation"
    )
    assert table4["run_ids"]["combined_run_id"] == "overlay-run"
    for figure_id in ("Fig2_model_comparison", "Fig7_calibration_curve"):
        figure = next(
            record
            for record in manifest["figures"]
            if record["asset_id"] == figure_id
        )
        expected_hashes = {
            "model/source.csv": _sha(
                tmp_path / "confirmatory_seed_202611/source.csv"
            )
        }
        assert figure["source_artifact_sha256"] == expected_hashes
        assert (
            manifest["source_to_asset_map"][figure_id][
                "source_artifact_sha256"
            ]
            == expected_hashes
        )
        caption = json.loads(
            (
                output
                / "figures"
                / "captions"
                / f"{figure_id}_caption.json"
            ).read_text(encoding="utf-8")
        )
        assert caption["source_artifact_sha256"] == expected_hashes


def test_assembler_rejects_stale_r12_caption_semantics(
    tmp_path: Path,
) -> None:
    historical, historical_manifest = _historical_fixture(tmp_path)
    overlay = _overlay_fixture(tmp_path)
    caption_path = (
        historical
        / "figures"
        / "captions"
        / "Fig1_pipeline_flow_caption.json"
    )
    caption = json.loads(caption_path.read_text(encoding="utf-8"))
    caption["caption"] = "Legacy r12 final interval."
    _json(caption_path, caption)
    manifest = json.loads(
        historical_manifest.read_text(encoding="utf-8")
    )
    for record in manifest["artifacts"]:
        if record["archive_path"].endswith(
            "Fig1_pipeline_flow_caption.json"
        ):
            record["sha256"] = _sha(caption_path)
    _json(historical_manifest, manifest)

    with pytest.raises(ValueError, match="Stale r12/v12"):
        assembler.assemble_complete_assets(
            historical,
            historical_manifest,
            overlay,
            tmp_path / "complete",
        )


def test_assembler_scans_all_final_content_for_stale_revision_semantics(
    tmp_path: Path,
) -> None:
    historical, historical_manifest = _historical_fixture(tmp_path)
    overlay = _overlay_fixture(tmp_path)
    table = historical / "tables" / "Table6_mechanism_challenge.tex"
    table.write_text(
        "Mechanism rows use the R12 final interval.\n",
        encoding="utf-8",
    )
    manifest = json.loads(
        historical_manifest.read_text(encoding="utf-8")
    )
    for record in manifest["artifacts"]:
        if record["archive_path"].endswith(
            "Table6_mechanism_challenge.tex"
        ):
            record["sha256"] = _sha(table)
    _json(historical_manifest, manifest)

    with pytest.raises(
        ValueError,
        match="Stale revision semantics remain",
    ):
        assembler.assemble_complete_assets(
            historical,
            historical_manifest,
            overlay,
            tmp_path / "complete",
        )


def test_readme_documents_executable_v13_reporting_and_qa_workflow() -> None:
    project_root = Path(__file__).resolve().parents[1]
    readme = (project_root / "README.md").read_text(encoding="utf-8")

    required_commands = [
        "scripts/export_confirmatory_evidence.py",
        "scripts/generate_v13_manuscript_assets.py",
        "scripts/assemble_v13_complete_manuscript_assets.py",
        "--collect-test-evidence",
        "--asset-manifest \"$V13_COMPLETE_MANIFEST\"",
        "scripts/build_v13_submission_package.py build",
        "scripts/build_v13_submission_package.py verify",
        "--verify-package",
        "--build-receipt \"$V13_BUILD_RECEIPT\"",
    ]
    assert all(command in readme for command in required_commands)
    assert "Table5_operational_thresholds" in readme
    assert (
        readme.count("## Executable v13 reporting, QA, and package workflow")
        == 1
    )
    assert re.search(r"\ball\s+\d+\s+tests\b", readme, flags=re.IGNORECASE) is None
    assert (project_root / "docs" / "ARCHITECTURE_AND_ML_PROCESS.md").is_file()
    assert "precommitted confirmatory evidence" in readme
