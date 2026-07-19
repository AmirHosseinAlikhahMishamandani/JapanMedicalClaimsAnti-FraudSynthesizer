from __future__ import annotations

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import pytest


def _module():
    path = Path(__file__).parents[1] / "scripts" / "generate_v12_manuscript_assets.py"
    spec = spec_from_file_location("generate_v12_manuscript_assets_for_test", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _filesystem_snapshot(root: Path) -> dict[str, tuple[bytes, int, int]]:
    return {
        path.relative_to(root).as_posix(): (
            path.read_bytes(),
            path.stat().st_mtime_ns,
            path.stat().st_mode,
        )
        for path in root.rglob("*")
        if path.is_file()
    }


def _existing_bundle_fixture(module: Any, root: Path) -> dict[str, object]:
    figure = root / "manuscript" / "figures" / "figure.csv"
    table = root / "manuscript" / "tables" / "table.tex"
    read_only = root / "evidence" / "report.json"
    manifest = root / "output" / "manuscript_assets" / "manuscript_asset_manifest.json"
    data = {
        figure: b"metric,value\npr_auc,0.25\n",
        table: b"\\begin{table}deterministic\\end{table}\n",
        read_only: b'{"status":"PASS"}\n',
        manifest: b'{"schema_version":"manuscript-assets-v1"}\n',
    }
    for path, payload in data.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return {
        "generated": [
            module.Payload(
                "figure_source_csv",
                figure,
                "manuscript/figures/figure.csv",
                data[figure],
            ),
            module.Payload(
                "table_tex", table, "manuscript/tables/table.tex", data[table]
            ),
        ],
        "read_only": [
            module.Payload(
                "test_evidence", read_only, "evidence/report.json", data[read_only]
            )
        ],
        "manifest": manifest,
        "manifest_data": data[manifest],
        "roots": [figure.parent, table.parent],
        "paths": {
            "generated": figure,
            "read_only": read_only,
            "manifest": manifest,
        },
    }


def _verify_fixture(module: Any, root: Path, fixture: dict[str, object]) -> None:
    module._verify_existing_bundle(
        project_root=root,
        generated_payloads=fixture["generated"],
        read_only_payloads=fixture["read_only"],
        manifest_path=fixture["manifest"],
        manifest_data=fixture["manifest_data"],
        generated_roots=fixture["roots"],
    )


def test_static_figure_bytes_are_deterministic_and_metadata_free() -> None:
    module = _module()
    frame = pd.DataFrame(
        {
            "model": ["A", "B"],
            "selection_mean": [10.0, 8.0],
            "selection_std": [1.0, 0.5],
        }
    )

    first = module._render_figure_bytes(module._render_model_comparison(frame.copy()))
    second = module._render_figure_bytes(module._render_model_comparison(frame.copy()))

    assert first == second
    assert first[0].startswith(b"\x89PNG\r\n\x1a\n")
    assert first[1].startswith(b"%PDF-")
    forbidden = {b"tEXt", b"zTXt", b"iTXt", b"tIME", b"eXIf"}
    assert forbidden.isdisjoint({kind for kind, _ in module._png_chunks(first[0])})


def test_scenario_validation_accepts_only_bound_marginal_fingerprint(
    tmp_path: Path,
) -> None:
    module = _module()
    base_fingerprint = "a" * 64
    source_binding = {
        "scenario_id": module.PRIMARY_SCENARIO_ID,
        "scenario_completion_sha256": "b" * 64,
        "generate_checkpoint_sha256": "c" * 64,
        "generate_tree_sha256": "d" * 64,
        "clean_source_table_sha256": {"claims.csv": "e" * 64},
    }
    bound_fingerprint = sha256(
        json.dumps(
            {
                "execution_fingerprint": base_fingerprint,
                "source_binding": source_binding,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    def write_scenario(scenario_id: str, fingerprint: str) -> Path:
        scenario = tmp_path / scenario_id
        for name in ["generate", "model", "checkpoints"]:
            (scenario / name).mkdir(parents=True, exist_ok=True)
        (scenario / "generate" / "manifest.json").write_text(
            json.dumps({"run_id": f"run-{scenario_id}"}), encoding="utf-8"
        )
        (scenario / "model" / "experiment_manifest.json").write_text(
            json.dumps({"experiment_id": f"experiment-{scenario_id}"}),
            encoding="utf-8",
        )
        if scenario_id == module.MARGINAL_COMPARATOR_SCENARIO_ID:
            (scenario / "generate" / "comparator_source_binding.json").write_text(
                json.dumps(source_binding), encoding="utf-8"
            )
            (scenario / "generate" / "marginal_generator_manifest.json").write_text(
                json.dumps({"primary_source_binding": source_binding}),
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
                    "stage_order": list(module.STAGE_ORDER),
                    "stage_input_fingerprints": {
                        stage: fingerprint for stage in module.STAGE_ORDER
                    },
                }
            ),
            encoding="utf-8",
        )
        checkpoint_hashes = {}
        for stage in module.STAGE_ORDER:
            checkpoint = scenario / "checkpoints" / f"{stage}.json"
            checkpoint.write_text(
                json.dumps(
                    {
                        "status": "COMPLETE",
                        "input_fingerprint": fingerprint,
                        "output_hashes": {},
                    }
                ),
                encoding="utf-8",
            )
            checkpoint_hashes[stage] = sha256(checkpoint.read_bytes()).hexdigest()
        (scenario / "scenario_completion.json").write_text(
            json.dumps(
                {
                    "scenario_id": scenario_id,
                    "status": "COMPLETE",
                    "stages": list(module.STAGE_ORDER),
                    "stage_count": len(module.STAGE_ORDER),
                    "stage_checkpoint_sha256": checkpoint_hashes,
                }
            ),
            encoding="utf-8",
        )
        return scenario

    write_scenario("primary_seed_202604", base_fingerprint)
    comparator = write_scenario(
        module.MARGINAL_COMPARATOR_SCENARIO_ID,
        bound_fingerprint,
    )

    assert module._validate_scenario(
        tmp_path,
        "primary_seed_202604",
        base_fingerprint,
    )["generation_run_id"] == "run-primary_seed_202604"
    assert module._validate_scenario(
        tmp_path,
        module.MARGINAL_COMPARATOR_SCENARIO_ID,
        base_fingerprint,
    )["generation_run_id"] == "run-marginal_comparator_seed_202604"

    manifest_path = comparator / "scenario_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["stage_input_fingerprints"] = {
        stage: base_fingerprint for stage in module.STAGE_ORDER
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="stage fingerprints mismatch"):
        module._validate_scenario(
            tmp_path,
            module.MARGINAL_COMPARATOR_SCENARIO_ID,
            base_fingerprint,
        )


def test_marked_source_provenance_binds_all_three_sources(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module()
    submitted = tmp_path / "submitted.tex"
    revised = tmp_path / "revised.tex"
    marked = tmp_path / "marked.tex"
    submitted.write_text("old\n", encoding="utf-8")
    revised.write_text("new\n", encoding="utf-8")
    marked.write_text(r"\DIFadd{new}" + "\n", encoding="utf-8")
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: module.subprocess.CompletedProcess(
            args[0], 0, marked.read_bytes(), b""
        ),
    )

    result = module._marked_source_provenance(
        tmp_path,
        {"submitted": submitted, "revised": revised, "marked": marked},
        allow_incomplete=False,
    )

    assert result["generator"] == "latexdiff"
    assert result["submitted_source_project_relative"] == "submitted.tex"
    assert (
        result["submitted_source_sha256"] == sha256(submitted.read_bytes()).hexdigest()
    )
    assert result["revised_source_sha256"] == sha256(revised.read_bytes()).hexdigest()
    assert result["marked_source_sha256"] == sha256(marked.read_bytes()).hexdigest()
    assert result["generation_argv"][0:2] == ["latexdiff", "--no-label"]
    assert "submitted.tex" in result["generation_argv"]
    assert "revised.tex" in result["generation_argv"]
    assert "marked.tex" in result["generation_argv"]


def test_generated_table_escapes_percent_in_fixed_text() -> None:
    module = _module()
    rendered = module._table_environment(
        caption="Amount at 1% review budget.",
        label="tab:test",
        headers=["Amount @1%"],
        rows=[["1.0"]],
        alignment="r",
        notes="Fixed 1% denominator.",
    )

    assert "1\\%" in rendered
    assert "Amount @1%" not in rendered


def test_bundle_publication_rolls_back_and_never_rewrites_inputs(
    tmp_path: Path, monkeypatch
) -> None:
    module = _module()
    read_only = tmp_path / "evidence.json"
    generated = tmp_path / "manuscript" / "figure.csv"
    manifest = tmp_path / "outputs" / "manuscript_asset_manifest.json"
    read_only.write_bytes(b"immutable evidence\n")
    generated.parent.mkdir(parents=True)
    generated.write_bytes(b"old figure\n")
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(b"old manifest\n")
    generated_payload = module.Payload(
        "figure_source_csv", generated, "manuscript/figure.csv", b"new figure\n"
    )
    read_only_payload = module.Payload(
        "test_evidence", read_only, "evidence.json", read_only.read_bytes()
    )
    original_replace = Path.replace

    def fail_manifest_commit(source: Path, target: Path) -> Path:
        if source.name == "new-manifest.json" and Path(target) == manifest:
            raise OSError("injected manifest commit failure")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_manifest_commit)
    with pytest.raises(OSError, match="injected manifest commit failure"):
        module._publish_bundle(
            project_root=tmp_path,
            generated_payloads=[generated_payload],
            read_only_payloads=[read_only_payload],
            manifest_path=manifest,
            manifest_data=b"new manifest\n",
            overwrite=True,
        )

    assert generated.read_bytes() == b"old figure\n"
    assert manifest.read_bytes() == b"old manifest\n"
    assert read_only.read_bytes() == b"immutable evidence\n"
    assert not list(tmp_path.glob(".manuscript-assets.inprogress-*"))


def test_run_dependency_snapshot_rejects_same_size_replacement(tmp_path: Path) -> None:
    module = _module()
    output_root = tmp_path / "run"
    dependency = output_root / "primary" / "report" / "metrics.csv"
    dependency.parent.mkdir(parents=True)
    dependency.write_bytes(b"metric,value\npr_auc,0.25\n")
    relative = "primary/report/metrics.csv"
    snapshot = module._snapshot_run_dependencies(output_root, (relative,))

    replacement = dependency.with_suffix(".replacement")
    replacement.write_bytes(b"metric,value\npr_auc,0.75\n")
    replacement.replace(dependency)

    with pytest.raises(ValueError, match="Run-source dependencies changed"):
        module._require_run_dependencies_unchanged(
            output_root,
            snapshot,
            "after test replacement",
        )


def test_startup_script_snapshot_rejects_later_generator_bytes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    project_root = tmp_path / "project"
    script = project_root / module.SCRIPT_PROJECT_RELATIVE
    script.parent.mkdir(parents=True)
    startup_bytes = b"print('startup generator')\n"
    script.write_bytes(startup_bytes)
    monkeypatch.setattr(module, "_SCRIPT_STARTUP_PATH", script.resolve())
    monkeypatch.setattr(module, "_SCRIPT_STARTUP_BYTES", startup_bytes)

    replacement = script.with_suffix(".replacement")
    replacement.write_bytes(b"print('changed generator')\n")
    replacement.replace(script)

    with pytest.raises(
        ValueError,
        match="generator bytes differ from the executing-process startup bytes",
    ):
        module._snapshot_startup_script(project_root, script)


def test_run_dependency_change_before_manifest_rolls_back_publication(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    run_root = tmp_path / "run"
    dependency = run_root / "primary" / "report" / "metrics.csv"
    dependency.parent.mkdir(parents=True)
    dependency.write_bytes(b"metric,value\npr_auc,0.25\n")
    snapshot = module._snapshot_run_dependencies(
        run_root,
        ("primary/report/metrics.csv",),
    )
    generated = tmp_path / "manuscript" / "figure.csv"
    manifest = tmp_path / "output" / "manuscript_asset_manifest.json"
    evidence = tmp_path / "evidence.json"
    generated.parent.mkdir(parents=True)
    manifest.parent.mkdir(parents=True)
    generated.write_bytes(b"old figure\n")
    manifest.write_bytes(b"old manifest\n")
    evidence.write_bytes(b"immutable evidence\n")
    original_replace = Path.replace

    def replace_and_mutate_dependency(source: Path, target: Path) -> Path:
        result = original_replace(source, target)
        if Path(target) == generated:
            dependency.write_bytes(b"metric,value\npr_auc,0.75\n")
        return result

    monkeypatch.setattr(Path, "replace", replace_and_mutate_dependency)
    with pytest.raises(
        ValueError,
        match="Run-source dependencies changed before manuscript asset manifest publication",
    ):
        module._publish_bundle(
            project_root=tmp_path,
            generated_payloads=[
                module.Payload(
                    "figure_source_csv",
                    generated,
                    "manuscript/figure.csv",
                    b"new figure\n",
                )
            ],
            read_only_payloads=[
                module.Payload(
                    "test_evidence",
                    evidence,
                    "evidence.json",
                    evidence.read_bytes(),
                )
            ],
            manifest_path=manifest,
            manifest_data=b"new manifest\n",
            overwrite=True,
            dependency_guards=((run_root, snapshot),),
        )

    assert generated.read_bytes() == b"old figure\n"
    assert manifest.read_bytes() == b"old manifest\n"
    assert evidence.read_bytes() == b"immutable evidence\n"
    assert not list(tmp_path.glob(".manuscript-assets.inprogress-*"))


def test_verify_existing_bundle_is_byte_exact_and_read_only(tmp_path: Path) -> None:
    module = _module()
    fixture = _existing_bundle_fixture(module, tmp_path)
    before = _filesystem_snapshot(tmp_path)

    _verify_fixture(module, tmp_path, fixture)

    assert _filesystem_snapshot(tmp_path) == before


def test_verify_existing_rejects_run_dependency_change_during_walk(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _module()
    fixture = _existing_bundle_fixture(module, tmp_path)
    run_root = tmp_path / "run"
    dependency = run_root / "primary" / "report" / "metrics.csv"
    dependency.parent.mkdir(parents=True)
    dependency.write_bytes(b"metric,value\npr_auc,0.25\n")
    snapshot = module._snapshot_run_dependencies(
        run_root,
        ("primary/report/metrics.csv",),
    )
    original_require = module._require_exact_file_bytes
    mutated = False

    def require_then_mutate(path: Path, expected: bytes, context: str) -> None:
        nonlocal mutated
        original_require(path, expected, context)
        if not mutated:
            mutated = True
            dependency.write_bytes(b"metric,value\npr_auc,0.75\n")

    monkeypatch.setattr(module, "_require_exact_file_bytes", require_then_mutate)
    with pytest.raises(
        ValueError,
        match="Run-source dependencies changed during existing-bundle verification",
    ):
        module._verify_existing_bundle(
            project_root=tmp_path,
            generated_payloads=fixture["generated"],
            read_only_payloads=fixture["read_only"],
            manifest_path=fixture["manifest"],
            manifest_data=fixture["manifest_data"],
            generated_roots=fixture["roots"],
            dependency_guards=((run_root, snapshot),),
        )

    assert fixture["paths"]["generated"].read_bytes() == fixture["generated"][0].data
    assert fixture["paths"]["manifest"].read_bytes() == fixture["manifest_data"]


@pytest.mark.parametrize("target_kind", ["generated", "read_only", "manifest"])
def test_verify_existing_bundle_rejects_any_byte_difference_without_writing(
    tmp_path: Path,
    target_kind: str,
) -> None:
    module = _module()
    fixture = _existing_bundle_fixture(module, tmp_path)
    target = fixture["paths"][target_kind]
    target.write_bytes(target.read_bytes() + b"tampered\n")
    before = _filesystem_snapshot(tmp_path)

    with pytest.raises(ValueError, match="differs byte-for-byte"):
        _verify_fixture(module, tmp_path, fixture)

    assert _filesystem_snapshot(tmp_path) == before


def test_verify_existing_bundle_rejects_missing_and_extra_files_without_writing(
    tmp_path: Path,
) -> None:
    module = _module()
    missing_fixture = _existing_bundle_fixture(module, tmp_path)
    missing = missing_fixture["paths"]["generated"]
    missing.unlink()
    before_missing = _filesystem_snapshot(tmp_path)

    with pytest.raises(ValueError, match="Missing or non-regular"):
        _verify_fixture(module, tmp_path, missing_fixture)

    assert _filesystem_snapshot(tmp_path) == before_missing

    missing.write_bytes(missing_fixture["generated"][0].data)
    extra = tmp_path / "manuscript" / "tables" / "unregistered.tmp"
    extra.write_bytes(b"must be rejected\n")
    before_extra = _filesystem_snapshot(tmp_path)

    with pytest.raises(ValueError, match="Unexpected files exist"):
        _verify_fixture(module, tmp_path, missing_fixture)

    assert _filesystem_snapshot(tmp_path) == before_extra


def test_verify_existing_cli_mode_is_mutually_exclusive_with_overwrite() -> None:
    module = _module()

    args = module._parser().parse_args(["--output-root", "out", "--verify-existing"])
    assert args.verify_existing is True
    assert args.overwrite is False
    with pytest.raises(SystemExit):
        module._parser().parse_args(
            ["--output-root", "out", "--verify-existing", "--overwrite"]
        )


def test_canonical_reports_auto_register_transitive_evidence(tmp_path: Path) -> None:
    module = _module()
    log = tmp_path / "evidence" / "tests.log"
    compiled = tmp_path / "evidence" / "manuscript.pdf"
    attestation = tmp_path / "qa" / "attestation.json"
    render = tmp_path / "qa" / "page-0001.png"
    for path, data in [
        (log, b"1 passed\n"),
        (compiled, b"%PDF-placeholder\n"),
        (attestation, b'{"schema_version":"pdf-visual-inspection-attestation-v1"}\n'),
        (render, b"PNG-placeholder\n"),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def reference(path: Path) -> dict[str, object]:
        return {
            "project_relative": path.relative_to(tmp_path).as_posix(),
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }

    log_reference = reference(log)
    compiled_reference = reference(compiled)
    test_report = tmp_path / "evidence" / "report.json"
    test_report.write_bytes(
        module._json_bytes(
            {
                "schema_version": "revision-test-evidence-v1",
                "commands": [
                    {
                        "log_project_relative": log_reference["project_relative"],
                        "log_sha256": log_reference["sha256"],
                        "log_size_bytes": log_reference["size_bytes"],
                        "produced_outputs": [compiled_reference],
                    }
                ],
            }
        )
    )
    attestation_reference = reference(attestation)
    render_reference = reference(render)
    qa_report = tmp_path / "qa" / "report.json"
    qa_report.write_bytes(
        module._json_bytes(
            {
                "schema_version": "pdf-qa-v1",
                "inspection_attestation_project_relative": attestation_reference[
                    "project_relative"
                ],
                "inspection_attestation_sha256": attestation_reference["sha256"],
                "inspection_attestation_size_bytes": attestation_reference[
                    "size_bytes"
                ],
                "pdfs": [
                    {
                        "rendered_pages": [
                            {
                                "render_project_relative": render_reference[
                                    "project_relative"
                                ],
                                "render_sha256": render_reference["sha256"],
                                "render_size_bytes": render_reference["size_bytes"],
                            }
                        ]
                    }
                ],
            }
        )
    )

    expanded = module._expand_supporting_evidence(
        tmp_path,
        {
            "manuscript_source": (),
            "test_evidence": (test_report,),
            "pdf_qa_report": (qa_report,),
        },
    )

    assert set(expanded["test_evidence"]) == {test_report, log, compiled}
    assert set(expanded["pdf_qa_report"]) == {qa_report, attestation, render}


def test_public_builder_projects_away_unexpected_identifier_columns(
    monkeypatch,
) -> None:
    module = _module()
    upstream = pd.DataFrame(
        {
            "feature": ["claim_count"],
            "importance": [0.5],
            "method": ["native_feature_importance"],
            "status": ["AVAILABLE"],
            "claim_id": ["claim-should-never-be-public"],
        }
    )
    monkeypatch.setattr(module, "_path", lambda *_args: Path("unused.csv"))
    monkeypatch.setattr(module, "_read_csv", lambda *_args: upstream.copy())

    result = module._build_feature_importance_source(None)

    assert result.columns.tolist() == ["feature", "importance", "method", "status"]
    assert "claim_id" not in result.columns


@pytest.mark.parametrize(
    "method", ["native_feature_importance", "absolute_model_coefficient"]
)
def test_feature_importance_source_accepts_supported_fitted_model_methods(
    monkeypatch, method: str
) -> None:
    module = _module()
    upstream = pd.DataFrame(
        {
            "feature": ["num__claim_count", "cat__provider_type_clinic"],
            "importance": [0.5, 0.25],
            "method": [method, method],
            "status": ["AVAILABLE", "AVAILABLE"],
        }
    )
    monkeypatch.setattr(module, "_path", lambda *_args: Path("unused.csv"))
    monkeypatch.setattr(module, "_read_csv", lambda *_args: upstream.copy())

    result = module._build_feature_importance_source(None)

    assert set(result["method"]) == {method}
    assert result["feature"].tolist() == [
        "num__claim_count",
        "cat__provider_type_clinic",
    ]


def test_feature_importance_source_rejects_mixed_methods(monkeypatch) -> None:
    module = _module()
    upstream = pd.DataFrame(
        {
            "feature": ["num__claim_count", "cat__provider_type_clinic"],
            "importance": [0.5, 0.25],
            "method": [
                "native_feature_importance",
                "absolute_model_coefficient",
            ],
            "status": ["AVAILABLE", "AVAILABLE"],
        }
    )
    monkeypatch.setattr(module, "_path", lambda *_args: Path("unused.csv"))
    monkeypatch.setattr(module, "_read_csv", lambda *_args: upstream.copy())

    with pytest.raises(
        ValueError,
        match="mixes fitted-model methods",
    ):
        module._build_feature_importance_source(None)


def test_feature_importance_source_rejects_unknown_method(monkeypatch) -> None:
    module = _module()
    upstream = pd.DataFrame(
        {
            "feature": ["num__claim_count"],
            "importance": [0.5],
            "method": ["shap_value"],
            "status": ["AVAILABLE"],
        }
    )
    monkeypatch.setattr(module, "_path", lambda *_args: Path("unused.csv"))
    monkeypatch.setattr(module, "_read_csv", lambda *_args: upstream.copy())

    with pytest.raises(
        ValueError,
        match="unsupported fitted-model method",
    ):
        module._build_feature_importance_source(None)
