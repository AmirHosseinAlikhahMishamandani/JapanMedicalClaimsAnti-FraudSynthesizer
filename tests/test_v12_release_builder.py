import json
import hashlib
import zipfile

import pytest

from japan_claims_anti_fraud.release_builder import (
    MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA,
    REQUIRED_COMPARATOR_SCENARIO_IDS,
    REQUIRED_MANUSCRIPT_ARTIFACT_KINDS,
    REQUIRED_SCENARIO_ARTIFACT_PATHS,
    REQUIRED_SENSITIVITY_SCENARIO_IDS,
    REQUIRED_V12_SCENARIO_IDS,
    SCENARIO_COVERAGE_ARTIFACT_KINDS,
    ReleaseItem,
    build_manuscript_revision_release,
    build_revision_release,
    validate_release_archive,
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
    manuscript.write_bytes(b"%PDF-1.4\n%%EOF\n")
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
    persisted = json.loads((release_dir / "release_manifest.json").read_text(encoding="utf-8"))
    receipt = json.loads((tmp_path / "release.zip.receipt.json").read_text(encoding="utf-8"))
    assert "release_zip_sha256" not in persisted
    assert receipt["release_zip_sha256"] == validation["sha256"] == manifest["release_zip_sha256"]
    with zipfile.ZipFile(release_zip) as archive:
        assert archive.read("release_manifest.json") == (release_dir / "release_manifest.json").read_bytes()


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
    with zipfile.ZipFile(release_zip) as original, zipfile.ZipFile(
        tampered_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as tampered:
        for name in original.namelist():
            payload = b"tampered" if name == "evidence/source.txt" else original.read(name)
            tampered.writestr(name, payload)
    with pytest.raises(ValueError, match="embedded checksum/size"):
        validate_release_archive(tampered_zip)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hashes(path):
    return {
        item.relative_to(path).as_posix(): _sha(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def test_manuscript_release_contract_requires_all_scenarios_and_registry_bindings(tmp_path):
    output_root = tmp_path / "revision_outputs"
    output_root.mkdir()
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
                (generate / name).write_text("id\n1\n", encoding="utf-8")
        if scenario_id == "marginal_comparator_seed_202604":
            primary = output_root / "primary_seed_202604"
            primary_generation = primary / "generate"
            primary_tree = _tree_hashes(primary_generation)
            binding = {
                "scenario_id": "primary_seed_202604",
                "scenario_completion_sha256": _sha(primary / "scenario_completion.json"),
                "generate_checkpoint_sha256": _sha(primary / "checkpoints" / "generate.json"),
                "generate_tree_sha256": hashlib.sha256(
                    json.dumps(primary_tree, sort_keys=True, separators=(",", ":")).encode("utf-8")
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
                json.dumps({"primary_source_binding": binding}), encoding="utf-8"
            )
        access = {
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
                    "final_test_access_sha256": _sha(access_path),
                    "durable_final_test_ledger_file": str(ledger_path.resolve()),
                    "durable_final_test_ledger_sha256": _sha(ledger_path),
                }
            ),
            encoding="utf-8",
        )
        (scenario / "scenario_manifest.json").write_text(
            json.dumps({"scenario": {"scenario_id": scenario_id}}), encoding="utf-8"
        )
        (generate / "file_hashes_data.json").write_text("{}", encoding="utf-8")
        (generate / "clean_row_inventory.json").write_text("{}", encoding="utf-8")
        (generate / "injected_row_inventory.json").write_text("{}", encoding="utf-8")
        (generate / "performance_report.json").write_text("{}", encoding="utf-8")
        (generate / "provider_linkage_diagnostics.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (generate / "provider_linkage_manifest.json").write_text("{}", encoding="utf-8")
        fraud_dir = generate / "fraud_injected"
        fraud_dir.mkdir()
        (fraud_dir / "fraud_prevalence_reconciliation.json").write_text("{}", encoding="utf-8")
        (fraud_dir / "fraud_mechanism_reconciliation.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (fraud_dir / "fraud_subtype_reconciliation.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        for scope in ["validation_clean", "validation_injected"]:
            validation = generate / scope
            validation.mkdir()
            (validation / "dataset_manifest.json").write_text("{}", encoding="utf-8")
            (validation / "validation_report_v2.json").write_text("{}", encoding="utf-8")
            (validation / "validation_report_v2.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
            (validation / "reference_fidelity_report.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
            (validation / "privacy_report.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (features / "feature_lineage.csv").write_text("feature,source\nx,test\n", encoding="utf-8")
        (model / "split_manifest.json").write_text("{}", encoding="utf-8")
        (model / "frozen_policy.json").write_text("{}", encoding="utf-8")
        (model / "resolved_ml_config.json").write_text("{}", encoding="utf-8")
        (model / "nested_cv_summary.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (model / "fold_metrics.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (model / "inner_cv_trials.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (model / "metrics_summary.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (model / "top_k_metrics.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (model / "final_test_partition_evidence.json").write_text("{}", encoding="utf-8")
        (model / "per_mechanism_metrics.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (model / "challenge_shifted_distribution.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (model / "final_selected_vs_simple_comparator.csv").write_text("metric,value\nx,0\n", encoding="utf-8")
        (report / "figure.png").write_bytes(b"png")
        (readiness / "dataset_card.json").write_text("{}", encoding="utf-8")
        (readiness / "dataset_card.md").write_text("# Dataset card\n", encoding="utf-8")
        checkpoint_hashes = {}
        for stage in ["generate", "features", "model", "report", "readiness"]:
            checkpoint = checkpoints / f"{stage}.json"
            checkpoint.write_text(
                json.dumps(
                    {
                        "status": "COMPLETE",
                        "output_hashes": _tree_hashes(scenario / stage),
                    }
                ),
                encoding="utf-8",
            )
            checkpoint_hashes[stage] = _sha(checkpoint)
        completion = scenario / "scenario_completion.json"
        completion.write_text(
            json.dumps(
                {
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
    (aggregate / "multi_seed_manifest.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "source_scenario_completion_sha256": {
                    scenario_id: completion_hashes[scenario_id]
                    for scenario_id in REQUIRED_V12_SCENARIO_IDS[:5]
                },
                "artifact_sha256": {"multi_seed_summary.csv": _sha(aggregate_payload)},
            }
        ),
        encoding="utf-8",
    )
    (output_root / "execution_identity.json").write_text(
        json.dumps(
            {
                "fingerprint_sha256": "fingerprint",
                "git_commit": "commit",
                "git_tree": "tree",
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
    (tmp_path / "README.md").write_text("# Release\n", encoding="utf-8")
    revision_work = tmp_path / "revision_work"
    revision_work.mkdir()
    (revision_work / "known_limitations.md").write_text("# Known limitations\n", encoding="utf-8")
    for name in ["pyproject.toml", "requirements.txt", "requirements-dev.txt"]:
        (tmp_path / name).write_text("verified dependency specification\n", encoding="utf-8")
    manuscript_artifacts = output_root / "manuscript_artifacts"
    manuscript_artifacts.mkdir()
    derived_sources = {
        "sensitivity_result": manuscript_artifacts / "sensitivity_results.csv",
        "comparator_result": manuscript_artifacts / "comparator_results.csv",
        "figure_source_data": manuscript_artifacts / "figure_source_data.json",
        "generated_table": manuscript_artifacts / "generated_table.tex",
    }
    derived_sources["sensitivity_result"].write_text(
        "scenario_id,pr_auc\nprimary_seed_202604,0.5\n", encoding="utf-8"
    )
    derived_sources["comparator_result"].write_text(
        "scenario_id,pr_auc\nmarginal_comparator_seed_202604,0.4\n", encoding="utf-8"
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

    sensitivity_dependencies = [
        f"{scenario_id}/model/metrics_summary.csv"
        for scenario_id in REQUIRED_SENSITIVITY_SCENARIO_IDS
    ]
    comparator_dependencies = [
        f"{scenario_id}/model/metrics_summary.csv"
        for scenario_id in REQUIRED_COMPARATOR_SCENARIO_IDS
    ]
    aggregate_dependency = ["aggregate_primary/multi_seed_summary.csv"]
    coverage_by_kind = {
        "sensitivity_result": list(REQUIRED_SENSITIVITY_SCENARIO_IDS),
        "comparator_result": list(REQUIRED_COMPARATOR_SCENARIO_IDS),
        "figure_source_data": list(REQUIRED_V12_SCENARIO_IDS[:5]),
        "generated_table": list(REQUIRED_V12_SCENARIO_IDS[:5]),
    }
    dependencies_by_kind = {
        "sensitivity_result": sensitivity_dependencies,
        "comparator_result": comparator_dependencies,
        "figure_source_data": aggregate_dependency,
        "generated_table": aggregate_dependency,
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
        "execution_fingerprint_sha256": "fingerprint",
        "code_commit": "commit",
        "required_scenario_ids": list(REQUIRED_V12_SCENARIO_IDS),
        "run_ids": run_ids,
        "derived_artifacts": derived_records,
    }
    provenance_source.write_text(json.dumps(provenance_payload), encoding="utf-8")
    for kind in sorted(REQUIRED_MANUSCRIPT_ARTIFACT_KINDS):
        suffix = preferred_suffix.get(kind, ".json")
        if kind in SCENARIO_COVERAGE_ARTIFACT_KINDS:
            for scenario_id in REQUIRED_V12_SCENARIO_IDS:
                scenario_root = output_root / scenario_id
                for relative in sorted(REQUIRED_SCENARIO_ARTIFACT_PATHS[kind]):
                    source = scenario_root / relative
                    artifacts.append(
                        {
                            "source": str(source),
                            "archive_path": f"scenarios/{scenario_id}/{relative}",
                            "artifact_kind": kind,
                            "scenario_id": scenario_id,
                            "sha256": _sha(source),
                            "size_bytes": source.stat().st_size,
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
                source.write_text("version: v12\n", encoding="utf-8")
                artifacts.append(
                    {
                        "source": str(source),
                        "archive_path": f"configs/{name}",
                        "artifact_kind": kind,
                        "sha256": _sha(source),
                        "size_bytes": source.stat().st_size,
                    }
                )
            continue
        if kind == "dependency_versions":
            for name in ["pyproject.toml", "requirements.txt", "requirements-dev.txt"]:
                source = tmp_path / name
                artifacts.append(
                    {
                        "source": str(source),
                        "archive_path": f"dependencies/{name}",
                        "artifact_kind": kind,
                        "sha256": _sha(source),
                        "size_bytes": source.stat().st_size,
                    }
                )
            continue
        if kind == "code_commit":
            source = output_root / "execution_identity.json"
        elif kind == "release_readme":
            source = tmp_path / "README.md"
        elif kind == "known_limitations":
            source = revision_work / "known_limitations.md"
        elif kind in derived_sources:
            source = derived_sources[kind]
        elif kind == "artifact_provenance":
            source = provenance_source
        elif kind == "multi_seed_summary":
            for source in [aggregate / "multi_seed_manifest.json", aggregate_payload]:
                artifacts.append(
                    {
                        "source": str(source),
                        "archive_path": f"aggregate/{source.name}",
                        "artifact_kind": kind,
                        "sha256": _sha(source),
                        "size_bytes": source.stat().st_size,
                    }
                )
            continue
        else:
            source = global_sources / f"{kind}{suffix}"
        if suffix == ".pdf" and not source.exists():
            source.write_bytes(b"%PDF-1.4\n%%EOF\n")
        elif not source.exists():
            source.write_text("verified evidence\n", encoding="utf-8")
        artifacts.append(
            {
                "source": str(source),
                "archive_path": f"evidence/{kind}{source.suffix}",
                "artifact_kind": kind,
                "sha256": _sha(source),
                "size_bytes": source.stat().st_size,
            }
        )
    registry = tmp_path / "artifact_registry.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "manuscript-release-registry-v1",
                "revision_id": "revision-v12",
                "required_scenario_ids": list(REQUIRED_V12_SCENARIO_IDS),
                "execution_fingerprint_sha256": "fingerprint",
                "code_commit": "commit",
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

    completion = json.loads((output_root / "orchestration_completion.json").read_text(encoding="utf-8"))
    completion["status"] = "COMPLETE_SELECTED_SCOPE_ONLY"
    (output_root / "orchestration_completion.json").write_text(json.dumps(completion), encoding="utf-8")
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
    derived_sources["sensitivity_result"].write_bytes(original_sensitivity + b"tampered\n")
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
    with pytest.raises(ValueError, match="neither checkpoint-bound nor aggregate-bound"):
        build_manuscript_revision_release(
            tmp_path,
            output_root,
            registry,
            tmp_path / "release-unbound-source",
            tmp_path / "release-unbound-source.zip",
            revision_id="revision-v12",
        )
