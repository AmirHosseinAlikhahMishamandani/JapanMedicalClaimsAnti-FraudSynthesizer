import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_revision_experiments.py"
SPEC = importlib.util.spec_from_file_location("run_revision_experiments_v12", SCRIPT)
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_comparator_source_binding_recomputes_primary_tree(tmp_path):
    scenario = tmp_path / "primary_seed_202604"
    generation = scenario / "generate"
    checkpoints = scenario / "checkpoints"
    generation.mkdir(parents=True)
    checkpoints.mkdir()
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
        (generation / name).write_text("id\n1\n", encoding="utf-8")
    checkpoint_path = checkpoints / "generate.json"
    checkpoint_path.write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "output_hashes": runner._tree_hashes(generation),
            }
        ),
        encoding="utf-8",
    )
    (scenario / "scenario_completion.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "stage_checkpoint_sha256": {"generate": _sha(checkpoint_path)},
            }
        ),
        encoding="utf-8",
    )

    binding = runner._validated_primary_source_binding(tmp_path)
    assert binding["scenario_id"] == "primary_seed_202604"
    assert binding["generate_checkpoint_sha256"] == _sha(checkpoint_path)
    assert set(binding["clean_source_table_sha256"]) == {
        "patients.csv",
        "providers.csv",
        "provider_specialties.csv",
        "episodes.csv",
        "claims.csv",
        "claim_diagnoses.csv",
        "claim_procedures.csv",
        "claim_drugs.csv",
        "claim_dpc.csv",
    }

    (generation / "claims.csv").write_text("id\nchanged\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no longer matches"):
        runner._validated_primary_source_binding(tmp_path)


def test_readiness_copy_preserves_both_validation_scopes_and_binding_files(tmp_path):
    generation = tmp_path / "generation"
    features = tmp_path / "features"
    model = tmp_path / "model"
    destination = tmp_path / "readiness"
    for directory in [generation, features, model]:
        directory.mkdir()
    for scope in ["validation_clean", "validation_injected"]:
        scoped = generation / scope
        scoped.mkdir()
        (scoped / "validation_report_v2.json").write_text("{}", encoding="utf-8")
    for name in [
        "validation_scope_manifest.json",
        "validation_scope_gate.json",
        "upstream_fraud_gate.json",
        "manifest.json",
        "generation_config.yaml",
        "fraud_config.yaml",
        "ml_config.yaml",
        "validation_config.yaml",
    ]:
        (generation / name).write_text("{}" if name.endswith(".json") else "value: 1\n", encoding="utf-8")
    (features / "feature_lineage.csv").write_text("feature\nx\n", encoding="utf-8")
    (model / "experiment_manifest.json").write_text("{}", encoding="utf-8")

    runner._copy_readiness_sources(generation, features, model, destination)

    assert (destination / "validation_clean" / "validation_report_v2.json").is_file()
    assert (destination / "validation_injected" / "validation_report_v2.json").is_file()
    assert (destination / "validation_scope_manifest.json").is_file()
    assert (destination / "upstream_fraud_gate.json").is_file()
    assert (destination / "ml" / "experiment_manifest.json").is_file()


def test_comparator_validation_manifests_are_rewritten_to_published_paths(tmp_path):
    staging = tmp_path / ".generate.inprogress-deadbeef"
    published = tmp_path / "marginal_comparator_seed_202604" / "generate"
    for scope in ["validation_clean", "validation_injected"]:
        directory = staging / scope
        directory.mkdir(parents=True)
        (directory / "dataset_manifest.json").write_text(
            json.dumps(
                {
                    "target_dir": str(staging / ("clean" if scope == "validation_clean" else "fraud_injected")),
                    "files": [{"file": str(staging / "claims.csv"), "sha256": "abc"}],
                }
            ),
            encoding="utf-8",
        )

    clean = runner._canonicalize_validation_engine_manifest(
        staging / "validation_clean" / "dataset_manifest.json",
        canonical_root=published,
        canonical_dataset_dir=published / "clean",
    )
    injected = runner._canonicalize_validation_engine_manifest(
        staging / "validation_injected" / "dataset_manifest.json",
        canonical_root=published,
        canonical_dataset_dir=published / "fraud_injected",
    )

    assert clean["target_dir"] == str(published / "clean")
    assert clean["files"][0]["file"] == "clean/claims.csv"
    assert injected["target_dir"] == str(published / "fraud_injected")
    assert injected["files"][0]["file"] == "fraud_injected/claims.csv"
    assert ".inprogress" not in json.dumps({"clean": clean, "injected": injected})


def test_execution_identity_contains_complete_installed_distribution_freeze():
    identity = runner._revision_execution_identity(runner.ROOT)

    installed = identity["installed_distribution_versions"]
    assert isinstance(installed, dict)
    assert installed
    assert installed == dict(sorted(installed.items()))
    assert installed["numpy"]
    assert installed["pandas"]
