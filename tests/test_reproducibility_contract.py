import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from japan_claims_anti_fraud.config import GenerationConfig, TEST_PROFILES
from japan_claims_anti_fraud.pipeline import run_pipeline_from_generation_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def reproducible_runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("reproducibility")
    first = GenerationConfig.for_profile("tiny", seed=123, output_dir=base / "first")
    second = GenerationConfig.for_profile("tiny", seed=123, output_dir=base / "second")
    third = GenerationConfig.for_profile("tiny", seed=124, output_dir=base / "third")
    for config in [first, second, third]:
        run_pipeline_from_generation_config(config, project_root=PROJECT_ROOT, inject_fraud=False)
    return first, second, third


def test_generation_profiles_match_acceptance_contract():
    assert TEST_PROFILES["tiny"] == {"n_patients": 50, "n_episodes": 100}
    assert TEST_PROFILES["small"] == {"n_patients": 300, "n_episodes": 700}
    assert TEST_PROFILES["medium"] == {"n_patients": 2000, "n_episodes": 5000}


@pytest.mark.requires_reference_data
def test_same_seed_same_output_hashes(reproducible_runs):
    first, second, _ = reproducible_runs
    first_hashes = json.loads((first.output_dir / "file_hashes_data.json").read_text(encoding="utf-8"))
    second_hashes = json.loads((second.output_dir / "file_hashes_data.json").read_text(encoding="utf-8"))
    comparable = sorted(set(first_hashes) & set(second_hashes))
    assert comparable
    assert {name: first_hashes[name] for name in comparable} == {name: second_hashes[name] for name in comparable}


@pytest.mark.requires_reference_data
def test_different_seed_different_outputs(reproducible_runs):
    first, _, second = reproducible_runs
    first_patients = pd.read_csv(first.output_dir / "patients.csv")
    second_patients = pd.read_csv(second.output_dir / "patients.csv")
    assert not first_patients.equals(second_patients)


def test_manifest_hashes_match_actual_files(synthetic_dir):
    for file_name in ["file_hashes_data.json", "file_hashes_artifacts.json"]:
        hashes = json.loads((synthetic_dir / file_name).read_text(encoding="utf-8"))
        assert file_name not in hashes
        assert "manifest.json" not in hashes
        for relative_path, expected_hash in hashes.items():
            assert hashlib.sha256((synthetic_dir / relative_path).read_bytes()).hexdigest() == expected_hash


def test_manifest_contains_reproducibility_metadata(synthetic_dir):
    manifest = json.loads((synthetic_dir / "manifest.json").read_text(encoding="utf-8"))
    for key in ["run_id", "seed", "config_hash", "reference_data_hash", "table_rows", "validation_status", "code_version"]:
        assert key in manifest
    for name in ["generation_config.yaml", "fraud_config.yaml", "ml_config.yaml", "validation_config.yaml"]:
        assert (synthetic_dir / name).exists()
