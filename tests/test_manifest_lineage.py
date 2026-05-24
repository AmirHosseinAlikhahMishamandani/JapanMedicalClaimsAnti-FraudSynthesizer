import hashlib
import json

import pytest

from japan_claims_anti_fraud.config import FraudConfig, GenerationConfig
from japan_claims_anti_fraud.reporting.experiment_manifest import validate_manifest


EXPECTED_TABLES = {
    "patients",
    "providers",
    "provider_specialties",
    "episodes",
    "claims",
    "claim_diagnoses",
    "claim_procedures",
    "claim_drugs",
    "claim_dpc",
    "fraud_labels",
}


def test_manifest_created_after_pipeline(synthetic_dir):
    for name in [
        "manifest.json",
        "data_dictionary.json",
        "generation_config.yaml",
        "fraud_config.yaml",
        "validation_report.json",
        "file_hashes.json",
    ]:
        assert (synthetic_dir / name).exists()


def test_manifest_contains_all_tables(synthetic_dir):
    manifest = json.loads((synthetic_dir / "manifest.json").read_text(encoding="utf-8"))
    validate_manifest(manifest)
    assert EXPECTED_TABLES.issubset(manifest["table_rows"])


def test_manifest_file_hashes_match_actual_outputs(synthetic_dir):
    hashes = json.loads((synthetic_dir / "file_hashes.json").read_text(encoding="utf-8"))
    assert hashes
    for relative_path, expected_hash in hashes.items():
        path = synthetic_dir / relative_path
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == expected_hash


def test_manifest_records_seed_and_config(synthetic_dir):
    manifest = json.loads((synthetic_dir / "manifest.json").read_text(encoding="utf-8"))
    generation_config = GenerationConfig.from_yaml(synthetic_dir / "generation_config.yaml")
    fraud_config = FraudConfig.from_yaml(synthetic_dir / "fraud_config.yaml")

    assert manifest["seed"] == 42
    assert manifest["n_patients"] == generation_config.n_patients == 50
    assert manifest["n_episodes"] == generation_config.n_episodes == 100
    assert fraud_config.enabled is True


def test_manifest_rejects_missing_required_field():
    with pytest.raises(ValueError):
        validate_manifest({"run_id": "incomplete"})
