import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_revision_experiments.py"
SPEC = importlib.util.spec_from_file_location("run_revision_experiments_v12", SCRIPT)
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _observation_audit(
    *,
    clean_start: str = "2024-04-01",
    clean_end: str = "2025-03-31",
    final_start: str = "2024-04-01",
    final_end: str = "2025-03-31",
) -> dict[str, object]:
    return {
        "configured_start_date": "2024-04-01",
        "configured_end_date": "2025-03-31",
        "clean_observed_start_date": clean_start,
        "clean_observed_end_date": clean_end,
        "final_claim_date_min": final_start,
        "final_claim_date_max": final_end,
        "out_of_window_counts": {
            key: 0 for key in runner.OBSERVATION_WINDOW_AUDIT_KEYS
        },
        "status": "PASS",
        "boundary_semantics": runner.OBSERVATION_WINDOW_BOUNDARY_SEMANTICS,
    }


def _write_observation_audit(
    generation_dir: Path,
    audit: dict[str, object] | None = None,
) -> Path:
    fraud_dir = generation_dir / "fraud_injected"
    fraud_dir.mkdir(parents=True, exist_ok=True)
    path = fraud_dir / "fraud_prevalence_reconciliation.json"
    path.write_text(
        json.dumps({"observation_window_audit": audit or _observation_audit()}),
        encoding="utf-8",
    )
    return path


def _split_boundaries(
    *,
    final_test_end: str = "2025-03-31",
) -> dict[str, str]:
    return {
        "train_end": "2024-07-31",
        "calibration_start": "2024-08-01",
        "calibration_end": "2024-10-31",
        "final_test_start": "2024-11-01",
        "final_test_end": final_test_end,
    }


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


def test_comparator_uses_bound_primary_generation_window(tmp_path):
    project_root = tmp_path / "project"
    primary_generation = tmp_path / "primary" / "generate"
    (project_root / "configs").mkdir(parents=True)
    primary_generation.mkdir(parents=True)
    project_config = runner.GenerationConfig(
        n_patients=50,
        n_episodes=150,
        start_date="2024-04-01",
        end_date="2025-03-31",
        output_dir=tmp_path / "project-output",
    )
    project_config.to_yaml(project_root / "configs" / "manuscript_generation_v12.yaml")
    source_config = runner.GenerationConfig(
        n_patients=75,
        n_episodes=225,
        start_date="2024-04-01",
        end_date="2025-03-31",
        output_dir=primary_generation,
    )
    source_config.to_yaml(primary_generation / "generation_config.yaml")

    resolved = runner._bound_comparator_generation_config(
        project_root,
        primary_generation,
    )
    assert resolved.n_patients == 75
    assert resolved.n_episodes == 225

    runner.GenerationConfig(
        n_patients=75,
        n_episodes=225,
        start_date="2024-04-01",
        end_date="2025-04-01",
        output_dir=primary_generation,
    ).to_yaml(primary_generation / "generation_config.yaml")
    with pytest.raises(RuntimeError, match="does not match the project v12"):
        runner._bound_comparator_generation_config(
            project_root,
            primary_generation,
        )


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
        (generation / name).write_text(
            "{}" if name.endswith(".json") else "value: 1\n", encoding="utf-8"
        )
    (features / "feature_lineage.csv").write_text("feature\nx\n", encoding="utf-8")
    (model / "experiment_manifest.json").write_text("{}", encoding="utf-8")

    runner._copy_readiness_sources(generation, features, model, destination)

    assert (destination / "validation_clean" / "validation_report_v2.json").is_file()
    assert (destination / "validation_injected" / "validation_report_v2.json").is_file()
    assert (destination / "validation_scope_manifest.json").is_file()
    assert (destination / "upstream_fraud_gate.json").is_file()
    assert (destination / "ml" / "experiment_manifest.json").is_file()


def test_readiness_copy_uses_real_ml_topology_for_observation_contract(tmp_path):
    generation = tmp_path / "generation"
    features = tmp_path / "features"
    model = tmp_path / "model"
    destination = tmp_path / "readiness"
    for directory in [generation, features, model]:
        directory.mkdir()
    runner.GenerationConfig(
        n_patients=10,
        n_episodes=20,
        start_date="2024-04-01",
        end_date="2025-03-31",
        output_dir=tmp_path / "published",
    ).to_yaml(generation / "generation_config.yaml")
    _write_observation_audit(generation)
    pd.DataFrame({"claim_date": ["2024-04-01", "2024-10-01", "2025-03-31"]}).to_csv(
        features / "feature_mart_claim_level.csv", index=False
    )
    pd.DataFrame([{"model": "placeholder", "pr_auc": 0.5}]).to_csv(
        model / "metrics_summary.csv",
        index=False,
    )
    (model / "split_manifest.json").write_text(
        json.dumps({"boundaries": _split_boundaries()}),
        encoding="utf-8",
    )

    runner._copy_readiness_sources(generation, features, model, destination)
    report = runner.build_readiness_report(
        destination,
        mode="manuscript",
        source_evidence_root=generation,
    )
    statuses = {str(row["check"]): str(row["status"]) for row in report["checks"]}
    assert (destination / "ml" / "metrics_summary.csv").is_file()
    assert statuses["ml_final_test_within_observation_window:ml"] == "PASS"


def test_comparator_validation_manifests_are_rewritten_to_published_paths(tmp_path):
    staging = tmp_path / ".generate.inprogress-deadbeef"
    published = tmp_path / "marginal_comparator_seed_202604" / "generate"
    for scope in ["validation_clean", "validation_injected"]:
        directory = staging / scope
        directory.mkdir(parents=True)
        (directory / "dataset_manifest.json").write_text(
            json.dumps(
                {
                    "target_dir": str(
                        staging
                        / ("clean" if scope == "validation_clean" else "fraud_injected")
                    ),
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


def test_confirmatory_protocol_is_registered_last_and_excluded_from_primary_pool():
    registered = runner._all_scenarios()
    revision = runner._revision_scenarios()
    confirmatory = registered[-1]

    assert confirmatory.scenario_id == runner.CONFIRMATORY_SCENARIO_ID
    assert confirmatory.seed == 202611
    assert confirmatory.scenario_id not in {
        scenario.scenario_id for scenario in runner.primary_seed_scenarios()
    }
    assert confirmatory.scenario_id not in {
        scenario.scenario_id for scenario in revision
    }
    protocol, bound_hashes = runner._confirmatory_protocol_inputs(
        runner.ROOT,
        confirmatory,
    )
    assert protocol["scenario"]["pooling_policy"] == (
        "excluded_from_primary_multiseed_aggregate"
    )
    assert protocol["endpoints"]["primary"] == ["pr_auc"]
    assert set(bound_hashes) == {
        "configs/manuscript_generation_v12.yaml",
        "configs/manuscript_fraud_v12.yaml",
        "configs/model_categorical_value_policy_v13.yaml",
        "configs/confirmatory_seed_202611_novelty_audit.json",
        "configs/ml_manuscript_v12.yaml",
        "configs/validation_config_v12.yaml",
        "scripts/run_revision_experiments.py",
        "src/japan_claims_anti_fraud/features/categorical_provenance.py",
        "src/japan_claims_anti_fraud/features/feature_mart_builder.py",
        "src/japan_claims_anti_fraud/features/graph_features.py",
        "src/japan_claims_anti_fraud/features/leakage_scanner.py",
        "src/japan_claims_anti_fraud/ml/frozen_protocol.py",
        "src/japan_claims_anti_fraud/ml/metric_contract.py",
    }


def test_model_observation_contract_rejects_feature_or_split_tail(tmp_path):
    generation_dir = tmp_path / "generation"
    generation_dir.mkdir()
    generation_config = generation_dir / "generation_config.yaml"
    runner.GenerationConfig(
        n_patients=10,
        n_episodes=20,
        start_date="2024-04-01",
        end_date="2025-03-31",
        output_dir=tmp_path / "published",
    ).to_yaml(generation_config)
    _write_observation_audit(generation_dir)
    feature_mart = tmp_path / "feature_mart_claim_level.csv"
    pd.DataFrame({"claim_date": ["2024-04-01", "2025-03-31"]}).to_csv(
        feature_mart, index=False
    )
    split_manifest = tmp_path / "split_manifest.json"
    split_manifest.write_text(
        json.dumps({"boundaries": _split_boundaries()}),
        encoding="utf-8",
    )

    result = runner._validate_model_observation_contract(
        feature_mart,
        generation_config,
        split_manifest_path=split_manifest,
    )
    assert result["status"] == "PASS"
    assert result["final_test_end_date"] == "2025-03-31"

    pd.DataFrame({"claim_date": ["2024-04-01", "2025-04-01"]}).to_csv(
        feature_mart, index=False
    )
    with pytest.raises(RuntimeError, match="feature mart exceeds"):
        runner._validate_model_observation_contract(
            feature_mart,
            generation_config,
        )

    pd.DataFrame({"claim_date": ["2024-04-01", "2025-03-31"]}).to_csv(
        feature_mart, index=False
    )
    split_manifest.write_text(
        json.dumps({"boundaries": _split_boundaries(final_test_end="2025-04-01")}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="frozen split boundaries"):
        runner._validate_model_observation_contract(
            feature_mart,
            generation_config,
            split_manifest_path=split_manifest,
        )

    split_manifest.write_text(
        json.dumps({"boundaries": _split_boundaries(final_test_end="2025-03-30")}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="frozen split boundaries"):
        runner._validate_model_observation_contract(
            feature_mart,
            generation_config,
            split_manifest_path=split_manifest,
        )


def test_model_observation_contract_rejects_in_window_mart_truncation(tmp_path):
    generation_dir = tmp_path / "generation"
    generation_dir.mkdir()
    generation_config = generation_dir / "generation_config.yaml"
    runner.GenerationConfig(
        n_patients=10,
        n_episodes=20,
        start_date="2024-04-01",
        end_date="2025-03-31",
        output_dir=tmp_path / "published",
    ).to_yaml(generation_config)
    _write_observation_audit(generation_dir)
    feature_mart = tmp_path / "feature_mart_claim_level.csv"

    pd.DataFrame({"claim_date": ["2024-04-01", "2025-03-30"]}).to_csv(
        feature_mart, index=False
    )
    with pytest.raises(
        RuntimeError, match="must support the configured generation end"
    ):
        runner._validate_model_observation_contract(
            feature_mart,
            generation_config,
        )

    pd.DataFrame({"claim_date": ["2024-04-02", "2025-03-31"]}).to_csv(
        feature_mart, index=False
    )
    with pytest.raises(RuntimeError, match="bounds do not reconcile"):
        runner._validate_model_observation_contract(
            feature_mart,
            generation_config,
        )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("status", "must have PASS status"),
        ("count_schema", "exact ten zero"),
        ("final_min", "bounds do not reconcile"),
        ("boundary_semantics", "unexpected boundary semantics"),
    ],
)
def test_model_observation_contract_rejects_invalid_source_audit(
    tmp_path,
    tamper,
    message,
):
    generation_dir = tmp_path / "generation"
    generation_dir.mkdir()
    generation_config = generation_dir / "generation_config.yaml"
    runner.GenerationConfig(
        n_patients=10,
        n_episodes=20,
        start_date="2024-04-01",
        end_date="2025-03-31",
        output_dir=tmp_path / "published",
    ).to_yaml(generation_config)
    audit = _observation_audit()
    if tamper == "status":
        audit["status"] = "FAIL"
    elif tamper == "count_schema":
        audit["out_of_window_counts"].pop("claims.claim_date")
    elif tamper == "final_min":
        audit["final_claim_date_min"] = "2024-04-02"
    else:
        audit["boundary_semantics"] = "inclusive"
    _write_observation_audit(generation_dir, audit)
    feature_mart = tmp_path / "feature_mart_claim_level.csv"
    pd.DataFrame({"claim_date": ["2024-04-01", "2025-03-31"]}).to_csv(
        feature_mart, index=False
    )

    with pytest.raises(RuntimeError, match=message):
        runner._validate_model_observation_contract(
            feature_mart,
            generation_config,
        )


@pytest.mark.parametrize(
    "payload",
    [
        "{",
        json.dumps([]),
        json.dumps({"boundaries": []}),
        json.dumps({"boundaries": {"final_test_end": "2025-03-31"}}),
        json.dumps(
            {
                "boundaries": {
                    **_split_boundaries(),
                    "calibration_start": "2024-11-02",
                }
            }
        ),
    ],
)
def test_model_observation_contract_normalizes_malformed_split_failures(
    tmp_path,
    payload,
):
    generation_dir = tmp_path / "generation"
    generation_dir.mkdir()
    generation_config = generation_dir / "generation_config.yaml"
    runner.GenerationConfig(
        n_patients=10,
        n_episodes=20,
        start_date="2024-04-01",
        end_date="2025-03-31",
        output_dir=tmp_path / "published",
    ).to_yaml(generation_config)
    _write_observation_audit(generation_dir)
    feature_mart = tmp_path / "feature_mart_claim_level.csv"
    pd.DataFrame({"claim_date": ["2024-04-01", "2025-03-31"]}).to_csv(
        feature_mart, index=False
    )
    split_manifest = tmp_path / "split_manifest.json"
    split_manifest.write_text(payload, encoding="utf-8")

    with pytest.raises(RuntimeError):
        runner._validate_model_observation_contract(
            feature_mart,
            generation_config,
            split_manifest_path=split_manifest,
        )
