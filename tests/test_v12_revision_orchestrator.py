import json
import hashlib
import shutil

import pytest

from japan_claims_anti_fraud.experiments.revision_orchestrator import (
    ResourceGuardError,
    ResumableScenarioOrchestrator,
    ScenarioSpec,
    StageSpec,
    confirmatory_scenario,
)


def _scenario():
    return ScenarioSpec("test_seed_1", 1, 10, 20, 0.03)


def test_confirmatory_scenario_is_exact_and_non_pooled():
    scenario = confirmatory_scenario()

    assert scenario.scenario_id == "confirmatory_seed_202610"
    assert scenario.seed == 202610
    assert scenario.n_patients == 50_000
    assert scenario.n_episodes == 150_000
    assert scenario.requested_mutation_event_rate == 0.03
    assert scenario.generator_mode == "corrected_primary"
    assert scenario.metadata["evidence_role"] == (
        "independent_precommitted_confirmatory"
    )
    assert scenario.metadata["pooling_policy"] == (
        "excluded_from_primary_multiseed_aggregate"
    )


def test_orchestrator_atomically_publishes_and_resumes(tmp_path):
    calls = []

    def first(context):
        calls.append(context.stage_name)
        (context.staging_dir / "artifact.txt").write_text("immutable", encoding="utf-8")
        return {"rows": 1}

    def second(context):
        calls.append(context.stage_name)
        assert context.completed_stage_dirs["generate"].is_dir()
        (context.staging_dir / "result.json").write_text("{}", encoding="utf-8")
        return {"ok": True}

    stages = [
        StageSpec("generate", first, minimum_free_gb=0),
        StageSpec("model", second, minimum_free_gb=0),
    ]
    runner = ResumableScenarioOrchestrator(tmp_path)
    runner.run_scenario(_scenario(), stages)
    completion_path = tmp_path / "test_seed_1" / "scenario_completion.json"
    first_completion_bytes = completion_path.read_bytes()
    first_completion_sha256 = hashlib.sha256(first_completion_bytes).hexdigest()
    runner.run_scenario(_scenario(), stages)

    assert calls == ["generate", "model"]
    assert (tmp_path / "test_seed_1" / "generate" / "artifact.txt").read_text(
        encoding="utf-8"
    ) == "immutable"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    assert completion["status"] == "COMPLETE"
    assert completion_path.read_bytes() == first_completion_bytes
    assert (
        hashlib.sha256(completion_path.read_bytes()).hexdigest()
        == first_completion_sha256
    )
    assert completion["process_lifetime_peak_memory_mb"] >= 0
    assert "after every stage" in completion["peak_memory_measurement_scope"]
    scenario_manifest = json.loads(
        (tmp_path / "test_seed_1" / "scenario_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert scenario_manifest["schema_version"] == "revision-orchestration-v2"
    assert scenario_manifest["deterministic_stage_seeds"] == {}
    assert scenario_manifest["stages_without_random_sampling"] == ["generate", "model"]
    assert scenario_manifest["seed_provenance"]["scenario_seed"] == 1


def test_orchestrator_refuses_to_resume_with_changed_input_fingerprint(tmp_path):
    def stage(context):
        (context.staging_dir / "artifact.txt").write_text("immutable", encoding="utf-8")

    runner = ResumableScenarioOrchestrator(tmp_path)
    runner.run_scenario(
        _scenario(),
        [
            StageSpec(
                "generate", stage, minimum_free_gb=0, input_fingerprint="fingerprint-a"
            )
        ],
    )

    with pytest.raises(ValueError, match="Scenario manifest differs"):
        runner.run_scenario(
            _scenario(),
            [
                StageSpec(
                    "generate",
                    stage,
                    minimum_free_gb=0,
                    input_fingerprint="fingerprint-b",
                )
            ],
        )


def test_orchestrator_records_only_declared_runner_seed_roles(tmp_path):
    def stage(context):
        (context.staging_dir / "artifact.txt").write_text("seeded", encoding="utf-8")

    ResumableScenarioOrchestrator(tmp_path).run_scenario(
        _scenario(),
        [
            StageSpec(
                "generate",
                stage,
                minimum_free_gb=0,
                seed_offsets={"generation": 0, "fraud": 8},
            )
        ],
    )
    manifest = json.loads(
        (tmp_path / "test_seed_1" / "scenario_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    checkpoint = json.loads(
        (tmp_path / "test_seed_1" / "checkpoints" / "generate.json").read_text(
            encoding="utf-8"
        )
    )

    assert manifest["deterministic_stage_seeds"]["generate"] == {
        "fraud": 9,
        "generation": 1,
    }
    assert manifest["stages_without_random_sampling"] == []
    assert checkpoint["deterministic_seeds"] == {"fraud": 9, "generation": 1}
    assert checkpoint["process_lifetime_peak_memory_mb_at_stage_end"] >= 0


def test_orchestrator_preserves_failed_stage_artifacts(tmp_path):
    def fail(context):
        (context.staging_dir / "partial.log").write_text("partial", encoding="utf-8")
        raise RuntimeError("deliberate failure")

    with pytest.raises(RuntimeError, match="deliberate failure"):
        ResumableScenarioOrchestrator(tmp_path).run_scenario(
            _scenario(), [StageSpec("generate", fail, minimum_free_gb=0)]
        )
    failures = list((tmp_path / "test_seed_1" / "failures").glob("generate-*"))
    assert len(failures) == 1
    assert (failures[0] / "partial.log").exists()
    failed = json.loads(
        (tmp_path / "test_seed_1" / "checkpoints" / "generate.failed.json").read_text(
            encoding="utf-8"
        )
    )
    assert failed["error"] == "deliberate failure"


def test_disk_guard_fails_before_stage_execution(tmp_path):
    called = False

    def stage(context):
        nonlocal called
        called = True

    with pytest.raises(ResourceGuardError):
        ResumableScenarioOrchestrator(tmp_path).run_scenario(
            _scenario(), [StageSpec("huge", stage, minimum_free_gb=10**9)]
        )
    assert called is False
    failed = json.loads(
        (tmp_path / "test_seed_1" / "checkpoints" / "huge.failed.json").read_text(
            encoding="utf-8"
        )
    )
    assert failed["status"] == "FAILED_RESOURCE_GUARD"
    assert failed["error_type"] == "ResourceGuardError"


def test_downstream_resume_rejects_changed_prerequisite_tree(tmp_path):
    generation_version = {"value": "v1"}
    model_calls = []

    def generate(context):
        (context.staging_dir / "data.txt").write_text(
            generation_version["value"], encoding="utf-8"
        )

    def model(context):
        model_calls.append(generation_version["value"])
        (context.staging_dir / "model.txt").write_text("frozen-v1", encoding="utf-8")

    stages = [
        StageSpec("generate", generate, minimum_free_gb=0),
        StageSpec("model", model, minimum_free_gb=0),
    ]
    orchestrator = ResumableScenarioOrchestrator(tmp_path)
    orchestrator.run_scenario(_scenario(), stages)

    scenario = tmp_path / "test_seed_1"
    shutil.rmtree(scenario / "generate")
    (scenario / "checkpoints" / "generate.json").unlink()
    generation_version["value"] = "v2"

    with pytest.raises(FileExistsError, match="without a valid checkpoint"):
        orchestrator.run_scenario(_scenario(), stages)
    assert model_calls == ["v1"]
    assert (scenario / "model" / "model.txt").read_text(encoding="utf-8") == "frozen-v1"


def test_resume_rejects_missing_external_final_test_ledger(tmp_path):
    def model(context):
        (context.staging_dir / "model.txt").write_text("frozen", encoding="utf-8")
        ledger = context.scenario_dir / "checkpoints" / "final_test_access.json"
        ledger.write_text('{"access_count": 1}', encoding="utf-8")

    stages = [
        StageSpec(
            "model",
            model,
            minimum_free_gb=0,
            external_artifact_paths=("checkpoints/final_test_access.json",),
        )
    ]
    orchestrator = ResumableScenarioOrchestrator(tmp_path)
    orchestrator.run_scenario(_scenario(), stages)

    scenario = tmp_path / "test_seed_1"
    checkpoint = json.loads(
        (scenario / "checkpoints" / "model.json").read_text(encoding="utf-8")
    )
    assert checkpoint["external_artifact_hashes"] == {
        "checkpoints/final_test_access.json": hashlib.sha256(
            b'{"access_count": 1}'
        ).hexdigest()
    }
    (scenario / "checkpoints" / "final_test_access.json").unlink()

    with pytest.raises(FileExistsError, match="without a valid checkpoint"):
        orchestrator.run_scenario(_scenario(), stages)
