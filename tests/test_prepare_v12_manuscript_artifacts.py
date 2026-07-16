import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from japan_claims_anti_fraud.release_builder import (
    REQUIRED_MANUSCRIPT_ARTIFACT_KINDS,
    REQUIRED_SCENARIO_ARTIFACT_PATHS,
    REQUIRED_V12_CONFIG_NAMES,
    REQUIRED_V12_SCENARIO_IDS,
    build_manuscript_revision_release,
)


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_v12_manuscript_artifacts.py"
SPEC = importlib.util.spec_from_file_location("prepare_v12_manuscript_artifacts", SCRIPT)
assert SPEC and SPEC.loader
preparer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preparer)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hashes(path: Path) -> dict[str, str]:
    return {
        item.relative_to(path).as_posix(): _sha(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _rate(numerator: int, denominator: int) -> dict[str, object]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator,
    }


def _write_placeholder(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        path.write_text("metric,value\nx,0\n", encoding="utf-8")
    elif path.suffix == ".md":
        path.write_text("# Verified artifact\n", encoding="utf-8")
    else:
        path.write_text("{}", encoding="utf-8")


def _refresh_stage_and_completion(scenario: Path, stage: str) -> None:
    checkpoint = scenario / "checkpoints" / f"{stage}.json"
    _write_json(
        checkpoint,
        {"status": "COMPLETE", "output_hashes": _tree_hashes(scenario / stage)},
    )
    completion_path = scenario / "scenario_completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["stage_checkpoint_sha256"][stage] = _sha(checkpoint)
    _write_json(completion_path, completion)


def _write_scenario(output_root: Path, scenario_id: str, ordinal: int) -> None:
    scenario = output_root / scenario_id
    for name in ["generate", "features", "model", "report", "readiness", "checkpoints"]:
        (scenario / name).mkdir(parents=True, exist_ok=True)
    _write_json(
        scenario / "scenario_manifest.json",
        {
            "schema_version": "revision-orchestration-v2",
            "scenario": {"scenario_id": scenario_id, "seed": 202604 + ordinal},
            "stage_order": ["generate", "features", "model", "report", "readiness"],
        },
    )
    for paths in REQUIRED_SCENARIO_ARTIFACT_PATHS.values():
        for relative in paths:
            path = scenario / relative
            if not path.exists():
                _write_placeholder(path)

    target_rate = 0.03
    if scenario_id == "rate_01_seed_202604":
        target_rate = 0.01
    elif scenario_id == "rate_05_seed_202604":
        target_rate = 0.05
    requested = int(target_rate * 100)
    inserted = 1
    final_claims = 101
    providers = min(requested, 2)
    reconciliation = {
        "target_requested_mutation_event_rate": target_rate,
        "requested_mutation_event_count": requested,
        "requested_mutation_event_denominator": 100,
        "requested_mutation_event_rate": _rate(requested, 100),
        "planned_mutation_event_count": requested,
        "successful_mutation_event_count": requested,
        "successful_mutation_event_rate": _rate(requested, 100),
        "unique_affected_clean_claim_count": requested - inserted,
        "inserted_claim_count": inserted,
        "clean_claim_count": 100,
        "final_claim_count": final_claims,
        "final_unique_labeled_claim_count": requested,
        "final_unique_labeled_claim_prevalence": _rate(requested, final_claims),
        "label_row_count": requested,
        "label_row_rate": _rate(requested, final_claims),
        "inserted_claim_prevalence": _rate(inserted, final_claims),
        "affected_provider_count": providers,
        "final_provider_count": 10,
        "provider_level_prevalence": _rate(providers, 10),
        "mutation_audit_row_count": requested,
    }
    _write_json(
        scenario
        / "generate"
        / "fraud_injected"
        / "fraud_prevalence_reconciliation.json",
        reconciliation,
    )
    _write_json(
        scenario / "generate" / "manifest.json",
        {
            "run_id": f"generation-{ordinal}",
            "table_rows": {"claims": 100},
            "target_table_rows": {"claims": final_claims},
        },
    )
    _write_json(
        scenario / "generate" / "performance_report.json",
        {"total_runtime_seconds": 10 + ordinal},
    )
    pd.DataFrame(
        [
            {
                "pr_auc": 0.50 + ordinal / 100,
                "roc_auc": 0.70 + ordinal / 100,
                "brier_score": 0.10,
                "ece": 0.02,
            }
        ]
    ).to_csv(scenario / "model" / "metrics_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "k": 0.01,
                "precision_at_k": 0.4,
                "recall_at_k": 0.2,
                "fraud_amount_recovered_at_k": 1000 + ordinal,
            },
            {
                "k": 0.05,
                "precision_at_k": 0.3,
                "recall_at_k": 0.5,
                "fraud_amount_recovered_at_k": 2000 + ordinal,
            },
        ]
    ).to_csv(scenario / "model" / "top_k_metrics.csv", index=False)
    access = {
        "access_limit": 1,
        "access_count": 1,
        "status": "FINAL_TEST_EVALUATED_ONCE",
        "evaluation_completed_at": "2026-07-16T00:00:00+00:00",
    }
    _write_json(scenario / "model" / "final_test_access.json", access)
    ledger = scenario / "checkpoints" / "final_test_access.json"
    _write_json(ledger, access)
    _write_json(
        scenario / "model" / "experiment_manifest.json",
        {
            "experiment_id": f"experiment-{ordinal}",
            "protocol_version": "v12_frozen_temporal",
            "final_test_access_sha256": _sha(scenario / "model" / "final_test_access.json"),
            "durable_final_test_ledger_file": str(ledger.resolve()),
            "durable_final_test_ledger_sha256": _sha(ledger),
        },
    )
    (scenario / "report" / "figure.png").write_bytes(b"png")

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
            (scenario / "generate" / name).write_text("id\n1\n", encoding="utf-8")
    if scenario_id == "marginal_comparator_seed_202604":
        primary = output_root / "primary_seed_202604"
        primary_generation = primary / "generate"
        tree = _tree_hashes(primary_generation)
        binding = {
            "scenario_id": "primary_seed_202604",
            "scenario_completion_sha256": _sha(primary / "scenario_completion.json"),
            "generate_checkpoint_sha256": _sha(primary / "checkpoints" / "generate.json"),
            "generate_tree_sha256": hashlib.sha256(
                json.dumps(tree, sort_keys=True, separators=(",", ":")).encode("utf-8")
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
        _write_json(scenario / "generate" / "comparator_source_binding.json", binding)
        _write_json(
            scenario / "generate" / "marginal_generator_manifest.json",
            {"primary_source_binding": binding},
        )

    checkpoint_hashes = {}
    for stage in ["generate", "features", "model", "report", "readiness"]:
        checkpoint = scenario / "checkpoints" / f"{stage}.json"
        _write_json(
            checkpoint,
            {"status": "COMPLETE", "output_hashes": _tree_hashes(scenario / stage)},
        )
        checkpoint_hashes[stage] = _sha(checkpoint)
    _write_json(
        scenario / "scenario_completion.json",
        {
            "status": "COMPLETE",
            "stage_count": 5,
            "stages": ["generate", "features", "model", "report", "readiness"],
            "stage_checkpoint_sha256": checkpoint_hashes,
        },
    )


def _project_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, Path]]:
    project = tmp_path / "project"
    output = project / "outputs" / "revision-v12"
    output.mkdir(parents=True)
    for ordinal, scenario_id in enumerate(REQUIRED_V12_SCENARIO_IDS):
        _write_scenario(output, scenario_id, ordinal)

    aggregate = output / "aggregate_primary"
    aggregate.mkdir()
    aggregate_files = [
        "multi_seed_values.csv",
        "multi_seed_summary.csv",
        "multi_seed_exclusions.csv",
        "multi_seed_per_mechanism_values.csv",
        "multi_seed_per_mechanism_summary.csv",
        "multi_seed_fraud_mechanism_values.csv",
        "multi_seed_fraud_mechanism_summary.csv",
        "multi_seed_fraud_subtype_values.csv",
        "multi_seed_fraud_subtype_summary.csv",
    ]
    for name in aggregate_files:
        if name == "multi_seed_summary.csv":
            pd.DataFrame(
                [
                    {
                        "metric": metric,
                        "n_seeds": 5,
                        "mean": mean,
                        "standard_deviation": 0.01,
                        "minimum": mean - 0.02,
                        "maximum": mean + 0.02,
                        "median": mean,
                    }
                    for metric, mean in [
                        ("pr_auc", 0.52),
                        ("roc_auc", 0.72),
                        ("brier_score", 0.10),
                        ("ece", 0.02),
                    ]
                ]
            ).to_csv(aggregate / name, index=False)
        else:
            (aggregate / name).write_text("metric,value\nx,0\n", encoding="utf-8")
    _write_json(
        aggregate / "multi_seed_manifest.json",
        {
            "schema_version": "multi-seed-aggregate-v2",
            "status": "COMPLETE",
            "source_scenario_completion_sha256": {
                scenario_id: _sha(output / scenario_id / "scenario_completion.json")
                for scenario_id in REQUIRED_V12_SCENARIO_IDS[:5]
            },
            "artifact_sha256": {
                name: _sha(aggregate / name) for name in aggregate_files
            },
        },
    )
    _write_json(
        output / "execution_identity.json",
        {
            "schema_version": "revision-execution-identity-v2",
            "fingerprint_sha256": "f" * 64,
            "git_commit": "c" * 40,
            "git_tree": "t" * 40,
        },
    )
    _write_json(
        output / "orchestration_plan.json",
        {
            "execution_fingerprint_sha256": "f" * 64,
            "all_required_scenarios": list(REQUIRED_V12_SCENARIO_IDS),
        },
    )
    _write_json(
        output / "orchestration_completion.json",
        {
            "status": "COMPLETE_ALL_REQUIRED_SCENARIOS",
            "missing_or_incomplete_required_scenarios": [],
        },
    )

    configs = project / "configs"
    configs.mkdir()
    for name in REQUIRED_V12_CONFIG_NAMES:
        (configs / name).write_text("version: v12\n", encoding="utf-8")
    for name in ["pyproject.toml", "requirements.txt", "requirements-dev.txt"]:
        (project / name).write_text("verified dependency specification\n", encoding="utf-8")
    (project / "README.md").write_text("# Release\n", encoding="utf-8")
    limitations = project / "revision_work" / "known_limitations.md"
    limitations.parent.mkdir()
    limitations.write_text("# Known limitations\n", encoding="utf-8")
    manuscript = project / "manuscript"
    manuscript.mkdir()
    inputs = {
        "clean_manuscript_pdf": manuscript / "clean.pdf",
        "marked_manuscript_pdf": manuscript / "marked.pdf",
        "reviewer_response_pdf": manuscript / "response.pdf",
        "readme": project / "README.md",
        "known_limitations": limitations,
    }
    for name in [
        "clean_manuscript_pdf",
        "marked_manuscript_pdf",
        "reviewer_response_pdf",
    ]:
        inputs[name].write_bytes(b"%PDF-1.4\n%%EOF\n")
    return project, output, inputs


def test_preparer_generates_run_bound_artifacts_and_complete_release_registry(tmp_path):
    project, output, inputs = _project_fixture(tmp_path)
    assert (
        preparer.main(
            [
                "--project-root",
                str(project),
                "--output-root",
                str(output),
                "--revision-id",
                "revision-v12",
                "--clean-manuscript-pdf",
                str(inputs["clean_manuscript_pdf"]),
                "--marked-manuscript-pdf",
                str(inputs["marked_manuscript_pdf"]),
                "--reviewer-response-pdf",
                str(inputs["reviewer_response_pdf"]),
                "--readme",
                str(inputs["readme"]),
                "--known-limitations",
                str(inputs["known_limitations"]),
            ]
        )
        == 0
    )

    manuscript_dir = output / "manuscript_artifacts"
    registry_path = manuscript_dir / "artifact_registry.json"
    assert registry_path == manuscript_dir / "artifact_registry.json"
    sensitivity = pd.read_csv(manuscript_dir / "sensitivity_results.csv")
    assert sensitivity["scenario_id"].tolist() == [
        "primary_seed_202604",
        "rate_01_seed_202604",
        "rate_05_seed_202604",
        "composition_longitudinal_challenge_seed_202604",
    ]
    assert {
        "requested_mutation_event_count",
        "final_unique_labeled_claim_prevalence",
        "provider_level_prevalence",
        "pr_auc",
        "precision_at_1pct",
        "fraud_amount_recovered_at_1pct",
    }.issubset(sensitivity.columns)
    comparator = pd.read_csv(manuscript_dir / "comparator_results.csv")
    assert comparator["scenario_id"].tolist() == [
        "primary_seed_202604",
        "marginal_comparator_seed_202604",
    ]
    provenance = json.loads(
        (manuscript_dir / "artifact_provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["derived_artifacts"][
        "manuscript_artifacts/sensitivity_results.csv"
    ]["scenario_ids"] == sensitivity["scenario_id"].tolist()
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert {record["artifact_kind"] for record in registry["artifacts"]} == (
        REQUIRED_MANUSCRIPT_ARTIFACT_KINDS
    )

    result = build_manuscript_revision_release(
        project,
        output,
        registry_path,
        project / "release",
        project / "release.zip",
        revision_id="revision-v12",
    )
    assert result["archive_validation"]["status"] == "PASS"


def test_preparer_refuses_missing_metric_without_fabricating_outputs(tmp_path):
    project, output, inputs = _project_fixture(tmp_path)
    scenario = output / "rate_01_seed_202604"
    pd.DataFrame(
        [{"pr_auc": 0.51, "roc_auc": 0.71, "brier_score": 0.10}]
    ).to_csv(scenario / "model" / "metrics_summary.csv", index=False)
    _refresh_stage_and_completion(scenario, "model")

    with pytest.raises(ValueError, match="Required CSV metric ece is missing"):
        preparer.prepare_manuscript_artifacts(
            project,
            output,
            revision_id="revision-v12",
            **inputs,
        )
    assert not (output / "manuscript_artifacts").exists()


def test_preparer_refuses_incomplete_orchestration_before_writing(tmp_path):
    project, output, inputs = _project_fixture(tmp_path)
    _write_json(
        output / "orchestration_completion.json",
        {
            "status": "COMPLETE_SELECTED_SCOPE_ONLY",
            "missing_or_incomplete_required_scenarios": ["primary_seed_202608"],
        },
    )
    with pytest.raises(ValueError, match="not complete for all required scenarios"):
        preparer.prepare_manuscript_artifacts(
            project,
            output,
            revision_id="revision-v12",
            **inputs,
        )
    assert not (output / "manuscript_artifacts").exists()
