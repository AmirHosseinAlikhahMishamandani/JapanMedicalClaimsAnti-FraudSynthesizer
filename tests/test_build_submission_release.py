import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_submission_release.py"
SPEC = importlib.util.spec_from_file_location("submission_release", SCRIPT)
assert SPEC and SPEC.loader
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)

CHECKER_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_release_zip.py"
CHECKER_SPEC = importlib.util.spec_from_file_location("release_checker", CHECKER_SCRIPT)
assert CHECKER_SPEC and CHECKER_SPEC.loader
checker = importlib.util.module_from_spec(CHECKER_SPEC)
CHECKER_SPEC.loader.exec_module(checker)

PACKAGE_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "build_v13_submission_package.py"
)
PACKAGE_SPEC = importlib.util.spec_from_file_location(
    "v13_submission_package_release_consumer",
    PACKAGE_SCRIPT,
)
assert PACKAGE_SPEC and PACKAGE_SPEC.loader
package = importlib.util.module_from_spec(PACKAGE_SPEC)
sys.modules[PACKAGE_SPEC.name] = package
PACKAGE_SPEC.loader.exec_module(package)


def _json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fixture(tmp_path: Path):
    project = tmp_path / "project"
    for name, content in {
        "README.md": "safe readme\n",
        "LICENSE": "MIT\n",
        "pyproject.toml": "[project]\nname='safe'\nversion='1'\n",
        "requirements.txt": "pandas\n",
        "requirements-dev.txt": "pytest\n",
        "main.py": "print('safe')\n",
        "src/example.py": "VALUE = 1\n",
        "configs/example.yaml": "value: 1\n",
        "scripts/example.py": "print('safe')\n",
        "docs/example.md": "safe docs\n",
    }.items():
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    release_builder_source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "japan_claims_anti_fraud"
        / "release_builder.py"
    )
    (project / "src" / "release_builder_copy.py").write_text(
        release_builder_source.read_text(encoding="utf-8"), encoding="utf-8"
    )
    historical = tmp_path / "historical"
    historical_identity = {
        "git_commit": "1" * 40,
        "git_tree": "2" * 40,
        "fingerprint_sha256": "3" * 64,
    }
    _json(historical / "execution_identity.json", historical_identity)
    for name in release.HISTORICAL_AGGREGATE_FILES:
        aggregate_dir = (
            "aggregate_corrected_historical"
            if name in release.HISTORICAL_CORRECTED_AGGREGATE_FILES
            else "aggregate_primary"
        )
        path = historical / aggregate_dir / name
        if path.suffix == ".json":
            payload = {"safe": True}
            if name == "ten_scenario_corrected_manifest.json":
                payload = {
                    "schema_version": "ten-scenario-corrected-aggregate-v1",
                    "status": "COMPLETE",
                    "scenario_ids": list(release.HISTORICAL_SCENARIOS),
                    "aggregate_run_id": "historical-aggregate-run",
                    "primary_diagnostic_run_ids": {
                        "generation_run_id": "historical-generation",
                        "model_experiment_id": "historical-model",
                        "combined_run_id": "historical-combined",
                    },
                }
            _json(path, payload)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{"metric": "pr_auc", "value": 0.5}]).to_csv(path, index=False)
    for scenario_id in release.HISTORICAL_SCENARIOS:
        scenario = historical / scenario_id
        _json(scenario / "scenario_manifest.json", {"scenario_id": scenario_id})
        _json(scenario / "scenario_completion.json", {"status": "COMPLETE"})
        (scenario / "report").mkdir(parents=True)
        (scenario / "report" / "private_claim_ids.csv").write_text(
            "claim_id\nCLM-PRIVATE\n", encoding="utf-8"
        )
        for name in release.PUBLIC_MODEL_FILES:
            path = scenario / "model" / name
            if path.suffix == ".json":
                _json(path, {"safe": True})
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    [{"metric": "safe", "value": 1.0}]
                ).to_csv(path, index=False)
    confirmatory = tmp_path / "confirmatory"
    confirmatory_identity = {
        "git_commit": "4" * 40,
        "git_tree": "5" * 40,
        "fingerprint_sha256": "6" * 64,
    }
    _json(confirmatory / "execution_identity.json", confirmatory_identity)
    _json(confirmatory / "confirmatory_preaccess_attestation.json", {"safe": True})
    _json(confirmatory / "orchestration_plan.json", {"safe": True})
    _json(confirmatory / "orchestration_completion.json", {"safe": True})
    confirm_scenario = confirmatory / release.CONFIRMATORY_SCENARIO
    for name in [
        "scenario_manifest.json",
        "scenario_completion.json",
        "model/frozen_policy.json",
        "model/final_test_access.json",
        "model/experiment_manifest.json",
        "model/split_manifest.json",
        "model/final_test_partition_evidence.json",
    ]:
        _json(confirm_scenario / name, {"safe": True})
    for name in release.CONFIRMATORY_PUBLIC_FEATURE_CONTRACT_FILES:
        path = confirm_scenario / "model" / name
        if path.suffix == ".json":
            _json(path, {"safe": True})
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [{"metric": "safe", "value": 1.0}]
            ).to_csv(path, index=False)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    pd.DataFrame(
        [
            {
                "scenario_id": release.CONFIRMATORY_SCENARIO,
                "pooling_policy": "excluded_from_primary_multiseed_aggregate",
                "protocol_sha256": "7" * 64,
                "freeze_sha256": "8" * 64,
                "final_test_access_ledger_sha256": "9" * 64,
                "pr_auc": 0.8,
                "pr_auc_ci_low": 0.7,
                "pr_auc_ci_high": 0.9,
                "roc_auc": 0.85,
                "brier_score": 0.1,
                "ece": 0.02,
                "top_1pct_precision": 0.75,
                "top_1pct_recall": 0.4,
                "top_1pct_fraud_amount_recovered_yen": 10**6,
            }
        ]
    ).to_csv(evidence / "confirmatory_result.csv", index=False)
    _json(
        evidence / "confirmatory_evidence_manifest.json",
        {
            "schema_version": "confirmatory-evidence-export-v2",
            "validation_status": "PASS",
            "scenario_id": release.CONFIRMATORY_SCENARIO,
            "code_commit": confirmatory_identity["git_commit"],
            "run_ids": {
                "generation_run_id": "confirmatory-generation",
                "model_experiment_id": "confirmatory-model",
                "combined_run_id": "confirmatory-combined",
            },
            "protocol_sha256": "7" * 64,
            "freeze_sha256": "8" * 64,
            "final_test_access_ledger_sha256": "9" * 64,
        },
    )
    for name in release.CONFIRMATORY_EVIDENCE_FILES:
        path = evidence / name
        if path.exists():
            continue
        if path.suffix == ".json":
            _json(path, {"safe": True})
        else:
            pd.DataFrame([{"metric": "safe", "value": 1.0}]).to_csv(path, index=False)
    return project, historical, confirmatory, evidence


def test_build_submission_release_is_compact_public_safe_and_double_built(
    tmp_path,
    monkeypatch,
):
    project, historical, confirmatory, evidence = _fixture(tmp_path)
    release_dir = tmp_path / "release"
    release_zip = tmp_path / "release.zip"
    monkeypatch.setattr(
        release,
        "_validate_release_code_identity",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        release,
        "_validate_corrected_historical_scenarios",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        release,
        "_validate_confirmatory_export_against_run",
        lambda *args, **kwargs: None,
    )

    result = release.build_submission_release(
        project,
        historical,
        confirmatory,
        evidence,
        release_dir,
        release_zip,
        release_id="jdsa-404d6841-v13-confirmatory-202611-20260723",
    )

    assert result["archive_validation"]["status"] == "PASS"
    assert result["double_build_verification"]["byte_identical"] is True
    with zipfile.ZipFile(release_zip) as archive:
        names = set(archive.namelist())
    assert "README.md" in names
    assert release.V12_SUPERSESSION_NOTICE_PATH in names
    assert release.RELEASE_INVENTORY_PATH in names
    assert "provenance/dual_provenance_manifest.json" in names
    assert not any(name.startswith("data/") or "/data/" in name for name in names)
    assert not any(name.startswith("manuscript/") for name in names)
    assert not any(name.startswith("reviewer_response/") for name in names)
    assert not any(Path(name).suffix.lower() in {".docx", ".pdf", ".tex"} for name in names)
    assert not any("claim_ids" in name.lower() for name in names)
    assert (
        "confirmatory/feature_contract/episode_semantics_remediation_summary.json"
        in names
    )
    for name in release.CONFIRMATORY_PUBLIC_FEATURE_CONTRACT_FILES:
        assert f"confirmatory/feature_contract/{name}" in names
    assert not any(
        "episode_semantics_remediation_audit.csv" in name for name in names
    )
    for name in [
        "primary_corrected_model_attribution.csv",
        "primary_corrected_permutation_importance.csv",
        "primary_corrected_ablation_summary.csv",
        "primary_corrected_diagnostic_metadata.json",
    ]:
        assert (
            f"historical_corrected/aggregate_ten_scenario/{name}"
            in names
        )
    for name in [
        "confirmatory_development_fold_metrics.csv",
        "confirmatory_development_ablation_summary.csv",
        "confirmatory_selected_hyperparameters.json",
    ]:
        assert f"confirmatory/evidence/{name}" in names
    with zipfile.ZipFile(release_zip) as archive:
        inventory = json.loads(
            archive.read(release.RELEASE_INVENTORY_PATH)
        )
        assert inventory["schema_version"] == release.RELEASE_INVENTORY_SCHEMA
        assert inventory["release_tag"] == (
            "jdsa-404d6841-v13-confirmatory-202611-20260723"
        )
        assert inventory["archive_graph"]["archive_paths"] == sorted(names)
        assert inventory["archive_graph"]["archive_file_count"] == len(names)
        assert inventory["confirmatory"]["run_ids"]["combined_run_id"] == (
            "confirmatory-combined"
        )
        assert inventory["historical"]["aggregate_run_id"] == (
            "historical-aggregate-run"
        )
        notice = archive.read(
            release.V12_SUPERSESSION_NOTICE_PATH
        ).decode("utf-8")
        assert release.SUPERSEDED_V12_RELEASE_TAG in notice
        assert "superseded" in notice
    assert (
        checker.main(
            [
                str(release_zip),
                "--aggregate-only",
                "--receipt",
                f"{release_zip}.receipt.json",
                "--require-double-build",
            ]
        )
        == 0
    )
    consumed = package._validate_v13_release_inventory(
        release_zip,
        tag="jdsa-404d6841-v13-confirmatory-202611-20260723",
        url=(
            f"{release.GITHUB_RELEASE_BASE_URL}/"
            "jdsa-404d6841-v13-confirmatory-202611-20260723"
        ),
        code_commit="4" * 40,
        git_tree="5" * 40,
    )
    assert consumed["v13_archive_file_count"] == len(names)
    assert consumed["confirmatory_run_ids"]["combined_run_id"] == (
        "confirmatory-combined"
    )
    assert consumed["historical_aggregate_run_id"] == (
        "historical-aggregate-run"
    )
    assert consumed["v12_superseded_tag"] == (
        release.SUPERSEDED_V12_RELEASE_TAG
    )
