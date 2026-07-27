import importlib.util
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import pandas as pd
import pytest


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


def test_release_id_pattern_accepts_same_day_immutable_revision():
    assert release.RELEASE_ID_PATTERN.fullmatch(
        "jdsa-404d6841-v13-confirmatory-202611-20260727-r2"
    )
    assert not release.RELEASE_ID_PATTERN.fullmatch(
        "jdsa-404d6841-v13-confirmatory-202611-20260727-r0"
    )


def test_submission_docs_bind_r5_release_but_keep_execution_root():
    repository_root = Path(__file__).resolve().parents[1]
    release_id = "jdsa-404d6841-v13-confirmatory-202611-20260727-r5"
    execution_id = "jdsa-404d6841-v13-confirmatory-202611-20260724"
    readme = (repository_root / "README.md").read_text(encoding="utf-8")
    runbook = (repository_root / "docs" / "RUNBOOK.md").read_text(
        encoding="utf-8"
    )
    rights = (
        repository_root / "docs" / "DATA_SOURCES_AND_RIGHTS.md"
    ).read_text(encoding="utf-8")

    release_url = (
        "https://github.com/AmirHosseinAlikhahMishamandani/"
        "JapanMedicalClaimsAnti-FraudSynthesizer/releases/tag/"
    )
    assert f"{release_url}{release_id}" in readme
    assert f"{release_url}{release_id}" in rights
    assert f"{release_url}{execution_id}" not in readme
    assert f"{release_url}{execution_id}" not in rights
    for document in (readme, runbook):
        assert (
            "--confirmatory-output-root "
            f"outputs/revision_runs/{execution_id}"
        ) in document
        assert f"--release-id {release_id}" in document
        assert f"revision_release/{release_id}.zip" in document
    assert "the only candidate for principal confirmatory evidence" not in readme


def _json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _reconciliation_fixture(scenario: Path) -> None:
    root = scenario / "generate" / "fraud_injected"
    root.mkdir(parents=True, exist_ok=True)
    mechanisms = [
        ("duplicate_billing", 3),
        ("duplicate_near_claim", 1),
        ("upcoding", 1),
        ("excessive_testing", 1),
        ("drug_overprescribing", 5),
        ("dpc_severity_upcoding", 1),
        ("phantom_billing", 1),
        ("unbundling", 1),
        ("provider_collusion", 1),
    ]
    plan_rows = []
    mechanism_rows = []
    subtype_rows = []
    for mechanism, subtype_count in mechanisms:
        common = {
            "fraud_mechanism": mechanism,
            "requested_count": 10,
            "eligible_count": 100,
            "planned_count": 10,
            "skipped_count": 0,
            "attempted_mutation_count": 10,
            "successful_mutation_event_count": 10,
            "failed_mutation_count": 0,
            "inserted_claim_count": 1,
            "independently_recomputed_delta_yen": 1000,
            "reconciliation_status": "PASS",
        }
        plan_rows.append(
            {
                **common,
                "actual_unique_claim_count": 10,
                "actual_unique_patient_count": 9,
                "actual_unique_provider_count": 8,
                "actual_label_count": 10,
            }
        )
        mechanism_rows.append(
            {
                **common,
                "configured_subtypes": "|".join(
                    f"{mechanism}_subtype_{index}"
                    for index in range(subtype_count)
                ),
                "unique_affected_claim_count": 10,
                "unique_affected_patient_count": 9,
                "unique_affected_provider_count": 8,
                "final_label_row_count": 10,
            }
        )
        for index in range(subtype_count):
            subtype_rows.append(
                {
                    **common,
                    "fraud_subtype": f"{mechanism}_subtype_{index}",
                    "eligible_count_scope": "mechanism_shared",
                    "unique_affected_claim_count": 10,
                    "unique_affected_patient_count": 9,
                    "unique_affected_provider_count": 8,
                    "final_label_row_count": 10,
                }
            )
    pd.DataFrame(plan_rows).to_csv(
        root / "fraud_injection_plan.csv", index=False
    )
    pd.DataFrame(mechanism_rows).to_csv(
        root / "fraud_mechanism_reconciliation.csv", index=False
    )
    pd.DataFrame(subtype_rows).to_csv(
        root / "fraud_subtype_reconciliation.csv", index=False
    )
    _json(
        root / "fraud_prevalence_reconciliation.json",
        {
            "requested_mutation_event_count": 90,
            "requested_mutation_event_denominator": 3000,
            "requested_mutation_event_rate": {
                "numerator": 90,
                "denominator": 3000,
                "value": 0.03,
            },
            "planned_mutation_event_count": 90,
            "successful_mutation_event_count": 90,
            "unique_affected_clean_claim_count": 90,
            "inserted_claim_count": 9,
            "clean_claim_count": 3000,
            "final_claim_count": 3009,
            "final_unique_labeled_claim_count": 90,
            "final_unique_labeled_claim_prevalence": {
                "numerator": 90,
                "denominator": 3009,
                "value": 90 / 3009,
            },
            "label_row_count": 90,
            "label_row_rate": {
                "numerator": 90,
                "denominator": 3009,
                "value": 90 / 3009,
            },
            "affected_provider_count": 8,
            "final_provider_count": 10,
            "by_mechanism": [
                {"fraud_mechanism": mechanism}
                for mechanism, _ in mechanisms
            ],
        },
    )


def test_public_primary_reconciliation_is_aggregate_and_complete(tmp_path):
    scenario = tmp_path / "primary_seed_202604"
    _reconciliation_fixture(scenario)

    release._validate_public_primary_reconciliation(scenario)

    subtype = (
        scenario
        / "generate"
        / "fraud_injected"
        / "fraud_subtype_reconciliation.csv"
    )
    frame = pd.read_csv(subtype)
    frame.loc[0, "reconciliation_status"] = "FAIL"
    frame.to_csv(subtype, index=False)
    with pytest.raises(ValueError, match="non-PASS reconciliation"):
        release._validate_public_primary_reconciliation(scenario)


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
        "tests/test_example.py": "def test_safe():\n    assert True\n",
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
                    "schema_version": (
                        "ten-scenario-corrected-aggregate-v2"
                    ),
                    "status": "COMPLETE",
                    "pr_auc_definition": (
                        "sklearn_average_precision_score_non_interpolated"
                    ),
                    "summary_count_field": "n_scenarios",
                    "comparison_metric_units": (
                        release.CORRECTED_HISTORICAL_COMPARISON_METRIC_UNITS
                    ),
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
        if scenario_id == "primary_seed_202604":
            _reconciliation_fixture(scenario)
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


def _release_code_identity_fixture() -> dict[str, object]:
    execution_commit = "4" * 40
    execution_tree = "5" * 40
    execution_input_audit = {
        "schema_version": release.EXECUTION_INPUT_AUDIT_SCHEMA,
        "status": "PASS",
        "declared_input_count": 277,
        "tracked_git_blob_input_count": 194,
        "external_ignored_input_count": 83,
        "tracked_input_records_sha256": "d" * 64,
        "external_input_records_sha256": "e" * 64,
        "ignore_policy_source_count": 1,
        "ignore_policy_records_sha256": "f" * 64,
        "tracked_execution_blobs_sha256_verified": True,
        "external_inputs_local_sha256_verified": True,
        "external_inputs_absent_from_execution_commit": True,
        "external_inputs_absent_from_public_commit": True,
        "external_inputs_tracked_gitignore_policy_verified": True,
        "external_input_paths_or_content_included_in_audit": False,
    }
    execution_input_audit["audit_payload_sha256"] = (
        release._records_sha256(execution_input_audit)
    )
    changed_files = {
        path: {
            "status": "M",
            "execution_blob_sha256": "a" * 64,
            "public_blob_sha256": "b" * 64,
        }
        for path in release.POST_EXECUTION_ALLOWED_CHANGED_PATHS
    }
    audit = {
        "schema_version": release.POST_EXECUTION_CHANGE_AUDIT_SCHEMA,
        "status": "PASS",
        "protocol_commit": execution_commit,
        "execution_commit": execution_commit,
        "execution_git_tree": execution_tree,
        "code_commit": execution_commit,
        "public_commit": execution_commit,
        "public_git_tree": execution_tree,
        "allowed_changed_paths": list(
            release.POST_EXECUTION_ALLOWED_CHANGED_PATHS
        ),
        "observed_changed_paths": list(
            release.POST_EXECUTION_ALLOWED_CHANGED_PATHS
        ),
        "changed_path_set_sha256": release._records_sha256(
            list(release.POST_EXECUTION_ALLOWED_CHANGED_PATHS)
        ),
        "changed_files": changed_files,
        "changed_file_records_sha256": release._records_sha256(
            changed_files
        ),
        "evaluation_affecting_path_changed": False,
    }
    audit["audit_payload_sha256"] = release._records_sha256(audit)
    return {
        "code_commit": execution_commit,
        "public_commit": execution_commit,
        "public_git_tree": execution_tree,
        "protocol_commit": execution_commit,
        "execution_commit": execution_commit,
        "execution_git_tree": execution_tree,
        "execution_input_audit": execution_input_audit,
        "post_execution_change_audit": audit,
        "derived_tool_sha256": {
            path: "c" * 64 for path in release.DERIVED_TOOL_PATHS
        },
    }


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _identity_fixture(payload: dict[str, object]) -> dict[str, object]:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        **payload,
        "fingerprint_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def _descendant_identity_repo(tmp_path: Path) -> tuple[
    Path,
    dict[str, object],
    str,
]:
    repo = tmp_path / "identity-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "codex/release-identity-test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Release Identity Test")
    (repo / ".gitignore").write_text("data/*\n", encoding="utf-8")
    external_relative = "data/external_reference.csv"
    external_path = repo / external_relative
    external_path.parent.mkdir(parents=True, exist_ok=True)
    external_path.write_bytes(b"sealed external reference\n")
    architecture_path = "docs/ARCHITECTURE_AND_ML_PROCESS.md"
    for relative in release.POST_EXECUTION_ALLOWED_CHANGED_PATHS:
        if relative == architecture_path:
            continue
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"execution version: {relative}\n", encoding="utf-8")
    unchanged = repo / "src" / "evaluation_affecting.py"
    unchanged.parent.mkdir(parents=True, exist_ok=True)
    unchanged.write_text("FROZEN = True\n", encoding="utf-8")
    _git(
        repo,
        "add",
        *[
            relative
            for relative in release.POST_EXECUTION_ALLOWED_CHANGED_PATHS
            if relative != architecture_path
        ],
        ".gitignore",
        "src/evaluation_affecting.py",
    )
    _git(repo, "commit", "-m", "sealed execution")
    execution_commit = _git(repo, "rev-parse", "HEAD")
    execution_tree = _git(repo, "rev-parse", "HEAD^{tree}")
    tracked = _git(repo, "ls-tree", "-r", "--name-only", execution_commit)
    input_hashes = {
        relative: hashlib.sha256(
            subprocess.run(
                ["git", "-C", str(repo), "show", f"{execution_commit}:{relative}"],
                check=True,
                capture_output=True,
            ).stdout
        ).hexdigest()
        for relative in tracked.splitlines()
    }
    input_hashes[external_relative] = hashlib.sha256(
        external_path.read_bytes()
    ).hexdigest()
    identity = _identity_fixture(
        {
            "schema_version": "revision-execution-identity-v2",
            "git_commit": execution_commit,
            "git_tree": execution_tree,
            "input_file_sha256": input_hashes,
        }
    )
    for relative in release.POST_EXECUTION_ALLOWED_CHANGED_PATHS:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"public version: {relative}\n", encoding="utf-8")
    _git(repo, "add", *release.POST_EXECUTION_ALLOWED_CHANGED_PATHS)
    _git(repo, "commit", "-m", "post-execution derived tooling")
    return repo, identity, execution_commit


def test_release_identity_accepts_only_exact_public_descendant(
    tmp_path: Path,
) -> None:
    repo, identity, execution_commit = _descendant_identity_repo(tmp_path)

    result = release._validate_release_code_identity(
        repo,
        identity,
        identity,
        protocol_commit=execution_commit,
    )

    public_commit = _git(repo, "rev-parse", "HEAD")
    audit = result["post_execution_change_audit"]
    assert result["code_commit"] == result["public_commit"] == public_commit
    assert result["execution_commit"] == execution_commit
    assert result["execution_git_tree"] == identity["git_tree"]
    assert audit["status"] == "PASS"
    assert audit["allowed_changed_paths"] == list(
        release.POST_EXECUTION_ALLOWED_CHANGED_PATHS
    )
    assert audit["observed_changed_paths"] == list(
        release.POST_EXECUTION_ALLOWED_CHANGED_PATHS
    )
    assert audit["evaluation_affecting_path_changed"] is False
    assert (
        "scripts/assemble_v13_complete_manuscript_assets.py"
        in audit["allowed_changed_paths"]
    )
    assert audit["changed_files"][
        "docs/ARCHITECTURE_AND_ML_PROCESS.md"
    ]["status"] == "A"
    assert audit["changed_files"]["README.md"]["status"] == "M"
    assert set(result["derived_tool_sha256"]) == set(
        release.DERIVED_TOOL_PATHS
    )
    assert (
        "scripts/assemble_v13_complete_manuscript_assets.py"
        in result["derived_tool_sha256"]
    )
    input_audit = result["execution_input_audit"]
    assert input_audit["status"] == "PASS"
    assert input_audit["declared_input_count"] == len(
        identity["input_file_sha256"]
    )
    assert input_audit["external_ignored_input_count"] == 1
    assert input_audit["tracked_git_blob_input_count"] == (
        len(identity["input_file_sha256"]) - 1
    )
    assert input_audit["ignore_policy_source_count"] == 1
    assert (
        input_audit[
            "external_input_paths_or_content_included_in_audit"
        ]
        is False
    )
    assert "data/external_reference.csv" not in json.dumps(input_audit)


def test_release_identity_rejects_evaluation_affecting_descendant_change(
    tmp_path: Path,
) -> None:
    repo, identity, execution_commit = _descendant_identity_repo(tmp_path)
    path = repo / "src" / "evaluation_affecting.py"
    path.write_text("FROZEN = False\n", encoding="utf-8")
    _git(repo, "add", "src/evaluation_affecting.py")
    _git(repo, "commit", "-m", "forbidden evaluation change")

    with pytest.raises(ValueError, match="extra=.*evaluation_affecting"):
        release._validate_release_code_identity(
            repo,
            identity,
            identity,
            protocol_commit=execution_commit,
        )


def test_release_identity_rejects_protocol_after_execution_or_deletion(
    tmp_path: Path,
) -> None:
    repo, identity, execution_commit = _descendant_identity_repo(tmp_path)
    public_commit = _git(repo, "rev-parse", "HEAD")
    with pytest.raises(ValueError, match="protocol commit is not an ancestor"):
        release._validate_release_code_identity(
            repo,
            identity,
            identity,
            protocol_commit=public_commit,
        )
    (repo / "README.md").unlink()
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "forbidden post-execution deletion")
    with pytest.raises(ValueError, match="deletion/type/submodule"):
        release._validate_release_code_identity(
            repo,
            identity,
            identity,
            protocol_commit=execution_commit,
        )


def test_release_identity_rejects_dirty_or_tampered_execution_state(
    tmp_path: Path,
) -> None:
    repo, identity, execution_commit = _descendant_identity_repo(tmp_path)
    (repo / "untracked.txt").write_text("not sealed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="completely clean"):
        release._validate_release_code_identity(
            repo,
            identity,
            identity,
            protocol_commit=execution_commit,
        )
    (repo / "untracked.txt").unlink()
    tampered = {
        **identity,
        "input_file_sha256": {
            **identity["input_file_sha256"],
            "README.md": "0" * 64,
        },
    }
    tampered = _identity_fixture(
        {
            key: value
            for key, value in tampered.items()
            if key != "fingerprint_sha256"
        }
    )
    with pytest.raises(ValueError, match="sealed input hash"):
        release._validate_release_code_identity(
            repo,
            tampered,
            tampered,
            protocol_commit=execution_commit,
        )


def test_release_identity_rejects_missing_or_tampered_external_input(
    tmp_path: Path,
) -> None:
    repo, identity, execution_commit = _descendant_identity_repo(tmp_path)
    external = repo / "data" / "external_reference.csv"
    external.unlink()
    with pytest.raises(ValueError, match="missing locally"):
        release._validate_release_code_identity(
            repo,
            identity,
            identity,
            protocol_commit=execution_commit,
        )

    external.write_bytes(b"tampered external reference\n")
    with pytest.raises(ValueError, match="differs from its sealed SHA-256"):
        release._validate_release_code_identity(
            repo,
            identity,
            identity,
            protocol_commit=execution_commit,
        )


def test_release_identity_rejects_nonignored_external_input(
    tmp_path: Path,
) -> None:
    repo, identity, execution_commit = _descendant_identity_repo(tmp_path)
    relative = "local_reference/reference.csv"
    path = repo / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b"sealed but not ignored\n")
    amended = _identity_fixture(
        {
            **{
                key: value
                for key, value in identity.items()
                if key != "fingerprint_sha256"
            },
            "input_file_sha256": {
                **identity["input_file_sha256"],
                relative: hashlib.sha256(path.read_bytes()).hexdigest(),
            },
        }
    )
    with pytest.raises(ValueError, match="not ignored by repository policy"):
        release._validate_release_code_identity(
            repo,
            amended,
            amended,
            protocol_commit=execution_commit,
        )


def test_release_identity_rejects_external_input_added_to_public_commit(
    tmp_path: Path,
) -> None:
    repo, identity, execution_commit = _descendant_identity_repo(tmp_path)
    _git(repo, "add", "-f", "data/external_reference.csv")
    _git(repo, "commit", "-m", "forbidden external reference publication")
    with pytest.raises(ValueError, match="absent from both"):
        release._validate_release_code_identity(
            repo,
            identity,
            identity,
            protocol_commit=execution_commit,
        )


def test_confirmatory_export_source_binding_covers_full_export_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    confirmatory = tmp_path / "confirmatory"
    scenario = confirmatory / release.CONFIRMATORY_SCENARIO
    model = scenario / "model"
    source_paths = {
        "execution_identity.json": confirmatory / "execution_identity.json",
        "confirmatory_preaccess_attestation.json": confirmatory
        / "confirmatory_preaccess_attestation.json",
        "scenario_manifest.json": scenario / "scenario_manifest.json",
        "scenario_completion.json": scenario / "scenario_completion.json",
        "generation_manifest.json": scenario / "generate" / "manifest.json",
        "frozen_policy.json": model / "frozen_policy.json",
        "final_test_access.json": model / "final_test_access.json",
        "durable_final_test_access.json": scenario
        / "checkpoints"
        / "final_test_access.json",
        "experiment_manifest.json": model / "experiment_manifest.json",
        "metrics_summary.csv": model / "metrics_summary.csv",
        "bootstrap_confidence_intervals.csv": model
        / "bootstrap_confidence_intervals.csv",
        "top_k_metrics.csv": model / "top_k_metrics.csv",
        "threshold_metrics.csv": model / "threshold_metrics.csv",
        "model_comparison.csv": model / "model_comparison.csv",
        "fold_metrics.csv": model / "fold_metrics.csv",
        "inner_cv_trials.csv": model / "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv": model
        / "final_model_inner_cv_trials.csv",
        "calibration_curve.csv": model / "calibration_curve.csv",
        "ablation_metrics.csv": model / "ablation_metrics.csv",
        "ablation_delta_vs_baseline.csv": model
        / "ablation_delta_vs_baseline.csv",
        "resolved_ml_config.json": model / "resolved_ml_config.json",
        "frozen_feature_list.json": model / "frozen_feature_list.json",
        "final_test_partition_evidence.json": model
        / "final_test_partition_evidence.json",
        "final_feature_contract_audit.json": model
        / "final_feature_contract_audit.json",
        "model_categorical_value_provenance.csv": model
        / "model_categorical_value_provenance.csv",
        "clean_vs_injected_categorical_vocabulary.csv": model
        / "clean_vs_injected_categorical_vocabulary.csv",
        "fraud_created_model_value_audit.csv": model
        / "fraud_created_model_value_audit.csv",
        "episode_semantics_remediation_audit.csv": model
        / "episode_semantics_remediation_audit.csv",
        "episode_semantics_remediation_summary.json": model
        / "episode_semantics_remediation_summary.json",
        "fitted_transformed_feature_audit.csv": model
        / "fitted_transformed_feature_audit.csv",
        "fitted_transformed_feature_contract.json": model
        / "fitted_transformed_feature_contract.json",
    }
    for name, path in source_paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"sealed:{name}\n".encode())

    evidence = confirmatory / "confirmatory_public_evidence"
    result = evidence / "confirmatory_result.csv"
    result.parent.mkdir(parents=True)
    result.write_text("metric,value\npr_auc,0.5\n", encoding="utf-8")
    _json(
        evidence / "confirmatory_evidence_manifest.json",
        {
            "exported_files": {
                result.name: {
                    "sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
                    "size_bytes": result.stat().st_size,
                }
            },
            "source_artifact_sha256": {
                name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in sorted(source_paths.items())
            },
        },
    )
    monkeypatch.setattr(
        release,
        "export_confirmatory_evidence",
        lambda _project, _run, destination: shutil.copytree(
            evidence,
            destination,
        ),
    )

    release._validate_confirmatory_export_against_run(
        project,
        evidence,
        confirmatory,
    )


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
        lambda *args, **kwargs: _release_code_identity_fixture(),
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
    assert release.EXECUTION_INPUT_AUDIT_PATH in names
    assert "provenance/dual_provenance_manifest.json" in names
    assert "code/tests/test_example.py" not in names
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
    for name in release.PUBLIC_PRIMARY_RECONCILIATION_FILES:
        assert (
            "historical_corrected/scenarios/primary_seed_202604/"
            f"generation_reconciliation/{name}"
        ) in names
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
        assert inventory["code_commit"] == "4" * 40
        assert inventory["public_commit"] == "4" * 40
        assert inventory["execution_commit"] == "4" * 40
        assert inventory["execution_git_tree"] == "5" * 40
        assert (
            inventory["post_execution_change_audit"]["status"] == "PASS"
        )
        assert set(inventory["derived_tool_sha256"]) == set(
            release.DERIVED_TOOL_PATHS
        )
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
        execution_input_audit = json.loads(
            archive.read(release.EXECUTION_INPUT_AUDIT_PATH)
        )
        execution_input_audit_sha256 = hashlib.sha256(
            archive.read(release.EXECUTION_INPUT_AUDIT_PATH)
        ).hexdigest()
        release_manifest = json.loads(
            archive.read("release_manifest.json")
        )
        transform_manifest = json.loads(
            archive.read(release.RELEASE_TRANSFORM_MANIFEST_PATH)
        )
        audit_transform = next(
            record
            for record in transform_manifest["records"]
            if record["archive_path"]
            == release.EXECUTION_INPUT_AUDIT_PATH
        )
        assert (
            release_manifest["files"][
                release.EXECUTION_INPUT_AUDIT_PATH
            ]["sha256"]
            == execution_input_audit_sha256
        )
        assert (
            release_manifest["metadata"][
                "execution_input_audit_private_source_sha256"
            ]
            == audit_transform["private_source_sha256"]
        )
        assert (
            audit_transform["public_sha256"]
            == execution_input_audit_sha256
        )
        assert execution_input_audit == (
            _release_code_identity_fixture()["execution_input_audit"]
        )
        assert (
            execution_input_audit[
                "external_input_paths_or_content_included_in_audit"
            ]
            is False
        )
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
