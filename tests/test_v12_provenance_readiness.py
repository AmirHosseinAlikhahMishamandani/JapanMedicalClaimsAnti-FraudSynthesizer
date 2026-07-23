from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from japan_claims_anti_fraud.config import FraudConfig, GenerationConfig, MLConfig, ValidationConfig
from japan_claims_anti_fraud.pipeline import (
    PipelineConfig,
    _new_performance_report,
    _write_upstream_fraud_gate,
    _write_validation_scope_evidence,
    run_pipeline,
)
from japan_claims_anti_fraud.validation.readiness import (
    OBSERVATION_WINDOW_AUDIT_KEYS,
    OBSERVATION_WINDOW_BOUNDARY_SEMANTICS,
    _fraud_plan_checks,
    _observation_window_checks,
    _validation_scope_checks,
    _write_dataset_card,
    model_beats_dummy_from_outputs,
)
from japan_claims_anti_fraud.validation.reference_fidelity_runner import (
    _apply_fidelity_thresholds,
    _metric_row,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_observation_window_evidence(
    root: Path,
    *,
    model_dir_name: str = "model",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    GenerationConfig(
        n_patients=10,
        n_episodes=20,
        start_date="2024-04-01",
        end_date="2025-03-31",
        output_dir=root / "published",
    ).to_yaml(root / "generation_config.yaml")
    pd.DataFrame(
        {"claim_date": ["2024-04-01", "2024-10-01", "2025-03-31"]}
    ).to_csv(root / "feature_mart_claim_level.csv", index=False)
    fraud_dir = root / "fraud_injected"
    fraud_dir.mkdir()
    (fraud_dir / "fraud_prevalence_reconciliation.json").write_text(
        json.dumps(
            {
                "observation_window_audit": {
                    "configured_start_date": "2024-04-01",
                    "configured_end_date": "2025-03-31",
                    "clean_observed_start_date": "2024-04-01",
                    "clean_observed_end_date": "2025-03-31",
                    "final_claim_date_min": "2024-04-01",
                    "final_claim_date_max": "2025-03-31",
                    "out_of_window_counts": {
                        key: 0 for key in OBSERVATION_WINDOW_AUDIT_KEYS
                    },
                    "status": "PASS",
                    "boundary_semantics": OBSERVATION_WINDOW_BOUNDARY_SEMANTICS,
                }
            }
        ),
        encoding="utf-8",
    )
    model_dir = root / model_dir_name
    model_dir.mkdir()
    (model_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "boundaries": {
                    "train_end": "2024-09-30",
                    "calibration_start": "2024-10-02",
                    "calibration_end": "2024-12-31",
                    "final_test_start": "2025-01-02",
                    "final_test_end": "2025-03-31",
                }
            }
        ),
        encoding="utf-8",
    )
    return model_dir


def _observation_check_statuses(
    run_dir: Path,
    source_root: Path,
    model_dir: Path,
) -> dict[str, str]:
    checks: list[dict[str, object]] = []
    _observation_window_checks(
        run_dir,
        checks,
        "manuscript",
        source_evidence_root=source_root,
        ml_dirs=[model_dir],
    )
    return {str(row["check"]): str(row["status"]) for row in checks}


@pytest.mark.parametrize(
    "model_dir_name",
    ["model", "marginal_generator_baseline"],
)
def test_manuscript_observation_window_evidence_reconciles_for_all_model_paths(
    tmp_path,
    model_dir_name,
):
    source = tmp_path / "source"
    model_dir = _write_observation_window_evidence(
        source,
        model_dir_name=model_dir_name,
    )
    run_dir = source if model_dir_name == "model" else tmp_path / "comparator-readiness"
    run_dir.mkdir(exist_ok=True)
    statuses = _observation_check_statuses(run_dir, source, model_dir)

    assert statuses["observation_config_and_feature_mart_exist"] == "PASS"
    assert statuses["feature_mart_dates_within_generation_window"] == "PASS"
    assert statuses["fraud_observation_window_audit_reconciles"] == "PASS"
    assert (
        statuses[f"ml_final_test_within_observation_window:{model_dir_name}"]
        == "PASS"
    )


@pytest.mark.parametrize(
    ("tamper", "expected_failed_check"),
    [
        ("missing_count_key", "fraud_observation_window_audit_reconciles"),
        ("missing_boundary_semantics", "fraud_observation_window_audit_reconciles"),
        ("wrong_boundary_semantics", "fraud_observation_window_audit_reconciles"),
        ("clean_start_mismatch", "fraud_observation_window_audit_reconciles"),
        ("final_max_mismatch", "fraud_observation_window_audit_reconciles"),
        ("truncated_final_test", "ml_final_test_within_observation_window:model"),
        ("incomplete_split", "ml_final_test_within_observation_window:model"),
        ("reversed_split", "ml_final_test_within_observation_window:model"),
        ("train_before_observed_start", "ml_final_test_within_observation_window:model"),
    ],
)
def test_manuscript_observation_window_evidence_fails_closed(
    tmp_path,
    tamper,
    expected_failed_check,
):
    model_dir = _write_observation_window_evidence(tmp_path)
    prevalence_path = (
        tmp_path
        / "fraud_injected"
        / "fraud_prevalence_reconciliation.json"
    )
    prevalence = json.loads(prevalence_path.read_text(encoding="utf-8"))
    audit = prevalence["observation_window_audit"]
    if tamper == "missing_count_key":
        audit["out_of_window_counts"].pop("claims.claim_date")
    elif tamper == "missing_boundary_semantics":
        audit.pop("boundary_semantics")
    elif tamper == "wrong_boundary_semantics":
        audit["boundary_semantics"] = "Some other nonempty interpretation."
    elif tamper == "clean_start_mismatch":
        audit["clean_observed_start_date"] = "2024-04-02"
    elif tamper == "final_max_mismatch":
        audit["final_claim_date_max"] = "2025-03-30"
    elif tamper == "truncated_final_test":
        (model_dir / "split_manifest.json").write_text(
            json.dumps(
                {
                    "boundaries": {
                        "train_end": "2024-09-30",
                        "calibration_start": "2024-10-02",
                        "calibration_end": "2024-12-31",
                        "final_test_start": "2025-01-02",
                        "final_test_end": "2025-03-30",
                    }
                }
            ),
            encoding="utf-8",
        )
    elif tamper == "incomplete_split":
        (model_dir / "split_manifest.json").write_text(
            json.dumps({"boundaries": {"final_test_end": "2025-03-31"}}),
            encoding="utf-8",
        )
    elif tamper == "reversed_split":
        (model_dir / "split_manifest.json").write_text(
            json.dumps(
                {
                    "boundaries": {
                        "train_end": "2024-09-30",
                        "calibration_start": "2024-10-02",
                        "calibration_end": "2025-01-10",
                        "final_test_start": "2025-01-02",
                        "final_test_end": "2025-03-31",
                    }
                }
            ),
            encoding="utf-8",
        )
    else:
        audit["clean_observed_start_date"] = "2024-04-10"
        audit["final_claim_date_min"] = "2024-04-10"
        pd.DataFrame(
            {"claim_date": ["2024-04-10", "2024-10-01", "2025-03-31"]}
        ).to_csv(tmp_path / "feature_mart_claim_level.csv", index=False)
        (model_dir / "split_manifest.json").write_text(
            json.dumps(
                {
                    "boundaries": {
                        "train_end": "2024-04-05",
                        "calibration_start": "2024-10-02",
                        "calibration_end": "2024-12-31",
                        "final_test_start": "2025-01-02",
                        "final_test_end": "2025-03-31",
                    }
                }
            ),
            encoding="utf-8",
        )
    prevalence_path.write_text(json.dumps(prevalence), encoding="utf-8")

    statuses = _observation_check_statuses(tmp_path, tmp_path, model_dir)
    assert statuses[expected_failed_check] == "FAIL"


@pytest.mark.requires_reference_data
def test_pipeline_persists_resolved_configs_and_canonical_publication_path(tmp_path):
    staging = tmp_path / "ephemeral-staging"
    canonical = tmp_path / "published" / "primary"
    ml_config = MLConfig(random_seed=777, dummy_pr_auc_margin=0.02)
    validation_config = ValidationConfig(
        fidelity_thresholds={
            **ValidationConfig().fidelity_thresholds,
            "patient_age_distribution": {
                "js_divergence_warn": 0.12,
                "js_divergence_fail": 0.24,
            }
        }
    )

    output = run_pipeline(
        n_patients=30,
        n_episodes=60,
        output_dir=staging,
        canonical_output_dir=canonical,
        seed=9091,
        project_root=PROJECT_ROOT,
        fast_test_mode=True,
        max_providers=100,
        max_actions=500,
        max_drugs=500,
        write_parquet=False,
        write_inventory=False,
        ml_config=ml_config,
        validation_config=validation_config,
    )

    assert output == staging
    assert MLConfig.from_yaml(output / "ml_config.yaml") == ml_config
    assert ValidationConfig.from_yaml(output / "validation_config.yaml") == validation_config
    assert GenerationConfig.from_yaml(output / "generation_config.yaml").output_dir == canonical
    lineage = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert lineage["canonical_published_output_dir"] == str(canonical)
    for name, digest in lineage["resolved_config_sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    for scope, name in [
        ("clean", "clean_row_inventory.json"),
        ("injected", "injected_row_inventory.json"),
    ]:
        inventory = json.loads((output / name).read_text(encoding="utf-8"))
        assert inventory["scope"] == scope
        assert inventory["tables"]
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == lineage[
            "row_inventory_sha256"
        ][scope]
    clean_manifest = json.loads(
        (output / "validation_clean" / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    injected_manifest = json.loads(
        (output / "validation_injected" / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    assert clean_manifest["target_dir"] == str(canonical / "clean")
    assert injected_manifest["target_dir"] == str(canonical / "fraud_injected")


def test_validation_config_nested_thresholds_round_trip_and_drive_fidelity(tmp_path):
    config = ValidationConfig(
        fidelity_thresholds={
            **ValidationConfig().fidelity_thresholds,
            "patient_age_distribution": {
                "js_divergence_warn": 0.001,
                "js_divergence_fail": 0.002,
            }
        }
    )
    path = tmp_path / "validation.yaml"
    config.to_yaml(path)
    assert ValidationConfig.from_yaml(path) == config

    direct = _metric_row("patient_age_distribution", "js_divergence", 0.0015)
    report = _apply_fidelity_thresholds(
        pd.DataFrame([direct]),
        patient_count=2_000,
        validation_config=config,
    )
    assert report.iloc[0]["status"] == "WARN"
    assert report.iloc[0]["validation_profile_version"] == config.profile_version
    assert len(str(report.iloc[0]["validation_config_sha256"])) == 64


def test_manuscript_generation_shape_uses_manuscript_performance_profile(tmp_path):
    report = _new_performance_report(
        PipelineConfig(
            project_root=tmp_path,
            n_patients=50_000,
            n_episodes=150_000,
            fast_test_mode=False,
        )
    )
    assert report["profile"] == "manuscript"


def test_v12_dummy_gate_applies_configured_one_point_margin(tmp_path):
    (tmp_path / "experiment_manifest.json").write_text(
        json.dumps(
            {
                "protocol_version": "v12_frozen_temporal",
                "experiment_mode": "manuscript",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "resolved_ml_config.json").write_text(
        json.dumps(MLConfig(dummy_pr_auc_margin=0.01).to_dict()),
        encoding="utf-8",
    )
    summary = pd.DataFrame(
        [
            {"model": "DummyClassifier", "mean_pr_auc": 0.10, "selection_mean": 1.0},
            {"model": "LogisticRegression", "mean_pr_auc": 0.105, "selection_mean": 99.0},
        ]
    )
    summary.to_csv(tmp_path / "nested_cv_summary.csv", index=False)
    assert model_beats_dummy_from_outputs(tmp_path)["status"] == "FAIL"
    summary.loc[summary["model"].eq("LogisticRegression"), "mean_pr_auc"] = 0.111
    summary.to_csv(tmp_path / "nested_cv_summary.csv", index=False)
    result = model_beats_dummy_from_outputs(tmp_path)
    assert result["status"] == "PASS"
    assert "required_margin=0.01" in str(result["details"])


def test_explained_reconciled_shortfall_above_minima_is_not_hard_failure(tmp_path):
    FraudConfig(
        fraud_types=["duplicate_billing"],
        minimum_fraud_labels=100,
        minimum_fraud_labels_per_type=100,
        experiment_mode="manuscript",
    ).to_yaml(tmp_path / "fraud_config.yaml")
    pd.DataFrame(
        [
            {
                "fraud_type": "duplicate_billing",
                "requested_count": 120,
                "planned_count": 110,
                "actual_label_count": 100,
                "skip_reason": "candidate_limited",
                "actual_shortfall_reason": "mutation_validation_or_label_guardrail",
                "reconciliation_status": "PASS",
            }
        ]
    ).to_csv(tmp_path / "fraud_injection_plan.csv", index=False)
    mutation_ids = [f"M{index:03d}" for index in range(100)]
    pd.DataFrame({"mutation_id": mutation_ids}).to_csv(tmp_path / "fraud_labels.csv", index=False)
    pd.DataFrame({"mutation_id": mutation_ids}).to_csv(
        tmp_path / "fraud_mutation_audit.csv", index=False
    )

    checks: list[dict[str, object]] = []
    _fraud_plan_checks(tmp_path, checks, "manuscript")
    plan_check = next(row for row in checks if row["check"] == "fraud_actual_counts_meet_plan")
    minimum_check = next(
        row
        for row in checks
        if row["check"] == "fraud_explained_shortfalls_meet_configured_minima"
    )
    assert plan_check["status"] == "WARN"
    assert minimum_check["status"] == "PASS"


def test_scope_gate_uses_staging_reports_and_separate_source_evidence_root(tmp_path):
    source = tmp_path / "published-generation"
    staging = tmp_path / "readiness-staging"
    clean = source / "clean"
    injected = source / "fraud_injected"
    clean_validation = source / "validation_clean"
    injected_validation = source / "validation_injected"
    for directory in [clean, injected, clean_validation, injected_validation, staging]:
        directory.mkdir(parents=True, exist_ok=True)

    core_tables = [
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
    for directory in [clean, injected]:
        for name in core_tables:
            pd.DataFrame({"id": [1]}).to_csv(directory / name, index=False)

    plan = pd.DataFrame(
        [
            {
                "fraud_type": "duplicate_billing",
                "requested_count": 1,
                "planned_count": 1,
                "actual_label_count": 1,
                "successful_mutation_event_count": 1,
                "skip_reason": "",
                "actual_shortfall_reason": "",
                "reconciliation_status": "PASS",
            }
        ]
    )
    plan.to_csv(injected / "fraud_injection_plan.csv", index=False)
    pd.DataFrame({"mutation_id": ["M1"], "fraud_type": ["duplicate_billing"]}).to_csv(
        injected / "fraud_labels.csv", index=False
    )
    pd.DataFrame({"mutation_id": ["M1"]}).to_csv(
        injected / "fraud_mutation_audit.csv", index=False
    )
    pd.DataFrame({"fraud_mechanism": ["duplicate_billing"]}).to_csv(
        injected / "fraud_mechanism_reconciliation.csv", index=False
    )
    (injected / "fraud_prevalence_reconciliation.json").write_text(
        json.dumps(
            {
                "label_row_count": 1,
                "mutation_audit_row_count": 1,
                "successful_mutation_event_count": 1,
            }
        ),
        encoding="utf-8",
    )
    fraud_config = FraudConfig(fraud_types=["duplicate_billing"])
    fraud_config.to_yaml(source / "fraud_config.yaml")
    upstream = _write_upstream_fraud_gate(
        output_dir=source,
        target_dir=injected,
        fraud_config=fraud_config,
    )

    validation_config = ValidationConfig()
    validation_config.to_yaml(source / "validation_config.yaml")
    fidelity = _apply_fidelity_thresholds(
        pd.DataFrame([_metric_row("patient_age_distribution", "js_divergence", 0.01)]),
        patient_count=2_000,
        validation_config=validation_config,
    )
    for directory, dataset_kind in [
        (clean_validation, "clean"),
        (injected_validation, "fraud_injected"),
    ]:
        pd.DataFrame([{"status": "PASS"}]).to_csv(
            directory / "validation_report.csv", index=False
        )
        (directory / "dataset_manifest.json").write_text(
            json.dumps({"validation_status": "PASS"}), encoding="utf-8"
        )
        (directory / "validation_report_v2.json").write_text(
            json.dumps({"validation_status": "PASS", "dataset_kind": dataset_kind}),
            encoding="utf-8",
        )
        pd.DataFrame(
            [{"family": "structural", "status": "PASS", "severity": "low"}]
        ).to_csv(directory / "validation_report_v2.csv", index=False)
        fidelity.to_csv(directory / "reference_fidelity_report.csv", index=False)
        pd.DataFrame([{"metric": "informational", "value": 0, "status": "PASS"}]).to_csv(
            directory / "privacy_report.csv", index=False
        )

    _write_validation_scope_evidence(
        output_dir=source,
        clean_target_dir=clean,
        clean_validation_dir=clean_validation,
        injected_target_dir=injected,
        injected_validation_dir=injected_validation,
        validation_config=validation_config,
        injection_enabled=True,
        upstream_fraud_gate=upstream,
    )
    for name in [
        "validation_scope_manifest.json",
        "validation_scope_gate.json",
        "validation_config.yaml",
    ]:
        shutil.copy2(source / name, staging / name)
    shutil.copytree(clean_validation, staging / "validation_clean")
    shutil.copytree(injected_validation, staging / "validation_injected")

    checks: list[dict[str, object]] = []
    assert _validation_scope_checks(
        staging,
        checks,
        "smoke",
        source_evidence_root=source,
    )
    assert all(
        row["status"] == "PASS"
        for row in checks
        if row["check"].startswith("validation_scope_report_hashes:")
        or row["check"].startswith("validation_scope_source_hashes_and_rows:")
    )
    assert next(
        row for row in checks if row["check"] == "validation_scope_gate_recomputes_from_both_scopes"
    )["status"] == "PASS"

    with (staging / "validation_clean" / "validation_report_v2.csv").open("a", encoding="utf-8") as handle:
        handle.write("tamper\n")
    tampered_checks: list[dict[str, object]] = []
    _validation_scope_checks(
        staging,
        tampered_checks,
        "smoke",
        source_evidence_root=source,
    )
    assert next(
        row
        for row in tampered_checks
        if row["check"] == "validation_scope_report_hashes:clean"
    )["status"] == "FAIL"


def test_dataset_card_reads_source_bound_clean_and_injected_tables(tmp_path):
    source = tmp_path / "generate"
    readiness = tmp_path / "readiness"
    (source / "clean").mkdir(parents=True)
    (source / "fraud_injected").mkdir()
    readiness.mkdir()
    table_names = [
        "patients",
        "providers",
        "episodes",
        "claims",
        "claim_diagnoses",
        "claim_procedures",
        "claim_drugs",
        "claim_dpc",
    ]
    for name in table_names:
        pd.DataFrame({"id": [1]}).to_csv(source / "clean" / f"{name}.csv", index=False)
        pd.DataFrame({"id": [1, 2]}).to_csv(
            source / "fraud_injected" / f"{name}.csv", index=False
        )
    pd.DataFrame(
        {"fraud_type": ["duplicate_billing", "duplicate_billing"]}
    ).to_csv(source / "fraud_injected" / "fraud_labels.csv", index=False)
    (source / "manifest.json").write_text('{"run_id": "run-1"}', encoding="utf-8")

    _write_dataset_card(
        readiness,
        {"readiness_status": "PASS"},
        source_evidence_root=source,
        mode="manuscript",
    )

    card = json.loads((readiness / "dataset_card.json").read_text(encoding="utf-8"))
    assert card["clean_schema_row_counts"]["claims"] == 1
    assert card["injected_schema_row_counts"]["claims"] == 2
    assert card["synthetic_schema_row_counts"]["claims"] == 2
    assert card["synthetic_schema_row_count_scope"] == "fraud_injected_modeled_dataset"
    assert card["fraud_type_counts"] == {"duplicate_billing": 2}
    assert len(card["source_manifest_sha256"]) == 64


def test_manuscript_dataset_card_rejects_empty_staging_only_inventory(tmp_path):
    source = tmp_path / "generate"
    readiness = tmp_path / "readiness"
    source.mkdir()
    readiness.mkdir()

    with pytest.raises(ValueError, match="requires nonempty source-bound"):
        _write_dataset_card(
            readiness,
            {"readiness_status": "PASS"},
            source_evidence_root=source,
            mode="manuscript",
        )
