import json
import hashlib

import pandas as pd
import pytest

from japan_claims_anti_fraud.experiments.aggregate_revision import (
    IncompleteSeedSetError,
    MULTI_SEED_EXCLUSION_COLUMNS,
    aggregate_primary_seed_results,
    validate_aggregate_artifacts,
    validate_aggregate_source_hashes,
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hashes(path):
    return {
        item.relative_to(path).as_posix(): _sha(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _refresh_stage_checkpoint(scenario, stage):
    checkpoint_path = scenario / "checkpoints" / f"{stage}.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["output_hashes"] = _tree_hashes(scenario / stage)
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    completion_path = scenario / "scenario_completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["stage_checkpoint_sha256"][stage] = _sha(checkpoint_path)
    completion_path.write_text(json.dumps(completion), encoding="utf-8")


def _refresh_generate_checkpoint(scenario):
    _refresh_stage_checkpoint(scenario, "generate")


def _write_seed(root, ordinal, *, reconciliation_format="json"):
    scenario = root / f"seed_{ordinal}"
    (scenario / "model").mkdir(parents=True)
    (scenario / "generate" / "fraud_injected").mkdir(parents=True)
    (scenario / "generate" / "validation_clean").mkdir()
    (scenario / "generate" / "validation_injected").mkdir()
    (scenario / "features").mkdir()
    (scenario / "report").mkdir()
    (scenario / "readiness").mkdir()
    (scenario / "scenario_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "revision-orchestration-v2",
                "stage_order": ["generate", "features", "model", "report", "readiness"],
                "scenario": {
                    "scenario_id": f"seed_{ordinal}",
                    "seed": ordinal,
                    "n_patients": 10,
                    "n_episodes": 20,
                    "requested_mutation_event_rate": 0.03,
                }
            }
        ),
        encoding="utf-8",
    )
    (scenario / "readiness" / "readiness_report.json").write_text(json.dumps({"readiness_status": "PASS"}), encoding="utf-8")
    pd.DataFrame([{"pr_auc": 0.5 + ordinal / 100, "roc_auc": 0.7, "brier_score": 0.1, "ece": 0.02}]).to_csv(scenario / "model" / "metrics_summary.csv", index=False)
    pd.DataFrame([{"k": 0.01, "precision_at_k": 0.4, "recall_at_k": 0.2, "fraud_amount_recovered_at_k": 1000 + ordinal}]).to_csv(scenario / "model" / "top_k_metrics.csv", index=False)
    pd.DataFrame(
        [
            {"label_level": "mechanism", "label_value": "upcoding", "status": "RUN", "pr_auc": 0.6, "roc_auc": 0.7, "precision_at_1pct": 0.3, "amount_recovered_at_1pct": 500},
            {"label_level": "subtype", "label_value": "higher_cost_same_family", "status": "RUN", "pr_auc": 0.6, "roc_auc": 0.7, "precision_at_1pct": 0.3, "amount_recovered_at_1pct": 500},
        ]
    ).to_csv(scenario / "model" / "per_mechanism_metrics.csv", index=False)
    (scenario / "generate" / "performance_report.json").write_text(json.dumps({"total_runtime_seconds": 10 + ordinal, "peak_memory_mb": 100}), encoding="utf-8")
    (scenario / "generate" / "manifest.json").write_text(
        json.dumps(
            {
                "n_patients": 10,
                "n_episodes": 20,
                "table_rows": {"patients": 10, "episodes": 20, "claims": 100},
                "target_table_rows": {"claims": 103},
            }
        ),
        encoding="utf-8",
    )
    reconciliation = {
        "requested_mutation_event_count": 3,
        "planned_mutation_event_count": 3,
        "successful_mutation_event_count": 3,
        "unique_affected_clean_claim_count": 3,
        "inserted_claim_count": 0,
        "clean_claim_count": 100,
        "final_claim_count": 103,
        "final_unique_labeled_claim_count": 3,
        "final_unique_labeled_claim_prevalence": {
            "numerator": 3,
            "denominator": 103,
            "value": 3 / 103,
        },
        "label_row_count": 3,
        "label_row_rate": {"numerator": 3, "denominator": 103, "value": 3 / 103},
        "affected_provider_count": 2,
        "final_provider_count": 10,
        "provider_level_prevalence": {"numerator": 2, "denominator": 10, "value": 0.2},
    }
    if reconciliation_format == "json":
        (scenario / "generate" / "fraud_injected" / "fraud_prevalence_reconciliation.json").write_text(
            json.dumps(reconciliation), encoding="utf-8"
        )
    else:
        pd.DataFrame([{key: value for key, value in reconciliation.items() if not isinstance(value, dict)}]).to_csv(
            scenario / "generate" / "fraud_injected" / "fraud_prevalence_reconciliation.csv",
            index=False,
        )
    accounting = {
        "fraud_mechanism": "upcoding",
        "fraud_subtype": "higher_cost_same_family",
        "requested_count": 3,
        "eligible_count": 50,
        "planned_count": 3,
        "skipped_count": 0,
        "attempted_mutation_count": 3,
        "successful_mutation_event_count": 3,
        "failed_mutation_count": 0,
        "inserted_claim_count": 0,
        "unique_affected_claim_count": 3,
        "unique_affected_patient_count": 3,
        "unique_affected_provider_count": 2,
        "final_label_row_count": 3,
        "independently_recomputed_delta_points": 100 + ordinal,
        "independently_recomputed_delta_yen": 1000 + ordinal,
        "reconciliation_status": "PASS",
    }
    pd.DataFrame([{key: value for key, value in accounting.items() if key != "fraud_subtype"}]).to_csv(
        scenario / "generate" / "fraud_injected" / "fraud_mechanism_reconciliation.csv",
        index=False,
    )
    pd.DataFrame([accounting]).to_csv(
        scenario / "generate" / "fraud_injected" / "fraud_subtype_reconciliation.csv",
        index=False,
    )
    for scope, value in [("validation_clean", 0.01), ("validation_injected", 0.02)]:
        pd.DataFrame(
            [
                {
                    "dimension": "patient_age",
                    "metric": "js_divergence",
                    "value": value,
                    "status": "PASS",
                    "threshold": "warn>=0.1;fail>=0.2",
                    "reference_source": "test reference",
                }
            ]
        ).to_csv(
            scenario / "generate" / scope / "reference_fidelity_report.csv",
            index=False,
        )
    checkpoints = scenario / "checkpoints"
    checkpoints.mkdir()
    model = scenario / "model"
    remediation_audit_path = model / "episode_semantics_remediation_audit.csv"
    pd.DataFrame(
        columns=["claim_id", "source_claim_id", "status"]
    ).to_csv(remediation_audit_path, index=False)
    remediation_summary_path = (
        model / "episode_semantics_remediation_summary.json"
    )
    remediation_summary_path.write_text(
        json.dumps(
            {
                "schema_version": "episode-semantics-remediation-summary-v1",
                "status": "PASS",
                "target_or_evaluation_labels_used": False,
                "row_count": 0,
                "raw_private_audit_sha256": _sha(remediation_audit_path),
                "row_level_identifiers_in_public_summary": False,
            }
        ),
        encoding="utf-8",
    )
    artifact_paths = {
        "final_feature_contract_sha256": (
            model / "final_feature_contract_audit.json"
        ),
        "model_categorical_value_provenance_sha256": (
            model / "model_categorical_value_provenance.csv"
        ),
        "clean_vs_injected_categorical_vocabulary_sha256": (
            model / "clean_vs_injected_categorical_vocabulary.csv"
        ),
        "fraud_created_model_value_audit_sha256": (
            model / "fraud_created_model_value_audit.csv"
        ),
        "episode_semantics_remediation_audit_sha256": (
            remediation_audit_path
        ),
        "episode_semantics_remediation_summary_sha256": (
            remediation_summary_path
        ),
        "fitted_transformed_feature_audit_sha256": (
            model / "fitted_transformed_feature_audit.csv"
        ),
        "fitted_transformed_feature_contract_sha256": (
            model / "fitted_transformed_feature_contract.json"
        ),
    }
    artifact_paths["final_feature_contract_sha256"].write_text(
        json.dumps(
            {
                "status": "PASS",
                "feature_retention_decision_uses_final_period_labels": False,
                "evaluation_target_column_read_for_contract_decision": False,
                "episode_semantics_remediation": {
                    "status": "PASS",
                    "target_or_evaluation_labels_used": False,
                    "raw_private_audit_sha256": _sha(remediation_audit_path),
                    "public_summary_sha256": _sha(remediation_summary_path),
                },
            }
        ),
        encoding="utf-8",
    )
    for key in [
        "model_categorical_value_provenance_sha256",
        "clean_vs_injected_categorical_vocabulary_sha256",
        "fraud_created_model_value_audit_sha256",
        "fitted_transformed_feature_audit_sha256",
    ]:
        artifact_paths[key].write_text("status\nPASS\n", encoding="utf-8")
    artifact_paths[
        "fitted_transformed_feature_contract_sha256"
    ].write_text(
        json.dumps(
            {
                "status": "PASS",
                "blocked_transformed_feature_count": 0,
                "audit_csv_sha256": _sha(
                    artifact_paths[
                        "fitted_transformed_feature_audit_sha256"
                    ]
                ),
            }
        ),
        encoding="utf-8",
    )
    artifact_hashes = {
        key: _sha(path) for key, path in artifact_paths.items()
    }
    selection_metric = "fraud_amount_recovered_at_1pct"
    selection_metric_unit = "JPY"
    for filename in [
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
    ]:
        pd.DataFrame(
            [
                {
                    "model": "LogisticRegression",
                    "requested_objective": selection_metric,
                    "selection_metric": selection_metric,
                    "selection_metric_unit": selection_metric_unit,
                    "value": 1_000.0,
                    selection_metric: 1_000.0,
                }
            ]
        ).to_csv(model / filename, index=False)
    trial_hashes = {
        "inner_cv_trials_sha256": _sha(model / "inner_cv_trials.csv"),
        "final_model_inner_cv_trials_sha256": _sha(
            model / "final_model_inner_cv_trials.csv"
        ),
    }
    (model / "resolved_ml_config.json").write_text(
        json.dumps(
            {
                "selection_objective": selection_metric,
                "cv_objective": selection_metric,
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "selection_metric": selection_metric,
                "selection_metric_unit": selection_metric_unit,
                selection_metric: 1_000.0,
                "selection_mean": 1_000.0,
            }
        ]
    ).to_csv(model / "model_comparison.csv", index=False)
    pd.DataFrame(
        [
            {
                "ablation_group": "all_features",
                selection_metric: 1_000.0,
            }
        ]
    ).to_csv(model / "ablation_metrics.csv", index=False)
    (model / "frozen_policy.json").write_text(
        json.dumps(
            {
                **artifact_hashes,
                "input_fingerprints": {
                    **artifact_hashes,
                    **trial_hashes,
                },
                "selection_metric": selection_metric,
                "selection_metric_unit": selection_metric_unit,
            }
        ),
        encoding="utf-8",
    )
    access = {
        "access_count": 1,
        "access_limit": 1,
        "status": "FINAL_TEST_EVALUATED_ONCE",
        "evaluation_completed_at": "2026-01-01T00:00:00+00:00",
    }
    access.update(
        {
            key: artifact_hashes[key]
            for key in [
                "final_feature_contract_sha256",
                "episode_semantics_remediation_audit_sha256",
                "episode_semantics_remediation_summary_sha256",
                "fitted_transformed_feature_audit_sha256",
                "fitted_transformed_feature_contract_sha256",
            ]
        }
    )
    access_path = scenario / "model" / "final_test_access.json"
    access_path.write_text(json.dumps(access), encoding="utf-8")
    durable_ledger = checkpoints / "final_test_access.json"
    durable_ledger.write_bytes(access_path.read_bytes())
    (scenario / "model" / "experiment_manifest.json").write_text(
        json.dumps(
            {
                **artifact_hashes,
                **trial_hashes,
                "final_test_access_sha256": _sha(access_path),
                "durable_final_test_ledger_sha256": _sha(durable_ledger),
                "selection_metric": selection_metric,
                "selection_metric_unit": selection_metric_unit,
            }
        ),
        encoding="utf-8",
    )
    (scenario / "features" / "artifact.txt").write_text("features", encoding="utf-8")
    (scenario / "report" / "artifact.txt").write_text("report", encoding="utf-8")
    checkpoint_hashes = {}
    for stage in ["generate", "features", "model", "report", "readiness"]:
        checkpoint_path = checkpoints / f"{stage}.json"
        checkpoint_path.write_text(
            json.dumps(
                {
                    "status": "COMPLETE",
                    "runtime_seconds": 1.0,
                    "process_lifetime_peak_memory_mb_at_stage_end": 100.0,
                    "output_hashes": _tree_hashes(scenario / stage),
                }
            ),
            encoding="utf-8",
        )
        checkpoint_hashes[stage] = _sha(checkpoint_path)
    (scenario / "scenario_completion.json").write_text(
        json.dumps(
            {
                "scenario_id": f"seed_{ordinal}",
                "status": "COMPLETE",
                "stage_count": 5,
                "stages": ["generate", "features", "model", "report", "readiness"],
                "stage_checkpoint_sha256": checkpoint_hashes,
                "process_lifetime_peak_memory_mb": 100.0,
                "peak_memory_measurement_scope": "fresh-process scenario high-water after every stage",
            }
        ),
        encoding="utf-8",
    )
    return scenario


def test_multi_seed_aggregate_requires_and_summarizes_five_complete_seeds(tmp_path):
    seeds = [_write_seed(tmp_path, ordinal) for ordinal in range(1, 6)]
    output = tmp_path / "aggregate"
    manifest = aggregate_primary_seed_results(seeds, output)

    assert manifest["status"] == "COMPLETE"
    assert manifest["included_seed_count"] == 5
    summary = pd.read_csv(output / "multi_seed_summary.csv").set_index("metric")
    assert summary.loc["pr_auc", "n_seeds"] == 5
    assert summary.loc["pr_auc", "standard_deviation"] > 0
    values = pd.read_csv(output / "multi_seed_values.csv")
    assert values["final_unique_labeled_claim_prevalence"].notna().all()
    assert values["provider_level_prevalence"].eq(0.2).all()
    composition = pd.read_csv(output / "multi_seed_fraud_mechanism_summary.csv")
    delta = composition[
        composition["metric"].eq("independently_recomputed_delta_yen")
    ].iloc[0]
    assert delta["n_seeds"] == 5
    assert delta["standard_deviation"] > 0
    exclusions = pd.read_csv(output / "multi_seed_exclusions.csv")
    assert exclusions.empty
    assert tuple(exclusions.columns) == MULTI_SEED_EXCLUSION_COLUMNS


def test_multi_seed_aggregate_rejects_duplicate_generation_seed(tmp_path):
    seeds = [_write_seed(tmp_path, ordinal) for ordinal in range(1, 5)]
    seeds.append(seeds[0])

    with pytest.raises(IncompleteSeedSetError, match="included 4 and excluded 1"):
        aggregate_primary_seed_results(seeds, tmp_path / "aggregate")

    exclusions = pd.read_csv(tmp_path / "aggregate" / "multi_seed_exclusions.csv")
    assert exclusions.iloc[0]["status"] == "EXCLUDED_NONINDEPENDENT_DUPLICATE"
    assert "generation seed 1 is duplicated" in exclusions.iloc[0]["scientific_reason"]


def test_multi_seed_aggregate_requires_exact_one_percent_row(tmp_path):
    seeds = [_write_seed(tmp_path, ordinal) for ordinal in range(1, 6)]
    topk_path = seeds[-1] / "model" / "top_k_metrics.csv"
    topk = pd.read_csv(topk_path)
    topk["k"] = 0.02
    topk.to_csv(topk_path, index=False)
    _refresh_stage_checkpoint(seeds[-1], "model")

    with pytest.raises(IncompleteSeedSetError, match="included 4 and excluded 1"):
        aggregate_primary_seed_results(seeds, tmp_path / "aggregate")

    exclusions = pd.read_csv(tmp_path / "aggregate" / "multi_seed_exclusions.csv")
    assert "exactly one k=0.01 row" in exclusions.iloc[0]["scientific_reason"]


def test_fidelity_aggregation_keys_include_dimension(tmp_path):
    seeds = [_write_seed(tmp_path, ordinal) for ordinal in range(1, 6)]
    for seed in seeds:
        for scope, offset in [("validation_clean", 0.0), ("validation_injected", 0.1)]:
            pd.DataFrame(
                [
                    {"dimension": "patient_age", "metric": "js_divergence", "value": 0.01 + offset, "status": "PASS"},
                    {"dimension": "drug_class", "metric": "js_divergence", "value": 0.02 + offset, "status": "PASS"},
                ]
            ).to_csv(
                seed / "generate" / scope / "reference_fidelity_report.csv",
                index=False,
            )
        _refresh_generate_checkpoint(seed)

    aggregate_primary_seed_results(seeds, tmp_path / "aggregate")
    values = pd.read_csv(tmp_path / "aggregate" / "multi_seed_values.csv")
    assert values["clean_fidelity_patient_age__js_divergence"].eq(0.01).all()
    assert values["clean_fidelity_drug_class__js_divergence"].eq(0.02).all()
    assert values["injected_fidelity_patient_age__js_divergence"].eq(0.11).all()
    assert values["injected_fidelity_drug_class__js_divergence"].eq(0.12).all()
    long_values = pd.read_csv(tmp_path / "aggregate" / "multi_seed_fidelity_values.csv")
    assert set(long_values["validation_scope"]) == {"clean", "injected"}
    assert set(long_values["dataset_kind"]) == {"clean", "fraud_injected"}
    assert {
        "scenario_id", "seed", "validation_scope", "dataset_kind", "dimension",
        "metric", "value", "status", "threshold", "reference_source",
        "source_report_path", "source_report_sha256",
    }.issubset(long_values.columns)
    summary = pd.read_csv(tmp_path / "aggregate" / "multi_seed_fidelity_summary.csv")
    assert summary["n_seeds"].eq(5).all()
    assert {"std", "ci_low", "ci_high", "warn_seed_count", "fail_seed_count"}.issubset(summary.columns)


def test_aggregate_reuse_rejects_changed_scenario_completion(tmp_path):
    seeds = [_write_seed(tmp_path, ordinal) for ordinal in range(1, 6)]
    manifest = aggregate_primary_seed_results(seeds, tmp_path / "aggregate")
    validate_aggregate_source_hashes(manifest, seeds)

    completion_path = seeds[0] / "scenario_completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["completed_at"] = "changed-after-aggregation"
    completion_path.write_text(json.dumps(completion), encoding="utf-8")

    with pytest.raises(ValueError, match="stale or incomplete"):
        validate_aggregate_source_hashes(manifest, seeds)


def test_multi_seed_aggregate_rejects_scale_mismatch(tmp_path):
    seeds = [_write_seed(tmp_path, ordinal) for ordinal in range(1, 6)]
    manifest_path = seeds[-1] / "generate" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["table_rows"]["patients"] = 9
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _refresh_generate_checkpoint(seeds[-1])

    with pytest.raises(IncompleteSeedSetError, match="included 4 and excluded 1"):
        aggregate_primary_seed_results(seeds, tmp_path / "aggregate")
    exclusions = pd.read_csv(tmp_path / "aggregate" / "multi_seed_exclusions.csv")
    assert "Scenario scale does not reconcile exactly" in exclusions.iloc[0]["scientific_reason"]


def test_aggregate_artifact_reuse_rejects_tampered_summary(tmp_path):
    seeds = [_write_seed(tmp_path, ordinal) for ordinal in range(1, 6)]
    aggregate_dir = tmp_path / "aggregate"
    manifest = aggregate_primary_seed_results(seeds, aggregate_dir)
    validate_aggregate_artifacts(manifest, aggregate_dir)
    (aggregate_dir / "multi_seed_summary.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_aggregate_artifacts(manifest, aggregate_dir)
