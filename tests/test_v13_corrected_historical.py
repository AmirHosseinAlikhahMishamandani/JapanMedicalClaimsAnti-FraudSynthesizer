import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from japan_claims_anti_fraud.experiments import aggregate_revision as aggregate


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_revision_experiments.py"
)
SPEC = importlib.util.spec_from_file_location(
    "run_revision_experiments_v13_historical",
    SCRIPT,
)
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def _tree_hashes(path: Path) -> dict[str, str]:
    return {
        item.relative_to(path).as_posix(): _sha(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _write_stage_completion(
    scenario: Path,
    *,
    scenario_id: str | None = None,
) -> None:
    scenario_id = scenario_id or scenario.name
    stages = ["generate", "features", "model", "report", "readiness"]
    checkpoint_hashes: dict[str, str] = {}
    for stage in stages:
        stage_dir = scenario / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = scenario / "checkpoints" / f"{stage}.json"
        _json(
            checkpoint,
            {
                "status": "COMPLETE",
                "stage": stage,
                "scenario_id": scenario_id,
                "runtime_seconds": 1.0,
                "process_lifetime_peak_memory_mb_at_stage_end": 10.0,
                "output_hashes": _tree_hashes(stage_dir),
            },
        )
        checkpoint_hashes[stage] = _sha(checkpoint)
    _json(
        scenario / "scenario_manifest.json",
        {
            "schema_version": "revision-orchestration-v2",
            "stage_order": stages,
            "scenario": {
                "scenario_id": scenario_id,
                "seed": 202604,
                "n_patients": 10,
                "n_episodes": 20,
                "requested_mutation_event_rate": 0.03,
            },
        },
    )
    _json(
        scenario / "scenario_completion.json",
        {
            "scenario_id": scenario_id,
            "status": "COMPLETE",
            "stage_count": len(stages),
            "stages": stages,
            "stage_checkpoint_sha256": checkpoint_hashes,
            "process_lifetime_peak_memory_mb": 10.0,
            "peak_memory_measurement_scope": "test",
        },
    )


def _refresh_stage_completion(scenario: Path, stage: str) -> None:
    checkpoint_path = scenario / "checkpoints" / f"{stage}.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["output_hashes"] = _tree_hashes(scenario / stage)
    _json(checkpoint_path, checkpoint)
    completion_path = scenario / "scenario_completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["stage_checkpoint_sha256"][stage] = _sha(checkpoint_path)
    _json(completion_path, completion)


def _write_bound_feature_contract_model(scenario: Path) -> None:
    model = scenario / "model"
    checkpoints = scenario / "checkpoints"
    remediation_audit_path = (
        model / "episode_semantics_remediation_audit.csv"
    )
    pd.DataFrame(
        columns=["claim_id", "source_claim_id", "status"]
    ).to_csv(remediation_audit_path, index=False)
    remediation_summary_path = (
        model / "episode_semantics_remediation_summary.json"
    )
    _json(
        remediation_summary_path,
        {
            "schema_version": "episode-semantics-remediation-summary-v1",
            "status": "PASS",
            "target_or_evaluation_labels_used": False,
            "row_count": 0,
            "raw_private_audit_sha256": _sha(remediation_audit_path),
            "row_level_identifiers_in_public_summary": False,
        },
    )
    access = {
        "access_count": 1,
        "access_limit": 1,
        "status": "FINAL_TEST_EVALUATED_ONCE",
        "evaluation_completed_at": "2026-07-23T00:00:00+00:00",
    }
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
    _json(
        artifact_paths["final_feature_contract_sha256"],
        {
            "status": "PASS",
            "feature_retention_decision_uses_final_period_labels": False,
            "evaluation_target_column_read_for_contract_decision": False,
            "episode_semantics_remediation": {
                "status": "PASS",
                "target_or_evaluation_labels_used": False,
                "raw_private_audit_sha256": _sha(
                    remediation_audit_path
                ),
                "public_summary_sha256": _sha(
                    remediation_summary_path
                ),
            },
        },
    )
    for key in [
        "model_categorical_value_provenance_sha256",
        "clean_vs_injected_categorical_vocabulary_sha256",
        "fraud_created_model_value_audit_sha256",
        "fitted_transformed_feature_audit_sha256",
    ]:
        artifact_paths[key].write_text("status\nPASS\n", encoding="utf-8")
    transformed_audit_hash = _sha(
        artifact_paths["fitted_transformed_feature_audit_sha256"]
    )
    _json(
        artifact_paths["fitted_transformed_feature_contract_sha256"],
        {
            "status": "PASS",
            "blocked_transformed_feature_count": 0,
            "audit_csv_sha256": transformed_audit_hash,
        },
    )
    artifact_hashes = {
        key: _sha(path) for key, path in artifact_paths.items()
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
    _json(model / "final_test_access.json", access)
    shutil.copy2(
        model / "final_test_access.json",
        checkpoints / "final_test_access.json",
    )
    selection_metric = "fraud_amount_recovered_at_1pct"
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
                    "selection_metric_unit": "JPY",
                    "value": 1_000.0,
                    selection_metric: 1_000.0,
                }
            ]
        ).to_csv(model / filename, index=False)
    trial_hashes = {
        "inner_cv_trials_sha256": _sha(
            model / "inner_cv_trials.csv"
        ),
        "final_model_inner_cv_trials_sha256": _sha(
            model / "final_model_inner_cv_trials.csv"
        ),
    }
    _json(
        model / "frozen_policy.json",
        {
            **artifact_hashes,
            "input_fingerprints": {
                **artifact_hashes,
                **trial_hashes,
            },
            "selection_metric": selection_metric,
            "selection_metric_unit": "JPY",
        },
    )
    _json(
        model / "resolved_ml_config.json",
        {
            "selection_objective": selection_metric,
            "cv_objective": selection_metric,
        },
    )
    pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "selection_metric": selection_metric,
                "selection_metric_unit": "JPY",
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
    _json(
        model / "experiment_manifest.json",
        {
            **artifact_hashes,
            **trial_hashes,
            "final_test_access_sha256": _sha(
                model / "final_test_access.json"
            ),
            "durable_final_test_ledger_sha256": _sha(
                checkpoints / "final_test_access.json"
            ),
            "selection_metric": selection_metric,
            "selection_metric_unit": "JPY",
        },
    )
    _refresh_stage_completion(scenario, "model")


def _write_comparison_model(
    scenario: Path,
    *,
    corrected: bool,
) -> None:
    model = scenario / "model"
    model.mkdir(parents=True, exist_ok=True)
    shift = 0.1 if corrected else 0.0
    family = "LogisticRegression" if corrected else "XGBoost"
    scores = (
        [0.90, 0.20, 0.80, 0.10]
        if corrected
        else [0.90, 0.80, 0.70, 0.10]
    )
    labels = [1, 0, 1, 0]
    comparable_pr_auc = float(average_precision_score(labels, scores))
    pd.DataFrame(
        {
            "y_true": labels,
            "score": scores,
        }
    ).to_csv(model / "calibrated_scores.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": family,
                "pr_auc": (
                    comparable_pr_auc if corrected else 0.60
                ),
                "roc_auc": 0.80 + shift,
                "brier_score": 0.15 - shift / 2,
                "ece": 0.06 - shift / 2,
            }
        ]
    ).to_csv(model / "metrics_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "k": 0.01,
                "precision_at_k": 0.40 + shift,
                "recall_at_k": 0.20 + shift,
                "fraud_amount_recovered_at_k": 1_000.0 + shift * 1_000,
            }
        ]
    ).to_csv(model / "top_k_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": family,
                "selection_metric": "fraud_amount_recovered_at_1pct",
                "selection_mean": 900.0 + shift * 1_000,
            }
        ]
    ).to_csv(model / "model_comparison.csv", index=False)
    pd.DataFrame(
        [
            {
                "label_level": "mechanism",
                "label_value": "upcoding",
                "status": "RUN",
                "pr_auc": 0.50 + shift,
                "roc_auc": 0.70 + shift,
                "precision_at_1pct": 0.30 + shift,
                "amount_recovered_at_1pct": 500.0 + shift * 1_000,
            },
            {
                "label_level": "subtype",
                "label_value": "higher_cost_same_family",
                "status": "RUN",
                "pr_auc": 0.99,
                "roc_auc": 0.99,
                "precision_at_1pct": 0.99,
                "amount_recovered_at_1pct": 9_999.0,
            },
        ]
    ).to_csv(model / "per_mechanism_metrics.csv", index=False)
    leakage_feature = (
        "provider_claim_count_30d"
        if corrected
        else "episode_type_phantom_short_episode"
    )
    pd.DataFrame(
        [{"feature": leakage_feature, "importance": 0.30 + shift}]
    ).to_csv(model / "model_feature_importance.csv", index=False)
    pd.DataFrame(
        [{"feature": leakage_feature, "importance": 0.20 + shift}]
    ).to_csv(model / "permutation_importance.csv", index=False)
    pd.DataFrame(
        [
            {
                "ablation_group": "all_features",
                "outer_fold": 1,
                "model": family,
                "pr_auc": 0.55 + shift,
                "brier_score": 0.15 - shift / 2,
                "ece": 0.06 - shift / 2,
                "amount_recovered_at_1pct": 800.0 + shift * 1_000,
            }
        ]
    ).to_csv(model / "ablation_metrics.csv", index=False)


def test_corrected_historical_scenario_contract_is_exact_and_excludes_confirmatory():
    assert aggregate.CORRECTED_HISTORICAL_SCENARIO_IDS == (
        "primary_seed_202604",
        "primary_seed_202605",
        "primary_seed_202606",
        "primary_seed_202607",
        "primary_seed_202608",
        "rate_01_seed_202604",
        "rate_05_seed_202604",
        "composition_longitudinal_challenge_seed_202604",
        "legacy_compatible_seed_202604",
        "marginal_comparator_seed_202604",
    )
    assert len(set(aggregate.CORRECTED_HISTORICAL_SCENARIO_IDS)) == 10
    assert "confirmatory_seed_202611" not in (
        aggregate.CORRECTED_HISTORICAL_SCENARIO_IDS
    )


def test_old_vs_corrected_record_covers_every_required_evidence_family(
    tmp_path,
):
    old = tmp_path / "old"
    corrected = tmp_path / "corrected"
    _write_comparison_model(old, corrected=False)
    _write_comparison_model(corrected, corrected=True)

    row, detail = aggregate._old_vs_corrected_record(
        "primary_seed_202604",
        old,
        corrected,
    )

    assert row["old_selected_model_family"] == "XGBoost"
    assert row["corrected_selected_model_family"] == "LogisticRegression"
    assert row["selected_model_family_changed"] is True
    for metric in [
        "pr_auc",
        "precision_at_1pct",
        "recall_at_1pct",
        "fraud_amount_recovered_at_1pct",
        "brier_score",
        "ece",
        "mechanism_macro_pr_auc",
        "mechanism_macro_precision_at_1pct",
        "mechanism_total_amount_recovered_at_1pct",
        "ablation_all_features_mean_pr_auc",
        "ablation_all_features_mean_amount_recovered_at_1pct",
    ]:
        assert f"old_{metric}" in row
        assert f"corrected_{metric}" in row
        assert f"delta_{metric}" in row
    assert row["old_known_leakage_descriptor_count"] == 1
    assert row["corrected_known_leakage_descriptor_count"] == 0
    assert row["old_mechanism_macro_pr_auc"] == pytest.approx(0.50)
    assert row["corrected_mechanism_macro_pr_auc"] == pytest.approx(0.60)
    for metric in [
        "mechanism_macro_pr_auc",
        "ablation_all_features_mean_pr_auc",
    ]:
        assert row[f"delta_{metric}"] is None
        assert row[f"comparability_{metric}"] == (
            "NOT_COMPARABLE_METRIC_IMPLEMENTATION_CHANGED"
        )
        assert detail["delta_corrected_minus_old"][metric] is None
    assert row["delta_pr_auc"] == pytest.approx(
        row["corrected_pr_auc"] - row["old_pr_auc"]
    )
    assert row["comparability_pr_auc"] == (
        "COMPARABLE_COMMON_AVERAGE_PRECISION_DEFINITION"
    )
    assert row["old_reported_pr_auc"] == pytest.approx(0.60)
    assert row["delta_fraud_amount_recovered_at_1pct"] == pytest.approx(
        100.0
    )
    assert detail["old"]["mechanism_performance"]
    assert detail["corrected"]["top_model_attribution"]
    assert detail["corrected"]["top_permutation_importance"]
    assert detail["corrected"]["ablation"]
    assert set(detail["old"]["artifact_sha256"]) == {
        "metrics_summary.csv",
        "top_k_metrics.csv",
        "model_comparison.csv",
        "per_mechanism_metrics.csv",
        "model_feature_importance.csv",
        "permutation_importance.csv",
        "ablation_metrics.csv",
        "calibrated_scores.csv",
    }


def test_withdrawn_comparison_source_is_bound_to_old_model_checkpoint(
    tmp_path,
):
    scenario = tmp_path / "primary_seed_202604"
    model = scenario / "model"
    model.mkdir(parents=True)
    (model / "calibrated_scores.csv").write_text(
        "y_true,score\n0,0.1\n1,0.9\n",
        encoding="utf-8",
    )
    checkpoint = scenario / "checkpoints" / "model.json"
    _json(
        checkpoint,
        {
            "status": "COMPLETE",
            "stage": "model",
            "scenario_id": scenario.name,
            "output_hashes": aggregate._tree_hashes(model),
        },
    )
    _json(
        scenario / "scenario_completion.json",
        {
            "status": "COMPLETE",
            "stage_checkpoint_sha256": {"model": _sha(checkpoint)},
        },
    )

    aggregate._validate_historical_model_source(scenario)

    (model / "calibrated_scores.csv").write_text(
        "y_true,score\n0,0.9\n1,0.1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not bound"):
        aggregate._validate_historical_model_source(scenario)


def test_ten_scenario_aggregate_writes_bound_complete_artifacts(
    tmp_path,
    monkeypatch,
):
    old_root = tmp_path / "old"
    corrected_root = tmp_path / "corrected"
    output = tmp_path / "aggregate"
    for ordinal, scenario_id in enumerate(
        aggregate.CORRECTED_HISTORICAL_SCENARIO_IDS
    ):
        corrected = corrected_root / scenario_id
        old = old_root / scenario_id
        corrected.mkdir(parents=True)
        old.mkdir(parents=True)
        _json(corrected / "scenario_completion.json", {"status": "COMPLETE"})
        _json(corrected / "checkpoints" / "model.json", {"status": "COMPLETE"})
        _json(old / "scenario_completion.json", {"status": "COMPLETE"})
        _json(old / "checkpoints" / "model.json", {"status": "COMPLETE"})
        reuse = (
            corrected
            / "generate"
            / "historical_generation_reuse_manifest.json"
        )
        _json(reuse, {"status": "PASS"})

    def fake_read_seed(directory, *, require_readiness_pass):
        assert require_readiness_pass is True
        ordinal = aggregate.CORRECTED_HISTORICAL_SCENARIO_IDS.index(
            directory.name
        )
        return (
            {
                "scenario_id": directory.name,
                "seed": 202604 + ordinal,
                "pr_auc": 0.60 + ordinal / 100,
            },
            pd.DataFrame(
                [
                    {
                        "label_level": "mechanism",
                        "label_value": "upcoding",
                        "status": "RUN",
                        "pr_auc": 0.5,
                        "roc_auc": 0.7,
                        "precision_at_1pct": 0.3,
                        "amount_recovered_at_1pct": 500.0,
                    }
                ]
            ),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
        )

    monkeypatch.setattr(aggregate, "_read_seed", fake_read_seed)
    monkeypatch.setattr(
        aggregate,
        "_validate_historical_generation_reuse",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        aggregate,
        "_validate_historical_model_source",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        aggregate,
        "_old_vs_corrected_record",
        lambda scenario_id, old, corrected: (
            {
                "scenario_id": scenario_id,
                "old_pr_auc": 0.8,
                "corrected_pr_auc": 0.7,
                "delta_pr_auc": -0.1,
            },
            {"old": {}, "corrected": {}},
        ),
    )
    def fake_diagnostic_bundle(scenario, destination):
        assert scenario.name == "primary_seed_202604"
        destination.mkdir(parents=True, exist_ok=True)
        for name in aggregate.PRIMARY_DIAGNOSTIC_PUBLIC_FILES[:-1]:
            pd.DataFrame([{"safe_metric": 1.0}]).to_csv(
                destination / name, index=False
            )
        metadata = {
            "run_ids": {
                "generation_run_id": "run-test",
                "model_experiment_id": "exp-test",
                "combined_run_id": "run-test:exp-test",
            },
            "source_artifact_sha256": {
                "model/safe.csv": "a" * 64
            },
        }
        _json(
            destination
            / "primary_corrected_diagnostic_metadata.json",
            metadata,
        )
        return metadata

    monkeypatch.setattr(
        aggregate,
        "_write_primary_corrected_diagnostic_bundle",
        fake_diagnostic_bundle,
    )

    manifest = aggregate.aggregate_corrected_historical_scenarios(
        corrected_root,
        old_root,
        output,
    )

    assert manifest["status"] == "COMPLETE"
    assert (
        manifest["schema_version"]
        == aggregate.CORRECTED_HISTORICAL_AGGREGATE_SCHEMA
    )
    assert manifest["scenario_count"] == 10
    assert manifest["confirmatory_scenario_included"] is False
    assert (
        manifest["pr_auc_definition"]
        == aggregate.CORRECTED_PR_AUC_DEFINITION
    )
    assert manifest["summary_count_field"] == "n_scenarios"
    assert manifest["comparison_metric_units"] == (
        aggregate.CORRECTED_HISTORICAL_COMPARISON_METRIC_UNITS
    )
    assert manifest["comparison_metric_units"][
        "development_selection_value"
    ] == "JPY"
    assert list(manifest["source_scenario_completion_sha256"]) == list(
        aggregate.CORRECTED_HISTORICAL_SCENARIO_IDS
    )
    assert list(manifest["source_generation_reuse_manifest_sha256"]) == list(
        aggregate.CORRECTED_HISTORICAL_SCENARIO_IDS
    )
    aggregate.validate_aggregate_artifacts(manifest, output)
    values = pd.read_csv(output / "ten_scenario_corrected_values.csv")
    assert len(values) == 10
    assert set(values["evidence_role"]) == {
        "corrected_historical_diagnostic_supporting"
    }
    assert set(values["pr_auc_definition"]) == {
        aggregate.CORRECTED_PR_AUC_DEFINITION
    }
    summary = pd.read_csv(output / "ten_scenario_corrected_summary.csv")
    assert "n_seeds" not in summary.columns
    assert summary["n_scenarios"].eq(10).all()
    pr_auc_summary = summary.loc[summary["metric"].eq("pr_auc")].iloc[0]
    assert pr_auc_summary["metric_unit"] == "unitless"
    mechanism_summary = pd.read_csv(
        output / "ten_scenario_per_mechanism_summary.csv"
    )
    assert "n_seeds" not in mechanism_summary.columns
    assert mechanism_summary["n_scenarios"].eq(10).all()
    assert dict(
        mechanism_summary.set_index("metric")["metric_unit"]
    ) == {
        "pr_auc": "unitless",
        "roc_auc": "unitless",
        "precision_at_1pct": "proportion",
        "amount_recovered_at_1pct": "JPY",
    }
    comparison = json.loads(
        (output / "old_vs_corrected_leakage_comparison.json").read_text(
            encoding="utf-8"
        )
    )
    assert comparison["status"] == "COMPLETE"
    assert comparison["scenario_count"] == 10
    assert comparison["comparison_csv_sha256"] == _sha(
        output / "old_vs_corrected_leakage_comparison.csv"
    )

    original_summary = summary.copy()
    summary.loc[summary["metric"].eq("pr_auc"), "metric_unit"] = "JPY"
    summary.to_csv(output / "ten_scenario_corrected_summary.csv", index=False)
    manifest["artifact_sha256"][
        "ten_scenario_corrected_summary.csv"
    ] = _sha(output / "ten_scenario_corrected_summary.csv")
    with pytest.raises(ValueError, match="metric_unit"):
        aggregate.validate_aggregate_artifacts(manifest, output)

    original_summary.to_csv(
        output / "ten_scenario_corrected_summary.csv",
        index=False,
    )
    manifest["artifact_sha256"][
        "ten_scenario_corrected_summary.csv"
    ] = _sha(output / "ten_scenario_corrected_summary.csv")
    values.loc[0, "pr_auc_definition"] = "legacy_trapezoidal"
    values.to_csv(output / "ten_scenario_corrected_values.csv", index=False)
    manifest["artifact_sha256"][
        "ten_scenario_corrected_values.csv"
    ] = _sha(output / "ten_scenario_corrected_values.csv")
    with pytest.raises(ValueError, match="pr_auc_definition"):
        aggregate.validate_aggregate_artifacts(manifest, output)


def test_corrected_aggregate_fails_closed_on_readiness_error(
    tmp_path,
    monkeypatch,
):
    corrected_root = tmp_path / "corrected"
    old_root = tmp_path / "old"
    for scenario_id in aggregate.CORRECTED_HISTORICAL_SCENARIO_IDS:
        (corrected_root / scenario_id).mkdir(parents=True)
        (old_root / scenario_id).mkdir(parents=True)

    def fail_readiness(directory, *, require_readiness_pass):
        assert require_readiness_pass is True
        raise ValueError(f"readiness gate status is 'FAIL': {directory.name}")

    monkeypatch.setattr(aggregate, "_read_seed", fail_readiness)
    with pytest.raises(ValueError, match="readiness gate status"):
        aggregate.aggregate_corrected_historical_scenarios(
            corrected_root,
            old_root,
            tmp_path / "aggregate",
        )


def test_read_seed_rejects_missing_or_failed_readiness_gate(tmp_path):
    scenario = tmp_path / "primary_seed_202604"
    _write_stage_completion(scenario)
    _write_bound_feature_contract_model(scenario)

    with pytest.raises(FileNotFoundError, match="readiness report is missing"):
        aggregate._read_seed(scenario, require_readiness_pass=True)

    _json(
        scenario / "readiness" / "readiness_report.json",
        {"readiness_status": "FAIL"},
    )
    _refresh_stage_completion(scenario, "readiness")
    with pytest.raises(ValueError, match="readiness gate status is 'FAIL'"):
        aggregate._read_seed(scenario, require_readiness_pass=True)


@pytest.mark.parametrize(
    "filename",
    [
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
    ],
)
def test_seed_contract_rejects_tampered_nested_cv_trials(
    tmp_path,
    filename,
):
    scenario = tmp_path / "primary_seed_202604"
    _write_stage_completion(scenario)
    _write_bound_feature_contract_model(scenario)
    model = scenario / "model"
    trial_path = model / filename
    trials = pd.read_csv(trial_path)
    selection_metric = "fraud_amount_recovered_at_1pct"
    trials.loc[0, "value"] = 2_000.0
    trials.loc[0, selection_metric] = 2_000.0
    trials.to_csv(trial_path, index=False)

    with pytest.raises(ValueError, match="not hash-bound"):
        aggregate._validate_seed_model_contract(
            model,
            access=json.loads(
                (model / "final_test_access.json").read_text(
                    encoding="utf-8"
                )
            ),
            experiment_manifest=json.loads(
                (model / "experiment_manifest.json").read_text(
                    encoding="utf-8"
                )
            ),
        )


@pytest.mark.parametrize(
    "filename",
    [
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
    ],
)
def test_seed_contract_rejects_stale_optional_top_level_trial_hash(
    tmp_path,
    filename,
):
    scenario = tmp_path / "primary_seed_202604"
    _write_stage_completion(scenario)
    _write_bound_feature_contract_model(scenario)
    model = scenario / "model"
    freeze_path = model / "frozen_policy.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    key = f"{Path(filename).stem}_sha256"
    assert key not in freeze
    freeze[key] = "0" * 64
    _json(freeze_path, freeze)

    with pytest.raises(ValueError, match="not hash-bound"):
        aggregate._validate_seed_model_contract(
            model,
            access=json.loads(
                (model / "final_test_access.json").read_text(
                    encoding="utf-8"
                )
            ),
            experiment_manifest=json.loads(
                (model / "experiment_manifest.json").read_text(
                    encoding="utf-8"
                )
            ),
        )


def test_seed_contract_rejects_failed_feature_audit_and_stale_hashes(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    access: dict[str, object] = {}
    experiment: dict[str, object] = {}
    _json(model / "frozen_policy.json", {})
    _json(
        model / "final_feature_contract_audit.json",
        {"status": "FAIL"},
    )
    _json(
        model / "fitted_transformed_feature_contract.json",
        {"status": "PASS", "blocked_transformed_feature_count": 0},
    )
    with pytest.raises(ValueError, match="feature-contract audit"):
        aggregate._validate_seed_model_contract(
            model,
            access=access,
            experiment_manifest=experiment,
        )

    _json(
        model / "final_feature_contract_audit.json",
        {
            "status": "PASS",
            "feature_retention_decision_uses_final_period_labels": False,
            "evaluation_target_column_read_for_contract_decision": False,
        },
    )
    pd.DataFrame(
        columns=["claim_id", "source_claim_id", "status"]
    ).to_csv(
        model / "episode_semantics_remediation_audit.csv",
        index=False,
    )
    _json(
        model / "episode_semantics_remediation_summary.json",
        {
            "status": "PASS",
            "target_or_evaluation_labels_used": False,
            "row_level_identifiers_in_public_summary": False,
        },
    )
    for name in [
        "model_categorical_value_provenance.csv",
        "clean_vs_injected_categorical_vocabulary.csv",
        "fraud_created_model_value_audit.csv",
        "fitted_transformed_feature_audit.csv",
    ]:
        (model / name).write_text("status\nPASS\n", encoding="utf-8")
    _json(
        model / "fitted_transformed_feature_contract.json",
        {
            "status": "PASS",
            "blocked_transformed_feature_count": 0,
            "audit_csv_sha256": _sha(
                model / "fitted_transformed_feature_audit.csv"
            ),
        },
    )
    _json(
        model / "frozen_policy.json",
        {
            "final_feature_contract_sha256": "0" * 64,
            "input_fingerprints": {
                "final_feature_contract_sha256": "0" * 64
            },
        },
    )
    with pytest.raises(ValueError, match="frozen policy does not bind"):
        aggregate._validate_seed_model_contract(
            model,
            access=access,
            experiment_manifest=experiment,
        )


def test_source_hash_validation_rejects_changed_corrected_scenario(tmp_path):
    scenario = tmp_path / "primary_seed_202604"
    _write_stage_completion(scenario)
    manifest = {
        "source_scenario_completion_sha256": {
            scenario.name: _sha(scenario / "scenario_completion.json")
        }
    }
    aggregate.validate_aggregate_source_hashes(manifest, [scenario])
    completion = json.loads(
        (scenario / "scenario_completion.json").read_text(encoding="utf-8")
    )
    completion["completed_at"] = "changed-after-aggregation"
    _json(scenario / "scenario_completion.json", completion)
    with pytest.raises(ValueError, match="stale or incomplete"):
        aggregate.validate_aggregate_source_hashes(manifest, [scenario])


def test_runner_corrected_aggregation_requires_all_ten_and_calls_aggregate(
    tmp_path,
    monkeypatch,
):
    output_root = tmp_path / "corrected"
    old_root = tmp_path / "old"
    output_root.mkdir()
    old_root.mkdir()
    missing = aggregate.CORRECTED_HISTORICAL_SCENARIO_IDS[-1]
    for scenario_id in aggregate.CORRECTED_HISTORICAL_SCENARIO_IDS[:-1]:
        _json(
            output_root / scenario_id / "scenario_completion.json",
            {"status": "COMPLETE"},
        )
    status = runner._aggregate_corrected_historical_if_complete(
        output_root,
        old_root,
    )
    assert status["status"] == "NOT_RUN_INCOMPLETE_INPUTS"
    assert status["missing_or_incomplete_scenarios"] == [missing]
    assert not (
        output_root
        / "aggregate_corrected_historical"
        / "ten_scenario_corrected_manifest.json"
    ).exists()

    _json(
        output_root / missing / "scenario_completion.json",
        {"status": "COMPLETE"},
    )
    calls: list[tuple[Path, Path, Path]] = []

    def fake_aggregate(corrected, old, destination):
        calls.append((corrected, old, destination))
        return {
            "status": "COMPLETE",
            "scenario_count": 10,
            "artifact_sha256": {"test.csv": "digest"},
        }

    monkeypatch.setattr(
        runner,
        "aggregate_corrected_historical_scenarios",
        fake_aggregate,
    )
    result = runner._aggregate_corrected_historical_if_complete(
        output_root,
        old_root,
    )
    assert result["status"] == "COMPLETE"
    assert calls == [
        (
            output_root,
            old_root,
            output_root / "aggregate_corrected_historical",
        )
    ]
    saved = json.loads(
        (
            output_root / "corrected_historical_aggregation_status.json"
        ).read_text(encoding="utf-8")
    )
    assert saved["scenario_count"] == 10


def test_generation_reuse_verifies_source_and_destination_hashes(tmp_path):
    source = tmp_path / "old" / "primary_seed_202604"
    generation = source / "generate"
    generation.mkdir(parents=True)
    (generation / "claims.csv").write_text(
        "claim_id,points\nC1,100\n",
        encoding="utf-8",
    )
    checkpoint = source / "checkpoints" / "generate.json"
    _json(
        checkpoint,
        {
            "status": "COMPLETE",
            "stage": "generate",
            "scenario_id": source.name,
            "output_hashes": _tree_hashes(generation),
        },
    )
    _json(
        source / "scenario_completion.json",
        {
            "status": "COMPLETE",
            "stage_checkpoint_sha256": {"generate": _sha(checkpoint)},
        },
    )
    destination = tmp_path / "destination"
    destination.mkdir()

    record = runner._reuse_hash_valid_generation(source, destination)

    assert record["status"] == "PASS"
    assert record["verified_source_artifact_count"] == 1
    assert record["downstream_reuse_permitted"] is False
    assert record["rebuild_scope"].startswith("features,lineage")
    assert _sha(destination / "claims.csv") == _sha(generation / "claims.csv")
    published = json.loads(
        (
            destination / "historical_generation_reuse_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert published == record

    (generation / "claims.csv").write_text(
        "claim_id,points\nC1,999\n",
        encoding="utf-8",
    )
    another_destination = tmp_path / "destination-tampered"
    another_destination.mkdir()
    with pytest.raises(RuntimeError, match="missing or hash-invalid"):
        runner._reuse_hash_valid_generation(source, another_destination)


def test_aggregate_reuse_validation_binds_declared_output_hash_set(tmp_path):
    old = tmp_path / "old" / "primary_seed_202604"
    (old / "generate").mkdir(parents=True)
    (old / "generate" / "claims.csv").write_text(
        "claim_id\nC1\n",
        encoding="utf-8",
    )
    _write_stage_completion(old)
    checkpoint = old / "checkpoints" / "generate.json"
    completion = old / "scenario_completion.json"
    reuse = (
        tmp_path
        / "corrected"
        / "primary_seed_202604"
        / "generate"
        / "historical_generation_reuse_manifest.json"
    )
    _json(
        reuse,
        {
            "schema_version": "historical-generation-reuse-v1",
            "status": "PASS",
            "evidence_role": "corrected_historical_diagnostic_supporting",
            "downstream_reuse_permitted": False,
            "source_scenario_dir": str(old.resolve()),
            "source_scenario_completion_sha256": _sha(completion),
            "source_generate_checkpoint_sha256": _sha(checkpoint),
            "verified_source_artifact_count": 999,
            "source_output_hash_set_sha256": "0" * 64,
        },
    )

    with pytest.raises(ValueError, match="output hash set"):
        aggregate._validate_historical_generation_reuse(
            reuse,
            old_scenario_dir=old,
        )


def test_corrected_historical_fidelity_units_are_semantic() -> None:
    assert (
        aggregate._corrected_historical_metric_unit(
            "clean_fidelity_elderly_ratio_by_prefecture"
            "__synthetic_distribution_available"
        )
        == "proportion"
    )
    assert (
        aggregate._corrected_historical_metric_unit(
            "injected_fidelity_prefecture_provider_density"
            "__synthetic_distribution_available"
        )
        == "providers_per_prefecture"
    )
    with pytest.raises(ValueError, match="explicit unit mapping"):
        aggregate._corrected_historical_metric_unit(
            "clean_fidelity_unregistered"
            "__synthetic_distribution_available"
        )
