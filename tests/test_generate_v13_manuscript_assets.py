from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from japan_claims_anti_fraud.release_builder import _public_projection_bytes


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "generate_v13_manuscript_assets.py"
)
SPEC = importlib.util.spec_from_file_location("v13_manuscript_assets", SCRIPT)
assert SPEC and SPEC.loader
assets = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assets)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def _write_primary_diagnostic_fixture(root: Path) -> dict[str, object]:
    run_ids = {
        "generation_run_id": "run_corrected_primary_202604",
        "model_experiment_id": "exp_corrected_primary_202604",
        "combined_run_id": (
            "run_corrected_primary_202604:exp_corrected_primary_202604"
        ),
    }
    attribution = pd.DataFrame(
        [
            {
                "run_id": run_ids["combined_run_id"],
                "scenario_id": assets.PRIMARY_DIAGNOSTIC_SCENARIO_ID,
                "evidence_role": assets.HISTORICAL_ROLE,
                "rank": rank,
                "transformed_feature_name": feature,
                "importance": importance,
                "method": "absolute_model_coefficient",
                "status": "AVAILABLE",
                "selected_model_family": "LogisticRegression",
                "feature_name_source": (
                    "fitted_preprocessor.get_feature_names_out"
                ),
                "model_fit_scope": (
                    "frozen_model_fit_on_pre_final_training_and_calibration_intervals"
                ),
                "score_scale": (
                    "not_applicable_model_parameter_attribution"
                ),
            }
            for rank, (feature, importance) in enumerate(
                [
                    ("num__provider_degree_prior", 0.9),
                    ("cat__clinical_setting_outpatient", 0.6),
                    ("num__allowed_numeric", 0.3),
                ],
                start=1,
            )
        ]
    )
    attribution.to_csv(
        root / "primary_corrected_model_attribution.csv", index=False
    )
    permutation = pd.DataFrame(
        [
            {
                "run_id": run_ids["combined_run_id"],
                "scenario_id": assets.PRIMARY_DIAGNOSTIC_SCENARIO_ID,
                "evidence_role": assets.HISTORICAL_ROLE,
                "rank": rank,
                "raw_feature_name": feature,
                "mean_pr_auc_decrease": mean,
                "std_pr_auc_decrease": std,
                "n_repeats": 5,
                "baseline_metric_name": (
                    "sklearn_average_precision_score"
                ),
                "baseline_metric_value": 0.30,
                "reported_final_pr_auc": 0.30,
                "pr_auc_definition": assets.PR_AUC_DEFINITION,
                "score_scale": "frozen_calibrated_probability",
                "raw_or_calibrated_scores": "calibrated",
                "method": "repeated_permutation_pr_auc_delta",
                "evaluation_scope": "untouched_final_temporal_interval",
                "calibration_status": "CALIBRATED",
                "baseline_reconciles_with_reported_final_pr_auc": True,
            }
            for rank, (feature, mean, std) in enumerate(
                [
                    ("provider_degree_prior", 0.12, 0.01),
                    ("clinical_setting", 0.08, 0.02),
                    ("allowed_numeric", 0.03, 0.01),
                ],
                start=1,
            )
        ]
    )
    permutation.to_csv(
        root / "primary_corrected_permutation_importance.csv",
        index=False,
    )
    denominator = 1_100_200.0
    ablation = pd.DataFrame(
        [
            {
                "run_id": run_ids["combined_run_id"],
                "scenario_id": assets.PRIMARY_DIAGNOSTIC_SCENARIO_ID,
                "evidence_role": assets.HISTORICAL_ROLE,
                "ablation_group": group,
                "model_family": "LogisticRegression",
                "feature_count_min": count,
                "feature_count_max": count,
                "corrected_frozen_feature_count": 75,
                "outer_fold_count": 3,
                "outer_fold_ids": "3|4|5",
                "method": (
                    "pre_final_temporal_development_feature_family_retraining"
                ),
                "evaluation_scope": (
                    "pre_final_development_temporal_outer_folds"
                ),
                "score_scale": "raw_model_probability",
                "raw_or_calibrated_scores": "raw",
                "pr_auc_definition": assets.PR_AUC_DEFINITION,
                "mean_pr_auc": pr_auc,
                "std_pr_auc": 0.02,
                "amount_recovery_metric": (
                    "exact_fraud_amount_recovered_at_1pct"
                ),
                "mean_fraud_amount_recovered_at_1pct_yen": amount,
                "std_fraud_amount_recovered_at_1pct_yen": 50_000.0,
                "normalization_denominator_metric": (
                    "all_features_mean_fraud_amount_recovered_at_1pct_yen"
                ),
                "normalization_denominator_value_yen": denominator,
                "normalized_amount_recovery_vs_all_features": (
                    amount / denominator
                ),
                "selection_metric": assets.SELECTION_METRIC,
                "selection_metric_unit": assets.SELECTION_METRIC_UNIT,
                "selection_mean": amount,
                "selection_std": 50_000.0,
                "metric_fallback_permitted": False,
            }
            for group, count, pr_auc, amount in [
                ("all_features", 75, 0.62, denominator),
                ("minus_graph", 67, 0.58, 800_000.0),
                ("minus_clinical", 66, 0.55, 700_000.0),
            ]
        ]
    )
    ablation.to_csv(
        root / "primary_corrected_ablation_summary.csv", index=False
    )
    required_sources = {
        name: _hash_text(f"source:{name}")
        for name in [
            "scenario_manifest.json",
            "scenario_completion.json",
            "checkpoints/model.json",
            "generate/manifest.json",
            "model/experiment_manifest.json",
            "model/frozen_policy.json",
            "model/resolved_ml_config.json",
            "model/frozen_feature_list.json",
            "model/fitted_transformed_feature_audit.csv",
            "model/fitted_transformed_feature_contract.json",
            "model/model_feature_importance.csv",
            "model/permutation_importance.csv",
            "model/ablation_metrics.csv",
            "model/ablation_delta_vs_baseline.csv",
            "model/metrics_summary.csv",
        ]
    }
    metadata = {
        "schema_version": assets.PRIMARY_DIAGNOSTIC_SCHEMA,
        "status": "PASS",
        "scenario_id": assets.PRIMARY_DIAGNOSTIC_SCENARIO_ID,
        "evidence_role": assets.HISTORICAL_ROLE,
        "run_ids": run_ids,
        "source_artifact_sha256": required_sources,
        "public_artifact_sha256": {
            name: _sha(root / name)
            for name in assets.PRIMARY_DIAGNOSTIC_FILES
        },
        "model_attribution_method": ["absolute_model_coefficient"],
        "permutation_method": "repeated_permutation_pr_auc_delta",
        "permutation_score_scale": "frozen_calibrated_probability",
        "permutation_repeats": 5,
        "ablation_method": (
            "pre_final_temporal_development_feature_family_retraining"
        ),
        "pr_auc_definition": assets.PR_AUC_DEFINITION,
        "raw_row_level_data_included": False,
        "claim_patient_provider_identifiers_included": False,
    }
    _write_json(
        root / "primary_corrected_diagnostic_metadata.json",
        metadata,
    )
    return metadata


def _historical_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "historical"
    root.mkdir()
    rows = []
    completion_hashes = {}
    reuse_hashes = {}
    for index, scenario_id in enumerate(assets.SCENARIO_IDS):
        completion = _hash_text(f"completion:{scenario_id}")
        completion_hashes[scenario_id] = completion
        reuse_hashes[scenario_id] = _hash_text(f"reuse:{scenario_id}")
        rows.append(
            {
                "scenario_id": scenario_id,
                "seed": assets.SCENARIO_SEEDS[scenario_id],
                "evidence_role": assets.HISTORICAL_ROLE,
                "selection_metric": assets.SELECTION_METRIC,
                "selection_metric_unit": assets.SELECTION_METRIC_UNIT,
                "final_test_access_count": 1,
                "scenario_completion_sha256": completion,
                "pr_auc_definition": assets.PR_AUC_DEFINITION,
                "pr_auc": 0.30 + 0.01 * index,
                "roc_auc": 0.70 + 0.01 * index,
                "brier_score": 0.12 + 0.001 * index,
                "ece": 0.03 + 0.001 * index,
                "precision_at_1pct": 0.20 + 0.01 * index,
                "recall_at_1pct": 0.10 + 0.01 * index,
                "fraud_amount_recovered_at_1pct": 10**6 + index * 100_000,
            }
        )
    values = pd.DataFrame(rows)
    values.to_csv(root / "ten_scenario_corrected_values.csv", index=False)
    summary_rows = []
    for metric in assets.HISTORICAL_TABLE_METRICS:
        series = values[metric]
        summary_rows.append(
            {
                "metric": metric,
                "metric_unit": assets.HISTORICAL_TABLE_METRIC_UNITS[metric],
                "n_scenarios": len(series),
                "mean": series.mean(),
                "standard_deviation": series.std(ddof=1),
                "minimum": series.min(),
                "maximum": series.max(),
                "median": series.median(),
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        root / "ten_scenario_corrected_summary.csv",
        index=False,
    )

    mechanism_rows = []
    for scenario_id in assets.SCENARIO_IDS:
        for mechanism, offset in [("upcoding", 0.0), ("phantom_billing", 0.05)]:
            mechanism_rows.append(
                {
                    "scenario_id": scenario_id,
                    "seed": assets.SCENARIO_SEEDS[scenario_id],
                    "label_level": "mechanism",
                    "label_value": mechanism,
                    "status": "RUN",
                    "pr_auc": 0.25 + offset,
                    "roc_auc": 0.65 + offset,
                    "precision_at_1pct": 0.15 + offset,
                    "amount_recovered_at_1pct": 5 * 10**5 + offset * 10**6,
                }
            )
    mechanism_values = pd.DataFrame(mechanism_rows)
    mechanism_values.to_csv(
        root / "ten_scenario_per_mechanism_values.csv",
        index=False,
    )
    mechanism_summary_rows = []
    for (level, label), group in mechanism_values.groupby(
        ["label_level", "label_value"],
        sort=True,
    ):
        for metric in [
            "pr_auc",
            "roc_auc",
            "precision_at_1pct",
            "amount_recovered_at_1pct",
        ]:
            series = group[metric]
            mechanism_summary_rows.append(
                {
                    "label_level": level,
                    "label_value": label,
                    "metric": metric,
                    "metric_unit": (
                        assets.HISTORICAL_MECHANISM_METRIC_UNITS[metric]
                    ),
                    "n_scenarios": len(series),
                    "mean": series.mean(),
                    "standard_deviation": series.std(ddof=1),
                    "minimum": series.min(),
                    "maximum": series.max(),
                    "median": series.median(),
                }
            )
    pd.DataFrame(mechanism_summary_rows).to_csv(
        root / "ten_scenario_per_mechanism_summary.csv",
        index=False,
    )

    comparison_rows = []
    for index, scenario_id in enumerate(assets.SCENARIO_IDS):
        row = {
            "scenario_id": scenario_id,
            "old_evidence_status": "WITHDRAWN_CONTAMINATED_MODEL_INPUTS",
            "corrected_evidence_status": (
                "HISTORICAL_DIAGNOSTIC_SUPPORTING_WITH_PRIOR_FINAL_ACCESS"
            ),
            "old_selected_model_family": "OldModel",
            "corrected_selected_model_family": "CorrectedModel",
            "old_known_leakage_descriptor_count": 2,
            "corrected_known_leakage_descriptor_count": 0,
            "old_pr_auc_definition": assets.LEGACY_PR_AUC_DEFINITION,
            "corrected_pr_auc_definition": assets.PR_AUC_DEFINITION,
            "pr_auc_comparability_status": assets.OVERALL_PR_COMPARABILITY,
        }
        for metric_index, key in enumerate(
            (*assets.ALL_COMPARISON_KEYS, *assets.COMPARABLE_KEYS)
        ):
            old = 1.0 + index + metric_index / 100
            corrected = old - 0.1
            comparable = key not in assets.PR_DERIVED_KEYS
            row[f"old_{key}"] = old
            row[f"corrected_{key}"] = corrected
            row[f"delta_{key}"] = corrected - old if comparable else None
            row[f"comparability_{key}"] = (
                assets.OVERALL_PR_COMPARABILITY
                if key == "pr_auc"
                else (
                    "COMPARABLE_SAME_DEFINITION"
                    if comparable
                    else assets.PR_NONCOMPARABILITY
                )
            )
            if key == "pr_auc":
                row["old_reported_pr_auc"] = old + 0.25
                row["corrected_reported_pr_auc"] = corrected
        comparison_rows.append(row)
    comparison = pd.DataFrame(comparison_rows)
    comparison_path = root / "old_vs_corrected_leakage_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    _write_json(
        root / "old_vs_corrected_leakage_comparison.json",
        {
            "schema_version": assets.COMPARISON_SCHEMA,
            "status": "COMPLETE",
            "scenario_count": len(assets.SCENARIO_IDS),
            "comparison_csv_sha256": _sha(comparison_path),
            "scenarios": {scenario_id: {} for scenario_id in assets.SCENARIO_IDS},
            "pr_auc_comparability": {
                "status": assets.OVERALL_PR_COMPARABILITY,
                "common_comparison_definition": assets.PR_AUC_DEFINITION,
                "old_reported_definition": assets.LEGACY_PR_AUC_DEFINITION,
                "old_comparable_value_method": (
                    "post_hoc_recomputation_from_withdrawn_calibrated_scores"
                ),
                "corrected_reported_definition": assets.PR_AUC_DEFINITION,
                "direct_overall_pr_auc_delta_available": True,
            },
            "noncomparable_pr_derived_fields": {
                "status": assets.PR_NONCOMPARABILITY,
                "affected_fields": sorted(assets.PR_DERIVED_KEYS),
                "delta_policy": "withheld_not_attributed_to_leakage_correction",
            },
        },
    )
    _write_primary_diagnostic_fixture(root)
    _write_historical_manifest(root, completion_hashes, reuse_hashes)
    return root


def test_generator_source_is_public_projection_safe() -> None:
    project_root = Path(__file__).parents[1].resolve()
    source = project_root / "scripts" / "generate_v13_manuscript_assets.py"

    projected, transformations = _public_projection_bytes(
        source,
        "code/scripts/generate_v13_manuscript_assets.py",
        [("<project_root>", project_root)],
    )

    assert projected == source.read_bytes()
    assert transformations["absolute_paths_projected"] == 0


def _write_historical_manifest(
    root: Path,
    completion_hashes: dict[str, str] | None = None,
    reuse_hashes: dict[str, str] | None = None,
) -> None:
    prior_path = root / "ten_scenario_corrected_manifest.json"
    prior = (
        json.loads(prior_path.read_text(encoding="utf-8"))
        if prior_path.is_file()
        else {}
    )
    completion_hashes = completion_hashes or prior["source_scenario_completion_sha256"]
    reuse_hashes = reuse_hashes or prior["source_generation_reuse_manifest_sha256"]
    diagnostics = json.loads(
        (
            root / "primary_corrected_diagnostic_metadata.json"
        ).read_text(encoding="utf-8")
    )
    _write_json(
        prior_path,
        {
            "schema_version": assets.HISTORICAL_SCHEMA,
            "status": "COMPLETE",
            "evidence_role": assets.HISTORICAL_ROLE,
            "pr_auc_definition": assets.PR_AUC_DEFINITION,
            "summary_count_field": assets.HISTORICAL_SUMMARY_COUNT_FIELD,
            "comparison_metric_units": (
                assets.HISTORICAL_COMPARISON_METRIC_UNITS
            ),
            "scenario_ids": list(assets.SCENARIO_IDS),
            "scenario_count": len(assets.SCENARIO_IDS),
            "confirmatory_scenario_included": False,
            "aggregate_run_id": "ten-scenario-corrected-testfixture",
            "source_scenario_completion_sha256": completion_hashes,
            "source_generation_reuse_manifest_sha256": reuse_hashes,
            "primary_diagnostic_scenario_id": (
                assets.PRIMARY_DIAGNOSTIC_SCENARIO_ID
            ),
            "primary_diagnostic_run_ids": diagnostics["run_ids"],
            "primary_diagnostic_source_artifact_sha256": diagnostics[
                "source_artifact_sha256"
            ],
            "artifact_sha256": {
                name: _sha(root / name) for name in assets.HISTORICAL_FILES
            },
        },
    )


def _confirmatory_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "confirmatory"
    root.mkdir()
    generation_run_id = "run_confirmatory_202611"
    model_experiment_id = "exp_confirmatory_202611"
    combined_run_id = f"{generation_run_id}:{model_experiment_id}"
    result = pd.DataFrame(
        [
            {
                "scenario_id": assets.CONFIRMATORY_SCENARIO_ID,
                "scenario_seed": assets.CONFIRMATORY_SEED,
                "generation_run_id": generation_run_id,
                "model_experiment_id": model_experiment_id,
                "combined_run_id": combined_run_id,
                "evidence_role": assets.CONFIRMATORY_ROLE,
                "pooling_policy": assets.CONFIRMATORY_POOLING,
                "evaluation_scope": assets.PUBLIC_FINAL_SCOPE,
                "selected_model": "LogisticRegression",
                "selection_metric": assets.SELECTION_METRIC,
                "selection_metric_unit": assets.SELECTION_METRIC_UNIT,
                "selection_value_development_nested_cv": 1_200_000,
                "code_commit": "1" * 40,
                "execution_fingerprint_sha256": "2" * 64,
                "protocol_sha256": "3" * 64,
                "freeze_sha256": "4" * 64,
                "final_test_rows": 1_000,
                "access_limit": 1,
                "access_count": 1,
                "pr_auc_definition": assets.PR_AUC_DEFINITION,
                "pr_auc": 0.72,
                "pr_auc_ci_low": 0.68,
                "pr_auc_ci_high": 0.76,
                "roc_auc": 0.88,
                "brier_score": 0.11,
                "ece": 0.025,
                "top_1pct_reviewed_claims": 10,
                "top_1pct_precision": 0.70,
                "top_1pct_recall": 0.35,
                "top_1pct_false_positives": 3,
                "top_1pct_fraud_amount_recovered_yen": 15 * 10**5,
            }
        ]
    )
    result.to_csv(root / "confirmatory_result.csv", index=False)
    comparison = pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "selection_metric": assets.SELECTION_METRIC,
                "selection_metric_unit": assets.SELECTION_METRIC_UNIT,
                "selection_mean": 1_200_000,
                "selection_std": 100_000,
                "outer_folds": 5,
                "mean_pr_auc": 0.69,
                "std_pr_auc": 0.03,
                "selection_objective_requested": assets.SELECTION_METRIC,
                "evaluation_scope": assets.DEVELOPMENT_SCOPE,
                assets.SELECTION_METRIC: 1_200_000,
            },
            {
                "model": "DummyClassifier",
                "selection_metric": assets.SELECTION_METRIC,
                "selection_metric_unit": assets.SELECTION_METRIC_UNIT,
                "selection_mean": 100_000,
                "selection_std": 20_000,
                "outer_folds": 5,
                "mean_pr_auc": 0.05,
                "std_pr_auc": 0.01,
                "selection_objective_requested": assets.SELECTION_METRIC,
                "evaluation_scope": assets.DEVELOPMENT_SCOPE,
                assets.SELECTION_METRIC: 100_000,
            },
        ]
    )
    comparison.to_csv(
        root / "confirmatory_development_model_comparison.csv",
        index=False,
    )
    top_k = pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "k": 0.01,
                "reviewed_claims": 10,
                "precision_at_k": 0.70,
                "recall_at_k": 0.35,
                "f1_at_k": 0.47,
                "lift_at_k": 7.0,
                "fraud_amount_recovered_at_k": 15 * 10**5,
                "false_positives_at_k": 3,
                "expected_investigation_value_at_k": 1_400_000,
                "cost_sensitive_utility_at_k": 1_300_000,
                "evaluation_scope": assets.PUBLIC_FINAL_SCOPE,
            }
        ]
    )
    top_k.to_csv(root / "confirmatory_top_k_curve.csv", index=False)
    threshold = pd.DataFrame(
        [
            {
                "threshold_strategy": "cost_sensitive",
                "threshold": 0.4,
                "selected_for_operation": True,
                "derived_on": "pre_final_calibration_interval",
                "investigation_cost_yen": 10_000,
                "false_positive_penalty_yen": 5_000,
                "evaluation_scope": assets.PUBLIC_FINAL_SCOPE,
                "true_positives": 40,
                "false_positives": 10,
                "true_negatives": 900,
                "false_negatives": 50,
                "precision": 0.8,
                "recall": 0.44,
                "fraud_amount_recovered_yen": 4_000_000,
            }
        ]
    )
    threshold.to_csv(
        root / "confirmatory_threshold_metrics.csv",
        index=False,
    )
    calibration = pd.DataFrame(
        [
            {
                "bin": 1,
                "mean_predicted_probability": 0.05,
                "observed_fraction": 0.04,
                "count": 600,
                "evaluation_scope": assets.PUBLIC_FINAL_SCOPE,
            },
            {
                "bin": 2,
                "mean_predicted_probability": 0.30,
                "observed_fraction": 0.28,
                "count": 300,
                "evaluation_scope": assets.PUBLIC_FINAL_SCOPE,
            },
            {
                "bin": 3,
                "mean_predicted_probability": 0.75,
                "observed_fraction": 0.70,
                "count": 100,
                "evaluation_scope": assets.PUBLIC_FINAL_SCOPE,
            },
        ]
    )
    calibration.to_csv(
        root / "confirmatory_calibration_curve.csv",
        index=False,
    )
    fold_rows = []
    for fold in range(1, 6):
        for model, value, pr_auc in [
            ("LogisticRegression", 1_200_000.0, 0.69),
            ("DummyClassifier", 100_000.0, 0.05),
        ]:
            fold_rows.append(
                {
                    "run_id": combined_run_id,
                    "scenario_id": assets.CONFIRMATORY_SCENARIO_ID,
                    "evidence_role": assets.CONFIRMATORY_ROLE,
                    "outer_fold": fold,
                    "model": model,
                    "selection_metric": assets.SELECTION_METRIC,
                    "selection_metric_unit": assets.SELECTION_METRIC_UNIT,
                    "selection_value": value,
                    "pr_auc": pr_auc,
                    "fraud_amount_recovered_at_1pct": value,
                    "evaluation_scope": (
                        "confirmatory_pre_final_development_nested_temporal_outer_fold"
                    ),
                    "pr_auc_definition": assets.PR_AUC_DEFINITION,
                    "score_scale": "raw_model_probability",
                    "raw_or_calibrated_scores": "raw",
                }
            )
    pd.DataFrame(fold_rows).to_csv(
        root / "confirmatory_development_fold_metrics.csv",
        index=False,
    )
    denominator = 1_200_000.0
    pd.DataFrame(
        [
            {
                "run_id": combined_run_id,
                "scenario_id": assets.CONFIRMATORY_SCENARIO_ID,
                "evidence_role": assets.CONFIRMATORY_ROLE,
                "ablation_group": group,
                "method": (
                    "pre_final_temporal_development_feature_family_retraining"
                ),
                "evaluation_scope": (
                    "confirmatory_pre_final_development_temporal_outer_folds"
                ),
                "score_scale": "raw_model_probability",
                "raw_or_calibrated_scores": "raw",
                "pr_auc_definition": assets.PR_AUC_DEFINITION,
                "mean_pr_auc": pr_auc,
                "std_pr_auc": 0.02,
                "amount_recovery_metric": (
                    "exact_fraud_amount_recovered_at_1pct"
                ),
                "mean_fraud_amount_recovered_at_1pct_yen": amount,
                "std_fraud_amount_recovered_at_1pct_yen": 100_000.0,
                "normalization_denominator_metric": (
                    "all_features_mean_fraud_amount_recovered_at_1pct_yen"
                ),
                "normalization_denominator_value_yen": denominator,
                "normalized_amount_recovery_vs_all_features": (
                    amount / denominator
                ),
                "selection_metric": assets.SELECTION_METRIC,
                "selection_metric_unit": assets.SELECTION_METRIC_UNIT,
                "selection_mean": amount,
                "selection_std": 100_000.0,
                "metric_fallback_permitted": False,
            }
            for group, pr_auc, amount in [
                ("all_features", 0.69, denominator),
                ("minus_graph", 0.62, 900_000.0),
            ]
        ]
    ).to_csv(
        root / "confirmatory_development_ablation_summary.csv",
        index=False,
    )
    _write_json(
        root / "confirmatory_selected_hyperparameters.json",
        {
            "schema_version": (
                "confirmatory-selected-hyperparameters-v1"
            ),
            "scenario_id": assets.CONFIRMATORY_SCENARIO_ID,
            "scenario_seed": assets.CONFIRMATORY_SEED,
            "run_id": combined_run_id,
            "generation_run_id": generation_run_id,
            "model_experiment_id": model_experiment_id,
            "selected_model": "LogisticRegression",
            "selected_hyperparameters": {
                "model__C": 1.0,
                "model__class_weight": "balanced",
            },
            "selection_metric": assets.SELECTION_METRIC,
            "selection_metric_unit": assets.SELECTION_METRIC_UNIT,
            "selection_scope": (
                "development_only_final_inner_temporal_cv"
            ),
            "metric_fallback_permitted": False,
            "final_interval_used_for_selection": False,
        },
    )
    _write_confirmatory_manifest(root)
    return root


def _write_confirmatory_manifest(root: Path) -> None:
    result = pd.read_csv(root / "confirmatory_result.csv").iloc[0]
    _write_json(
        root / "confirmatory_evidence_manifest.json",
        {
            "schema_version": assets.CONFIRMATORY_SCHEMA,
            "validation_status": "PASS",
            "scenario_id": assets.CONFIRMATORY_SCENARIO_ID,
            "evidence_role": assets.CONFIRMATORY_ROLE,
            "pooling_policy": assets.CONFIRMATORY_POOLING,
            "public_final_scope": assets.PUBLIC_FINAL_SCOPE,
            "pr_auc_definition": assets.PR_AUC_DEFINITION,
            "code_commit": "1" * 40,
            "execution_fingerprint_sha256": "2" * 64,
            "protocol_sha256": "3" * 64,
            "freeze_sha256": "4" * 64,
            "run_ids": {
                "generation_run_id": str(result["generation_run_id"]),
                "model_experiment_id": str(result["model_experiment_id"]),
                "combined_run_id": str(result["combined_run_id"]),
            },
            "raw_row_level_data_included": False,
            "confidential_or_real_claim_data_included": False,
            "source_artifact_sha256": {
                name: _hash_text(f"source:{name}")
                for name in assets.REQUIRED_CONFIRMATORY_SOURCE_HASHES
            },
            "exported_files": {
                name: {
                    "sha256": _sha(root / name),
                    "size_bytes": (root / name).stat().st_size,
                }
                for name in assets.CONFIRMATORY_FILES
            },
        },
    )


def _fixtures(tmp_path: Path) -> tuple[Path, Path]:
    historical = _historical_fixture(tmp_path)
    confirmatory = _confirmatory_fixture(tmp_path)
    diagnostic = json.loads(
        (
            historical / "primary_corrected_diagnostic_metadata.json"
        ).read_text(encoding="utf-8")
    )
    primary_root = tmp_path / assets.PRIMARY_DIAGNOSTIC_SCENARIO_ID
    for relative, digest in diagnostic["source_artifact_sha256"].items():
        path = primary_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"source:{relative}".encode("utf-8"))
        assert _sha(path) == digest
    confirmatory_manifest = json.loads(
        (
            confirmatory / "confirmatory_evidence_manifest.json"
        ).read_text(encoding="utf-8")
    )
    confirmatory_root = tmp_path / assets.CONFIRMATORY_SCENARIO_ID
    for alias, relative in assets.CONFIRMATORY_SOURCE_RUN_PATHS.items():
        path = confirmatory_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"source:{alias}".encode("utf-8"))
        assert (
            _sha(path)
            == confirmatory_manifest["source_artifact_sha256"][alias]
        )
    return historical, confirmatory


def test_generate_v13_assets_are_hash_bound_public_safe_and_deterministic(
    tmp_path: Path,
) -> None:
    historical, confirmatory = _fixtures(tmp_path)
    first = tmp_path / "assets-first"
    second = tmp_path / "assets-second"

    first_manifest = assets.generate_assets(historical, confirmatory, first)
    second_manifest = assets.generate_assets(historical, confirmatory, second)

    assert first_manifest["validation_status"] == "PASS"
    assert first_manifest["confirmatory_seed"] == 202611
    assert first_manifest["pr_auc_definition"] == assets.PR_AUC_DEFINITION
    assert first_manifest["generated_files"] == second_manifest["generated_files"]
    assert (first / "figures" / "Fig_v13_confirmatory_calibration.pdf").is_file()
    assert (first / "tables" / "Table_v13_confirmatory_result.tex").is_file()
    for stem in [
        "Fig4_feature_importance",
        "Fig5_permutation_importance",
        "Fig8_ablation",
    ]:
        assert (first / "figures" / f"{stem}.png").is_file()
        assert (first / "figures" / f"{stem}.pdf").is_file()
        assert (
            first / "figures" / "source_data" / f"{stem}_source.csv"
        ).is_file()
        caption = json.loads(
            (
                first
                / "figures"
                / "captions"
                / f"{stem}_caption.json"
            ).read_text(encoding="utf-8")
        )
        assert caption["run_ids"]
        assert caption["source_artifact_sha256"]
        assert caption["generation_script"] == (
            "scripts/generate_v13_manuscript_assets.py"
        )
    assert (first / "tables" / "Table8_temporal_ablation.tex").is_file()
    assert (
        first / "tables" / "Table5_operational_thresholds.tex"
    ).is_file()
    assert len(first_manifest["figures"]) == 6
    assert len(first_manifest["tables"]) == 6
    confirmatory_table = next(
        record
        for record in first_manifest["tables"]
        if record["table_id"] == "Table_v13_confirmatory_result"
    )
    assert confirmatory_table["run_ids"]["combined_run_id"].endswith(
        ":exp_confirmatory_202611"
    )
    assert confirmatory_table["generation_script"] == (
        "scripts/generate_v13_manuscript_assets.py"
    )
    assert confirmatory_table["render_function"] == "_confirmatory_tex"
    assert confirmatory_table["generation_argv"]
    disclosure = json.loads(
        (first / "v13_reporting_disclosures.json").read_text(encoding="utf-8")
    )
    assert (
        disclosure["overall_pr_auc_comparison"]["status"]
        == assets.OVERALL_PR_COMPARABILITY
    )
    assert (
        disclosure["overall_pr_auc_comparison"]["direct_numeric_delta_available"]
        is True
    )
    assert (
        disclosure["noncomparable_pr_derived_fields"]["numeric_delta_policy"]
        == "withheld"
    )
    comparison = pd.read_csv(
        first
        / "tables"
        / "source_data"
        / "Table_v13_leakage_correction_summary_source.csv"
    )
    overall = comparison.loc[comparison["metric"].eq("pr_auc")].iloc[0]
    assert overall["comparability_status"] == assets.OVERALL_PR_COMPARABILITY
    assert not pd.isna(overall["mean_delta_corrected_minus_old"])
    assert not pd.isna(overall["old_legacy_reported_mean"])
    assert (
        overall["old_legacy_reported_value_role"]
        == "context_only_not_used_in_comparable_delta"
    )
    withheld_rows = comparison["metric"].isin(assets.PR_DERIVED_KEYS)
    assert comparison.loc[withheld_rows, "mean_delta_corrected_minus_old"].isna().all()
    assert set(comparison.loc[withheld_rows, "comparability_status"]) == {
        assets.PR_NONCOMPARABILITY
    }
    assert dict(zip(comparison["metric"], comparison["unit"], strict=True)) == (
        assets.HISTORICAL_COMPARISON_METRIC_UNITS
    )
    mechanism = pd.read_csv(
        first
        / "tables"
        / "source_data"
        / "Table_v13_corrected_mechanism_summary_source.csv"
    )
    assert (
        mechanism["metric_unit"]
        .eq(
            mechanism["metric"].map(
                assets.HISTORICAL_MECHANISM_METRIC_UNITS
            )
        )
        .all()
    )
    for path in first.rglob("*.csv"):
        columns = {assets._normalize_column(value) for value in pd.read_csv(path)}
        assert not columns.intersection(assets.PROHIBITED_PUBLIC_COLUMNS)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("seed", 199901, "Historical seed mismatch"),
        ("selection_metric", "pr_auc", "selection metric/unit contract"),
        ("selection_metric_unit", "yen", "selection metric/unit contract"),
    ],
)
def test_historical_identity_contract_fails_closed(
    tmp_path: Path,
    column: str,
    value: object,
    message: str,
) -> None:
    historical, confirmatory = _fixtures(tmp_path)
    path = historical / "ten_scenario_corrected_values.csv"
    frame = pd.read_csv(path)
    frame.loc[0, column] = value
    frame.to_csv(path, index=False)
    _write_historical_manifest(historical)

    with pytest.raises(ValueError, match=message):
        assets.generate_assets(historical, confirmatory, tmp_path / "assets")


def test_historical_checksum_tampering_fails_closed(tmp_path: Path) -> None:
    historical, confirmatory = _fixtures(tmp_path)
    path = historical / "ten_scenario_corrected_values.csv"
    path.write_bytes(path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        assets.generate_assets(historical, confirmatory, tmp_path / "assets")


def test_noncomparable_pr_delta_cannot_be_reported_as_leakage_effect(
    tmp_path: Path,
) -> None:
    historical, confirmatory = _fixtures(tmp_path)
    comparison_path = historical / "old_vs_corrected_leakage_comparison.csv"
    comparison = pd.read_csv(comparison_path)
    comparison.loc[0, "delta_mechanism_macro_pr_auc"] = -0.2
    comparison.to_csv(comparison_path, index=False)
    payload_path = historical / "old_vs_corrected_leakage_comparison.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["comparison_csv_sha256"] = _sha(comparison_path)
    _write_json(payload_path, payload)
    _write_historical_manifest(historical)

    with pytest.raises(ValueError, match="must be withheld as noncomparable"):
        assets.generate_assets(historical, confirmatory, tmp_path / "assets")


def test_overall_pr_delta_must_use_common_average_precision_definition(
    tmp_path: Path,
) -> None:
    historical, confirmatory = _fixtures(tmp_path)
    comparison_path = historical / "old_vs_corrected_leakage_comparison.csv"
    comparison = pd.read_csv(comparison_path)
    comparison.loc[0, "delta_pr_auc"] = -0.2
    comparison.to_csv(comparison_path, index=False)
    payload_path = historical / "old_vs_corrected_leakage_comparison.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["comparison_csv_sha256"] = _sha(comparison_path)
    _write_json(payload_path, payload)
    _write_historical_manifest(historical)

    with pytest.raises(ValueError, match="common average-precision definition"):
        assets.generate_assets(historical, confirmatory, tmp_path / "assets")


def test_absolute_jpy_delta_allows_only_sub_micro_yen_csv_rounding(
    tmp_path: Path,
) -> None:
    historical, _ = _fixtures(tmp_path)
    comparison_path = historical / "old_vs_corrected_leakage_comparison.csv"
    comparison = pd.read_csv(comparison_path)
    key = "ablation_all_features_mean_amount_recovered_at_1pct"
    comparison.loc[0, f"old_{key}"] = 24_499_074.333333332
    comparison.loc[0, f"corrected_{key}"] = 24_629_700.0
    comparison.loc[0, f"delta_{key}"] = 130_625.66666666791
    comparison.to_csv(comparison_path, index=False)
    payload_path = historical / "old_vs_corrected_leakage_comparison.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["comparison_csv_sha256"] = _sha(comparison_path)
    _write_json(payload_path, payload)

    assets._validate_comparison(
        pd.read_csv(comparison_path),
        payload,
        comparison_path,
    )

    comparison.loc[0, f"delta_{key}"] += 1e-4
    comparison.to_csv(comparison_path, index=False)
    payload["comparison_csv_sha256"] = _sha(comparison_path)
    with pytest.raises(ValueError, match="Comparable correction delta"):
        assets._validate_comparison(
            pd.read_csv(comparison_path),
            payload,
            comparison_path,
        )


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("scenario_seed", 202609, "identity, seed, or access"),
        ("selection_metric", "pr_auc", "selection metric/unit contract"),
        ("selection_metric_unit", "yen", "selection metric/unit contract"),
        ("pr_auc_definition", "trapezoidal", "identity, seed, or access"),
    ],
)
def test_confirmatory_seed_and_metric_contracts_fail_closed(
    tmp_path: Path,
    column: str,
    value: object,
    message: str,
) -> None:
    historical, confirmatory = _fixtures(tmp_path)
    path = confirmatory / "confirmatory_result.csv"
    frame = pd.read_csv(path)
    frame.loc[0, column] = value
    frame.to_csv(path, index=False)
    _write_confirmatory_manifest(confirmatory)

    with pytest.raises(ValueError, match=message):
        assets.generate_assets(historical, confirmatory, tmp_path / "assets")


def test_confirmatory_checksum_and_source_ledger_fail_closed(
    tmp_path: Path,
) -> None:
    historical, confirmatory = _fixtures(tmp_path)
    path = confirmatory / "confirmatory_result.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        assets.generate_assets(historical, confirmatory, tmp_path / "first")

    _write_confirmatory_manifest(confirmatory)
    manifest_path = confirmatory / "confirmatory_evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["source_artifact_sha256"]["inner_cv_trials.csv"]
    _write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="source-artifact hash ledger"):
        assets.generate_assets(historical, confirmatory, tmp_path / "second")


def test_output_directory_is_never_silently_overwritten(tmp_path: Path) -> None:
    historical, confirmatory = _fixtures(tmp_path)
    destination = tmp_path / "assets"
    assets.generate_assets(historical, confirmatory, destination)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        assets.generate_assets(historical, confirmatory, destination)


def test_primary_explainability_inputs_reject_forbidden_labels(
    tmp_path: Path,
) -> None:
    historical, confirmatory = _fixtures(tmp_path)
    path = historical / "primary_corrected_model_attribution.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "transformed_feature_name"] = (
        "cat__episode_type_phantom_short_episode"
    )
    frame.to_csv(path, index=False)
    metadata_path = (
        historical / "primary_corrected_diagnostic_metadata.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["public_artifact_sha256"][path.name] = _sha(path)
    _write_json(metadata_path, metadata)
    _write_historical_manifest(historical)

    with pytest.raises(ValueError, match="forbidden simulator labels"):
        assets.generate_assets(
            historical,
            confirmatory,
            tmp_path / "assets",
        )


def test_primary_permutation_baseline_and_ablation_denominator_fail_closed(
    tmp_path: Path,
) -> None:
    historical, confirmatory = _fixtures(tmp_path)
    permutation_path = (
        historical / "primary_corrected_permutation_importance.csv"
    )
    permutation = pd.read_csv(permutation_path)
    permutation.loc[0, "baseline_metric_value"] += 0.01
    permutation.to_csv(permutation_path, index=False)
    metadata_path = (
        historical / "primary_corrected_diagnostic_metadata.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["public_artifact_sha256"][permutation_path.name] = _sha(
        permutation_path
    )
    _write_json(metadata_path, metadata)
    _write_historical_manifest(historical)
    with pytest.raises(ValueError, match="repeats/baseline"):
        assets.generate_assets(
            historical,
            confirmatory,
            tmp_path / "first",
        )

    denominator_root = tmp_path / "denominator_case"
    denominator_root.mkdir()
    historical, confirmatory = _fixtures(denominator_root)
    ablation_path = historical / "primary_corrected_ablation_summary.csv"
    ablation = pd.read_csv(ablation_path)
    ablation.loc[
        ablation["ablation_group"].eq("minus_graph"),
        "normalization_denominator_value_yen",
    ] *= 2
    ablation.to_csv(ablation_path, index=False)
    metadata_path = (
        historical / "primary_corrected_diagnostic_metadata.json"
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["public_artifact_sha256"][ablation_path.name] = _sha(
        ablation_path
    )
    _write_json(metadata_path, metadata)
    _write_historical_manifest(historical)
    with pytest.raises(ValueError, match="normalization denominator"):
        assets.generate_assets(
            historical,
            confirmatory,
            tmp_path / "second",
        )
