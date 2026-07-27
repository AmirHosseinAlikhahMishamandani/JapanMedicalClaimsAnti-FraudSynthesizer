"""Aggregate independent full-pipeline seed results without silent exclusion."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.ml.metric_contract import (
    metric_unit,
    resolve_metric_column,
    validate_selection_metric_frame,
)
from japan_claims_anti_fraud.ml.evaluate import pr_auc as average_precision
from japan_claims_anti_fraud.ml.frozen_protocol import (
    CANONICAL_FRAUD_MECHANISMS,
    CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM,
)


class IncompleteSeedSetError(RuntimeError):
    """Raised after writing an incomplete audit when five valid seeds are absent."""


CORRECTED_HISTORICAL_SCENARIO_IDS = (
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

PR_DERIVED_COMPARISON_KEYS = frozenset(
    {
        "mechanism_macro_pr_auc",
        "ablation_all_features_mean_pr_auc",
    }
)
OLD_PR_AUC_DEFINITION = (
    "legacy_trapezoidal_precision_recall_integral_without_origin"
)
CORRECTED_PR_AUC_DEFINITION = (
    "sklearn_average_precision_score_non_interpolated"
)
PR_AUC_COMPARABILITY_STATUS = (
    "NOT_COMPARABLE_METRIC_IMPLEMENTATION_CHANGED"
)
OVERALL_PR_AUC_COMPARABILITY_STATUS = (
    "COMPARABLE_COMMON_AVERAGE_PRECISION_DEFINITION"
)
PRIMARY_DIAGNOSTIC_SCENARIO_ID = "primary_seed_202604"
PRIMARY_DIAGNOSTIC_EVIDENCE_ROLE = (
    "corrected_historical_diagnostic_supporting"
)
MULTI_SEED_EXCLUSION_COLUMNS = (
    "scenario_dir",
    "status",
    "reason_type",
    "scientific_reason",
)
CORRECTED_HISTORICAL_AGGREGATE_SCHEMA = (
    "ten-scenario-corrected-aggregate-v2"
)
CORRECTED_HISTORICAL_SUMMARY_COUNT_FIELD = "n_scenarios"
CORRECTED_HISTORICAL_COMPARISON_METRIC_UNITS = {
    "development_selection_value": "JPY",
    "pr_auc": "unitless",
    "roc_auc": "unitless",
    "brier_score": "squared_probability",
    "ece": "probability",
    "precision_at_1pct": "proportion",
    "recall_at_1pct": "proportion",
    "fraud_amount_recovered_at_1pct": "JPY",
    "mechanism_macro_pr_auc": "unitless",
    "mechanism_macro_precision_at_1pct": "proportion",
    "mechanism_total_amount_recovered_at_1pct": "JPY",
    "ablation_all_features_mean_pr_auc": "unitless",
    "ablation_all_features_mean_amount_recovered_at_1pct": "JPY",
}
PRIMARY_DIAGNOSTIC_PUBLIC_FILES = (
    "primary_corrected_model_attribution.csv",
    "primary_corrected_permutation_importance.csv",
    "primary_corrected_ablation_summary.csv",
    "primary_corrected_diagnostic_metadata.json",
)
_FORBIDDEN_EXPLAINABILITY_TERMS = frozenset(
    {
        "fraud",
        "duplicate",
        "near_duplicate",
        "phantom",
        "collusion",
        "upcoding",
        "unbundling",
        "overprescribing",
        "excessive_testing",
        "injected",
        "injection",
        "mutation",
        "label",
        "target",
        "simulator",
        "phantom_short_episode",
        "adjacent_month_duplicate_episode",
        *CANONICAL_FRAUD_MECHANISMS,
        *(
            subtype
            for values in CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM.values()
            for subtype in values
        ),
    }
)


def aggregate_primary_seed_results(
    scenario_dirs: list[str | Path],
    output_dir: str | Path,
    *,
    required_seed_count: int = 5,
    require_readiness_pass: bool = True,
) -> dict[str, object]:
    """Write per-seed and aggregate metrics for independent pipeline seeds."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_rows: list[dict[str, object]] = []
    mechanism_frames: list[pd.DataFrame] = []
    fraud_mechanism_frames: list[pd.DataFrame] = []
    fraud_subtype_frames: list[pd.DataFrame] = []
    fidelity_frames: list[pd.DataFrame] = []
    exclusions: list[dict[str, object]] = []
    seen_seeds: set[int] = set()
    seen_scenario_ids: set[str] = set()
    for raw_directory in scenario_dirs:
        directory = Path(raw_directory)
        try:
            row, mechanisms, fraud_mechanisms, fraud_subtypes, fidelity_values = _read_seed(
                directory,
                require_readiness_pass=require_readiness_pass,
            )
            seed = int(row["seed"])
            scenario_id = str(row["scenario_id"])
            duplicate_reasons = []
            if seed in seen_seeds:
                duplicate_reasons.append(f"generation seed {seed} is duplicated")
            if scenario_id in seen_scenario_ids:
                duplicate_reasons.append(f"scenario_id {scenario_id!r} is duplicated")
            if duplicate_reasons:
                exclusions.append(
                    {
                        "scenario_dir": str(directory),
                        "status": "EXCLUDED_NONINDEPENDENT_DUPLICATE",
                        "reason_type": "DuplicateIndependentSeed",
                        "scientific_reason": "; ".join(duplicate_reasons),
                    }
                )
                continue
            seen_seeds.add(seed)
            seen_scenario_ids.add(scenario_id)
            seed_rows.append(row)
            fidelity_frames.append(fidelity_values)
            if not mechanisms.empty:
                mechanisms.insert(0, "scenario_id", row["scenario_id"])
                mechanisms.insert(1, "seed", row["seed"])
                mechanism_frames.append(mechanisms)
            for frame, destination in [
                (fraud_mechanisms, fraud_mechanism_frames),
                (fraud_subtypes, fraud_subtype_frames),
            ]:
                if not frame.empty:
                    frame.insert(0, "scenario_id", row["scenario_id"])
                    frame.insert(1, "seed", row["seed"])
                    destination.append(frame)
        except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
            exclusions.append(
                {
                    "scenario_dir": str(directory),
                    "status": "EXCLUDED_INVALID_OR_INCOMPLETE",
                    "reason_type": type(exc).__name__,
                    "scientific_reason": str(exc),
                }
            )

    seed_values = pd.DataFrame(seed_rows)
    seed_values.to_csv(output_dir / "multi_seed_values.csv", index=False)
    pd.DataFrame(
        exclusions,
        columns=MULTI_SEED_EXCLUSION_COLUMNS,
    ).to_csv(output_dir / "multi_seed_exclusions.csv", index=False)
    summary = _numeric_summary(seed_values)
    summary.to_csv(output_dir / "multi_seed_summary.csv", index=False)
    mechanisms = pd.concat(mechanism_frames, ignore_index=True, sort=False) if mechanism_frames else pd.DataFrame()
    mechanisms.to_csv(output_dir / "multi_seed_per_mechanism_values.csv", index=False)
    mechanism_summary = _mechanism_summary(mechanisms)
    mechanism_summary.to_csv(output_dir / "multi_seed_per_mechanism_summary.csv", index=False)
    fraud_mechanisms = (
        pd.concat(fraud_mechanism_frames, ignore_index=True, sort=False)
        if fraud_mechanism_frames
        else pd.DataFrame()
    )
    fraud_mechanisms.to_csv(output_dir / "multi_seed_fraud_mechanism_values.csv", index=False)
    _fraud_accounting_summary(fraud_mechanisms, "fraud_mechanism").to_csv(
        output_dir / "multi_seed_fraud_mechanism_summary.csv",
        index=False,
    )
    fraud_subtypes = (
        pd.concat(fraud_subtype_frames, ignore_index=True, sort=False)
        if fraud_subtype_frames
        else pd.DataFrame()
    )
    fraud_subtypes.to_csv(output_dir / "multi_seed_fraud_subtype_values.csv", index=False)
    _fraud_accounting_summary(fraud_subtypes, "fraud_subtype").to_csv(
        output_dir / "multi_seed_fraud_subtype_summary.csv",
        index=False,
    )
    fidelity_values = (
        pd.concat(fidelity_frames, ignore_index=True, sort=False)
        if fidelity_frames
        else pd.DataFrame()
    )
    fidelity_values.to_csv(output_dir / "multi_seed_fidelity_values.csv", index=False)
    _fidelity_summary(fidelity_values).to_csv(
        output_dir / "multi_seed_fidelity_summary.csv",
        index=False,
    )
    complete = len(seed_values) == int(required_seed_count) and len(exclusions) == 0
    manifest = {
        "schema_version": "multi-seed-aggregate-v3",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "required_seed_count": int(required_seed_count),
        "included_seed_count": int(len(seed_values)),
        "excluded_seed_count": int(len(exclusions)),
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "aggregation_statistics": ["mean", "sample_standard_deviation", "minimum", "maximum", "median"],
        "independent_generation_seeds": sorted(pd.to_numeric(seed_values.get("seed", pd.Series(dtype=int)), errors="coerce").dropna().astype(int).tolist()),
        "source_scenario_completion_sha256": {
            str(row["scenario_id"]): str(row["scenario_completion_sha256"])
            for row in seed_rows
        },
        "source_fidelity_report_sha256": _source_fidelity_hashes(fidelity_values),
        "model_bootstrap_substituted_for_generation_seeds": False,
        "artifact_sha256": {
            name: _sha256(output_dir / name)
            for name in [
                "multi_seed_values.csv",
                "multi_seed_summary.csv",
                "multi_seed_exclusions.csv",
                "multi_seed_per_mechanism_values.csv",
                "multi_seed_per_mechanism_summary.csv",
                "multi_seed_fraud_mechanism_values.csv",
                "multi_seed_fraud_mechanism_summary.csv",
                "multi_seed_fraud_subtype_values.csv",
                "multi_seed_fraud_subtype_summary.csv",
                "multi_seed_fidelity_values.csv",
                "multi_seed_fidelity_summary.csv",
            ]
        },
    }
    _write_json_atomic(output_dir / "multi_seed_manifest.json", manifest)
    if not complete:
        raise IncompleteSeedSetError(
            f"Required {required_seed_count} complete primary seeds; included {len(seed_values)} and excluded {len(exclusions)}."
        )
    return manifest


def aggregate_corrected_historical_scenarios(
    corrected_root: str | Path,
    old_root: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    """Build the required ten-scenario aggregate and correction audit."""

    corrected_root = Path(corrected_root)
    old_root = Path(old_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    mechanism_frames: list[pd.DataFrame] = []
    comparisons: list[dict[str, object]] = []
    comparison_details: dict[str, object] = {}
    source_hashes: dict[str, str] = {}
    source_reuse_hashes: dict[str, str] = {}
    for scenario_id in CORRECTED_HISTORICAL_SCENARIO_IDS:
        corrected = corrected_root / scenario_id
        old = old_root / scenario_id
        (
            row,
            mechanisms,
            _,
            _,
            _,
        ) = _read_seed(corrected, require_readiness_pass=True)
        row["evidence_role"] = PRIMARY_DIAGNOSTIC_EVIDENCE_ROLE
        row["pr_auc_definition"] = CORRECTED_PR_AUC_DEFINITION
        rows.append(row)
        if not mechanisms.empty:
            mechanisms = mechanisms.copy()
            mechanisms.insert(0, "scenario_id", scenario_id)
            mechanisms.insert(1, "seed", int(row["seed"]))
            mechanism_frames.append(mechanisms)
        _validate_historical_model_source(old)
        completion_path = corrected / "scenario_completion.json"
        source_hashes[scenario_id] = _sha256(completion_path)
        reuse_path = corrected / "generate" / "historical_generation_reuse_manifest.json"
        _validate_historical_generation_reuse(
            reuse_path,
            old_scenario_dir=old,
        )
        source_reuse_hashes[scenario_id] = _sha256(reuse_path)
        comparison_row, comparison_detail = _old_vs_corrected_record(
            scenario_id,
            old,
            corrected,
        )
        source_bindings = {
            "old_scenario_completion_sha256": _sha256(
                old / "scenario_completion.json"
            ),
            "old_model_checkpoint_sha256": _sha256(
                old / "checkpoints" / "model.json"
            ),
            "corrected_scenario_completion_sha256": _sha256(
                corrected / "scenario_completion.json"
            ),
            "corrected_model_checkpoint_sha256": _sha256(
                corrected / "checkpoints" / "model.json"
            ),
        }
        comparison_row.update(source_bindings)
        comparison_detail["source_scenario_bindings"] = source_bindings
        comparisons.append(comparison_row)
        comparison_details[scenario_id] = comparison_detail

    values = pd.DataFrame(rows)
    values_path = output_dir / "ten_scenario_corrected_values.csv"
    values.to_csv(values_path, index=False)
    summary_path = output_dir / "ten_scenario_corrected_summary.csv"
    corrected_summary = _numeric_summary(
        values,
        count_column=CORRECTED_HISTORICAL_SUMMARY_COUNT_FIELD,
        metric_unit_resolver=_corrected_historical_metric_unit,
    )
    corrected_summary.to_csv(summary_path, index=False)
    mechanism_values = (
        pd.concat(mechanism_frames, ignore_index=True, sort=False)
        if mechanism_frames
        else pd.DataFrame()
    )
    mechanism_values_path = output_dir / "ten_scenario_per_mechanism_values.csv"
    mechanism_values.to_csv(mechanism_values_path, index=False)
    mechanism_summary_path = output_dir / "ten_scenario_per_mechanism_summary.csv"
    mechanism_summary = _mechanism_summary(
        mechanism_values,
        count_column=CORRECTED_HISTORICAL_SUMMARY_COUNT_FIELD,
        metric_unit_resolver=_corrected_historical_metric_unit,
    )
    mechanism_summary.to_csv(
        mechanism_summary_path,
        index=False,
    )
    comparison_path = output_dir / "old_vs_corrected_leakage_comparison.csv"
    pd.DataFrame(comparisons).to_csv(comparison_path, index=False)
    comparison_json_path = (
        output_dir / "old_vs_corrected_leakage_comparison.json"
    )
    comparison_payload = {
        "schema_version": "old-vs-corrected-leakage-comparison-v2",
        "status": "COMPLETE",
        "purpose": (
            "Post hoc correction audit only; no prior final-period result was "
            "used for corrected model or policy selection."
        ),
        "old_evidence_status": "WITHDRAWN_CONTAMINATED_MODEL_INPUTS",
        "corrected_evidence_status": (
            "HISTORICAL_DIAGNOSTIC_SUPPORTING_WITH_PRIOR_FINAL_ACCESS"
        ),
        "scenario_count": len(comparisons),
        "comparison_csv_sha256": _sha256(comparison_path),
        "scenarios": comparison_details,
        "pr_auc_comparability": {
            "status": OVERALL_PR_AUC_COMPARABILITY_STATUS,
            "common_comparison_definition": CORRECTED_PR_AUC_DEFINITION,
            "old_reported_definition": OLD_PR_AUC_DEFINITION,
            "old_comparable_value_method": (
                "post_hoc_recomputation_from_withdrawn_calibrated_scores"
            ),
            "corrected_reported_definition": CORRECTED_PR_AUC_DEFINITION,
            "direct_overall_pr_auc_delta_available": True,
        },
        "noncomparable_pr_derived_fields": {
            "status": PR_AUC_COMPARABILITY_STATUS,
            "affected_fields": sorted(PR_DERIVED_COMPARISON_KEYS),
            "delta_policy": "withheld_not_attributed_to_leakage_correction",
        },
        "permutation_importance_comparability": {
            "status": "QUALITATIVE_ONLY_SCORE_SCALE_CHANGED",
            "old_score_scale": "raw_model_probability",
            "corrected_score_scale": "frozen_calibrated_probability",
            "delta_policy": "no_numeric_cross-version_delta",
        },
        "known_removed_descriptors": [
            "episode_type_phantom_short_episode",
            "episode_type_adjacent_month_duplicate_episode",
        ],
    }
    _write_json_atomic(comparison_json_path, comparison_payload)
    primary_diagnostic_metadata = _write_primary_corrected_diagnostic_bundle(
        corrected_root / PRIMARY_DIAGNOSTIC_SCENARIO_ID,
        output_dir,
    )
    aggregate_run_id = (
        "ten-scenario-corrected-"
        + hashlib.sha256(
            json.dumps(
                {
                    "scenario_completion_sha256": source_hashes,
                    "generation_reuse_sha256": source_reuse_hashes,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:20]
    )
    manifest = {
        "schema_version": CORRECTED_HISTORICAL_AGGREGATE_SCHEMA,
        "status": "COMPLETE",
        "evidence_role": PRIMARY_DIAGNOSTIC_EVIDENCE_ROLE,
        "pr_auc_definition": CORRECTED_PR_AUC_DEFINITION,
        "summary_count_field": CORRECTED_HISTORICAL_SUMMARY_COUNT_FIELD,
        "comparison_metric_units": (
            CORRECTED_HISTORICAL_COMPARISON_METRIC_UNITS
        ),
        "scenario_ids": list(CORRECTED_HISTORICAL_SCENARIO_IDS),
        "scenario_count": len(rows),
        "confirmatory_scenario_included": False,
        "aggregate_run_id": aggregate_run_id,
        "source_scenario_completion_sha256": source_hashes,
        "source_generation_reuse_manifest_sha256": source_reuse_hashes,
        "primary_diagnostic_scenario_id": PRIMARY_DIAGNOSTIC_SCENARIO_ID,
        "primary_diagnostic_run_ids": primary_diagnostic_metadata[
            "run_ids"
        ],
        "primary_diagnostic_source_artifact_sha256": (
            primary_diagnostic_metadata["source_artifact_sha256"]
        ),
        "artifact_sha256": {
            values_path.name: _sha256(values_path),
            summary_path.name: _sha256(summary_path),
            mechanism_values_path.name: _sha256(mechanism_values_path),
            mechanism_summary_path.name: _sha256(mechanism_summary_path),
            comparison_path.name: _sha256(comparison_path),
            comparison_json_path.name: _sha256(comparison_json_path),
            **{
                name: _sha256(output_dir / name)
                for name in PRIMARY_DIAGNOSTIC_PUBLIC_FILES
            },
        },
    }
    manifest_path = output_dir / "ten_scenario_corrected_manifest.json"
    _write_json_atomic(manifest_path, manifest)
    return manifest


def _write_primary_corrected_diagnostic_bundle(
    scenario_dir: Path,
    output_dir: Path,
) -> dict[str, object]:
    """Project the corrected primary explainability evidence without row data."""

    _validate_historical_model_source(scenario_dir)
    model_dir = scenario_dir / "model"
    generation_manifest_path = scenario_dir / "generate" / "manifest.json"
    experiment_path = model_dir / "experiment_manifest.json"
    freeze_path = model_dir / "frozen_policy.json"
    resolved_path = model_dir / "resolved_ml_config.json"
    frozen_features_path = model_dir / "frozen_feature_list.json"
    transformed_audit_path = model_dir / "fitted_transformed_feature_audit.csv"
    transformed_contract_path = (
        model_dir / "fitted_transformed_feature_contract.json"
    )
    attribution_path = model_dir / "model_feature_importance.csv"
    permutation_path = model_dir / "permutation_importance.csv"
    ablation_path = model_dir / "ablation_metrics.csv"
    ablation_summary_path = model_dir / "ablation_delta_vs_baseline.csv"
    metrics_path = model_dir / "metrics_summary.csv"
    source_paths = {
        "scenario_manifest.json": scenario_dir / "scenario_manifest.json",
        "scenario_completion.json": scenario_dir / "scenario_completion.json",
        "checkpoints/model.json": scenario_dir / "checkpoints" / "model.json",
        "generate/manifest.json": generation_manifest_path,
        "model/experiment_manifest.json": experiment_path,
        "model/frozen_policy.json": freeze_path,
        "model/resolved_ml_config.json": resolved_path,
        "model/frozen_feature_list.json": frozen_features_path,
        "model/fitted_transformed_feature_audit.csv": transformed_audit_path,
        "model/fitted_transformed_feature_contract.json": transformed_contract_path,
        "model/model_feature_importance.csv": attribution_path,
        "model/permutation_importance.csv": permutation_path,
        "model/ablation_metrics.csv": ablation_path,
        "model/ablation_delta_vs_baseline.csv": ablation_summary_path,
        "model/metrics_summary.csv": metrics_path,
    }
    missing = [name for name, path in source_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Corrected primary diagnostic evidence is incomplete: "
            + ", ".join(missing)
        )

    generation = _read_json_required(generation_manifest_path)
    experiment = _read_json_required(experiment_path)
    freeze = _read_json_required(freeze_path)
    resolved = _read_json_required(resolved_path)
    frozen_features = _read_json_required(frozen_features_path)
    transformed_contract = _read_json_required(transformed_contract_path)
    generation_run_id = str(generation.get("run_id", "")).strip()
    model_experiment_id = str(experiment.get("experiment_id", "")).strip()
    if not generation_run_id or not model_experiment_id:
        raise ValueError(
            "Corrected primary diagnostic evidence lacks generation/model run IDs."
        )
    run_id = f"{generation_run_id}:{model_experiment_id}"

    raw_feature_names = frozen_features.get("features")
    if (
        not isinstance(raw_feature_names, list)
        or not raw_feature_names
        or len(raw_feature_names) != len(set(map(str, raw_feature_names)))
        or int(frozen_features.get("feature_count", -1))
        != len(raw_feature_names)
    ):
        raise ValueError("Corrected primary frozen feature list is invalid.")
    raw_feature_names = [str(value) for value in raw_feature_names]

    transformed_audit = pd.read_csv(transformed_audit_path)
    required_transformed = {
        "position",
        "transformed_feature_name",
        "field_or_value_leakage_scan_status",
        "final_disposition",
    }
    if (
        transformed_contract.get("status") != "PASS"
        or int(
            transformed_contract.get("blocked_transformed_feature_count", -1)
        )
        != 0
        or transformed_contract.get("audit_csv_sha256")
        != _sha256(transformed_audit_path)
        or not required_transformed.issubset(transformed_audit.columns)
        or transformed_audit.empty
        or transformed_audit["transformed_feature_name"].astype(str).duplicated().any()
        or not transformed_audit[
            "field_or_value_leakage_scan_status"
        ]
        .astype(str)
        .eq("PASS")
        .all()
        or not transformed_audit["final_disposition"]
        .astype(str)
        .eq("MODEL_VISIBLE")
        .all()
    ):
        raise ValueError(
            "Corrected primary transformed-feature contract is incomplete or blocked."
        )
    transformed_audit = transformed_audit.sort_values(
        "position", kind="stable"
    )
    transformed_feature_names = (
        transformed_audit["transformed_feature_name"].astype(str).tolist()
    )
    if int(transformed_contract.get("transformed_feature_count", -1)) != len(
        transformed_feature_names
    ):
        raise ValueError(
            "Corrected primary transformed-feature count does not reconcile."
        )
    _reject_forbidden_explainability_names(
        transformed_feature_names,
        context="corrected primary transformed attribution",
    )

    attribution = pd.read_csv(attribution_path)
    selected_model_family = str(experiment.get("best_model", "")).strip()
    if (
        not selected_model_family
        or
        attribution.empty
        or not {"feature", "importance", "method", "status"}.issubset(
            attribution.columns
        )
        or attribution["feature"].astype(str).duplicated().any()
        or set(attribution["feature"].astype(str)) != set(transformed_feature_names)
        or set(attribution["method"].astype(str))
        not in [
            {"native_feature_importance"},
            {"absolute_model_coefficient"},
        ]
        or set(attribution["status"].astype(str)) != {"AVAILABLE"}
    ):
        raise ValueError(
            "Corrected primary fitted-model attribution does not exactly match "
            "the fitted preprocessing output."
        )
    attribution_values = pd.to_numeric(
        attribution["importance"], errors="coerce"
    )
    if (
        attribution_values.isna().any()
        or not np.isfinite(attribution_values).all()
        or (attribution_values < 0).any()
    ):
        raise ValueError(
            "Corrected primary fitted-model attribution is non-finite or negative."
        )
    _reject_forbidden_explainability_names(
        attribution["feature"].astype(str),
        context="corrected primary model attribution",
    )
    attribution = attribution.assign(importance=attribution_values).sort_values(
        ["importance", "feature"],
        ascending=[False, True],
        kind="stable",
    )
    attribution_public = pd.DataFrame(
        {
            "run_id": run_id,
            "scenario_id": PRIMARY_DIAGNOSTIC_SCENARIO_ID,
            "evidence_role": PRIMARY_DIAGNOSTIC_EVIDENCE_ROLE,
            "rank": np.arange(1, len(attribution) + 1),
            "transformed_feature_name": attribution["feature"].astype(str),
            "importance": attribution["importance"].astype(float),
            "method": attribution["method"].astype(str),
            "status": attribution["status"].astype(str),
            "selected_model_family": selected_model_family,
            "feature_name_source": (
                "fitted_preprocessor.get_feature_names_out"
            ),
            "model_fit_scope": (
                "frozen_model_fit_on_pre_final_training_and_calibration_intervals"
            ),
            "score_scale": "not_applicable_model_parameter_attribution",
        }
    )

    metrics = pd.read_csv(metrics_path)
    if len(metrics) != 1 or "pr_auc" not in metrics.columns:
        raise ValueError(
            "Corrected primary final metrics lack one PR-AUC result."
        )
    final_pr_auc = _finite_float(
        metrics.iloc[0]["pr_auc"], "corrected primary final PR AUC"
    )
    permutation = pd.read_csv(permutation_path)
    required_permutation = {
        "feature",
        "importance",
        "importance_std",
        "n_repeats",
        "baseline_metric",
        "baseline_metric_name",
        "score_scale",
        "method",
        "evaluation_scope",
        "calibration_status",
        "baseline_reconciles_with_final_pr_auc",
    }
    if (
        permutation.empty
        or not required_permutation.issubset(permutation.columns)
        or permutation["feature"].astype(str).duplicated().any()
        or set(permutation["feature"].astype(str)) != set(raw_feature_names)
        or set(permutation["baseline_metric_name"].astype(str))
        != {"sklearn_average_precision_score"}
        or set(permutation["score_scale"].astype(str))
        != {"frozen_calibrated_probability"}
        or set(permutation["method"].astype(str))
        != {"repeated_permutation_pr_auc_delta"}
        or set(permutation["evaluation_scope"].astype(str))
        != {"untouched_final_temporal_interval"}
        or not permutation[
            "baseline_reconciles_with_final_pr_auc"
        ].map(_strict_public_bool).all()
    ):
        raise ValueError(
            "Corrected primary permutation importance violates its calibrated "
            "repeated-permutation contract."
        )
    repeats = pd.to_numeric(permutation["n_repeats"], errors="coerce")
    expected_repeats = int(resolved.get("permutation_repeats", -1))
    baseline = pd.to_numeric(permutation["baseline_metric"], errors="coerce")
    importance = pd.to_numeric(permutation["importance"], errors="coerce")
    importance_std = pd.to_numeric(
        permutation["importance_std"], errors="coerce"
    )
    if (
        expected_repeats <= 0
        or set(repeats.dropna().astype(int)) != {expected_repeats}
        or repeats.isna().any()
        or baseline.isna().any()
        or importance.isna().any()
        or importance_std.isna().any()
        or not np.isfinite(
            pd.concat([baseline, importance, importance_std])
        ).all()
        or (importance_std < 0).any()
        or not np.allclose(
            baseline,
            final_pr_auc,
            rtol=0.0,
            atol=1e-15,
        )
    ):
        raise ValueError(
            "Corrected primary permutation baseline/repeat/numeric evidence "
            "does not reconcile."
        )
    _reject_forbidden_explainability_names(
        permutation["feature"].astype(str),
        context="corrected primary permutation importance",
    )
    permutation = permutation.assign(
        importance=importance,
        importance_std=importance_std,
    ).sort_values(
        ["importance", "feature"],
        ascending=[False, True],
        kind="stable",
    )
    permutation_public = pd.DataFrame(
        {
            "run_id": run_id,
            "scenario_id": PRIMARY_DIAGNOSTIC_SCENARIO_ID,
            "evidence_role": PRIMARY_DIAGNOSTIC_EVIDENCE_ROLE,
            "rank": np.arange(1, len(permutation) + 1),
            "raw_feature_name": permutation["feature"].astype(str),
            "mean_pr_auc_decrease": permutation["importance"].astype(float),
            "std_pr_auc_decrease": permutation["importance_std"].astype(float),
            "n_repeats": repeats.loc[permutation.index].astype(int),
            "baseline_metric_name": permutation[
                "baseline_metric_name"
            ].astype(str),
            "baseline_metric_value": baseline.loc[permutation.index].astype(
                float
            ),
            "reported_final_pr_auc": final_pr_auc,
            "pr_auc_definition": CORRECTED_PR_AUC_DEFINITION,
            "score_scale": permutation["score_scale"].astype(str),
            "raw_or_calibrated_scores": "calibrated",
            "method": permutation["method"].astype(str),
            "evaluation_scope": permutation["evaluation_scope"].astype(str),
            "calibration_status": permutation["calibration_status"].astype(str),
            "baseline_reconciles_with_reported_final_pr_auc": True,
        }
    )

    ablation_public = _primary_public_ablation_summary(
        pd.read_csv(ablation_path),
        freeze=freeze,
        resolved=resolved,
        run_id=run_id,
    )
    plan = freeze.get("declared_ablation_plan")
    if (
        not isinstance(plan, dict)
        or plan.get("metrics_sha256") != _sha256(ablation_path)
        or plan.get("summary_sha256") != _sha256(ablation_summary_path)
    ):
        raise ValueError(
            "Corrected primary ablation artifacts are not hash-bound by the "
            "pre-final frozen plan."
        )
    public_frames = {
        "primary_corrected_model_attribution.csv": attribution_public,
        "primary_corrected_permutation_importance.csv": permutation_public,
        "primary_corrected_ablation_summary.csv": ablation_public,
    }
    for name, frame in public_frames.items():
        frame.to_csv(output_dir / name, index=False, lineterminator="\n")

    source_hashes = {
        name: _sha256(path) for name, path in sorted(source_paths.items())
    }
    metadata = {
        "schema_version": "v13-primary-corrected-diagnostic-bundle-v1",
        "status": "PASS",
        "scenario_id": PRIMARY_DIAGNOSTIC_SCENARIO_ID,
        "evidence_role": PRIMARY_DIAGNOSTIC_EVIDENCE_ROLE,
        "run_ids": {
            "generation_run_id": generation_run_id,
            "model_experiment_id": model_experiment_id,
            "combined_run_id": run_id,
        },
        "source_artifact_sha256": source_hashes,
        "public_artifact_sha256": {
            name: _sha256(output_dir / name) for name in public_frames
        },
        "model_attribution_method": sorted(
            set(attribution_public["method"].astype(str))
        ),
        "permutation_method": "repeated_permutation_pr_auc_delta",
        "permutation_score_scale": "frozen_calibrated_probability",
        "permutation_repeats": expected_repeats,
        "ablation_method": (
            "pre_final_temporal_development_feature_family_retraining"
        ),
        "pr_auc_definition": CORRECTED_PR_AUC_DEFINITION,
        "raw_row_level_data_included": False,
        "claim_patient_provider_identifiers_included": False,
    }
    _write_json_atomic(
        output_dir / "primary_corrected_diagnostic_metadata.json",
        metadata,
    )
    return metadata


def _primary_public_ablation_summary(
    ablation: pd.DataFrame,
    *,
    freeze: dict[str, object],
    resolved: dict[str, object],
    run_id: str,
) -> pd.DataFrame:
    """Validate and aggregate pre-final ablation metrics without fallback."""

    plan = freeze.get("declared_ablation_plan")
    if not isinstance(plan, dict):
        raise ValueError("Corrected primary freeze lacks its ablation plan.")
    selection_metric = str(resolved.get("selection_objective", ""))
    selection_unit = metric_unit(selection_metric)
    resolution = resolve_metric_column(
        selection_metric,
        ablation.columns,
        evaluation_scope="primary_corrected_public_ablation",
        originating_config="resolved_ml_config.selection_objective",
    )
    required = {
        "ablation_group",
        "outer_fold",
        "model",
        "feature_count",
        "frozen_feature_count",
        "selected_features",
        "evaluation_scope",
        "pr_auc",
        "amount_recovered_at_1pct",
        resolution.column,
    }
    if ablation.empty or not required.issubset(ablation.columns):
        raise ValueError("Corrected primary ablation metrics are incomplete.")
    groups = [str(value) for value in plan.get("experiments", [])]
    fold_ids = [int(value) for value in plan.get("outer_fold_ids", [])]
    if (
        plan.get("declared_before_final_test_access") is not True
        or plan.get("executed_before_final_test_access") is not True
        or plan.get("enabled") is not True
        or plan.get("evaluation_scope")
        != "development_temporal_outer_folds"
        or plan.get("selection_metric") != selection_metric
        or plan.get("selection_metric_unit") != selection_unit
        or plan.get("metrics_sha256")
        != freeze.get("input_fingerprints", {}).get(
            "ablation_metrics_sha256"
        )
        or not groups
        or not fold_ids
        or set(ablation["ablation_group"].astype(str)) != set(groups)
        or set(pd.to_numeric(ablation["outer_fold"], errors="raise").astype(int))
        != set(fold_ids)
        or ablation.duplicated(["ablation_group", "outer_fold"]).any()
        or set(ablation["evaluation_scope"].astype(str))
        != {"development_temporal_outer_fold"}
    ):
        raise ValueError(
            "Corrected primary ablation plan, scope, or fold coverage is invalid."
        )
    numeric_columns = [
        "pr_auc",
        "amount_recovered_at_1pct",
        resolution.column,
        "feature_count",
        "frozen_feature_count",
    ]
    numeric = ablation[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    if numeric.isna().any().any() or not np.isfinite(numeric).all().all():
        raise ValueError("Corrected primary ablation metrics are non-finite.")
    baseline_rows = ablation.loc[
        ablation["ablation_group"].astype(str).eq("all_features")
    ]
    if len(baseline_rows) != len(fold_ids):
        raise ValueError(
            "Corrected primary ablation lacks the all-features denominator rows."
        )
    amount_denominator = float(
        pd.to_numeric(
            baseline_rows["amount_recovered_at_1pct"], errors="raise"
        ).mean()
    )
    if not np.isfinite(amount_denominator) or amount_denominator <= 0:
        raise ValueError(
            "Corrected primary ablation amount normalization denominator "
            "must be positive."
        )
    rows: list[dict[str, object]] = []
    for group_name in groups:
        group = ablation.loc[
            ablation["ablation_group"].astype(str).eq(group_name)
        ]
        if len(group) != len(fold_ids):
            raise ValueError(
                f"Corrected primary ablation fold coverage is incomplete: {group_name}"
            )
        pr_values = pd.to_numeric(group["pr_auc"], errors="raise")
        amount_values = pd.to_numeric(
            group["amount_recovered_at_1pct"], errors="raise"
        )
        selection_values = pd.to_numeric(
            group[resolution.column], errors="raise"
        )
        feature_counts = pd.to_numeric(
            group["feature_count"], errors="raise"
        ).astype(int)
        frozen_counts = pd.to_numeric(
            group["frozen_feature_count"], errors="raise"
        ).astype(int)
        rows.append(
            {
                "run_id": run_id,
                "scenario_id": PRIMARY_DIAGNOSTIC_SCENARIO_ID,
                "evidence_role": PRIMARY_DIAGNOSTIC_EVIDENCE_ROLE,
                "ablation_group": group_name,
                "model_family": str(group["model"].iloc[0]),
                "feature_count_min": int(feature_counts.min()),
                "feature_count_max": int(feature_counts.max()),
                "corrected_frozen_feature_count": int(frozen_counts.iloc[0]),
                "outer_fold_count": len(group),
                "outer_fold_ids": "|".join(
                    str(value) for value in sorted(fold_ids)
                ),
                "method": (
                    "pre_final_temporal_development_feature_family_retraining"
                ),
                "evaluation_scope": (
                    "pre_final_development_temporal_outer_folds"
                ),
                "score_scale": "raw_model_probability",
                "raw_or_calibrated_scores": "raw",
                "pr_auc_definition": CORRECTED_PR_AUC_DEFINITION,
                "mean_pr_auc": float(pr_values.mean()),
                "std_pr_auc": float(pr_values.std(ddof=1)),
                "amount_recovery_metric": (
                    "exact_fraud_amount_recovered_at_1pct"
                ),
                "mean_fraud_amount_recovered_at_1pct_yen": float(
                    amount_values.mean()
                ),
                "std_fraud_amount_recovered_at_1pct_yen": float(
                    amount_values.std(ddof=1)
                ),
                "normalization_denominator_metric": (
                    "all_features_mean_fraud_amount_recovered_at_1pct_yen"
                ),
                "normalization_denominator_value_yen": amount_denominator,
                "normalized_amount_recovery_vs_all_features": float(
                    amount_values.mean() / amount_denominator
                ),
                "selection_metric": selection_metric,
                "selection_metric_unit": selection_unit,
                "selection_mean": float(selection_values.mean()),
                "selection_std": float(selection_values.std(ddof=1)),
                "metric_fallback_permitted": False,
            }
        )
    return pd.DataFrame(rows)


def _reject_forbidden_explainability_names(
    names: object,
    *,
    context: str,
) -> None:
    normalized_terms = {
        _normalize_explainability_name(value)
        for value in _FORBIDDEN_EXPLAINABILITY_TERMS
    }
    blocked: list[str] = []
    for raw_name in names:
        name = str(raw_name)
        normalized = _normalize_explainability_name(name)
        if any(
            term
            and re.search(
                rf"(?:^|_){re.escape(term)}(?:_|$)",
                normalized,
            )
            for term in normalized_terms
        ):
            blocked.append(name)
    if blocked:
        raise ValueError(
            f"{context} contains simulator/fraud descriptors: {blocked[:10]}"
        )


def _normalize_explainability_name(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    return re.sub(r"[^0-9a-z]+", "_", text).strip("_")


def _strict_public_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"Expected a strict boolean, got {value!r}.")


def _validate_historical_generation_reuse(
    reuse_manifest_path: Path,
    *,
    old_scenario_dir: Path,
) -> None:
    """Require a hash-bound declaration that only generation was reused."""

    reuse = _read_json_required(reuse_manifest_path)
    if (
        reuse.get("schema_version") != "historical-generation-reuse-v1"
        or reuse.get("status") != "PASS"
        or reuse.get("evidence_role")
        != "corrected_historical_diagnostic_supporting"
        or reuse.get("downstream_reuse_permitted") is not False
    ):
        raise ValueError(
            f"Invalid historical generation reuse manifest: {reuse_manifest_path}"
        )
    source = Path(str(reuse.get("source_scenario_dir", "")))
    if source.resolve() != old_scenario_dir.resolve():
        raise ValueError(
            "Historical generation reuse source differs from the declared old "
            f"scenario: {reuse_manifest_path}"
        )
    completion_path = old_scenario_dir / "scenario_completion.json"
    checkpoint_path = old_scenario_dir / "checkpoints" / "generate.json"
    _validate_completion_evidence(
        old_scenario_dir,
        _read_json_required(completion_path),
    )
    if reuse.get("source_scenario_completion_sha256") != _sha256(completion_path):
        raise ValueError(
            f"Historical generation reuse completion hash is stale: {reuse_manifest_path}"
        )
    if reuse.get("source_generate_checkpoint_sha256") != _sha256(checkpoint_path):
        raise ValueError(
            f"Historical generation reuse checkpoint hash is stale: {reuse_manifest_path}"
        )
    checkpoint = _read_json_required(checkpoint_path)
    output_hashes = checkpoint.get("output_hashes")
    if not isinstance(output_hashes, dict) or not output_hashes:
        raise ValueError(
            f"Historical source generate checkpoint has no output hash set: "
            f"{checkpoint_path}"
        )
    normalized_hashes = {
        str(key): str(value)
        for key, value in sorted(output_hashes.items())
    }
    hash_set_sha256 = hashlib.sha256(
        json.dumps(
            normalized_hashes,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if (
        int(reuse.get("verified_source_artifact_count", -1))
        != len(normalized_hashes)
        or reuse.get("source_output_hash_set_sha256") != hash_set_sha256
    ):
        raise ValueError(
            f"Historical generation reuse output hash set is stale: "
            f"{reuse_manifest_path}"
        )


def _old_vs_corrected_record(
    scenario_id: str,
    old_scenario_dir: Path,
    corrected_scenario_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """Summarize every leakage-affected evidence family before and after correction."""

    old = _comparison_snapshot(
        old_scenario_dir / "model",
        legacy_reported_pr_auc=True,
    )
    corrected = _comparison_snapshot(
        corrected_scenario_dir / "model",
        legacy_reported_pr_auc=False,
    )
    numeric_keys = [
        "development_selection_value",
        "pr_auc",
        "roc_auc",
        "brier_score",
        "ece",
        "precision_at_1pct",
        "recall_at_1pct",
        "fraud_amount_recovered_at_1pct",
        "mechanism_macro_pr_auc",
        "mechanism_macro_precision_at_1pct",
        "mechanism_total_amount_recovered_at_1pct",
        "ablation_all_features_mean_pr_auc",
        "ablation_all_features_mean_amount_recovered_at_1pct",
    ]
    row: dict[str, object] = {
        "scenario_id": scenario_id,
        "old_evidence_status": "WITHDRAWN_CONTAMINATED_MODEL_INPUTS",
        "corrected_evidence_status": (
            "HISTORICAL_DIAGNOSTIC_SUPPORTING_WITH_PRIOR_FINAL_ACCESS"
        ),
        "old_selected_model_family": old["summary"]["selected_model_family"],
        "corrected_selected_model_family": corrected["summary"][
            "selected_model_family"
        ],
        "selected_model_family_changed": (
            old["summary"]["selected_model_family"]
            != corrected["summary"]["selected_model_family"]
        ),
        "old_top_model_importance_feature": old["summary"][
            "top_model_importance_feature"
        ],
        "corrected_top_model_importance_feature": corrected["summary"][
            "top_model_importance_feature"
        ],
        "old_top_permutation_feature": old["summary"]["top_permutation_feature"],
        "corrected_top_permutation_feature": corrected["summary"][
            "top_permutation_feature"
        ],
        "old_known_leakage_descriptor_count": old["summary"][
            "known_leakage_descriptor_count"
        ],
        "corrected_known_leakage_descriptor_count": corrected["summary"][
            "known_leakage_descriptor_count"
        ],
        "old_pr_auc_definition": OLD_PR_AUC_DEFINITION,
        "corrected_pr_auc_definition": CORRECTED_PR_AUC_DEFINITION,
        "old_reported_pr_auc": old["summary"]["reported_pr_auc"],
        "corrected_reported_pr_auc": corrected["summary"][
            "reported_pr_auc"
        ],
        "pr_auc_comparability_status": (
            OVERALL_PR_AUC_COMPARABILITY_STATUS
        ),
        "permutation_importance_comparability_status": (
            "QUALITATIVE_ONLY_SCORE_SCALE_CHANGED"
        ),
    }
    deltas: dict[str, float | None] = {}
    for key in numeric_keys:
        old_value = float(old["summary"][key])
        corrected_value = float(corrected["summary"][key])
        row[f"old_{key}"] = old_value
        row[f"corrected_{key}"] = corrected_value
        delta = (
            None
            if key in PR_DERIVED_COMPARISON_KEYS
            else corrected_value - old_value
        )
        row[f"delta_{key}"] = delta
        if key == "pr_auc":
            comparability = OVERALL_PR_AUC_COMPARABILITY_STATUS
        elif key in PR_DERIVED_COMPARISON_KEYS:
            comparability = PR_AUC_COMPARABILITY_STATUS
        else:
            comparability = "COMPARABLE_SAME_DEFINITION"
        row[f"comparability_{key}"] = comparability
        deltas[key] = delta
    detail = {
        "old": old,
        "corrected": corrected,
        "metric_definition_contract": {
            "old_pr_auc_definition": OLD_PR_AUC_DEFINITION,
            "corrected_pr_auc_definition": CORRECTED_PR_AUC_DEFINITION,
            "overall_pr_auc_comparability_status": (
                OVERALL_PR_AUC_COMPARABILITY_STATUS
            ),
            "old_overall_pr_auc_recomputed_from": (
                "withdrawn_calibrated_scores.csv"
            ),
            "noncomparable_pr_derived_field_status": (
                PR_AUC_COMPARABILITY_STATUS
            ),
            "permutation_importance_old_score_scale": "raw_model_probability",
            "permutation_importance_corrected_score_scale": (
                "frozen_calibrated_probability"
            ),
            "permutation_importance_comparability_status": (
                "QUALITATIVE_ONLY_SCORE_SCALE_CHANGED"
            ),
        },
        "delta_corrected_minus_old": deltas,
        "selected_model_family_changed": row["selected_model_family_changed"],
    }
    return row, detail


def _validate_historical_model_source(scenario_dir: Path) -> None:
    """Bind withdrawn comparison inputs to the old model-stage checkpoint."""

    completion_path = scenario_dir / "scenario_completion.json"
    checkpoint_path = scenario_dir / "checkpoints" / "model.json"
    model_dir = scenario_dir / "model"
    completion = _read_json_required(completion_path)
    checkpoint = _read_json_required(checkpoint_path)
    declared_checkpoints = completion.get("stage_checkpoint_sha256")
    if (
        completion.get("status") != "COMPLETE"
        or not isinstance(declared_checkpoints, dict)
        or declared_checkpoints.get("model") != _sha256(checkpoint_path)
        or checkpoint.get("status") != "COMPLETE"
        or checkpoint.get("stage") != "model"
        or checkpoint.get("scenario_id") != scenario_dir.name
        or checkpoint.get("output_hashes") != _tree_hashes(model_dir)
    ):
        raise ValueError(
            "Withdrawn historical model comparison source is not bound to "
            f"its COMPLETE model checkpoint: {scenario_dir}"
        )


def _comparison_snapshot(
    model_dir: Path,
    *,
    legacy_reported_pr_auc: bool,
) -> dict[str, object]:
    """Read a historical model directory without accepting it as valid evidence."""

    metrics_path = model_dir / "metrics_summary.csv"
    topk_path = model_dir / "top_k_metrics.csv"
    comparison_path = model_dir / "model_comparison.csv"
    mechanisms_path = model_dir / "per_mechanism_metrics.csv"
    attribution_path = model_dir / "model_feature_importance.csv"
    permutation_path = model_dir / "permutation_importance.csv"
    ablation_path = model_dir / "ablation_metrics.csv"
    calibrated_scores_path = model_dir / "calibrated_scores.csv"
    required = [
        metrics_path,
        topk_path,
        comparison_path,
        mechanisms_path,
        attribution_path,
        permutation_path,
        ablation_path,
        calibrated_scores_path,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(str(path))

    metrics = pd.read_csv(metrics_path)
    if len(metrics) != 1:
        raise ValueError(f"Expected one metrics row: {metrics_path}")
    metric_row = metrics.iloc[0]
    calibrated_scores = pd.read_csv(calibrated_scores_path)
    if (
        calibrated_scores.empty
        or not {"y_true", "score"}.issubset(calibrated_scores.columns)
    ):
        raise ValueError(
            f"Comparable AP recomputation requires y_true and score: "
            f"{calibrated_scores_path}"
        )
    comparable_pr_auc = float(
        average_precision(
            pd.to_numeric(
                calibrated_scores["y_true"],
                errors="raise",
            ).to_numpy(),
            pd.to_numeric(
                calibrated_scores["score"],
                errors="raise",
            ).to_numpy(),
        )
    )
    reported_pr_auc = _finite_float(
        metric_row["pr_auc"],
        "metrics_summary.pr_auc",
    )
    if not legacy_reported_pr_auc and not np.isclose(
        reported_pr_auc,
        comparable_pr_auc,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "Corrected metrics_summary PR AUC does not reconcile with "
            "non-interpolated average precision from calibrated scores."
        )
    selected_model = str(metric_row["model"])
    comparison = pd.read_csv(comparison_path)
    selected_comparison = comparison.loc[
        comparison["model"].astype(str).eq(selected_model)
    ]
    if len(selected_comparison) != 1:
        raise ValueError(
            f"Expected one development comparison row for {selected_model}: "
            f"{comparison_path}"
        )
    comparison_row = selected_comparison.iloc[0]
    topk = pd.read_csv(topk_path)
    k_values = pd.to_numeric(topk["k"], errors="coerce")
    topk_one_percent = topk.loc[
        np.isclose(k_values, 0.01, rtol=0.0, atol=1e-12)
    ]
    if len(topk_one_percent) != 1:
        raise ValueError(f"Expected one exact k=0.01 row: {topk_path}")
    topk_row = topk_one_percent.iloc[0]

    mechanisms = pd.read_csv(mechanisms_path)
    mechanism_runs = mechanisms.loc[
        mechanisms["status"].astype(str).str.upper().eq("RUN")
    ].copy()
    if "label_level" in mechanism_runs.columns:
        mechanism_runs = mechanism_runs.loc[
            mechanism_runs["label_level"].astype(str).eq("mechanism")
        ].copy()
    if mechanism_runs.empty:
        raise ValueError(f"No RUN mechanism rows: {mechanisms_path}")
    attribution = pd.read_csv(attribution_path).sort_values(
        "importance",
        ascending=False,
        kind="stable",
    )
    permutation = pd.read_csv(permutation_path).sort_values(
        "importance",
        ascending=False,
        kind="stable",
    )
    if attribution.empty or permutation.empty:
        raise ValueError(f"Feature-importance evidence is empty: {model_dir}")
    ablation = pd.read_csv(ablation_path)
    all_features = ablation.loc[
        ablation["ablation_group"].astype(str).eq("all_features")
    ]
    if all_features.empty:
        raise ValueError(f"all_features ablation rows are missing: {ablation_path}")

    feature_labels = [
        *attribution["feature"].astype(str).tolist(),
        *permutation["feature"].astype(str).tolist(),
    ]
    known_descriptors = [
        descriptor
        for descriptor in [
            "phantom_short_episode",
            "adjacent_month_duplicate_episode",
        ]
        if any(descriptor in label for label in feature_labels)
    ]
    summary = {
        "selected_model_family": selected_model,
        "development_selection_metric": str(comparison_row["selection_metric"]),
        "development_selection_value": _finite_float(
            comparison_row["selection_mean"],
            "model_comparison.selection_mean",
        ),
        "pr_auc": comparable_pr_auc,
        "reported_pr_auc": reported_pr_auc,
        "pr_auc_comparison_definition": CORRECTED_PR_AUC_DEFINITION,
        "pr_auc_recomputed_from_calibrated_scores": True,
        "reported_pr_auc_definition": (
            OLD_PR_AUC_DEFINITION
            if legacy_reported_pr_auc
            else CORRECTED_PR_AUC_DEFINITION
        ),
        "roc_auc": _finite_float(metric_row["roc_auc"], "metrics_summary.roc_auc"),
        "brier_score": _finite_float(
            metric_row["brier_score"],
            "metrics_summary.brier_score",
        ),
        "ece": _finite_float(metric_row["ece"], "metrics_summary.ece"),
        "precision_at_1pct": _finite_float(
            topk_row["precision_at_k"],
            "top_k_metrics.precision_at_k",
        ),
        "recall_at_1pct": _finite_float(
            topk_row["recall_at_k"],
            "top_k_metrics.recall_at_k",
        ),
        "fraud_amount_recovered_at_1pct": _finite_float(
            topk_row["fraud_amount_recovered_at_k"],
            "top_k_metrics.fraud_amount_recovered_at_k",
        ),
        "mechanism_macro_pr_auc": float(
            pd.to_numeric(mechanism_runs["pr_auc"], errors="raise").mean()
        ),
        "mechanism_macro_precision_at_1pct": float(
            pd.to_numeric(
                mechanism_runs["precision_at_1pct"],
                errors="raise",
            ).mean()
        ),
        "mechanism_total_amount_recovered_at_1pct": float(
            pd.to_numeric(
                mechanism_runs["amount_recovered_at_1pct"],
                errors="raise",
            ).sum()
        ),
        "top_model_importance_feature": str(attribution.iloc[0]["feature"]),
        "top_permutation_feature": str(permutation.iloc[0]["feature"]),
        "known_leakage_descriptors": known_descriptors,
        "known_leakage_descriptor_count": len(known_descriptors),
        "ablation_all_features_mean_pr_auc": float(
            pd.to_numeric(all_features["pr_auc"], errors="raise").mean()
        ),
        "ablation_all_features_mean_amount_recovered_at_1pct": float(
            pd.to_numeric(
                all_features["amount_recovered_at_1pct"],
                errors="raise",
            ).mean()
        ),
    }
    detail_columns = [
        column
        for column in [
            "label_level",
            "label_value",
            "status",
            "pr_auc",
            "roc_auc",
            "precision_at_1pct",
            "amount_recovered_at_1pct",
        ]
        if column in mechanism_runs.columns
    ]
    ablation_columns = [
        column
        for column in [
            "ablation_group",
            "outer_fold",
            "model",
            "pr_auc",
            "brier_score",
            "ece",
            "amount_recovered_at_1pct",
        ]
        if column in ablation.columns
    ]
    return {
        "summary": summary,
        "mechanism_performance": _json_safe_records(
            mechanism_runs[detail_columns]
        ),
        "top_model_attribution": _json_safe_records(
            attribution.head(20)
        ),
        "top_permutation_importance": _json_safe_records(
            permutation.head(20)
        ),
        "ablation": _json_safe_records(ablation[ablation_columns]),
        "artifact_sha256": {
            path.name: _sha256(path)
            for path in required
        },
    }


def validate_aggregate_source_hashes(
    manifest: dict[str, object],
    scenario_dirs: list[str | Path],
    *,
    expected_input_fingerprint: str | None = None,
) -> dict[str, str]:
    """Fail closed when a reusable aggregate no longer matches its seed inputs."""

    declared = manifest.get("source_scenario_completion_sha256", {})
    if not isinstance(declared, dict) or not declared:
        raise ValueError("Aggregate manifest lacks source scenario completion hashes")
    current: dict[str, str] = {}
    for raw_directory in scenario_dirs:
        directory = Path(raw_directory)
        scenario_manifest = _read_json_required(directory / "scenario_manifest.json")
        scenario = scenario_manifest.get("scenario", {})
        if not isinstance(scenario, dict):
            raise ValueError(f"Invalid scenario manifest: {directory}")
        scenario_id = str(scenario.get("scenario_id", directory.name))
        completion_path = directory / "scenario_completion.json"
        _validate_completion_evidence(
            directory,
            _read_json_required(completion_path),
            expected_input_fingerprint=expected_input_fingerprint,
        )
        current[scenario_id] = _sha256(completion_path)
    normalized_declared = {str(key): str(value) for key, value in declared.items()}
    if current != normalized_declared:
        raise ValueError(
            "Aggregate source hashes are stale or incomplete: "
            f"declared={normalized_declared}, current={current}"
        )
    return current


def validate_aggregate_artifacts(
    manifest: dict[str, object],
    aggregate_dir: str | Path,
) -> dict[str, str]:
    """Recompute checksums and reject malformed public aggregate schemas."""

    aggregate_dir = Path(aggregate_dir)
    declared = manifest.get("artifact_sha256", {})
    if not isinstance(declared, dict) or not declared:
        raise ValueError("Aggregate manifest lacks artifact checksums")
    current: dict[str, str] = {}
    for raw_name, raw_hash in declared.items():
        name = str(raw_name)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe aggregate artifact path: {name}")
        path = aggregate_dir / relative
        if not path.is_file():
            raise FileNotFoundError(str(path))
        current[name] = _sha256(path)
        if current[name] != str(raw_hash):
            raise ValueError(f"Aggregate artifact checksum mismatch: {name}")
    schema_version = str(manifest.get("schema_version", ""))
    if schema_version == "multi-seed-aggregate-v3":
        _validate_multi_seed_exclusion_schema(manifest, aggregate_dir)
    elif schema_version.startswith("ten-scenario-corrected-aggregate-"):
        if schema_version != CORRECTED_HISTORICAL_AGGREGATE_SCHEMA:
            raise ValueError(
                "Unsupported corrected-historical aggregate schema: "
                f"{schema_version!r}; rebuild as "
                f"{CORRECTED_HISTORICAL_AGGREGATE_SCHEMA!r}"
            )
        _validate_corrected_historical_aggregate_schema(
            manifest,
            aggregate_dir,
        )
    return current


def _validate_multi_seed_exclusion_schema(
    manifest: dict[str, object],
    aggregate_dir: Path,
) -> None:
    """Require a parseable exclusion table even when it has no rows."""

    artifact_name = "multi_seed_exclusions.csv"
    declared = manifest.get("artifact_sha256", {})
    if not isinstance(declared, dict) or artifact_name not in declared:
        raise ValueError(
            "Multi-seed aggregate does not bind multi_seed_exclusions.csv"
        )
    try:
        exclusions = pd.read_csv(aggregate_dir / artifact_name)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            "multi_seed_exclusions.csv is headerless or empty"
        ) from exc
    if tuple(exclusions.columns) != MULTI_SEED_EXCLUSION_COLUMNS:
        raise ValueError(
            "multi_seed_exclusions.csv columns do not match the canonical "
            f"schema: {tuple(exclusions.columns)!r}"
        )
    if len(exclusions) != int(manifest.get("excluded_seed_count", -1)):
        raise ValueError(
            "multi_seed_exclusions.csv row count does not match "
            "excluded_seed_count"
        )


def _validate_corrected_historical_aggregate_schema(
    manifest: dict[str, object],
    aggregate_dir: Path,
) -> None:
    """Validate the corrected aggregate's scenario, metric, and unit contract."""

    required_manifest_values = {
        "status": "COMPLETE",
        "evidence_role": PRIMARY_DIAGNOSTIC_EVIDENCE_ROLE,
        "pr_auc_definition": CORRECTED_PR_AUC_DEFINITION,
        "summary_count_field": CORRECTED_HISTORICAL_SUMMARY_COUNT_FIELD,
        "confirmatory_scenario_included": False,
    }
    for key, expected in required_manifest_values.items():
        if manifest.get(key) != expected:
            raise ValueError(
                f"Corrected-historical aggregate manifest {key!r} must be "
                f"{expected!r}"
            )
    if manifest.get("comparison_metric_units") != (
        CORRECTED_HISTORICAL_COMPARISON_METRIC_UNITS
    ):
        raise ValueError(
            "Corrected-historical comparison metric units are absent or stale"
        )
    if list(manifest.get("scenario_ids", [])) != list(
        CORRECTED_HISTORICAL_SCENARIO_IDS
    ):
        raise ValueError(
            "Corrected-historical aggregate does not declare the exact "
            "ten-scenario set in canonical order"
        )
    if int(manifest.get("scenario_count", -1)) != len(
        CORRECTED_HISTORICAL_SCENARIO_IDS
    ):
        raise ValueError(
            "Corrected-historical aggregate scenario_count is not exactly ten"
        )

    required_artifacts = {
        "ten_scenario_corrected_values.csv",
        "ten_scenario_corrected_summary.csv",
        "ten_scenario_per_mechanism_values.csv",
        "ten_scenario_per_mechanism_summary.csv",
    }
    declared = manifest.get("artifact_sha256", {})
    if not isinstance(declared, dict) or not required_artifacts.issubset(declared):
        raise ValueError(
            "Corrected-historical aggregate does not bind every values and "
            "summary artifact"
        )
    try:
        values = pd.read_csv(
            aggregate_dir / "ten_scenario_corrected_values.csv"
        )
        summary = pd.read_csv(
            aggregate_dir / "ten_scenario_corrected_summary.csv"
        )
        mechanism_values = pd.read_csv(
            aggregate_dir / "ten_scenario_per_mechanism_values.csv"
        )
        mechanism_summary = pd.read_csv(
            aggregate_dir / "ten_scenario_per_mechanism_summary.csv"
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            "Corrected-historical aggregate contains a headerless table"
        ) from exc

    scenario_ids = values.get("scenario_id")
    if scenario_ids is None or scenario_ids.astype(str).tolist() != list(
        CORRECTED_HISTORICAL_SCENARIO_IDS
    ):
        raise ValueError(
            "ten_scenario_corrected_values.csv does not contain the exact "
            "ten-scenario set in canonical order"
        )
    for column, expected in {
        "evidence_role": PRIMARY_DIAGNOSTIC_EVIDENCE_ROLE,
        "pr_auc_definition": CORRECTED_PR_AUC_DEFINITION,
    }.items():
        if column not in values.columns or set(values[column].astype(str)) != {
            expected
        }:
            raise ValueError(
                "ten_scenario_corrected_values.csv has an invalid "
                f"{column!r} contract"
            )

    expected_summary = _numeric_summary(
        values,
        count_column=CORRECTED_HISTORICAL_SUMMARY_COUNT_FIELD,
        metric_unit_resolver=_corrected_historical_metric_unit,
    )
    _validate_summary_frame(
        summary,
        expected_summary,
        identity_columns=("metric", "metric_unit"),
        artifact_name="ten_scenario_corrected_summary.csv",
    )
    expected_mechanism_summary = _mechanism_summary(
        mechanism_values,
        count_column=CORRECTED_HISTORICAL_SUMMARY_COUNT_FIELD,
        metric_unit_resolver=_corrected_historical_metric_unit,
    )
    _validate_summary_frame(
        mechanism_summary,
        expected_mechanism_summary,
        identity_columns=(
            "label_level",
            "label_value",
            "metric",
            "metric_unit",
        ),
        artifact_name="ten_scenario_per_mechanism_summary.csv",
    )


def _validate_summary_frame(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    identity_columns: tuple[str, ...],
    artifact_name: str,
) -> None:
    """Reconcile a public summary against its values table."""

    if tuple(actual.columns) != tuple(expected.columns):
        raise ValueError(
            f"{artifact_name} columns are invalid: {tuple(actual.columns)!r}"
        )
    if len(actual) != len(expected):
        raise ValueError(
            f"{artifact_name} row count does not reconcile with its values"
        )
    for column in identity_columns:
        if actual[column].astype(str).tolist() != (
            expected[column].astype(str).tolist()
        ):
            raise ValueError(
                f"{artifact_name} has stale or invalid {column!r} values"
            )
    numeric_columns = [
        column
        for column in expected.columns
        if column not in identity_columns
    ]
    for column in numeric_columns:
        actual_values = pd.to_numeric(actual[column], errors="coerce")
        expected_values = pd.to_numeric(expected[column], errors="coerce")
        if not np.allclose(
            actual_values,
            expected_values,
            rtol=1e-12,
            atol=1e-15,
            equal_nan=True,
        ):
            raise ValueError(
                f"{artifact_name} does not reconcile {column!r} with its "
                "values"
            )


def _read_seed(
    directory: Path,
    *,
    require_readiness_pass: bool,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    completion_path = directory / "scenario_completion.json"
    completion = _read_json_required(completion_path)
    if completion.get("status") != "COMPLETE":
        raise ValueError("scenario_completion.json does not report COMPLETE")
    _validate_completion_evidence(directory, completion)
    scenario_manifest = _read_json_required(directory / "scenario_manifest.json")
    scenario = scenario_manifest.get("scenario", {})
    scenario_id = str(scenario.get("scenario_id", directory.name))
    seed = int(scenario["seed"])
    model_dir = directory / "model"
    generation_dir = directory / "generate"
    access = _read_json_required(model_dir / "final_test_access.json")
    if int(access.get("access_count", -1)) != 1:
        raise ValueError("final-test evaluation count is not exactly one")
    if int(access.get("access_limit", -1)) != 1:
        raise ValueError("final-test access limit is not exactly one")
    if access.get("status") != "FINAL_TEST_EVALUATED_ONCE":
        raise ValueError(f"final-test access status is {access.get('status')!r}")
    if not str(access.get("evaluation_completed_at", "")):
        raise ValueError("final-test access evidence lacks evaluation_completed_at")
    experiment_manifest = _read_json_required(model_dir / "experiment_manifest.json")
    access_path = model_dir / "final_test_access.json"
    durable_ledger_path = directory / "checkpoints" / "final_test_access.json"
    durable_access = _read_json_required(durable_ledger_path)
    if durable_access != access:
        raise ValueError("durable final-test ledger and published access mirror differ")
    if _sha256(access_path) != str(experiment_manifest.get("final_test_access_sha256", "")):
        raise ValueError("experiment manifest does not bind the final-test access mirror")
    if _sha256(durable_ledger_path) != str(
        experiment_manifest.get("durable_final_test_ledger_sha256", "")
    ):
        raise ValueError("experiment manifest does not bind the durable final-test ledger")
    selection_metric, selection_metric_unit = _validate_seed_model_contract(
        model_dir,
        access=access,
        experiment_manifest=experiment_manifest,
    )
    if require_readiness_pass:
        readiness_path = next(
            (path for path in [directory / "readiness" / "readiness_report.json", generation_dir / "readiness_report.json"] if path.exists()),
            None,
        )
        if readiness_path is None:
            raise FileNotFoundError("readiness report is missing")
        readiness = _read_json_required(readiness_path)
        status = readiness.get("readiness_status", readiness.get("status"))
        if status != "PASS":
            raise ValueError(f"readiness gate status is {status!r}, not PASS")

    metrics_frame = pd.read_csv(model_dir / "metrics_summary.csv")
    required_metrics = ["pr_auc", "roc_auc", "brier_score", "ece"]
    if len(metrics_frame) != 1 or not set(required_metrics).issubset(metrics_frame.columns):
        raise ValueError("metrics_summary.csv must contain exactly one selected-model row with all required metrics")
    metrics = metrics_frame.iloc[0]
    for metric in required_metrics:
        _finite_float(metrics[metric], f"metrics_summary.{metric}")

    topk = pd.read_csv(model_dir / "top_k_metrics.csv")
    required_topk = {
        "k",
        "precision_at_k",
        "recall_at_k",
        "fraud_amount_recovered_at_k",
    }
    if topk.empty or not required_topk.issubset(topk.columns):
        raise ValueError("top_k_metrics.csv is empty or lacks required columns")
    k_values = pd.to_numeric(topk["k"], errors="coerce")
    one_percent = topk.loc[np.isclose(k_values, 0.01, rtol=0.0, atol=1e-12)]
    if len(one_percent) != 1:
        raise ValueError("top_k_metrics.csv must contain exactly one k=0.01 row")
    topk_row = one_percent.iloc[0]
    for metric in ["precision_at_k", "recall_at_k", "fraud_amount_recovered_at_k"]:
        _finite_float(topk_row[metric], f"top_k_metrics.{metric}")
    performance = _read_json_required(generation_dir / "performance_report.json")
    manifest = _read_json_required(generation_dir / "manifest.json")
    scale = _validate_scale(manifest, scenario)
    reconciliation = _read_reconciliation(generation_dir)
    _validate_reconciliation(manifest, scenario, reconciliation)
    fidelity, fidelity_values = _read_scoped_fidelity(
        generation_dir,
        scenario_id=scenario_id,
        seed=seed,
    )
    orchestration_measurements = _orchestration_measurements(directory, scenario_manifest)
    row: dict[str, object] = {
        "scenario_id": scenario_id,
        "seed": seed,
        "requested_mutation_event_rate": float(scenario.get("requested_mutation_event_rate", np.nan)),
        "clean_claim_count": _manifest_claim_count(manifest, "table_rows"),
        "final_claim_count": _manifest_claim_count(manifest, "target_table_rows"),
        "generation_pipeline_runtime_seconds": _finite_float(
            performance.get("total_runtime_seconds", np.nan),
            "performance_report.total_runtime_seconds",
        ),
        "process_lifetime_peak_memory_mb": _finite_float(
            completion.get("process_lifetime_peak_memory_mb", np.nan),
            "scenario_completion.process_lifetime_peak_memory_mb",
        ),
        "performance_measurement_scope": str(
            performance.get("measurement_scope", "generation pipeline only")
        ),
        "peak_memory_measurement_scope": str(completion.get("peak_memory_measurement_scope", "")),
        "pr_auc": float(metrics["pr_auc"]),
        "roc_auc": float(metrics["roc_auc"]),
        "brier_score": float(metrics["brier_score"]),
        "ece": float(metrics["ece"]),
        "precision_at_1pct": float(topk_row["precision_at_k"]),
        "recall_at_1pct": float(topk_row["recall_at_k"]),
        "fraud_amount_recovered_at_1pct": float(topk_row["fraud_amount_recovered_at_k"]),
        "selection_metric": selection_metric,
        "selection_metric_unit": selection_metric_unit,
        "final_test_access_count": int(access["access_count"]),
        "scenario_completion_sha256": _sha256(completion_path),
        **scale,
        **orchestration_measurements,
        **reconciliation,
        **fidelity,
    }
    mechanisms_path = model_dir / "per_mechanism_metrics.csv"
    if not mechanisms_path.exists():
        raise FileNotFoundError(str(mechanisms_path))
    mechanisms = pd.read_csv(mechanisms_path)
    if mechanisms.empty or not {"label_value", "status"}.issubset(mechanisms.columns):
        raise ValueError("per_mechanism_metrics.csv is empty or lacks label_value/status")
    fraud_mechanisms = _read_fraud_accounting(
        generation_dir,
        "fraud_mechanism_reconciliation.csv",
        "fraud_mechanism",
        required=scenario_manifest.get("schema_version") == "revision-orchestration-v2",
    )
    fraud_subtypes = _read_fraud_accounting(
        generation_dir,
        "fraud_subtype_reconciliation.csv",
        "fraud_subtype",
        required=scenario_manifest.get("schema_version") == "revision-orchestration-v2",
    )
    _validate_mechanism_taxonomy(mechanisms, fraud_mechanisms, fraud_subtypes)
    return row, mechanisms, fraud_mechanisms, fraud_subtypes, fidelity_values


def _validate_seed_model_contract(
    model_dir: Path,
    *,
    access: dict[str, object],
    experiment_manifest: dict[str, object],
) -> tuple[str, str]:
    """Reject aggregate inputs with stale feature or metric identities."""

    freeze = _read_json_required(model_dir / "frozen_policy.json")
    feature_contract_path = model_dir / "final_feature_contract_audit.json"
    feature_contract = _read_json_required(feature_contract_path)
    transformed_contract_path = (
        model_dir / "fitted_transformed_feature_contract.json"
    )
    transformed_contract = _read_json_required(transformed_contract_path)
    transformed_audit_path = model_dir / "fitted_transformed_feature_audit.csv"
    if feature_contract.get("status") != "PASS":
        raise ValueError("feature-contract audit does not report PASS")
    remediation_summary = _read_json_required(
        model_dir / "episode_semantics_remediation_summary.json"
    )
    if (
        remediation_summary.get("status") != "PASS"
        or remediation_summary.get("target_or_evaluation_labels_used")
        is not False
        or remediation_summary.get(
            "row_level_identifiers_in_public_summary"
        )
        is not False
    ):
        raise ValueError(
            "episode-semantics remediation is not target-independent and "
            "public-summary safe"
        )
    if (
        feature_contract.get(
            "feature_retention_decision_uses_final_period_labels"
        )
        is not False
        or feature_contract.get(
            "evaluation_target_column_read_for_contract_decision"
        )
        is not False
    ):
        raise ValueError(
            "feature-contract retention decision is not final-label independent"
        )
    if transformed_contract.get("status") != "PASS":
        raise ValueError("fitted transformed-feature contract does not report PASS")
    if int(transformed_contract.get("blocked_transformed_feature_count", -1)) != 0:
        raise ValueError("fitted transformed-feature contract contains blocked names")
    expected_hashes = {
        "final_feature_contract_sha256": feature_contract_path,
        "model_categorical_value_provenance_sha256": model_dir
        / "model_categorical_value_provenance.csv",
        "clean_vs_injected_categorical_vocabulary_sha256": model_dir
        / "clean_vs_injected_categorical_vocabulary.csv",
        "fraud_created_model_value_audit_sha256": model_dir
        / "fraud_created_model_value_audit.csv",
        "episode_semantics_remediation_audit_sha256": model_dir
        / "episode_semantics_remediation_audit.csv",
        "episode_semantics_remediation_summary_sha256": model_dir
        / "episode_semantics_remediation_summary.json",
        "fitted_transformed_feature_audit_sha256": transformed_audit_path,
        "fitted_transformed_feature_contract_sha256": transformed_contract_path,
    }
    frozen_inputs = freeze.get("input_fingerprints")
    if not isinstance(frozen_inputs, dict):
        raise ValueError("frozen policy lacks input_fingerprints")
    for key, path in expected_hashes.items():
        if not path.is_file():
            raise FileNotFoundError(str(path))
        digest = _sha256(path)
        if freeze.get(key) != digest or frozen_inputs.get(key) != digest:
            raise ValueError(f"frozen policy does not bind {key}")
        if experiment_manifest.get(key) != digest:
            raise ValueError(f"experiment manifest does not bind {key}")
    for key in [
        "final_feature_contract_sha256",
        "episode_semantics_remediation_audit_sha256",
        "episode_semantics_remediation_summary_sha256",
        "fitted_transformed_feature_audit_sha256",
        "fitted_transformed_feature_contract_sha256",
    ]:
        if access.get(key) != freeze.get(key):
            raise ValueError(f"final-access ledger does not bind {key}")
    if transformed_contract.get("audit_csv_sha256") != _sha256(
        transformed_audit_path
    ):
        raise ValueError("transformed feature contract does not bind its audit CSV")

    resolved = _read_json_required(model_dir / "resolved_ml_config.json")
    requested = str(resolved.get("selection_objective", ""))
    expected_unit = metric_unit(requested)
    for source_name, payload in [
        ("frozen policy", freeze),
        ("experiment manifest", experiment_manifest),
    ]:
        if payload.get("selection_metric") != requested:
            raise ValueError(
                f"{source_name} selection metric differs from resolved config"
            )
        if payload.get("selection_metric_unit") != expected_unit:
            raise ValueError(
                f"{source_name} selection metric unit differs from registry"
            )
    comparison = pd.read_csv(model_dir / "model_comparison.csv")
    resolution = resolve_metric_column(
        requested,
        comparison.columns,
        evaluation_scope="historical_seed_aggregation",
        originating_config="resolved_ml_config.selection_objective",
    )
    if set(comparison["selection_metric"].astype(str)) != {requested}:
        raise ValueError("model comparison declares a different selection metric")
    if set(comparison["selection_metric_unit"].astype(str)) != {expected_unit}:
        raise ValueError("model comparison declares a different selection unit")
    if not pd.to_numeric(
        comparison[resolution.column], errors="coerce"
    ).equals(pd.to_numeric(comparison["selection_mean"], errors="coerce")):
        raise ValueError("model comparison selection values do not reconcile")
    ablation = pd.read_csv(model_dir / "ablation_metrics.csv")
    resolve_metric_column(
        requested,
        ablation.columns,
        evaluation_scope="historical_seed_ablation",
        originating_config="resolved_ml_config.selection_objective",
    )
    cv_objective = str(resolved.get("cv_objective", ""))
    for filename in [
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
    ]:
        path = model_dir / filename
        trials = pd.read_csv(path)
        validate_selection_metric_frame(
            trials,
            cv_objective,
            value_column="value",
            evaluation_scope=f"historical_seed_aggregation:{filename}",
            originating_config="resolved_ml_config.cv_objective",
            requested_objective=cv_objective,
        )
        key = f"{path.stem}_sha256"
        digest = _sha256(path)
        if (
            frozen_inputs.get(key) != digest
            or experiment_manifest.get(key) != digest
            or (key in freeze and freeze.get(key) != digest)
        ):
            raise ValueError(
                f"{filename} is not hash-bound through freeze and manifest"
            )
    return requested, expected_unit


def _read_reconciliation(generation_dir: Path) -> dict[str, object]:
    json_candidates = [
        generation_dir / "fraud_injected" / "fraud_prevalence_reconciliation.json",
        generation_dir / "fraud_prevalence_reconciliation.json",
    ]
    json_path = next((candidate for candidate in json_candidates if candidate.exists()), None)
    if json_path is not None:
        payload = _read_json_required(json_path)
        scalar_fields = [
            "target_requested_mutation_event_rate",
            "requested_mutation_event_count",
            "requested_mutation_event_denominator",
            "planned_mutation_event_count",
            "successful_mutation_event_count",
            "unique_affected_clean_claim_count",
            "inserted_claim_count",
            "clean_claim_count",
            "final_claim_count",
            "final_unique_labeled_claim_count",
            "label_row_count",
            "affected_provider_count",
            "final_provider_count",
            "mutation_audit_row_count",
        ]
        rate_fields = [
            "requested_mutation_event_rate",
            "successful_mutation_event_rate",
            "final_unique_labeled_claim_prevalence",
            "label_row_rate",
            "inserted_claim_prevalence",
            "provider_level_prevalence",
        ]
        result: dict[str, object] = {
            name: payload[name] for name in scalar_fields if name in payload
        }
        for name in rate_fields:
            if name in payload:
                result[name] = _reconciliation_rate_value(payload[name], name)
        if not result:
            raise ValueError("fraud prevalence reconciliation JSON has no recognized fields")
        return result

    candidates = [
        generation_dir / "fraud_injected" / "fraud_prevalence_reconciliation.csv",
        generation_dir / "fraud_injected" / "fraud_reconciliation.csv",
        generation_dir / "fraud_prevalence_reconciliation.csv",
        generation_dir / "fraud_reconciliation.csv",
    ]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        raise FileNotFoundError("fraud prevalence reconciliation artifact is missing")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("fraud prevalence reconciliation artifact is empty")
    if len(frame) == 1:
        row = frame.iloc[0]
        keep = [
            "requested_mutation_event_count",
            "successful_mutation_event_count",
            "unique_affected_clean_claims",
            "inserted_claims",
            "final_unique_labeled_claim_prevalence",
            "label_row_rate",
            "provider_level_prevalence",
        ]
        return {name: row[name] for name in keep if name in row.index}
    if {"metric", "value"}.issubset(frame.columns):
        values = frame.set_index("metric")["value"]
        return {str(key): value for key, value in values.items()}
    raise ValueError("unrecognized fraud reconciliation schema")


def _read_fraud_accounting(
    generation_dir: Path,
    filename: str,
    key_column: str,
    *,
    required: bool,
) -> pd.DataFrame:
    path = next(
        (
            candidate
            for candidate in [generation_dir / "fraud_injected" / filename, generation_dir / filename]
            if candidate.exists()
        ),
        None,
    )
    if path is None:
        if required:
            raise FileNotFoundError(f"required fraud accounting artifact is missing: {filename}")
        return pd.DataFrame()
    frame = pd.read_csv(path)
    required_columns = {
        key_column,
        "requested_count",
        "planned_count",
        "successful_mutation_event_count",
        "inserted_claim_count",
        "unique_affected_claim_count",
        "final_label_row_count",
        "independently_recomputed_delta_points",
        "independently_recomputed_delta_yen",
        "reconciliation_status",
    }
    if frame.empty or not required_columns.issubset(frame.columns):
        raise ValueError(f"{filename} is empty or lacks required accounting columns")
    failures = frame["reconciliation_status"].astype(str).str.upper().ne("PASS")
    if failures.any():
        failed_values = frame.loc[failures, key_column].astype(str).tolist()
        raise ValueError(f"{filename} contains non-PASS rows: {failed_values}")
    return frame


def _reconciliation_rate_value(raw: object, field_name: str) -> float:
    """Extract a rate without discarding its explicit numerator/denominator schema."""

    if isinstance(raw, dict):
        if "value" not in raw:
            raise ValueError(f"{field_name} is missing its value field")
        value = float(raw["value"])
        if "numerator" in raw and "denominator" in raw:
            numerator = float(raw["numerator"])
            denominator = float(raw["denominator"])
            expected = numerator / denominator if denominator else 0.0
            if not np.isclose(value, expected, rtol=0.0, atol=1e-9):
                raise ValueError(
                    f"{field_name} does not reconcile: value={value}, numerator={numerator}, "
                    f"denominator={denominator}"
                )
        return value
    return float(raw)


def _validate_reconciliation(
    manifest: dict[str, object],
    scenario: dict[str, object],
    reconciliation: dict[str, object],
) -> None:
    clean_claim_count = _manifest_claim_count(manifest, "table_rows")
    final_claim_count = _manifest_claim_count(manifest, "target_table_rows")
    for key, expected in [
        ("clean_claim_count", clean_claim_count),
        ("final_claim_count", final_claim_count),
    ]:
        if key in reconciliation and int(reconciliation[key]) != int(expected):
            raise ValueError(
                f"fraud reconciliation {key}={reconciliation[key]} does not match manifest count {expected}"
            )
    requested = scenario.get("requested_mutation_event_rate")
    observed = reconciliation.get("target_requested_mutation_event_rate")
    if requested is not None and observed is not None and not np.isclose(
        float(requested),
        float(observed),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "fraud reconciliation target_requested_mutation_event_rate does not match the isolated scenario manifest"
        )


def _read_scoped_fidelity(
    generation_dir: Path,
    *,
    scenario_id: str,
    seed: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Read clean and injected fidelity without using the ambiguous root alias."""

    scope_specs = [
        ("clean", "clean", generation_dir / "validation_clean" / "reference_fidelity_report.csv"),
        (
            "injected",
            "fraud_injected",
            generation_dir / "validation_injected" / "reference_fidelity_report.csv",
        ),
    ]
    wide: dict[str, object] = {}
    long_rows: list[dict[str, object]] = []
    for validation_scope, dataset_kind, path in scope_specs:
        if not path.exists():
            raise FileNotFoundError(
                f"{validation_scope} reference-fidelity report is missing: {path}"
            )
        frame = pd.read_csv(path)
        if frame.empty or not {"metric", "value"}.issubset(frame.columns):
            raise ValueError(
                f"{validation_scope} reference-fidelity report is empty or lacks metric/value"
            )
        dimensions = frame.get("dimension", pd.Series("", index=frame.index)).fillna("").astype(str).str.strip()
        metrics = frame["metric"].fillna("").astype(str).str.strip()
        duplicate_keys = pd.DataFrame({"dimension": dimensions, "metric": metrics}).duplicated(keep=False)
        if duplicate_keys.any():
            duplicates = sorted(
                set(zip(dimensions[duplicate_keys].tolist(), metrics[duplicate_keys].tolist()))
            )
            raise ValueError(
                f"duplicate {validation_scope} reference-fidelity keys: {duplicates}"
            )
        statuses = frame.get("status", pd.Series("", index=frame.index)).fillna("").astype(str).str.upper()
        failed = int(statuses.eq("FAIL").sum())
        if failed:
            raise ValueError(
                f"{validation_scope} reference-fidelity report contains {failed} failed metrics"
            )
        report_hash = _sha256(path)
        report_path = path.relative_to(generation_dir).as_posix()
        numeric_count = 0
        for position, (_, row) in enumerate(frame.iterrows()):
            dimension = dimensions.iloc[position]
            metric = metrics.iloc[position]
            value = pd.to_numeric(pd.Series([row.get("value")]), errors="coerce").iloc[0]
            long_rows.append(
                {
                    "scenario_id": scenario_id,
                    "seed": int(seed),
                    "validation_scope": validation_scope,
                    "dataset_kind": dataset_kind,
                    "dimension": dimension,
                    "metric": metric,
                    "value": float(value) if pd.notna(value) else np.nan,
                    "status": statuses.iloc[position],
                    "threshold": str(row.get("threshold", "")),
                    "reference_source": str(row.get("reference_source", "")),
                    "source_report_path": report_path,
                    "source_report_sha256": report_hash,
                }
            )
            if pd.isna(value):
                continue
            parts = [part for part in [dimension, metric] if part]
            key = f"{validation_scope}_fidelity_" + "__".join(
                _slug(part) for part in parts
            )
            if key in wide:
                raise ValueError(f"duplicate scoped reference-fidelity metric key: {key}")
            wide[key] = float(value)
            numeric_count += 1
        if numeric_count == 0:
            raise ValueError(
                f"{validation_scope} reference-fidelity report contains no numeric metric values"
            )
        wide[f"{validation_scope}_fidelity_metric_count"] = int(len(frame))
        wide[f"{validation_scope}_fidelity_warn_metric_count"] = int(statuses.eq("WARN").sum())
        wide[f"{validation_scope}_fidelity_fail_metric_count"] = failed
    return wide, pd.DataFrame(long_rows)


def _manifest_claim_count(manifest: dict[str, object], key: str) -> int:
    rows = manifest.get(key, {})
    if not isinstance(rows, dict) or "claims" not in rows:
        raise KeyError(f"manifest {key}.claims is missing")
    return int(rows["claims"])


def _manifest_table_count(manifest: dict[str, object], key: str, table: str) -> int:
    rows = manifest.get(key, {})
    if not isinstance(rows, dict) or table not in rows:
        raise KeyError(f"manifest {key}.{table} is missing")
    return int(rows[table])


def _validate_scale(
    manifest: dict[str, object],
    scenario: dict[str, object],
) -> dict[str, object]:
    expected_patients = int(scenario["n_patients"])
    expected_episodes = int(scenario["n_episodes"])
    configured_patients = int(manifest.get("n_patients", -1))
    configured_episodes = int(manifest.get("n_episodes", -1))
    actual_patients = _manifest_table_count(manifest, "table_rows", "patients")
    actual_episodes = _manifest_table_count(manifest, "table_rows", "episodes")
    mismatches = {
        "configured_patients": (configured_patients, expected_patients),
        "configured_episodes": (configured_episodes, expected_episodes),
        "actual_patients": (actual_patients, expected_patients),
        "actual_episodes": (actual_episodes, expected_episodes),
    }
    failed = {
        name: {"observed": observed, "expected": expected}
        for name, (observed, expected) in mismatches.items()
        if observed != expected
    }
    if failed:
        raise ValueError(f"Scenario scale does not reconcile exactly: {failed}")
    return {
        "configured_patient_count": configured_patients,
        "configured_episode_count": configured_episodes,
        "actual_patient_count": actual_patients,
        "actual_episode_count": actual_episodes,
        "scale_reconciliation_status": "PASS",
    }


def _validate_completion_evidence(
    directory: Path,
    completion: dict[str, object],
    *,
    expected_input_fingerprint: str | None = None,
) -> None:
    checkpoint_hashes = completion.get("stage_checkpoint_sha256", {})
    stages = completion.get("stages", [])
    required_stages = ["generate", "features", "model", "report", "readiness"]
    if not isinstance(checkpoint_hashes, dict) or stages != required_stages:
        raise ValueError("scenario completion lacks stage checkpoint evidence")
    if int(completion.get("stage_count", -1)) != len(stages):
        raise ValueError("scenario completion stage_count does not match stages")
    scenario_manifest = _read_json_required(
        directory / "scenario_manifest.json"
    )
    stage_fingerprints = scenario_manifest.get("stage_input_fingerprints")
    external_paths = scenario_manifest.get(
        "stage_external_artifact_paths",
        {},
    )
    if expected_input_fingerprint is not None:
        expected_fingerprints = {
            stage: str(expected_input_fingerprint)
            for stage in required_stages
        }
        if stage_fingerprints != expected_fingerprints:
            raise ValueError(
                "scenario stage input fingerprints differ from the historical "
                f"execution identity: {directory}"
            )
        if not isinstance(external_paths, dict):
            raise ValueError(
                f"scenario external-artifact declarations are invalid: {directory}"
            )
    current: dict[str, str] = {}
    completed_stage_dirs: dict[str, Path] = {}
    for raw_stage in stages:
        stage = str(raw_stage)
        checkpoint = directory / "checkpoints" / f"{stage}.json"
        checkpoint_payload = _read_json_required(checkpoint)
        if checkpoint_payload.get("status") != "COMPLETE":
            raise ValueError(f"scenario checkpoint {stage!r} is not COMPLETE")
        current[stage] = _sha256(checkpoint)
        stage_dir = directory / stage
        if not stage_dir.is_dir():
            raise FileNotFoundError(str(stage_dir))
        if checkpoint_payload.get("output_hashes") != _tree_hashes(stage_dir):
            raise ValueError(
                f"scenario checkpoint output hashes do not match the current stage tree: {directory}/{stage}"
            )
        if expected_input_fingerprint is not None:
            expected_prerequisites: dict[str, dict[str, str]] = {}
            for prior_stage, prior_dir in completed_stage_dirs.items():
                prior_checkpoint = (
                    directory / "checkpoints" / f"{prior_stage}.json"
                )
                tree = _tree_hashes(prior_dir)
                expected_prerequisites[prior_stage] = {
                    "checkpoint_sha256": _sha256(prior_checkpoint),
                    "output_tree_sha256": hashlib.sha256(
                        json.dumps(
                            tree,
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ).hexdigest(),
                }
            declared_external = external_paths.get(stage, [])
            if not isinstance(declared_external, list):
                raise ValueError(
                    f"invalid external-artifact list for stage {stage}"
                )
            current_external: dict[str, str] = {}
            for raw_relative in declared_external:
                relative = Path(str(raw_relative))
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(
                        f"unsafe external-artifact path for stage {stage}: "
                        f"{raw_relative}"
                    )
                external_path = directory / relative
                if not external_path.is_file():
                    raise FileNotFoundError(str(external_path))
                current_external[relative.as_posix()] = _sha256(
                    external_path
                )
            if (
                checkpoint_payload.get("scenario_id") != directory.name
                or checkpoint_payload.get("stage") != stage
                or checkpoint_payload.get("input_fingerprint")
                != expected_input_fingerprint
                or checkpoint_payload.get("prerequisite_bindings", {})
                != expected_prerequisites
                or checkpoint_payload.get("external_artifact_hashes", {})
                != current_external
            ):
                raise ValueError(
                    f"scenario checkpoint identity or lineage is stale: "
                    f"{directory}/{stage}"
                )
        completed_stage_dirs[stage] = stage_dir
    declared = {str(key): str(value) for key, value in checkpoint_hashes.items()}
    if current != declared:
        raise ValueError(
            f"scenario completion checkpoint hashes do not match current checkpoints: {directory}"
        )


def _validate_mechanism_taxonomy(
    metrics: pd.DataFrame,
    fraud_mechanisms: pd.DataFrame,
    fraud_subtypes: pd.DataFrame,
) -> None:
    levels = metrics.get("label_level", pd.Series("mechanism", index=metrics.index)).astype(str)
    values = metrics.get("label_value", pd.Series(dtype=str)).astype(str)
    metric_mechanisms = set(values[levels.eq("mechanism")])
    metric_subtypes = set(values[levels.eq("subtype")])
    expected_mechanisms = set(fraud_mechanisms.get("fraud_mechanism", pd.Series(dtype=str)).astype(str))
    expected_subtypes = set(fraud_subtypes.get("fraud_subtype", pd.Series(dtype=str)).astype(str))
    missing_mechanisms = sorted(expected_mechanisms - metric_mechanisms)
    missing_subtypes = sorted(expected_subtypes - metric_subtypes)
    extra_mechanisms = sorted(metric_mechanisms - expected_mechanisms)
    extra_subtypes = sorted(metric_subtypes - expected_subtypes)
    if missing_mechanisms or missing_subtypes or extra_mechanisms or extra_subtypes:
        raise ValueError(
            "per_mechanism_metrics taxonomy does not match configured fraud accounting: "
            f"missing_mechanisms={missing_mechanisms}, missing_subtypes={missing_subtypes}, "
            f"extra_mechanisms={extra_mechanisms}, extra_subtypes={extra_subtypes}"
        )
    allowed_statuses = {"RUN", "SKIP", "NO_FINAL_SUPPORT"}
    invalid_statuses = sorted(set(metrics.get("status", pd.Series(dtype=str)).astype(str)) - allowed_statuses)
    if invalid_statuses:
        raise ValueError(f"per_mechanism_metrics has invalid statuses: {invalid_statuses}")


def _orchestration_measurements(
    directory: Path,
    scenario_manifest: dict[str, object],
) -> dict[str, object]:
    stage_order = scenario_manifest.get("stage_order", [])
    if not isinstance(stage_order, list) or not stage_order:
        return {}
    result: dict[str, object] = {}
    total_runtime = 0.0
    total_size = 0
    for raw_stage in stage_order:
        stage = str(raw_stage)
        checkpoint = _read_json_required(directory / "checkpoints" / f"{stage}.json")
        if checkpoint.get("status") != "COMPLETE":
            raise ValueError(f"orchestration checkpoint {stage!r} is not COMPLETE")
        runtime = _finite_float(
            checkpoint.get("runtime_seconds", np.nan),
            f"checkpoint.{stage}.runtime_seconds",
        )
        if runtime < 0:
            raise ValueError(f"checkpoint.{stage}.runtime_seconds must be non-negative")
        stage_dir = directory / stage
        if not stage_dir.is_dir():
            raise FileNotFoundError(str(stage_dir))
        size = sum(path.stat().st_size for path in stage_dir.rglob("*") if path.is_file())
        result[f"{stage}_stage_runtime_seconds"] = runtime
        result[f"{stage}_stage_output_size_bytes"] = int(size)
        stage_peak = _finite_float(
            checkpoint.get("process_lifetime_peak_memory_mb_at_stage_end", np.nan),
            f"checkpoint.{stage}.process_lifetime_peak_memory_mb_at_stage_end",
        )
        result[f"{stage}_process_lifetime_peak_memory_mb_at_stage_end"] = stage_peak
        total_runtime += runtime
        total_size += int(size)
    result["scenario_total_stage_runtime_seconds"] = float(total_runtime)
    result["scenario_published_stage_size_bytes"] = int(total_size)
    return result


def _corrected_historical_metric_unit(metric: str) -> str:
    """Resolve every corrected-historical summary metric to an exact unit."""

    name = str(metric)
    fixed_units = {
        **CORRECTED_HISTORICAL_COMPARISON_METRIC_UNITS,
        "amount_recovered_at_1pct": "JPY",
        "requested_mutation_event_rate": "proportion",
        "target_requested_mutation_event_rate": "proportion",
    }
    if name in fixed_units:
        return fixed_units[name]
    if name.endswith("_runtime_seconds"):
        return "seconds"
    if (
        name.endswith("_memory_mb")
        or name.endswith("_memory_mb_at_stage_end")
    ):
        return "MB"
    if name.endswith("_size_bytes"):
        return "bytes"
    if name.endswith("_count") or name.endswith("_denominator"):
        return "count"
    if name.endswith(
        (
            "_rate",
            "_prevalence",
            "__continuity_rate",
            "__flagged_rate",
            "__switch_rate",
            "__repeat_patient_provider_pair_rate",
            "__repeat_patient_diagnosis_rate",
            "__absolute_difference",
            "__reference_ratio",
            "__synthetic_ratio",
        )
    ):
        return "proportion"
    if name.endswith(
        "elderly_ratio_by_prefecture__synthetic_distribution_available"
    ):
        return "proportion"
    if name.endswith(
        "prefecture_provider_density__synthetic_distribution_available"
    ):
        return "providers_per_prefecture"
    if name.endswith("__synthetic_distribution_available"):
        raise ValueError(
            "Ambiguous synthetic-distribution metric requires an explicit "
            f"unit mapping: {name!r}"
        )
    if name.endswith("__synthetic_joint_rows"):
        return "rows"
    if name.endswith(
        "__mean_unique_families_per_diagnosis_group"
    ):
        return "families_per_diagnosis_group"
    if name.endswith("__mean_claims_per_episode"):
        return "claims_per_episode"
    if name.endswith("__mean_of_type_mean_duration_days"):
        return "days"
    if name.endswith("__earth_movers_distance"):
        if "claim_amount_distribution" in name:
            return "JPY"
        if "bed_count_distribution" in name:
            return "beds"
        if "length_of_stay_distribution_for_dpc" in name:
            return "days"
        raise ValueError(
            "No unit is registered for corrected-historical Earth mover "
            f"metric {name!r}"
        )
    if name.endswith(
        (
            "__js_divergence",
            "__total_variation",
            "__psi",
            "__chi_square_goodness_of_fit",
            "__mutual_information_distance",
            "__ks_statistic",
            "__between_mdc_mean_los_coefficient_of_variation",
            "__coefficient_of_variation",
        )
    ):
        return "unitless"
    raise ValueError(
        f"No unit is registered for corrected-historical metric {name!r}"
    )


def _numeric_summary(
    frame: pd.DataFrame,
    *,
    count_column: str = "n_seeds",
    metric_unit_resolver: Callable[[str], str] | None = None,
) -> pd.DataFrame:
    identifier_columns = {"seed", "final_test_access_count"}
    numeric = [column for column in frame.select_dtypes(include=[np.number]).columns if column not in identifier_columns]
    rows = []
    for column in numeric:
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            continue
        row: dict[str, object] = {"metric": column}
        if metric_unit_resolver is not None:
            row["metric_unit"] = metric_unit_resolver(column)
        row.update(
            {
                count_column: int(len(values)),
                "mean": float(values.mean()),
                "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "median": float(values.median()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _fidelity_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize each scoped fidelity metric across independent seeds."""

    columns = [
        "validation_scope",
        "dataset_kind",
        "dimension",
        "metric",
        "n_seeds",
        "mean",
        "std",
        "median",
        "min",
        "max",
        "ci_low",
        "ci_high",
        "warn_seed_count",
        "fail_seed_count",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, object]] = []
    group_columns = ["validation_scope", "dataset_kind", "dimension", "metric"]
    for keys, group in frame.groupby(group_columns, dropna=False, sort=True):
        values = pd.to_numeric(group["value"], errors="coerce").dropna()
        if values.empty:
            continue
        n = int(len(values))
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if n > 1 else 0.0
        if n > 1:
            from scipy.stats import t as student_t

            half_width = float(student_t.ppf(0.975, df=n - 1) * std / np.sqrt(n))
        else:
            half_width = 0.0
        statuses = group["status"].fillna("").astype(str).str.upper()
        rows.append(
            {
                **dict(zip(group_columns, keys)),
                "n_seeds": n,
                "mean": mean,
                "std": std,
                "median": float(values.median()),
                "min": float(values.min()),
                "max": float(values.max()),
                "ci_low": mean - half_width,
                "ci_high": mean + half_width,
                "warn_seed_count": int(statuses.eq("WARN").sum()),
                "fail_seed_count": int(statuses.eq("FAIL").sum()),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _source_fidelity_hashes(frame: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Return the exact clean/injected report hashes bound into the aggregate."""

    if frame.empty:
        return {}
    result: dict[str, dict[str, str]] = {}
    for (scenario_id, scope), group in frame.groupby(
        ["scenario_id", "validation_scope"], sort=True
    ):
        hashes = sorted(set(group["source_report_sha256"].astype(str)))
        if len(hashes) != 1:
            raise ValueError(
                f"Expected one fidelity source hash for {scenario_id}/{scope}; got {hashes}"
            )
        result.setdefault(str(scenario_id), {})[str(scope)] = hashes[0]
    for scenario_id, scopes in result.items():
        if set(scopes) != {"clean", "injected"}:
            raise ValueError(
                f"Fidelity provenance for {scenario_id} lacks exact clean/injected scopes: {scopes}"
            )
    return result


def _mechanism_summary(
    frame: pd.DataFrame,
    *,
    count_column: str = "n_seeds",
    metric_unit_resolver: Callable[[str], str] | None = None,
) -> pd.DataFrame:
    if frame.empty or "label_value" not in frame.columns:
        return pd.DataFrame()
    work = frame.copy()
    if "label_level" not in work.columns:
        work["label_level"] = "mechanism"
    metrics = [column for column in ["pr_auc", "roc_auc", "precision_at_1pct", "amount_recovered_at_1pct"] if column in frame.columns]
    rows = []
    statuses = work.get("status", pd.Series("RUN", index=work.index)).astype(str)
    for (level, label), group in work[statuses.eq("RUN")].groupby(["label_level", "label_value"]):
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            row: dict[str, object] = {
                "label_level": level,
                "label_value": label,
                "metric": metric,
            }
            if metric_unit_resolver is not None:
                row["metric_unit"] = metric_unit_resolver(metric)
            row.update(
                {
                    count_column: int(len(values)),
                    "mean": float(values.mean()),
                    "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "median": float(values.median()),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _fraud_accounting_summary(frame: pd.DataFrame, level_column: str) -> pd.DataFrame:
    if frame.empty or level_column not in frame.columns:
        return pd.DataFrame()
    group_columns = [level_column]
    if level_column == "fraud_subtype" and "fraud_mechanism" in frame.columns:
        group_columns.insert(0, "fraud_mechanism")
    metrics = [
        column
        for column in [
            "fraud_type_weight",
            "fraud_type_weight_share",
            "requested_count",
            "eligible_count",
            "planned_count",
            "skipped_count",
            "attempted_mutation_count",
            "successful_mutation_event_count",
            "failed_mutation_count",
            "inserted_claim_count",
            "unique_affected_claim_count",
            "unique_affected_patient_count",
            "unique_affected_provider_count",
            "final_label_row_count",
            "independently_recomputed_delta_points",
            "independently_recomputed_delta_yen",
        ]
        if column in frame.columns
    ]
    rows: list[dict[str, object]] = []
    for raw_group, group in frame.groupby(group_columns, dropna=False):
        group_values = raw_group if isinstance(raw_group, tuple) else (raw_group,)
        identity = dict(zip(group_columns, group_values))
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append(
                {
                    **identity,
                    "metric": metric,
                    "n_seeds": int(group["seed"].nunique()) if "seed" in group.columns else int(len(values)),
                    "mean": float(values.mean()),
                    "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "median": float(values.median()),
                }
            )
    return pd.DataFrame(rows)


def _finite_float(raw: object, field_name: str) -> float:
    value = float(raw)
    if not np.isfinite(value):
        raise ValueError(f"{field_name} must be finite; found {raw!r}")
    return value


def _slug(value: str) -> str:
    text = "".join(character.lower() if character.isalnum() else "_" for character in str(value))
    return "_".join(part for part in text.split("_") if part) or "unnamed"


def _read_json_required(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_hashes(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): _sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _json_safe_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    safe = frame.astype(object).where(pd.notna(frame), None)
    return safe.to_dict(orient="records")
