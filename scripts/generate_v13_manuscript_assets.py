#!/usr/bin/env python3
"""Generate public-safe v13 manuscript assets from aggregate evidence only.

The generator has two deliberately narrow inputs:

* the corrected ten-scenario historical aggregate; and
* the aggregate-only seed-202611 confirmatory evidence export.

It never opens predictions, claim rows, labels, fold assignments, or identifiers.
Every consumed file is hash-bound by its source manifest, and every generated file
is hash-bound by the resulting asset manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

_CACHE_ROOT = Path(tempfile.gettempdir()) / "jclaims-v13-reporting-cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


ASSET_SCHEMA = "v13-manuscript-assets-v1"
HISTORICAL_SCHEMA = "ten-scenario-corrected-aggregate-v2"
COMPARISON_SCHEMA = "old-vs-corrected-leakage-comparison-v2"
CONFIRMATORY_SCHEMA = "confirmatory-evidence-export-v2"
CONFIRMATORY_SCENARIO_ID = "confirmatory_seed_202611"
CONFIRMATORY_SEED = 202611
CONFIRMATORY_ROLE = "independent_precommitted_confirmatory"
CONFIRMATORY_POOLING = "excluded_from_primary_multiseed_aggregate"
HISTORICAL_ROLE = "corrected_historical_diagnostic_supporting"
HISTORICAL_SUMMARY_COUNT_FIELD = "n_scenarios"
PUBLIC_FINAL_SCOPE = "precommitted_new_seed_single_access_final_interval"
DEVELOPMENT_SCOPE = "confirmatory_development_nested_temporal_cv"
SELECTION_METRIC = "fraud_amount_recovered_at_1pct"
SELECTION_METRIC_UNIT = "JPY"
PR_AUC_DEFINITION = "sklearn_average_precision_score_non_interpolated"
HISTORICAL_TABLE_METRIC_UNITS = {
    "pr_auc": "unitless",
    "roc_auc": "unitless",
    "brier_score": "squared_probability",
    "ece": "probability",
    "precision_at_1pct": "proportion",
    "recall_at_1pct": "proportion",
    "fraud_amount_recovered_at_1pct": "JPY",
}
HISTORICAL_MECHANISM_METRIC_UNITS = {
    "pr_auc": "unitless",
    "roc_auc": "unitless",
    "precision_at_1pct": "proportion",
    "amount_recovered_at_1pct": "JPY",
}
HISTORICAL_COMPARISON_METRIC_UNITS = {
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
_LATEX_TABULAR_END = (
    chr(92) + "bottomrule\n" + chr(92) + "end{tabular}\n"
)
LEGACY_PR_AUC_DEFINITION = "legacy_trapezoidal_precision_recall_integral_without_origin"
PR_NONCOMPARABILITY = "NOT_COMPARABLE_METRIC_IMPLEMENTATION_CHANGED"
OVERALL_PR_COMPARABILITY = "COMPARABLE_COMMON_AVERAGE_PRECISION_DEFINITION"
PR_DERIVED_KEYS = (
    "mechanism_macro_pr_auc",
    "ablation_all_features_mean_pr_auc",
)
ALL_COMPARISON_KEYS = ("pr_auc", *PR_DERIVED_KEYS)
SCENARIO_IDS = (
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
SCENARIO_SEEDS = {
    "primary_seed_202604": 202604,
    "primary_seed_202605": 202605,
    "primary_seed_202606": 202606,
    "primary_seed_202607": 202607,
    "primary_seed_202608": 202608,
    "rate_01_seed_202604": 202604,
    "rate_05_seed_202604": 202604,
    "composition_longitudinal_challenge_seed_202604": 202604,
    "legacy_compatible_seed_202604": 202604,
    "marginal_comparator_seed_202604": 202604,
}
HISTORICAL_FILES = (
    "ten_scenario_corrected_values.csv",
    "ten_scenario_corrected_summary.csv",
    "ten_scenario_per_mechanism_values.csv",
    "ten_scenario_per_mechanism_summary.csv",
    "old_vs_corrected_leakage_comparison.csv",
    "old_vs_corrected_leakage_comparison.json",
    "primary_corrected_model_attribution.csv",
    "primary_corrected_permutation_importance.csv",
    "primary_corrected_ablation_summary.csv",
    "primary_corrected_diagnostic_metadata.json",
)
PRIMARY_DIAGNOSTIC_SCENARIO_ID = "primary_seed_202604"
PRIMARY_DIAGNOSTIC_SCHEMA = "v13-primary-corrected-diagnostic-bundle-v1"
PRIMARY_DIAGNOSTIC_FILES = (
    "primary_corrected_model_attribution.csv",
    "primary_corrected_permutation_importance.csv",
    "primary_corrected_ablation_summary.csv",
)
CONFIRMATORY_FILES = (
    "confirmatory_result.csv",
    "confirmatory_development_model_comparison.csv",
    "confirmatory_top_k_curve.csv",
    "confirmatory_threshold_metrics.csv",
    "confirmatory_calibration_curve.csv",
    "confirmatory_development_fold_metrics.csv",
    "confirmatory_development_ablation_summary.csv",
    "confirmatory_selected_hyperparameters.json",
)
CONFIRMATORY_SOURCE_RUN_PATHS = {
    "generation_manifest.json": "generate/manifest.json",
    "frozen_policy.json": "model/frozen_policy.json",
    "final_test_access.json": "model/final_test_access.json",
    "experiment_manifest.json": "model/experiment_manifest.json",
    "metrics_summary.csv": "model/metrics_summary.csv",
    "bootstrap_confidence_intervals.csv": (
        "model/bootstrap_confidence_intervals.csv"
    ),
    "top_k_metrics.csv": "model/top_k_metrics.csv",
    "threshold_metrics.csv": "model/threshold_metrics.csv",
    "model_comparison.csv": "model/model_comparison.csv",
    "fold_metrics.csv": "model/fold_metrics.csv",
    "inner_cv_trials.csv": "model/inner_cv_trials.csv",
    "final_model_inner_cv_trials.csv": (
        "model/final_model_inner_cv_trials.csv"
    ),
    "calibration_curve.csv": "model/calibration_curve.csv",
    "ablation_metrics.csv": "model/ablation_metrics.csv",
    "ablation_delta_vs_baseline.csv": (
        "model/ablation_delta_vs_baseline.csv"
    ),
    "resolved_ml_config.json": "model/resolved_ml_config.json",
    "frozen_feature_list.json": "model/frozen_feature_list.json",
    "final_test_partition_evidence.json": (
        "model/final_test_partition_evidence.json"
    ),
    "final_feature_contract_audit.json": (
        "model/final_feature_contract_audit.json"
    ),
    "model_categorical_value_provenance.csv": (
        "model/model_categorical_value_provenance.csv"
    ),
    "clean_vs_injected_categorical_vocabulary.csv": (
        "model/clean_vs_injected_categorical_vocabulary.csv"
    ),
    "fraud_created_model_value_audit.csv": (
        "model/fraud_created_model_value_audit.csv"
    ),
    "episode_semantics_remediation_audit.csv": (
        "model/episode_semantics_remediation_audit.csv"
    ),
    "episode_semantics_remediation_summary.json": (
        "model/episode_semantics_remediation_summary.json"
    ),
    "fitted_transformed_feature_audit.csv": (
        "model/fitted_transformed_feature_audit.csv"
    ),
    "fitted_transformed_feature_contract.json": (
        "model/fitted_transformed_feature_contract.json"
    ),
}
REQUIRED_CONFIRMATORY_SOURCE_HASHES = frozenset(
    {
        "execution_identity.json",
        "confirmatory_preaccess_attestation.json",
        "scenario_manifest.json",
        "scenario_completion.json",
        "generation_manifest.json",
        "frozen_policy.json",
        "final_test_access.json",
        "durable_final_test_access.json",
        "experiment_manifest.json",
        "metrics_summary.csv",
        "bootstrap_confidence_intervals.csv",
        "top_k_metrics.csv",
        "threshold_metrics.csv",
        "model_comparison.csv",
        "fold_metrics.csv",
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
        "calibration_curve.csv",
        "ablation_metrics.csv",
        "ablation_delta_vs_baseline.csv",
        "resolved_ml_config.json",
        "frozen_feature_list.json",
        "final_test_partition_evidence.json",
        "final_feature_contract_audit.json",
        "model_categorical_value_provenance.csv",
        "clean_vs_injected_categorical_vocabulary.csv",
        "fraud_created_model_value_audit.csv",
        "episode_semantics_remediation_audit.csv",
        "episode_semantics_remediation_summary.json",
        "fitted_transformed_feature_audit.csv",
        "fitted_transformed_feature_contract.json",
    }
)
COMPARABLE_KEYS = (
    "development_selection_value",
    "roc_auc",
    "brier_score",
    "ece",
    "precision_at_1pct",
    "recall_at_1pct",
    "fraud_amount_recovered_at_1pct",
    "mechanism_macro_precision_at_1pct",
    "mechanism_total_amount_recovered_at_1pct",
    "ablation_all_features_mean_amount_recovered_at_1pct",
)
HISTORICAL_TABLE_METRICS = (
    "pr_auc",
    "roc_auc",
    "brier_score",
    "ece",
    "precision_at_1pct",
    "recall_at_1pct",
    "fraud_amount_recovered_at_1pct",
)
PROHIBITED_PUBLIC_COLUMNS = frozenset(
    {
        "claim_id",
        "patient_id",
        "provider_id",
        "episode_id",
        "institution_id",
        "member_id",
        "row_id",
        "fold_assignment",
        "target",
        "label",
        "is_fraud",
        "y_true",
        "y_score",
    }
)
FORBIDDEN_EXPLAINABILITY_TERMS = frozenset(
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
        "duplicate_billing",
        "duplicate_near_claim",
        "drug_overprescribing",
        "dpc_severity_upcoding",
        "phantom_billing",
        "provider_collusion",
        "exact_duplicate",
        "same_family_duplicate",
        "adjacent_month_duplicate",
        "near_duplicate_claim",
        "higher_cost_same_family",
        "provider_level_peer_outlier",
        "excess_days_supply",
        "early_refill",
        "duplicate_therapeutic_class",
        "high_cost_substitution",
        "diagnosis_incompatible_prescribing",
        "valid_dpc_table_transition",
        "artificial_short_episode",
        "bundle_to_components",
        "shared_patient_cluster",
        "phantom_short_episode",
        "adjacent_month_duplicate_episode",
    }
)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")


def generate_assets(
    historical_aggregate_dir: str | Path,
    confirmatory_evidence_dir: str | Path,
    output_dir: str | Path,
    *,
    project_root: str | Path | None = None,
    primary_diagnostic_scenario_dir: str | Path | None = None,
    confirmatory_scenario_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    """Validate both evidence families and atomically publish v13 assets."""

    historical_dir = Path(historical_aggregate_dir).resolve()
    confirmatory_dir = Path(confirmatory_evidence_dir).resolve()
    destination = Path(output_dir).resolve()
    project = (
        Path(project_root).resolve()
        if project_root is not None
        else Path(
            os.path.commonpath(
                [historical_dir, confirmatory_dir, destination.parent]
            )
        ).resolve()
    )
    primary_scenario_dir = (
        Path(primary_diagnostic_scenario_dir).resolve()
        if primary_diagnostic_scenario_dir is not None
        else (historical_dir.parent / PRIMARY_DIAGNOSTIC_SCENARIO_ID).resolve()
    )
    confirmatory_run_dir = (
        Path(confirmatory_scenario_dir).resolve()
        if confirmatory_scenario_dir is not None
        else (
            confirmatory_dir.parent / CONFIRMATORY_SCENARIO_ID
        ).resolve()
    )
    for label, path in (
        ("historical aggregate", historical_dir),
        ("confirmatory public evidence", confirmatory_dir),
        ("primary diagnostic scenario", primary_scenario_dir),
        ("confirmatory scenario", confirmatory_run_dir),
    ):
        if not path.is_dir() or not path.is_relative_to(project):
            raise ValueError(
                f"{label} root must be an existing project-relative directory: "
                f"{path}"
            )
    if not destination.is_relative_to(project):
        raise ValueError("v13 asset output must remain inside project_root.")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite asset directory: {destination}")

    historical = _load_historical(historical_dir)
    confirmatory = _load_confirmatory(confirmatory_dir)
    frames = _build_reporting_frames(historical, confirmatory)
    disclosures = _disclosures()

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.inprogress-",
            dir=destination.parent,
        )
    )
    try:
        _write_outputs(staging, frames, disclosures)
        figure_records = _write_figure_caption_metadata(
            staging,
            historical,
            confirmatory,
        )
        table_records = _build_table_provenance_records(
            staging,
            historical,
            confirmatory,
        )
        source_root_by_asset = {
            "Fig_v13_corrected_historical_results": (
                "v13_historical_aggregate"
            ),
            "Table_v13_corrected_historical_results": (
                "v13_historical_aggregate"
            ),
            "Table_v13_leakage_correction_summary": (
                "v13_historical_aggregate"
            ),
            "Table_v13_corrected_mechanism_summary": (
                "v13_historical_aggregate"
            ),
            "Fig_v13_confirmatory_development": "confirmatory_scenario",
            "Fig_v13_confirmatory_calibration": "confirmatory_scenario",
            "Table_v13_confirmatory_result": "confirmatory_scenario",
            "Table5_operational_thresholds": "confirmatory_scenario",
            "Fig4_feature_importance": "primary_diagnostic_scenario",
            "Fig5_permutation_importance": "primary_diagnostic_scenario",
            "Fig8_ablation": "primary_diagnostic_scenario",
            "Table8_temporal_ablation": "primary_diagnostic_scenario",
        }
        for record in [*figure_records, *table_records]:
            asset_id = str(
                record.get("figure_id") or record.get("table_id") or ""
            )
            if asset_id not in source_root_by_asset:
                raise ValueError(
                    f"Asset provenance record has no canonical identity: {asset_id}"
                )
            source_root_key = source_root_by_asset[asset_id]
            record["source_root_key"] = source_root_key
            raw_hashes = record.get("source_artifact_sha256")
            if not isinstance(raw_hashes, dict) or not raw_hashes:
                raise ValueError(
                    f"Asset source hash ledger is missing: {asset_id}"
                )
            if source_root_key == "confirmatory_scenario":
                try:
                    normalized_hashes = {
                        CONFIRMATORY_SOURCE_RUN_PATHS[str(name)]: str(digest)
                        for name, digest in raw_hashes.items()
                    }
                except KeyError as exc:
                    raise ValueError(
                        "Confirmatory asset source hash lacks a canonical "
                        f"scenario-relative path: {asset_id}"
                    ) from exc
                source_root = confirmatory_run_dir
            elif source_root_key == "primary_diagnostic_scenario":
                normalized_hashes = {
                    str(name): str(digest)
                    for name, digest in raw_hashes.items()
                }
                source_root = primary_scenario_dir
            else:
                normalized_hashes = {}
                for name, digest in raw_hashes.items():
                    relative = str(name).removeprefix("aggregate/")
                    candidate = (historical_dir / relative).resolve()
                    if candidate.is_file():
                        normalized_hashes[relative] = str(digest)
                if not normalized_hashes:
                    raise ValueError(
                        "Historical aggregate asset has no reopenable source "
                        f"hashes: {asset_id}"
                    )
                source_root = historical_dir
            for relative, digest in normalized_hashes.items():
                source_path = (source_root / relative).resolve()
                if (
                    not source_path.is_relative_to(source_root)
                    or not source_path.is_file()
                    or _sha256(source_path) != digest
                ):
                    raise ValueError(
                        "Asset source path/hash does not reopen under "
                        f"{source_root_key}: {relative}"
                    )
            record["source_artifact_sha256"] = normalized_hashes
        _assert_public_safe(staging)
        generated = {
            path.relative_to(staging).as_posix(): {
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        historical_run_ids = {
            "aggregate_run_id": str(
                historical["manifest"]["aggregate_run_id"]
            )
        }
        primary_run_ids = {
            key: str(value)
            for key, value in historical["diagnostic_metadata"][
                "run_ids"
            ].items()
        }
        confirmatory_run_ids = {
            key: str(value)
            for key, value in confirmatory["manifest"]["run_ids"].items()
        }
        overlay_run_ids = {
            "historical_aggregate_run_id": historical_run_ids[
                "aggregate_run_id"
            ],
            "primary_diagnostic_combined_run_id": primary_run_ids[
                "combined_run_id"
            ],
            "confirmatory_combined_run_id": confirmatory_run_ids[
                "combined_run_id"
            ],
        }
        source_roots = {
            "v13_historical_aggregate": {
                "project_relative": historical_dir.relative_to(project).as_posix(),
                "run_ids": historical_run_ids,
            },
            "primary_diagnostic_scenario": {
                "project_relative": primary_scenario_dir.relative_to(
                    project
                ).as_posix(),
                "run_ids": primary_run_ids,
            },
            "confirmatory_public_evidence": {
                "project_relative": confirmatory_dir.relative_to(
                    project
                ).as_posix(),
                "run_ids": confirmatory_run_ids,
            },
            "confirmatory_scenario": {
                "project_relative": confirmatory_run_dir.relative_to(
                    project
                ).as_posix(),
                "run_ids": confirmatory_run_ids,
            },
            "v13_overlay_assets": {
                "project_relative": destination.relative_to(project).as_posix(),
                "run_ids": overlay_run_ids,
            },
        }

        def source_descriptor(
            *,
            root_key: str,
            root: Path,
            path: Path,
            run_ids: dict[str, str],
        ) -> dict[str, object]:
            if not path.is_file() or not path.is_relative_to(root):
                raise ValueError(f"Source artifact is outside {root_key}: {path}")
            return {
                "root_key": root_key,
                "run_relative": path.relative_to(root).as_posix(),
                "project_relative": path.relative_to(project).as_posix(),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
                "run_ids": run_ids,
            }

        source_artifacts = {
            "historical_aggregate_manifest": source_descriptor(
                root_key="v13_historical_aggregate",
                root=historical_dir,
                path=(
                    historical_dir
                    / "ten_scenario_corrected_manifest.json"
                ),
                run_ids=historical_run_ids,
            ),
            "primary_diagnostic_metadata": source_descriptor(
                root_key="v13_historical_aggregate",
                root=historical_dir,
                path=(
                    historical_dir
                    / "primary_corrected_diagnostic_metadata.json"
                ),
                run_ids=primary_run_ids,
            ),
            "confirmatory_manifest": source_descriptor(
                root_key="confirmatory_public_evidence",
                root=confirmatory_dir,
                path=(
                    confirmatory_dir
                    / "confirmatory_evidence_manifest.json"
                ),
                run_ids=confirmatory_run_ids,
            ),
        }
        manifest = {
            "schema_version": ASSET_SCHEMA,
            "validation_status": "PASS",
            "historical_evidence_role": HISTORICAL_ROLE,
            "confirmatory_evidence_role": CONFIRMATORY_ROLE,
            "confirmatory_scenario_id": CONFIRMATORY_SCENARIO_ID,
            "confirmatory_seed": CONFIRMATORY_SEED,
            "historical_aggregate_run_id": historical["manifest"][
                "aggregate_run_id"
            ],
            "primary_diagnostic_run_ids": historical[
                "diagnostic_metadata"
            ]["run_ids"],
            "confirmatory_run_ids": confirmatory["manifest"]["run_ids"],
            "selection_metric": SELECTION_METRIC,
            "selection_metric_unit": SELECTION_METRIC_UNIT,
            "pr_auc_definition": PR_AUC_DEFINITION,
            "overall_pr_auc_comparability_status": OVERALL_PR_COMPARABILITY,
            "noncomparable_pr_derived_status": PR_NONCOMPARABILITY,
            "raw_row_level_data_included": False,
            "confidential_or_real_claim_data_included": False,
            "source_artifacts": source_artifacts,
            "source_roots": source_roots,
            "figures": figure_records,
            "tables": table_records,
            "generated_files": generated,
        }
        _write_json(staging / "v13_manuscript_asset_manifest.json", manifest)
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(staging, destination)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _load_historical(directory: Path) -> dict[str, Any]:
    manifest_path = directory / "ten_scenario_corrected_manifest.json"
    manifest = _read_json(manifest_path)
    if (
        manifest.get("schema_version") != HISTORICAL_SCHEMA
        or manifest.get("status") != "COMPLETE"
        or manifest.get("evidence_role") != HISTORICAL_ROLE
        or manifest.get("pr_auc_definition") != PR_AUC_DEFINITION
        or manifest.get("summary_count_field")
        != HISTORICAL_SUMMARY_COUNT_FIELD
        or manifest.get("comparison_metric_units")
        != HISTORICAL_COMPARISON_METRIC_UNITS
        or manifest.get("scenario_ids") != list(SCENARIO_IDS)
        or manifest.get("scenario_count") != len(SCENARIO_IDS)
        or manifest.get("confirmatory_scenario_included") is not False
        or not str(manifest.get("aggregate_run_id", "")).startswith(
            "ten-scenario-corrected-"
        )
    ):
        raise ValueError("Corrected historical manifest identity/status is invalid.")
    _require_hash_map(
        manifest.get("source_scenario_completion_sha256"),
        expected_keys=set(SCENARIO_IDS),
        context="historical scenario-completion hashes",
    )
    _require_hash_map(
        manifest.get("source_generation_reuse_manifest_sha256"),
        expected_keys=set(SCENARIO_IDS),
        context="historical generation-reuse hashes",
    )
    artifacts = manifest.get("artifact_sha256")
    if not isinstance(artifacts, dict) or set(artifacts) != set(HISTORICAL_FILES):
        raise ValueError("Corrected historical artifact hash inventory is incomplete.")
    for name in HISTORICAL_FILES:
        path = directory / name
        _require_file_hash(path, artifacts[name], f"historical artifact {name}")

    values = pd.read_csv(directory / "ten_scenario_corrected_values.csv")
    summary = pd.read_csv(directory / "ten_scenario_corrected_summary.csv")
    mechanism_values = pd.read_csv(directory / "ten_scenario_per_mechanism_values.csv")
    mechanism_summary = pd.read_csv(
        directory / "ten_scenario_per_mechanism_summary.csv"
    )
    comparison = pd.read_csv(directory / "old_vs_corrected_leakage_comparison.csv")
    comparison_json = _read_json(directory / "old_vs_corrected_leakage_comparison.json")
    attribution = pd.read_csv(
        directory / "primary_corrected_model_attribution.csv"
    )
    permutation = pd.read_csv(
        directory / "primary_corrected_permutation_importance.csv"
    )
    ablation = pd.read_csv(
        directory / "primary_corrected_ablation_summary.csv"
    )
    diagnostic_metadata = _read_json(
        directory / "primary_corrected_diagnostic_metadata.json"
    )
    _validate_historical_values(values, manifest)
    _validate_historical_summary(values, summary)
    _validate_mechanism_evidence(mechanism_values, mechanism_summary)
    _validate_comparison(
        comparison,
        comparison_json,
        directory / "old_vs_corrected_leakage_comparison.csv",
    )
    _validate_primary_diagnostic_bundle(
        directory,
        manifest,
        diagnostic_metadata,
        attribution,
        permutation,
        ablation,
    )
    return {
        "manifest": manifest,
        "values": values,
        "summary": summary,
        "mechanism_summary": mechanism_summary,
        "comparison": comparison,
        "comparison_json": comparison_json,
        "attribution": attribution,
        "permutation": permutation,
        "ablation": ablation,
        "diagnostic_metadata": diagnostic_metadata,
    }


def _validate_historical_values(
    values: pd.DataFrame,
    manifest: dict[str, Any],
) -> None:
    required = {
        "scenario_id",
        "seed",
        "evidence_role",
        "selection_metric",
        "selection_metric_unit",
        "final_test_access_count",
        "scenario_completion_sha256",
        "pr_auc_definition",
        *HISTORICAL_TABLE_METRICS,
    }
    _require_columns(values, required, "corrected historical values")
    if (
        len(values) != len(SCENARIO_IDS)
        or values["scenario_id"].duplicated().any()
        or tuple(values["scenario_id"].astype(str)) != SCENARIO_IDS
    ):
        raise ValueError(
            "Corrected historical values do not contain the exact scenarios."
        )
    for row in values.itertuples(index=False):
        scenario_id = str(row.scenario_id)
        if int(row.seed) != SCENARIO_SEEDS[scenario_id]:
            raise ValueError(f"Historical seed mismatch for {scenario_id}.")
        if str(row.scenario_completion_sha256) != str(
            manifest["source_scenario_completion_sha256"][scenario_id]
        ):
            raise ValueError(
                f"Historical scenario-completion binding mismatch for {scenario_id}."
            )
    if set(values["evidence_role"].astype(str)) != {HISTORICAL_ROLE}:
        raise ValueError("Historical values have an invalid evidence role.")
    if set(values["pr_auc_definition"].astype(str)) != {PR_AUC_DEFINITION}:
        raise ValueError("Historical values have an invalid PR-AUC definition.")
    _validate_metric_identity(values, "historical values")
    if set(pd.to_numeric(values["final_test_access_count"], errors="raise")) != {1}:
        raise ValueError("Historical values do not report one final-test access.")
    _require_finite_frame(values, HISTORICAL_TABLE_METRICS, "historical values")


def _validate_historical_summary(
    values: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    required = {
        "metric",
        "metric_unit",
        HISTORICAL_SUMMARY_COUNT_FIELD,
        "mean",
        "standard_deviation",
        "minimum",
        "maximum",
        "median",
    }
    _require_columns(summary, required, "historical summary")
    if summary["metric"].astype(str).duplicated().any():
        raise ValueError("Historical summary contains duplicate metric rows.")
    indexed = summary.set_index(summary["metric"].astype(str))
    for metric in HISTORICAL_TABLE_METRICS:
        if metric not in indexed.index:
            raise ValueError(f"Historical summary lacks {metric}.")
        observed = indexed.loc[metric]
        source = pd.to_numeric(values[metric], errors="raise")
        if str(observed["metric_unit"]) != HISTORICAL_TABLE_METRIC_UNITS[metric]:
            raise ValueError(
                f"Historical summary has the wrong unit for {metric}."
            )
        expected = {
            HISTORICAL_SUMMARY_COUNT_FIELD: len(source),
            "mean": source.mean(),
            "standard_deviation": source.std(ddof=1),
            "minimum": source.min(),
            "maximum": source.max(),
            "median": source.median(),
        }
        for field, value in expected.items():
            if not _same_number(observed[field], value):
                raise ValueError(
                    f"Historical summary does not reconcile: {metric}.{field}."
                )


def _validate_mechanism_evidence(
    values: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    value_required = {
        "scenario_id",
        "label_level",
        "label_value",
        "status",
        "pr_auc",
        "precision_at_1pct",
        "amount_recovered_at_1pct",
    }
    summary_required = {
        "label_level",
        "label_value",
        "metric",
        "metric_unit",
        HISTORICAL_SUMMARY_COUNT_FIELD,
        "mean",
        "standard_deviation",
        "minimum",
        "maximum",
        "median",
    }
    _require_columns(values, value_required, "historical mechanism values")
    _require_columns(summary, summary_required, "historical mechanism summary")
    if values.empty or summary.empty:
        raise ValueError("Historical mechanism evidence is empty.")
    if not set(values["scenario_id"].astype(str)).issubset(set(SCENARIO_IDS)):
        raise ValueError("Historical mechanism evidence has an unknown scenario.")
    if not set(summary["metric"].astype(str)).issubset(
        {
            "pr_auc",
            "roc_auc",
            "precision_at_1pct",
            "amount_recovered_at_1pct",
        }
    ):
        raise ValueError("Historical mechanism summary has an unknown metric.")
    if summary.duplicated(["label_level", "label_value", "metric"]).any():
        raise ValueError("Historical mechanism summary contains duplicate rows.")
    expected_units = summary["metric"].astype(str).map(
        HISTORICAL_MECHANISM_METRIC_UNITS
    )
    if (
        expected_units.isna().any()
        or not summary["metric_unit"].astype(str).eq(expected_units).all()
        or not pd.to_numeric(
            summary[HISTORICAL_SUMMARY_COUNT_FIELD],
            errors="raise",
        ).eq(len(SCENARIO_IDS)).all()
    ):
        raise ValueError(
            "Historical mechanism summary has stale scenario counts or units."
        )
    if any(
        _contains_identifier_token(value)
        for value in summary["label_value"].astype(str)
    ):
        raise ValueError("Historical mechanism labels resemble row identifiers.")


def _validate_comparison(
    comparison: pd.DataFrame,
    payload: dict[str, Any],
    comparison_path: Path,
) -> None:
    required = {
        "scenario_id",
        "old_evidence_status",
        "corrected_evidence_status",
        "old_selected_model_family",
        "corrected_selected_model_family",
        "old_known_leakage_descriptor_count",
        "corrected_known_leakage_descriptor_count",
        "old_pr_auc_definition",
        "corrected_pr_auc_definition",
        "old_reported_pr_auc",
        "corrected_reported_pr_auc",
        "pr_auc_comparability_status",
    }
    for key in (*ALL_COMPARISON_KEYS, *COMPARABLE_KEYS):
        required.update(
            {
                f"old_{key}",
                f"corrected_{key}",
                f"delta_{key}",
                f"comparability_{key}",
            }
        )
    _require_columns(comparison, required, "old-vs-corrected comparison")
    if (
        len(comparison) != len(SCENARIO_IDS)
        or comparison["scenario_id"].duplicated().any()
        or tuple(comparison["scenario_id"].astype(str)) != SCENARIO_IDS
    ):
        raise ValueError("Old-vs-corrected comparison has an invalid scenario set.")
    if set(comparison["old_evidence_status"].astype(str)) != {
        "WITHDRAWN_CONTAMINATED_MODEL_INPUTS"
    } or set(comparison["corrected_evidence_status"].astype(str)) != {
        "HISTORICAL_DIAGNOSTIC_SUPPORTING_WITH_PRIOR_FINAL_ACCESS"
    }:
        raise ValueError("Old-vs-corrected evidence statuses are invalid.")
    if (
        set(comparison["old_pr_auc_definition"].astype(str))
        != {LEGACY_PR_AUC_DEFINITION}
        or set(comparison["corrected_pr_auc_definition"].astype(str))
        != {PR_AUC_DEFINITION}
        or set(comparison["pr_auc_comparability_status"].astype(str))
        != {OVERALL_PR_COMPARABILITY}
    ):
        raise ValueError("PR-AUC definition/comparability contract is invalid.")
    old_common = pd.to_numeric(comparison["old_pr_auc"], errors="raise")
    corrected_common = pd.to_numeric(comparison["corrected_pr_auc"], errors="raise")
    overall_delta = pd.to_numeric(comparison["delta_pr_auc"], errors="raise")
    if not np.allclose(
        overall_delta,
        corrected_common - old_common,
        rtol=0.0,
        atol=1e-12,
    ) or set(comparison["comparability_pr_auc"].astype(str)) != {
        OVERALL_PR_COMPARABILITY
    }:
        raise ValueError(
            "Overall PR-AUC delta is not bound to the common average-precision "
            "definition."
        )
    _require_finite_frame(
        comparison,
        [
            "old_reported_pr_auc",
            "corrected_reported_pr_auc",
            "old_pr_auc",
            "corrected_pr_auc",
            "delta_pr_auc",
        ],
        "old-vs-corrected overall PR-AUC comparison",
    )
    if not np.allclose(
        pd.to_numeric(comparison["corrected_reported_pr_auc"], errors="raise"),
        corrected_common,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "Corrected reported PR-AUC does not reconcile with common-definition "
            "average precision."
        )
    for key in PR_DERIVED_KEYS:
        delta = pd.to_numeric(comparison[f"delta_{key}"], errors="coerce")
        if delta.notna().any() or set(
            comparison[f"comparability_{key}"].astype(str)
        ) != {PR_NONCOMPARABILITY}:
            raise ValueError(
                f"Legacy PR-derived delta must be withheld as noncomparable: {key}."
            )
    for key in COMPARABLE_KEYS:
        old = pd.to_numeric(comparison[f"old_{key}"], errors="raise")
        corrected = pd.to_numeric(comparison[f"corrected_{key}"], errors="raise")
        delta = pd.to_numeric(comparison[f"delta_{key}"], errors="raise")
        # CSV round-trips of fold means expressed in absolute JPY can differ
        # by a few 1e-11 yen after subtracting two ~1e7 values. Preserve a
        # sub-micro-yen absolute tolerance for amount-valued fields while
        # retaining the tighter probability-metric tolerance.
        absolute_tolerance = (
            1e-6
            if "amount" in key or key == "development_selection_value"
            else 1e-12
        )
        if not np.allclose(
            delta,
            corrected - old,
            rtol=0.0,
            atol=absolute_tolerance,
        ) or set(
            comparison[f"comparability_{key}"].astype(str)
        ) != {"COMPARABLE_SAME_DEFINITION"}:
            raise ValueError(f"Comparable correction delta is invalid: {key}.")

    pr_contract = payload.get("pr_auc_comparability")
    noncomparable_contract = payload.get("noncomparable_pr_derived_fields")
    if (
        payload.get("schema_version") != COMPARISON_SCHEMA
        or payload.get("status") != "COMPLETE"
        or payload.get("scenario_count") != len(SCENARIO_IDS)
        or payload.get("comparison_csv_sha256") != _sha256(comparison_path)
        or not isinstance(pr_contract, dict)
        or pr_contract.get("status") != OVERALL_PR_COMPARABILITY
        or pr_contract.get("common_comparison_definition") != PR_AUC_DEFINITION
        or pr_contract.get("old_reported_definition") != LEGACY_PR_AUC_DEFINITION
        or pr_contract.get("old_comparable_value_method")
        != "post_hoc_recomputation_from_withdrawn_calibrated_scores"
        or pr_contract.get("corrected_reported_definition") != PR_AUC_DEFINITION
        or pr_contract.get("direct_overall_pr_auc_delta_available") is not True
        or not isinstance(noncomparable_contract, dict)
        or noncomparable_contract.get("status") != PR_NONCOMPARABILITY
        or noncomparable_contract.get("affected_fields") != sorted(PR_DERIVED_KEYS)
        or noncomparable_contract.get("delta_policy")
        != "withheld_not_attributed_to_leakage_correction"
        or set(payload.get("scenarios", {})) != set(SCENARIO_IDS)
    ):
        raise ValueError("Old-vs-corrected comparison JSON contract is invalid.")


def _validate_primary_diagnostic_bundle(
    directory: Path,
    historical_manifest: dict[str, Any],
    metadata: dict[str, Any],
    attribution: pd.DataFrame,
    permutation: pd.DataFrame,
    ablation: pd.DataFrame,
) -> None:
    """Fail closed on the corrected primary explainability figure inputs."""

    run_ids = metadata.get("run_ids")
    source_hashes = metadata.get("source_artifact_sha256")
    public_hashes = metadata.get("public_artifact_sha256")
    required_source_hashes = {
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
    }
    if (
        metadata.get("schema_version") != PRIMARY_DIAGNOSTIC_SCHEMA
        or metadata.get("status") != "PASS"
        or metadata.get("scenario_id") != PRIMARY_DIAGNOSTIC_SCENARIO_ID
        or metadata.get("evidence_role") != HISTORICAL_ROLE
        or metadata.get("pr_auc_definition") != PR_AUC_DEFINITION
        or metadata.get("permutation_method")
        != "repeated_permutation_pr_auc_delta"
        or metadata.get("permutation_score_scale")
        != "frozen_calibrated_probability"
        or int(metadata.get("permutation_repeats", -1)) <= 0
        or metadata.get("ablation_method")
        != "pre_final_temporal_development_feature_family_retraining"
        or metadata.get("raw_row_level_data_included") is not False
        or metadata.get("claim_patient_provider_identifiers_included") is not False
        or not isinstance(run_ids, dict)
        or set(run_ids)
        != {
            "generation_run_id",
            "model_experiment_id",
            "combined_run_id",
        }
        or any(not str(value) for value in run_ids.values())
        or not isinstance(source_hashes, dict)
        or not required_source_hashes.issubset(source_hashes)
        or any(not _is_sha256(value) for value in source_hashes.values())
        or not isinstance(public_hashes, dict)
        or set(public_hashes) != set(PRIMARY_DIAGNOSTIC_FILES)
        or historical_manifest.get("primary_diagnostic_scenario_id")
        != PRIMARY_DIAGNOSTIC_SCENARIO_ID
        or historical_manifest.get("primary_diagnostic_run_ids") != run_ids
        or historical_manifest.get(
            "primary_diagnostic_source_artifact_sha256"
        )
        != source_hashes
    ):
        raise ValueError(
            "Corrected primary diagnostic metadata/run/source-hash contract is invalid."
        )
    for name in PRIMARY_DIAGNOSTIC_FILES:
        _require_file_hash(
            directory / name,
            public_hashes[name],
            f"corrected primary diagnostic {name}",
        )

    attribution_required = {
        "run_id",
        "scenario_id",
        "evidence_role",
        "rank",
        "transformed_feature_name",
        "importance",
        "method",
        "status",
        "selected_model_family",
        "feature_name_source",
        "model_fit_scope",
        "score_scale",
    }
    _require_columns(
        attribution,
        attribution_required,
        "corrected primary model attribution",
    )
    if (
        attribution.empty
        or attribution["transformed_feature_name"].astype(str).duplicated().any()
        or set(attribution["method"].astype(str))
        not in [
            {"native_feature_importance"},
            {"absolute_model_coefficient"},
        ]
        or set(attribution["status"].astype(str)) != {"AVAILABLE"}
        or set(attribution["feature_name_source"].astype(str))
        != {"fitted_preprocessor.get_feature_names_out"}
        or set(attribution["score_scale"].astype(str))
        != {"not_applicable_model_parameter_attribution"}
    ):
        raise ValueError(
            "Corrected primary model attribution method/name contract is invalid."
        )
    _validate_primary_diagnostic_identity(attribution, run_ids)
    _require_finite_frame(
        attribution,
        ["rank", "importance"],
        "corrected primary model attribution",
    )
    if (
        not np.array_equal(
            pd.to_numeric(attribution["rank"], errors="raise").astype(int),
            np.arange(1, len(attribution) + 1),
        )
        or (pd.to_numeric(attribution["importance"], errors="raise") < 0).any()
    ):
        raise ValueError("Corrected primary attribution ranks/values are invalid.")
    _reject_forbidden_feature_labels(
        attribution["transformed_feature_name"],
        "corrected primary model attribution",
    )

    permutation_required = {
        "run_id",
        "scenario_id",
        "evidence_role",
        "rank",
        "raw_feature_name",
        "mean_pr_auc_decrease",
        "std_pr_auc_decrease",
        "n_repeats",
        "baseline_metric_name",
        "baseline_metric_value",
        "reported_final_pr_auc",
        "pr_auc_definition",
        "score_scale",
        "raw_or_calibrated_scores",
        "method",
        "evaluation_scope",
        "calibration_status",
        "baseline_reconciles_with_reported_final_pr_auc",
    }
    _require_columns(
        permutation,
        permutation_required,
        "corrected primary permutation importance",
    )
    if (
        permutation.empty
        or permutation["raw_feature_name"].astype(str).duplicated().any()
        or set(permutation["baseline_metric_name"].astype(str))
        != {"sklearn_average_precision_score"}
        or set(permutation["pr_auc_definition"].astype(str))
        != {PR_AUC_DEFINITION}
        or set(permutation["score_scale"].astype(str))
        != {"frozen_calibrated_probability"}
        or set(permutation["raw_or_calibrated_scores"].astype(str))
        != {"calibrated"}
        or set(permutation["method"].astype(str))
        != {"repeated_permutation_pr_auc_delta"}
        or set(permutation["evaluation_scope"].astype(str))
        != {"untouched_final_temporal_interval"}
        or not permutation[
            "baseline_reconciles_with_reported_final_pr_auc"
        ]
        .map(_strict_bool)
        .all()
    ):
        raise ValueError(
            "Corrected primary permutation method/scope/score-scale contract is invalid."
        )
    _validate_primary_diagnostic_identity(permutation, run_ids)
    _require_finite_frame(
        permutation,
        [
            "rank",
            "mean_pr_auc_decrease",
            "std_pr_auc_decrease",
            "n_repeats",
            "baseline_metric_value",
            "reported_final_pr_auc",
        ],
        "corrected primary permutation importance",
    )
    if (
        not np.array_equal(
            pd.to_numeric(permutation["rank"], errors="raise").astype(int),
            np.arange(1, len(permutation) + 1),
        )
        or set(
            pd.to_numeric(
                permutation["n_repeats"], errors="raise"
            ).astype(int)
        )
        != {int(metadata["permutation_repeats"])}
        or (
            pd.to_numeric(
                permutation["std_pr_auc_decrease"], errors="raise"
            )
            < 0
        ).any()
        or not np.allclose(
            pd.to_numeric(
                permutation["baseline_metric_value"], errors="raise"
            ),
            pd.to_numeric(
                permutation["reported_final_pr_auc"], errors="raise"
            ),
            rtol=0.0,
            atol=1e-15,
        )
    ):
        raise ValueError(
            "Corrected primary permutation repeats/baseline values are invalid."
        )
    _reject_forbidden_feature_labels(
        permutation["raw_feature_name"],
        "corrected primary permutation importance",
    )

    ablation_required = {
        "run_id",
        "scenario_id",
        "evidence_role",
        "ablation_group",
        "model_family",
        "corrected_frozen_feature_count",
        "outer_fold_count",
        "outer_fold_ids",
        "method",
        "evaluation_scope",
        "score_scale",
        "raw_or_calibrated_scores",
        "pr_auc_definition",
        "mean_pr_auc",
        "std_pr_auc",
        "amount_recovery_metric",
        "mean_fraud_amount_recovered_at_1pct_yen",
        "std_fraud_amount_recovered_at_1pct_yen",
        "normalization_denominator_metric",
        "normalization_denominator_value_yen",
        "normalized_amount_recovery_vs_all_features",
        "selection_metric",
        "selection_metric_unit",
        "selection_mean",
        "selection_std",
        "metric_fallback_permitted",
    }
    _require_columns(
        ablation,
        ablation_required,
        "corrected primary ablation",
    )
    if (
        ablation.empty
        or ablation["ablation_group"].astype(str).duplicated().any()
        or "all_features" not in set(ablation["ablation_group"].astype(str))
        or set(ablation["method"].astype(str))
        != {"pre_final_temporal_development_feature_family_retraining"}
        or set(ablation["evaluation_scope"].astype(str))
        != {"pre_final_development_temporal_outer_folds"}
        or set(ablation["score_scale"].astype(str))
        != {"raw_model_probability"}
        or set(ablation["raw_or_calibrated_scores"].astype(str)) != {"raw"}
        or set(ablation["pr_auc_definition"].astype(str))
        != {PR_AUC_DEFINITION}
        or set(ablation["amount_recovery_metric"].astype(str))
        != {"exact_fraud_amount_recovered_at_1pct"}
        or set(ablation["normalization_denominator_metric"].astype(str))
        != {"all_features_mean_fraud_amount_recovered_at_1pct_yen"}
        or ablation["metric_fallback_permitted"].map(_strict_bool).any()
    ):
        raise ValueError(
            "Corrected primary ablation method/scope/metric contract is invalid."
        )
    _validate_primary_diagnostic_identity(ablation, run_ids)
    _validate_metric_identity(ablation, "corrected primary ablation")
    ablation_numeric = [
        "corrected_frozen_feature_count",
        "outer_fold_count",
        "mean_pr_auc",
        "std_pr_auc",
        "mean_fraud_amount_recovered_at_1pct_yen",
        "std_fraud_amount_recovered_at_1pct_yen",
        "normalization_denominator_value_yen",
        "normalized_amount_recovery_vs_all_features",
        "selection_mean",
        "selection_std",
    ]
    _require_finite_frame(
        ablation,
        ablation_numeric,
        "corrected primary ablation",
    )
    denominators = pd.to_numeric(
        ablation["normalization_denominator_value_yen"],
        errors="raise",
    )
    amounts = pd.to_numeric(
        ablation["mean_fraud_amount_recovered_at_1pct_yen"],
        errors="raise",
    )
    normalized = pd.to_numeric(
        ablation["normalized_amount_recovery_vs_all_features"],
        errors="raise",
    )
    baseline = ablation.loc[
        ablation["ablation_group"].astype(str).eq("all_features")
    ].iloc[0]
    if (
        len(set(denominators.astype(float))) != 1
        or (denominators <= 0).any()
        or not np.allclose(
            normalized,
            amounts / denominators,
            rtol=0.0,
            atol=1e-12,
        )
        or not _same_number(
            baseline["mean_fraud_amount_recovered_at_1pct_yen"],
            baseline["normalization_denominator_value_yen"],
        )
        or not _same_number(
            baseline["normalized_amount_recovery_vs_all_features"],
            1.0,
        )
    ):
        raise ValueError(
            "Corrected primary ablation normalization denominator is invalid."
        )


def _validate_primary_diagnostic_identity(
    frame: pd.DataFrame,
    run_ids: dict[str, Any],
) -> None:
    if (
        set(frame["run_id"].astype(str))
        != {str(run_ids["combined_run_id"])}
        or set(frame["scenario_id"].astype(str))
        != {PRIMARY_DIAGNOSTIC_SCENARIO_ID}
        or set(frame["evidence_role"].astype(str)) != {HISTORICAL_ROLE}
    ):
        raise ValueError("Corrected primary diagnostic run identity is invalid.")


def _reject_forbidden_feature_labels(
    values: pd.Series,
    context: str,
) -> None:
    normalized_terms = {_normalize_column(value) for value in FORBIDDEN_EXPLAINABILITY_TERMS}
    blocked: list[str] = []
    for raw_value in values.astype(str):
        normalized = _normalize_column(raw_value)
        if any(
            term
            and re.search(
                rf"(?:^|_){re.escape(term)}(?:_|$)",
                normalized,
            )
            for term in normalized_terms
        ):
            blocked.append(raw_value)
    if blocked:
        raise ValueError(f"{context} contains forbidden simulator labels: {blocked[:10]}.")


def _load_confirmatory(directory: Path) -> dict[str, Any]:
    manifest_path = directory / "confirmatory_evidence_manifest.json"
    manifest = _read_json(manifest_path)
    if (
        manifest.get("schema_version") != CONFIRMATORY_SCHEMA
        or manifest.get("validation_status") != "PASS"
        or manifest.get("scenario_id") != CONFIRMATORY_SCENARIO_ID
        or manifest.get("evidence_role") != CONFIRMATORY_ROLE
        or manifest.get("pooling_policy") != CONFIRMATORY_POOLING
        or manifest.get("public_final_scope") != PUBLIC_FINAL_SCOPE
        or manifest.get("pr_auc_definition") != PR_AUC_DEFINITION
        or manifest.get("raw_row_level_data_included") is not False
        or manifest.get("confidential_or_real_claim_data_included") is not False
    ):
        raise ValueError("Confirmatory evidence manifest identity/status is invalid.")
    exported = manifest.get("exported_files")
    if not isinstance(exported, dict) or set(exported) != set(CONFIRMATORY_FILES):
        raise ValueError("Confirmatory exported-file inventory is incomplete.")
    for name in CONFIRMATORY_FILES:
        record = exported[name]
        if not isinstance(record, dict):
            raise ValueError(f"Confirmatory hash record is invalid: {name}.")
        path = directory / name
        _require_file_hash(path, record.get("sha256"), f"confirmatory file {name}")
        if record.get("size_bytes") != path.stat().st_size:
            raise ValueError(f"Confirmatory file size is stale: {name}.")
    source_hashes = manifest.get("source_artifact_sha256")
    if not isinstance(
        source_hashes, dict
    ) or not REQUIRED_CONFIRMATORY_SOURCE_HASHES.issubset(source_hashes):
        raise ValueError("Confirmatory source-artifact hash ledger is incomplete.")
    for name in REQUIRED_CONFIRMATORY_SOURCE_HASHES:
        if not _is_sha256(source_hashes[name]):
            raise ValueError(f"Invalid confirmatory source hash: {name}.")

    result = pd.read_csv(directory / "confirmatory_result.csv")
    comparison = pd.read_csv(
        directory / "confirmatory_development_model_comparison.csv"
    )
    top_k = pd.read_csv(directory / "confirmatory_top_k_curve.csv")
    threshold = pd.read_csv(directory / "confirmatory_threshold_metrics.csv")
    calibration = pd.read_csv(directory / "confirmatory_calibration_curve.csv")
    fold_metrics = pd.read_csv(
        directory / "confirmatory_development_fold_metrics.csv"
    )
    ablation = pd.read_csv(
        directory / "confirmatory_development_ablation_summary.csv"
    )
    selected_hyperparameters = _read_json(
        directory / "confirmatory_selected_hyperparameters.json"
    )
    _validate_confirmatory_result(result, manifest)
    result_row = result.iloc[0]
    _validate_confirmatory_comparison(comparison, result_row)
    _validate_confirmatory_final_curves(
        top_k,
        threshold,
        calibration,
        result_row,
    )
    _validate_confirmatory_development_supplement(
        fold_metrics,
        ablation,
        selected_hyperparameters,
        result_row,
        manifest,
    )
    return {
        "manifest": manifest,
        "result": result,
        "comparison": comparison,
        "top_k": top_k,
        "threshold": threshold,
        "calibration": calibration,
        "fold_metrics": fold_metrics,
        "ablation": ablation,
        "selected_hyperparameters": selected_hyperparameters,
    }


def _validate_confirmatory_result(
    frame: pd.DataFrame,
    manifest: dict[str, Any],
) -> None:
    required = {
        "scenario_id",
        "scenario_seed",
        "generation_run_id",
        "model_experiment_id",
        "combined_run_id",
        "evidence_role",
        "pooling_policy",
        "evaluation_scope",
        "selected_model",
        "selection_metric",
        "selection_metric_unit",
        "selection_value_development_nested_cv",
        "code_commit",
        "execution_fingerprint_sha256",
        "protocol_sha256",
        "freeze_sha256",
        "final_test_rows",
        "access_limit",
        "access_count",
        "pr_auc_definition",
        "pr_auc",
        "pr_auc_ci_low",
        "pr_auc_ci_high",
        "roc_auc",
        "brier_score",
        "ece",
        "top_1pct_reviewed_claims",
        "top_1pct_precision",
        "top_1pct_recall",
        "top_1pct_false_positives",
        "top_1pct_fraud_amount_recovered_yen",
    }
    _require_columns(frame, required, "confirmatory result")
    if len(frame) != 1:
        raise ValueError("Confirmatory result must contain exactly one row.")
    row = frame.iloc[0]
    manifest_run_ids = manifest.get("run_ids")
    if (
        str(row["scenario_id"]) != CONFIRMATORY_SCENARIO_ID
        or int(row["scenario_seed"]) != CONFIRMATORY_SEED
        or str(row["evidence_role"]) != CONFIRMATORY_ROLE
        or str(row["pooling_policy"]) != CONFIRMATORY_POOLING
        or str(row["evaluation_scope"]) != PUBLIC_FINAL_SCOPE
        or str(row["pr_auc_definition"]) != PR_AUC_DEFINITION
        or int(row["access_limit"]) != 1
        or int(row["access_count"]) != 1
        or not str(row["generation_run_id"])
        or not str(row["model_experiment_id"])
        or str(row["combined_run_id"])
        != (
            f"{row['generation_run_id']}:"
            f"{row['model_experiment_id']}"
        )
        or not isinstance(manifest_run_ids, dict)
        or manifest_run_ids
        != {
            "generation_run_id": str(row["generation_run_id"]),
            "model_experiment_id": str(row["model_experiment_id"]),
            "combined_run_id": str(row["combined_run_id"]),
        }
    ):
        raise ValueError("Confirmatory result identity, seed, or access is invalid.")
    _validate_metric_identity(frame, "confirmatory result")
    identity_pairs = {
        "code_commit": "code_commit",
        "execution_fingerprint_sha256": "execution_fingerprint_sha256",
        "protocol_sha256": "protocol_sha256",
        "freeze_sha256": "freeze_sha256",
    }
    for result_key, manifest_key in identity_pairs.items():
        if str(row[result_key]) != str(manifest.get(manifest_key, "")):
            raise ValueError(f"Confirmatory manifest does not bind {result_key}.")
    if not _HEX40.fullmatch(str(row["code_commit"])):
        raise ValueError("Confirmatory code commit is not a 40-character hash.")
    for key in [
        "execution_fingerprint_sha256",
        "protocol_sha256",
        "freeze_sha256",
    ]:
        if not _is_sha256(row[key]):
            raise ValueError(f"Confirmatory identity hash is invalid: {key}.")
    numeric = [
        "selection_value_development_nested_cv",
        "pr_auc",
        "pr_auc_ci_low",
        "pr_auc_ci_high",
        "roc_auc",
        "brier_score",
        "ece",
        "top_1pct_precision",
        "top_1pct_recall",
        "top_1pct_fraud_amount_recovered_yen",
    ]
    _require_finite_frame(frame, numeric, "confirmatory result")
    if not (
        0.0
        <= float(row["pr_auc_ci_low"])
        <= float(row["pr_auc"])
        <= float(row["pr_auc_ci_high"])
        <= 1.0
    ):
        raise ValueError("Confirmatory PR-AUC confidence interval is invalid.")


def _validate_confirmatory_comparison(
    comparison: pd.DataFrame,
    result: pd.Series,
) -> None:
    required = {
        "model",
        "selection_metric",
        "selection_metric_unit",
        "selection_mean",
        "selection_std",
        "outer_folds",
        "mean_pr_auc",
        "std_pr_auc",
        "selection_objective_requested",
        "evaluation_scope",
        SELECTION_METRIC,
    }
    _require_columns(comparison, required, "confirmatory model comparison")
    if comparison.empty or comparison["model"].astype(str).duplicated().any():
        raise ValueError("Confirmatory model comparison is empty or duplicated.")
    _validate_metric_identity(comparison, "confirmatory model comparison")
    if (
        set(comparison["selection_objective_requested"].astype(str))
        != {SELECTION_METRIC}
        or set(comparison["evaluation_scope"].astype(str)) != {DEVELOPMENT_SCOPE}
        or set(pd.to_numeric(comparison["outer_folds"], errors="raise")) != {5}
    ):
        raise ValueError("Confirmatory development comparison protocol is invalid.")
    selection = pd.to_numeric(comparison["selection_mean"], errors="raise")
    canonical = pd.to_numeric(comparison[SELECTION_METRIC], errors="raise")
    if not np.allclose(selection, canonical, rtol=0.0, atol=1e-12):
        raise ValueError("Confirmatory selection values do not reconcile.")
    selected = comparison.loc[
        comparison["model"].astype(str).eq(str(result["selected_model"]))
    ]
    if len(selected) != 1 or not _same_number(
        selected.iloc[0]["selection_mean"],
        result["selection_value_development_nested_cv"],
    ):
        raise ValueError("Confirmatory selected model/value does not reconcile.")
    _require_finite_frame(
        comparison,
        ["selection_mean", "selection_std", "mean_pr_auc", "std_pr_auc"],
        "confirmatory model comparison",
    )


def _validate_confirmatory_final_curves(
    top_k: pd.DataFrame,
    threshold: pd.DataFrame,
    calibration: pd.DataFrame,
    result: pd.Series,
) -> None:
    _require_columns(
        top_k,
        {
            "model",
            "k",
            "reviewed_claims",
            "precision_at_k",
            "recall_at_k",
            "fraud_amount_recovered_at_k",
            "false_positives_at_k",
            "evaluation_scope",
        },
        "confirmatory top-k curve",
    )
    _require_columns(
        threshold,
        {
            "threshold_strategy",
            "threshold",
            "selected_for_operation",
            "precision",
            "recall",
            "false_positives",
            "fraud_amount_recovered_yen",
            "evaluation_scope",
        },
        "confirmatory threshold metrics",
    )
    _require_columns(
        calibration,
        {
            "bin",
            "mean_predicted_probability",
            "observed_fraction",
            "count",
            "evaluation_scope",
        },
        "confirmatory calibration curve",
    )
    for name, frame in [
        ("top-k", top_k),
        ("threshold", threshold),
        ("calibration", calibration),
    ]:
        if frame.empty or set(frame["evaluation_scope"].astype(str)) != {
            PUBLIC_FINAL_SCOPE
        }:
            raise ValueError(f"Confirmatory {name} scope is invalid.")
    k = pd.to_numeric(top_k["k"], errors="coerce")
    exact = top_k.loc[np.isclose(k, 0.01, rtol=0.0, atol=1e-12)]
    if len(exact) != 1:
        raise ValueError("Confirmatory top-k curve lacks exactly one k=0.01 row.")
    one = exact.iloc[0]
    reconciliations = {
        "reviewed_claims": "top_1pct_reviewed_claims",
        "precision_at_k": "top_1pct_precision",
        "recall_at_k": "top_1pct_recall",
        "false_positives_at_k": "top_1pct_false_positives",
        "fraud_amount_recovered_at_k": "top_1pct_fraud_amount_recovered_yen",
    }
    for source, destination in reconciliations.items():
        if not _same_number(one[source], result[destination]):
            raise ValueError(f"Confirmatory top-1% result mismatch: {source}.")
    selected = threshold.loc[threshold["selected_for_operation"].map(_strict_bool)]
    if len(selected) != 1:
        raise ValueError("Confirmatory threshold table lacks one selected row.")
    counts = pd.to_numeric(calibration["count"], errors="raise")
    if (
        counts.isna().any()
        or not np.isfinite(counts).all()
        or (counts < 0).any()
        or not np.equal(counts, np.floor(counts)).all()
    ):
        raise ValueError("Confirmatory calibration counts are invalid.")
    populated = counts.gt(0)
    probabilities = pd.to_numeric(
        calibration.loc[populated, "mean_predicted_probability"], errors="raise"
    )
    observed = pd.to_numeric(
        calibration.loc[populated, "observed_fraction"], errors="raise"
    )
    if (
        probabilities.isna().any()
        or observed.isna().any()
        or not np.isfinite(probabilities).all()
        or not np.isfinite(observed).all()
        or not probabilities.between(0.0, 1.0).all()
        or not observed.between(0.0, 1.0).all()
        or not _same_number(counts.sum(), result["final_test_rows"])
    ):
        raise ValueError("Confirmatory calibration curve does not reconcile.")


def _validate_confirmatory_development_supplement(
    fold_metrics: pd.DataFrame,
    ablation: pd.DataFrame,
    hyperparameters: dict[str, Any],
    result: pd.Series,
    manifest: dict[str, Any],
) -> None:
    run_id = str(result["combined_run_id"])
    fold_required = {
        "run_id",
        "scenario_id",
        "evidence_role",
        "outer_fold",
        "model",
        "selection_metric",
        "selection_metric_unit",
        "selection_value",
        "pr_auc",
        "fraud_amount_recovered_at_1pct",
        "evaluation_scope",
        "pr_auc_definition",
        "score_scale",
        "raw_or_calibrated_scores",
    }
    _require_columns(
        fold_metrics,
        fold_required,
        "confirmatory development fold metrics",
    )
    if (
        fold_metrics.empty
        or fold_metrics.duplicated(["outer_fold", "model"]).any()
        or set(
            pd.to_numeric(
                fold_metrics["outer_fold"], errors="raise"
            ).astype(int)
        )
        != {1, 2, 3, 4, 5}
        or set(fold_metrics["run_id"].astype(str)) != {run_id}
        or set(fold_metrics["scenario_id"].astype(str))
        != {CONFIRMATORY_SCENARIO_ID}
        or set(fold_metrics["evidence_role"].astype(str))
        != {CONFIRMATORY_ROLE}
        or set(fold_metrics["evaluation_scope"].astype(str))
        != {
            "confirmatory_pre_final_development_nested_temporal_outer_fold"
        }
        or set(fold_metrics["pr_auc_definition"].astype(str))
        != {PR_AUC_DEFINITION}
        or set(fold_metrics["score_scale"].astype(str))
        != {"raw_model_probability"}
        or set(fold_metrics["raw_or_calibrated_scores"].astype(str))
        != {"raw"}
    ):
        raise ValueError(
            "Confirmatory development fold identity/scope contract is invalid."
        )
    _validate_metric_identity(
        fold_metrics, "confirmatory development fold metrics"
    )
    _require_finite_frame(
        fold_metrics,
        [
            "selection_value",
            "pr_auc",
            "fraud_amount_recovered_at_1pct",
        ],
        "confirmatory development fold metrics",
    )

    ablation_required = {
        "run_id",
        "scenario_id",
        "evidence_role",
        "ablation_group",
        "method",
        "evaluation_scope",
        "score_scale",
        "raw_or_calibrated_scores",
        "pr_auc_definition",
        "mean_pr_auc",
        "std_pr_auc",
        "amount_recovery_metric",
        "mean_fraud_amount_recovered_at_1pct_yen",
        "std_fraud_amount_recovered_at_1pct_yen",
        "normalization_denominator_metric",
        "normalization_denominator_value_yen",
        "normalized_amount_recovery_vs_all_features",
        "selection_metric",
        "selection_metric_unit",
        "selection_mean",
        "selection_std",
        "metric_fallback_permitted",
    }
    _require_columns(
        ablation,
        ablation_required,
        "confirmatory development ablation",
    )
    if (
        ablation.empty
        or ablation["ablation_group"].astype(str).duplicated().any()
        or "all_features" not in set(ablation["ablation_group"].astype(str))
        or set(ablation["run_id"].astype(str)) != {run_id}
        or set(ablation["scenario_id"].astype(str))
        != {CONFIRMATORY_SCENARIO_ID}
        or set(ablation["evidence_role"].astype(str))
        != {CONFIRMATORY_ROLE}
        or set(ablation["method"].astype(str))
        != {"pre_final_temporal_development_feature_family_retraining"}
        or set(ablation["evaluation_scope"].astype(str))
        != {"confirmatory_pre_final_development_temporal_outer_folds"}
        or set(ablation["score_scale"].astype(str))
        != {"raw_model_probability"}
        or set(ablation["raw_or_calibrated_scores"].astype(str)) != {"raw"}
        or set(ablation["pr_auc_definition"].astype(str))
        != {PR_AUC_DEFINITION}
        or set(ablation["amount_recovery_metric"].astype(str))
        != {"exact_fraud_amount_recovered_at_1pct"}
        or ablation["metric_fallback_permitted"].map(_strict_bool).any()
    ):
        raise ValueError(
            "Confirmatory development ablation contract is invalid."
        )
    _validate_metric_identity(
        ablation, "confirmatory development ablation"
    )
    _require_finite_frame(
        ablation,
        [
            "mean_pr_auc",
            "std_pr_auc",
            "mean_fraud_amount_recovered_at_1pct_yen",
            "std_fraud_amount_recovered_at_1pct_yen",
            "normalization_denominator_value_yen",
            "normalized_amount_recovery_vs_all_features",
            "selection_mean",
            "selection_std",
        ],
        "confirmatory development ablation",
    )
    denominator = pd.to_numeric(
        ablation["normalization_denominator_value_yen"],
        errors="raise",
    )
    amounts = pd.to_numeric(
        ablation["mean_fraud_amount_recovered_at_1pct_yen"],
        errors="raise",
    )
    normalized = pd.to_numeric(
        ablation["normalized_amount_recovery_vs_all_features"],
        errors="raise",
    )
    baseline = ablation.loc[
        ablation["ablation_group"].astype(str).eq("all_features")
    ].iloc[0]
    if (
        len(set(denominator.astype(float))) != 1
        or (denominator <= 0).any()
        or not np.allclose(
            normalized,
            amounts / denominator,
            rtol=0.0,
            atol=1e-12,
        )
        or not _same_number(
            baseline["mean_fraud_amount_recovered_at_1pct_yen"],
            baseline["normalization_denominator_value_yen"],
        )
    ):
        raise ValueError(
            "Confirmatory ablation normalization denominator is invalid."
        )

    manifest_run_ids = manifest.get("run_ids")
    if (
        hyperparameters.get("schema_version")
        != "confirmatory-selected-hyperparameters-v1"
        or hyperparameters.get("scenario_id") != CONFIRMATORY_SCENARIO_ID
        or int(hyperparameters.get("scenario_seed", -1)) != CONFIRMATORY_SEED
        or hyperparameters.get("run_id") != run_id
        or hyperparameters.get("generation_run_id")
        != result["generation_run_id"]
        or hyperparameters.get("model_experiment_id")
        != result["model_experiment_id"]
        or hyperparameters.get("selected_model") != result["selected_model"]
        or not isinstance(
            hyperparameters.get("selected_hyperparameters"), dict
        )
        or hyperparameters.get("selection_metric") != SELECTION_METRIC
        or hyperparameters.get("selection_metric_unit")
        != SELECTION_METRIC_UNIT
        or hyperparameters.get("selection_scope")
        != "development_only_final_inner_temporal_cv"
        or hyperparameters.get("metric_fallback_permitted") is not False
        or hyperparameters.get("final_interval_used_for_selection") is not False
        or not isinstance(manifest_run_ids, dict)
        or manifest_run_ids.get("combined_run_id") != run_id
    ):
        raise ValueError(
            "Confirmatory selected-hyperparameter projection is invalid."
        )


def _build_reporting_frames(
    historical: dict[str, Any],
    confirmatory: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    values = historical["values"]
    historical_table = values[
        [
            "scenario_id",
            "seed",
            *HISTORICAL_TABLE_METRICS,
            "selection_metric",
            "selection_metric_unit",
            "evidence_role",
        ]
    ].copy()
    historical_table.insert(
        historical_table.columns.get_loc("pr_auc") + 1,
        "pr_auc_definition",
        PR_AUC_DEFINITION,
    )
    historical_table.insert(
        0,
        "aggregate_run_id",
        str(historical["manifest"]["aggregate_run_id"]),
    )
    comparison_summary = _comparison_summary(
        historical["comparison"],
        historical["manifest"]["comparison_metric_units"],
    )
    mechanism_summary = historical["mechanism_summary"].copy()
    mechanism_summary["metric_definition"] = mechanism_summary["metric"].map(
        lambda value: PR_AUC_DEFINITION if value == "pr_auc" else value
    )
    mechanism_summary["evidence_role"] = HISTORICAL_ROLE

    result_columns = [
        "scenario_id",
        "scenario_seed",
        "generation_run_id",
        "model_experiment_id",
        "combined_run_id",
        "selected_model",
        "selection_metric",
        "selection_metric_unit",
        "selection_value_development_nested_cv",
        "pr_auc",
        "pr_auc_ci_low",
        "pr_auc_ci_high",
        "roc_auc",
        "brier_score",
        "ece",
        "top_1pct_reviewed_claims",
        "top_1pct_precision",
        "top_1pct_recall",
        "top_1pct_false_positives",
        "top_1pct_fraud_amount_recovered_yen",
        "evaluation_scope",
        "evidence_role",
        "pooling_policy",
    ]
    result = confirmatory["result"][result_columns].copy()
    result.insert(
        result.columns.get_loc("pr_auc") + 1,
        "pr_auc_definition",
        PR_AUC_DEFINITION,
    )
    development = confirmatory["comparison"][
        [
            "model",
            "selection_metric",
            "selection_metric_unit",
            "selection_mean",
            "selection_std",
            "outer_folds",
            "mean_pr_auc",
            "std_pr_auc",
            "evaluation_scope",
        ]
    ].copy()
    development["pr_auc_definition"] = PR_AUC_DEFINITION
    development["selected_model"] = (
        development["model"]
        .astype(str)
        .eq(str(confirmatory["result"].iloc[0]["selected_model"]))
    )
    development.insert(
        0,
        "run_id",
        str(confirmatory["result"].iloc[0]["combined_run_id"]),
    )
    development.insert(1, "scenario_id", CONFIRMATORY_SCENARIO_ID)
    development.insert(2, "evidence_role", CONFIRMATORY_ROLE)
    calibration = confirmatory["calibration"].copy()
    calibration.insert(
        0,
        "run_id",
        str(confirmatory["result"].iloc[0]["combined_run_id"]),
    )
    calibration.insert(1, "scenario_id", CONFIRMATORY_SCENARIO_ID)
    calibration.insert(2, "evidence_role", CONFIRMATORY_ROLE)
    operational = confirmatory["threshold"].copy()
    operational.insert(
        0,
        "run_id",
        str(confirmatory["result"].iloc[0]["combined_run_id"]),
    )
    operational.insert(1, "scenario_id", CONFIRMATORY_SCENARIO_ID)
    operational.insert(2, "evidence_role", CONFIRMATORY_ROLE)
    return {
        "historical": historical_table,
        "comparison": comparison_summary,
        "mechanism": mechanism_summary,
        "confirmatory": result,
        "development": development,
        "calibration": calibration,
        "operational": operational,
        "attribution": historical["attribution"].copy(),
        "permutation": historical["permutation"].copy(),
        "ablation": historical["ablation"].copy(),
    }


def _comparison_summary(
    comparison: pd.DataFrame,
    metric_units: dict[str, str],
) -> pd.DataFrame:
    if metric_units != HISTORICAL_COMPARISON_METRIC_UNITS:
        raise ValueError("Historical comparison metric units are not exact.")
    rows: list[dict[str, Any]] = []
    for key in (*ALL_COMPARISON_KEYS, *COMPARABLE_KEYS):
        old = pd.to_numeric(comparison[f"old_{key}"], errors="raise")
        corrected = pd.to_numeric(comparison[f"corrected_{key}"], errors="raise")
        comparable = key not in PR_DERIVED_KEYS
        delta = (
            pd.to_numeric(comparison[f"delta_{key}"], errors="raise")
            if comparable
            else None
        )
        rows.append(
            {
                "metric": key,
                "unit": metric_units[key],
                "scenario_count": len(comparison),
                "old_mean": float(old.mean()),
                "corrected_mean": float(corrected.mean()),
                "mean_delta_corrected_minus_old": (
                    float(delta.mean()) if delta is not None else np.nan
                ),
                "comparability_status": (
                    OVERALL_PR_COMPARABILITY
                    if key == "pr_auc"
                    else (
                        "COMPARABLE_SAME_DEFINITION"
                        if comparable
                        else PR_NONCOMPARABILITY
                    )
                ),
                "old_metric_definition": (
                    PR_AUC_DEFINITION
                    if key == "pr_auc"
                    else (LEGACY_PR_AUC_DEFINITION if not comparable else key)
                ),
                "corrected_metric_definition": (
                    PR_AUC_DEFINITION if key in ALL_COMPARISON_KEYS else key
                ),
                "old_legacy_reported_mean": (
                    float(
                        pd.to_numeric(
                            comparison["old_reported_pr_auc"],
                            errors="raise",
                        ).mean()
                    )
                    if key == "pr_auc"
                    else np.nan
                ),
                "old_legacy_reported_definition": (
                    LEGACY_PR_AUC_DEFINITION if key == "pr_auc" else ""
                ),
                "old_legacy_reported_value_role": (
                    "context_only_not_used_in_comparable_delta"
                    if key == "pr_auc"
                    else ""
                ),
                "attribution_policy": (
                    "direct_common_definition_delta_descriptive_correction_audit"
                    if key == "pr_auc"
                    else (
                        "descriptive_correction_audit_only"
                        if comparable
                        else "withheld_not_attributed_to_leakage_correction"
                    )
                ),
            }
        )
    return pd.DataFrame(rows)


def _write_outputs(
    root: Path,
    frames: dict[str, pd.DataFrame],
    disclosures: dict[str, Any],
) -> None:
    csv_outputs = {
        "tables/source_data/Table_v13_corrected_historical_results_source.csv": (
            frames["historical"]
        ),
        "tables/source_data/Table_v13_leakage_correction_summary_source.csv": (
            frames["comparison"]
        ),
        "tables/source_data/Table_v13_corrected_mechanism_summary_source.csv": (
            frames["mechanism"]
        ),
        "tables/source_data/Table_v13_confirmatory_result_source.csv": (
            frames["confirmatory"]
        ),
        "figures/source_data/Fig_v13_corrected_historical_results_source.csv": (
            frames["historical"]
        ),
        "figures/source_data/Fig_v13_confirmatory_development_source.csv": (
            frames["development"]
        ),
        "figures/source_data/Fig_v13_confirmatory_calibration_source.csv": (
            frames["calibration"]
        ),
        "figures/source_data/Fig4_feature_importance_source.csv": (
            frames["attribution"]
        ),
        "figures/source_data/Fig5_permutation_importance_source.csv": (
            frames["permutation"]
        ),
        "figures/source_data/Fig8_ablation_source.csv": frames["ablation"],
        "tables/source_data/Table8_temporal_ablation_source.csv": (
            frames["ablation"]
        ),
        "tables/source_data/Table5_operational_thresholds_source.csv": (
            frames["operational"]
        ),
    }
    for relative, frame in csv_outputs.items():
        _write_csv(root / relative, frame)

    tex_outputs = {
        "tables/Table_v13_corrected_historical_results.tex": _historical_tex(
            frames["historical"]
        ),
        "tables/Table_v13_leakage_correction_summary.tex": _comparison_tex(
            frames["comparison"]
        ),
        "tables/Table_v13_corrected_mechanism_summary.tex": _mechanism_tex(
            frames["mechanism"]
        ),
        "tables/Table_v13_confirmatory_result.tex": _confirmatory_tex(
            frames["confirmatory"]
        ),
        "tables/Table8_temporal_ablation.tex": _ablation_tex(
            frames["ablation"]
        ),
        "tables/Table5_operational_thresholds.tex": _operational_tex(
            frames["operational"]
        ),
        "reporting_disclosures.tex": _disclosure_tex(),
    }
    for relative, content in tex_outputs.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    _write_json(root / "v13_reporting_disclosures.json", disclosures)

    _plot_historical(
        frames["historical"],
        root / "figures/Fig_v13_corrected_historical_results.png",
        root / "figures/Fig_v13_corrected_historical_results.pdf",
    )
    _plot_development(
        frames["development"],
        root / "figures/Fig_v13_confirmatory_development.png",
        root / "figures/Fig_v13_confirmatory_development.pdf",
    )
    _plot_calibration(
        frames["calibration"],
        root / "figures/Fig_v13_confirmatory_calibration.png",
        root / "figures/Fig_v13_confirmatory_calibration.pdf",
    )
    _plot_model_attribution(
        frames["attribution"],
        root / "figures/Fig4_feature_importance.png",
        root / "figures/Fig4_feature_importance.pdf",
    )
    _plot_permutation_importance(
        frames["permutation"],
        root / "figures/Fig5_permutation_importance.png",
        root / "figures/Fig5_permutation_importance.pdf",
    )
    _plot_ablation(
        frames["ablation"],
        root / "figures/Fig8_ablation.png",
        root / "figures/Fig8_ablation.pdf",
    )


def _write_figure_caption_metadata(
    root: Path,
    historical: dict[str, Any],
    confirmatory: dict[str, Any],
) -> list[dict[str, Any]]:
    """Bind every figure to its source, run identity, caption, and entry point."""

    historical_manifest = historical["manifest"]
    diagnostic = historical["diagnostic_metadata"]
    confirmatory_manifest = confirmatory["manifest"]
    confirmatory_result = confirmatory["result"].iloc[0]
    confirmatory_run_ids = {
        "scenario_id": str(confirmatory_result["scenario_id"]),
        "generation_run_id": str(confirmatory_result["generation_run_id"]),
        "model_experiment_id": str(
            confirmatory_result["model_experiment_id"]
        ),
        "combined_run_id": str(confirmatory_result["combined_run_id"]),
    }
    aggregate_run_ids = {
        "aggregate_run_id": str(historical_manifest["aggregate_run_id"])
    }
    diagnostic_run_ids = {
        key: str(value)
        for key, value in diagnostic["run_ids"].items()
    }
    historical_sources = {
        "aggregate/ten_scenario_corrected_values.csv": str(
            historical_manifest["artifact_sha256"][
                "ten_scenario_corrected_values.csv"
            ]
        ),
        **{
            f"scenario/{scenario_id}/scenario_completion.json": str(digest)
            for scenario_id, digest in historical_manifest[
                "source_scenario_completion_sha256"
            ].items()
        },
    }
    confirmatory_sources = confirmatory_manifest["source_artifact_sha256"]
    diagnostic_sources = diagnostic["source_artifact_sha256"]
    specs = [
        {
            "figure_id": "Fig_v13_corrected_historical_results",
            "stem": "Fig_v13_corrected_historical_results",
            "source_stem": "Fig_v13_corrected_historical_results",
            "title": "Corrected historical diagnostic results",
            "caption": (
                "Corrected ten-scenario diagnostic results. PR-AUC is "
                "non-interpolated average precision; amount recovery is exact "
                "at the 1% review budget. These scenarios had prior final-period "
                "campaign access and are not independent confirmation."
            ),
            "plot_function": "_plot_historical",
            "scenario_ids": list(SCENARIO_IDS),
            "run_ids": aggregate_run_ids,
            "source_artifact_sha256": historical_sources,
        },
        {
            "figure_id": "Fig_v13_confirmatory_development",
            "stem": "Fig_v13_confirmatory_development",
            "source_stem": "Fig_v13_confirmatory_development",
            "title": "Seed-202611 development model comparison",
            "caption": (
                "Nested temporal development comparison for the precommitted "
                "seed-202611 confirmation. Selection used exact top-1% recovered "
                "synthetic yen; no fallback metric was permitted."
            ),
            "plot_function": "_plot_development",
            "scenario_ids": [CONFIRMATORY_SCENARIO_ID],
            "run_ids": confirmatory_run_ids,
            "source_artifact_sha256": {
                key: confirmatory_sources[key]
                for key in [
                    "model_comparison.csv",
                    "inner_cv_trials.csv",
                    "final_model_inner_cv_trials.csv",
                    "frozen_policy.json",
                ]
            },
        },
        {
            "figure_id": "Fig_v13_confirmatory_calibration",
            "stem": "Fig_v13_confirmatory_calibration",
            "source_stem": "Fig_v13_confirmatory_calibration",
            "title": "Seed-202611 final-interval calibration",
            "caption": (
                "Calibration of frozen calibrated probabilities on the single-"
                "access confirmatory final interval. The curve is aggregate-only."
            ),
            "plot_function": "_plot_calibration",
            "scenario_ids": [CONFIRMATORY_SCENARIO_ID],
            "run_ids": confirmatory_run_ids,
            "source_artifact_sha256": {
                key: confirmatory_sources[key]
                for key in [
                    "calibration_curve.csv",
                    "metrics_summary.csv",
                    "final_test_partition_evidence.json",
                    "final_test_access.json",
                ]
            },
        },
        {
            "figure_id": "Fig4_feature_importance",
            "stem": "Fig4_feature_importance",
            "source_stem": "Fig4_feature_importance",
            "title": "Corrected fitted-model feature attribution",
            "caption": (
                "Top corrected fitted-model attributions for the primary "
                "historical diagnostic. Names exactly match fitted preprocessing "
                "output. Values are model-native importance or absolute fitted "
                "coefficients as declared; they are not SHAP values or causal effects."
            ),
            "plot_function": "_plot_model_attribution",
            "scenario_ids": [PRIMARY_DIAGNOSTIC_SCENARIO_ID],
            "run_ids": diagnostic_run_ids,
            "source_artifact_sha256": {
                key: diagnostic_sources[key]
                for key in [
                    "model/model_feature_importance.csv",
                    "model/fitted_transformed_feature_audit.csv",
                    "model/fitted_transformed_feature_contract.json",
                    "model/experiment_manifest.json",
                    "checkpoints/model.json",
                ]
            },
        },
        {
            "figure_id": "Fig5_permutation_importance",
            "stem": "Fig5_permutation_importance",
            "source_stem": "Fig5_permutation_importance",
            "title": "Corrected repeated permutation importance",
            "caption": (
                "Repeated permutation importance for the corrected primary "
                "historical diagnostic. Mean and sample SD are changes in "
                "non-interpolated average precision across "
                f"{int(diagnostic['permutation_repeats'])} repeats using "
                "frozen calibrated probabilities on the final temporal interval. "
                "The baseline exactly reconciles with the reported final PR-AUC."
            ),
            "plot_function": "_plot_permutation_importance",
            "scenario_ids": [PRIMARY_DIAGNOSTIC_SCENARIO_ID],
            "run_ids": diagnostic_run_ids,
            "source_artifact_sha256": {
                key: diagnostic_sources[key]
                for key in [
                    "model/permutation_importance.csv",
                    "model/metrics_summary.csv",
                    "model/frozen_policy.json",
                    "model/experiment_manifest.json",
                    "checkpoints/model.json",
                ]
            },
        },
        {
            "figure_id": "Fig8_ablation",
            "stem": "Fig8_ablation",
            "source_stem": "Fig8_ablation",
            "title": "Corrected temporal feature-family ablation",
            "caption": (
                "Corrected pre-final temporal development-fold ablation. "
                "Non-interpolated average precision and exact top-1% amount "
                "recovery are shown separately. Amount recovery is normalized "
                "by the all-features mean over the same declared folds; the "
                "source CSV states the denominator in synthetic yen."
            ),
            "plot_function": "_plot_ablation",
            "scenario_ids": [PRIMARY_DIAGNOSTIC_SCENARIO_ID],
            "run_ids": diagnostic_run_ids,
            "source_artifact_sha256": {
                key: diagnostic_sources[key]
                for key in [
                    "model/ablation_metrics.csv",
                    "model/ablation_delta_vs_baseline.csv",
                    "model/frozen_feature_list.json",
                    "model/frozen_policy.json",
                    "model/resolved_ml_config.json",
                    "checkpoints/model.json",
                ]
            },
        },
    ]
    argv_template = [
        "python",
        "scripts/generate_v13_manuscript_assets.py",
        "--historical-aggregate-dir",
        "<aggregate_corrected_historical>",
        "--confirmatory-evidence-dir",
        "<confirmatory_public_evidence>",
        "--project-root",
        "<project_root>",
        "--primary-diagnostic-scenario-dir",
        "<primary_diagnostic_scenario>",
        "--confirmatory-scenario-dir",
        "<confirmatory_scenario>",
        "--output-dir",
        "<v13_manuscript_asset_directory>",
        "--overwrite",
    ]
    records: list[dict[str, Any]] = []
    for spec in specs:
        source_relative = (
            f"figures/source_data/{spec['source_stem']}_source.csv"
        )
        png_relative = f"figures/{spec['stem']}.png"
        pdf_relative = f"figures/{spec['stem']}.pdf"
        caption_relative = (
            f"figures/captions/{spec['stem']}_caption.json"
        )
        source_path = root / source_relative
        frame = pd.read_csv(source_path)
        payload = {
            "schema_version": "v13-figure-caption-v1",
            "figure_id": spec["figure_id"],
            "title": spec["title"],
            "caption": spec["caption"],
            "source_csv_path": source_relative,
            "source_csv_sha256": _sha256(source_path),
            "source_columns": [str(value) for value in frame.columns],
            "source_row_count": len(frame),
            "png_path": png_relative,
            "pdf_path": pdf_relative,
            "scenario_ids": spec["scenario_ids"],
            "run_ids": spec["run_ids"],
            "source_artifact_sha256": spec["source_artifact_sha256"],
            "generation_script": "scripts/generate_v13_manuscript_assets.py",
            "plot_function": spec["plot_function"],
            "generation_argv": argv_template,
            "generation_argv_template": argv_template,
        }
        _write_json(root / caption_relative, payload)
        records.append(
            {
                **payload,
                "caption_metadata_path": caption_relative,
            }
        )
    return records


def _build_table_provenance_records(
    root: Path,
    historical: dict[str, Any],
    confirmatory: dict[str, Any],
) -> list[dict[str, Any]]:
    """Bind every v13 table to its deterministic renderer and source evidence."""

    historical_manifest = historical["manifest"]
    diagnostic = historical["diagnostic_metadata"]
    confirmatory_manifest = confirmatory["manifest"]
    confirmatory_result = confirmatory["result"].iloc[0]
    aggregate_run_ids = {
        "aggregate_run_id": str(historical_manifest["aggregate_run_id"])
    }
    diagnostic_run_ids = {
        key: str(value)
        for key, value in diagnostic["run_ids"].items()
    }
    confirmatory_run_ids = {
        "scenario_id": str(confirmatory_result["scenario_id"]),
        "generation_run_id": str(confirmatory_result["generation_run_id"]),
        "model_experiment_id": str(
            confirmatory_result["model_experiment_id"]
        ),
        "combined_run_id": str(confirmatory_result["combined_run_id"]),
    }
    historical_hashes = historical_manifest["artifact_sha256"]
    diagnostic_hashes = diagnostic["source_artifact_sha256"]
    confirmatory_hashes = confirmatory_manifest["source_artifact_sha256"]
    specs = [
        {
            "table_id": "Table_v13_corrected_historical_results",
            "render_function": "_historical_tex",
            "run_ids": aggregate_run_ids,
            "source_artifact_sha256": {
                "ten_scenario_corrected_values.csv": historical_hashes[
                    "ten_scenario_corrected_values.csv"
                ]
            },
        },
        {
            "table_id": "Table_v13_leakage_correction_summary",
            "render_function": "_comparison_tex",
            "run_ids": aggregate_run_ids,
            "source_artifact_sha256": {
                name: historical_hashes[name]
                for name in [
                    "old_vs_corrected_leakage_comparison.csv",
                    "old_vs_corrected_leakage_comparison.json",
                ]
            },
        },
        {
            "table_id": "Table_v13_corrected_mechanism_summary",
            "render_function": "_mechanism_tex",
            "run_ids": aggregate_run_ids,
            "source_artifact_sha256": {
                "ten_scenario_per_mechanism_summary.csv": historical_hashes[
                    "ten_scenario_per_mechanism_summary.csv"
                ]
            },
        },
        {
            "table_id": "Table_v13_confirmatory_result",
            "render_function": "_confirmatory_tex",
            "run_ids": confirmatory_run_ids,
            "source_artifact_sha256": {
                name: confirmatory_hashes[name]
                for name in [
                    "metrics_summary.csv",
                    "bootstrap_confidence_intervals.csv",
                    "frozen_policy.json",
                    "final_test_access.json",
                ]
            },
        },
        {
            "table_id": "Table5_operational_thresholds",
            "render_function": "_operational_tex",
            "run_ids": confirmatory_run_ids,
            "source_artifact_sha256": {
                name: confirmatory_hashes[name]
                for name in [
                    "threshold_metrics.csv",
                    "frozen_policy.json",
                    "final_test_access.json",
                ]
            },
        },
        {
            "table_id": "Table8_temporal_ablation",
            "render_function": "_ablation_tex",
            "run_ids": diagnostic_run_ids,
            "source_artifact_sha256": {
                name: diagnostic_hashes[name]
                for name in [
                    "model/ablation_metrics.csv",
                    "model/ablation_delta_vs_baseline.csv",
                    "model/frozen_feature_list.json",
                    "model/frozen_policy.json",
                    "model/resolved_ml_config.json",
                    "checkpoints/model.json",
                ]
            },
        },
    ]
    argv_template = [
        "python",
        "scripts/generate_v13_manuscript_assets.py",
        "--historical-aggregate-dir",
        "<aggregate_corrected_historical>",
        "--confirmatory-evidence-dir",
        "<confirmatory_public_evidence>",
        "--project-root",
        "<project_root>",
        "--primary-diagnostic-scenario-dir",
        "<primary_diagnostic_scenario>",
        "--confirmatory-scenario-dir",
        "<confirmatory_scenario>",
        "--output-dir",
        "<v13_manuscript_asset_directory>",
        "--overwrite",
    ]
    records = []
    for spec in specs:
        table_id = str(spec["table_id"])
        source_relative = f"tables/source_data/{table_id}_source.csv"
        tex_relative = f"tables/{table_id}.tex"
        source_path = root / source_relative
        frame = pd.read_csv(source_path)
        records.append(
            {
                "table_id": table_id,
                "source_csv_path": source_relative,
                "source_csv_sha256": _sha256(source_path),
                "source_columns": [str(value) for value in frame.columns],
                "source_row_count": len(frame),
                "tex_path": tex_relative,
                "run_ids": spec["run_ids"],
                "source_artifact_sha256": spec[
                    "source_artifact_sha256"
                ],
                "generation_script": (
                    "scripts/generate_v13_manuscript_assets.py"
                ),
                "render_function": spec["render_function"],
                "generation_argv": argv_template,
                "generation_argv_template": argv_template,
            }
        )
    return records


def _disclosures() -> dict[str, Any]:
    return {
        "schema_version": "v13-reporting-disclosures-v1",
        "pr_auc": {
            "label": "PR-AUC",
            "estimand": (
                "Non-interpolated average precision computed with "
                "sklearn.metrics.average_precision_score."
            ),
            "implementation_contract": PR_AUC_DEFINITION,
        },
        "overall_pr_auc_comparison": {
            "status": OVERALL_PR_COMPARABILITY,
            "common_definition": PR_AUC_DEFINITION,
            "old_common_value_method": (
                "post_hoc_recomputation_from_withdrawn_calibrated_scores"
            ),
            "direct_numeric_delta_available": True,
            "old_legacy_reported_definition": LEGACY_PR_AUC_DEFINITION,
            "old_legacy_reported_value_role": (
                "preserved_as_context_only_not_used_in_comparable_delta"
            ),
            "attribution_policy": (
                "The direct overall average-precision delta is a descriptive "
                "correction audit, not independent confirmation."
            ),
        },
        "noncomparable_pr_derived_fields": {
            "status": PR_NONCOMPARABILITY,
            "affected_metrics": list(PR_DERIVED_KEYS),
            "numeric_delta_policy": "withheld",
            "attribution_policy": (
                "Mechanism-macro and ablation PR-derived differences are not "
                "attributed to target-proxy leakage because a common-definition "
                "historical recomputation is unavailable."
            ),
        },
        "evidence_roles": {
            "corrected_historical": (
                "Diagnostic supporting evidence with prior final-period access; "
                "not independent confirmation."
            ),
            "confirmatory_seed_202611": (
                "Independent precommitted confirmatory evidence, excluded from "
                "the historical aggregate."
            ),
        },
        "selection_contract": {
            "metric": SELECTION_METRIC,
            "unit": SELECTION_METRIC_UNIT,
            "fallback_permitted": False,
        },
        "privacy": {
            "aggregate_only": True,
            "row_level_predictions_included": False,
            "claim_patient_provider_identifiers_included": False,
        },
    }


def _historical_tex(frame: pd.DataFrame) -> str:
    rows = []
    for row in frame.itertuples(index=False):
        rows.append(
            " & ".join(
                [
                    _tex(str(row.scenario_id)),
                    str(int(row.seed)),
                    _fmt(row.pr_auc, 4),
                    _fmt(row.roc_auc, 4),
                    _fmt(row.precision_at_1pct, 4),
                    _fmt(row.recall_at_1pct, 4),
                    _fmt(row.fraud_amount_recovered_at_1pct, 0),
                ]
            )
            + r" \\"
        )
    return (
        "% Generated by generate_v13_manuscript_assets.py\n"
        "\\begin{tabular}{lrrrrrr}\n"
        "\\toprule\n"
        "Scenario & Seed & AP & ROC-AUC & P@1\\% & R@1\\% & JPY@1\\% \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n"
        + _LATEX_TABULAR_END
        + "% AP is non-interpolated sklearn average precision.\n"
    )


def _comparison_tex(frame: pd.DataFrame) -> str:
    rows = []
    for row in frame.itertuples(index=False):
        delta = (
            "--"
            if pd.isna(row.mean_delta_corrected_minus_old)
            else _fmt(row.mean_delta_corrected_minus_old, 4)
        )
        old_legacy = (
            "--"
            if pd.isna(row.old_legacy_reported_mean)
            else _fmt(row.old_legacy_reported_mean, 4)
        )
        rows.append(
            " & ".join(
                [
                    _tex(str(row.metric)),
                    _fmt(row.old_mean, 4),
                    old_legacy,
                    _fmt(row.corrected_mean, 4),
                    delta,
                    _tex(str(row.comparability_status)),
                ]
            )
            + r" \\"
        )
    return (
        "% Generated by generate_v13_manuscript_assets.py\n"
        "\\begin{tabular}{lrrrrl}\n"
        "\\toprule\n"
        "Metric & Old common & Old legacy & Corrected & Delta & Comparability \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n"
        + _LATEX_TABULAR_END
        + "% Overall AP is directly comparable after recomputing the old scores "
        + "under the common definition. Mechanism and ablation PR deltas are withheld.\n"
    )


def _mechanism_tex(frame: pd.DataFrame) -> str:
    rows = []
    for row in frame.itertuples(index=False):
        rows.append(
            " & ".join(
                [
                    _tex(str(row.label_value)),
                    _tex(str(row.metric)),
                    str(int(row.n_scenarios)),
                    _fmt(row.mean, 4),
                    _fmt(row.standard_deviation, 4),
                ]
            )
            + r" \\"
        )
    return (
        "% Generated by generate_v13_manuscript_assets.py\n"
        "\\begin{tabular}{llrrr}\n"
        "\\toprule\n"
        "Mechanism & Metric & Scenarios & Mean & SD \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n"
        + _LATEX_TABULAR_END
        + "% Mechanism PR-AUC rows use non-interpolated sklearn average precision.\n"
    )


def _confirmatory_tex(frame: pd.DataFrame) -> str:
    row = frame.iloc[0]
    return (
        "% Generated by generate_v13_manuscript_assets.py\n"
        "\\begin{tabular}{lr}\n"
        "\\toprule\n"
        f"Selected model & {_tex(str(row['selected_model']))} \\\\\n"
        f"PR-AUC (AP) & {_fmt(row['pr_auc'], 4)} \\\\\n"
        f"PR-AUC 95\\% CI & {_fmt(row['pr_auc_ci_low'], 4)}--"
        f"{_fmt(row['pr_auc_ci_high'], 4)} \\\\\n"
        f"ROC-AUC & {_fmt(row['roc_auc'], 4)} \\\\\n"
        f"Precision at 1\\% & {_fmt(row['top_1pct_precision'], 4)} \\\\\n"
        f"Recall at 1\\% & {_fmt(row['top_1pct_recall'], 4)} \\\\\n"
        "Fraud amount recovered at 1\\% (JPY) & "
        f"{_fmt(row['top_1pct_fraud_amount_recovered_yen'], 0)} \\\\\n"
        + _LATEX_TABULAR_END
        + "% AP is non-interpolated sklearn average precision.\n"
    )


def _ablation_tex(frame: pd.DataFrame) -> str:
    rows = []
    for row in frame.itertuples(index=False):
        rows.append(
            " & ".join(
                [
                    _tex(str(row.ablation_group)),
                    _fmt(row.mean_pr_auc, 4),
                    _fmt(row.std_pr_auc, 4),
                    _fmt(
                        row.mean_fraud_amount_recovered_at_1pct_yen,
                        0,
                    ),
                    _fmt(
                        row.std_fraud_amount_recovered_at_1pct_yen,
                        0,
                    ),
                    _fmt(row.normalized_amount_recovery_vs_all_features, 3),
                ]
            )
            + r" \\"
        )
    denominator = float(
        frame["normalization_denominator_value_yen"].iloc[0]
    )
    return (
        "% Generated by generate_v13_manuscript_assets.py\n"
        "\\begin{tabular}{lrrrrr}\n"
        "\\toprule\n"
        "Ablation & AP mean & AP SD & JPY@1\\% mean & JPY@1\\% SD & "
        "Normalized JPY \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n"
        + _LATEX_TABULAR_END
        + "% Pre-final temporal development folds; AP and exact top-1% amount "
        + "recovery are reported separately. Amount normalization denominator "
        + f"is the all-features mean ({denominator:.6f} synthetic JPY).\n"
    )


def _operational_tex(frame: pd.DataFrame) -> str:
    rows = []
    for row in frame.itertuples(index=False):
        rows.append(
            " & ".join(
                [
                    _tex(str(row.threshold_strategy)),
                    _fmt(row.threshold, 4),
                    "yes" if _strict_bool(row.selected_for_operation) else "no",
                    _fmt(row.precision, 4),
                    _fmt(row.recall, 4),
                    str(int(row.false_positives)),
                    _fmt(row.fraud_amount_recovered_yen, 0),
                ]
            )
            + r" \\"
        )
    return (
        "% Generated by generate_v13_manuscript_assets.py\n"
        "\\begin{tabular}{lrrrrrr}\n"
        "\\toprule\n"
        "Strategy & Threshold & Selected & Precision & Recall & FP & "
        "Recovered JPY \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n"
        + _LATEX_TABULAR_END
        + "% Thresholds were selected on the pre-final calibration interval and "
        + "evaluated once on the confirmatory final interval.\n"
    )


def _disclosure_tex() -> str:
    return (
        "% Generated by generate_v13_manuscript_assets.py\n"
        "\\noindent PR-AUC denotes non-interpolated average precision computed "
        "with \\texttt{sklearn.metrics.average\\_precision\\_score}. "
        "Overall old PR-AUC was recomputed from the withdrawn calibrated scores "
        "under this common definition, so its direct corrected-minus-old AP delta "
        "is available as a descriptive correction audit. The legacy trapezoidal "
        "old value is retained separately as context and is not used in that "
        "delta. Mechanism-macro and ablation PR-derived deltas remain withheld "
        "because common-definition historical recomputation is unavailable.\n"
    )


def _plot_historical(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    labels = [_short_scenario(value) for value in frame["scenario_id"].astype(str)]
    x = np.arange(len(frame))
    figure, axes = plt.subplots(2, 1, figsize=(9.0, 6.8), sharex=True)
    axes[0].bar(x, frame["pr_auc"], color="#2864A8")
    axes[0].set_ylabel("Average precision")
    axes[0].set_ylim(0.0, max(1.0, float(frame["pr_auc"].max()) * 1.1))
    axes[0].set_title("Corrected historical diagnostic results")
    axes[1].bar(
        x,
        frame["fraud_amount_recovered_at_1pct"] / 1_000_000.0,
        color="#D79A24",
    )
    axes[1].set_ylabel("JPY recovered at 1% (millions)")
    axes[1].set_xticks(x, labels, rotation=35, ha="right")
    for axis in axes:
        axis.grid(axis="y", color="#DCE2EA", linewidth=0.7)
        axis.set_axisbelow(True)
    figure.text(
        0.5,
        0.01,
        "PR-AUC is non-interpolated sklearn average precision; historical "
        "scenarios are diagnostic supporting evidence.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    _save_figure(figure, png, pdf)


def _plot_development(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    order = frame.sort_values("selection_mean", ascending=True, kind="stable")
    y = np.arange(len(order))
    figure, axis = plt.subplots(figsize=(8.0, max(3.2, 0.55 * len(order) + 1.4)))
    colors = np.where(order["selected_model"], "#D79A24", "#2864A8")
    axis.barh(
        y,
        order["selection_mean"] / 1_000_000.0,
        xerr=order["selection_std"] / 1_000_000.0,
        color=colors,
        capsize=3,
    )
    axis.set_yticks(y, order["model"].astype(str))
    axis.set_xlabel("Development selection value (JPY millions at 1%)")
    axis.set_title("Seed-202611 confirmatory development model comparison")
    axis.grid(axis="x", color="#DCE2EA", linewidth=0.7)
    axis.set_axisbelow(True)
    figure.tight_layout()
    _save_figure(figure, png, pdf)


def _plot_calibration(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    order = frame.loc[pd.to_numeric(frame["count"], errors="coerce").gt(0)].sort_values(
        "mean_predicted_probability", kind="stable"
    )
    figure, axis = plt.subplots(figsize=(5.5, 5.0))
    axis.plot([0, 1], [0, 1], color="#5E6A7D", linestyle="--", linewidth=1)
    axis.plot(
        order["mean_predicted_probability"],
        order["observed_fraction"],
        color="#2864A8",
        marker="o",
        linewidth=1.8,
    )
    axis.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean predicted probability",
        ylabel="Observed fraud fraction",
        title="Seed-202611 confirmatory final-interval calibration",
    )
    axis.grid(color="#DCE2EA", linewidth=0.7)
    axis.set_axisbelow(True)
    figure.tight_layout()
    _save_figure(figure, png, pdf)


def _plot_model_attribution(
    frame: pd.DataFrame,
    png: Path,
    pdf: Path,
) -> None:
    work = frame.head(15).sort_values(
        ["importance", "transformed_feature_name"],
        ascending=[True, True],
        kind="stable",
    )
    y = np.arange(len(work))
    figure, axis = plt.subplots(
        figsize=(9.0, max(4.5, 0.38 * len(work) + 1.8))
    )
    axis.barh(y, work["importance"], color="#2864A8")
    axis.set_yticks(
        y,
        [_short_feature(value) for value in work["transformed_feature_name"]],
    )
    axis.set_xlabel(
        "Absolute fitted coefficient"
        if set(work["method"].astype(str)) == {"absolute_model_coefficient"}
        else "Model-native importance"
    )
    axis.set_title("Corrected fitted-model feature attribution")
    axis.grid(axis="x", color="#DCE2EA", linewidth=0.7)
    axis.set_axisbelow(True)
    figure.text(
        0.5,
        0.01,
        "Names are exact fitted preprocessing outputs; attribution is not SHAP "
        "and is not causal.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    _save_figure(figure, png, pdf)


def _plot_permutation_importance(
    frame: pd.DataFrame,
    png: Path,
    pdf: Path,
) -> None:
    work = frame.head(15).sort_values(
        ["mean_pr_auc_decrease", "raw_feature_name"],
        ascending=[True, True],
        kind="stable",
    )
    y = np.arange(len(work))
    figure, axis = plt.subplots(
        figsize=(9.0, max(4.5, 0.38 * len(work) + 1.9))
    )
    axis.barh(
        y,
        work["mean_pr_auc_decrease"],
        xerr=work["std_pr_auc_decrease"],
        color="#2864A8",
        capsize=3,
    )
    axis.set_yticks(
        y,
        [_short_feature(value) for value in work["raw_feature_name"]],
    )
    axis.set_xlabel("Average-precision decrease (mean ± SD)")
    axis.set_title("Corrected repeated permutation importance")
    axis.grid(axis="x", color="#DCE2EA", linewidth=0.7)
    axis.set_axisbelow(True)
    baseline = float(work["baseline_metric_value"].iloc[0])
    repeats = int(work["n_repeats"].iloc[0])
    scope = str(work["evaluation_scope"].iloc[0]).replace("_", " ")
    figure.text(
        0.5,
        0.01,
        f"Frozen calibrated probabilities; AP baseline={baseline:.6f}; "
        f"{repeats} repeats; scope={scope}.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    _save_figure(figure, png, pdf)


def _plot_ablation(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    order = frame.sort_values(
        [
            "normalized_amount_recovery_vs_all_features",
            "ablation_group",
        ],
        ascending=[True, True],
        kind="stable",
    )
    y = np.arange(len(order))
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(11.0, max(4.8, 0.42 * len(order) + 2.0)),
        sharey=True,
    )
    axes[0].barh(y, order["mean_pr_auc"], color="#2864A8")
    axes[0].set_yticks(
        y,
        [_short_feature(value) for value in order["ablation_group"]],
    )
    axes[0].set_xlabel("Average precision")
    axes[0].set_title("PR-AUC (raw fold scores)")
    axes[1].barh(
        y,
        order["normalized_amount_recovery_vs_all_features"],
        color="#D79A24",
    )
    axes[1].axvline(1.0, color="#5E6A7D", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Exact top-1% amount / all-features mean")
    axes[1].set_title("Normalized amount recovery")
    for axis in axes:
        axis.grid(axis="x", color="#DCE2EA", linewidth=0.7)
        axis.set_axisbelow(True)
    denominator = float(
        order["normalization_denominator_value_yen"].iloc[0]
    )
    figure.suptitle("Corrected pre-final temporal feature-family ablation")
    figure.text(
        0.5,
        0.01,
        "AP and exact top-1% amount recovery are separate outcomes; amount "
        f"denominator={denominator:.6f} synthetic JPY (all-features mean).",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.95))
    _save_figure(figure, png, pdf)


def _save_figure(figure: Any, png: Path, pdf: Path) -> None:
    png.parent.mkdir(parents=True, exist_ok=True)
    png_metadata = {"Software": "generate_v13_manuscript_assets.py"}
    pdf_metadata = {
        "Creator": "generate_v13_manuscript_assets.py",
        "Producer": "Matplotlib",
        "CreationDate": None,
        "ModDate": None,
    }
    figure.savefig(
        png,
        dpi=180,
        bbox_inches="tight",
        metadata=png_metadata,
    )
    figure.savefig(
        pdf,
        bbox_inches="tight",
        metadata=pdf_metadata,
    )
    plt.close(figure)


def _assert_public_safe(root: Path) -> None:
    for path in root.rglob("*.csv"):
        frame = pd.read_csv(path)
        normalized = {_normalize_column(column) for column in frame.columns}
        blocked = sorted(normalized.intersection(PROHIBITED_PUBLIC_COLUMNS))
        if blocked:
            raise ValueError(
                f"Generated public asset contains blocked columns: {blocked}"
            )
        if len(frame) > 1_000:
            raise ValueError(f"Generated public asset is unexpectedly granular: {path}")
    for path in root.rglob("*"):
        if path.is_file() and path.stat().st_size > 10_000_000:
            raise ValueError(f"Generated public asset is unexpectedly large: {path}")


def _require_hash_map(
    value: Any,
    *,
    expected_keys: set[str],
    context: str,
) -> None:
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ValueError(f"{context} have an invalid key set.")
    for name, digest in value.items():
        if not _is_sha256(digest):
            raise ValueError(f"{context} contain an invalid hash for {name}.")


def _require_file_hash(path: Path, expected: Any, context: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if not _is_sha256(expected) or _sha256(path) != str(expected):
        raise ValueError(f"Checksum mismatch for {context}.")


def _validate_metric_identity(frame: pd.DataFrame, context: str) -> None:
    if set(frame["selection_metric"].astype(str)) != {SELECTION_METRIC} or set(
        frame["selection_metric_unit"].astype(str)
    ) != {SELECTION_METRIC_UNIT}:
        raise ValueError(f"{context} selection metric/unit contract is invalid.")


def _require_columns(
    frame: pd.DataFrame,
    required: set[str],
    context: str,
) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{context} schema is incomplete; missing={missing}.")


def _require_finite_frame(
    frame: pd.DataFrame,
    columns: list[str] | tuple[str, ...],
    context: str,
) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(f"{context} contains non-finite values in {column}.")


def _strict_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"Expected a strict boolean, got {value!r}.")


def _same_number(left: Any, right: Any) -> bool:
    try:
        left_value = float(left)
        right_value = float(right)
    except (TypeError, ValueError):
        return False
    return (
        math.isfinite(left_value)
        and math.isfinite(right_value)
        and math.isclose(
            left_value,
            right_value,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    )


def _contains_identifier_token(value: str) -> bool:
    normalized = _normalize_column(value)
    return any(
        token in normalized
        for token in [
            "claim_id",
            "patient_id",
            "provider_id",
            "episode_id",
            "member_id",
        ]
    )


def _normalize_column(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _short_scenario(value: str) -> str:
    replacements = {
        "primary_seed_": "primary ",
        "rate_01_seed_": "rate 1% ",
        "rate_05_seed_": "rate 5% ",
        "composition_longitudinal_challenge_seed_": "longitudinal ",
        "legacy_compatible_seed_": "legacy ",
        "marginal_comparator_seed_": "marginal ",
    }
    result = value
    for prefix, replacement in replacements.items():
        if value.startswith(prefix):
            result = value.replace(prefix, replacement, 1)
            break
    return result


def _short_feature(value: Any) -> str:
    text = str(value)
    for prefix in ("num__", "cat__"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    text = text.replace("_", " ")
    return text if len(text) <= 58 else f"{text[:55]}..."


def _fmt(value: Any, digits: int) -> str:
    numeric = float(value)
    if digits == 0:
        return f"{numeric:,.0f}"
    return f"{numeric:.{digits}f}"


def _tex(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in value)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        (
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    )


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return bool(_HEX64.fullmatch(str(value)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate hash-bound aggregate-only v13 manuscript assets."
    )
    parser.add_argument("--historical-aggregate-dir", required=True)
    parser.add_argument("--confirmatory-evidence-dir", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--primary-diagnostic-scenario-dir", required=True)
    parser.add_argument("--confirmatory-scenario-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    manifest = generate_assets(
        args.historical_aggregate_dir,
        args.confirmatory_evidence_dir,
        args.output_dir,
        project_root=args.project_root,
        primary_diagnostic_scenario_dir=(
            args.primary_diagnostic_scenario_dir
        ),
        confirmatory_scenario_dir=args.confirmatory_scenario_dir,
        overwrite=args.overwrite,
    )
    print(
        f"validation_status={manifest['validation_status']} "
        f"confirmatory_seed={manifest['confirmatory_seed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
