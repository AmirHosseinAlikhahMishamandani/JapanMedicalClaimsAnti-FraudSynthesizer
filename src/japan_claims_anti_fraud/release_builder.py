"""Deterministic, public-safe revision release assembly."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from uuid import uuid4
import zipfile
import zlib

import pandas as pd
from pypdf import PdfReader
from pypdf.generic import IndirectObject
import yaml


FORBIDDEN_NAMES = {
    ".DS_Store",
    "__MACOSX",
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".env",
    "__pycache__",
    "outputs",
    "data",
    "raw",
    "raw_data",
}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".prof", ".pstats"}
FORBIDDEN_DATASET_NAMES = {
    "patients.csv",
    "providers.csv",
    "provider_specialties.csv",
    "episodes.csv",
    "claims.csv",
    "claim_diagnoses.csv",
    "claim_procedures.csv",
    "claim_drugs.csv",
    "claim_dpc.csv",
    "feature_mart_claim_level.csv",
    "feature_mart_provider_level.csv",
    "feature_mart_patient_level.csv",
    "calibrated_scores.csv",
    "calibration_fit_scores.csv",
    "outer_fold_predictions.csv",
    "simple_rule_predictions.csv",
    "selected_claim_explanations.csv",
    "provider_risk_explanations.csv",
    "fold_assignment.csv",
    "train_claim_ids.csv",
    "calibration_claim_ids.csv",
    "final_test_claim_ids.csv",
}
FORBIDDEN_DATASET_STEMS = {Path(name).stem.lower() for name in FORBIDDEN_DATASET_NAMES}
ROW_DATA_SUFFIXES = {".arrow", ".csv", ".feather", ".jsonl", ".parquet", ".tsv"}
DEFAULT_REPRODUCIBLE_TIMESTAMP = "1980-01-01T00:00:00+00:00"
PUBLIC_PROJECTION_SCHEMA = "translated-public-provenance-v1"
PUBLIC_PROJECTION_ID = "deterministic-public-projection-v1"
RELEASE_MANIFEST_SCHEMA = "revision-release-v3"
TEXT_CONTENT_SUFFIXES = {
    ".csv",
    ".bib",
    ".bbl",
    ".bst",
    ".cls",
    ".json",
    ".lock",
    ".log",
    ".md",
    ".py",
    ".sty",
    ".tex",
    ".toml",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
_FILE_URI_PATTERN = "file:" + "//"
_PORTABLE_PYTHON_SHEBANG = "#!" + "/" + "usr/bin/env python3"
ABSOLUTE_LOCAL_PATH_PATTERN = re.compile(
    rf"(?i)(?:{re.escape(_FILE_URI_PATTERN)}|~[\\/]|(?<![A-Za-z0-9_}}$])/(?:Users|home|tmp|var|opt|Volumes|data|etc|root|"
    r"mnt|srv|workspace|app|usr|Library|System|Applications|bin|sbin|dev|proc|nix|"
    r"private)/|"
    r"(?<![A-Za-z0-9_])[A-Z]:[\\/]|"
    r"(?<![\\])\\\\[A-Za-z0-9._-]+\\[A-Za-z0-9$._-]+\\)"
)
PUBLIC_URI_AUTHORITY_PATTERN = re.compile(
    r"(?i)\b(?:https?|ftp|doi|run|project|content-sha256)://[^/\s?#\"'<>]+"
)
ROW_IDENTIFIER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:CL\d{7,}|CLM-?\d{6,}|CDX\d{6,}|CPR\d{6,}|CDR\d{6,}|"
    r"DPC\d{6,}|EP\d{6,}|E\d{7,}|MUT\d{6,}|FL\d{6,}|"
    r"P\d{6,}|PAT-?\d{4,}|H\d{6,}|PRV-?\d{3,})(?![A-Za-z0-9])"
)
UUID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-"
    r"[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}(?![A-Za-z0-9])"
)
PRIVATE_KEY_HEADER_PATTERN = re.compile(
    rb"-----BEGIN (?:"
    rb"(?:RSA |EC |DSA |ENCRYPTED |OPENSSH )?PRIVATE KEY|PGP PRIVATE KEY BLOCK"
    rb")-----",
    re.IGNORECASE,
)
REQUIRED_V12_SCENARIO_IDS = (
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
REQUIRED_MANUSCRIPT_ARTIFACT_KINDS = {
    "v12_config",
    "scenario_manifest",
    "dependency_versions",
    "code_commit",
    "clean_inventory",
    "injected_inventory",
    "table_hashes",
    "reference_hashes",
    "fraud_reconciliation",
    "clean_validation",
    "injected_validation",
    "fidelity_report",
    "privacy_linkage",
    "feature_lineage",
    "split_freeze_manifest",
    "nested_cv_output",
    "final_test_output",
    "per_mechanism_result",
    "sensitivity_result",
    "comparator_result",
    "comparator_source_binding",
    "multi_seed_summary",
    "figure_source_data",
    "generated_table",
    "artifact_provenance",
    "manuscript_asset_manifest",
    "figure_generation_script",
    "figure_source_csv",
    "figure_png",
    "figure_pdf",
    "figure_caption_metadata",
    "table_source_data",
    "table_tex",
    "manuscript_source",
    "test_evidence",
    "pdf_qa_report",
    "runtime_storage_report",
    "dataset_card",
    "known_limitations",
    "release_readme",
    "clean_manuscript_pdf",
    "marked_manuscript_pdf",
    "reviewer_response_pdf",
}
SCENARIO_COVERAGE_ARTIFACT_KINDS = {
    "scenario_manifest",
    "table_hashes",
    "reference_hashes",
    "clean_inventory",
    "injected_inventory",
    "fraud_reconciliation",
    "clean_validation",
    "injected_validation",
    "fidelity_report",
    "privacy_linkage",
    "feature_lineage",
    "split_freeze_manifest",
    "nested_cv_output",
    "final_test_output",
    "per_mechanism_result",
    "runtime_storage_report",
    "dataset_card",
}
ARTIFACT_KIND_SUFFIXES = {
    "v12_config": {".yaml", ".yml"},
    "scenario_manifest": {".json"},
    "dependency_versions": {".txt", ".json", ".lock", ".toml"},
    "code_commit": {".txt", ".json", ".md"},
    "clean_inventory": {".json", ".csv"},
    "injected_inventory": {".json", ".csv"},
    "table_hashes": {".json", ".csv"},
    "reference_hashes": {".json", ".csv"},
    "fraud_reconciliation": {".json", ".csv"},
    "clean_validation": {".json", ".csv", ".md"},
    "injected_validation": {".json", ".csv", ".md"},
    "fidelity_report": {".csv", ".json", ".md"},
    "privacy_linkage": {".csv", ".json", ".md"},
    "feature_lineage": {".csv", ".json", ".md"},
    "split_freeze_manifest": {".csv", ".json"},
    "nested_cv_output": {".csv", ".json"},
    "final_test_output": {".csv", ".json"},
    "per_mechanism_result": {".csv", ".json"},
    "sensitivity_result": {".csv", ".json", ".md"},
    "comparator_result": {".csv", ".json", ".md"},
    "comparator_source_binding": {".json"},
    "multi_seed_summary": {".csv", ".json", ".md"},
    "figure_source_data": {".csv", ".json"},
    "generated_table": {".csv", ".tex", ".json"},
    "artifact_provenance": {".json"},
    "manuscript_asset_manifest": {".json"},
    "figure_generation_script": {".py"},
    "figure_source_csv": {".csv"},
    "figure_png": {".png"},
    "figure_pdf": {".pdf"},
    "figure_caption_metadata": {".json"},
    "table_source_data": {".csv", ".json"},
    "table_tex": {".tex"},
    "manuscript_source": {".tex", ".bib", ".bbl", ".bst", ".cls", ".sty"},
    "test_evidence": {".json", ".log", ".pdf", ".txt", ".xml"},
    "pdf_qa_report": {".json", ".md", ".png"},
    "runtime_storage_report": {".csv", ".json", ".md"},
    "dataset_card": {".json", ".md"},
    "known_limitations": {".md", ".txt", ".json"},
    "release_readme": {".md", ".txt"},
    "clean_manuscript_pdf": {".pdf"},
    "marked_manuscript_pdf": {".pdf"},
    "reviewer_response_pdf": {".pdf"},
}
REQUIRED_SCENARIO_ARTIFACT_PATHS = {
    "scenario_manifest": {"scenario_manifest.json"},
    "table_hashes": {"generate/file_hashes_data.json"},
    "reference_hashes": {"generate/manifest.json"},
    "clean_inventory": {"generate/clean_row_inventory.json"},
    "injected_inventory": {"generate/injected_row_inventory.json"},
    "fraud_reconciliation": {
        "generate/fraud_injected/fraud_prevalence_reconciliation.json",
        "generate/fraud_injected/fraud_mechanism_reconciliation.csv",
        "generate/fraud_injected/fraud_subtype_reconciliation.csv",
    },
    "clean_validation": {
        "generate/validation_clean/dataset_manifest.json",
        "generate/validation_clean/validation_report_v2.json",
        "generate/validation_clean/validation_report_v2.csv",
    },
    "injected_validation": {
        "generate/validation_injected/dataset_manifest.json",
        "generate/validation_injected/validation_report_v2.json",
        "generate/validation_injected/validation_report_v2.csv",
    },
    "fidelity_report": {
        "generate/validation_clean/reference_fidelity_report.csv",
        "generate/validation_injected/reference_fidelity_report.csv",
    },
    "privacy_linkage": {
        "generate/validation_clean/privacy_report.csv",
        "generate/validation_injected/privacy_report.csv",
        "generate/provider_linkage_diagnostics.csv",
        "generate/provider_linkage_manifest.json",
    },
    "feature_lineage": {"features/feature_lineage.csv"},
    "split_freeze_manifest": {
        "model/experiment_manifest.json",
        "model/split_manifest.json",
        "model/frozen_policy.json",
        "model/frozen_feature_list.json",
        "model/frozen_amount_blind_feature_list.json",
        "model/preprocessing_plans.json",
        "model/resolved_ml_config.json",
        "model/entity_overlap_audit.csv",
    },
    "nested_cv_output": {
        "model/nested_cv_summary.csv",
        "model/fold_metrics.csv",
        "model/inner_cv_trials.csv",
        "model/final_model_inner_cv_trials.csv",
        "model/model_comparison.csv",
        "model/ablation_metrics.csv",
        "model/ablation_delta_vs_baseline.csv",
        "model/calibration_threshold_candidates.csv",
        "model/simple_rule_calibration_threshold_candidates.csv",
    },
    "final_test_output": {
        "model/metrics_summary.csv",
        "model/top_k_metrics.csv",
        "model/final_test_partition_evidence.json",
        "model/final_test_access.json",
        "checkpoints/final_test_access.json",
        "model/bootstrap_confidence_intervals.csv",
        "model/statistical_tests.csv",
        "model/calibration_metrics.csv",
        "model/calibration_curve.csv",
        "model/threshold_metrics.csv",
        "model/final_selected_vs_simple_comparator.csv",
        "model/simple_rule_metrics.csv",
        "model/simple_rule_top_k_metrics.csv",
        "model/provider_top_k_metrics.csv",
        "model/model_feature_importance.csv",
        "model/permutation_importance.csv",
        "model/amount_blind_metrics.csv",
        "model/amount_blind_top_k_metrics.csv",
        "model/amount_matched_metrics.csv",
        "model/simple_rule_comparator.json",
        "model/challenge_unseen_fraud_type.csv",
        "model/challenge_shifted_distribution.csv",
        "model/challenge_shift_specification.json",
    },
    "per_mechanism_result": {"model/per_mechanism_metrics.csv"},
    "runtime_storage_report": {
        "scenario_completion.json",
        "generate/performance_report.json",
        "checkpoints/generate.json",
        "checkpoints/features.json",
        "checkpoints/model.json",
        "checkpoints/report.json",
        "checkpoints/readiness.json",
    },
    "dataset_card": {
        "readiness/dataset_card.json",
        "readiness/dataset_card.md",
    },
}
REQUIRED_V12_CONFIG_NAMES = {
    "manuscript_generation_v12.yaml",
    "manuscript_fraud_v12.yaml",
    "ml_manuscript_v12.yaml",
    "validation_config_v12.yaml",
    "revision_fraud_rate_01.yaml",
    "revision_fraud_rate_05.yaml",
    "revision_fraud_challenge.yaml",
    "revision_fraud_legacy_compatible.yaml",
}
REQUIRED_DEPENDENCY_FILES = {
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
}
COMPARATOR_SOURCE_BINDING_FILES = {
    "generate/comparator_source_binding.json",
    "generate/marginal_generator_manifest.json",
}
REVISION_STAGE_ORDER = ("generate", "features", "model", "report", "readiness")
CANONICAL_MULTI_SEED_ARTIFACT_NAMES = {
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
}
CLEAN_COMPARATOR_SOURCE_TABLE_NAMES = {
    "patients.csv",
    "providers.csv",
    "provider_specialties.csv",
    "episodes.csv",
    "claims.csv",
    "claim_diagnoses.csv",
    "claim_procedures.csv",
    "claim_drugs.csv",
    "claim_dpc.csv",
}
OBSERVATION_WINDOW_DATE_FIELDS = (
    ("claims", "claim_date", True),
    ("episodes", "episode_start_date", True),
    ("episodes", "episode_end_date", True),
    ("episodes", "start_date", True),
    ("episodes", "end_date", True),
    ("claim_diagnoses", "onset_date", False),
    ("claim_procedures", "service_date", True),
    ("claim_drugs", "prescription_date", True),
    ("claim_dpc", "admission_date", True),
    ("claim_dpc", "discharge_date", True),
)
OBSERVATION_WINDOW_AUDIT_KEYS = {
    f"{table_name}.{column}"
    for table_name, column, _enforce_lower in OBSERVATION_WINDOW_DATE_FIELDS
}
OBSERVATION_WINDOW_BOUNDARY_SEMANTICS = (
    "All injected claim and service dates remain within the configured generation "
    "window; manuscript runs additionally require clean claim support on the "
    "configured end date."
)
OBSERVATION_WINDOW_READINESS_CHECKS = {
    "observation_config_and_feature_mart_exist",
    "feature_mart_dates_within_generation_window",
    "fraud_observation_window_audit_reconciles",
}
REQUIRED_EXPERIMENT_DEPENDENCIES = {
    "numpy",
    "pandas",
    "pyarrow",
    "PyYAML",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "networkx",
    "xgboost",
    "lightgbm",
    "catboost",
    "joblib",
    "psutil",
    "pypdf",
}
MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA = "manuscript-artifact-provenance-v1"
MANUSCRIPT_ASSET_SCHEMA = "manuscript-assets-v1"
MANUSCRIPT_ASSET_KINDS = {
    "figure_generation_script",
    "figure_source_csv",
    "figure_png",
    "figure_pdf",
    "figure_caption_metadata",
    "table_source_data",
    "table_tex",
    "manuscript_source",
    "test_evidence",
    "pdf_qa_report",
}
CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES = {
    "Fig1_pipeline_flow": (
        "figure_source_csv",
        ("stage_order", "stage", "evidence_count", "evidence_unit", "source_scope"),
        9,
        9,
    ),
    "Fig2_model_comparison": (
        "figure_source_csv",
        (
            "model",
            "selection_metric",
            "selection_mean",
            "selection_std",
            "outer_folds",
            "mean_pr_auc",
            "std_pr_auc",
            "evaluation_scope",
        ),
        1,
        9,
    ),
    "Fig3_top1pct_amount": (
        "figure_source_csv",
        ("analysis", "model", "amount_recovered_at_1pct", "pr_auc", "evaluation_scope"),
        3,
        3,
    ),
    "Fig4_feature_importance": (
        "figure_source_csv",
        ("feature", "importance", "method", "status"),
        1,
        15,
    ),
    "Fig5_permutation_importance": (
        "figure_source_csv",
        (
            "feature",
            "importance",
            "importance_std",
            "n_repeats",
            "baseline_metric",
            "method",
            "evaluation_scope",
        ),
        1,
        15,
    ),
    "Fig6_topk_recovery_curve": (
        "figure_source_csv",
        (
            "analysis",
            "model",
            "k",
            "reviewed_claims",
            "precision_at_k",
            "recall_at_k",
            "fraud_amount_recovered_at_k",
            "false_positives_at_k",
            "evaluation_scope",
        ),
        18,
        18,
    ),
    "Fig7_calibration_curve": (
        "figure_source_csv",
        (
            "bin",
            "mean_predicted_probability",
            "observed_fraction",
            "count",
            "evaluation_scope",
        ),
        10,
        10,
    ),
    "Fig8_ablation": (
        "figure_source_csv",
        (
            "ablation_group",
            "outer_folds",
            "feature_count",
            "mean_pr_auc",
            "std_pr_auc",
            "mean_amount_recovered_at_1pct",
            "std_amount_recovered_at_1pct",
            "evaluation_scope",
            "normalized_amount_recovered_at_1pct",
            "amount_delta_vs_all_features",
            "pr_auc_delta_vs_all_features",
        ),
        9,
        9,
    ),
    "Table1_fraud_accounting": (
        "table_source_data",
        (
            "fraud_mechanism",
            "requested_unit_definition",
            "requested_count",
            "planned_count",
            "successful_mutation_event_count",
            "inserted_claim_count",
            "unique_affected_claim_count",
            "final_label_row_count",
            "independently_recomputed_delta_yen",
            "reconciliation_status",
        ),
        9,
        9,
    ),
    "Table2_scale_runtime_multiseed": (
        "table_source_data",
        (
            "scenario_id",
            "seed",
            "actual_patient_count",
            "actual_episode_count",
            "clean_claim_count",
            "final_claim_count",
            "scenario_total_stage_runtime_seconds",
            "scenario_published_stage_size_bytes",
            "process_lifetime_peak_memory_mb",
            "pr_auc",
            "roc_auc",
            "brier_score",
            "ece",
            "precision_at_1pct",
            "recall_at_1pct",
            "fraud_amount_recovered_at_1pct",
            "final_unique_labeled_claim_prevalence",
        ),
        5,
        5,
    ),
    "Table3_quantitative_validation": (
        "table_source_data",
        (
            "evidence_class",
            "metric_or_check",
            "dataset_scope",
            "numerator",
            "denominator",
            "value",
            "reference_source",
            "configured_threshold",
            "status",
            "warning_count",
            "failure_count",
            "expected_fraud_signal_count",
            "unjustified_failure_count",
            "rows_failed",
            "interpretation",
            "directly_targeted",
        ),
        300,
        300,
    ),
    "Table4_temporal_model_evaluation": (
        "table_source_data",
        (
            "evaluation_phase",
            "model",
            "selection_metric",
            "selection_mean",
            "selection_std",
            "outer_folds",
            "pr_auc",
            "pr_auc_std",
            "roc_auc",
            "precision",
            "recall",
            "amount_recovered_at_1pct",
            "pr_auc_ci_low",
            "pr_auc_ci_high",
            "evaluation_scope",
        ),
        2,
        10,
    ),
    "Table5_operational_thresholds": (
        "table_source_data",
        (
            "row_type",
            "strategy",
            "model",
            "review_budget",
            "reviewed_claims",
            "threshold",
            "selected_for_operation",
            "derived_on",
            "precision",
            "recall",
            "false_positives",
            "fraud_amount_recovered_yen",
            "cost_sensitive_utility_yen",
            "evaluation_scope",
        ),
        7,
        7,
    ),
    "Table6_mechanism_challenge": (
        "table_source_data",
        (
            "evidence_type",
            "label",
            "status",
            "positive_claims",
            "test_rows",
            "pr_auc",
            "roc_auc",
            "precision_at_1pct",
            "amount_recovered_at_1pct",
            "pr_auc_delta_vs_observed",
            "evaluation_scope",
        ),
        35,
        35,
    ),
    "Table7_sensitivity_comparator": (
        "table_source_data",
        (
            "scenario_id",
            "scenario_role",
            "generator_mode",
            "seed",
            "requested_mutation_event_rate",
            "realized_unique_labeled_claim_prevalence",
            "clean_claim_count",
            "final_claim_count",
            "selected_model",
            "pr_auc",
            "roc_auc",
            "brier_score",
            "ece",
            "precision",
            "recall",
            "amount_recovered_at_1pct",
            "generation_runtime_seconds",
            "evaluation_scope",
        ),
        10,
        10,
    ),
    "Table8_temporal_ablation": (
        "table_source_data",
        (
            "ablation_group",
            "outer_folds",
            "feature_count",
            "mean_pr_auc",
            "std_pr_auc",
            "mean_amount_recovered_at_1pct",
            "std_amount_recovered_at_1pct",
            "evaluation_scope",
            "normalized_amount_recovered_at_1pct",
            "amount_delta_vs_all_features",
            "pr_auc_delta_vs_all_features",
        ),
        9,
        9,
    ),
}
_PRIMARY_ASSET_SCENARIO = (REQUIRED_V12_SCENARIO_IDS[0],)
_PRIMARY_PROTOCOL_DEPENDENCIES = (
    "primary_seed_202604/model/experiment_manifest.json",
    "primary_seed_202604/model/frozen_policy.json",
    "primary_seed_202604/model/final_test_access.json",
)
CANONICAL_MANUSCRIPT_ASSET_BINDINGS = {
    "Fig1_pipeline_flow": (
        "fig:pipeline",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/generate/manifest.json",
            "primary_seed_202604/generate/fraud_injected/fraud_prevalence_reconciliation.json",
            "primary_seed_202604/generate/validation_clean/validation_report_v2.csv",
            "primary_seed_202604/generate/validation_injected/validation_report_v2.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
    "Fig2_model_comparison": (
        "fig:model_comparison",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/report/model_comparison.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
    "Fig3_top1pct_amount": (
        "fig:top1pct",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/report/metrics_summary.csv",
            "primary_seed_202604/report/amount_blind_metrics.csv",
            "primary_seed_202604/report/final_selected_vs_simple_comparator.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
    "Fig4_feature_importance": (
        "fig:feature_importance",
        _PRIMARY_ASSET_SCENARIO,
        ("primary_seed_202604/report/model_feature_importance.csv",),
    ),
    "Fig5_permutation_importance": (
        "fig:perm_importance",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/report/permutation_importance.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
    "Fig6_topk_recovery_curve": (
        "fig:topk_curve",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/report/top_k_metrics.csv",
            "primary_seed_202604/report/amount_blind_top_k_metrics.csv",
            "primary_seed_202604/report/simple_rule_top_k_metrics.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
    "Fig7_calibration_curve": (
        "fig:calibration",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/report/calibration_curve.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
    "Fig8_ablation": (
        "fig:ablation",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/report/ablation_metrics.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
    "Table1_fraud_accounting": (
        "tab:fraud_types",
        _PRIMARY_ASSET_SCENARIO,
        ("primary_seed_202604/generate/fraud_mechanism_reconciliation.csv",),
    ),
    "Table2_scale_runtime_multiseed": (
        "tab:scale",
        REQUIRED_V12_SCENARIO_IDS[:5],
        ("aggregate_primary/multi_seed_values.csv",),
    ),
    "Table3_quantitative_validation": (
        "tab:validation",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/generate/validation_clean/validation_report_v2.csv",
            "primary_seed_202604/generate/validation_clean/reference_fidelity_report.csv",
            "primary_seed_202604/generate/validation_injected/validation_report_v2.csv",
            "primary_seed_202604/generate/validation_injected/reference_fidelity_report.csv",
        ),
    ),
    "Table4_temporal_model_evaluation": (
        "tab:model_comparison",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/report/model_comparison.csv",
            "primary_seed_202604/report/metrics_summary.csv",
            "primary_seed_202604/report/bootstrap_confidence_intervals.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
    "Table5_operational_thresholds": (
        "tab:top1",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/report/top_k_metrics.csv",
            "primary_seed_202604/report/threshold_metrics.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
    "Table6_mechanism_challenge": (
        "tab:mechanism_challenge",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/report/per_mechanism_metrics.csv",
            "primary_seed_202604/report/challenge_unseen_fraud_type.csv",
            "primary_seed_202604/report/challenge_shifted_distribution.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
    "Table7_sensitivity_comparator": (
        "tab:sensitivity",
        REQUIRED_V12_SCENARIO_IDS,
        tuple(
            f"{scenario_id}/{relative}"
            for scenario_id in REQUIRED_V12_SCENARIO_IDS
            for relative in (
                "report/metrics_summary.csv",
                "generate/fraud_injected/fraud_prevalence_reconciliation.json",
                "generate/performance_report.json",
                "model/experiment_manifest.json",
                "model/final_test_access.json",
            )
        ),
    ),
    "Table8_temporal_ablation": (
        "tab:ablation",
        _PRIMARY_ASSET_SCENARIO,
        (
            "primary_seed_202604/report/ablation_metrics.csv",
            *_PRIMARY_PROTOCOL_DEPENDENCIES,
        ),
    ),
}
DERIVED_MANUSCRIPT_ARTIFACT_FILES = {
    "sensitivity_result": "sensitivity_results.csv",
    "comparator_result": "comparator_results.csv",
    "figure_source_data": "figure_source_data.json",
    "generated_table": "generated_table.tex",
}
MANUSCRIPT_ARTIFACT_PROVENANCE_FILE = "artifact_provenance.json"
DERIVED_SCENARIO_SOURCE_DEPENDENCIES = (
    "generate/manifest.json",
    "generate/fraud_injected/fraud_prevalence_reconciliation.json",
    "model/experiment_manifest.json",
    "model/metrics_summary.csv",
    "model/top_k_metrics.csv",
)
REQUIRED_SENSITIVITY_SCENARIO_IDS = (
    "primary_seed_202604",
    "rate_01_seed_202604",
    "rate_05_seed_202604",
    "composition_longitudinal_challenge_seed_202604",
)
REQUIRED_COMPARATOR_SCENARIO_IDS = (
    "primary_seed_202604",
    "marginal_comparator_seed_202604",
)
CANONICAL_MANUSCRIPT_PDFS = {
    "clean_manuscript_pdf": (
        "jdsa_manuscript_v12_revision/manuscript.pdf",
        "manuscript/manuscript_clean.pdf",
    ),
    "marked_manuscript_pdf": (
        "jdsa_manuscript_v12_revision/manuscript_marked.pdf",
        "manuscript/manuscript_marked.pdf",
    ),
    "reviewer_response_pdf": (
        "revision_response/response_to_reviewers.pdf",
        "manuscript/reviewer_response.pdf",
    ),
}
MANUSCRIPT_COMPILE_INPUT_SUFFIXES = {
    ".bbl",
    ".bib",
    ".bst",
    ".cls",
    ".csv",
    ".json",
    ".pdf",
    ".png",
    ".sty",
    ".tex",
}


def _manuscript_compile_input_closure(
    project_root: Path,
) -> dict[str, dict[str, object]]:
    """Hash every source/rendered asset that can affect the three compiled PDFs."""

    project_root = project_root.resolve()
    canonical_outputs = {
        source_relative for source_relative, _ in CANONICAL_MANUSCRIPT_PDFS.values()
    }
    paths: set[Path] = set()
    for directory_name in ["jdsa_manuscript_v12_revision", "revision_response"]:
        directory = project_root / directory_name
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if (
                not path.is_file()
                or path.name.startswith(".")
                or path.suffix.lower() not in MANUSCRIPT_COMPILE_INPUT_SUFFIXES
            ):
                continue
            if path.is_symlink():
                raise ValueError(
                    f"Manuscript compile input cannot be a symlink: {path}"
                )
            relative = path.relative_to(project_root).as_posix()
            if relative not in canonical_outputs:
                paths.add(path)
    submitted = project_root / "jdsa_manuscript_v11_final" / "manuscript.tex"
    if submitted.is_file():
        if submitted.is_symlink():
            raise ValueError(
                f"Manuscript compile input cannot be a symlink: {submitted}"
            )
        paths.add(submitted)
    return {
        path.relative_to(project_root).as_posix(): {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(paths)
    }


def _manuscript_compile_input_tree_sha256(
    records: dict[str, dict[str, object]],
) -> str:
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ReleaseItem:
    source: Path
    archive_path: str
    artifact_kind: str = ""
    source_locator: str = ""


def build_revision_release(
    release_dir: str | Path,
    release_zip: str | Path,
    items: list[ReleaseItem],
    *,
    release_id: str,
    metadata: dict[str, object] | None = None,
    created_at: str = DEFAULT_REPRODUCIBLE_TIMESTAMP,
    public_path_roots: dict[str, str | Path] | None = None,
) -> dict[str, object]:
    """Project an explicit allowlist into a public-safe reproducible archive.

    ``created_at`` is caller-controlled so rebuilding identical content does
    not silently change the archive.  The default is the ZIP epoch, not a
    claim about wall-clock build time.
    """

    release_dir = Path(release_dir)
    release_zip = Path(release_zip)
    receipt_path = release_zip.with_name(f"{release_zip.name}.receipt.json")
    if release_dir.exists() or release_zip.exists() or receipt_path.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing release directory, archive, or receipt."
        )
    if not release_id:
        raise ValueError("release_id must not be empty")
    if not items:
        raise ValueError("Release allowlist must contain at least one item")
    release_dir.parent.mkdir(parents=True, exist_ok=True)
    release_zip.parent.mkdir(parents=True, exist_ok=True)
    staging = release_dir.parent / f".{release_dir.name}.inprogress-{uuid4().hex[:8]}"
    staging.mkdir(parents=False, exist_ok=False)
    try:
        seen_destinations: set[str] = set()
        transform_records: list[dict[str, object]] = []
        normalized_roots = _normalize_public_path_roots(public_path_roots or {})
        for item in sorted(items, key=lambda entry: entry.archive_path):
            source = Path(item.source)
            destination_root = _safe_destination(staging, item.archive_path)
            if item.archive_path in seen_destinations:
                raise ValueError(f"Duplicate release destination: {item.archive_path}")
            seen_destinations.add(item.archive_path)
            if source.is_dir():
                for path in sorted(source.rglob("*")):
                    relative = path.relative_to(source)
                    if not path.is_file() or _is_forbidden(relative):
                        continue
                    destination = destination_root / relative
                    relative_destination = destination.relative_to(staging).as_posix()
                    if relative_destination in seen_destinations:
                        raise ValueError(
                            f"Duplicate release destination: {relative_destination}"
                        )
                    seen_destinations.add(relative_destination)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    transform_records.append(
                        _write_public_projected_file(
                            path,
                            destination,
                            relative_destination,
                            artifact_kind=item.artifact_kind,
                            source_locator=_nested_source_locator(
                                item.source_locator,
                                relative.as_posix(),
                            ),
                            path_roots=normalized_roots,
                        )
                    )
            elif source.is_file():
                if _is_forbidden(Path(source.name)):
                    raise ValueError(f"Explicit release item is forbidden: {source}")
                destination_root.parent.mkdir(parents=True, exist_ok=True)
                transform_records.append(
                    _write_public_projected_file(
                        source,
                        destination_root,
                        destination_root.relative_to(staging).as_posix(),
                        artifact_kind=item.artifact_kind,
                        source_locator=item.source_locator,
                        path_roots=normalized_roots,
                    )
                )
            else:
                raise FileNotFoundError(str(source))
        transform_path = _safe_destination(
            staging,
            "provenance/release_transform_manifest.json",
        )
        transform_archive_path = transform_path.relative_to(staging).as_posix()
        if transform_archive_path in seen_destinations:
            raise ValueError(
                f"Reserved release destination is already used: {transform_archive_path}"
            )
        transform_path.parent.mkdir(parents=True, exist_ok=True)
        transform_payload = {
            "schema_version": PUBLIC_PROJECTION_SCHEMA,
            "projection_id": PUBLIC_PROJECTION_ID,
            "record_count": len(transform_records),
            "records": sorted(
                transform_records,
                key=lambda record: str(record["archive_path"]),
            ),
        }
        transform_path.write_bytes(_strict_json_bytes(transform_payload))
        _assert_public_hygiene(staging)
        file_inventory = _tree_inventory(staging)
        manifest = {
            "schema_version": RELEASE_MANIFEST_SCHEMA,
            "release_id": release_id,
            "created_at": str(created_at),
            "created_at_semantics": "caller-controlled reproducibility field; not independently measured wall-clock time",
            "allowlist_item_count": len(items),
            "released_payload_file_count": len(file_inventory),
            "released_payload_size_bytes": sum(
                int(record["size_bytes"]) for record in file_inventory.values()
            ),
            "files": file_inventory,
            "metadata": metadata or {},
            "confidential_claim_data_included": False,
            "confidential_data_check": {
                "status": "PASS",
                "scope": (
                    "entry allowlist/name checks; strict JSON and CSV parsing; absolute-local-path, "
                    "synthetic row-identifier, exemplar, private-key, raw-binary token, and "
                    "PDF page-text/metadata scans"
                ),
                "pdf_text_extraction": "all PDF pages and metadata parsed with pypdf",
            },
            "public_projection": {
                "schema_version": PUBLIC_PROJECTION_SCHEMA,
                "projection_id": PUBLIC_PROJECTION_ID,
                "transform_manifest": transform_archive_path,
                "transform_manifest_sha256": _sha256(transform_path),
                "source_file_count": len(transform_records),
            },
            "hygiene_status": "PASS",
        }
        (staging / "release_manifest.json").write_bytes(_strict_json_bytes(manifest))
        os.replace(staging, release_dir)
        _write_deterministic_zip(release_dir, release_zip)
        validation = validate_release_archive(release_zip)
        _assert_archive_matches_directory(release_dir, release_zip)
        receipt = {
            "schema_version": "revision-release-receipt-v2",
            "release_id": release_id,
            "release_manifest_sha256": _sha256(release_dir / "release_manifest.json"),
            "release_zip_name": release_zip.name,
            "release_zip_size_bytes": release_zip.stat().st_size,
            "release_zip_sha256": _sha256(release_zip),
            "double_build_verification": {
                "performed": False,
                "byte_identical": None,
            },
            "archive_validation": validation,
        }
        receipt_path.write_bytes(_strict_json_bytes(receipt))
        return {
            **manifest,
            "release_zip_name": receipt["release_zip_name"],
            "release_zip_size_bytes": receipt["release_zip_size_bytes"],
            "release_zip_sha256": receipt["release_zip_sha256"],
            "archive_validation": validation,
            "release_directory_size_bytes": _directory_size(release_dir),
            "receipt_path": str(receipt_path),
            "receipt": receipt,
        }
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        if release_dir.exists():
            shutil.rmtree(release_dir, ignore_errors=True)
        release_zip.unlink(missing_ok=True)
        receipt_path.unlink(missing_ok=True)
        raise


def build_manuscript_revision_release(
    project_root: str | Path,
    output_root: str | Path,
    artifact_registry: str | Path,
    release_dir: str | Path,
    release_zip: str | Path,
    *,
    revision_id: str,
) -> dict[str, object]:
    """Build the v12 manuscript release only after all evidence is hash-bound.

    The registry is deliberately explicit.  Each artifact record must contain
    ``source``, ``archive_path``, ``artifact_kind``, ``sha256``, and
    ``size_bytes``.  This prevents a convenience glob from silently admitting
    raw row-level tables or evidence from a different run.
    """

    from japan_claims_anti_fraud.experiments.aggregate_revision import (
        validate_aggregate_artifacts,
        validate_aggregate_source_hashes,
    )

    project_root = Path(project_root).resolve()
    output_root = Path(output_root).resolve()
    registry_path = Path(artifact_registry).resolve()
    try:
        registry_path.relative_to(project_root)
        output_root.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(
            "Output root and artifact registry must be inside the project root"
        ) from exc
    registry = _strict_json_loads(
        registry_path.read_bytes(), context=str(registry_path)
    )
    if not isinstance(registry, dict):
        raise ValueError("Artifact registry must contain a JSON object")
    if registry.get("schema_version") != "manuscript-release-registry-v2":
        raise ValueError(
            "Artifact registry schema must be manuscript-release-registry-v2"
        )
    if str(registry.get("revision_id", "")) != str(revision_id):
        raise ValueError(
            "Artifact registry revision_id does not match the requested release"
        )

    required_ids = list(REQUIRED_V12_SCENARIO_IDS)
    if list(registry.get("required_scenario_ids", [])) != required_ids:
        raise ValueError(
            "Artifact registry does not list the exact ordered v12 scenario set"
        )
    completion = _read_json(output_root / "orchestration_completion.json")
    if completion.get("status") != "COMPLETE_ALL_REQUIRED_SCENARIOS":
        raise ValueError(
            "All ten required v12 scenarios must be complete before release assembly"
        )
    if completion.get("missing_or_incomplete_required_scenarios") not in ([], None):
        raise ValueError(
            "Orchestration completion still lists missing required scenarios"
        )

    execution_identity = _read_json(output_root / "execution_identity.json")
    _validate_execution_identity(execution_identity, project_root)
    execution_fingerprint = str(execution_identity.get("fingerprint_sha256", ""))
    code_commit = str(execution_identity.get("git_commit", ""))
    if not execution_fingerprint or execution_fingerprint != str(
        registry.get("execution_fingerprint_sha256", "")
    ):
        raise ValueError(
            "Artifact registry execution fingerprint does not match the run root"
        )
    if (
        not code_commit
        or code_commit in {"UNAVAILABLE", "UNKNOWN"}
        or code_commit != str(registry.get("code_commit", ""))
    ):
        raise ValueError("Artifact registry code commit does not match the run root")

    declared_run_ids = registry.get("run_ids", {})
    if not isinstance(declared_run_ids, dict) or set(declared_run_ids) != set(
        required_ids
    ):
        raise ValueError(
            "Artifact registry must bind generation and model run IDs for every scenario"
        )
    for scenario_id in required_ids:
        scenario_dir = output_root / scenario_id
        _validate_release_scenario(scenario_dir)
        generation_manifest = _read_json(scenario_dir / "generate" / "manifest.json")
        model_manifest = _read_json(scenario_dir / "model" / "experiment_manifest.json")
        expected = {
            "generation_run_id": str(generation_manifest.get("run_id", "")),
            "model_experiment_id": str(model_manifest.get("experiment_id", "")),
        }
        if declared_run_ids.get(scenario_id) != expected or not all(expected.values()):
            raise ValueError(f"Artifact registry run IDs do not match {scenario_id}")
    _validate_comparator_source_binding(output_root)

    primary_dirs = [output_root / scenario_id for scenario_id in required_ids[:5]]
    aggregate_manifest = _read_json(
        output_root / "aggregate_primary" / "multi_seed_manifest.json"
    )
    if aggregate_manifest.get("status") != "COMPLETE":
        raise ValueError("Primary multi-seed aggregate must be COMPLETE")
    validate_aggregate_source_hashes(aggregate_manifest, primary_dirs)
    validate_aggregate_artifacts(aggregate_manifest, output_root / "aggregate_primary")
    _validate_manuscript_artifact_provenance(
        output_root,
        execution_fingerprint=execution_fingerprint,
        code_commit=code_commit,
        run_ids=declared_run_ids,
        aggregate_manifest=aggregate_manifest,
    )

    raw_artifacts = registry.get("artifacts", [])
    if not isinstance(raw_artifacts, list) or not raw_artifacts:
        raise ValueError("Artifact registry has no release artifacts")
    kinds = {
        str(record.get("artifact_kind", ""))
        for record in raw_artifacts
        if isinstance(record, dict)
    }
    missing_kinds = sorted(REQUIRED_MANUSCRIPT_ARTIFACT_KINDS - kinds)
    unknown_kinds = sorted(kinds - REQUIRED_MANUSCRIPT_ARTIFACT_KINDS)
    if missing_kinds:
        raise ValueError(
            f"Artifact registry lacks required evidence kinds: {missing_kinds}"
        )
    if unknown_kinds:
        raise ValueError(
            f"Artifact registry contains unknown evidence kinds: {unknown_kinds}"
        )

    items: list[ReleaseItem] = []
    seen_sources: set[Path] = set()
    seen_archive_paths: set[str] = set()
    scenario_coverage: dict[str, set[str]] = {
        kind: set() for kind in SCENARIO_COVERAGE_ARTIFACT_KINDS
    }
    scenario_paths: dict[str, dict[str, set[str]]] = {
        scenario_id: {kind: set() for kind in SCENARIO_COVERAGE_ARTIFACT_KINDS}
        for scenario_id in required_ids
    }
    v12_config_names: set[str] = set()
    dependency_names: set[str] = set()
    canonical_manuscript_artifact_kinds: set[str] = set()
    aggregate_result_paths: set[str] = set()
    comparator_source_binding_paths: set[str] = set()
    manuscript_pdf_counts = {kind: 0 for kind in CANONICAL_MANUSCRIPT_PDFS}
    for record in raw_artifacts:
        if not isinstance(record, dict):
            raise ValueError("Artifact registry entries must be mappings")
        source_relative = Path(str(record.get("source_project_relative", "")))
        if (
            source_relative.is_absolute()
            or not source_relative.parts
            or ".." in source_relative.parts
            or source_relative.as_posix()
            != str(record.get("source_project_relative", ""))
        ):
            raise ValueError(
                "Artifact registry contains an unsafe project-relative source"
            )
        source = project_root / source_relative
        source = source.resolve()
        try:
            source.relative_to(project_root)
        except ValueError as exc:
            raise ValueError(
                f"Release source is outside the project root: {source}"
            ) from exc
        if not source.is_file():
            raise FileNotFoundError(str(source))
        if source in seen_sources:
            raise ValueError(
                f"A single source file may not nominally satisfy multiple release evidence kinds: {source}"
            )
        seen_sources.add(source)
        kind = str(record.get("artifact_kind", ""))
        allowed_suffixes = ARTIFACT_KIND_SUFFIXES[kind]
        if source.suffix.lower() not in allowed_suffixes:
            raise ValueError(
                f"Artifact kind {kind} does not permit source suffix {source.suffix}: {source}"
            )
        archive_path = str(record.get("archive_path", ""))
        if archive_path in seen_archive_paths:
            raise ValueError(
                f"Duplicate artifact-registry archive path: {archive_path}"
            )
        seen_archive_paths.add(archive_path)
        if Path(archive_path).suffix.lower() != source.suffix.lower():
            raise ValueError(
                f"Release archive path changes the source suffix: {archive_path}"
            )
        if str(record.get("public_transform", "")) != PUBLIC_PROJECTION_ID:
            raise ValueError(
                f"Artifact registry has an unsupported public transform: {source}"
            )
        if _sha256(source) != str(record.get("source_sha256", "")):
            raise ValueError(f"Artifact registry checksum mismatch: {source}")
        if source.stat().st_size != int(record.get("source_size_bytes", -1)):
            raise ValueError(f"Artifact registry size mismatch: {source}")
        if kind in SCENARIO_COVERAGE_ARTIFACT_KINDS:
            scenario_id = str(record.get("scenario_id", ""))
            if scenario_id not in REQUIRED_V12_SCENARIO_IDS:
                raise ValueError(
                    f"Artifact kind {kind} lacks a valid scenario_id: {source}"
                )
            scenario_root = (output_root / scenario_id).resolve()
            try:
                source.relative_to(scenario_root)
            except ValueError as exc:
                raise ValueError(
                    f"Scenario-bound artifact is outside its declared scenario: {source}"
                ) from exc
            scenario_coverage[kind].add(scenario_id)
            scenario_paths[scenario_id][kind].add(
                source.relative_to(scenario_root).as_posix()
            )
            if (
                kind == "scenario_manifest"
                and source != scenario_root / "scenario_manifest.json"
            ):
                raise ValueError(f"Scenario manifest source is not canonical: {source}")
            if not _scenario_artifact_is_run_bound(kind, source, scenario_root):
                raise ValueError(
                    f"Scenario artifact is not a canonical checkpoint-bound {kind}: {source}"
                )
        if kind in {
            "clean_manuscript_pdf",
            "marked_manuscript_pdf",
            "reviewer_response_pdf",
        }:
            if not source.read_bytes().startswith(b"%PDF-"):
                raise ValueError(f"Artifact kind {kind} is not a PDF file: {source}")
            expected_source, expected_archive = CANONICAL_MANUSCRIPT_PDFS[kind]
            if (
                source != (project_root / expected_source).resolve()
                or archive_path != expected_archive
            ):
                raise ValueError(
                    f"Artifact kind {kind} is not the canonical manuscript PDF"
                )
            manuscript_pdf_counts[kind] += 1
        if kind == "v12_config" and source.parent.name != "configs":
            raise ValueError(
                f"v12 configuration is not sourced from configs/: {source}"
            )
        if kind == "v12_config":
            if source != (project_root / "configs" / source.name).resolve():
                raise ValueError(
                    f"v12 configuration is not the canonical project config: {source}"
                )
            v12_config_names.add(source.name)
        if kind == "dependency_versions":
            if source != (project_root / source.name).resolve():
                raise ValueError(
                    f"Dependency artifact is not a canonical project file: {source}"
                )
            dependency_names.add(source.name)
        if kind == "comparator_source_binding":
            comparator_root = (
                output_root / "marginal_comparator_seed_202604"
            ).resolve()
            try:
                comparator_relative = source.relative_to(comparator_root).as_posix()
            except ValueError as exc:
                raise ValueError(
                    "Comparator source binding is outside its canonical scenario"
                ) from exc
            expected_archive = (
                f"scenarios/marginal_comparator_seed_202604/{comparator_relative}"
            )
            if (
                comparator_relative not in COMPARATOR_SOURCE_BINDING_FILES
                or archive_path != expected_archive
                or not _scenario_artifact_checkpoint_bound(source, comparator_root)
            ):
                raise ValueError(
                    f"Comparator source binding is not canonical: {source}"
                )
            comparator_source_binding_paths.add(comparator_relative)
        if (
            kind == "code_commit"
            and source != (output_root / "execution_identity.json").resolve()
        ):
            raise ValueError(
                "code_commit evidence must be the run-root execution_identity.json"
            )
        if (
            kind == "release_readme"
            and source != (output_root / "manuscript_artifacts" / "README.md").resolve()
        ):
            raise ValueError(
                "release_readme must be the canonical run-bound release runbook"
            )
        if (
            kind == "known_limitations"
            and source
            != (project_root / "revision_work" / "known_limitations.md").resolve()
        ):
            raise ValueError(
                "known_limitations must be revision_work/known_limitations.md"
            )
        canonical_filename = DERIVED_MANUSCRIPT_ARTIFACT_FILES.get(kind)
        if kind == "artifact_provenance":
            canonical_filename = MANUSCRIPT_ARTIFACT_PROVENANCE_FILE
        if canonical_filename is not None:
            expected = (
                output_root / "manuscript_artifacts" / canonical_filename
            ).resolve()
            if source != expected:
                raise ValueError(
                    f"Artifact kind {kind} is not the canonical run-bound manuscript artifact: {source}"
                )
            canonical_manuscript_artifact_kinds.add(kind)
        if kind == "multi_seed_summary":
            aggregate_root = (output_root / "aggregate_primary").resolve()
            try:
                relative = source.relative_to(aggregate_root).as_posix()
            except ValueError as exc:
                raise ValueError(
                    f"Multi-seed summary is outside aggregate_primary: {source}"
                ) from exc
            aggregate_result_paths.add(relative)
        items.append(
            ReleaseItem(
                source,
                archive_path,
                artifact_kind=kind,
                source_locator=f"project://{source_relative.as_posix()}",
            )
        )
    incomplete_coverage = {
        kind: sorted(set(required_ids) - scenario_ids)
        for kind, scenario_ids in scenario_coverage.items()
        if scenario_ids != set(required_ids)
    }
    if incomplete_coverage:
        raise ValueError(
            "Artifact registry lacks per-scenario evidence coverage: "
            f"{incomplete_coverage}"
        )
    incomplete_path_sets = {
        f"{scenario_id}:{kind}": sorted(
            required_paths - scenario_paths[scenario_id][kind]
        )
        for scenario_id in required_ids
        for kind, required_paths in REQUIRED_SCENARIO_ARTIFACT_PATHS.items()
        if not required_paths.issubset(scenario_paths[scenario_id][kind])
    }
    if incomplete_path_sets:
        raise ValueError(
            "Artifact registry omits required canonical run artifacts: "
            f"{incomplete_path_sets}"
        )
    if v12_config_names != REQUIRED_V12_CONFIG_NAMES:
        raise ValueError(
            "Artifact registry does not contain the exact v12 configuration set: "
            f"missing={sorted(REQUIRED_V12_CONFIG_NAMES - v12_config_names)}, "
            f"extras={sorted(v12_config_names - REQUIRED_V12_CONFIG_NAMES)}"
        )
    if dependency_names != REQUIRED_DEPENDENCY_FILES:
        raise ValueError(
            "Artifact registry does not contain the canonical dependency specification set: "
            f"missing={sorted(REQUIRED_DEPENDENCY_FILES - dependency_names)}, "
            f"extras={sorted(dependency_names - REQUIRED_DEPENDENCY_FILES)}"
        )
    if comparator_source_binding_paths != COMPARATOR_SOURCE_BINDING_FILES:
        raise ValueError(
            "Artifact registry lacks exact comparator source-binding evidence"
        )
    required_canonical_kinds = set(DERIVED_MANUSCRIPT_ARTIFACT_FILES) | {
        "artifact_provenance"
    }
    if canonical_manuscript_artifact_kinds != required_canonical_kinds:
        raise ValueError(
            "Artifact registry lacks canonical derived-artifact coverage: "
            f"{sorted(required_canonical_kinds - canonical_manuscript_artifact_kinds)}"
        )
    declared_aggregate_paths = set(
        str(name) for name in aggregate_manifest.get("artifact_sha256", {})
    )
    required_aggregate_paths = declared_aggregate_paths | {"multi_seed_manifest.json"}
    if aggregate_result_paths != required_aggregate_paths:
        raise ValueError(
            "Artifact registry lacks the exact checksummed multi-seed aggregate set: "
            f"missing={sorted(required_aggregate_paths - aggregate_result_paths)}, "
            f"extras={sorted(aggregate_result_paths - required_aggregate_paths)}"
        )
    if any(count != 1 for count in manuscript_pdf_counts.values()):
        raise ValueError(
            "Artifact registry must contain exactly one canonical PDF of each manuscript kind"
        )
    _validate_manuscript_asset_manifest(
        project_root,
        output_root,
        raw_artifacts,
        execution_fingerprint=execution_fingerprint,
        code_commit=code_commit,
        run_ids=declared_run_ids,
        aggregate_manifest=aggregate_manifest,
    )
    registry_relative = registry_path.relative_to(project_root).as_posix()
    items.append(
        ReleaseItem(
            registry_path,
            "provenance/artifact_registry.json",
            artifact_kind="artifact_registry",
            source_locator=f"project://{registry_relative}",
        )
    )

    result = build_revision_release(
        release_dir,
        release_zip,
        items,
        release_id=revision_id,
        metadata={
            "revision_id": revision_id,
            "code_commit": code_commit,
            "git_tree": execution_identity.get("git_tree", ""),
            "execution_fingerprint_sha256": execution_fingerprint,
            "required_scenario_ids": required_ids,
            "run_ids": declared_run_ids,
            "aggregate_manifest_sha256": _sha256(
                output_root / "aggregate_primary" / "multi_seed_manifest.json"
            ),
            "artifact_registry_sha256": _sha256(registry_path),
            "all_required_scenarios_complete": True,
            "raw_patient_or_claim_level_tables_included": False,
        },
        public_path_roots={"run": output_root, "project": project_root},
    )
    result["manuscript_archive_validation"] = validate_manuscript_release_archive(
        release_zip
    )
    return result


def build_manuscript_revision_release_twice(
    project_root: str | Path,
    output_root: str | Path,
    artifact_registry: str | Path,
    release_dir: str | Path,
    release_zip: str | Path,
    *,
    revision_id: str,
) -> dict[str, object]:
    """Independently build the manuscript release twice and require byte identity."""

    release_dir = Path(release_dir)
    release_zip = Path(release_zip)
    first = build_manuscript_revision_release(
        project_root,
        output_root,
        artifact_registry,
        release_dir,
        release_zip,
        revision_id=revision_id,
    )
    verification_root = Path(
        tempfile.mkdtemp(
            prefix=f".{release_dir.name}.determinism-verification-",
            dir=release_dir.parent,
        )
    )
    verification_dir = verification_root / "release"
    verification_zip = verification_root / "release.zip"
    try:
        second = build_manuscript_revision_release(
            project_root,
            output_root,
            artifact_registry,
            verification_dir,
            verification_zip,
            revision_id=revision_id,
        )
        byte_identical = release_zip.read_bytes() == verification_zip.read_bytes()
        tree_identical = _tree_inventory(release_dir) == _tree_inventory(
            verification_dir
        )
        if not byte_identical or not tree_identical:
            shutil.rmtree(release_dir, ignore_errors=True)
            release_zip.unlink(missing_ok=True)
            Path(str(first["receipt_path"])).unlink(missing_ok=True)
            raise ValueError(
                "Independent manuscript release builds are not byte-identical"
            )
        receipt_path = Path(str(first["receipt_path"]))
        receipt = dict(first["receipt"])
        receipt["double_build_verification"] = {
            "performed": True,
            "byte_identical": True,
            "tree_identical": True,
            "first_zip_sha256": first["release_zip_sha256"],
            "second_zip_sha256": second["release_zip_sha256"],
        }
        receipt_path.write_bytes(_strict_json_bytes(receipt))
        validate_release_receipt(release_zip, receipt_path, require_double_build=True)
        return {
            **first,
            "receipt": receipt,
            "double_build_verification": receipt["double_build_verification"],
        }
    except Exception:
        shutil.rmtree(release_dir, ignore_errors=True)
        release_zip.unlink(missing_ok=True)
        Path(str(first["receipt_path"])).unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(verification_root, ignore_errors=True)


def validate_release_receipt(
    release_zip: str | Path,
    receipt_path: str | Path,
    *,
    require_double_build: bool = False,
) -> dict[str, object]:
    release_zip = Path(release_zip)
    receipt_path = Path(receipt_path)
    receipt = _strict_json_loads(receipt_path.read_bytes(), context=str(receipt_path))
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema_version") != "revision-release-receipt-v2"
    ):
        raise ValueError("Release receipt has an unsupported schema")
    archive_validation = validate_release_archive(release_zip)
    with zipfile.ZipFile(release_zip) as archive:
        embedded_manifest = archive.read("release_manifest.json")
    embedded_manifest_payload = _strict_json_loads(
        embedded_manifest,
        context="release_manifest.json",
    )
    if not isinstance(embedded_manifest_payload, dict):
        raise ValueError("Embedded release manifest must be an object")
    if any(
        [
            receipt.get("release_zip_name") != release_zip.name,
            receipt.get("release_zip_sha256") != _sha256(release_zip),
            int(receipt.get("release_zip_size_bytes", -1))
            != release_zip.stat().st_size,
            receipt.get("release_manifest_sha256")
            != hashlib.sha256(embedded_manifest).hexdigest(),
            receipt.get("release_id") != embedded_manifest_payload.get("release_id"),
            receipt.get("archive_validation") != archive_validation,
        ]
    ):
        raise ValueError("Release receipt does not match the archive")
    double_build = receipt.get("double_build_verification")
    if not isinstance(double_build, dict):
        raise ValueError("Release receipt lacks a determinism-verification record")
    if require_double_build and not all(
        [
            double_build.get("performed") is True,
            double_build.get("byte_identical") is True,
            double_build.get("tree_identical") is True,
            double_build.get("first_zip_sha256") == archive_validation["sha256"],
            double_build.get("second_zip_sha256") == archive_validation["sha256"],
        ]
    ):
        raise ValueError(
            "Release receipt lacks successful independent double-build proof"
        )
    return receipt


def validate_release_archive(path: str | Path) -> dict[str, object]:
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        if archive.comment:
            raise ValueError("Release ZIP must not contain an archive comment")
        names = archive.namelist()
        forbidden = [name for name in names if _archive_name_forbidden(name)]
        unsafe = [
            name
            for name in names
            if name.startswith("/")
            or ".." in Path(name).parts
            or name.endswith("/")
            or "\\" in name
        ]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if forbidden or unsafe or duplicates:
            raise ValueError(
                f"Release ZIP hygiene failed: forbidden={forbidden}, unsafe={unsafe}, duplicates={duplicates}"
            )
        if names != sorted(names):
            raise ValueError("Release ZIP entries are not in canonical sorted order")
        for info in archive.infolist():
            mode = (info.external_attr >> 16) & 0xFFFF
            if (
                info.date_time != (1980, 1, 1, 0, 0, 0)
                or mode != 0o100644
                or info.compress_type != zipfile.ZIP_DEFLATED
                or info.create_system != 3
                or info.internal_attr != 0
                or info.extra
                or info.comment
                or info.flag_bits & 0x1
            ):
                raise ValueError(
                    f"Release ZIP metadata is not canonical for {info.filename}"
                )
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"Release ZIP CRC validation failed for {corrupt}")
        if "release_manifest.json" not in names:
            raise ValueError("Release ZIP is missing release_manifest.json")
        manifest_payload = archive.read("release_manifest.json")
        manifest = _strict_json_loads(
            manifest_payload,
            context="release_manifest.json",
        )
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != RELEASE_MANIFEST_SCHEMA
        ):
            raise ValueError("Release ZIP has an unsupported content-manifest schema")
        _assert_public_payload_safe("release_manifest.json", manifest_payload)
        declared = manifest.get("files", {})
        if not isinstance(declared, dict):
            raise ValueError("Release content manifest files field must be a mapping")
        expected_names = set(str(name) for name in declared) | {"release_manifest.json"}
        actual_names = set(names)
        if actual_names != expected_names:
            raise ValueError(
                "Release ZIP entries differ from the embedded content manifest: "
                f"missing={sorted(expected_names - actual_names)}, extras={sorted(actual_names - expected_names)}"
            )
        declared_size = sum(
            int(record.get("size_bytes", -1))
            for record in declared.values()
            if isinstance(record, dict)
        )
        confidential_check = manifest.get("confidential_data_check")
        if any(
            [
                int(manifest.get("released_payload_file_count", -1)) != len(declared),
                int(manifest.get("released_payload_size_bytes", -1)) != declared_size,
                not 1 <= int(manifest.get("allowlist_item_count", -1)) <= len(declared),
                manifest.get("confidential_claim_data_included") is not False,
                not isinstance(confidential_check, dict),
                isinstance(confidential_check, dict)
                and confidential_check.get("status") != "PASS",
                manifest.get("hygiene_status") != "PASS",
            ]
        ):
            raise ValueError(
                "Release manifest contains inconsistent hygiene/count assertions"
            )
        released_payloads: dict[str, bytes] = {}
        for name, raw_record in declared.items():
            if not isinstance(raw_record, dict):
                raise ValueError(f"Release manifest record for {name} is not a mapping")
            payload = archive.read(str(name))
            released_payloads[str(name)] = payload
            observed_hash = hashlib.sha256(payload).hexdigest()
            observed_size = len(payload)
            if observed_hash != str(
                raw_record.get("sha256", "")
            ) or observed_size != int(raw_record.get("size_bytes", -1)):
                raise ValueError(
                    f"Release ZIP payload does not match embedded checksum/size: {name}"
                )
            _assert_public_payload_safe(str(name), payload)

        projection = manifest.get("public_projection")
        if (
            not isinstance(projection, dict)
            or projection.get("schema_version") != PUBLIC_PROJECTION_SCHEMA
        ):
            raise ValueError("Release manifest lacks translated public provenance")
        if projection.get("projection_id") != PUBLIC_PROJECTION_ID:
            raise ValueError("Release manifest names an unsupported public projection")
        transform_name = str(projection.get("transform_manifest", ""))
        transform_payload = released_payloads.get(transform_name)
        if transform_payload is None:
            raise ValueError("Release ZIP lacks the declared transform manifest")
        if hashlib.sha256(transform_payload).hexdigest() != str(
            projection.get("transform_manifest_sha256", "")
        ):
            raise ValueError("Release transform-manifest checksum mismatch")
        transform = _strict_json_loads(transform_payload, context=transform_name)
        if (
            not isinstance(transform, dict)
            or set(transform)
            != {"schema_version", "projection_id", "record_count", "records"}
            or transform.get("schema_version") != PUBLIC_PROJECTION_SCHEMA
            or transform.get("projection_id") != PUBLIC_PROJECTION_ID
        ):
            raise ValueError("Release transform manifest has an unsupported schema")
        raw_transforms = transform.get("records")
        if not isinstance(raw_transforms, list) or int(
            transform.get("record_count", -1)
        ) != len(raw_transforms):
            raise ValueError("Release transform manifest has an invalid record count")
        transform_by_path: dict[str, dict[str, object]] = {}
        expected_transform_record_keys = {
            "archive_path",
            "artifact_kind",
            "source_locator",
            "private_source_sha256",
            "private_source_size_bytes",
            "public_sha256",
            "public_size_bytes",
            "projection_id",
            "transformations",
        }
        for record in raw_transforms:
            if (
                not isinstance(record, dict)
                or set(record) != expected_transform_record_keys
            ):
                raise ValueError("Release transform records must be mappings")
            archive_path = str(record.get("archive_path", ""))
            if not archive_path or archive_path in transform_by_path:
                raise ValueError(
                    "Release transform records have blank or duplicate archive paths"
                )
            if record.get("projection_id") != PUBLIC_PROJECTION_ID:
                raise ValueError(
                    f"Release transform uses an unsupported projection: {archive_path}"
                )
            public_payload = released_payloads.get(archive_path)
            if public_payload is None:
                raise ValueError(
                    f"Release transform refers to a missing payload: {archive_path}"
                )
            transformations = record.get("transformations")
            expected_transformation_keys = {
                "absolute_paths_projected",
                "row_exemplars_removed",
                "nonfinite_json_values_replaced",
                "csv_canonicalized",
                "json_canonicalized",
                "png_metadata_chunks_removed",
            }
            transformation_schema_ok = (
                isinstance(transformations, dict)
                and set(transformations) == expected_transformation_keys
                and all(
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value >= 0
                    for value in transformations.values()
                )
            )
            source_locator = str(record.get("source_locator", ""))
            locator_tail = source_locator.split("://", 1)[-1]
            if (
                hashlib.sha256(public_payload).hexdigest()
                != str(record.get("public_sha256", ""))
                or len(public_payload) != int(record.get("public_size_bytes", -1))
                or not re.fullmatch(
                    r"[0-9a-f]{64}",
                    str(record.get("private_source_sha256", "")),
                )
                or int(record.get("private_source_size_bytes", -1)) < 0
                or _absolute_local_path_match(source_locator)
                or not re.match(
                    r"^[a-z][a-z0-9_-]*://",
                    source_locator,
                )
                or "\\" in locator_tail
                or ".." in Path(locator_tail).parts
                or not transformation_schema_ok
            ):
                raise ValueError(
                    f"Release transform hash/size/locator mismatch: {archive_path}"
                )
            transform_by_path[archive_path] = record
        expected_transform_paths = set(declared) - {transform_name}
        if int(projection.get("source_file_count", -1)) != len(transform_by_path):
            raise ValueError(
                "Release manifest public-projection source count is inconsistent"
            )
        if set(transform_by_path) != expected_transform_paths:
            raise ValueError(
                "Release transform coverage differs from released source payloads: "
                f"missing={sorted(expected_transform_paths - set(transform_by_path))}, "
                f"extras={sorted(set(transform_by_path) - expected_transform_paths)}"
            )

        registry_name = "provenance/artifact_registry.json"
        if registry_name in released_payloads:
            registry = _strict_json_loads(
                released_payloads[registry_name],
                context=registry_name,
            )
            if (
                not isinstance(registry, dict)
                or registry.get("schema_version") != "manuscript-release-registry-v2"
                or not isinstance(registry.get("artifacts"), list)
            ):
                raise ValueError("Public artifact registry has an unsupported schema")
            registry_paths: set[str] = set()
            for artifact in registry["artifacts"]:
                if not isinstance(artifact, dict):
                    raise ValueError(
                        "Public artifact registry entries must be mappings"
                    )
                archive_path = str(artifact.get("archive_path", ""))
                if not archive_path or archive_path in registry_paths:
                    raise ValueError(
                        "Public artifact registry paths are blank or duplicated"
                    )
                registry_paths.add(archive_path)
                transform_record = transform_by_path.get(archive_path)
                source_relative = str(artifact.get("source_project_relative", ""))
                source_path = Path(source_relative)
                if transform_record is None or any(
                    [
                        artifact.get("public_transform") != PUBLIC_PROJECTION_ID,
                        source_path.is_absolute(),
                        not source_path.parts,
                        ".." in source_path.parts,
                        "\\" in source_relative,
                        source_path.as_posix() != source_relative,
                        transform_record.get("artifact_kind")
                        != artifact.get("artifact_kind"),
                        transform_record.get("source_locator")
                        != f"project://{source_relative}",
                        artifact.get("source_sha256")
                        != transform_record.get("private_source_sha256"),
                        int(artifact.get("source_size_bytes", -1))
                        != int(transform_record.get("private_source_size_bytes", -2)),
                    ]
                ):
                    raise ValueError(
                        f"Registry-to-transform private provenance mismatch: {archive_path}"
                    )
            if registry_paths != set(transform_by_path) - {registry_name}:
                raise ValueError(
                    "Registry and transform manifests do not have 1:1 payload coverage"
                )
            registry_transform = transform_by_path[registry_name]
            if registry_transform.get("artifact_kind") != "artifact_registry":
                raise ValueError(
                    "Release registry transform has a conflicting artifact kind"
                )
            metadata = manifest.get("metadata", {})
            if not isinstance(metadata, dict) or metadata.get(
                "artifact_registry_sha256"
            ) != registry_transform.get("private_source_sha256"):
                raise ValueError(
                    "Release metadata does not bind the private artifact registry"
                )
    return {
        "status": "PASS",
        "file_count": len(names),
        "payload_file_count": len(names) - 1,
        "release_id": str(manifest.get("release_id", "")),
        "archive_size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "crc_status": "PASS",
        "embedded_checksum_status": "PASS",
        "content_hygiene_status": "PASS",
        "public_projection_status": "PASS",
        "zip_metadata_status": "PASS",
    }


def _validate_public_manuscript_payloads(
    payloads: dict[str, bytes],
) -> None:
    """Validate the manuscript evidence graph using only released payloads."""

    def require_json(name: str) -> dict[str, object]:
        payload = payloads.get(name)
        if payload is None:
            raise ValueError(f"Manuscript release is missing {name}")
        parsed = _strict_json_loads(payload, context=name)
        if not isinstance(parsed, dict):
            raise ValueError(f"Manuscript release JSON must be an object: {name}")
        return parsed

    release_manifest = require_json("release_manifest.json")
    registry = require_json("provenance/artifact_registry.json")
    transform = require_json("provenance/release_transform_manifest.json")
    raw_registry = registry.get("artifacts")
    raw_transforms = transform.get("records")
    if not isinstance(raw_registry, list) or not isinstance(raw_transforms, list):
        raise ValueError("Public registry/transform records are incomplete")
    registry_by_path: dict[str, dict[str, object]] = {}
    registry_by_source: dict[str, dict[str, object]] = {}
    for record in raw_registry:
        if not isinstance(record, dict):
            raise ValueError("Public artifact registry contains a malformed record")
        archive_path = str(record.get("archive_path", ""))
        source_relative = str(record.get("source_project_relative", ""))
        source_path = Path(source_relative)
        if (
            not archive_path
            or archive_path in registry_by_path
            or not source_relative
            or source_relative in registry_by_source
            or source_path.is_absolute()
            or not source_path.parts
            or ".." in source_path.parts
            or "\\" in source_relative
            or source_path.as_posix() != source_relative
        ):
            raise ValueError("Public artifact registry repeats an archive/source path")
        registry_by_path[archive_path] = record
        registry_by_source[source_relative] = record
    transform_by_path: dict[str, dict[str, object]] = {}
    for record in raw_transforms:
        if not isinstance(record, dict):
            raise ValueError("Public transform manifest contains a malformed record")
        archive_path = str(record.get("archive_path", ""))
        if not archive_path or archive_path in transform_by_path:
            raise ValueError("Public transform manifest repeats an archive path")
        transform_by_path[archive_path] = record

    manifest_registry_records = [
        record
        for record in raw_registry
        if isinstance(record, dict)
        and record.get("artifact_kind") == "manuscript_asset_manifest"
    ]
    if len(manifest_registry_records) != 1:
        raise ValueError("Public release lacks one manuscript asset manifest record")
    manifest_registry = manifest_registry_records[0]
    asset_manifest_path = str(manifest_registry.get("archive_path", ""))
    if asset_manifest_path != "manuscript_assets/manuscript_asset_manifest.json":
        raise ValueError("Public manuscript asset manifest path is not canonical")
    asset_manifest = require_json(asset_manifest_path)
    manifest_source = Path(str(manifest_registry.get("source_project_relative", "")))
    expected_manifest_tail = Path("manuscript_assets/manuscript_asset_manifest.json")
    if (
        len(manifest_source.parts) <= len(expected_manifest_tail.parts)
        or tuple(manifest_source.parts[-len(expected_manifest_tail.parts) :])
        != expected_manifest_tail.parts
    ):
        raise ValueError(
            "Public manuscript asset manifest source is not run-root bound"
        )
    output_prefix = Path(*manifest_source.parts[: -len(expected_manifest_tail.parts)])
    if (
        output_prefix.is_absolute()
        or not output_prefix.parts
        or ".." in output_prefix.parts
        or output_prefix.as_posix() in {"", "."}
    ):
        raise ValueError("Public manuscript run-root source prefix is unsafe")

    code_records = [
        record
        for record in raw_registry
        if isinstance(record, dict) and record.get("artifact_kind") == "code_commit"
    ]
    if len(code_records) != 1:
        raise ValueError("Public release lacks one execution-identity record")
    identity_record = code_records[0]
    identity = require_json(str(identity_record["archive_path"]))
    unsigned_identity = dict(identity)
    fingerprint = str(unsigned_identity.pop("fingerprint_sha256", ""))
    identity_canonical = json.dumps(
        unsigned_identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    if any(
        [
            identity.get("schema_version") != "revision-execution-identity-v2",
            not re.fullmatch(r"[0-9a-f]{40}", str(identity.get("git_commit", ""))),
            not re.fullmatch(r"[0-9a-f]{40}", str(identity.get("git_tree", ""))),
            fingerprint
            != hashlib.sha256(identity_canonical.encode("utf-8")).hexdigest(),
        ]
    ):
        raise ValueError("Public execution identity is internally inconsistent")
    metadata = release_manifest.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Public release lacks manuscript metadata")
    if any(
        [
            asset_manifest.get("schema_version") != MANUSCRIPT_ASSET_SCHEMA,
            asset_manifest.get("execution_fingerprint_sha256") != fingerprint,
            asset_manifest.get("code_commit") != identity.get("git_commit"),
            asset_manifest.get("required_scenario_ids")
            != list(REQUIRED_V12_SCENARIO_IDS),
            asset_manifest.get("run_ids") != metadata.get("run_ids"),
            registry.get("execution_fingerprint_sha256") != fingerprint,
            registry.get("code_commit") != identity.get("git_commit"),
            metadata.get("execution_fingerprint_sha256") != fingerprint,
            metadata.get("code_commit") != identity.get("git_commit"),
            metadata.get("git_tree") != identity.get("git_tree"),
        ]
    ):
        raise ValueError("Public manuscript asset manifest is not execution-bound")
    dependency_versions = identity.get("dependency_versions")
    installed_versions = identity.get("installed_distribution_versions")
    tool_versions = asset_manifest.get("tool_versions")
    if (
        not isinstance(dependency_versions, dict)
        or not isinstance(installed_versions, dict)
        or not isinstance(tool_versions, dict)
        or set(tool_versions)
        != {"python", "numpy", "pandas", "matplotlib", "pypdf", "latexdiff"}
        or tool_versions.get("python") != identity.get("python_version")
        or any(
            tool_versions.get(package) != dependency_versions.get(package)
            for package in ["numpy", "pandas", "matplotlib", "pypdf"]
        )
        or not str(tool_versions.get("latexdiff", "")).strip()
        or str(tool_versions.get("latexdiff", "")).upper()
        in {"UNAVAILABLE", "NOT_INSTALLED"}
    ):
        raise ValueError("Public manuscript asset tool versions are incomplete")

    raw_descriptors = asset_manifest.get("artifacts")
    if not isinstance(raw_descriptors, list) or not raw_descriptors:
        raise ValueError("Public manuscript asset manifest lacks descriptors")
    descriptors: dict[str, dict[str, object]] = {}
    descriptors_by_source: dict[str, dict[str, object]] = {}
    observed_kinds: set[str] = set()
    for descriptor in raw_descriptors:
        if not isinstance(descriptor, dict) or set(descriptor) != {
            "archive_path",
            "artifact_kind",
            "sha256",
            "size_bytes",
            "source_project_relative",
        }:
            raise ValueError("Public manuscript asset descriptor has an invalid schema")
        archive_path = str(descriptor.get("archive_path", ""))
        source_relative = str(descriptor.get("source_project_relative", ""))
        kind = str(descriptor.get("artifact_kind", ""))
        registry_record = registry_by_path.get(archive_path)
        transform_record = transform_by_path.get(archive_path)
        if (
            kind not in MANUSCRIPT_ASSET_KINDS
            or archive_path in descriptors
            or source_relative in descriptors_by_source
            or registry_record is None
            or transform_record is None
            or registry_record.get("artifact_kind") != kind
            or registry_record.get("source_project_relative") != source_relative
            or descriptor.get("sha256") != transform_record.get("private_source_sha256")
            or int(descriptor.get("size_bytes", -1))
            != int(transform_record.get("private_source_size_bytes", -2))
            or archive_path not in payloads
            or Path(archive_path).suffix.lower() not in ARTIFACT_KIND_SUFFIXES[kind]
        ):
            raise ValueError(
                f"Public manuscript asset descriptor is unbound: {archive_path}"
            )
        if kind in MANUSCRIPT_ASSET_KINDS and source_relative != archive_path:
            raise ValueError(
                "Public manuscript asset does not preserve its source path"
            )
        descriptors[archive_path] = descriptor
        descriptors_by_source[source_relative] = descriptor
        observed_kinds.add(kind)
    registry_asset_paths = {
        path
        for path, record in registry_by_path.items()
        if record.get("artifact_kind") in MANUSCRIPT_ASSET_KINDS
    }
    if (
        observed_kinds != MANUSCRIPT_ASSET_KINDS
        or set(descriptors) != registry_asset_paths
    ):
        raise ValueError("Public asset manifest/registry lack exact 1:1 kind coverage")

    _validate_public_registry_inventory_and_provenance(
        payloads=payloads,
        release_manifest=release_manifest,
        registry=registry,
        registry_by_path=registry_by_path,
        transform_by_path=transform_by_path,
        asset_manifest=asset_manifest,
        descriptors=descriptors,
        output_prefix=output_prefix,
        identity=identity,
    )

    support_fields = {
        "manuscript_source_archive_paths": "manuscript_source",
        "test_evidence_archive_paths": "test_evidence",
        "pdf_qa_report_archive_paths": "pdf_qa_report",
    }
    support_by_kind: dict[str, set[str]] = {}
    referenced: set[str] = set()
    for field, kind in support_fields.items():
        raw_paths = asset_manifest.get(field)
        if not isinstance(raw_paths, list) or len(raw_paths) != len(set(raw_paths)):
            raise ValueError(f"Public manuscript asset manifest has invalid {field}")
        observed = {str(value) for value in raw_paths}
        expected = {
            path
            for path, descriptor in descriptors.items()
            if descriptor["artifact_kind"] == kind
        }
        if not observed or observed != expected:
            raise ValueError(
                f"Public manuscript support coverage is incomplete: {field}"
            )
        support_by_kind[kind] = observed

    def dependency_archive_path(raw_dependency: str) -> str:
        relative = Path(raw_dependency)
        if (
            relative.is_absolute()
            or not relative.parts
            or ".." in relative.parts
            or relative.as_posix() != raw_dependency
        ):
            raise ValueError("Public manuscript asset dependency path is unsafe")
        if relative.parts[0] == "aggregate_primary" and len(relative.parts) == 2:
            return f"aggregate/{relative.name}"
        scenario_id = relative.parts[0]
        if scenario_id not in REQUIRED_V12_SCENARIO_IDS or len(relative.parts) < 3:
            raise ValueError(
                f"Public manuscript dependency is not run-bound: {raw_dependency}"
            )
        remainder = list(relative.parts[1:])
        if remainder[0] == "report":
            remainder[0] = "model"
        if remainder == ["generate", "fraud_mechanism_reconciliation.csv"]:
            remainder = ["generate", "fraud_injected", remainder[-1]]
        return "/".join(["scenarios", scenario_id, *remainder])

    figure_keys = {
        "caption_metadata_archive_path",
        "figure_id",
        "generation_argv",
        "generation_script_archive_path",
        "latex_path",
        "manuscript_label",
        "pdf_archive_path",
        "png_archive_path",
        "run_ids",
        "scenario_ids",
        "source_columns",
        "source_csv_archive_path",
        "source_dependencies",
        "source_row_count",
    }
    table_keys = {
        "generated_tex_archive_path",
        "generation_argv",
        "generation_script_archive_path",
        "latex_path",
        "manuscript_label",
        "run_ids",
        "scenario_ids",
        "source_columns",
        "source_data_archive_path",
        "source_dependencies",
        "source_row_count",
        "table_id",
    }
    declared_run_ids = asset_manifest.get("run_ids")
    if not isinstance(declared_run_ids, dict):
        raise ValueError("Public manuscript asset manifest lacks run IDs")
    entry_groups: list[tuple[str, str, set[str], dict[str, str]]] = [
        (
            "figure",
            "figure_id",
            figure_keys,
            {
                "source_csv_archive_path": "figure_source_csv",
                "generation_script_archive_path": "figure_generation_script",
                "png_archive_path": "figure_png",
                "pdf_archive_path": "figure_pdf",
                "caption_metadata_archive_path": "figure_caption_metadata",
            },
        ),
        (
            "table",
            "table_id",
            table_keys,
            {
                "source_data_archive_path": "table_source_data",
                "generation_script_archive_path": "figure_generation_script",
                "generated_tex_archive_path": "table_tex",
            },
        ),
    ]
    entries_by_type: dict[str, dict[str, dict[str, object]]] = {}
    for entry_type, identifier_field, exact_keys, path_fields in entry_groups:
        raw_entries = asset_manifest.get(f"{entry_type}s")
        if not isinstance(raw_entries, list):
            raise ValueError(f"Public manuscript asset manifest lacks {entry_type}s")
        entries: dict[str, dict[str, object]] = {}
        for entry in raw_entries:
            if not isinstance(entry, dict) or set(entry) != exact_keys:
                raise ValueError(
                    f"Public manuscript {entry_type} entry schema is invalid"
                )
            identifier = str(entry.get(identifier_field, ""))
            binding = CANONICAL_MANUSCRIPT_ASSET_BINDINGS.get(identifier)
            profile = CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES.get(identifier)
            if identifier in entries or binding is None or profile is None:
                raise ValueError(f"Public manuscript {entry_type} identity is invalid")
            expected_kind = (
                "figure_source_csv" if entry_type == "figure" else "table_source_data"
            )
            if (
                profile[0] != expected_kind
                or entry.get("manuscript_label") != binding[0]
            ):
                raise ValueError(
                    f"Public manuscript {entry_type} binding is invalid: {identifier}"
                )
            scenario_ids = list(binding[1])
            if entry.get("scenario_ids") != scenario_ids or entry.get("run_ids") != {
                scenario_id: declared_run_ids[scenario_id]
                for scenario_id in scenario_ids
            }:
                raise ValueError(
                    f"Public manuscript {entry_type} run coverage is invalid"
                )
            dependencies = entry.get("source_dependencies")
            if not isinstance(dependencies, dict) or set(dependencies) != set(
                binding[2]
            ):
                raise ValueError(
                    f"Public manuscript {entry_type} dependencies are incomplete"
                )
            for dependency, dependency_record in dependencies.items():
                target_path = dependency_archive_path(str(dependency))
                target_transform = transform_by_path.get(target_path)
                if (
                    not isinstance(dependency_record, dict)
                    or set(dependency_record) != {"sha256", "size_bytes"}
                    or target_transform is None
                    or dependency_record.get("sha256")
                    != target_transform.get("private_source_sha256")
                    or int(dependency_record.get("size_bytes", -1))
                    != int(target_transform.get("private_source_size_bytes", -2))
                ):
                    raise ValueError(
                        f"Public manuscript dependency provenance is invalid: {dependency}"
                    )
            for field, kind in path_fields.items():
                archive_path = str(entry.get(field, ""))
                if descriptors.get(archive_path, {}).get("artifact_kind") != kind:
                    raise ValueError(
                        f"Public manuscript {entry_type} has invalid {field}"
                    )
                referenced.add(archive_path)
            if entry_type == "figure":
                expected_paths = {
                    "source_csv_archive_path": (
                        f"jdsa_manuscript_v12_revision/figures/source_data/{identifier}_source.csv"
                    ),
                    "png_archive_path": f"jdsa_manuscript_v12_revision/figures/{identifier}.png",
                    "pdf_archive_path": f"jdsa_manuscript_v12_revision/figures/{identifier}.pdf",
                    "caption_metadata_archive_path": (
                        "jdsa_manuscript_v12_revision/figures/captions/"
                        f"{identifier}_caption.json"
                    ),
                }
                expected_latex = f"figures/{identifier}.pdf"
                source_field = "source_csv_archive_path"
            else:
                expected_paths = {
                    "source_data_archive_path": (
                        f"jdsa_manuscript_v12_revision/tables/source_data/{identifier}_source.csv"
                    ),
                    "generated_tex_archive_path": (
                        f"jdsa_manuscript_v12_revision/tables/{identifier}.tex"
                    ),
                }
                expected_latex = f"tables/{identifier}.tex"
                source_field = "source_data_archive_path"
            if entry.get("latex_path") != expected_latex or any(
                entry.get(field) != expected
                for field, expected in expected_paths.items()
            ):
                raise ValueError(
                    f"Public manuscript {entry_type} paths are not canonical"
                )
            source_path = str(entry[source_field])
            try:
                source_text = payloads[source_path].decode("utf-8-sig")
            except (KeyError, UnicodeDecodeError) as exc:
                raise ValueError(
                    f"Public manuscript source CSV is unreadable: {source_path}"
                ) from exc
            rows = list(csv.reader(io.StringIO(source_text)))
            columns = list(profile[1])
            row_count = len(rows) - 1
            if (
                not rows
                or rows[0] != columns
                or not profile[2] <= row_count <= profile[3]
                or entry.get("source_columns") != columns
                or int(entry.get("source_row_count", -1)) != row_count
                or any(len(row) != len(columns) for row in rows[1:])
                or any(
                    ROW_IDENTIFIER_PATTERN.search(cell) or UUID_PATTERN.search(cell)
                    for row in rows[1:]
                    for cell in row
                )
            ):
                raise ValueError(
                    f"Public manuscript source CSV schema is invalid: {identifier}"
                )
            if entry_type == "figure":
                caption = require_json(str(entry["caption_metadata_archive_path"]))
                caption_keys = {
                    "schema_version",
                    "figure_id",
                    "manuscript_label",
                    "latex_path",
                    "title",
                    "caption",
                    "source_csv_archive_path",
                    "source_columns",
                    "source_row_count",
                    "generation_script_archive_path",
                    "scenario_ids",
                    "run_ids",
                    "source_dependencies",
                    "generation_argv",
                }
                if any(
                    [
                        set(caption) != caption_keys,
                        caption.get("schema_version") != "manuscript-figure-caption-v1",
                        caption.get("figure_id") != identifier,
                        caption.get("manuscript_label") != binding[0],
                        caption.get("latex_path") != entry.get("latex_path"),
                        not str(caption.get("title", "")).strip(),
                        not str(caption.get("caption", "")).strip(),
                        caption.get("source_csv_archive_path")
                        != entry.get("source_csv_archive_path"),
                        caption.get("generation_script_archive_path")
                        != entry.get("generation_script_archive_path"),
                        caption.get("scenario_ids") != scenario_ids,
                        caption.get("run_ids") != entry.get("run_ids"),
                        caption.get("source_dependencies") != dependencies,
                        caption.get("source_columns") != columns,
                        int(caption.get("source_row_count", -1)) != row_count,
                        caption.get("generation_argv") != entry.get("generation_argv"),
                    ]
                ):
                    raise ValueError(
                        f"Public figure caption metadata is invalid: {identifier}"
                    )
            entries[identifier] = entry
        expected_ids = {
            identifier
            for identifier, profile in CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES.items()
            if profile[0]
            == ("figure_source_csv" if entry_type == "figure" else "table_source_data")
        }
        if set(entries) != expected_ids:
            raise ValueError(
                f"Public manuscript lacks exact canonical {entry_type} coverage"
            )
        entries_by_type[entry_type] = entries

    figure_ablation = entries_by_type["figure"]["Fig8_ablation"]
    table_ablation = entries_by_type["table"]["Table8_temporal_ablation"]
    if any(
        [
            figure_ablation.get("source_columns")
            != table_ablation.get("source_columns"),
            figure_ablation.get("source_row_count")
            != table_ablation.get("source_row_count"),
            descriptors[str(figure_ablation["source_csv_archive_path"])].get("sha256")
            != descriptors[str(table_ablation["source_data_archive_path"])].get(
                "sha256"
            ),
            int(
                entries_by_type["table"]["Table4_temporal_model_evaluation"].get(
                    "source_row_count", -1
                )
            )
            != int(
                entries_by_type["figure"]["Fig2_model_comparison"].get(
                    "source_row_count", -2
                )
            )
            + 1,
        ]
    ):
        raise ValueError("Public manuscript cross-asset reconciliation failed")

    _validate_public_manuscript_sources_and_qa(
        payloads=payloads,
        asset_manifest=asset_manifest,
        descriptors=descriptors,
        descriptors_by_source=descriptors_by_source,
        registry_by_source=registry_by_source,
        transform_by_path=transform_by_path,
        identity=identity,
        identity_record=identity_record,
        output_prefix=output_prefix,
        support_by_kind=support_by_kind,
        entries_by_type=entries_by_type,
        referenced=referenced,
    )
    if referenced != set(descriptors):
        raise ValueError(
            "Public manuscript asset manifest has unreferenced descriptors: "
            f"{sorted(set(descriptors) - referenced)}"
        )


def _bound_execution_fingerprint(
    execution_fingerprint: str,
    source_binding: dict[str, object],
) -> str:
    canonical = json.dumps(
        {
            "execution_fingerprint": execution_fingerprint,
            "source_binding": source_binding,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_public_registry_inventory_and_provenance(
    *,
    payloads: dict[str, bytes],
    release_manifest: dict[str, object],
    registry: dict[str, object],
    registry_by_path: dict[str, dict[str, object]],
    transform_by_path: dict[str, dict[str, object]],
    asset_manifest: dict[str, object],
    descriptors: dict[str, dict[str, object]],
    output_prefix: Path,
    identity: dict[str, object],
) -> None:
    """Close the canonical public registry, run, aggregate, and derivation graph."""

    registry_keys = {
        "schema_version",
        "revision_id",
        "required_scenario_ids",
        "execution_fingerprint_sha256",
        "code_commit",
        "run_ids",
        "artifacts",
    }
    asset_manifest_keys = {
        "schema_version",
        "execution_fingerprint_sha256",
        "code_commit",
        "required_scenario_ids",
        "run_ids",
        "tool_versions",
        "artifacts",
        "figures",
        "tables",
        "manuscript_source_archive_paths",
        "test_evidence_archive_paths",
        "pdf_qa_report_archive_paths",
        "marked_source_provenance",
    }
    metadata = release_manifest.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Public release lacks manuscript metadata")
    run_ids = metadata.get("run_ids")
    if any(
        [
            set(registry) != registry_keys,
            set(asset_manifest) != asset_manifest_keys,
            registry.get("schema_version") != "manuscript-release-registry-v2",
            registry.get("revision_id") != release_manifest.get("release_id"),
            registry.get("revision_id") != metadata.get("revision_id"),
            registry.get("required_scenario_ids") != list(REQUIRED_V12_SCENARIO_IDS),
            registry.get("required_scenario_ids")
            != metadata.get("required_scenario_ids"),
            registry.get("execution_fingerprint_sha256")
            != identity.get("fingerprint_sha256"),
            registry.get("execution_fingerprint_sha256")
            != metadata.get("execution_fingerprint_sha256"),
            registry.get("code_commit") != identity.get("git_commit"),
            registry.get("code_commit") != metadata.get("code_commit"),
            registry.get("run_ids") != run_ids,
            asset_manifest.get("run_ids") != run_ids,
        ]
    ):
        raise ValueError("Public registry/asset manifest metadata are not identical")
    if not isinstance(run_ids, dict) or set(run_ids) != set(REQUIRED_V12_SCENARIO_IDS):
        raise ValueError("Public release lacks exact run-ID coverage")
    registry_transform = transform_by_path.get("provenance/artifact_registry.json")
    expected_registry_locator = (
        "project://"
        + (output_prefix / "manuscript_artifacts" / "artifact_registry.json").as_posix()
    )
    if (
        registry_transform is None
        or registry_transform.get("artifact_kind") != "artifact_registry"
        or registry_transform.get("source_locator") != expected_registry_locator
    ):
        raise ValueError("Public artifact-registry source provenance is not canonical")
    for scenario_id in REQUIRED_V12_SCENARIO_IDS:
        binding = run_ids.get(scenario_id)
        if (
            not isinstance(binding, dict)
            or set(binding) != {"generation_run_id", "model_experiment_id"}
            or not all(
                isinstance(binding.get(field), str) and binding.get(field).strip()
                for field in ["generation_run_id", "model_experiment_id"]
            )
        ):
            raise ValueError(f"Public run-ID binding is malformed: {scenario_id}")

    def parse_json(archive_path: str) -> dict[str, object]:
        payload = payloads.get(archive_path)
        if payload is None:
            raise ValueError(f"Public release is missing {archive_path}")
        parsed = _strict_json_loads(payload, context=archive_path)
        if not isinstance(parsed, dict):
            raise ValueError(f"Public release JSON must be an object: {archive_path}")
        return parsed

    def private_record(archive_path: str) -> tuple[str, int]:
        transform = transform_by_path.get(archive_path)
        if transform is None:
            raise ValueError(
                f"Public release lacks transform provenance: {archive_path}"
            )
        return (
            str(transform.get("private_source_sha256", "")),
            int(transform.get("private_source_size_bytes", -1)),
        )

    kind_paths: dict[str, set[str]] = {
        kind: set() for kind in REQUIRED_MANUSCRIPT_ARTIFACT_KINDS
    }
    expected_sources: dict[str, str] = {}
    for archive_path, record in registry_by_path.items():
        kind = str(record.get("artifact_kind", ""))
        if kind not in kind_paths:
            raise ValueError(f"Public registry has an unknown kind: {kind}")
        expected_record_keys = {
            "source_project_relative",
            "archive_path",
            "artifact_kind",
            "source_sha256",
            "source_size_bytes",
            "public_transform",
        }
        if kind in SCENARIO_COVERAGE_ARTIFACT_KINDS:
            expected_record_keys.add("scenario_id")
        if set(record) != expected_record_keys:
            raise ValueError(
                f"Public registry record schema is invalid: {archive_path}"
            )
        kind_paths[kind].add(archive_path)

    for kind, relatives in REQUIRED_SCENARIO_ARTIFACT_PATHS.items():
        expected = {
            f"scenarios/{scenario_id}/{relative}"
            for scenario_id in REQUIRED_V12_SCENARIO_IDS
            for relative in relatives
        }
        if kind_paths[kind] != expected:
            raise ValueError(f"Public scenario inventory is not canonical: {kind}")
        for scenario_id in REQUIRED_V12_SCENARIO_IDS:
            for relative in relatives:
                archive_path = f"scenarios/{scenario_id}/{relative}"
                record = registry_by_path[archive_path]
                expected_sources[archive_path] = (
                    output_prefix / scenario_id / relative
                ).as_posix()
                if record.get("scenario_id") != scenario_id:
                    raise ValueError(
                        f"Public scenario registry binding is invalid: {archive_path}"
                    )

    expected_configs = {f"configs/{name}" for name in REQUIRED_V12_CONFIG_NAMES}
    expected_dependencies = {
        f"dependencies/{name}" for name in REQUIRED_DEPENDENCY_FILES
    }
    if kind_paths["v12_config"] != expected_configs:
        raise ValueError("Public release configuration inventory is not canonical")
    if kind_paths["dependency_versions"] != expected_dependencies:
        raise ValueError("Public release dependency inventory is not canonical")
    for name in REQUIRED_V12_CONFIG_NAMES:
        expected_sources[f"configs/{name}"] = f"configs/{name}"
    for name in REQUIRED_DEPENDENCY_FILES:
        expected_sources[f"dependencies/{name}"] = name
    identity_inputs = identity.get("input_file_sha256")
    if not isinstance(identity_inputs, dict):
        raise ValueError("Public execution identity lacks input-file hashes")
    identity_bound_archives = {
        **{f"configs/{name}": f"configs/{name}" for name in REQUIRED_V12_CONFIG_NAMES},
        **{f"dependencies/{name}": name for name in REQUIRED_DEPENDENCY_FILES},
        "scripts/generate_v12_manuscript_assets.py": (
            "scripts/generate_v12_manuscript_assets.py"
        ),
    }
    for archive_path, identity_relative in identity_bound_archives.items():
        private_hash, _ = private_record(archive_path)
        if identity_inputs.get(identity_relative) != private_hash:
            raise ValueError(
                f"Public release input differs from execution identity: {identity_relative}"
            )
    comparator_id = "marginal_comparator_seed_202604"
    comparator_binding_path = (
        f"scenarios/{comparator_id}/generate/comparator_source_binding.json"
    )
    expected_comparator_bindings = {
        f"scenarios/{comparator_id}/{relative}"
        for relative in COMPARATOR_SOURCE_BINDING_FILES
    }
    if kind_paths["comparator_source_binding"] != expected_comparator_bindings:
        raise ValueError("Public comparator source-binding inventory is not canonical")
    for relative in COMPARATOR_SOURCE_BINDING_FILES:
        archive_path = f"scenarios/{comparator_id}/{relative}"
        expected_sources[archive_path] = (
            output_prefix / comparator_id / relative
        ).as_posix()
    comparator_binding = parse_json(comparator_binding_path)
    comparator_fingerprint = _bound_execution_fingerprint(
        str(identity.get("fingerprint_sha256", "")),
        comparator_binding,
    )
    public_generation_config = payloads.get("configs/manuscript_generation_v12.yaml")
    if public_generation_config is None:
        raise ValueError("Public release lacks the manuscript generation config")
    configured_start, configured_end = _generation_window_from_yaml(
        public_generation_config,
        "configs/manuscript_generation_v12.yaml",
    )

    required_stages = list(REVISION_STAGE_ORDER)
    for scenario_id in REQUIRED_V12_SCENARIO_IDS:
        scenario_prefix = f"scenarios/{scenario_id}"
        scenario_manifest = parse_json(f"{scenario_prefix}/scenario_manifest.json")
        scenario = scenario_manifest.get("scenario")
        scenario_fingerprint = (
            comparator_fingerprint
            if scenario_id == comparator_id
            else identity.get("fingerprint_sha256")
        )
        expected_fingerprints = {
            stage: scenario_fingerprint for stage in required_stages
        }
        if (
            scenario_manifest.get("schema_version") != "revision-orchestration-v2"
            or not isinstance(scenario, dict)
            or scenario.get("scenario_id") != scenario_id
            or int(scenario.get("n_patients", -1)) != 50_000
            or int(scenario.get("n_episodes", -1)) != 150_000
            or scenario_manifest.get("stage_order") != required_stages
            or scenario_manifest.get("stage_input_fingerprints")
            != expected_fingerprints
        ):
            raise ValueError(f"Public scenario identity is invalid: {scenario_id}")
        completion_path = f"{scenario_prefix}/scenario_completion.json"
        completion = parse_json(completion_path)
        checkpoint_hashes = completion.get("stage_checkpoint_sha256")
        if any(
            [
                completion.get("status") != "COMPLETE",
                completion.get("scenario_id") != scenario_id,
                completion.get("stages") != required_stages,
                int(completion.get("stage_count", -1)) != len(required_stages),
                not isinstance(checkpoint_hashes, dict),
                isinstance(checkpoint_hashes, dict)
                and set(checkpoint_hashes) != set(required_stages),
            ]
        ):
            raise ValueError(f"Public scenario completion is incomplete: {scenario_id}")
        assert isinstance(checkpoint_hashes, dict)
        checkpoints: dict[str, dict[str, object]] = {}
        for stage in required_stages:
            checkpoint_path = f"{scenario_prefix}/checkpoints/{stage}.json"
            checkpoint = parse_json(checkpoint_path)
            checkpoint_private_hash, _ = private_record(checkpoint_path)
            output_hashes = checkpoint.get("output_hashes")
            if (
                checkpoint.get("status") != "COMPLETE"
                or checkpoint.get("input_fingerprint") != scenario_fingerprint
                or checkpoint_hashes.get(stage) != checkpoint_private_hash
                or not isinstance(output_hashes, dict)
            ):
                raise ValueError(
                    f"Public stage checkpoint is invalid: {scenario_id}/{stage}"
                )
            checkpoints[stage] = checkpoint
        _validate_observation_window_evidence(
            scenario_id=scenario_id,
            configured_start=configured_start,
            configured_end=configured_end,
            prevalence=parse_json(
                f"{scenario_prefix}/generate/fraud_injected/"
                "fraud_prevalence_reconciliation.json"
            ),
            split=parse_json(f"{scenario_prefix}/model/split_manifest.json"),
            model_checkpoint=checkpoints["model"],
            readiness_checkpoint=checkpoints["readiness"],
        )
        experiment_path = f"{scenario_prefix}/model/experiment_manifest.json"
        experiment = parse_json(experiment_path)
        final_access_path = f"{scenario_prefix}/model/final_test_access.json"
        durable_access_path = f"{scenario_prefix}/checkpoints/final_test_access.json"
        final_access = parse_json(final_access_path)
        durable_access = parse_json(durable_access_path)
        final_hash, _ = private_record(final_access_path)
        durable_hash, _ = private_record(durable_access_path)
        if any(
            [
                experiment.get("protocol_version") != "v12_frozen_temporal",
                int(experiment.get("final_test_access_count", -1)) != 1,
                experiment.get("final_test_evaluation_scope")
                != "untouched_final_temporal_interval",
                experiment.get("final_test_access_sha256") != final_hash,
                experiment.get("durable_final_test_ledger_sha256") != durable_hash,
                experiment.get("durable_final_test_ledger_file")
                != f"run://{scenario_id}/checkpoints/final_test_access.json",
                final_access != durable_access,
                final_access.get("schema_version") != "final-test-access-ledger-v2",
                final_access.get("protocol_version") != "v12_frozen_temporal",
                int(final_access.get("access_limit", -1)) != 1,
                int(final_access.get("access_count", -1)) != 1,
                final_access.get("status") != "FINAL_TEST_EVALUATED_ONCE",
                not str(final_access.get("evaluation_completed_at", "")),
            ]
        ):
            raise ValueError(
                f"Public final-test access evidence is invalid: {scenario_id}"
            )
        scenario_relatives = {
            relative
            for relatives in REQUIRED_SCENARIO_ARTIFACT_PATHS.values()
            for relative in relatives
        } | (COMPARATOR_SOURCE_BINDING_FILES if scenario_id == comparator_id else set())
        for relative in scenario_relatives:
            archive_path = f"{scenario_prefix}/{relative}"
            private_hash, _ = private_record(archive_path)
            if relative in {"scenario_manifest.json", "scenario_completion.json"}:
                continue
            if relative == "checkpoints/final_test_access.json":
                if experiment.get("durable_final_test_ledger_sha256") != private_hash:
                    raise ValueError(
                        f"Public durable final-test ledger is stale: {scenario_id}"
                    )
                continue
            if relative.startswith("checkpoints/"):
                stage = Path(relative).stem
                if checkpoint_hashes.get(stage) != private_hash:
                    raise ValueError(
                        f"Public checkpoint completion binding is stale: {archive_path}"
                    )
                continue
            stage, stage_relative = relative.split("/", 1)
            output_hashes = checkpoints[stage].get("output_hashes")
            if (
                not isinstance(output_hashes, dict)
                or output_hashes.get(stage_relative) != private_hash
            ):
                raise ValueError(
                    f"Public scenario artifact is not checkpoint-bound: {archive_path}"
                )

    primary_prefix = "scenarios/primary_seed_202604"
    marginal_manifest_path = (
        "scenarios/marginal_comparator_seed_202604/generate/"
        "marginal_generator_manifest.json"
    )
    marginal_manifest = parse_json(marginal_manifest_path)
    primary_generate_checkpoint_path = f"{primary_prefix}/checkpoints/generate.json"
    primary_generate_checkpoint = parse_json(primary_generate_checkpoint_path)
    primary_output_hashes = primary_generate_checkpoint.get("output_hashes")
    clean_table_hashes = comparator_binding.get("clean_source_table_sha256")
    primary_completion_hash, _ = private_record(
        f"{primary_prefix}/scenario_completion.json"
    )
    primary_checkpoint_hash, _ = private_record(primary_generate_checkpoint_path)
    if not isinstance(primary_output_hashes, dict):
        raise ValueError("Public primary generate checkpoint lacks output hashes")
    expected_clean_hashes = {
        name: primary_output_hashes.get(name)
        for name in CLEAN_COMPARATOR_SOURCE_TABLE_NAMES
    }
    primary_tree_hash = hashlib.sha256(
        json.dumps(
            primary_output_hashes,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if any(
        [
            set(comparator_binding)
            != {
                "scenario_id",
                "scenario_completion_sha256",
                "generate_checkpoint_sha256",
                "generate_tree_sha256",
                "clean_source_table_sha256",
            },
            comparator_binding.get("scenario_id") != "primary_seed_202604",
            comparator_binding.get("scenario_completion_sha256")
            != primary_completion_hash,
            comparator_binding.get("generate_checkpoint_sha256")
            != primary_checkpoint_hash,
            comparator_binding.get("generate_tree_sha256") != primary_tree_hash,
            not isinstance(clean_table_hashes, dict),
            clean_table_hashes != expected_clean_hashes,
            any(not value for value in expected_clean_hashes.values()),
        ]
    ):
        raise ValueError("Public marginal comparator source binding is invalid")
    if any(
        [
            marginal_manifest.get("schema_version") != "marginal-generator-v1",
            marginal_manifest.get("comparator_name")
            != "clinically_stratified_provider_permutation",
            marginal_manifest.get("source_semantics") != "valid clean synthetic run",
            marginal_manifest.get("fraud_injected_during_comparator_build")
            is not False,
            marginal_manifest.get("requires_same_downstream_fraud_and_ml_protocol")
            is not True,
            marginal_manifest.get("primary_source_binding") != comparator_binding,
        ]
    ):
        raise ValueError("Public marginal generator manifest is inconsistent")

    aggregate_path = "aggregate/multi_seed_manifest.json"
    aggregate = parse_json(aggregate_path)
    aggregate_hashes = aggregate.get("artifact_sha256")
    source_completion_hashes = aggregate.get("source_scenario_completion_sha256")
    if any(
        [
            aggregate.get("schema_version") != "multi-seed-aggregate-v3",
            aggregate.get("status") != "COMPLETE",
            int(aggregate.get("required_seed_count", -1)) != 5,
            int(aggregate.get("included_seed_count", -1)) != 5,
            int(aggregate.get("excluded_seed_count", -1)) != 0,
            not isinstance(aggregate_hashes, dict),
            not aggregate_hashes,
            isinstance(aggregate_hashes, dict)
            and set(aggregate_hashes) != CANONICAL_MULTI_SEED_ARTIFACT_NAMES,
            not isinstance(source_completion_hashes, dict),
            isinstance(source_completion_hashes, dict)
            and set(source_completion_hashes) != set(REQUIRED_V12_SCENARIO_IDS[:5]),
        ]
    ):
        raise ValueError("Public multi-seed aggregate manifest is incomplete")
    assert isinstance(aggregate_hashes, dict)
    assert isinstance(source_completion_hashes, dict)
    aggregate_artifact_paths: set[str] = set()
    for raw_name, expected_hash in aggregate_hashes.items():
        name = str(raw_name)
        relative = Path(name)
        if (
            relative.is_absolute()
            or not relative.parts
            or ".." in relative.parts
            or relative.as_posix() != name
            or len(relative.parts) != 1
            or relative.suffix.lower() != ".csv"
        ):
            raise ValueError(f"Public aggregate artifact path is unsafe: {name}")
        archive_path = f"aggregate/{name}"
        aggregate_artifact_paths.add(archive_path)
        private_hash, _ = private_record(archive_path)
        if expected_hash != private_hash:
            raise ValueError(f"Public aggregate checksum is invalid: {name}")
        expected_sources[archive_path] = (
            output_prefix / "aggregate_primary" / name
        ).as_posix()
    expected_aggregate_paths = aggregate_artifact_paths | {aggregate_path}
    if kind_paths["multi_seed_summary"] != expected_aggregate_paths:
        raise ValueError("Public aggregate inventory is not manifest-exact")
    expected_sources[aggregate_path] = (
        output_prefix / "aggregate_primary" / "multi_seed_manifest.json"
    ).as_posix()
    aggregate_private_hash, _ = private_record(aggregate_path)
    if metadata.get("aggregate_manifest_sha256") != aggregate_private_hash:
        raise ValueError("Public release metadata does not bind the aggregate manifest")
    for scenario_id in REQUIRED_V12_SCENARIO_IDS[:5]:
        completion_path = f"scenarios/{scenario_id}/scenario_completion.json"
        completion_hash, _ = private_record(completion_path)
        if source_completion_hashes.get(scenario_id) != completion_hash:
            raise ValueError(
                f"Public aggregate source completion is stale: {scenario_id}"
            )

    for scenario_id in REQUIRED_V12_SCENARIO_IDS:
        generation = parse_json(f"scenarios/{scenario_id}/generate/manifest.json")
        experiment = parse_json(
            f"scenarios/{scenario_id}/model/experiment_manifest.json"
        )
        if run_ids[scenario_id] != {
            "generation_run_id": str(generation.get("run_id", "")),
            "model_experiment_id": str(experiment.get("experiment_id", "")),
        }:
            raise ValueError(
                f"Public run IDs do not match scenario evidence: {scenario_id}"
            )

    canonical_singletons = {
        "code_commit": (
            "provenance/execution_identity.json",
            output_prefix / "execution_identity.json",
        ),
        "manuscript_asset_manifest": (
            "manuscript_assets/manuscript_asset_manifest.json",
            output_prefix / "manuscript_assets/manuscript_asset_manifest.json",
        ),
        "known_limitations": (
            "docs/known_limitations.md",
            Path("revision_work/known_limitations.md"),
        ),
        "release_readme": (
            "README.md",
            output_prefix / "manuscript_artifacts/README.md",
        ),
    }
    for kind, (archive_path, source_path) in canonical_singletons.items():
        if kind_paths[kind] != {archive_path}:
            raise ValueError(f"Public singleton evidence is not canonical: {kind}")
        expected_sources[archive_path] = source_path.as_posix()
    if (
        expected_sources["provenance/execution_identity.json"]
        != (output_prefix / "execution_identity.json").as_posix()
    ):
        raise AssertionError("unreachable identity source mismatch")

    expected_pdf_paths: dict[str, set[str]] = {}
    for kind, (source_path, archive_path) in CANONICAL_MANUSCRIPT_PDFS.items():
        expected_pdf_paths[kind] = {archive_path}
        expected_sources[archive_path] = source_path
    if any(kind_paths[kind] != paths for kind, paths in expected_pdf_paths.items()):
        raise ValueError("Public canonical PDF inventory is invalid")

    for kind, filename in DERIVED_MANUSCRIPT_ARTIFACT_FILES.items():
        archive_path = f"manuscript_artifacts/{filename}"
        if kind_paths[kind] != {archive_path}:
            raise ValueError(f"Public derived artifact path is invalid: {kind}")
        expected_sources[archive_path] = (
            output_prefix / "manuscript_artifacts" / filename
        ).as_posix()
    provenance_path = f"manuscript_artifacts/{MANUSCRIPT_ARTIFACT_PROVENANCE_FILE}"
    if kind_paths["artifact_provenance"] != {provenance_path}:
        raise ValueError("Public artifact-provenance path is invalid")
    expected_sources[provenance_path] = (
        output_prefix / "manuscript_artifacts" / MANUSCRIPT_ARTIFACT_PROVENANCE_FILE
    ).as_posix()

    for kind in MANUSCRIPT_ASSET_KINDS:
        expected_asset_paths = {
            path
            for path, descriptor in descriptors.items()
            if descriptor.get("artifact_kind") == kind
        }
        if kind_paths[kind] != expected_asset_paths:
            raise ValueError(f"Public manuscript-asset inventory is invalid: {kind}")
        expected_sources.update({path: path for path in expected_asset_paths})
    for archive_path, expected_source in expected_sources.items():
        if (
            registry_by_path[archive_path].get("source_project_relative")
            != expected_source
        ):
            raise ValueError(
                f"Public registry source path is not canonical: {archive_path}"
            )
    if set(expected_sources) != set(registry_by_path):
        raise ValueError("Public registry contains an unclassified release artifact")

    provenance = parse_json(provenance_path)
    expected_derived = {
        f"manuscript_artifacts/{filename}": kind
        for kind, filename in DERIVED_MANUSCRIPT_ARTIFACT_FILES.items()
    }
    raw_derived = provenance.get("derived_artifacts")
    if any(
        [
            set(provenance)
            != {
                "schema_version",
                "execution_fingerprint_sha256",
                "code_commit",
                "required_scenario_ids",
                "run_ids",
                "derived_artifacts",
            },
            provenance.get("schema_version") != MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA,
            provenance.get("execution_fingerprint_sha256")
            != identity.get("fingerprint_sha256"),
            provenance.get("code_commit") != identity.get("git_commit"),
            provenance.get("required_scenario_ids") != list(REQUIRED_V12_SCENARIO_IDS),
            provenance.get("run_ids") != run_ids,
            not isinstance(raw_derived, dict),
            isinstance(raw_derived, dict) and set(raw_derived) != set(expected_derived),
        ]
    ):
        raise ValueError("Public derived-artifact provenance is incomplete")
    assert isinstance(raw_derived, dict)
    scenario_dependencies = {
        scenario_id: [
            f"{scenario_id}/{relative}"
            for relative in DERIVED_SCENARIO_SOURCE_DEPENDENCIES
        ]
        for scenario_id in REQUIRED_V12_SCENARIO_IDS
    }
    sensitivity_dependencies = [
        dependency
        for scenario_id in REQUIRED_SENSITIVITY_SCENARIO_IDS
        for dependency in scenario_dependencies[scenario_id]
    ]
    comparator_dependencies = [
        dependency
        for scenario_id in REQUIRED_COMPARATOR_SCENARIO_IDS
        for dependency in scenario_dependencies[scenario_id]
    ] + [
        "marginal_comparator_seed_202604/generate/comparator_source_binding.json",
        "marginal_comparator_seed_202604/generate/marginal_generator_manifest.json",
    ]
    all_dependencies = list(
        dict.fromkeys(
            [
                *[
                    dependency
                    for scenario_id in REQUIRED_V12_SCENARIO_IDS
                    for dependency in scenario_dependencies[scenario_id]
                ],
                *comparator_dependencies,
                "aggregate_primary/multi_seed_summary.csv",
            ]
        )
    )
    expected_dependency_paths = {
        "sensitivity_result": sensitivity_dependencies,
        "comparator_result": comparator_dependencies,
        "figure_source_data": all_dependencies,
        "generated_table": all_dependencies,
    }
    expected_coverage = {
        "sensitivity_result": list(REQUIRED_SENSITIVITY_SCENARIO_IDS),
        "comparator_result": list(REQUIRED_COMPARATOR_SCENARIO_IDS),
        "figure_source_data": list(REQUIRED_V12_SCENARIO_IDS),
        "generated_table": list(REQUIRED_V12_SCENARIO_IDS),
    }

    def dependency_archive_path(raw_dependency: str) -> str:
        dependency = Path(raw_dependency)
        if dependency.parts[0] == "aggregate_primary":
            return f"aggregate/{dependency.name}"
        remainder = list(dependency.parts[1:])
        if remainder[0] == "report":
            remainder[0] = "model"
        if remainder == ["generate", "fraud_mechanism_reconciliation.csv"]:
            remainder = ["generate", "fraud_injected", remainder[-1]]
        return "/".join(["scenarios", dependency.parts[0], *remainder])

    for archive_path, kind in expected_derived.items():
        record = raw_derived[archive_path]
        private_hash, private_size = private_record(archive_path)
        dependencies = (
            record.get("source_dependencies") if isinstance(record, dict) else None
        )
        if any(
            [
                not isinstance(record, dict),
                isinstance(record, dict)
                and set(record)
                != {
                    "artifact_kind",
                    "sha256",
                    "size_bytes",
                    "scenario_ids",
                    "source_dependencies",
                },
                isinstance(record, dict) and record.get("artifact_kind") != kind,
                isinstance(record, dict) and record.get("sha256") != private_hash,
                isinstance(record, dict)
                and int(record.get("size_bytes", -1)) != private_size,
                isinstance(record, dict)
                and record.get("scenario_ids") != expected_coverage[kind],
                not isinstance(dependencies, dict),
                isinstance(dependencies, dict)
                and set(dependencies) != set(expected_dependency_paths[kind]),
            ]
        ):
            raise ValueError(f"Public derived provenance is invalid: {archive_path}")
        assert isinstance(dependencies, dict)
        for dependency, dependency_record in dependencies.items():
            target_path = dependency_archive_path(str(dependency))
            dependency_hash, dependency_size = private_record(target_path)
            if (
                not isinstance(dependency_record, dict)
                or set(dependency_record) != {"sha256", "size_bytes"}
                or dependency_record.get("sha256") != dependency_hash
                or int(dependency_record.get("size_bytes", -1)) != dependency_size
            ):
                raise ValueError(f"Public derived dependency is invalid: {dependency}")

    def csv_rows(archive_path: str) -> list[dict[str, str]]:
        try:
            text = payloads[archive_path].decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Public derived CSV is not UTF-8: {archive_path}"
            ) from exc
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or len(reader.fieldnames) != len(
            set(reader.fieldnames)
        ):
            raise ValueError(f"Public derived CSV header is invalid: {archive_path}")
        rows = list(reader)
        if any(None in row for row in rows):
            raise ValueError(f"Public derived CSV rows are malformed: {archive_path}")
        return rows

    sensitivity_rows = csv_rows("manuscript_artifacts/sensitivity_results.csv")
    comparator_rows = csv_rows("manuscript_artifacts/comparator_results.csv")
    if [row.get("scenario_id") for row in sensitivity_rows] != list(
        REQUIRED_SENSITIVITY_SCENARIO_IDS
    ):
        raise ValueError("Public sensitivity result coverage is invalid")
    expected_comparator_roles = {
        "primary_seed_202604": "corrected_primary_generator",
        "marginal_comparator_seed_202604": "marginal_independent_generator",
    }
    if [row.get("scenario_id") for row in comparator_rows] != list(
        REQUIRED_COMPARATOR_SCENARIO_IDS
    ) or any(
        row.get("comparison_role")
        != expected_comparator_roles.get(str(row.get("scenario_id")))
        for row in comparator_rows
    ):
        raise ValueError("Public comparator result coverage is invalid")


def _validate_public_manuscript_sources_and_qa(
    *,
    payloads: dict[str, bytes],
    asset_manifest: dict[str, object],
    descriptors: dict[str, dict[str, object]],
    descriptors_by_source: dict[str, dict[str, object]],
    registry_by_source: dict[str, dict[str, object]],
    transform_by_path: dict[str, dict[str, object]],
    identity: dict[str, object],
    identity_record: dict[str, object],
    output_prefix: Path,
    support_by_kind: dict[str, set[str]],
    entries_by_type: dict[str, dict[str, dict[str, object]]],
    referenced: set[str],
) -> None:
    def descriptor_private(source_relative: str) -> tuple[str, int]:
        descriptor = descriptors_by_source.get(source_relative)
        if descriptor is None:
            raise ValueError(
                f"Public manuscript source is not described: {source_relative}"
            )
        transform = transform_by_path.get(str(descriptor["archive_path"]))
        if transform is None:
            raise ValueError(
                f"Public manuscript source is not transformed: {source_relative}"
            )
        return (
            str(transform.get("private_source_sha256", "")),
            int(transform.get("private_source_size_bytes", -1)),
        )

    def registry_private(source_relative: str) -> tuple[str, int, str]:
        record = registry_by_source.get(source_relative)
        if record is None:
            raise ValueError(
                f"Public release source is not registered: {source_relative}"
            )
        archive_path = str(record.get("archive_path", ""))
        transform = transform_by_path.get(archive_path)
        if transform is None:
            raise ValueError(
                f"Public release source is not transformed: {source_relative}"
            )
        return (
            str(transform.get("private_source_sha256", "")),
            int(transform.get("private_source_size_bytes", -1)),
            archive_path,
        )

    def require_json(name: str) -> dict[str, object]:
        parsed = _strict_json_loads(payloads[name], context=name)
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Public manuscript evidence must be a JSON object: {name}"
            )
        return parsed

    expected_sources = {
        "jdsa_manuscript_v11_final/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript_marked.tex",
        "jdsa_manuscript_v12_revision/references.bib",
        "jdsa_manuscript_v12_revision/sn-basic.bst",
        "jdsa_manuscript_v12_revision/sn-jnl.cls",
        "revision_response/response_to_reviewers.tex",
    }
    observed_sources = {
        str(descriptors[path]["source_project_relative"])
        for path in support_by_kind["manuscript_source"]
    }
    if not expected_sources.issubset(observed_sources):
        raise ValueError("Public release omits canonical manuscript sources")

    marked = asset_manifest.get("marked_source_provenance")
    if not isinstance(marked, dict) or set(marked) != {
        "generation_argv",
        "generator",
        "marked_source_project_relative",
        "marked_source_sha256",
        "revised_source_project_relative",
        "revised_source_sha256",
        "submitted_source_project_relative",
        "submitted_source_sha256",
    }:
        raise ValueError("Public marked-source provenance schema is invalid")
    marked_paths = {
        "submitted_source_project_relative": "jdsa_manuscript_v11_final/manuscript.tex",
        "revised_source_project_relative": "jdsa_manuscript_v12_revision/manuscript.tex",
        "marked_source_project_relative": "jdsa_manuscript_v12_revision/manuscript_marked.tex",
    }
    expected_latexdiff = [
        "latexdiff",
        "--no-label",
        marked_paths["submitted_source_project_relative"],
        marked_paths["revised_source_project_relative"],
        ">",
        marked_paths["marked_source_project_relative"],
    ]
    if (
        marked.get("generator") != "latexdiff"
        or marked.get("generation_argv") != expected_latexdiff
    ):
        raise ValueError(
            "Public marked manuscript lacks canonical latexdiff provenance"
        )
    for field, expected_path in marked_paths.items():
        hash_field = field.replace("project_relative", "sha256")
        source_hash, _ = descriptor_private(expected_path)
        if marked.get(field) != expected_path or marked.get(hash_field) != source_hash:
            raise ValueError("Public marked-source hash/path provenance is invalid")

    figure_paths = {
        str(entry["latex_path"]) for entry in entries_by_type["figure"].values()
    }
    table_paths = {
        str(entry["latex_path"]) for entry in entries_by_type["table"].values()
    }
    declared_labels = {
        str(entry["manuscript_label"])
        for entry in [
            *entries_by_type["figure"].values(),
            *entries_by_type["table"].values(),
        ]
    }

    def source_text(source_relative: str) -> str:
        descriptor = descriptors_by_source.get(source_relative)
        if descriptor is None:
            raise ValueError(
                f"Public TeX dependency is not described: {source_relative}"
            )
        try:
            return payloads[str(descriptor["archive_path"])].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Public TeX dependency is not UTF-8: {source_relative}"
            ) from exc

    def tex_closure(
        root: str,
        text: str,
        visited: set[str],
        graphics: set[str],
        labels: set[str],
    ) -> set[str]:
        if root in visited:
            return set()
        visited.add(root)
        text = _tex_without_comments(text)
        labels.update(re.findall(r"\\label\s*\{([^}]+)\}", text))
        root_descriptor = descriptors_by_source.get(root)
        if (
            root_descriptor is not None
            and root_descriptor.get("artifact_kind") == "manuscript_source"
            and re.search(r"\\begin\s*\{(?:tabular\*?|tabularx|longtable)\}", text)
        ):
            raise ValueError(
                f"Public manuscript source contains an inline table: {root}"
            )
        resolved: set[str] = set()
        for raw_name in re.findall(r"\\(?:input|include)\s*\{([^}]+)\}", text):
            dependency = _tex_local_archive_path(root, raw_name, default_suffix=".tex")
            descriptor = descriptors_by_source.get(dependency)
            if descriptor is None or descriptor.get("artifact_kind") not in {
                "manuscript_source",
                "table_tex",
            }:
                raise ValueError(f"Public TeX input is missing: {dependency}")
            resolved.add(dependency)
            resolved.update(
                tex_closure(
                    dependency,
                    source_text(dependency),
                    visited,
                    graphics,
                    labels,
                )
            )
        for raw_name in re.findall(
            r"\\includegraphics(?:\[[^\]]*\])?\s*\{([^}]+)\}", text
        ):
            dependency = _tex_local_archive_path(root, raw_name, default_suffix=None)
            descriptor = descriptors_by_source.get(dependency)
            if descriptor is None or descriptor.get("artifact_kind") not in {
                "figure_pdf",
                "figure_png",
            }:
                raise ValueError(f"Public TeX graphic is missing: {dependency}")
            graphics.add(dependency)
        bibliography_dependencies: list[tuple[str, str | None]] = []
        for raw_group in re.findall(r"\\bibliography\s*\{([^}]+)\}", text):
            bibliography_dependencies.extend(
                (raw_name.strip(), ".bib") for raw_name in raw_group.split(",")
            )
        bibliography_dependencies.extend(
            (raw_name.strip(), None)
            for raw_name in re.findall(
                r"\\addbibresource(?:\[[^\]]*\])?\s*\{([^}]+)\}", text
            )
        )
        for raw_name, suffix in bibliography_dependencies:
            dependency = _tex_local_archive_path(root, raw_name, default_suffix=suffix)
            descriptor = descriptors_by_source.get(dependency)
            if (
                descriptor is None
                or descriptor.get("artifact_kind") != "manuscript_source"
            ):
                raise ValueError(f"Public bibliography input is missing: {dependency}")
            resolved.add(dependency)
        for command, suffix in [
            ("documentclass", ".cls"),
            ("bibliographystyle", ".bst"),
        ]:
            for raw_name in re.findall(
                rf"\\{command}(?:\[[^]]*\])?\s*\{{([^}}]+)\}}", text
            ):
                dependency = _tex_local_archive_path(
                    root, raw_name, default_suffix=suffix
                )
                descriptor = descriptors_by_source.get(dependency)
                required_local = raw_name.strip() in {"sn-jnl", "sn-basic"}
                if required_local and (
                    descriptor is None
                    or descriptor.get("artifact_kind") != "manuscript_source"
                ):
                    raise ValueError(
                        f"Public required journal TeX input is missing: {dependency}"
                    )
                if descriptor is not None:
                    if descriptor.get("artifact_kind") != "manuscript_source":
                        raise ValueError(
                            f"Public local TeX input has the wrong kind: {dependency}"
                        )
                    resolved.add(dependency)
        for raw_group in re.findall(
            r"\\(?:usepackage|RequirePackage)(?:\[[^\]]*\])?\s*\{([^}]+)\}",
            text,
        ):
            for raw_name in raw_group.split(","):
                dependency = _tex_local_archive_path(
                    root, raw_name, default_suffix=".sty"
                )
                descriptor = descriptors_by_source.get(dependency)
                explicitly_local = (
                    "/" in raw_name
                    or raw_name.strip().endswith(".sty")
                    or descriptor is not None
                )
                if explicitly_local and (
                    descriptor is None
                    or descriptor.get("artifact_kind") != "manuscript_source"
                ):
                    raise ValueError(
                        f"Public local TeX package is missing: {dependency}"
                    )
                if descriptor is not None:
                    resolved.add(dependency)
        return resolved

    resolved_manuscript_sources = {
        "jdsa_manuscript_v11_final/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript_marked.tex",
        "revision_response/response_to_reviewers.tex",
    }
    for relative in [
        "jdsa_manuscript_v12_revision/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript_marked.tex",
    ]:
        raw_text = source_text(relative)
        uncommented = _tex_without_comments(raw_text)
        if re.search(r"(?i)\b(?:TODO|PENDING|PLACEHOLDER|TBD)\b|\?\?", uncommented):
            raise ValueError(
                f"Public manuscript retains an unresolved marker: {relative}"
            )
        if relative.endswith("/manuscript.tex") and re.search(
            r"\\(?:DIF(?:add|del)(?:begin|end)?(?:FL)?|added|deleted)\b",
            uncommented,
        ):
            raise ValueError("Public clean manuscript contains tracked-change markup")
        if relative.endswith("manuscript_marked.tex") and not re.search(
            r"\\DIF(?:add|del)(?:begin|end)?(?:FL)?\b", uncommented
        ):
            raise ValueError("Public marked manuscript contains no latexdiff markup")
        effective = (
            _without_latexdiff_deletions(uncommented)
            if relative.endswith("manuscript_marked.tex")
            else uncommented
        )
        graphics: set[str] = set()
        labels: set[str] = set()
        closure = tex_closure(relative, effective, set(), graphics, labels)
        expected_graphics = {
            (Path(relative).parent / path).as_posix() for path in figure_paths
        }
        if graphics != expected_graphics:
            raise ValueError("Public manuscript figure includes are not canonical")
        resolved_manuscript_sources.update(closure)
        generated_tables = {
            Path(path).relative_to("jdsa_manuscript_v12_revision").as_posix()
            for path in closure
            if descriptors_by_source[path].get("artifact_kind") == "table_tex"
        }
        if generated_tables != table_paths:
            raise ValueError("Public manuscript table includes are not canonical")
        if not declared_labels.issubset(labels):
            raise ValueError("Public manuscript omits canonical figure/table labels")
    response_relative = "revision_response/response_to_reviewers.tex"
    response_text = _tex_without_comments(source_text(response_relative))
    if re.search(r"(?i)\b(?:TODO|PENDING|PLACEHOLDER|TBD)\b|\?\?", response_text):
        raise ValueError("Public reviewer response retains an unresolved marker")
    response_graphics: set[str] = set()
    response_labels: set[str] = set()
    resolved_manuscript_sources.update(
        tex_closure(
            response_relative,
            response_text,
            set(),
            response_graphics,
            response_labels,
        )
    )
    resolved_support_sources = {
        path
        for path in resolved_manuscript_sources
        if descriptors_by_source[path].get("artifact_kind") == "manuscript_source"
    }
    if resolved_support_sources != observed_sources:
        raise ValueError(
            "Public manuscript source set is not its exact TeX/provenance closure"
        )
    referenced.update(
        str(descriptors_by_source[path]["archive_path"])
        for path in resolved_support_sources
    )

    def single_schema(
        paths: set[str], schema: str, label: str
    ) -> tuple[str, dict[str, object]]:
        matches: list[tuple[str, dict[str, object]]] = []
        for path in paths:
            if Path(path).suffix.lower() != ".json":
                continue
            payload = require_json(path)
            if payload.get("schema_version") == schema:
                matches.append((path, payload))
        if len(matches) != 1:
            raise ValueError(f"Public release lacks one canonical {label} report")
        return matches[0]

    test_path, test_report = single_schema(
        support_by_kind["test_evidence"],
        "revision-test-evidence-v1",
        "test-evidence",
    )
    qa_path, qa_report = single_schema(
        support_by_kind["pdf_qa_report"],
        "pdf-qa-v1",
        "PDF-QA",
    )
    if (
        descriptors[test_path].get("artifact_kind") != "test_evidence"
        or descriptors[qa_path].get("artifact_kind") != "pdf_qa_report"
    ):
        raise ValueError("Public evidence report roots have the wrong artifact kind")
    referenced_test_sources = {str(descriptors[test_path]["source_project_relative"])}
    referenced_qa_sources = {str(descriptors[qa_path]["source_project_relative"])}

    marked_source_paths = sorted(support_by_kind["manuscript_source"])
    expected_generation_base = [
        "python",
        "scripts/generate_v12_manuscript_assets.py",
        "--project-root",
        ".",
        "--output-root",
        output_prefix.as_posix(),
        "--manuscript-dir",
        "jdsa_manuscript_v12_revision",
        "--overwrite",
    ]
    for flag, paths in [
        ("--manuscript-source", marked_source_paths),
        ("--test-evidence", [test_path]),
        ("--pdf-qa-report", [qa_path]),
    ]:
        for archive_path in paths:
            expected_generation_base.extend(
                [flag, str(descriptors[archive_path]["source_project_relative"])]
            )
    for flag, field in [
        ("--submitted-source", "submitted_source_project_relative"),
        ("--revised-source", "revised_source_project_relative"),
        ("--marked-source", "marked_source_project_relative"),
    ]:
        expected_generation_base.extend([flag, str(marked[field])])
    for entry_type, selector in [("figure", "--figure-id"), ("table", "--table-id")]:
        for identifier, entry in entries_by_type[entry_type].items():
            if entry.get("generation_argv") != [
                *expected_generation_base,
                selector,
                identifier,
            ]:
                raise ValueError(
                    "Public manuscript asset generation argv is not canonical"
                )
    script_hash, _ = descriptor_private("scripts/generate_v12_manuscript_assets.py")
    input_hashes = identity.get("input_file_sha256")
    if (
        not isinstance(input_hashes, dict)
        or input_hashes.get("scripts/generate_v12_manuscript_assets.py") != script_hash
    ):
        raise ValueError(
            "Public generator script is not bound to the execution identity"
        )

    identity_transform = transform_by_path.get(
        str(identity_record.get("archive_path", ""))
    )
    if identity_transform is None:
        raise ValueError("Public execution identity lacks transform provenance")

    def validate_identity_binding(binding: object, label: str) -> None:
        if not isinstance(binding, dict) or set(binding) != {
            "fingerprint_sha256",
            "git_commit",
            "git_tree",
            "project_relative",
            "sha256",
            "size_bytes",
        }:
            raise ValueError(f"Public {label} execution-identity binding is malformed")
        if any(
            [
                binding.get("project_relative")
                != identity_record.get("source_project_relative"),
                binding.get("sha256")
                != identity_transform.get("private_source_sha256"),
                int(binding.get("size_bytes", -1))
                != int(identity_transform.get("private_source_size_bytes", -2)),
                binding.get("fingerprint_sha256") != identity.get("fingerprint_sha256"),
                binding.get("git_commit") != identity.get("git_commit"),
                binding.get("git_tree") != identity.get("git_tree"),
            ]
        ):
            raise ValueError(f"Public {label} execution-identity binding is invalid")

    validate_identity_binding(test_report.get("execution_identity"), "test evidence")
    expected_environment = {
        "LANG": "C",
        "LC_ALL": "C",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONPATH": "",
        "PYTHONUTF8": "1",
        "PYTEST_ADDOPTS": "",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_PLUGINS": "",
        "TZ": "UTC",
    }
    required_command_names = [
        "full_pytest_suite",
        "repository_quality_checks",
        "ruff_static_checks",
        "compile_clean_manuscript",
        "compile_marked_manuscript",
        "compile_reviewer_response",
    ]
    if any(
        [
            test_report.get("status") != "PASS",
            test_report.get("collection_complete") is not True,
            test_report.get("all_commands_succeeded") is not True,
            test_report.get("required_profile_shape_valid") is not True,
            test_report.get("compile_inputs_unchanged") is not True,
            test_report.get("evidence_profile") != "required_revision_checks",
            test_report.get("cwd") != "project://.",
            test_report.get("environment_overrides") != expected_environment,
            int(test_report.get("command_count", -1)) != len(required_command_names),
        ]
    ):
        raise ValueError(
            "Public test evidence lacks the exact passing execution profile"
        )
    test_tools = test_report.get("tool_versions")
    normalized_installed = {
        str(name).lower(): str(version)
        for name, version in dict(
            identity.get("installed_distribution_versions", {})
        ).items()
    }
    if (
        not isinstance(test_tools, dict)
        or set(test_tools) != {"python", "pytest", "ruff", "tectonic"}
        or test_tools.get("python") != identity.get("python_version")
        or test_tools.get("pytest") != normalized_installed.get("pytest")
        or test_tools.get("ruff") != normalized_installed.get("ruff")
        or not str(test_tools.get("tectonic", "")).strip()
        or str(test_tools.get("tectonic", "")).upper() == "UNAVAILABLE"
    ):
        raise ValueError("Public test evidence tool versions are invalid")

    compile_inputs: dict[str, dict[str, object]] = {}
    canonical_outputs = {value[0] for value in CANONICAL_MANUSCRIPT_PDFS.values()}
    for source_relative, descriptor in descriptors_by_source.items():
        relative = Path(source_relative)
        in_compile_tree = (
            relative.parts
            and relative.parts[0]
            in {"jdsa_manuscript_v12_revision", "revision_response"}
            and relative.suffix.lower() in MANUSCRIPT_COMPILE_INPUT_SUFFIXES
            and source_relative not in canonical_outputs
        ) or source_relative == "jdsa_manuscript_v11_final/manuscript.tex"
        if not in_compile_tree:
            continue
        transform_record = transform_by_path[str(descriptor["archive_path"])]
        compile_inputs[source_relative] = {
            "sha256": transform_record["private_source_sha256"],
            "size_bytes": transform_record["private_source_size_bytes"],
        }
    if test_report.get("compile_input_files") != compile_inputs or test_report.get(
        "compile_input_tree_sha256"
    ) != _manuscript_compile_input_tree_sha256(compile_inputs):
        raise ValueError("Public test evidence compile-input closure is invalid")

    commands = test_report.get("commands")
    if (
        not isinstance(commands, list)
        or [
            command.get("name") if isinstance(command, dict) else None
            for command in commands
        ]
        != required_command_names
    ):
        raise ValueError("Public test evidence command profile is invalid")
    canonical_pdf_records = {
        kind: next(
            record
            for record in registry_by_source.values()
            if record.get("artifact_kind") == kind
        )
        for kind in CANONICAL_MANUSCRIPT_PDFS
    }
    compile_pdf_kind = {
        "compile_clean_manuscript": "clean_manuscript_pdf",
        "compile_marked_manuscript": "marked_manuscript_pdf",
        "compile_reviewer_response": "reviewer_response_pdf",
    }
    compile_directory = {
        "compile_clean_manuscript": "clean_manuscript",
        "compile_marked_manuscript": "marked_manuscript",
        "compile_reviewer_response": "reviewer_response",
    }
    expected_argv = {
        "full_pytest_suite": ["python", "-m", "pytest", "-q"],
        "repository_quality_checks": ["python", "tests/run_quality_checks.py"],
        "ruff_static_checks": [
            "python",
            "-m",
            "ruff",
            "check",
            "src",
            "tests",
            "scripts",
        ],
    }
    for sequence, command in enumerate(commands, start=1):
        if not isinstance(command, dict):
            raise ValueError("Public test command record is malformed")
        name = str(command.get("name", ""))
        log_relative = str(command.get("log_project_relative", ""))
        log_descriptor = descriptors_by_source.get(log_relative)
        if (
            log_descriptor is None
            or log_descriptor.get("artifact_kind") != "test_evidence"
        ):
            raise ValueError(f"Public test log has the wrong artifact kind: {name}")
        referenced_test_sources.add(log_relative)
        log_hash, log_size = descriptor_private(log_relative)
        log_text = payloads[str(log_descriptor["archive_path"])].decode(
            "utf-8", errors="replace"
        )
        if any(
            [
                int(command.get("sequence", -1)) != sequence,
                int(command.get("exit_code", -1)) != 0,
                command.get("execution_error") is not None,
                command.get("status") != "PASS",
                command.get("semantic_status") != "PASS",
                command.get("log_sha256") != log_hash,
                int(command.get("log_size_bytes", -1)) != log_size,
            ]
        ):
            raise ValueError(f"Public test command evidence is invalid: {name}")
        argv = command.get("argv")
        outputs = command.get("produced_outputs")
        if name in expected_argv:
            pytest_match = re.search(r"(?:^|\s)(\d+) passed(?:,|\s|$)", log_text)
            semantic = {
                "full_pytest_suite": pytest_match is not None
                and int(pytest_match.group(1)) > 0
                and "deselected" not in log_text.lower()
                and "error during collection" not in log_text.lower()
                and "errors during collection" not in log_text.lower(),
                "repository_quality_checks": "quality checks passed"
                in log_text.lower(),
                "ruff_static_checks": "all checks passed" in log_text.lower(),
            }[name]
            if argv != expected_argv[name] or outputs != [] or not semantic:
                raise ValueError(f"Public test command is not substantive: {name}")
            continue
        tex_input = {
            "compile_clean_manuscript": "jdsa_manuscript_v12_revision/manuscript.tex",
            "compile_marked_manuscript": "jdsa_manuscript_v12_revision/manuscript_marked.tex",
            "compile_reviewer_response": "revision_response/response_to_reviewers.tex",
        }[name]
        if (
            not isinstance(argv, list)
            or len(argv) != 5
            or argv[:3] != ["tectonic", "--keep-logs", "--outdir"]
            or not re.fullmatch(
                r"(?:project|run)://.+/latex_compile/"
                + re.escape(compile_directory[name]),
                str(argv[3]),
            )
            or argv[4] != tex_input
            or not isinstance(outputs, list)
            or len(outputs) != 1
        ):
            raise ValueError(f"Public manuscript compile command is invalid: {name}")
        output = outputs[0]
        if not isinstance(output, dict):
            raise ValueError(f"Public manuscript compile output is invalid: {name}")
        output_relative = str(output.get("project_relative", ""))
        output_descriptor = descriptors_by_source.get(output_relative)
        if (
            output_descriptor is None
            or output_descriptor.get("artifact_kind") != "test_evidence"
        ):
            raise ValueError(f"Public compiled PDF has the wrong artifact kind: {name}")
        referenced_test_sources.add(output_relative)
        output_hash, output_size = descriptor_private(output_relative)
        try:
            output_page_count = len(
                PdfReader(
                    io.BytesIO(payloads[str(output_descriptor["archive_path"])]),
                    strict=True,
                ).pages
            )
        except Exception as exc:
            raise ValueError(f"Public compiled PDF is unreadable: {name}") from exc
        canonical_record = canonical_pdf_records[compile_pdf_kind[name]]
        canonical_hash, canonical_size, _ = registry_private(
            str(canonical_record["source_project_relative"])
        )
        if any(
            [
                output.get("sha256") != output_hash,
                int(output.get("size_bytes", -1)) != output_size,
                output_hash != canonical_hash,
                output_size != canonical_size,
                int(output.get("page_count", -1)) != output_page_count,
                output_page_count <= 0,
            ]
        ):
            raise ValueError(f"Public manuscript compile output is stale: {name}")

    declared_test_sources = {
        str(descriptors[path]["source_project_relative"])
        for path in support_by_kind["test_evidence"]
    }
    if referenced_test_sources != declared_test_sources:
        raise ValueError("Public test-evidence set is not its exact report closure")
    referenced.update(
        str(descriptors_by_source[path]["archive_path"])
        for path in referenced_test_sources
    )

    validate_identity_binding(qa_report.get("execution_identity"), "PDF-QA")
    qa_toolchain = qa_report.get("toolchain")
    if (
        not isinstance(qa_toolchain, dict)
        or set(qa_toolchain)
        != {
            "pdfinfo_executable",
            "pdfinfo_version",
            "pdftoppm_executable",
            "pdftoppm_version",
            "pypdf_version",
        }
        or qa_toolchain.get("pdfinfo_executable") != "pdfinfo"
        or qa_toolchain.get("pdftoppm_executable") != "pdftoppm"
        or qa_toolchain.get("pypdf_version")
        != dict(identity.get("dependency_versions", {})).get("pypdf")
        or any(
            not str(qa_toolchain.get(field, "")).strip()
            or str(qa_toolchain.get(field, "")).upper() == "UNAVAILABLE"
            for field in ["pdfinfo_version", "pdftoppm_version"]
        )
    ):
        raise ValueError("Public PDF-QA toolchain provenance is invalid")
    if any(
        [
            qa_report.get("status") != "PASS",
            qa_report.get("collection_complete") is not True,
            qa_report.get("every_page_rendered") is not True,
            qa_report.get("every_page_rendered_and_inspected") is not True,
            qa_report.get("inspection_claim_basis")
            != "external explicit attestation; this script performs no visual inspection",
            not isinstance(qa_report.get("dpi"), int),
            int(qa_report.get("dpi", 0)) <= 0,
        ]
    ):
        raise ValueError("Public PDF-QA report is incomplete")
    attestation_relative = str(
        qa_report.get("inspection_attestation_project_relative", "")
    )
    attestation_descriptor = descriptors_by_source.get(attestation_relative)
    if (
        attestation_descriptor is None
        or attestation_descriptor.get("artifact_kind") != "pdf_qa_report"
    ):
        raise ValueError("Public PDF-QA attestation has the wrong artifact kind")
    referenced_qa_sources.add(attestation_relative)
    attestation_hash, attestation_size = descriptor_private(attestation_relative)
    if any(
        [
            qa_report.get("inspection_attestation_sha256") != attestation_hash,
            int(qa_report.get("inspection_attestation_size_bytes", -1))
            != attestation_size,
        ]
    ):
        raise ValueError("Public PDF-QA attestation provenance is invalid")
    attestation = require_json(str(attestation_descriptor["archive_path"]))
    inspected_pages = attestation.get("inspected_pages")
    if attestation.get(
        "schema_version"
    ) != "pdf-visual-inspection-attestation-v1" or not isinstance(
        inspected_pages, list
    ):
        raise ValueError("Public PDF-QA attestation schema is invalid")

    raw_pdfs = qa_report.get("pdfs")
    if not isinstance(raw_pdfs, list) or len(raw_pdfs) != len(
        CANONICAL_MANUSCRIPT_PDFS
    ):
        raise ValueError("Public PDF-QA report lacks canonical PDF coverage")
    expected_attestation: list[dict[str, object]] = []
    observed_pdf_sources: set[str] = set()
    kind_by_source = {
        source: kind for kind, (source, _) in CANONICAL_MANUSCRIPT_PDFS.items()
    }
    for pdf_record in raw_pdfs:
        if not isinstance(pdf_record, dict):
            raise ValueError("Public PDF-QA PDF record is malformed")
        source_relative = str(pdf_record.get("source_project_relative", ""))
        kind = kind_by_source.get(source_relative)
        if kind is None or source_relative in observed_pdf_sources:
            raise ValueError("Public PDF-QA PDF identity is invalid")
        observed_pdf_sources.add(source_relative)
        pdf_hash, pdf_size, pdf_archive_path = registry_private(source_relative)
        try:
            page_count = len(
                PdfReader(io.BytesIO(payloads[pdf_archive_path]), strict=True).pages
            )
        except Exception as exc:
            raise ValueError(
                f"Public canonical PDF is unreadable: {source_relative}"
            ) from exc
        pages = pdf_record.get("rendered_pages")
        if any(
            [
                pdf_record.get("sha256") != pdf_hash,
                int(pdf_record.get("size_bytes", -1)) != pdf_size,
                int(pdf_record.get("page_count", -1)) != page_count,
                int(pdf_record.get("pypdf_page_count", -1)) != page_count,
                int(pdf_record.get("pdfinfo_page_count", -1)) != page_count,
                page_count <= 0,
                pdf_record.get("errors") != [],
                pdf_record.get("every_page_rendered_and_inspected") is not True,
                not isinstance(pages, list),
                isinstance(pages, list) and len(pages) != page_count,
            ]
        ):
            raise ValueError(f"Public PDF-QA record is invalid: {source_relative}")
        for page_number, page in enumerate(pages, start=1):
            if not isinstance(page, dict):
                raise ValueError("Public PDF-QA page record is malformed")
            render_relative = str(page.get("render_project_relative", ""))
            render_descriptor = descriptors_by_source.get(render_relative)
            if (
                render_descriptor is None
                or render_descriptor.get("artifact_kind") != "pdf_qa_report"
            ):
                raise ValueError("Public PDF-QA render has the wrong artifact kind")
            referenced_qa_sources.add(render_relative)
            render_hash, render_size = descriptor_private(render_relative)
            render_payload = payloads[str(render_descriptor["archive_path"])]
            if len(render_payload) < 24 or not render_payload.startswith(
                b"\x89PNG\r\n\x1a\n"
            ):
                raise ValueError("Public PDF-QA render is not a PNG")
            render_width, render_height = struct.unpack(">II", render_payload[16:24])
            expected_key = (
                f"{source_relative}#page={page_number}#render_sha256={render_hash}"
            )
            if any(
                [
                    int(page.get("page_number", -1)) != page_number,
                    page.get("render_sha256") != render_hash,
                    int(page.get("render_size_bytes", -1)) != render_size,
                    int(page.get("width_pixels", 0)) != render_width,
                    int(page.get("height_pixels", 0)) != render_height,
                    page.get("inspection_key") != expected_key,
                    page.get("inspected") is not True,
                ]
            ):
                raise ValueError("Public PDF-QA rendered-page provenance is invalid")
            expected_attestation.append(
                {
                    "source_project_relative": source_relative,
                    "page_number": page_number,
                    "render_sha256": render_hash,
                }
            )
    if (
        observed_pdf_sources != set(kind_by_source)
        or inspected_pages != expected_attestation
    ):
        raise ValueError(
            "Public PDF-QA attestation does not cover every canonical page"
        )
    declared_qa_sources = {
        str(descriptors[path]["source_project_relative"])
        for path in support_by_kind["pdf_qa_report"]
    }
    if referenced_qa_sources != declared_qa_sources:
        raise ValueError("Public PDF-QA set is not its exact report closure")
    referenced.update(
        str(descriptors_by_source[path]["archive_path"])
        for path in referenced_qa_sources
    )


def validate_manuscript_release_archive(path: str | Path) -> dict[str, object]:
    """Require the generic archive contract plus the complete v12 manuscript profile."""

    validation = validate_release_archive(path)
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        released_payloads = {name: archive.read(name) for name in names}
        registry_name = "provenance/artifact_registry.json"
        if registry_name not in names:
            raise ValueError(
                "Manuscript release is missing the public artifact registry"
            )
        manifest = _strict_json_loads(
            archive.read("release_manifest.json"),
            context="release_manifest.json",
        )
        registry = _strict_json_loads(
            archive.read(registry_name),
            context=registry_name,
        )
    if not isinstance(manifest, dict) or not isinstance(registry, dict):
        raise ValueError("Manuscript release metadata/registry must be objects")
    metadata = manifest.get("metadata")
    raw_artifacts = registry.get("artifacts")
    if not isinstance(metadata, dict) or not isinstance(raw_artifacts, list):
        raise ValueError(
            "Manuscript release lacks complete metadata or artifact records"
        )
    if any(
        [
            metadata.get("revision_id") != manifest.get("release_id"),
            metadata.get("required_scenario_ids") != list(REQUIRED_V12_SCENARIO_IDS),
            metadata.get("all_required_scenarios_complete") is not True,
            metadata.get("raw_patient_or_claim_level_tables_included") is not False,
            not re.fullmatch(r"[0-9a-f]{40}", str(metadata.get("code_commit", ""))),
            not re.fullmatch(
                r"[0-9a-f]{64}",
                str(metadata.get("execution_fingerprint_sha256", "")),
            ),
        ]
    ):
        raise ValueError(
            "Manuscript release metadata does not assert the complete v12 run"
        )
    run_ids = metadata.get("run_ids")
    if not isinstance(run_ids, dict) or set(run_ids) != set(REQUIRED_V12_SCENARIO_IDS):
        raise ValueError(
            "Manuscript release metadata lacks exact scenario run-ID coverage"
        )
    kinds: set[str] = set()
    scenario_coverage = {kind: set() for kind in SCENARIO_COVERAGE_ARTIFACT_KINDS}
    canonical_pdf_counts = {kind: 0 for kind in CANONICAL_MANUSCRIPT_PDFS}
    for artifact in raw_artifacts:
        if not isinstance(artifact, dict):
            raise ValueError("Manuscript public artifact records must be mappings")
        kind = str(artifact.get("artifact_kind", ""))
        kinds.add(kind)
        if kind in scenario_coverage:
            scenario_coverage[kind].add(str(artifact.get("scenario_id", "")))
        if kind in canonical_pdf_counts:
            canonical_pdf_counts[kind] += 1
    if kinds != REQUIRED_MANUSCRIPT_ARTIFACT_KINDS:
        raise ValueError(
            "Manuscript public registry lacks exact required evidence-kind coverage"
        )
    incomplete = {
        kind: sorted(set(REQUIRED_V12_SCENARIO_IDS) - scenario_ids)
        for kind, scenario_ids in scenario_coverage.items()
        if scenario_ids != set(REQUIRED_V12_SCENARIO_IDS)
    }
    if incomplete:
        raise ValueError(
            f"Manuscript public registry lacks exact per-scenario coverage: {incomplete}"
        )
    if any(count != 1 for count in canonical_pdf_counts.values()):
        raise ValueError(
            "Manuscript public registry lacks exactly one canonical PDF per kind"
        )
    _validate_public_manuscript_payloads(released_payloads)
    validation["manuscript_profile_status"] = "PASS"
    validation["manuscript_semantic_evidence_status"] = "PASS"
    return validation


def _normalize_public_path_roots(
    roots: dict[str, str | Path],
) -> list[tuple[str, Path]]:
    normalized: list[tuple[str, Path]] = []
    for scheme, raw_root in roots.items():
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", str(scheme)):
            raise ValueError(f"Invalid public path-root scheme: {scheme!r}")
        root = Path(raw_root).resolve()
        normalized.append((str(scheme), root))
    normalized.sort(key=lambda item: len(str(item[1])), reverse=True)
    return normalized


def _nested_source_locator(base: str, relative: str) -> str:
    if not base:
        return ""
    return f"{base.rstrip('/')}/{relative.lstrip('/')}"


def _absolute_local_path_match(value: str) -> re.Match[str] | None:
    without_uri_authorities = PUBLIC_URI_AUTHORITY_PATTERN.sub("", value)
    first_line, separator, remainder = without_uri_authorities.partition("\n")
    if first_line == _PORTABLE_PYTHON_SHEBANG:
        without_uri_authorities = remainder if separator else ""
    return ABSOLUTE_LOCAL_PATH_PATTERN.search(without_uri_authorities)


def _strict_json_loads(
    payload: bytes,
    *,
    context: str,
    allow_nonfinite: bool = False,
    nonfinite_counter: list[int] | None = None,
) -> object:
    def object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key in {context}: {key}")
            result[key] = value
        return result

    def parse_constant(value: str) -> None:
        if not allow_nonfinite:
            raise ValueError(f"Non-finite JSON constant in {context}: {value}")
        if nonfinite_counter is not None:
            nonfinite_counter[0] += 1
        return None

    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=object_pairs,
            parse_constant=parse_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid UTF-8 JSON in {context}") from exc


def _strict_json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _rewrite_public_paths(
    value: str,
    path_roots: list[tuple[str, Path]],
    stats: dict[str, int],
) -> str:
    rewritten = value
    for scheme, root in path_roots:
        root_text = str(root)
        prefix_pattern = re.compile(rf"(?<![A-Za-z0-9_.-]){re.escape(root_text)}[\\/]")
        rewritten, prefix_count = prefix_pattern.subn(f"{scheme}://", rewritten)
        exact_pattern = re.compile(
            rf"(?<![A-Za-z0-9_.-]){re.escape(root_text)}(?![A-Za-z0-9_./-])"
        )
        rewritten, exact_count = exact_pattern.subn(f"{scheme}://.", rewritten)
        stats["absolute_paths_projected"] += prefix_count + exact_count
    if _absolute_local_path_match(rewritten):
        raise ValueError(
            "Public projection found an absolute local path outside declared roots"
        )
    return rewritten


def _project_json_value(
    value: object,
    path_roots: list[tuple[str, Path]],
    stats: dict[str, int],
) -> object:
    if isinstance(value, dict):
        projected: dict[str, object] = {}
        for key, nested in value.items():
            if str(key).lower() in {"example_rows", "sample_rows", "row_examples"}:
                if nested not in (None, "", [], {}):
                    stats["row_exemplars_removed"] += 1
                projected[str(key)] = None
            else:
                projected[str(key)] = _project_json_value(nested, path_roots, stats)
        return projected
    if isinstance(value, list):
        return [_project_json_value(item, path_roots, stats) for item in value]
    if isinstance(value, str):
        return _rewrite_public_paths(value, path_roots, stats)
    return value


def _project_csv_bytes(
    payload: bytes,
    *,
    archive_path: str,
    path_roots: list[tuple[str, Path]],
    stats: dict[str, int],
) -> bytes:
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"CSV is not UTF-8: {archive_path}") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    fieldnames = reader.fieldnames
    if not fieldnames:
        raise ValueError(f"CSV has no header: {archive_path}")
    if len(fieldnames) != len(set(fieldnames)):
        raise ValueError(f"CSV has duplicate headers: {archive_path}")
    rows: list[dict[str, str]] = []
    for raw_row in reader:
        if None in raw_row:
            raise ValueError(f"CSV row has more fields than its header: {archive_path}")
        row: dict[str, str] = {}
        for field in fieldnames:
            raw_value = raw_row.get(field)
            value = "" if raw_value is None else str(raw_value)
            if field.strip().lower() in {"example_rows", "sample_rows", "row_examples"}:
                if value.strip() and value.strip().lower() not in {"nan", "null", "[]"}:
                    stats["row_exemplars_removed"] += 1
                row[field] = ""
            else:
                row[field] = _rewrite_public_paths(value, path_roots, stats)
        rows.append(row)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    stats["csv_canonicalized"] = 1
    return output.getvalue().encode("utf-8")


def _strip_png_metadata(payload: bytes, context: str) -> tuple[bytes, int]:
    """Canonicalize a renderable 8-bit RGB/RGBA PNG without ancillary chunks."""

    signature = b"\x89PNG\r\n\x1a\n"
    if not payload.startswith(signature):
        raise ValueError(f"Invalid PNG signature: {context}")
    offset = len(signature)
    chunks: list[bytes] = []
    removed = 0
    seen_ihdr = False
    seen_iend = False
    idat_payloads: list[bytes] = []
    width = height = channels = 0
    removable_ancillary = {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"}
    preserved_ancillary_lengths = {
        b"sRGB": 1,
        b"gAMA": 4,
        b"cHRM": 32,
        b"pHYs": 9,
        b"sBIT": None,
    }
    while offset < len(payload):
        if len(payload) - offset < 12:
            raise ValueError(f"Truncated PNG chunk header: {context}")
        length = struct.unpack(">I", payload[offset : offset + 4])[0]
        end = offset + 12 + length
        if end > len(payload):
            raise ValueError(f"Truncated PNG chunk payload: {context}")
        chunk_type = payload[offset + 4 : offset + 8]
        chunk_data = payload[offset + 8 : offset + 8 + length]
        declared_crc = struct.unpack(">I", payload[offset + 8 + length : end])[0]
        observed_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if declared_crc != observed_crc:
            raise ValueError(f"PNG chunk CRC mismatch: {context}")
        if not seen_ihdr:
            if chunk_type != b"IHDR" or length != 13:
                raise ValueError(f"PNG does not begin with a canonical IHDR: {context}")
            width, height, bit_depth, color_type, compression, filtering, interlace = (
                struct.unpack(">IIBBBBB", chunk_data)
            )
            if (
                width <= 0
                or height <= 0
                or width > 20_000
                or height > 20_000
                or bit_depth != 8
                or color_type not in {2, 6}
                or compression != 0
                or filtering != 0
                or interlace != 0
            ):
                raise ValueError(
                    f"PNG is not canonical 8-bit non-interlaced RGB/RGBA: {context}"
                )
            channels = 3 if color_type == 2 else 4
            seen_ihdr = True
        elif chunk_type == b"IHDR":
            raise ValueError(f"PNG repeats IHDR: {context}")
        if seen_iend:
            raise ValueError(f"PNG has data after IEND: {context}")
        if chunk_type == b"IEND":
            if length != 0:
                raise ValueError(f"PNG IEND is malformed: {context}")
            seen_iend = True
        is_ancillary = bool(chunk_type[0] & 0x20)
        if is_ancillary:
            expected_length = preserved_ancillary_lengths.get(chunk_type)
            if chunk_type in removable_ancillary:
                removed += 1
            elif chunk_type in preserved_ancillary_lengths:
                sbit_length_valid = chunk_type != b"sBIT" or length in {3, 4}
                fixed_length_valid = (
                    expected_length is None or length == expected_length
                )
                values_valid = (
                    all(0 < value <= 8 for value in chunk_data)
                    if chunk_type == b"sBIT"
                    else True
                )
                if not sbit_length_valid or not fixed_length_valid or not values_valid:
                    raise ValueError(f"PNG rendering metadata is malformed: {context}")
                if chunk_type == b"sRGB" and chunk_data[0] not in range(4):
                    raise ValueError(f"PNG sRGB rendering intent is invalid: {context}")
                if chunk_type == b"gAMA" and struct.unpack(">I", chunk_data)[0] == 0:
                    raise ValueError(f"PNG gamma is invalid: {context}")
                if chunk_type == b"cHRM":
                    chromaticities = struct.unpack(">IIIIIIII", chunk_data)
                    if any(
                        value <= 0 or value > 100_000 for value in chromaticities
                    ) or any(
                        chromaticities[index] + chromaticities[index + 1] > 100_000
                        for index in range(0, 8, 2)
                    ):
                        raise ValueError(f"PNG chromaticities are invalid: {context}")
                if chunk_type == b"pHYs":
                    x_density, y_density, unit = struct.unpack(">IIB", chunk_data)
                    if x_density == 0 or y_density == 0 or unit not in {0, 1}:
                        raise ValueError(
                            f"PNG physical resolution is invalid: {context}"
                        )
                decoded_metadata = chunk_data.decode("latin-1", errors="ignore")
                if _absolute_local_path_match(
                    decoded_metadata
                ) or ROW_IDENTIFIER_PATTERN.search(decoded_metadata):
                    raise ValueError(
                        f"PNG rendering metadata contains private content: {context}"
                    )
                chunks.append(payload[offset:end])
            else:
                raise ValueError(f"PNG contains unsupported ancillary data: {context}")
        elif chunk_type in {b"IHDR", b"IDAT", b"IEND"}:
            chunks.append(payload[offset:end])
            if chunk_type == b"IDAT":
                idat_payloads.append(chunk_data)
        else:
            raise ValueError(f"PNG contains an unsupported critical chunk: {context}")
        offset = end
    if not seen_ihdr or not seen_iend or not idat_payloads:
        raise ValueError(f"PNG lacks required terminal chunks: {context}")
    row_size = 1 + width * channels
    expected_size = height * row_size
    if expected_size > 512 * 1024 * 1024:
        raise ValueError(f"PNG decompressed image exceeds the safety limit: {context}")
    try:
        decompressor = zlib.decompressobj()
        pixels = decompressor.decompress(b"".join(idat_payloads), expected_size + 1)
    except zlib.error as exc:
        raise ValueError(f"PNG IDAT stream is not decompressible: {context}") from exc
    if (
        not decompressor.eof
        or decompressor.unused_data
        or decompressor.unconsumed_tail
        or len(pixels) != expected_size
        or any(pixels[row * row_size] not in range(5) for row in range(height))
    ):
        raise ValueError(
            f"PNG IDAT stream does not encode canonical scanlines: {context}"
        )
    return signature + b"".join(chunks), removed


def _public_projection_bytes(
    source: Path,
    archive_path: str,
    path_roots: list[tuple[str, Path]],
    *,
    payload: bytes | None = None,
) -> tuple[bytes, dict[str, int]]:
    if payload is None:
        payload = source.read_bytes()
    stats = {
        "absolute_paths_projected": 0,
        "row_exemplars_removed": 0,
        "nonfinite_json_values_replaced": 0,
        "csv_canonicalized": 0,
        "json_canonicalized": 0,
        "png_metadata_chunks_removed": 0,
    }
    suffix = source.suffix.lower()
    if suffix == ".json":
        counter = [0]
        parsed = _strict_json_loads(
            payload,
            context=archive_path,
            allow_nonfinite=archive_path.endswith("validation_report_v2.json"),
            nonfinite_counter=counter,
        )
        stats["nonfinite_json_values_replaced"] = counter[0]
        projected = _project_json_value(parsed, path_roots, stats)
        stats["json_canonicalized"] = 1
        result = _strict_json_bytes(projected)
    elif suffix == ".csv":
        result = _project_csv_bytes(
            payload,
            archive_path=archive_path,
            path_roots=path_roots,
            stats=stats,
        )
    elif suffix == ".png":
        result, removed = _strip_png_metadata(payload, archive_path)
        stats["png_metadata_chunks_removed"] = removed
    elif suffix in TEXT_CONTENT_SUFFIXES:
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Text release artifact is not UTF-8: {archive_path}"
            ) from exc
        result = _rewrite_public_paths(text, path_roots, stats).encode("utf-8")
    else:
        result = payload
    _assert_public_payload_safe(archive_path, result)
    return result, stats


def _write_public_projected_file(
    source: Path,
    destination: Path,
    archive_path: str,
    *,
    artifact_kind: str,
    source_locator: str,
    path_roots: list[tuple[str, Path]],
) -> dict[str, object]:
    before = source.stat()
    source_payload = source.read_bytes()
    after = source.stat()
    if (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    ) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ) or len(source_payload) != after.st_size:
        raise ValueError(f"Release source changed while it was being read: {source}")
    source_sha256 = hashlib.sha256(source_payload).hexdigest()
    try:
        public_bytes, transformations = _public_projection_bytes(
            source,
            archive_path,
            path_roots,
            payload=source_payload,
        )
    except ValueError as exc:
        raise ValueError(
            f"Public projection failed for {archive_path} from {source}: {exc}"
        ) from exc
    destination.write_bytes(public_bytes)
    locator = source_locator
    if not locator:
        for scheme, root in path_roots:
            try:
                relative = source.resolve().relative_to(root)
            except ValueError:
                continue
            locator = f"{scheme}://{relative.as_posix()}"
            break
    if not locator:
        locator = f"content-sha256://{source_sha256}"
    if _absolute_local_path_match(locator):
        raise ValueError(f"Public source locator leaks a local path: {archive_path}")
    return {
        "archive_path": archive_path,
        "artifact_kind": artifact_kind,
        "source_locator": locator,
        "private_source_sha256": source_sha256,
        "private_source_size_bytes": len(source_payload),
        "public_sha256": hashlib.sha256(public_bytes).hexdigest(),
        "public_size_bytes": len(public_bytes),
        "projection_id": PUBLIC_PROJECTION_ID,
        "transformations": transformations,
    }


def _assert_public_payload_safe(name: str, payload: bytes) -> None:
    suffix = Path(name).suffix.lower()
    if PRIVATE_KEY_HEADER_PATTERN.search(payload):
        raise ValueError(f"Release content contains private-key material: {name}")
    if suffix == ".png":
        sanitized, removed = _strip_png_metadata(payload, name)
        if removed or sanitized != payload:
            raise ValueError(f"Release PNG retains ancillary metadata: {name}")
    elif suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(payload), strict=True)
            if reader.is_encrypted or not reader.pages:
                raise ValueError("encrypted or page-empty PDF")
            root = reader.root_object
            names = root.get("/Names", {})
            if names and any(key in names for key in ["/EmbeddedFiles", "/JavaScript"]):
                raise ValueError("PDF contains embedded files or document JavaScript")
            if root.get("/AF"):
                raise ValueError("PDF contains catalog-associated files")
            if root.get("/AcroForm"):
                raise ValueError("PDF contains an interactive form")
            if root.get("/OpenAction") or root.get("/AA"):
                raise ValueError("PDF contains automatic document actions")
            extracted = [str(value) for value in (reader.metadata or {}).values()]
            binary_surfaces = [payload]
            metadata_stream = root.get("/Metadata")
            if metadata_stream is not None:
                metadata_object = metadata_stream.get_object()
                extracted.append(
                    metadata_object.get_data().decode("utf-8", errors="replace")
                )
            for page in reader.pages:
                if page.get("/AF") or page.get("/AA"):
                    raise ValueError(
                        "PDF page contains associated files or automatic actions"
                    )
                extracted.append(page.extract_text() or "")
                for annotation_reference in page.get("/Annots", []):
                    annotation = annotation_reference.get_object()
                    if annotation.get("/Subtype") == "/FileAttachment":
                        raise ValueError("PDF contains a file-attachment annotation")
                    action = annotation.get("/A")
                    if action is not None:
                        action = action.get_object()
                        if action.get("/S") in {"/JavaScript", "/Launch", "/GoToE"}:
                            raise ValueError("PDF contains an unsafe annotation action")
                        extracted.extend(str(value) for value in action.values())
            object_ids: set[tuple[int, int]] = {
                (int(object_id), int(generation))
                for generation, object_numbers in reader.xref.items()
                for object_id in object_numbers
            }
            object_ids.update((int(object_id), 0) for object_id in reader.xref_objStm)
            for object_id, generation in sorted(object_ids):
                pdf_object = reader.get_object(
                    IndirectObject(object_id, generation, reader)
                )
                if hasattr(pdf_object, "get_data"):
                    binary_surfaces.append(pdf_object.get_data())
        except Exception as exc:
            raise ValueError(f"Release PDF is not fully parseable: {name}") from exc
        searchable = "\n".join(extracted)
        if _absolute_local_path_match(searchable):
            raise ValueError(f"Release PDF contains an absolute local path: {name}")
        identifier = ROW_IDENTIFIER_PATTERN.search(searchable)
        if identifier:
            raise ValueError(
                f"Release PDF contains a row-level synthetic identifier in {name}: "
                f"{identifier.group(0)}"
            )
        for surface in binary_surfaces:
            if PRIVATE_KEY_HEADER_PATTERN.search(surface):
                raise ValueError(f"Release PDF contains private-key material: {name}")
            decoded_surface = surface.decode("latin-1", errors="ignore")
            if _absolute_local_path_match(decoded_surface):
                raise ValueError(
                    f"Release PDF contains a hidden absolute local path: {name}"
                )
            hidden_identifier = ROW_IDENTIFIER_PATTERN.search(decoded_surface)
            if hidden_identifier:
                raise ValueError(
                    f"Release PDF contains a hidden row-level identifier in {name}: "
                    f"{hidden_identifier.group(0)}"
                )
    elif suffix in TEXT_CONTENT_SUFFIXES:
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Release text is not UTF-8: {name}") from exc
        if _absolute_local_path_match(text):
            raise ValueError(f"Release content contains an absolute local path: {name}")
        identifier = ROW_IDENTIFIER_PATTERN.search(text)
        if identifier:
            raise ValueError(
                f"Release content contains a row-level synthetic identifier in {name}: "
                f"{identifier.group(0)}"
            )
        if suffix == ".json":
            _strict_json_loads(payload, context=name)
        elif suffix == ".csv":
            reader = csv.DictReader(io.StringIO(text, newline=""))
            if not reader.fieldnames or len(reader.fieldnames) != len(
                set(reader.fieldnames)
            ):
                raise ValueError(f"Release CSV has an invalid header: {name}")
            exemplar_fields = {
                field
                for field in reader.fieldnames
                if field.strip().lower()
                in {"example_rows", "sample_rows", "row_examples"}
            }
            for row in reader:
                if None in row:
                    raise ValueError(f"Release CSV row has an invalid width: {name}")
                if any(str(row.get(field, "")).strip() for field in exemplar_fields):
                    raise ValueError(f"Release CSV retains row exemplars: {name}")
    else:
        lowered = payload.lower()
        if any(
            token in lowered
            for token in [
                b"/" + b"users/",
                b"/" + b"home/",
                b"/" + b"private/var/folders/",
                b"file:" + b"//",
            ]
        ):
            raise ValueError(
                f"Binary release content contains a raw local-path token: {name}"
            )
        decoded = payload.decode("latin-1", errors="ignore")
        identifier = ROW_IDENTIFIER_PATTERN.search(decoded)
        if identifier:
            raise ValueError(
                f"Binary release content contains a raw row identifier in {name}: "
                f"{identifier.group(0)}"
            )


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    payload = _strict_json_loads(path.read_bytes(), context=str(path))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _external_tool_version(argv: list[str]) -> str:
    try:
        completed = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError:
        return "UNAVAILABLE"
    lines = (completed.stdout or completed.stderr).strip().splitlines()
    return lines[0] if completed.returncode == 0 and lines else "UNAVAILABLE"


def _validate_execution_identity(
    identity: dict[str, object],
    project_root: Path,
) -> None:
    if identity.get("schema_version") != "revision-execution-identity-v2":
        raise ValueError("Execution identity has an unsupported schema")
    unsigned = dict(identity)
    declared_fingerprint = str(unsigned.pop("fingerprint_sha256", ""))
    canonical = json.dumps(
        unsigned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if declared_fingerprint != hashlib.sha256(canonical).hexdigest():
        raise ValueError("Execution identity fingerprint does not recompute")
    if not re.fullmatch(
        r"[0-9a-f]{40}", str(identity.get("git_commit", ""))
    ) or not re.fullmatch(r"[0-9a-f]{40}", str(identity.get("git_tree", ""))):
        raise ValueError("Execution identity lacks exact Git commit/tree identifiers")
    if not str(identity.get("python_version", "")) or not str(
        identity.get("platform", "")
    ):
        raise ValueError("Execution identity lacks Python/platform provenance")
    dependencies = identity.get("dependency_versions")
    if not isinstance(
        dependencies, dict
    ) or not REQUIRED_EXPERIMENT_DEPENDENCIES.issubset(dependencies):
        raise ValueError(
            "Execution identity lacks required experiment dependency versions"
        )
    missing_backends = sorted(
        package
        for package in REQUIRED_EXPERIMENT_DEPENDENCIES
        if str(dependencies.get(package, "")) in {"", "NOT_INSTALLED"}
    )
    if missing_backends:
        raise ValueError(
            f"Execution identity has unavailable required dependencies: {missing_backends}"
        )
    input_hashes = identity.get("input_file_sha256")
    if not isinstance(input_hashes, dict):
        raise ValueError("Execution identity lacks input-file hashes")
    current_paths: set[Path] = set()
    for directory_name in ["src", "configs", "data", "scripts", "tests"]:
        directory = project_root / directory_name
        if directory.exists():
            current_paths.update(
                path
                for path in directory.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix.lower() not in {".pyc", ".pyo"}
                and path.name != ".DS_Store"
            )
    for relative in REQUIRED_DEPENDENCY_FILES:
        path = project_root / relative
        if path.is_file():
            current_paths.add(path)
    current_inputs = {
        path.relative_to(project_root).as_posix(): path for path in current_paths
    }
    required_inputs = {
        *(f"configs/{name}" for name in REQUIRED_V12_CONFIG_NAMES),
        *REQUIRED_DEPENDENCY_FILES,
    }
    missing_inputs = sorted(required_inputs - set(str(name) for name in input_hashes))
    if missing_inputs:
        raise ValueError(
            f"Execution identity lacks required release inputs: {missing_inputs}"
        )
    if set(input_hashes) != set(current_inputs):
        raise ValueError(
            "Current code/config/data/script input universe differs from the experiment identity"
        )
    mismatches = []
    for relative, path in sorted(current_inputs.items()):
        if not path.is_file() or input_hashes.get(relative) != _sha256(path):
            mismatches.append(relative)
    if mismatches:
        raise ValueError(
            "Current release configs/dependencies do not match the experiment identity: "
            f"{mismatches}"
        )
    revisions: list[str] = []
    for revision in ["HEAD", "HEAD^{tree}"]:
        result = subprocess.run(
            ["git", "rev-parse", revision],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or not result.stdout.strip():
            raise ValueError("Release project lacks a readable Git commit/tree")
        revisions.append(result.stdout.strip())
    if revisions != [identity["git_commit"], identity["git_tree"]]:
        raise ValueError("Current Git commit/tree differs from the experiment identity")
    status = subprocess.run(
        [
            "git",
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            "src",
            "configs",
            "data",
            "scripts",
            "tests",
            *sorted(REQUIRED_DEPENDENCY_FILES),
        ],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if status.returncode != 0 or status.stdout.strip():
        raise ValueError(
            "Current code/config/script/dependency scope is not clean and committed"
        )


def _observation_iso_date(value: object, context: str) -> date:
    if isinstance(value, date):
        value = value.isoformat()
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"Observation-window evidence has an invalid date: {context}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"Observation-window evidence has an invalid date: {context}"
        ) from exc


def _generation_window_from_yaml(payload: bytes, context: str) -> tuple[date, date]:
    try:
        parsed = yaml.safe_load(payload.decode("utf-8-sig"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(
            f"Observation-window generation config is unreadable: {context}"
        ) from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"Observation-window generation config is not a mapping: {context}"
        )
    start = _observation_iso_date(parsed.get("start_date"), f"{context}.start_date")
    end = _observation_iso_date(parsed.get("end_date"), f"{context}.end_date")
    if start > end:
        raise ValueError(
            f"Observation-window generation bounds are reversed: {context}"
        )
    return start, end


def _private_date_summaries(
    path: Path,
    specs: tuple[tuple[str, bool], ...],
    *,
    configured_start: pd.Timestamp | None = None,
    configured_end: pd.Timestamp | None = None,
) -> dict[str, dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    columns = tuple(column for column, _enforce_lower in specs)
    if not columns or len(columns) != len(set(columns)):
        raise ValueError(f"Observation-window source columns are invalid: {path}")
    minima: dict[str, pd.Timestamp | None] = {column: None for column in columns}
    maxima: dict[str, pd.Timestamp | None] = {column: None for column in columns}
    invalid_counts = {column: 0 for column in columns}
    outside_counts = {column: 0 for column in columns}
    row_count = 0
    try:
        chunks = pd.read_csv(
            path,
            usecols=list(columns),
            dtype={column: "string" for column in columns},
            chunksize=50_000,
            low_memory=False,
        )
        for frame in chunks:
            row_count += int(len(frame))
            for column, enforce_lower in specs:
                values = pd.to_datetime(
                    frame[column],
                    format="%Y-%m-%d",
                    errors="coerce",
                ).dt.normalize()
                invalid = values.isna()
                invalid_counts[column] += int(invalid.sum())
                valid = values.loc[~invalid]
                if not valid.empty:
                    chunk_min = pd.Timestamp(valid.min())
                    chunk_max = pd.Timestamp(valid.max())
                    if minima[column] is None or chunk_min < minima[column]:
                        minima[column] = chunk_min
                    if maxima[column] is None or chunk_max > maxima[column]:
                        maxima[column] = chunk_max
                if configured_start is not None and configured_end is not None:
                    outside = invalid | values.gt(configured_end)
                    if enforce_lower:
                        outside |= values.lt(configured_start)
                    outside_counts[column] += int(outside.sum())
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Observation-window source columns are unreadable: {path}"
        ) from exc
    if row_count == 0:
        raise ValueError(f"Observation-window source table is empty: {path}")
    return {
        column: {
            "minimum": minima[column],
            "maximum": maxima[column],
            "invalid_count": invalid_counts[column],
            "outside_count": outside_counts[column],
        }
        for column in columns
    }


def _private_date_bounds_from_summary(
    path: Path,
    column: str,
    summary: dict[str, dict[str, object]],
) -> tuple[str, str]:
    values = summary[column]
    minimum = values.get("minimum")
    maximum = values.get("maximum")
    if int(values.get("invalid_count", -1)) != 0 or minimum is None or maximum is None:
        raise ValueError(
            f"Observation-window source contains invalid dates: {path}:{column}"
        )
    return (
        pd.Timestamp(minimum).strftime("%Y-%m-%d"),
        pd.Timestamp(maximum).strftime("%Y-%m-%d"),
    )


def _private_observation_projection(
    scenario_dir: Path,
    configured_start: date,
    configured_end: date,
) -> dict[str, object]:
    generate = scenario_dir / "generate"
    clean_claims_path = generate / "claims.csv"
    clean_summary = _private_date_summaries(
        clean_claims_path,
        (("claim_date", True),),
    )
    clean_start, clean_end = _private_date_bounds_from_summary(
        clean_claims_path,
        "claim_date",
        clean_summary,
    )
    feature_path = scenario_dir / "features" / "feature_mart_claim_level.csv"
    feature_summary = _private_date_summaries(
        feature_path,
        (("claim_date", True),),
    )
    feature_start, feature_end = _private_date_bounds_from_summary(
        feature_path,
        "claim_date",
        feature_summary,
    )
    start_timestamp = pd.Timestamp(configured_start)
    end_timestamp = pd.Timestamp(configured_end)
    outside_counts: dict[str, int] = {}
    specs_by_table: dict[str, list[tuple[str, bool]]] = {}
    for table_name, column, enforce_lower in OBSERVATION_WINDOW_DATE_FIELDS:
        specs_by_table.setdefault(table_name, []).append((column, enforce_lower))
    final_start = ""
    final_end = ""
    for table_name, raw_specs in specs_by_table.items():
        table_path = generate / "fraud_injected" / f"{table_name}.csv"
        specs = tuple(raw_specs)
        summary = _private_date_summaries(
            table_path,
            specs,
            configured_start=start_timestamp,
            configured_end=end_timestamp,
        )
        for column, _enforce_lower in specs:
            outside_counts[f"{table_name}.{column}"] = int(
                summary[column]["outside_count"]
            )
        if table_name == "claims":
            final_start, final_end = _private_date_bounds_from_summary(
                table_path,
                "claim_date",
                summary,
            )
    if not final_start or not final_end:
        raise AssertionError("Observation-window claim-date projection is missing")
    return {
        "clean_observed_start_date": clean_start,
        "clean_observed_end_date": clean_end,
        "final_claim_date_min": final_start,
        "final_claim_date_max": final_end,
        "feature_mart_start_date": feature_start,
        "feature_mart_end_date": feature_end,
        "out_of_window_counts": outside_counts,
    }


def _validate_observation_window_evidence(
    *,
    scenario_id: str,
    configured_start: date,
    configured_end: date,
    prevalence: dict[str, object],
    split: dict[str, object],
    model_checkpoint: dict[str, object],
    readiness_checkpoint: dict[str, object],
    recomputed: dict[str, object] | None = None,
) -> None:
    def fail(detail: str) -> None:
        raise ValueError(
            f"Observation-window release evidence is invalid for {scenario_id}: {detail}"
        )

    audit = prevalence.get("observation_window_audit")
    expected_audit_fields = {
        "configured_start_date",
        "configured_end_date",
        "clean_observed_start_date",
        "clean_observed_end_date",
        "final_claim_date_min",
        "final_claim_date_max",
        "out_of_window_counts",
        "status",
        "boundary_semantics",
    }
    if not isinstance(audit, dict) or set(audit) != expected_audit_fields:
        fail("prevalence observation audit schema")
    assert isinstance(audit, dict)
    configured_start_text = configured_start.isoformat()
    configured_end_text = configured_end.isoformat()
    clean_start = _observation_iso_date(
        audit.get("clean_observed_start_date"),
        f"{scenario_id}.clean_observed_start_date",
    )
    clean_end = _observation_iso_date(
        audit.get("clean_observed_end_date"),
        f"{scenario_id}.clean_observed_end_date",
    )
    final_start = _observation_iso_date(
        audit.get("final_claim_date_min"),
        f"{scenario_id}.final_claim_date_min",
    )
    final_end = _observation_iso_date(
        audit.get("final_claim_date_max"),
        f"{scenario_id}.final_claim_date_max",
    )
    counts = audit.get("out_of_window_counts")
    if (
        audit.get("configured_start_date") != configured_start_text
        or audit.get("configured_end_date") != configured_end_text
        or clean_start < configured_start
        or clean_end != configured_end
        or final_start != clean_start
        or final_end != clean_end
        or final_start > final_end
        or audit.get("status") != "PASS"
        or audit.get("boundary_semantics") != OBSERVATION_WINDOW_BOUNDARY_SEMANTICS
        or not isinstance(counts, dict)
        or set(counts) != OBSERVATION_WINDOW_AUDIT_KEYS
        or any(type(value) is not int or value != 0 for value in counts.values())
    ):
        fail("prevalence observation audit values")

    boundaries = split.get("boundaries")
    expected_boundaries = {
        "train_end",
        "calibration_start",
        "calibration_end",
        "final_test_start",
        "final_test_end",
    }
    if not isinstance(boundaries, dict) or set(boundaries) != expected_boundaries:
        fail("frozen split boundary schema")
    assert isinstance(boundaries, dict)
    ordered_boundaries = [
        _observation_iso_date(boundaries.get(name), f"{scenario_id}.split.{name}")
        for name in (
            "train_end",
            "calibration_start",
            "calibration_end",
            "final_test_start",
            "final_test_end",
        )
    ]
    if (
        not all(
            earlier < later
            for earlier, later in zip(ordered_boundaries, ordered_boundaries[1:])
        )
        or ordered_boundaries[0] < clean_start
        or ordered_boundaries[-1] > configured_end
    ):
        fail("frozen split boundaries exceed or reverse the generation window")

    model_result = model_checkpoint.get("result")
    contract = (
        model_result.get("observation_window_contract")
        if isinstance(model_result, dict)
        else None
    )
    required_contract_fields = {
        "configured_start_date",
        "configured_end_date",
        "feature_mart_start_date",
        "feature_mart_end_date",
        "final_test_end_date",
        "status",
    }
    if not isinstance(contract, dict) or set(contract) != required_contract_fields:
        fail("model checkpoint observation contract schema")
    assert isinstance(contract, dict)
    feature_start = _observation_iso_date(
        contract.get("feature_mart_start_date"),
        f"{scenario_id}.feature_mart_start_date",
    )
    feature_end = _observation_iso_date(
        contract.get("feature_mart_end_date"),
        f"{scenario_id}.feature_mart_end_date",
    )
    contract_final_end = _observation_iso_date(
        contract.get("final_test_end_date"),
        f"{scenario_id}.final_test_end_date",
    )
    if (
        contract.get("configured_start_date") != configured_start_text
        or contract.get("configured_end_date") != configured_end_text
        or contract.get("status") != "PASS"
        or feature_start != clean_start
        or feature_end != clean_end
        or feature_end != configured_end
        or feature_start < configured_start
        or contract_final_end != ordered_boundaries[-1]
        or contract_final_end != feature_end
    ):
        fail("model, split, feature, and prevalence bounds do not reconcile")

    readiness_result = readiness_checkpoint.get("result")
    if (
        not isinstance(readiness_result, dict)
        or readiness_result.get("readiness_status") != "PASS"
        or readiness_result.get("mode") != "manuscript"
        or not isinstance(readiness_result.get("checks"), list)
    ):
        fail("readiness checkpoint is not a manuscript PASS")
    assert isinstance(readiness_result, dict)
    checks = readiness_result["checks"]
    targeted: dict[str, dict[str, object]] = {}
    ml_checks: list[dict[str, object]] = []
    for row in checks:
        if not isinstance(row, dict):
            fail("readiness checkpoint contains a malformed check")
        name = str(row.get("check", ""))
        if name in OBSERVATION_WINDOW_READINESS_CHECKS:
            if name in targeted:
                fail("readiness checkpoint repeats an observation check")
            targeted[name] = row
        if name.startswith("ml_final_test_within_observation_window:"):
            ml_checks.append(row)
    if set(targeted) != OBSERVATION_WINDOW_READINESS_CHECKS or len(ml_checks) != 1:
        fail("readiness checkpoint lacks exact observation-check coverage")
    for row in [*targeted.values(), *ml_checks]:
        if (
            row.get("status") != "PASS"
            or row.get("severity") != "critical"
            or type(row.get("rows_failed")) is not int
            or row.get("rows_failed") != 0
        ):
            fail("readiness observation check did not pass exactly")

    if recomputed is not None:
        expected_projection = {
            "clean_observed_start_date": clean_start.isoformat(),
            "clean_observed_end_date": clean_end.isoformat(),
            "final_claim_date_min": final_start.isoformat(),
            "final_claim_date_max": final_end.isoformat(),
            "feature_mart_start_date": feature_start.isoformat(),
            "feature_mart_end_date": feature_end.isoformat(),
            "out_of_window_counts": counts,
        }
        if recomputed != expected_projection:
            fail(
                "private row-level date recomputation disagrees with released evidence"
            )


def _validate_private_observation_window_evidence(scenario_dir: Path) -> None:
    config_path = scenario_dir / "generate" / "generation_config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(str(config_path))
    configured_start, configured_end = _generation_window_from_yaml(
        config_path.read_bytes(), str(config_path)
    )
    recomputed = _private_observation_projection(
        scenario_dir,
        configured_start,
        configured_end,
    )
    _validate_observation_window_evidence(
        scenario_id=scenario_dir.name,
        configured_start=configured_start,
        configured_end=configured_end,
        prevalence=_read_json(
            scenario_dir
            / "generate"
            / "fraud_injected"
            / "fraud_prevalence_reconciliation.json"
        ),
        split=_read_json(scenario_dir / "model" / "split_manifest.json"),
        model_checkpoint=_read_json(scenario_dir / "checkpoints" / "model.json"),
        readiness_checkpoint=_read_json(
            scenario_dir / "checkpoints" / "readiness.json"
        ),
        recomputed=recomputed,
    )


def _validate_release_scenario(scenario_dir: Path) -> None:
    completion_path = scenario_dir / "scenario_completion.json"
    completion = _read_json(completion_path)
    if completion.get("status") != "COMPLETE":
        raise ValueError(f"Scenario is not COMPLETE: {scenario_dir.name}")
    scenario_manifest = _read_json(scenario_dir / "scenario_manifest.json")
    scenario = scenario_manifest.get("scenario", {})
    if (
        not isinstance(scenario, dict)
        or str(scenario.get("scenario_id", "")) != scenario_dir.name
    ):
        raise ValueError(f"Scenario identity mismatch: {scenario_dir.name}")
    stages = completion.get("stages", [])
    checkpoint_hashes = completion.get("stage_checkpoint_sha256", {})
    required_stage_order = ["generate", "features", "model", "report", "readiness"]
    if stages != required_stage_order or not isinstance(checkpoint_hashes, dict):
        raise ValueError(
            f"Scenario completion lacks checkpoint evidence: {scenario_dir.name}"
        )
    if int(completion.get("stage_count", -1)) != len(stages):
        raise ValueError(
            f"Scenario completion stage count mismatch: {scenario_dir.name}"
        )
    for raw_stage in stages:
        stage = str(raw_stage)
        checkpoint_path = scenario_dir / "checkpoints" / f"{stage}.json"
        checkpoint = _read_json(checkpoint_path)
        if checkpoint.get("status") != "COMPLETE":
            raise ValueError(
                f"Scenario checkpoint is not COMPLETE: {scenario_dir.name}/{stage}"
            )
        if _sha256(checkpoint_path) != str(checkpoint_hashes.get(stage, "")):
            raise ValueError(
                f"Scenario checkpoint hash mismatch: {scenario_dir.name}/{stage}"
            )
        stage_dir = scenario_dir / stage
        if checkpoint.get("output_hashes") != _tree_hashes(stage_dir):
            raise ValueError(
                f"Scenario stage tree hash mismatch: {scenario_dir.name}/{stage}"
            )
    _validate_private_observation_window_evidence(scenario_dir)
    model_manifest_path = scenario_dir / "model" / "experiment_manifest.json"
    if not model_manifest_path.is_file():
        raise FileNotFoundError(str(model_manifest_path))
    model_manifest = _read_json(model_manifest_path)
    if model_manifest.get("protocol_version") != "v12_frozen_temporal":
        raise ValueError(
            f"Scenario does not use the required frozen v12 protocol: {scenario_dir.name}"
        )
    access_path = scenario_dir / "model" / "final_test_access.json"
    access = _read_json(access_path)
    if (
        int(access.get("access_limit", -1)) != 1
        or int(access.get("access_count", -1)) != 1
    ):
        raise ValueError(
            f"Final-test access count is not exactly one: {scenario_dir.name}"
        )
    if access.get("status") != "FINAL_TEST_EVALUATED_ONCE" or not str(
        access.get("evaluation_completed_at", "")
    ):
        raise ValueError(
            f"Final-test evaluation is not durably complete: {scenario_dir.name}"
        )
    if _sha256(access_path) != str(model_manifest.get("final_test_access_sha256", "")):
        raise ValueError(f"Final-test mirror hash mismatch: {scenario_dir.name}")
    ledger_path = Path(str(model_manifest.get("durable_final_test_ledger_file", "")))
    expected_ledger_path = (
        scenario_dir / "checkpoints" / "final_test_access.json"
    ).resolve()
    if ledger_path.resolve() != expected_ledger_path:
        raise ValueError(
            f"Durable final-test ledger path is not scenario-bound: {scenario_dir.name}"
        )
    if not ledger_path.is_file() or _sha256(ledger_path) != str(
        model_manifest.get("durable_final_test_ledger_sha256", "")
    ):
        raise ValueError(
            f"Durable final-test ledger hash mismatch: {scenario_dir.name}"
        )
    if _read_json(ledger_path) != access:
        raise ValueError(
            f"Durable final-test ledger and mirror differ: {scenario_dir.name}"
        )


def _scenario_artifact_is_run_bound(
    kind: str, source: Path, scenario_root: Path
) -> bool:
    relative = source.relative_to(scenario_root).as_posix()
    if relative not in REQUIRED_SCENARIO_ARTIFACT_PATHS.get(kind, set()):
        return False
    if relative in {"scenario_manifest.json", "scenario_completion.json"}:
        return True
    if relative == "checkpoints/final_test_access.json":
        model_manifest = _read_json(
            scenario_root / "model" / "experiment_manifest.json"
        )
        return _sha256(source) == str(
            model_manifest.get("durable_final_test_ledger_sha256", "")
        )
    if relative.startswith("checkpoints/"):
        stage = Path(relative).stem
        completion = _read_json(scenario_root / "scenario_completion.json")
        hashes = completion.get("stage_checkpoint_sha256", {})
        return isinstance(hashes, dict) and hashes.get(stage) == _sha256(source)
    return _scenario_artifact_checkpoint_bound(source, scenario_root)


def _scenario_artifact_checkpoint_bound(source: Path, scenario_root: Path) -> bool:
    try:
        relative = source.resolve().relative_to(scenario_root.resolve()).as_posix()
    except ValueError:
        return False
    if "/" not in relative:
        return False
    stage, stage_relative = relative.split("/", 1)
    checkpoint_path = scenario_root / "checkpoints" / f"{stage}.json"
    if not checkpoint_path.is_file():
        return False
    checkpoint = _read_json(checkpoint_path)
    hashes = checkpoint.get("output_hashes", {})
    return isinstance(hashes, dict) and hashes.get(stage_relative) == _sha256(source)


def _validate_manuscript_artifact_provenance(
    output_root: Path,
    *,
    execution_fingerprint: str,
    code_commit: str,
    run_ids: dict[str, object],
    aggregate_manifest: dict[str, object],
    manuscript_dir: Path | None = None,
) -> None:
    """Validate the non-self-referential provenance for derived manuscript files.

    The provenance document binds each derived file to its bytes and to one or
    more immutable scenario-checkpoint or aggregate inputs.  The provenance
    document itself is checksum-bound by the release registry, avoiding an
    impossible self-hash while still closing the release chain.
    """

    manuscript_dir = (
        output_root / "manuscript_artifacts"
        if manuscript_dir is None
        else manuscript_dir
    )
    provenance_path = manuscript_dir / MANUSCRIPT_ARTIFACT_PROVENANCE_FILE
    provenance = _read_json(provenance_path)
    if provenance.get("schema_version") != MANUSCRIPT_ARTIFACT_PROVENANCE_SCHEMA:
        raise ValueError(
            "Derived manuscript artifact provenance has an unsupported schema"
        )
    if provenance.get("execution_fingerprint_sha256") != execution_fingerprint:
        raise ValueError(
            "Derived manuscript artifact provenance execution fingerprint mismatch"
        )
    if provenance.get("code_commit") != code_commit:
        raise ValueError("Derived manuscript artifact provenance code commit mismatch")
    if provenance.get("required_scenario_ids") != list(REQUIRED_V12_SCENARIO_IDS):
        raise ValueError(
            "Derived manuscript artifact provenance scenario universe mismatch"
        )
    if provenance.get("run_ids") != run_ids:
        raise ValueError("Derived manuscript artifact provenance run IDs mismatch")

    raw_derived = provenance.get("derived_artifacts")
    if not isinstance(raw_derived, dict):
        raise ValueError(
            "Derived manuscript artifact provenance lacks an artifact mapping"
        )
    expected = {
        f"manuscript_artifacts/{filename}": kind
        for kind, filename in DERIVED_MANUSCRIPT_ARTIFACT_FILES.items()
    }
    if set(raw_derived) != set(expected):
        raise ValueError(
            "Derived manuscript artifact provenance must contain the exact canonical artifact set: "
            f"missing={sorted(set(expected) - set(raw_derived))}, "
            f"extras={sorted(set(raw_derived) - set(expected))}"
        )

    exact_scenario_coverage = {
        "sensitivity_result": list(REQUIRED_SENSITIVITY_SCENARIO_IDS),
        "comparator_result": list(REQUIRED_COMPARATOR_SCENARIO_IDS),
    }
    for relative_name, kind in expected.items():
        record = raw_derived[relative_name]
        if not isinstance(record, dict) or record.get("artifact_kind") != kind:
            raise ValueError(
                f"Derived manuscript artifact kind mismatch: {relative_name}"
            )
        artifact_path = (manuscript_dir / Path(relative_name).name).resolve()
        try:
            artifact_path.relative_to(manuscript_dir.resolve())
        except ValueError as exc:  # pragma: no cover - fixed canonical names guard this
            raise ValueError(
                f"Derived manuscript artifact escapes the run root: {relative_name}"
            ) from exc
        if not artifact_path.is_file():
            raise FileNotFoundError(str(artifact_path))
        if (
            record.get("sha256") != _sha256(artifact_path)
            or int(record.get("size_bytes", -1)) != artifact_path.stat().st_size
        ):
            raise ValueError(
                f"Derived manuscript artifact hash/size mismatch: {relative_name}"
            )

        scenario_ids = record.get("scenario_ids")
        if not isinstance(scenario_ids, list) or not scenario_ids:
            raise ValueError(
                f"Derived manuscript artifact lacks scenario coverage: {relative_name}"
            )
        if len(scenario_ids) != len(set(str(value) for value in scenario_ids)):
            raise ValueError(
                f"Derived manuscript artifact repeats scenario coverage: {relative_name}"
            )
        if any(str(value) not in REQUIRED_V12_SCENARIO_IDS for value in scenario_ids):
            raise ValueError(
                f"Derived manuscript artifact declares an unknown scenario: {relative_name}"
            )
        normalized_scenario_ids = [
            scenario_id
            for scenario_id in REQUIRED_V12_SCENARIO_IDS
            if scenario_id in scenario_ids
        ]
        if scenario_ids != normalized_scenario_ids:
            raise ValueError(
                f"Derived manuscript artifact scenario coverage is not canonical: {relative_name}"
            )
        required_coverage = exact_scenario_coverage.get(kind)
        if required_coverage is not None and scenario_ids != required_coverage:
            raise ValueError(
                f"Derived manuscript artifact lacks exact {kind} scenario coverage: {relative_name}"
            )

        dependencies = record.get("source_dependencies")
        if not isinstance(dependencies, dict) or not dependencies:
            raise ValueError(
                f"Derived manuscript artifact has no source dependencies: {relative_name}"
            )
        dependency_scenarios: set[str] = set()
        for raw_dependency, dependency_record in dependencies.items():
            if not isinstance(raw_dependency, str) or not isinstance(
                dependency_record, dict
            ):
                raise ValueError(
                    f"Malformed derived source dependency: {relative_name}"
                )
            dependency = Path(raw_dependency)
            if (
                dependency.is_absolute()
                or not dependency.parts
                or ".." in dependency.parts
                or dependency.as_posix() != raw_dependency
            ):
                raise ValueError(f"Unsafe derived source dependency: {raw_dependency}")
            dependency_path = (output_root / dependency).resolve()
            try:
                dependency_path.relative_to(output_root.resolve())
            except ValueError as exc:
                raise ValueError(
                    f"Derived source dependency escapes the run root: {raw_dependency}"
                ) from exc
            if not dependency_path.is_file():
                raise FileNotFoundError(str(dependency_path))
            if (
                dependency_record.get("sha256") != _sha256(dependency_path)
                or int(dependency_record.get("size_bytes", -1))
                != dependency_path.stat().st_size
            ):
                raise ValueError(
                    f"Derived source dependency hash/size mismatch: {raw_dependency}"
                )
            dependency_scenarios.update(
                _run_bound_dependency_scenarios(
                    dependency_path,
                    dependency,
                    output_root,
                    aggregate_manifest,
                )
            )
        if dependency_scenarios != set(str(value) for value in scenario_ids):
            raise ValueError(
                f"Derived source dependencies do not substantiate scenario coverage: {relative_name}"
            )


def _run_bound_dependency_scenarios(
    source: Path,
    relative: Path,
    output_root: Path,
    aggregate_manifest: dict[str, object],
) -> set[str]:
    """Return scenarios bound by a checkpointed or aggregate-derived source."""

    root_name = relative.parts[0]
    if root_name in REQUIRED_V12_SCENARIO_IDS:
        scenario_root = output_root / root_name
        if not _scenario_artifact_checkpoint_bound(source, scenario_root):
            raise ValueError(
                f"Derived source dependency is not checkpoint-bound: {relative.as_posix()}"
            )
        return {root_name}
    if root_name == "aggregate_primary" and len(relative.parts) > 1:
        aggregate_relative = Path(*relative.parts[1:]).as_posix()
        artifact_hashes = aggregate_manifest.get("artifact_sha256", {})
        if not isinstance(artifact_hashes, dict) or artifact_hashes.get(
            aggregate_relative
        ) != _sha256(source):
            raise ValueError(
                f"Derived source dependency is not aggregate-bound: {relative.as_posix()}"
            )
        source_hashes = aggregate_manifest.get("source_scenario_completion_sha256", {})
        if not isinstance(source_hashes, dict) or set(source_hashes) != set(
            REQUIRED_V12_SCENARIO_IDS[:5]
        ):
            raise ValueError(
                "Aggregate-derived manuscript source has invalid scenario provenance"
            )
        return set(str(value) for value in source_hashes)
    raise ValueError(
        f"Derived source dependency is neither checkpoint-bound nor aggregate-bound: {relative.as_posix()}"
    )


def _tex_without_comments(source_text: str) -> str:
    """Remove TeX comments while preserving escaped percent signs."""

    lines: list[str] = []
    for line in source_text.splitlines():
        match = re.search(r"(?<!\\)%", line)
        lines.append(line if match is None else line[: match.start()])
    return "\n".join(lines)


def _without_latexdiff_deletions(source_text: str) -> str:
    """Return the surviving/addition view of an exact latexdiff document."""

    source_text = re.sub(
        r"\\DIFdelbegin(?:FL)?\b.*?\\DIFdelend(?:FL)?\b",
        "",
        source_text,
        flags=re.DOTALL,
    )
    marker = r"\DIFdel{"
    while marker in source_text:
        start = source_text.index(marker)
        cursor = start + len(marker)
        depth = 1
        while cursor < len(source_text) and depth:
            if source_text[cursor] == "{" and source_text[cursor - 1] != "\\":
                depth += 1
            elif source_text[cursor] == "}" and source_text[cursor - 1] != "\\":
                depth -= 1
            cursor += 1
        if depth:
            raise ValueError(
                "Marked manuscript contains an unterminated latexdiff deletion"
            )
        source_text = source_text[:start] + source_text[cursor:]
    return source_text


def _tex_local_archive_path(
    source_relative: str,
    raw_dependency: str,
    *,
    default_suffix: str | None,
) -> str:
    raw_dependency = raw_dependency.strip()
    dependency = Path(raw_dependency)
    if (
        not raw_dependency
        or dependency.is_absolute()
        or ".." in dependency.parts
        or "\\" in raw_dependency
        or any(token in raw_dependency for token in ["#", "\\", "$", "{"])
    ):
        raise ValueError(f"Unsafe or dynamic local TeX dependency: {raw_dependency!r}")
    if default_suffix is not None and not dependency.suffix:
        dependency = dependency.with_suffix(default_suffix)
    return (Path(source_relative).parent / dependency).as_posix()


def _validate_tex_source_closure(
    source_relative: str,
    source_text: str,
    descriptors_by_archive: dict[str, dict[str, object]],
    project_root: Path,
    *,
    _visited: set[str] | None = None,
) -> set[str]:
    """Require every authored local TeX dependency to be release-described."""

    visited = set() if _visited is None else _visited
    if source_relative in visited:
        return set()
    visited.add(source_relative)
    source_text = _tex_without_comments(source_text)
    resolved_inputs: set[str] = set()
    for raw_dependency in re.findall(r"\\(?:input|include)\s*\{([^}]+)\}", source_text):
        archive_path = _tex_local_archive_path(
            source_relative,
            raw_dependency,
            default_suffix=".tex",
        )
        descriptor = descriptors_by_archive.get(archive_path)
        if descriptor is None or descriptor.get("artifact_kind") not in {
            "table_tex",
            "manuscript_source",
        }:
            raise ValueError(
                f"Local TeX input is absent from the asset manifest: {archive_path}"
            )
        resolved_inputs.add(archive_path)

    for raw_dependency in re.findall(
        r"\\includegraphics(?:\[[^\]]*\])?\s*\{([^}]+)\}", source_text
    ):
        archive_path = _tex_local_archive_path(
            source_relative,
            raw_dependency,
            default_suffix=None,
        )
        descriptor = descriptors_by_archive.get(archive_path)
        if descriptor is None or descriptor.get("artifact_kind") not in {
            "figure_pdf",
            "figure_png",
        }:
            raise ValueError(
                f"Local TeX graphic is absent from the asset manifest: {archive_path}"
            )

    bibliography_dependencies: list[tuple[str, str]] = []
    for raw_group in re.findall(r"\\bibliography\s*\{([^}]+)\}", source_text):
        bibliography_dependencies.extend(
            (value.strip(), ".bib") for value in raw_group.split(",")
        )
    bibliography_dependencies.extend(
        (value.strip(), None)
        for value in re.findall(
            r"\\addbibresource(?:\[[^\]]*\])?\s*\{([^}]+)\}", source_text
        )
    )
    for raw_dependency, suffix in bibliography_dependencies:
        archive_path = _tex_local_archive_path(
            source_relative,
            raw_dependency,
            default_suffix=suffix,
        )
        descriptor = descriptors_by_archive.get(archive_path)
        if descriptor is None or descriptor.get("artifact_kind") != "manuscript_source":
            raise ValueError(
                f"Local bibliography is absent from the asset manifest: {archive_path}"
            )
        resolved_inputs.add(archive_path)

    for raw_group in re.findall(
        r"\\(?:usepackage|RequirePackage)(?:\[[^\]]*\])?\s*\{([^}]+)\}",
        source_text,
    ):
        for raw_dependency in (value.strip() for value in raw_group.split(",")):
            archive_path = _tex_local_archive_path(
                source_relative,
                raw_dependency,
                default_suffix=".sty",
            )
            descriptor = descriptors_by_archive.get(archive_path)
            local_source_exists = (project_root / archive_path).is_file()
            explicitly_local = (
                "/" in raw_dependency
                or raw_dependency.endswith(".sty")
                or local_source_exists
                or descriptor is not None
            )
            if explicitly_local and (
                descriptor is None
                or descriptor.get("artifact_kind") != "manuscript_source"
            ):
                raise ValueError(
                    f"Local TeX package is absent from the asset manifest: {archive_path}"
                )
            if descriptor is not None:
                resolved_inputs.add(archive_path)

    optional_local_dependencies: list[tuple[str, str, str]] = []
    optional_local_dependencies.extend(
        (value.strip(), ".cls", "sn-jnl")
        for value in re.findall(
            r"\\documentclass(?:\[[^\]]*\])?\s*\{([^}]+)\}", source_text
        )
    )
    optional_local_dependencies.extend(
        (value.strip(), ".bst", "sn-basic")
        for value in re.findall(r"\\bibliographystyle\s*\{([^}]+)\}", source_text)
    )
    for raw_dependency, suffix, required_local_name in optional_local_dependencies:
        archive_path = _tex_local_archive_path(
            source_relative,
            raw_dependency,
            default_suffix=suffix,
        )
        descriptor = descriptors_by_archive.get(archive_path)
        if raw_dependency == required_local_name and (
            descriptor is None or descriptor.get("artifact_kind") != "manuscript_source"
        ):
            raise ValueError(
                f"Required journal TeX dependency is absent from the asset manifest: {archive_path}"
            )
        if descriptor is not None:
            resolved_inputs.add(archive_path)
    for archive_path in sorted(resolved_inputs):
        descriptor = descriptors_by_archive[archive_path]
        dependency_source = project_root / str(descriptor["source_project_relative"])
        nested_inputs = _validate_tex_source_closure(
            archive_path,
            dependency_source.read_text(encoding="utf-8"),
            descriptors_by_archive,
            project_root,
            _visited=visited,
        )
        resolved_inputs.update(nested_inputs)
    return resolved_inputs


def _validate_manuscript_asset_manifest(
    project_root: Path,
    output_root: Path,
    raw_artifacts: list[object],
    *,
    execution_fingerprint: str,
    code_commit: str,
    run_ids: dict[str, object],
    aggregate_manifest: dict[str, object],
) -> None:
    """Validate figure/table/source/QA assets and their run-bound provenance."""

    manifest_path = output_root / "manuscript_assets" / "manuscript_asset_manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != MANUSCRIPT_ASSET_SCHEMA:
        raise ValueError("Manuscript asset manifest has an unsupported schema")
    if manifest.get("execution_fingerprint_sha256") != execution_fingerprint:
        raise ValueError("Manuscript asset manifest execution fingerprint mismatch")
    if manifest.get("code_commit") != code_commit:
        raise ValueError("Manuscript asset manifest code commit mismatch")
    if manifest.get("required_scenario_ids") != list(REQUIRED_V12_SCENARIO_IDS):
        raise ValueError("Manuscript asset manifest scenario universe mismatch")
    if manifest.get("run_ids") != run_ids:
        raise ValueError("Manuscript asset manifest run IDs mismatch")
    execution_identity = _read_json(output_root / "execution_identity.json")
    dependency_versions = execution_identity.get("dependency_versions")
    tool_versions = manifest.get("tool_versions")
    if (
        not isinstance(dependency_versions, dict)
        or not isinstance(tool_versions, dict)
        or set(tool_versions)
        != {"python", "numpy", "pandas", "matplotlib", "pypdf", "latexdiff"}
        or tool_versions.get("python") != execution_identity.get("python_version")
        or any(
            tool_versions.get(package) != dependency_versions.get(package)
            for package in ["numpy", "pandas", "matplotlib", "pypdf"]
        )
        or tool_versions.get("latexdiff")
        != _external_tool_version(["latexdiff", "--version"])
    ):
        raise ValueError("Manuscript asset generator tool versions are not run-bound")

    raw_descriptors = manifest.get("artifacts")
    if not isinstance(raw_descriptors, list) or not raw_descriptors:
        raise ValueError("Manuscript asset manifest lacks artifact descriptors")
    descriptors_by_archive: dict[str, dict[str, object]] = {}
    descriptors_by_source: dict[str, dict[str, object]] = {}
    observed_kinds: set[str] = set()
    for descriptor in raw_descriptors:
        if not isinstance(descriptor, dict):
            raise ValueError("Manuscript asset descriptors must be mappings")
        kind = str(descriptor.get("artifact_kind", ""))
        if kind not in MANUSCRIPT_ASSET_KINDS:
            raise ValueError(
                f"Manuscript asset descriptor has an unsupported kind: {kind}"
            )
        source_relative_text = str(descriptor.get("source_project_relative", ""))
        source_relative = Path(source_relative_text)
        if (
            source_relative.is_absolute()
            or not source_relative.parts
            or ".." in source_relative.parts
            or source_relative.as_posix() != source_relative_text
        ):
            raise ValueError(
                "Manuscript asset descriptor has an unsafe project-relative source"
            )
        source = (project_root / source_relative).resolve()
        try:
            source.relative_to(project_root)
        except ValueError as exc:
            raise ValueError(
                f"Manuscript asset source escapes the project: {source}"
            ) from exc
        if not source.is_file():
            raise FileNotFoundError(str(source))
        archive_path = str(descriptor.get("archive_path", ""))
        archive_relative = Path(archive_path)
        if (
            archive_relative.is_absolute()
            or not archive_relative.parts
            or ".." in archive_relative.parts
            or archive_relative.as_posix() != archive_path
            or _is_forbidden(archive_relative)
        ):
            raise ValueError(
                f"Manuscript asset descriptor has an unsafe archive path: {archive_path}"
            )
        if source.suffix.lower() not in ARTIFACT_KIND_SUFFIXES[kind]:
            raise ValueError(f"Manuscript asset kind/suffix mismatch: {source}")
        if archive_relative.suffix.lower() != source.suffix.lower():
            raise ValueError(
                f"Manuscript asset archive path changes suffix: {archive_path}"
            )
        if kind in MANUSCRIPT_ASSET_KINDS and source_relative_text != archive_path:
            raise ValueError(
                "Manuscript asset must preserve its project-relative archive path"
            )
        if (
            archive_path in descriptors_by_archive
            or source_relative_text in descriptors_by_source
        ):
            raise ValueError(
                "Manuscript asset descriptors repeat a source or archive path"
            )
        if (
            descriptor.get("sha256") != _sha256(source)
            or int(descriptor.get("size_bytes", -1)) != source.stat().st_size
        ):
            raise ValueError(
                f"Manuscript asset descriptor hash/size mismatch: {source}"
            )
        if kind in {"figure_source_csv", "table_source_data"}:
            _validate_aggregate_only_asset(source, kind)
        descriptors_by_archive[archive_path] = descriptor
        descriptors_by_source[source_relative_text] = descriptor
        observed_kinds.add(kind)
    if observed_kinds != MANUSCRIPT_ASSET_KINDS:
        raise ValueError(
            "Manuscript asset manifest lacks exact artifact-kind coverage: "
            f"missing={sorted(MANUSCRIPT_ASSET_KINDS - observed_kinds)}, "
            f"extras={sorted(observed_kinds - MANUSCRIPT_ASSET_KINDS)}"
        )

    registry_assets: dict[str, dict[str, object]] = {}
    manifest_records: list[dict[str, object]] = []
    for record in raw_artifacts:
        if not isinstance(record, dict):
            continue
        kind = str(record.get("artifact_kind", ""))
        if kind == "manuscript_asset_manifest":
            manifest_records.append(record)
        elif kind in MANUSCRIPT_ASSET_KINDS:
            archive_path = str(record.get("archive_path", ""))
            if archive_path in registry_assets:
                raise ValueError("Registry repeats a manuscript asset archive path")
            registry_assets[archive_path] = record
    if len(manifest_records) != 1:
        raise ValueError("Registry must contain exactly one manuscript asset manifest")
    manifest_record = manifest_records[0]
    if any(
        [
            manifest_record.get("source_project_relative")
            != manifest_path.relative_to(project_root).as_posix(),
            manifest_record.get("archive_path")
            != "manuscript_assets/manuscript_asset_manifest.json",
            manifest_record.get("source_sha256") != _sha256(manifest_path),
            int(manifest_record.get("source_size_bytes", -1))
            != manifest_path.stat().st_size,
        ]
    ):
        raise ValueError("Registry manuscript asset manifest is not canonical")
    if set(registry_assets) != set(descriptors_by_archive):
        raise ValueError(
            "Registry and manuscript asset manifest lack 1:1 asset coverage"
        )
    for archive_path, descriptor in descriptors_by_archive.items():
        registry_record = registry_assets[archive_path]
        if any(
            [
                registry_record.get("artifact_kind") != descriptor.get("artifact_kind"),
                registry_record.get("source_project_relative")
                != descriptor.get("source_project_relative"),
                registry_record.get("source_sha256") != descriptor.get("sha256"),
                int(registry_record.get("source_size_bytes", -1))
                != int(descriptor.get("size_bytes", -2)),
                registry_record.get("public_transform") != PUBLIC_PROJECTION_ID,
            ]
        ):
            raise ValueError(f"Registry-to-manuscript-asset mismatch: {archive_path}")

    referenced_assets: set[str] = set()
    declared_figure_paths, declared_figure_labels = _validate_asset_entries(
        manifest.get("figures"),
        entry_type="figure",
        project_root=project_root,
        descriptors=descriptors_by_archive,
        output_root=output_root,
        aggregate_manifest=aggregate_manifest,
        declared_run_ids=run_ids,
        referenced_assets=referenced_assets,
    )
    declared_table_paths, declared_table_labels = _validate_asset_entries(
        manifest.get("tables"),
        entry_type="table",
        project_root=project_root,
        descriptors=descriptors_by_archive,
        output_root=output_root,
        aggregate_manifest=aggregate_manifest,
        declared_run_ids=run_ids,
        referenced_assets=referenced_assets,
    )
    figure_entries = {
        str(entry["figure_id"]): entry
        for entry in manifest["figures"]
        if isinstance(entry, dict)
    }
    table_entries = {
        str(entry["table_id"]): entry
        for entry in manifest["tables"]
        if isinstance(entry, dict)
    }
    if table_entries["Table4_temporal_model_evaluation"]["source_row_count"] != (
        int(figure_entries["Fig2_model_comparison"]["source_row_count"]) + 1
    ):
        raise ValueError(
            "Model table row count does not reconcile to model-comparison evidence"
        )
    figure_ablation = descriptors_by_archive[
        str(figure_entries["Fig8_ablation"]["source_csv_archive_path"])
    ]
    table_ablation = descriptors_by_archive[
        str(table_entries["Table8_temporal_ablation"]["source_data_archive_path"])
    ]
    if (
        figure_ablation.get("sha256") != table_ablation.get("sha256")
        or figure_entries["Fig8_ablation"]["source_columns"]
        != table_entries["Table8_temporal_ablation"]["source_columns"]
        or figure_entries["Fig8_ablation"]["source_row_count"]
        != table_entries["Table8_temporal_ablation"]["source_row_count"]
    ):
        raise ValueError("Figure/Table ablation source evidence is not identical")

    supporting_fields = {
        "manuscript_source_archive_paths": "manuscript_source",
        "test_evidence_archive_paths": "test_evidence",
        "pdf_qa_report_archive_paths": "pdf_qa_report",
    }
    supporting_by_kind: dict[str, set[str]] = {}
    for field, kind in supporting_fields.items():
        raw_paths = manifest.get(field)
        if not isinstance(raw_paths, list) or not raw_paths:
            raise ValueError(f"Manuscript asset manifest lacks {field}")
        paths = [str(value) for value in raw_paths]
        if len(paths) != len(set(paths)):
            raise ValueError(f"Manuscript asset manifest repeats {field}")
        expected = {
            archive_path
            for archive_path, descriptor in descriptors_by_archive.items()
            if descriptor.get("artifact_kind") == kind
        }
        if set(paths) != expected:
            raise ValueError(f"Manuscript asset manifest has incomplete {field}")
        supporting_by_kind[kind] = expected
        referenced_assets.update(expected)

    expected_sources = {
        "jdsa_manuscript_v11_final/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript_marked.tex",
        "jdsa_manuscript_v12_revision/references.bib",
        "jdsa_manuscript_v12_revision/sn-basic.bst",
        "jdsa_manuscript_v12_revision/sn-jnl.cls",
        "revision_response/response_to_reviewers.tex",
    }
    observed_sources = {
        str(descriptors_by_archive[path]["source_project_relative"])
        for path in supporting_by_kind["manuscript_source"]
    }
    if not expected_sources.issubset(observed_sources):
        raise ValueError(
            "Manuscript asset manifest omits canonical manuscript/response sources"
        )
    for archive_path in supporting_by_kind["manuscript_source"]:
        descriptor = descriptors_by_archive[archive_path]
        if descriptor.get("archive_path") != descriptor.get("source_project_relative"):
            raise ValueError(
                "Manuscript sources must preserve project-relative archive layout"
            )
    authored_sources = {
        "jdsa_manuscript_v12_revision/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript_marked.tex",
        "revision_response/response_to_reviewers.tex",
    }
    resolved_manuscript_sources = {
        "jdsa_manuscript_v11_final/manuscript.tex",
        *authored_sources,
    }
    for relative in sorted(expected_sources & observed_sources):
        source_text = (project_root / relative).read_text(encoding="utf-8")
        uncommented_source = _tex_without_comments(source_text)
        if relative in authored_sources and re.search(
            r"(?i)\b(?:TODO|PENDING|PLACEHOLDER|TBD)\b|\?\?",
            uncommented_source,
        ):
            raise ValueError(
                f"Manuscript source retains an unresolved marker: {relative}"
            )
        if relative in {
            "jdsa_manuscript_v12_revision/manuscript.tex",
            "jdsa_manuscript_v12_revision/manuscript_marked.tex",
        }:
            if relative == "jdsa_manuscript_v12_revision/manuscript.tex" and re.search(
                r"\\(?:DIF(?:add|del)(?:begin|end)?(?:FL)?|added|deleted)\b",
                uncommented_source,
            ):
                raise ValueError(
                    "Clean manuscript source contains tracked-change markup"
                )
            if relative.endswith("manuscript_marked.tex") and not re.search(
                r"\\DIF(?:add|del)(?:begin|end)?(?:FL)?\b",
                uncommented_source,
            ):
                raise ValueError(
                    "Marked manuscript source contains no latexdiff markup"
                )
            effective_source_text = (
                _without_latexdiff_deletions(uncommented_source)
                if relative.endswith("manuscript_marked.tex")
                else uncommented_source
            )
            graphics = set(
                re.findall(
                    r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",
                    effective_source_text,
                )
            )
            if graphics != declared_figure_paths:
                raise ValueError(
                    f"Manuscript figure includes differ from the asset manifest: {relative}"
                )
            resolved_inputs = _validate_tex_source_closure(
                relative,
                effective_source_text,
                descriptors_by_archive,
                project_root,
            )
            resolved_manuscript_sources.update(resolved_inputs)
            source_parent = Path(relative).parent
            generated_table_inputs = {
                Path(archive_path).relative_to(source_parent).as_posix()
                for archive_path in resolved_inputs
                if descriptors_by_archive[archive_path].get("artifact_kind")
                == "table_tex"
            }
            if generated_table_inputs != declared_table_paths:
                raise ValueError(
                    f"Manuscript generated-table inputs differ from the asset manifest: {relative}"
                )
            if re.search(
                r"\\begin\{(?:tabular\*?|tabularx|longtable)\}",
                effective_source_text,
            ):
                raise ValueError(
                    f"Manuscript source contains an inline table: {relative}"
                )
            labels = set(re.findall(r"\\label\{([^}]+)\}", effective_source_text))
            for archive_path in resolved_inputs:
                descriptor = descriptors_by_archive[archive_path]
                dependency_text = (
                    project_root / str(descriptor["source_project_relative"])
                ).read_text(encoding="utf-8")
                labels.update(re.findall(r"\\label\{([^}]+)\}", dependency_text))
            if not (declared_figure_labels | declared_table_labels).issubset(labels):
                raise ValueError(
                    f"Manuscript source omits declared figure/table labels: {relative}"
                )
        elif relative == "revision_response/response_to_reviewers.tex":
            resolved_manuscript_sources.update(
                _validate_tex_source_closure(
                    relative,
                    uncommented_source,
                    descriptors_by_archive,
                    project_root,
                )
            )

    resolved_support_sources = {
        path
        for path in resolved_manuscript_sources
        if descriptors_by_archive.get(path, {}).get("artifact_kind")
        == "manuscript_source"
    }
    if resolved_support_sources != observed_sources:
        raise ValueError(
            "Manuscript source support set is not its exact TeX/provenance closure"
        )

    all_asset_entries = [*manifest["figures"], *manifest["tables"]]
    generation_bases = {
        tuple(str(value) for value in entry["generation_argv"][:-2])
        for entry in all_asset_entries
        if isinstance(entry, dict)
    }
    output_relative = output_root.relative_to(project_root).as_posix()
    expected_generation_base = [
        "python",
        "scripts/generate_v12_manuscript_assets.py",
        "--project-root",
        ".",
        "--output-root",
        output_relative,
        "--manuscript-dir",
        "jdsa_manuscript_v12_revision",
        "--overwrite",
    ]
    for flag, kind in [
        ("--manuscript-source", "manuscript_source"),
        ("--test-evidence", "test_evidence"),
        ("--pdf-qa-report", "pdf_qa_report"),
    ]:
        requested_archive_paths = supporting_by_kind[kind]
        if kind != "manuscript_source":
            required_schema = (
                "revision-test-evidence-v1" if kind == "test_evidence" else "pdf-qa-v1"
            )
            requested_archive_paths = {
                archive_path
                for archive_path in supporting_by_kind[kind]
                if Path(archive_path).suffix.lower() == ".json"
                and _read_json(
                    project_root
                    / str(
                        descriptors_by_archive[archive_path]["source_project_relative"]
                    )
                ).get("schema_version")
                == required_schema
            }
            if len(requested_archive_paths) != 1:
                raise ValueError(
                    f"Manuscript asset command lacks one canonical {kind} report root"
                )
        for archive_path in sorted(requested_archive_paths):
            expected_generation_base.extend(
                [
                    flag,
                    str(
                        descriptors_by_archive[archive_path]["source_project_relative"]
                    ),
                ]
            )
    marked_provenance = manifest.get("marked_source_provenance")
    if not isinstance(marked_provenance, dict):
        raise ValueError("Manuscript asset manifest lacks marked-source provenance")
    for flag, field in [
        ("--submitted-source", "submitted_source_project_relative"),
        ("--revised-source", "revised_source_project_relative"),
        ("--marked-source", "marked_source_project_relative"),
    ]:
        expected_generation_base.extend([flag, str(marked_provenance.get(field, ""))])
    if generation_bases != {tuple(expected_generation_base)}:
        raise ValueError("Manuscript asset generation commands are not canonical")

    verification_argv = [
        "--verify-existing" if value == "--overwrite" else value
        for value in expected_generation_base
    ]
    verification_argv[0] = sys.executable
    verification_environment = os.environ.copy()
    verification_environment.update(
        {
            "LC_ALL": "C",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONUTF8": "1",
            "TZ": "UTC",
        }
    )
    try:
        verification = subprocess.run(
            verification_argv,
            cwd=project_root,
            env=verification_environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError as exc:
        raise ValueError(
            "Manuscript assets could not be independently regenerated"
        ) from exc
    if verification.returncode != 0:
        diagnostic = (verification.stdout + verification.stderr).strip()
        raise ValueError(
            "Manuscript assets differ from an independent read-only regeneration: "
            f"{diagnostic[-2_000:]}"
        )

    _validate_marked_source_provenance(manifest, project_root, observed_sources)

    test_json = _require_single_supporting_json(
        supporting_by_kind["test_evidence"],
        descriptors_by_archive,
        project_root,
        "test evidence",
        required_schema="revision-test-evidence-v1",
    )
    _validate_test_evidence(
        test_json,
        project_root,
        supporting_by_kind["test_evidence"],
        descriptors_by_archive,
    )
    pdf_qa_json = _require_single_supporting_json(
        supporting_by_kind["pdf_qa_report"],
        descriptors_by_archive,
        project_root,
        "PDF QA evidence",
        required_schema="pdf-qa-v1",
    )
    _validate_pdf_qa_evidence(
        pdf_qa_json,
        project_root,
        supporting_by_kind["pdf_qa_report"],
        descriptors_by_archive,
    )

    if referenced_assets != set(descriptors_by_archive):
        raise ValueError(
            "Manuscript asset manifest contains unreferenced files: "
            f"{sorted(set(descriptors_by_archive) - referenced_assets)}"
        )


def _validate_aggregate_only_asset(
    source: Path,
    kind: str,
) -> tuple[tuple[str, ...], int] | None:
    forbidden_columns = {
        "patient_id",
        "claim_id",
        "provider_id",
        "episode_id",
        "claim_diagnosis_id",
        "claim_procedure_id",
        "claim_drug_id",
        "claim_dpc_id",
        "fraud_label_id",
        "mutation_id",
        "source_claim_id",
        "date_of_birth",
        "birth_date",
        "postal_code",
        "municipality_code",
        "service_date",
        "admission_date",
        "discharge_date",
        "icd10_code",
        "procedure_code",
        "drug_code",
    }

    def key_is_forbidden(raw_key: object) -> bool:
        key = str(raw_key).strip().lower()
        return key in forbidden_columns or any(
            key.endswith(suffix)
            for suffix in ["_patient_id", "_claim_id", "_provider_id", "_episode_id"]
        )

    def value_is_identifier(value: object) -> bool:
        text = str(value)
        return bool(ROW_IDENTIFIER_PATTERN.search(text) or UUID_PATTERN.search(text))

    if source.suffix.lower() == ".csv":
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or len(reader.fieldnames) != len(
                set(reader.fieldnames)
            ):
                raise ValueError(
                    f"Aggregate manuscript source has an invalid header: {source}"
                )
            if any(key_is_forbidden(field) for field in reader.fieldnames):
                raise ValueError(
                    f"Aggregate manuscript source contains row-level columns: {source}"
                )
            rows = list(reader)
        if not rows or len(rows) > 1_000:
            raise ValueError(
                f"Aggregate manuscript source has an invalid row count: {source}"
            )
        if any(value_is_identifier(value) for row in rows for value in row.values()):
            raise ValueError(
                f"Aggregate manuscript source contains row-level identifiers: {source}"
            )
        return tuple(reader.fieldnames), len(rows)
    if source.suffix.lower() == ".json":
        payload = _strict_json_loads(source.read_bytes(), context=str(source))
        node_count = 0

        def walk(value: object) -> None:
            nonlocal node_count
            node_count += 1
            if node_count > 10_000:
                raise ValueError(f"Aggregate manuscript JSON is too large: {source}")
            if isinstance(value, dict):
                if any(key_is_forbidden(key) for key in value):
                    raise ValueError(
                        f"Aggregate manuscript JSON contains row-level keys: {source}"
                    )
                for key, nested in value.items():
                    if value_is_identifier(key):
                        raise ValueError(
                            f"Aggregate manuscript JSON contains row-level identifiers: {source}"
                        )
                    walk(nested)
            elif isinstance(value, list):
                if len(value) > 1_000:
                    raise ValueError(
                        f"Aggregate manuscript JSON list is too large: {source}"
                    )
                for nested in value:
                    walk(nested)
            elif isinstance(value, str) and value_is_identifier(value):
                raise ValueError(
                    f"Aggregate manuscript JSON contains row-level identifiers: {source}"
                )

        walk(payload)
        return None
    raise ValueError(
        f"Aggregate manuscript source uses an unsupported format for {kind}: {source}"
    )


def _validate_canonical_manuscript_source_csv(
    source: Path,
    kind: str,
    identifier: str,
    entry: dict[str, object],
) -> None:
    profile = CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES.get(identifier)
    if profile is None:
        raise ValueError(
            f"Unsupported canonical manuscript asset identifier: {identifier}"
        )
    expected_kind, expected_columns, minimum_rows, maximum_rows = profile
    if kind != expected_kind or source.suffix.lower() != ".csv":
        raise ValueError(
            f"Canonical manuscript source kind/format mismatch: {identifier}"
        )
    observed = _validate_aggregate_only_asset(source, kind)
    assert observed is not None
    observed_columns, observed_rows = observed
    if (
        observed_columns != expected_columns
        or not minimum_rows <= observed_rows <= maximum_rows
    ):
        raise ValueError(
            f"Canonical manuscript source schema/cardinality mismatch: {identifier}"
        )
    if (
        entry.get("source_columns") != list(expected_columns)
        or entry.get("source_row_count") != observed_rows
    ):
        raise ValueError(
            f"Manuscript asset manifest source schema/count mismatch: {identifier}"
        )
    if identifier == "Table3_quantitative_validation":
        _validate_quantitative_validation_source_csv(source)


def _validate_quantitative_validation_source_csv(source: Path) -> None:
    allowed_statuses = {
        "PASS",
        "WARN",
        "FAIL",
        "INFO",
        "EXPECTED_FRAUD_SIGNAL",
    }
    null_text = {"", "nan", "none", "null"}

    def finite_number(row: dict[str, str], field: str) -> float | None:
        try:
            value = float(str(row.get(field, "")).strip())
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    scopes: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        status = str(row.get("status", "")).strip().upper()
        scope = str(row.get("dataset_scope", "")).strip()
        check = str(row.get("metric_or_check", "")).strip()
        evidence_class = str(row.get("evidence_class", "")).strip()
        if status not in allowed_statuses:
            raise ValueError(
                "Quantitative validation source contains an unsupported status "
                f"at CSV row {row_number}: {status!r}"
            )
        if (
            scope not in {"clean", "fraud_injected"}
            or check.lower() in null_text
            or evidence_class.lower() in null_text
        ):
            raise ValueError(
                "Quantitative validation source contains an invalid scope or "
                f"unnamed evidence row at CSV row {row_number}"
            )
        targeted_text = str(row.get("directly_targeted", "")).strip().lower()
        if targeted_text in {"true", "1", "yes"}:
            directly_targeted = True
        elif targeted_text in {"false", "0", "no"}:
            directly_targeted = False
        else:
            raise ValueError(
                "Quantitative validation source directly_targeted value is not "
                f"an explicit boolean at CSV row {row_number}"
            )
        if directly_targeted != (evidence_class == "directly_calibrated_external"):
            raise ValueError(
                "Quantitative validation source evidence class/direct-targeting "
                f"mismatch at CSV row {row_number}"
            )
        scopes.add(scope)
        warning_count = finite_number(row, "warning_count")
        failure_count = finite_number(row, "failure_count")
        if warning_count != float(status == "WARN") or failure_count != float(
            status == "FAIL"
        ):
            raise ValueError(
                "Quantitative validation source status counts are inconsistent "
                f"at CSV row {row_number}"
            )
        if status == "WARN":
            numeric = {
                field: finite_number(row, field)
                for field in ["numerator", "denominator", "value"]
            }
            if any(value is None for value in numeric.values()) or (
                numeric["denominator"] is not None and numeric["denominator"] <= 0
            ):
                raise ValueError(
                    "WARN quantitative validation source lacks finite numeric "
                    "semantics with a positive denominator at CSV row "
                    f"{row_number}"
                )
            threshold = str(row.get("configured_threshold", "")).strip().lower()
            if threshold in {"", "nan", "none", "null"}:
                raise ValueError(
                    "WARN quantitative validation source lacks a configured "
                    f"threshold at CSV row {row_number}"
                )
        if status == "EXPECTED_FRAUD_SIGNAL":
            numeric = {
                field: finite_number(row, field)
                for field in [
                    "numerator",
                    "denominator",
                    "value",
                    "rows_failed",
                    "expected_fraud_signal_count",
                    "unjustified_failure_count",
                ]
            }
            if any(value is None for value in numeric.values()):
                raise ValueError(
                    "EXPECTED_FRAUD_SIGNAL source lacks complete finite numeric "
                    f"semantics at CSV row {row_number}"
                )
            threshold = str(row.get("configured_threshold", "")).strip().lower()
            if threshold in null_text:
                raise ValueError(
                    "EXPECTED_FRAUD_SIGNAL source lacks a configured threshold "
                    f"at CSV row {row_number}"
                )
            expected_count = numeric["expected_fraud_signal_count"]
            unjustified_count = numeric["unjustified_failure_count"]
            rows_failed = numeric["rows_failed"]
            denominator = numeric["denominator"]
            assert expected_count is not None
            assert unjustified_count is not None
            assert rows_failed is not None
            assert denominator is not None
            if (
                scope != "fraud_injected"
                or denominator <= 0
                or not expected_count.is_integer()
                or expected_count <= 0
                or expected_count > denominator
                or not unjustified_count.is_integer()
                or unjustified_count != 0
                or not rows_failed.is_integer()
                or rows_failed != 0
            ):
                raise ValueError(
                    "EXPECTED_FRAUD_SIGNAL source must be fraud-injected, have a "
                    "positive integer expected count, zero unjustified counts, "
                    f"and zero failed rows at CSV row {row_number}"
                )
    if scopes != {"clean", "fraud_injected"}:
        raise ValueError(
            "Quantitative validation source lacks clean and fraud-injected scopes"
        )


def _require_single_supporting_json(
    archive_paths: set[str],
    descriptors: dict[str, dict[str, object]],
    project_root: Path,
    label: str,
    *,
    required_schema: str,
) -> Path:
    json_paths = []
    for path in sorted(archive_paths):
        if Path(path).suffix.lower() != ".json":
            continue
        source = project_root / str(descriptors[path]["source_project_relative"])
        payload = _read_json(source)
        if payload.get("schema_version") == required_schema:
            json_paths.append(source)
    if len(json_paths) != 1:
        raise ValueError(f"{label} must contain exactly one canonical JSON report")
    return json_paths[0]


def _validate_test_evidence(
    report_path: Path,
    project_root: Path | None = None,
    supporting_archive_paths: set[str] | None = None,
    descriptors: dict[str, dict[str, object]] | None = None,
) -> None:
    report = _read_json(report_path)
    required_names = [
        "full_pytest_suite",
        "repository_quality_checks",
        "ruff_static_checks",
        "compile_clean_manuscript",
        "compile_marked_manuscript",
        "compile_reviewer_response",
    ]
    if any(
        [
            report.get("schema_version") != "revision-test-evidence-v1",
            report.get("status") != "PASS",
            report.get("evidence_profile") != "required_revision_checks",
            report.get("collection_complete") is not True,
            report.get("all_commands_succeeded") is not True,
            report.get("required_profile_shape_valid") is not True,
            int(report.get("command_count", -1)) != len(required_names),
        ]
    ):
        raise ValueError("Test evidence does not declare a passing revision test run")
    commands = report.get("commands")
    if not isinstance(commands, list) or not commands:
        raise ValueError("Test evidence lacks successful command records")
    observed_names: list[str] = []
    if project_root is None:
        project_root = report_path.resolve()
        for parent in report_path.resolve().parents:
            if (parent / "pyproject.toml").is_file():
                project_root = parent
                break
    identity_binding = report.get("execution_identity")
    if not isinstance(identity_binding, dict):
        raise ValueError("Test evidence lacks execution-identity binding")
    identity_relative_text = str(identity_binding.get("project_relative", ""))
    identity_relative = Path(identity_relative_text)
    if (
        identity_relative.is_absolute()
        or not identity_relative.parts
        or ".." in identity_relative.parts
        or identity_relative.as_posix() != identity_relative_text
    ):
        raise ValueError("Test evidence execution-identity path is unsafe")
    identity_path = project_root / identity_relative
    if (
        not identity_path.is_file()
        or identity_binding.get("sha256") != _sha256(identity_path)
        or int(identity_binding.get("size_bytes", -1)) != identity_path.stat().st_size
    ):
        raise ValueError("Test evidence execution-identity hash/size mismatch")
    identity = _read_json(identity_path)
    if any(
        [
            identity_binding.get("fingerprint_sha256")
            != identity.get("fingerprint_sha256"),
            identity_binding.get("git_commit") != identity.get("git_commit"),
            identity_binding.get("git_tree") != identity.get("git_tree"),
        ]
    ):
        raise ValueError("Test evidence execution-identity provenance mismatch")
    _validate_execution_identity(identity, project_root)
    expected_environment = {
        "LANG": "C",
        "LC_ALL": "C",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONPATH": "",
        "PYTHONUTF8": "1",
        "PYTEST_ADDOPTS": "",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_PLUGINS": "",
        "TZ": "UTC",
    }
    if (
        report.get("cwd") != str(project_root)
        or report.get("environment_overrides") != expected_environment
    ):
        raise ValueError("Test evidence lacks the exact isolated execution environment")
    tool_versions = report.get("tool_versions")
    installed_versions = identity.get("installed_distribution_versions")
    if (
        not isinstance(tool_versions, dict)
        or set(tool_versions)
        != {
            "python",
            "pytest",
            "ruff",
            "tectonic",
        }
        or not isinstance(installed_versions, dict)
    ):
        raise ValueError("Test evidence lacks exact tool-version provenance")
    normalized_installed = {
        str(name).lower(): str(version) for name, version in installed_versions.items()
    }
    if any(
        [
            tool_versions.get("python") != identity.get("python_version"),
            tool_versions.get("pytest") != normalized_installed.get("pytest"),
            tool_versions.get("ruff") != normalized_installed.get("ruff"),
            tool_versions.get("tectonic")
            != _external_tool_version(["tectonic", "--version"]),
        ]
    ):
        raise ValueError(
            "Test evidence tool versions differ from the bound environment"
        )
    supporting_sources = (
        {
            str(descriptors[path]["source_project_relative"])
            for path in (supporting_archive_paths or set())
        }
        if descriptors is not None
        else None
    )
    referenced_support_sources = {
        report_path.resolve().relative_to(project_root).as_posix()
    }
    compile_inputs = _manuscript_compile_input_closure(project_root)
    reported_compile_inputs = report.get("compile_input_files")
    if any(
        [
            report.get("compile_inputs_unchanged") is not True,
            not isinstance(reported_compile_inputs, dict),
            reported_compile_inputs != compile_inputs,
            report.get("compile_input_tree_sha256")
            != _manuscript_compile_input_tree_sha256(compile_inputs),
        ]
    ):
        raise ValueError(
            "Test evidence manuscript compile-input snapshot differs from current inputs"
        )
    required_compile_sources = {
        "jdsa_manuscript_v11_final/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript.tex",
        "jdsa_manuscript_v12_revision/manuscript_marked.tex",
        "revision_response/response_to_reviewers.tex",
    }
    if not required_compile_sources.issubset(compile_inputs):
        raise ValueError("Test evidence lacks the canonical manuscript compile inputs")
    if descriptors is not None:
        packaged_sources = {
            str(descriptor["source_project_relative"])
            for descriptor in descriptors.values()
        }
        omitted_compile_inputs = set(compile_inputs) - packaged_sources
        if omitted_compile_inputs:
            raise ValueError(
                "Manuscript compile inputs are omitted from the release manifest: "
                f"{sorted(omitted_compile_inputs)}"
            )
    for sequence, command in enumerate(commands, start=1):
        if not isinstance(command, dict) or int(command.get("exit_code", -1)) != 0:
            raise ValueError("Test evidence contains a failed or malformed command")
        name = str(command.get("name", ""))
        observed_names.append(name)
        if any(
            [
                int(command.get("sequence", -1)) != sequence,
                command.get("status") != "PASS",
                command.get("semantic_status") != "PASS",
            ]
        ):
            raise ValueError("Test evidence command lacks semantic PASS evidence")
        argv = command.get("argv")
        if (
            not isinstance(argv, list)
            or not argv
            or any(not str(value) for value in argv)
        ):
            raise ValueError("Test evidence contains an invalid argv record")
        normalized_argv = [str(value) for value in argv]
        log_relative_text = str(command.get("log_project_relative", ""))
        log_relative = Path(log_relative_text)
        if (
            log_relative.is_absolute()
            or not log_relative.parts
            or ".." in log_relative.parts
            or log_relative.as_posix() != log_relative_text
        ):
            raise ValueError("Test evidence command lacks a safe log path")
        log_path = project_root / log_relative
        referenced_support_sources.add(log_relative_text)
        if (
            supporting_sources is not None
            and log_relative_text not in supporting_sources
        ):
            raise ValueError(
                "Test evidence command log is omitted from the release manifest"
            )
        if (
            not log_path.is_file()
            or command.get("log_sha256") != _sha256(log_path)
            or int(command.get("log_size_bytes", -1)) != log_path.stat().st_size
        ):
            raise ValueError("Test evidence command log hash/size mismatch")
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        if name == "full_pytest_suite":
            pytest_match = re.search(r"(?:^|\s)(\d+) passed(?:,|\s|$)", log_text)
            argv_valid = normalized_argv == ["python", "-m", "pytest", "-q"]
            semantic_valid = (
                pytest_match is not None
                and int(pytest_match.group(1)) > 0
                and "deselected" not in log_text.lower()
                and "error during collection" not in log_text.lower()
                and "errors during collection" not in log_text.lower()
            )
        elif name == "repository_quality_checks":
            argv_valid = normalized_argv == ["python", "tests/run_quality_checks.py"]
            semantic_valid = "quality checks passed" in log_text.lower()
        elif name == "ruff_static_checks":
            argv_valid = normalized_argv == [
                "python",
                "-m",
                "ruff",
                "check",
                "src",
                "tests",
                "scripts",
            ]
            semantic_valid = "all checks passed" in log_text.lower()
        else:
            expected_tex = {
                "compile_clean_manuscript": "jdsa_manuscript_v12_revision/manuscript.tex",
                "compile_marked_manuscript": "jdsa_manuscript_v12_revision/manuscript_marked.tex",
                "compile_reviewer_response": "revision_response/response_to_reviewers.tex",
            }.get(name)
            argv_valid = (
                expected_tex is not None
                and len(normalized_argv) == 5
                and normalized_argv[:3] == ["tectonic", "--keep-logs", "--outdir"]
                and normalized_argv[-1] == expected_tex
            )
            compile_outdir = (
                Path(normalized_argv[3]).resolve() if argv_valid else project_root
            )
            argv_valid = argv_valid and compile_outdir.is_relative_to(project_root)
            produced = command.get("produced_outputs")
            semantic_valid = isinstance(produced, list) and len(produced) == 1
            if semantic_valid:
                output = produced[0]
                semantic_valid = isinstance(output, dict)
                if semantic_valid:
                    output_relative_text = str(output.get("project_relative", ""))
                    output_relative = Path(output_relative_text)
                    if (
                        output_relative.is_absolute()
                        or not output_relative.parts
                        or ".." in output_relative.parts
                        or output_relative.as_posix() != output_relative_text
                    ):
                        raise ValueError("Test evidence compiled output path is unsafe")
                    output_path = project_root / output_relative
                    referenced_support_sources.add(output_relative_text)
                    if (
                        supporting_sources is not None
                        and str(output.get("project_relative", ""))
                        not in supporting_sources
                    ):
                        raise ValueError(
                            "Test evidence compiled output is omitted from the release manifest"
                        )
                    try:
                        page_count = len(PdfReader(output_path, strict=True).pages)
                    except Exception:
                        page_count = 0
                    canonical_relative = {
                        "compile_clean_manuscript": CANONICAL_MANUSCRIPT_PDFS[
                            "clean_manuscript_pdf"
                        ][0],
                        "compile_marked_manuscript": CANONICAL_MANUSCRIPT_PDFS[
                            "marked_manuscript_pdf"
                        ][0],
                        "compile_reviewer_response": CANONICAL_MANUSCRIPT_PDFS[
                            "reviewer_response_pdf"
                        ][0],
                    }[name]
                    canonical_pdf = project_root / canonical_relative
                    semantic_valid = all(
                        [
                            output_path.is_file(),
                            output.get("sha256") == _sha256(output_path)
                            if output_path.is_file()
                            else False,
                            int(output.get("size_bytes", -1))
                            == output_path.stat().st_size
                            if output_path.is_file()
                            else False,
                            int(output.get("page_count", -1)) == page_count,
                            page_count > 0,
                            canonical_pdf.is_file(),
                            _sha256(output_path) == _sha256(canonical_pdf)
                            if output_path.is_file() and canonical_pdf.is_file()
                            else False,
                        ]
                    )
        if not argv_valid or not semantic_valid:
            raise ValueError(
                f"Test evidence command is not canonical or substantive: {name}"
            )
    if observed_names != required_names:
        raise ValueError(
            "Test evidence does not contain the exact required command profile"
        )
    if (
        supporting_sources is not None
        and referenced_support_sources != supporting_sources
    ):
        raise ValueError("Test evidence support set is not its exact report closure")


def _validate_pdf_qa_evidence(
    report_path: Path,
    project_root: Path,
    supporting_archive_paths: set[str] | None = None,
    descriptors: dict[str, dict[str, object]] | None = None,
) -> None:
    report = _read_json(report_path)
    if report.get("schema_version") != "pdf-qa-v1" or report.get("status") != "PASS":
        raise ValueError("PDF QA evidence does not declare PASS")
    toolchain = report.get("toolchain")
    expected_toolchain = {
        "pdfinfo_executable": "pdfinfo",
        "pdfinfo_version": _external_tool_version(["pdfinfo", "-v"]),
        "pdftoppm_executable": "pdftoppm",
        "pdftoppm_version": _external_tool_version(["pdftoppm", "-v"]),
        "pypdf_version": importlib.metadata.version("pypdf"),
    }
    if toolchain != expected_toolchain:
        raise ValueError(
            "PDF QA evidence toolchain versions differ from the current environment"
        )
    pdfs = report.get("pdfs")
    if not isinstance(pdfs, list) or len(pdfs) != len(CANONICAL_MANUSCRIPT_PDFS):
        raise ValueError("PDF QA evidence lacks all canonical PDFs")
    attestation_relative_text = str(
        report.get("inspection_attestation_project_relative", "")
    )
    attestation_relative = Path(attestation_relative_text)
    if (
        attestation_relative.is_absolute()
        or not attestation_relative.parts
        or ".." in attestation_relative.parts
        or attestation_relative.as_posix() != attestation_relative_text
    ):
        raise ValueError("PDF QA evidence lacks a safe inspection attestation")
    attestation_path = project_root / attestation_relative
    supporting_sources = (
        {
            str(descriptors[path]["source_project_relative"])
            for path in (supporting_archive_paths or set())
        }
        if descriptors is not None
        else None
    )
    referenced_support_sources = {
        report_path.resolve().relative_to(project_root).as_posix(),
        attestation_relative_text,
    }
    identity_binding = report.get("execution_identity")
    if descriptors is not None:
        if not isinstance(identity_binding, dict):
            raise ValueError("PDF QA evidence lacks execution-identity binding")
        identity_relative_text = str(identity_binding.get("project_relative", ""))
        identity_relative = Path(identity_relative_text)
        if (
            identity_relative.is_absolute()
            or not identity_relative.parts
            or ".." in identity_relative.parts
            or identity_relative.as_posix() != identity_relative_text
        ):
            raise ValueError("PDF QA execution-identity path is unsafe")
        identity_path = project_root / identity_relative
        if (
            not identity_path.is_file()
            or identity_binding.get("sha256") != _sha256(identity_path)
            or int(identity_binding.get("size_bytes", -1))
            != identity_path.stat().st_size
        ):
            raise ValueError("PDF QA execution-identity hash/size mismatch")
        identity = _read_json(identity_path)
        if any(
            [
                identity_binding.get("fingerprint_sha256")
                != identity.get("fingerprint_sha256"),
                identity_binding.get("git_commit") != identity.get("git_commit"),
                identity_binding.get("git_tree") != identity.get("git_tree"),
                toolchain.get("pypdf_version")
                != identity.get("dependency_versions", {}).get("pypdf"),
            ]
        ):
            raise ValueError("PDF QA execution-identity provenance mismatch")
    if (
        supporting_sources is not None
        and attestation_relative_text not in supporting_sources
    ):
        raise ValueError(
            "PDF QA inspection attestation is omitted from the release manifest"
        )
    if (
        not attestation_path.is_file()
        or report.get("inspection_attestation_sha256") != _sha256(attestation_path)
        or int(report.get("inspection_attestation_size_bytes", -1))
        != attestation_path.stat().st_size
    ):
        raise ValueError("PDF QA inspection attestation hash/size mismatch")
    attestation = _read_json(attestation_path)
    if attestation.get("schema_version") != "pdf-visual-inspection-attestation-v1":
        raise ValueError("PDF QA inspection attestation has an unsupported schema")
    inspected_records = attestation.get("inspected_pages")
    if not isinstance(inspected_records, list):
        raise ValueError("PDF QA inspection attestation lacks page records")
    expected_pdf_sources = {value[0] for value in CANONICAL_MANUSCRIPT_PDFS.values()}
    observed_pdf_sources: set[str] = set()
    expected_inspections: list[dict[str, object]] = []
    for raw_pdf in pdfs:
        if not isinstance(raw_pdf, dict):
            raise ValueError("PDF QA evidence contains a malformed PDF record")
        relative_text = str(raw_pdf.get("source_project_relative", ""))
        if (
            relative_text not in expected_pdf_sources
            or relative_text in observed_pdf_sources
        ):
            raise ValueError("PDF QA evidence contains an unexpected or duplicate PDF")
        source = project_root / relative_text
        reader = PdfReader(source, strict=True)
        actual_page_count = len(reader.pages)
        rendered_pages = raw_pdf.get("rendered_pages")
        if (
            raw_pdf.get("sha256") != _sha256(source)
            or int(raw_pdf.get("size_bytes", -1)) != source.stat().st_size
            or int(raw_pdf.get("page_count", -1)) != actual_page_count
            or actual_page_count <= 0
            or raw_pdf.get("every_page_rendered_and_inspected") is not True
            or not isinstance(rendered_pages, list)
            or len(rendered_pages) != actual_page_count
        ):
            raise ValueError(
                f"PDF QA evidence hash/page coverage mismatch: {relative_text}"
            )
        for page_number, page in enumerate(rendered_pages, start=1):
            render_relative_text = str(page.get("render_project_relative", ""))
            render_relative = Path(render_relative_text)
            render_path = project_root / render_relative
            referenced_support_sources.add(render_relative_text)
            if (
                supporting_sources is not None
                and render_relative_text not in supporting_sources
            ):
                raise ValueError(
                    "PDF QA page render is omitted from the release manifest"
                )
            if (
                not isinstance(page, dict)
                or int(page.get("page_number", -1)) != page_number
                or render_relative.is_absolute()
                or not render_relative.parts
                or ".." in render_relative.parts
                or render_relative.as_posix() != render_relative_text
                or not render_path.is_file()
                or not re.fullmatch(r"[0-9a-f]{64}", str(page.get("render_sha256", "")))
                or page.get("render_sha256") != _sha256(render_path)
                or int(page.get("render_size_bytes", -1)) != render_path.stat().st_size
                or page.get("inspected") is not True
            ):
                raise ValueError(
                    f"PDF QA evidence lacks inspected render page {page_number}"
                )
            render_payload = render_path.read_bytes()
            _assert_public_payload_safe(render_relative_text, render_payload)
            if len(render_payload) < 24 or not render_payload.startswith(
                b"\x89PNG\r\n\x1a\n"
            ):
                raise ValueError("PDF QA rendered page is not a PNG")
            width, height = struct.unpack(">II", render_payload[16:24])
            if (
                int(page.get("width_pixels", -1)) != width
                or int(page.get("height_pixels", -1)) != height
            ):
                raise ValueError("PDF QA rendered-page dimensions are stale")
            expected_inspections.append(
                {
                    "source_project_relative": relative_text,
                    "page_number": page_number,
                    "render_sha256": page["render_sha256"],
                }
            )
        observed_pdf_sources.add(relative_text)
    if observed_pdf_sources != expected_pdf_sources:
        raise ValueError("PDF QA evidence does not cover every canonical PDF")
    if inspected_records != expected_inspections:
        raise ValueError("PDF QA inspection attestation does not match rendered pages")
    if (
        supporting_sources is not None
        and referenced_support_sources != supporting_sources
    ):
        raise ValueError("PDF QA support set is not its exact report closure")


def _validate_marked_source_provenance(
    manifest: dict[str, object],
    project_root: Path,
    manuscript_sources: set[str],
) -> None:
    provenance = manifest.get("marked_source_provenance")
    if not isinstance(provenance, dict) or not str(provenance.get("generator", "")):
        raise ValueError("Manuscript asset manifest lacks marked-source provenance")
    expected_paths = {
        "revised_source_project_relative": "jdsa_manuscript_v12_revision/manuscript.tex",
        "marked_source_project_relative": "jdsa_manuscript_v12_revision/manuscript_marked.tex",
    }
    submitted = str(provenance.get("submitted_source_project_relative", ""))
    if not submitted.startswith("jdsa_manuscript_v11_final/") or not submitted.endswith(
        ".tex"
    ):
        raise ValueError("Marked-source provenance does not identify immutable v11 TeX")
    expected_paths["submitted_source_project_relative"] = submitted
    argv = provenance.get("generation_argv")
    if not isinstance(argv, list) or not argv:
        raise ValueError("Marked-source provenance lacks a generation command")
    normalized_argv = [str(value) for value in argv]
    if normalized_argv != [
        "latexdiff",
        "--no-label",
        submitted,
        "jdsa_manuscript_v12_revision/manuscript.tex",
        ">",
        "jdsa_manuscript_v12_revision/manuscript_marked.tex",
    ]:
        raise ValueError("Marked-source provenance command is not canonical")
    for field, relative in expected_paths.items():
        if relative not in manuscript_sources:
            raise ValueError(
                "Marked-source provenance input is absent from manuscript-source artifacts"
            )
        if provenance.get(field) != relative or relative not in normalized_argv:
            raise ValueError("Marked-source provenance path/command mismatch")
        source = (project_root / relative).resolve()
        try:
            source.relative_to(project_root)
        except ValueError as exc:
            raise ValueError("Marked-source provenance escapes the project") from exc
        hash_field = field.replace("_project_relative", "_sha256")
        if not source.is_file() or provenance.get(hash_field) != _sha256(source):
            raise ValueError("Marked-source provenance hash mismatch")


def _validate_asset_entries(
    raw_entries: object,
    *,
    entry_type: str,
    project_root: Path,
    descriptors: dict[str, dict[str, object]],
    output_root: Path,
    aggregate_manifest: dict[str, object],
    declared_run_ids: dict[str, object],
    referenced_assets: set[str],
) -> tuple[set[str], set[str]]:
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ValueError(f"Manuscript asset manifest lacks {entry_type} entries")
    if entry_type == "figure":
        identifier_field = "figure_id"
        reference_kinds = {
            "source_csv_archive_path": "figure_source_csv",
            "generation_script_archive_path": "figure_generation_script",
            "png_archive_path": "figure_png",
            "pdf_archive_path": "figure_pdf",
            "caption_metadata_archive_path": "figure_caption_metadata",
        }
    else:
        identifier_field = "table_id"
        reference_kinds = {
            "source_data_archive_path": "table_source_data",
            "generation_script_archive_path": "figure_generation_script",
            "generated_tex_archive_path": "table_tex",
        }
    identifiers: set[str] = set()
    labels: set[str] = set()
    latex_paths: set[str] = set()
    for entry in raw_entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Manuscript {entry_type} entries must be mappings")
        identifier = str(entry.get(identifier_field, ""))
        label = str(entry.get("manuscript_label", ""))
        binding = CANONICAL_MANUSCRIPT_ASSET_BINDINGS.get(identifier)
        latex_path = str(entry.get("latex_path", ""))
        latex_relative = Path(latex_path)
        if (
            not identifier
            or identifier in identifiers
            or binding is None
            or not label
            or (binding is not None and label != binding[0])
            or label in labels
            or latex_relative.is_absolute()
            or not latex_relative.parts
            or ".." in latex_relative.parts
            or latex_relative.as_posix() != latex_path
            or latex_path in latex_paths
        ):
            raise ValueError(f"Manuscript {entry_type} identity/path is invalid")
        identifiers.add(identifier)
        labels.add(label)
        latex_paths.add(latex_path)
        for field, expected_kind in reference_kinds.items():
            archive_path = str(entry.get(field, ""))
            descriptor = descriptors.get(archive_path)
            if descriptor is None or descriptor.get("artifact_kind") != expected_kind:
                raise ValueError(f"Manuscript {entry_type} has an invalid {field}")
            referenced_assets.add(archive_path)
        source_field = (
            "source_csv_archive_path"
            if entry_type == "figure"
            else "source_data_archive_path"
        )
        source_descriptor = descriptors[str(entry[source_field])]
        source_path = project_root / str(source_descriptor["source_project_relative"])
        _validate_canonical_manuscript_source_csv(
            source_path,
            str(source_descriptor["artifact_kind"]),
            identifier,
            entry,
        )
        rendered_field = (
            "pdf_archive_path"
            if entry_type == "figure"
            else "generated_tex_archive_path"
        )
        expected_render_archive = (
            Path("jdsa_manuscript_v12_revision") / latex_relative
        ).as_posix()
        if str(entry[rendered_field]) != expected_render_archive:
            raise ValueError(
                f"Manuscript {entry_type} LaTeX path does not match its rendered asset"
            )
        argv = entry.get("generation_argv")
        if (
            not isinstance(argv, list)
            or not argv
            or any(not str(value) for value in argv)
        ):
            raise ValueError(
                f"Manuscript {entry_type} lacks a reproducible generation command"
            )
        normalized_argv = [str(value) for value in argv]
        script_descriptor = descriptors[str(entry["generation_script_archive_path"])]
        script_relative = str(script_descriptor["source_project_relative"])
        selector = "--figure-id" if entry_type == "figure" else "--table-id"
        if (
            script_descriptor.get("archive_path") != script_relative
            or normalized_argv[:2] != ["python", script_relative]
            or normalized_argv[-2:] != [selector, identifier]
            or normalized_argv.count(selector) != 1
            or ("--table-id" if entry_type == "figure" else "--figure-id")
            in normalized_argv
        ):
            raise ValueError(
                f"Manuscript {entry_type} generation command is not bound to its script/identifier"
            )
        if entry_type == "figure":
            stem = Path(str(entry["pdf_archive_path"])).stem
            exact_stem_paths = [str(entry["png_archive_path"])]
            suffixed_stem_paths = [
                str(entry["source_csv_archive_path"]),
                str(entry["caption_metadata_archive_path"]),
            ]
        else:
            stem = Path(str(entry["generated_tex_archive_path"])).stem
            exact_stem_paths = []
            suffixed_stem_paths = [str(entry["source_data_archive_path"])]
        if (
            stem != identifier
            or any(Path(path).stem != stem for path in exact_stem_paths)
            or any(
                not Path(path).stem.startswith(f"{stem}_")
                for path in suffixed_stem_paths
            )
        ):
            raise ValueError(
                f"Manuscript {entry_type} assets do not share a canonical identity"
            )
        if entry_type == "figure":
            expected_asset_paths = {
                "source_csv_archive_path": (
                    f"jdsa_manuscript_v12_revision/figures/source_data/{identifier}_source.csv"
                ),
                "png_archive_path": (
                    f"jdsa_manuscript_v12_revision/figures/{identifier}.png"
                ),
                "pdf_archive_path": (
                    f"jdsa_manuscript_v12_revision/figures/{identifier}.pdf"
                ),
                "caption_metadata_archive_path": (
                    "jdsa_manuscript_v12_revision/figures/captions/"
                    f"{identifier}_caption.json"
                ),
            }
        else:
            expected_asset_paths = {
                "source_data_archive_path": (
                    f"jdsa_manuscript_v12_revision/tables/source_data/{identifier}_source.csv"
                ),
                "generated_tex_archive_path": (
                    f"jdsa_manuscript_v12_revision/tables/{identifier}.tex"
                ),
            }
        if any(
            entry.get(field) != path for field, path in expected_asset_paths.items()
        ):
            raise ValueError(
                f"Manuscript {entry_type} assets are not at canonical paths: {identifier}"
            )
        scenario_ids = entry.get("scenario_ids")
        expected_scenario_ids = list(binding[1])
        if not isinstance(scenario_ids, list) or scenario_ids != expected_scenario_ids:
            raise ValueError(f"Manuscript {entry_type} lacks scenario coverage")
        expected_run_ids = {
            scenario_id: declared_run_ids[scenario_id] for scenario_id in scenario_ids
        }
        if entry.get("run_ids") != expected_run_ids:
            raise ValueError(
                f"Manuscript {entry_type} run IDs do not match its scenarios"
            )
        dependencies = entry.get("source_dependencies")
        if not isinstance(dependencies, dict) or set(dependencies) != set(binding[2]):
            raise ValueError(f"Manuscript {entry_type} lacks source dependencies")
        dependency_scenarios: set[str] = set()
        for raw_dependency, dependency_record in dependencies.items():
            if not isinstance(raw_dependency, str) or not isinstance(
                dependency_record, dict
            ):
                raise ValueError(
                    f"Manuscript {entry_type} has a malformed source dependency"
                )
            relative = Path(raw_dependency)
            if (
                relative.is_absolute()
                or not relative.parts
                or ".." in relative.parts
                or relative.as_posix() != raw_dependency
            ):
                raise ValueError(
                    f"Manuscript {entry_type} has an unsafe source dependency"
                )
            source = (output_root / relative).resolve()
            try:
                source.relative_to(output_root)
            except ValueError as exc:
                raise ValueError(
                    "Manuscript asset dependency escapes the run root"
                ) from exc
            if not source.is_file():
                raise FileNotFoundError(str(source))
            if (
                dependency_record.get("sha256") != _sha256(source)
                or int(dependency_record.get("size_bytes", -1)) != source.stat().st_size
            ):
                raise ValueError(
                    f"Manuscript asset dependency hash/size mismatch: {raw_dependency}"
                )
            dependency_scenarios.update(
                _run_bound_dependency_scenarios(
                    source,
                    relative,
                    output_root,
                    aggregate_manifest,
                )
            )
        if dependency_scenarios != set(scenario_ids):
            raise ValueError(
                f"Manuscript {entry_type} dependencies do not substantiate scenarios"
            )
        if entry_type == "figure":
            caption_descriptor = descriptors[
                str(entry["caption_metadata_archive_path"])
            ]
            caption_source = project_root / str(
                caption_descriptor["source_project_relative"]
            )
            caption = _read_json(caption_source)
            if any(
                [
                    caption.get("figure_id") != identifier,
                    caption.get("manuscript_label") != label,
                    not str(caption.get("caption", "")),
                    caption.get("scenario_ids") != scenario_ids,
                    caption.get("run_ids") != expected_run_ids,
                    caption.get("source_dependencies") != dependencies,
                    caption.get("source_columns") != entry.get("source_columns"),
                    caption.get("source_row_count") != entry.get("source_row_count"),
                ]
            ):
                raise ValueError(
                    f"Manuscript figure caption metadata is incomplete: {identifier}"
                )
    expected_identifiers = {
        identifier
        for identifier, profile in CANONICAL_MANUSCRIPT_SOURCE_CSV_PROFILES.items()
        if profile[0]
        == ("figure_source_csv" if entry_type == "figure" else "table_source_data")
    }
    if identifiers != expected_identifiers:
        raise ValueError(
            f"Manuscript asset manifest lacks exact canonical {entry_type} coverage"
        )
    return latex_paths, labels


def _validate_comparator_source_binding(output_root: Path) -> None:
    primary = output_root / "primary_seed_202604"
    generation = primary / "generate"
    completion_path = primary / "scenario_completion.json"
    checkpoint_path = primary / "checkpoints" / "generate.json"
    required_tables = [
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
    table_hashes: dict[str, str] = {}
    for name in required_tables:
        path = generation / name
        if not path.is_file():
            raise FileNotFoundError(f"Primary comparator source is missing {name}")
        table_hashes[name] = _sha256(path)
    tree = _tree_hashes(generation)
    canonical_tree = json.dumps(tree, sort_keys=True, separators=(",", ":"))
    current = {
        "scenario_id": "primary_seed_202604",
        "scenario_completion_sha256": _sha256(completion_path),
        "generate_checkpoint_sha256": _sha256(checkpoint_path),
        "generate_tree_sha256": hashlib.sha256(
            canonical_tree.encode("utf-8")
        ).hexdigest(),
        "clean_source_table_sha256": table_hashes,
    }
    comparator_generation = output_root / "marginal_comparator_seed_202604" / "generate"
    declared = _read_json(comparator_generation / "comparator_source_binding.json")
    if declared != current:
        raise ValueError(
            "Marginal comparator source binding no longer matches the primary source"
        )
    comparator_manifest = _read_json(
        comparator_generation / "marginal_generator_manifest.json"
    )
    if comparator_manifest.get("primary_source_binding") != current:
        raise ValueError(
            "Marginal comparator manifest does not bind the current primary source"
        )


def _write_deterministic_zip(directory: Path, output: Path) -> None:
    temporary = output.with_name(f".{output.name}.tmp-{uuid4().hex[:8]}")
    try:
        with zipfile.ZipFile(
            temporary,
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as archive:
            for path in sorted(directory.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(directory).as_posix()
                info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.internal_attr = 0
                info.external_attr = 0o100644 << 16
                archive.writestr(
                    info,
                    path.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )
        os.replace(temporary, output)
        validate_release_archive(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
        raise


def _safe_destination(root: Path, archive_path: str) -> Path:
    relative = Path(archive_path)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Unsafe release destination: {archive_path!r}")
    if _is_forbidden(relative):
        raise ValueError(f"forbidden release destination: {archive_path!r}")
    return root / relative


def _is_forbidden(path: Path) -> bool:
    lowered_parts = {part.lower() for part in path.parts}
    return (
        bool(lowered_parts & {name.lower() for name in FORBIDDEN_NAMES})
        or path.name.lower() in {name.lower() for name in FORBIDDEN_DATASET_NAMES}
        or (
            path.suffix.lower() in ROW_DATA_SUFFIXES
            and path.stem.lower() in FORBIDDEN_DATASET_STEMS
        )
        or path.suffix.lower() in FORBIDDEN_SUFFIXES
    )


def _archive_name_forbidden(name: str) -> bool:
    path = Path(name)
    return _is_forbidden(path)


def _assert_public_hygiene(directory: Path) -> None:
    forbidden = [
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if _is_forbidden(path.relative_to(directory))
    ]
    if forbidden:
        raise ValueError(f"Forbidden release artifacts: {forbidden}")
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            _assert_public_payload_safe(
                path.relative_to(directory).as_posix(),
                path.read_bytes(),
            )


def _tree_hashes(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): _sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _tree_inventory(directory: Path) -> dict[str, dict[str, object]]:
    return {
        path.relative_to(directory).as_posix(): {
            "sha256": _sha256(path),
            "size_bytes": int(path.stat().st_size),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _assert_archive_matches_directory(directory: Path, archive_path: Path) -> None:
    directory_inventory = _tree_inventory(directory)
    with zipfile.ZipFile(archive_path) as archive:
        archive_names = set(archive.namelist())
        if archive_names != set(directory_inventory):
            raise ValueError("Release directory and ZIP entry sets differ")
        for name, record in directory_inventory.items():
            payload = archive.read(name)
            if len(payload) != int(record["size_bytes"]):
                raise ValueError(f"Release directory and ZIP sizes differ for {name}")
            if hashlib.sha256(payload).hexdigest() != str(record["sha256"]):
                raise ValueError(f"Release directory and ZIP hashes differ for {name}")


def _directory_size(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
