#!/usr/bin/env python3
"""Build and verify the deterministic, aggregate-only v13 journal package.

The builder intentionally takes a complete JSON specification.  It does not
discover manuscript artifacts, infer provenance, or invent readiness evidence.
Every copied byte and every value reported in the upload guide/readiness report
must therefore be supplied explicitly and is validated before publication.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote
from urllib.request import Request, urlopen
import zipfile

from pypdf import PdfReader
from pypdf.errors import PdfReadError


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from japan_claims_anti_fraud.release_builder import (  # noqa: E402
    _public_projection_bytes,
    validate_release_archive,
    validate_release_receipt,
)
from japan_claims_anti_fraud.validation.v13_dod_contract import (  # noqa: E402
    DEFINITION_OF_DONE,
    DEFINITION_OF_DONE_SCHEMA,
    definition_evidence_sha256,
    validate_definition_of_done_records,
)


SCHEMA_VERSION = "jdsa-v13-submission-package-spec-v1"
SUBMISSION_ID = "404d6841-2545-4cd8-8142-bff6a08e3b1d"
CONFIRMATORY_SEED = 202611

CLEAN_PDF = "01_Manuscript_Revised_Clean.pdf"
RESPONSE_PDF = "02_Response_to_Editor_and_Reviewers.pdf"
MARKED_PDF = "03_Manuscript_Revised_Marked.pdf"
LATEX_ZIP = "04_Manuscript_Revised_LaTeX_Source.zip"
SUPPLEMENTARY_ZIP = (
    "JDSA_404d6841_revision_supplementary_aggregate_source_data.zip"
)
OUTER_CHECKSUMS = "SHA256SUMS.txt"
UPLOAD_GUIDE = "UPLOAD_GUIDE.md"
READINESS_REPORT = "FINAL_SUBMISSION_READINESS_REPORT.md"
BUILD_RECEIPT_SCHEMA = "v13-submission-package-build-receipt-v2"
BUILD_RECEIPT_SUFFIX = "_BUILD_RECEIPT.json"
V13_RELEASE_INVENTORY_SCHEMA = "v13-public-release-inventory-v3"
V13_RELEASE_GRAPH_SCHEMA = "v13-release-payload-graph-v1"
V13_HISTORICAL_AGGREGATE_SCHEMA = (
    "ten-scenario-corrected-aggregate-v2"
)
V13_PR_AUC_DEFINITION = (
    "sklearn_average_precision_score_non_interpolated"
)
V13_HISTORICAL_MECHANISM_METRIC_UNITS = {
    "pr_auc": "unitless",
    "roc_auc": "unitless",
    "precision_at_1pct": "proportion",
    "amount_recovered_at_1pct": "JPY",
}
V13_HISTORICAL_COMPARISON_METRIC_UNITS = {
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
V13_HISTORICAL_TABLE_METRIC_UNITS = {
    key: V13_HISTORICAL_COMPARISON_METRIC_UNITS[key]
    for key in (
        "pr_auc",
        "roc_auc",
        "brier_score",
        "ece",
        "precision_at_1pct",
        "recall_at_1pct",
        "fraud_amount_recovered_at_1pct",
    )
}
V13_HISTORICAL_TABLE_METRIC_DEFINITIONS = {
    "pr_auc": V13_PR_AUC_DEFINITION,
    "roc_auc": "receiver_operating_characteristic_area_under_curve",
    "brier_score": "mean_squared_probability_error",
    "ece": "expected_calibration_error_weighted_absolute_bin_gap",
    "precision_at_1pct": "true_positives_divided_by_reviewed_claims_at_top_1pct",
    "recall_at_1pct": "true_positives_divided_by_all_positive_claims_at_top_1pct",
    "fraud_amount_recovered_at_1pct": (
        "sum_fraud_amount_yen_for_true_positives_at_top_1pct"
    ),
}
V13_HISTORICAL_MECHANISM_METRIC_DEFINITIONS = {
    "pr_auc": V13_PR_AUC_DEFINITION,
    "roc_auc": "receiver_operating_characteristic_area_under_curve",
    "precision_at_1pct": "true_positives_divided_by_reviewed_claims_at_top_1pct",
    "amount_recovered_at_1pct": (
        "sum_fraud_amount_yen_for_true_positives_at_top_1pct"
    ),
}
V13_HISTORICAL_SUBTYPE_METRIC_UNITS = {
    "fraud_type_weight": "unitless_weight",
    "fraud_type_weight_share": "proportion",
    **{
        metric: "count"
        for metric in (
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
        )
    },
    "independently_recomputed_delta_points": "points",
    "independently_recomputed_delta_yen": "JPY",
}
V13_HISTORICAL_SUBTYPE_METRIC_DEFINITIONS = {
    metric: f"mean_across_five_primary_seeds_of_{metric}"
    for metric in V13_HISTORICAL_SUBTYPE_METRIC_UNITS
}
V13_HISTORICAL_ABLATION_METRIC_UNITS = {
    "feature_count_min": "count",
    "feature_count_max": "count",
    "corrected_frozen_feature_count": "count",
    "outer_fold_count": "count",
    "mean_pr_auc": "unitless",
    "std_pr_auc": "unitless",
    "mean_fraud_amount_recovered_at_1pct_yen": "JPY",
    "std_fraud_amount_recovered_at_1pct_yen": "JPY",
    "normalization_denominator_value_yen": "JPY",
    "normalized_amount_recovery_vs_all_features": "ratio",
    "selection_mean": "JPY",
    "selection_std": "JPY",
}
V13_HISTORICAL_ABLATION_METRIC_DEFINITIONS = {
    "feature_count_min": "minimum_raw_feature_count_across_outer_folds",
    "feature_count_max": "maximum_raw_feature_count_across_outer_folds",
    "corrected_frozen_feature_count": "corrected_frozen_raw_feature_count",
    "outer_fold_count": "development_temporal_outer_fold_count",
    "mean_pr_auc": f"mean_outer_fold_{V13_PR_AUC_DEFINITION}",
    "std_pr_auc": (
        f"sample_standard_deviation_outer_fold_{V13_PR_AUC_DEFINITION}"
    ),
    "mean_fraud_amount_recovered_at_1pct_yen": (
        "mean_outer_fold_fraud_amount_recovered_at_1pct_yen"
    ),
    "std_fraud_amount_recovered_at_1pct_yen": (
        "sample_standard_deviation_outer_fold_"
        "fraud_amount_recovered_at_1pct_yen"
    ),
    "normalization_denominator_value_yen": (
        "all_features_mean_fraud_amount_recovered_at_1pct_yen"
    ),
    "normalized_amount_recovery_vs_all_features": (
        "mean_amount_recovered_divided_by_all_features_mean_amount_recovered"
    ),
    "selection_mean": "mean_outer_fold_fraud_amount_recovered_at_1pct_yen",
    "selection_std": (
        "sample_standard_deviation_outer_fold_"
        "fraud_amount_recovered_at_1pct_yen"
    ),
}
POST_EXECUTION_CHANGE_AUDIT_SCHEMA = (
    "v13-post-execution-derived-change-audit-v1"
)
POST_EXECUTION_ALLOWED_CHANGED_PATHS = (
    "README.md",
    "docs/ARCHITECTURE_AND_ML_PROCESS.md",
    "docs/DATA_SOURCES_AND_RIGHTS.md",
    "docs/RUNBOOK.md",
    "scripts/assemble_v13_complete_manuscript_assets.py",
    "scripts/build_submission_release.py",
    "scripts/build_v13_submission_package.py",
    "scripts/generate_v12_manuscript_assets.py",
    "scripts/generate_v13_manuscript_assets.py",
    "scripts/validate_v13_submission.py",
    "src/japan_claims_anti_fraud/experiments/aggregate_revision.py",
    "src/japan_claims_anti_fraud/experiments/confirmatory_export.py",
    "tests/test_assemble_v13_complete_manuscript_assets.py",
    "tests/test_build_submission_release.py",
    "tests/test_build_v13_submission_package.py",
    "tests/test_confirmatory_export.py",
    "tests/test_generate_v12_manuscript_assets.py",
    "tests/test_generate_v13_manuscript_assets.py",
    "tests/test_prepare_v12_manuscript_artifacts.py",
    "tests/test_v12_multi_seed_aggregate.py",
    "tests/test_v12_release_builder.py",
    "tests/test_v13_corrected_historical.py",
    "tests/test_validate_v13_submission.py",
)
DERIVED_TOOL_PATHS = (
    "scripts/assemble_v13_complete_manuscript_assets.py",
    "scripts/generate_v12_manuscript_assets.py",
    "scripts/generate_v13_manuscript_assets.py",
    "src/japan_claims_anti_fraud/experiments/aggregate_revision.py",
    "src/japan_claims_anti_fraud/experiments/confirmatory_export.py",
)
CONFIRMATORY_PROTOCOL_PATH = "configs/confirmatory_protocol_202611.yaml"
V13_RELEASE_INVENTORY_PATH = "provenance/v13_release_inventory.json"
V12_SUPERSESSION_NOTICE_PATH = "V12_SUPERSESSION_NOTICE.md"
V13_RELEASE_README_PATH = "README.md"
V13_RELEASE_CONFIRMATORY_MANIFEST_PATH = (
    "confirmatory/evidence/confirmatory_evidence_manifest.json"
)
V13_RELEASE_HISTORICAL_MANIFEST_PATH = (
    "historical_corrected/aggregate_ten_scenario/"
    "ten_scenario_corrected_manifest.json"
)
V13_RELEASE_REQUIRED_PATHS = frozenset(
    {
        V13_RELEASE_README_PATH,
        V12_SUPERSESSION_NOTICE_PATH,
        V13_RELEASE_INVENTORY_PATH,
        V13_RELEASE_CONFIRMATORY_MANIFEST_PATH,
        V13_RELEASE_HISTORICAL_MANIFEST_PATH,
        "provenance/release_transform_manifest.json",
    }
)
V13_HISTORICAL_SCENARIO_IDS = (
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
V13_RELEASE_PRIMARY_AGGREGATE_FILES = (
    "multi_seed_summary.csv",
    "multi_seed_values.csv",
    "multi_seed_exclusions.csv",
    "multi_seed_fidelity_summary.csv",
    "multi_seed_fidelity_values.csv",
    "multi_seed_fraud_mechanism_summary.csv",
    "multi_seed_fraud_mechanism_values.csv",
    "multi_seed_fraud_subtype_summary.csv",
    "multi_seed_fraud_subtype_values.csv",
    "multi_seed_per_mechanism_summary.csv",
    "multi_seed_per_mechanism_values.csv",
    "multi_seed_manifest.json",
)
V13_RELEASE_CORRECTED_AGGREGATE_FILES = (
    "ten_scenario_corrected_values.csv",
    "ten_scenario_corrected_summary.csv",
    "ten_scenario_per_mechanism_values.csv",
    "ten_scenario_per_mechanism_summary.csv",
    "ten_scenario_corrected_manifest.json",
    "old_vs_corrected_leakage_comparison.csv",
    "old_vs_corrected_leakage_comparison.json",
    "primary_corrected_model_attribution.csv",
    "primary_corrected_permutation_importance.csv",
    "primary_corrected_ablation_summary.csv",
    "primary_corrected_diagnostic_metadata.json",
)
V13_RELEASE_CONFIRMATORY_EVIDENCE_FILES = (
    "confirmatory_calibration_curve.csv",
    "confirmatory_development_model_comparison.csv",
    "confirmatory_evidence_manifest.json",
    "confirmatory_result.csv",
    "confirmatory_threshold_metrics.csv",
    "confirmatory_top_k_curve.csv",
    "confirmatory_development_fold_metrics.csv",
    "confirmatory_development_ablation_summary.csv",
    "confirmatory_selected_hyperparameters.json",
)
V13_RELEASE_FEATURE_CONTRACT_FILES = (
    "final_feature_contract_audit.json",
    "model_categorical_value_provenance.csv",
    "clean_vs_injected_categorical_vocabulary.csv",
    "fraud_created_model_value_audit.csv",
    "episode_semantics_remediation_summary.json",
    "fitted_transformed_feature_audit.csv",
    "fitted_transformed_feature_contract.json",
)
V13_RELEASE_SCENARIO_MODEL_ESSENTIALS = (
    "experiment_manifest.json",
    "frozen_policy.json",
    "final_test_access.json",
    "split_manifest.json",
    "final_test_partition_evidence.json",
    "metrics_summary.csv",
    "model_feature_importance.csv",
    "permutation_importance.csv",
    "ablation_metrics.csv",
    "ablation_delta_vs_baseline.csv",
    "final_feature_contract_audit.json",
    "fitted_transformed_feature_audit.csv",
    "fitted_transformed_feature_contract.json",
)
SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS: Mapping[str, tuple[str, ...]] = {
    "confirmatory_result": (
        "confirmatory/evidence/confirmatory_result.csv",
    ),
    "development_model_comparison": (
        "confirmatory/evidence/"
        "confirmatory_development_model_comparison.csv",
    ),
    "fold_summary": (
        "confirmatory/evidence/"
        "confirmatory_development_fold_metrics.csv",
    ),
    "selected_hyperparameters": (
        "confirmatory/evidence/"
        "confirmatory_selected_hyperparameters.json",
    ),
    "threshold_metrics": (
        "confirmatory/evidence/confirmatory_threshold_metrics.csv",
    ),
    "top_k_curve": (
        "confirmatory/evidence/confirmatory_top_k_curve.csv",
    ),
    "calibration_curve": (
        "confirmatory/evidence/confirmatory_calibration_curve.csv",
    ),
    "feature_contract_summary": (
        "confirmatory/feature_contract/final_feature_contract_audit.json",
    ),
    "corrected_historical_five_seed_summary": (
        "historical_corrected/aggregate_primary/multi_seed_values.csv",
    ),
    "corrected_ten_scenario_summary": (
        "historical_corrected/aggregate_ten_scenario/"
        "ten_scenario_corrected_values.csv",
    ),
    "corrected_scenario_sensitivity_summary": (
        "historical_corrected/aggregate_ten_scenario/"
        "ten_scenario_corrected_values.csv",
    ),
    "mechanism_summary": (
        "historical_corrected/aggregate_ten_scenario/"
        "ten_scenario_per_mechanism_summary.csv",
    ),
    "subtype_summary": (
        "historical_corrected/aggregate_primary/"
        "multi_seed_fraud_subtype_summary.csv",
    ),
    "corrected_ablation_source": (
        "historical_corrected/aggregate_ten_scenario/"
        "primary_corrected_ablation_summary.csv",
    ),
}
SUPPLEMENTARY_ASSET_AUTHORITY_PATHS: Mapping[str, str] = {
    "quantitative_validation_source": (
        "tables/source_data/Table3_quantitative_validation_source.csv"
    ),
    "fraud_reconciliation": (
        "tables/source_data/Table1_fraud_accounting_source.csv"
    ),
}

LATEX_ROOT = "JDSA_404d6841_revised_manuscript_source"
SUPPLEMENTARY_ROOT = (
    "JDSA_404d6841_revision_supplementary_aggregate_source_data"
)
INTERNAL_MANIFEST = "PACKAGE_MANIFEST.json"
INTERNAL_CHECKSUMS = "SHA256SUMS.txt"

PACKAGE_FILES = (
    CLEAN_PDF,
    RESPONSE_PDF,
    MARKED_PDF,
    LATEX_ZIP,
    SUPPLEMENTARY_ZIP,
    OUTER_CHECKSUMS,
    UPLOAD_GUIDE,
    READINESS_REPORT,
)
JOURNAL_UPLOAD_FILES = (
    CLEAN_PDF,
    RESPONSE_PDF,
    MARKED_PDF,
    SUPPLEMENTARY_ZIP,
    LATEX_ZIP,
    OUTER_CHECKSUMS,
)
HASHED_JOURNAL_UPLOAD_FILES = JOURNAL_UPLOAD_FILES[:-1]
OUTER_HASHED_FILES = (
    CLEAN_PDF,
    RESPONSE_PDF,
    MARKED_PDF,
    LATEX_ZIP,
    SUPPLEMENTARY_ZIP,
    UPLOAD_GUIDE,
    READINESS_REPORT,
)

LATEX_ROLES = frozenset(
    {
        "final_clean_source",
        "latex_include",
        "bibliography",
        "journal_class_or_style",
        "final_figure",
        "table_source_csv",
        "figure_source_csv",
        "caption_metadata",
        "asset_manifest",
        "figure_generation_entry_point",
        "documentation",
    }
)
REQUIRED_LATEX_ROLES = frozenset(
    {
        "final_clean_source",
        "bibliography",
        "journal_class_or_style",
        "final_figure",
        "table_source_csv",
        "figure_source_csv",
        "caption_metadata",
        "asset_manifest",
        "figure_generation_entry_point",
    }
)
LATEX_ROLE_SUFFIXES: Mapping[str, frozenset[str]] = {
    "final_clean_source": frozenset({".tex"}),
    "latex_include": frozenset({".tex"}),
    "bibliography": frozenset({".bib"}),
    "journal_class_or_style": frozenset({".cls", ".sty", ".bst"}),
    "final_figure": frozenset(
        {".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg"}
    ),
    "table_source_csv": frozenset({".csv"}),
    "figure_source_csv": frozenset({".csv"}),
    "caption_metadata": frozenset({".csv", ".json", ".md", ".txt"}),
    "asset_manifest": frozenset({".json"}),
    "figure_generation_entry_point": frozenset({".py", ".sh", ".md"}),
    "documentation": frozenset({".md", ".txt"}),
}

SUPPLEMENTARY_ROLES = frozenset(
    {
        "confirmatory_result",
        "development_model_comparison",
        "fold_summary",
        "selected_hyperparameters",
        "threshold_metrics",
        "top_k_curve",
        "calibration_curve",
        "feature_contract_summary",
        "corrected_historical_five_seed_summary",
        "corrected_ten_scenario_summary",
        "corrected_scenario_sensitivity_summary",
        "mechanism_summary",
        "subtype_summary",
        "corrected_ablation_source",
        "quantitative_validation_source",
        "fraud_reconciliation",
        "source_to_table_figure_map",
        "hashes_and_run_ids",
    }
)
REQUIRED_SUPPLEMENTARY_ROLES = SUPPLEMENTARY_ROLES
SUPPLEMENTARY_SUFFIXES = frozenset({".csv", ".json", ".md", ".txt"})
AGGREGATION_LEVELS = frozenset(
    {
        "single_run_summary",
        "model_summary",
        "fold_summary",
        "hyperparameter_summary",
        "threshold_summary",
        "top_k_summary",
        "calibration_bin_summary",
        "feature_contract_summary",
        "seed_summary",
        "scenario_summary",
        "mechanism_summary",
        "subtype_summary",
        "ablation_summary",
        "validation_summary",
        "fraud_reconciliation_summary",
        "source_map",
        "provenance",
    }
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_INCLUDEGRAPHICS_RE = re.compile(
    r"\\includegraphics(?:\s*\[[^\]]*\])?\s*\{([^{}]+)\}"
)
_LATEX_INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^{}]+)\}")
_LOCAL_ABSOLUTE_PATH_RE = re.compile(
    r"(?<![\w:])(?:"
    r"/(?:Users|Volumes|Library|home|private|tmp|var(?:/folders)?|root|opt|mnt|srv|workspace|data)"
    r"(?:/[^\s\"'<>]*)?"
    r"|[A-Za-z]:\\(?:Users|Documents and Settings|Temp|workspace|data)"
    r"\\[^\s\"'<>]+)"
)
_HIDDEN_OR_CACHE_PARTS = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".ipynb_checkpoints",
        ".ds_store",
    }
)
_PROHIBITED_ARCHIVE_PARTS = frozenset(
    {
        "cache",
        "caches",
        "private_audit",
        "row_level",
        "feature_mart",
        "fold_assignments",
        "predictions",
        "scores",
        "working_directory",
    }
)
_PROHIBITED_DATA_COLUMNS = frozenset(
    {
        "claim_id",
        "claim_identifier",
        "patient_id",
        "patient_identifier",
        "member_id",
        "beneficiary_id",
        "provider_id",
        "provider_identifier",
        "episode_id",
        "record_id",
        "row_id",
        "sample_id",
        "fold_assignment",
        "fold_assignments",
        "prediction",
        "predictions",
        "predicted_label",
        "predicted_probability",
        "score",
        "scores",
        "y_true",
        "y_pred",
        "y_score",
    }
)
_PROHIBITED_COLUMN_TOKEN_RE = re.compile(
    r"(?:^|_)(?:"
    r"claim|patient|member|beneficiary|provider|episode|record|row|sample"
    r")(?:_|$).*(?:"
    r"id|identifier|number|key|code|uuid|token|hash"
    r")(?:_|$)"
    r"|(?:^|_)(?:"
    r"prediction|predictions|predicted|probability|probabilities|score|scores"
    r"|y_true|y_pred|y_score|fold|fold_assignment|fold_assignments"
    r")(?:_|$)"
)
_PROHIBITED_CLINICAL_COLUMN_TOKEN_RE = re.compile(
    r"(?:^|_)(?:"
    r"diagnosis|diagnostic|icd|procedure|medication|drug|prescription|"
    r"claim_line|claim_date|service_date|admission|discharge|patient_age|"
    r"patient_sex|member_zip|provider_specialty|provider_location|"
    r"facility|hospital|clinic"
    r")(?:_|$)"
)
_PROHIBITED_SYNTHETIC_ID_RE = re.compile(
    r"(?i)\b(?:(?:CLM|PAT|MBR|PRV|EP)[-_:][A-Z0-9]{3,}"
    r"|(?:CLAIM|PATIENT|MEMBER|PROVIDER|EPISODE)[-_:]"
    r"(?=[A-Z0-9]*\d)[A-Z0-9]{3,})\b"
)
_GENERIC_IDENTIFIER_VALUE_RE = re.compile(
    r"(?i)\b(?:"
    r"[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
    r"|(?:claim|patient|member|beneficiary|provider|episode|record|row|sample)"
    r"(?:_id)?[-_:](?=[a-z0-9]*\d)[a-z0-9]{3,}"
    r")\b"
)
_MAX_SUPPLEMENTARY_FILE_BYTES = 20 * 1024 * 1024
_MAX_SUPPLEMENTARY_TOTAL_BYTES = 100 * 1024 * 1024
_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
_GITHUB_RELEASE_URL_RE = re.compile(
    r"https://github\.com/"
    r"(?P<owner>[A-Za-z0-9_.-]+)/(?P<repository>[A-Za-z0-9_.-]+)/"
    r"releases/tag/(?P<tag>[A-Za-z0-9_.-]+)"
)
_GITHUB_REMOTE_RE = re.compile(
    r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
    r"(?P<owner>[A-Za-z0-9_.-]+)/(?P<repository>[A-Za-z0-9_.-]+?)(?:\.git)?"
)
_REPOSITORY_MUTATION_ROOTS = frozenset(
    {"src", "tests", "configs", "scripts", "benchmarks", "docs"}
)
_REPOSITORY_MUTATION_FILES = frozenset(
    {
        "README.md",
        ".gitignore",
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "poetry.lock",
        "uv.lock",
        "Pipfile",
        "Pipfile.lock",
    }
)
_CANONICAL_QA_SCHEMA = "v13-submission-prepackage-qa-v1"
_CANONICAL_QA_GATES = frozenset(
    {
        "repository_bound_test_evidence",
        "latex_citation_reference_closure",
        "placeholder_scan",
        "provenance_stale_value_scan",
        "asset_numeric_and_figure_reconciliation",
        "published_release_verification",
        "pdf_render_and_manual_visual_attestation",
    }
)
_CANONICAL_QA_COMMANDS = frozenset(
    {
        "full_pytest_suite",
        "v12_v13_regression_suite",
        "repository_quality_checks",
        "ruff_static_checks",
        "cli_smoke_workflow",
        "compile_clean_manuscript",
        "compile_marked_manuscript",
        "compile_reviewer_response",
    }
)
_PROVENANCE_POLICY_KEYS = frozenset(
    {
        "schema_version",
        "current_confirmatory_seed",
        "allowed_commit_ids",
        "allowed_sha256",
        "allowed_urls",
        "allowed_artifact_path_prefixes",
        "forbidden_literals",
        "superseded_seed_context_patterns",
        "scan_files",
        "required_occurrences",
        "required_test_command_names",
        "test_reporting_files",
    }
)
_ARTIFACT_PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"(?:outputs/revision_runs|revision_work|revision_release|release)/"
    r"[A-Za-z0-9_.@/+:-]+"
)
CANONICAL_FIGURE_IDS = (
    "Fig1_pipeline_flow",
    "Fig2_model_comparison",
    "Fig3_top1pct_amount",
    "Fig4_feature_importance",
    "Fig5_permutation_importance",
    "Fig6_topk_recovery_curve",
    "Fig7_calibration_curve",
    "Fig8_ablation",
)
CANONICAL_TABLE_IDS = (
    "Table1_fraud_accounting",
    "Table2_scale_runtime_multiseed",
    "Table3_quantitative_validation",
    "Table4_temporal_model_evaluation",
    "Table5_operational_thresholds",
    "Table6_mechanism_challenge",
    "Table7_sensitivity_comparator",
    "Table8_temporal_ablation",
)
CANONICAL_ASSET_PATHS = frozenset(
    {
        *(
            f"figures/{asset_id}{suffix}"
            for asset_id in CANONICAL_FIGURE_IDS
            for suffix in (".png", ".pdf")
        ),
        *(
            f"figures/source_data/{asset_id}_source.csv"
            for asset_id in CANONICAL_FIGURE_IDS
        ),
        *(
            f"figures/captions/{asset_id}_caption.json"
            for asset_id in CANONICAL_FIGURE_IDS
        ),
        *(
            f"tables/{asset_id}.tex"
            for asset_id in CANONICAL_TABLE_IDS
        ),
        *(
            f"tables/source_data/{asset_id}_source.csv"
            for asset_id in CANONICAL_TABLE_IDS
        ),
    }
)
if len(CANONICAL_ASSET_PATHS) != 48:
    raise RuntimeError("The canonical v13 asset inventory must contain 48 files.")

# Each aggregate-only role has one closed path, format, column/key inventory,
# and grain.  No caller-defined columns or opaque "extra evidence" files are
# accepted.
_SUPPLEMENTARY_ROLE_SCHEMAS: Mapping[str, Mapping[str, object]] = {
    "confirmatory_result": {
        "suffix": ".csv",
        "columns": (
            "scenario_id",
            "scenario_seed",
            "combined_run_id",
            "selected_model",
            "pr_auc",
            "pr_auc_definition",
            "final_test_access_count",
            "final_test_access_limit",
            "final_test_access_ledger_sha256",
        ),
        "exact_rows": 1,
        "unique_by": ("scenario_id",),
        "scope": "confirmatory",
    },
    "development_model_comparison": {
        "suffix": ".csv",
        "columns": ("run_id", "scenario_id", "model", "selection_metric"),
        "min_rows": 1,
        "max_rows": 20,
        "unique_by": ("scenario_id", "model"),
        "scope": "confirmatory",
    },
    "fold_summary": {
        "suffix": ".csv",
        "columns": ("run_id", "fold", "pr_auc"),
        "exact_rows": 5,
        "unique_by": ("fold",),
        "scope": "confirmatory",
        "permitted_sensitive": {"fold"},
    },
    "selected_hyperparameters": {
        "suffix": ".json",
        "keys": (
            "run_id",
            "scenario_seed",
            "selected_model",
            "hyperparameters",
        ),
        "scope": "confirmatory",
    },
    "threshold_metrics": {
        "suffix": ".csv",
        "columns": (
            "run_id",
            "threshold_strategy",
            "threshold",
            "selected_for_operation",
            "precision",
            "recall",
        ),
        "exact_rows": 5,
        "unique_by": ("threshold_strategy",),
        "scope": "confirmatory",
    },
    "top_k_curve": {
        "suffix": ".csv",
        "columns": ("run_id", "k_fraction", "precision", "recall"),
        "min_rows": 1,
        "max_rows": 200,
        "unique_by": ("k_fraction",),
        "scope": "confirmatory",
    },
    "calibration_curve": {
        "suffix": ".csv",
        "columns": (
            "run_id",
            "bin",
            "mean_predicted_probability",
            "observed_prevalence",
        ),
        "min_rows": 1,
        "max_rows": 100,
        "unique_by": ("bin",),
        "scope": "confirmatory",
        "permitted_sensitive": {"mean_predicted_probability"},
    },
    "feature_contract_summary": {
        "suffix": ".json",
        "keys": ("run_id", "status", "blocked_value_count"),
        "scope": "confirmatory",
    },
    "corrected_historical_five_seed_summary": {
        "suffix": ".csv",
        "columns": (
            "aggregate_run_id",
            "seed",
            "pr_auc",
            "pr_auc_definition",
        ),
        "exact_rows": 5,
        "unique_by": ("seed",),
        "scope": "historical",
    },
    "corrected_ten_scenario_summary": {
        "suffix": ".csv",
        "columns": (
            "aggregate_run_id",
            "scenario_id",
            "seed",
            "pr_auc",
            "pr_auc_definition",
        ),
        "exact_rows": 10,
        "unique_by": ("scenario_id",),
        "scope": "historical",
    },
    "corrected_scenario_sensitivity_summary": {
        "suffix": ".csv",
        "columns": (
            "aggregate_run_id",
            "scenario_id",
            "metric",
            "metric_unit",
            "metric_definition",
            "value",
        ),
        "exact_rows": 70,
        "unique_by": ("scenario_id", "metric"),
        "scope": "historical",
    },
    "mechanism_summary": {
        "suffix": ".csv",
        "columns": (
            "aggregate_run_id",
            "mechanism",
            "metric",
            "metric_unit",
            "metric_definition",
            "value",
        ),
        "min_rows": 1,
        "max_rows": 200,
        "unique_by": ("mechanism", "metric"),
        "scope": "historical",
    },
    "subtype_summary": {
        "suffix": ".csv",
        "columns": (
            "aggregate_run_id",
            "subtype",
            "metric",
            "metric_unit",
            "metric_definition",
            "value",
        ),
        "min_rows": 1,
        "max_rows": 500,
        "unique_by": ("subtype", "metric"),
        "scope": "historical",
    },
    "corrected_ablation_source": {
        "suffix": ".csv",
        "columns": (
            "aggregate_run_id",
            "ablation",
            "metric",
            "metric_unit",
            "metric_definition",
            "value",
        ),
        "exact_rows": 108,
        "unique_by": ("ablation", "metric"),
        "scope": "historical",
    },
    "quantitative_validation_source": {
        "suffix": ".csv",
        "columns": (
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
        "exact_rows": 300,
        "unique_by": (
            "evidence_class",
            "metric_or_check",
            "dataset_scope",
        ),
        "nullable_columns": (
            "numerator",
            "denominator",
            "value",
            "configured_threshold",
            "expected_fraud_signal_count",
            "unjustified_failure_count",
            "rows_failed",
            "interpretation",
        ),
        "scope": "canonical_asset",
    },
    "fraud_reconciliation": {
        "suffix": ".csv",
        "columns": (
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
        "exact_rows": 9,
        "unique_by": ("fraud_mechanism",),
        "scope": "canonical_asset",
    },
    "source_to_table_figure_map": {
        "suffix": ".csv",
        "columns": (
            "source_artifact",
            "manuscript_artifact",
            "source_sha256",
            "confirmatory_run_id",
            "historical_aggregate_run_id",
        ),
        "exact_rows": 16,
        "unique_by": ("manuscript_artifact",),
        "scope": "both",
    },
    "hashes_and_run_ids": {
        "suffix": ".json",
        "keys": (
            "confirmatory_run_id",
            "historical_aggregate_run_id",
            "artifact_sha256",
        ),
        "scope": "both",
    },
}
_SUPPLEMENTARY_ROLE_AGGREGATION_LEVEL: Mapping[str, str] = {
    "confirmatory_result": "single_run_summary",
    "development_model_comparison": "model_summary",
    "fold_summary": "fold_summary",
    "selected_hyperparameters": "hyperparameter_summary",
    "threshold_metrics": "threshold_summary",
    "top_k_curve": "top_k_summary",
    "calibration_curve": "calibration_bin_summary",
    "feature_contract_summary": "feature_contract_summary",
    "corrected_historical_five_seed_summary": "seed_summary",
    "corrected_ten_scenario_summary": "scenario_summary",
    "corrected_scenario_sensitivity_summary": "scenario_summary",
    "mechanism_summary": "mechanism_summary",
    "subtype_summary": "subtype_summary",
    "corrected_ablation_source": "ablation_summary",
    "quantitative_validation_source": "validation_summary",
    "fraud_reconciliation": "fraud_reconciliation_summary",
    "source_to_table_figure_map": "source_map",
    "hashes_and_run_ids": "provenance",
}

_HISTORICAL_SEED_BY_SCENARIO = {
    scenario_id: int(re.search(r"seed_(\d+)$", scenario_id).group(1))
    for scenario_id in V13_HISTORICAL_SCENARIO_IDS
}


@dataclass(frozen=True)
class ArchiveInput:
    """One explicitly supplied archive member."""

    source: Path
    archive_path: str
    role: str
    aggregation_level: str | None = None


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _require_mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return value


def _require_list(value: object, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a JSON array.")
    return value


def _require_exact_keys(
    value: Mapping[str, Any],
    keys: Iterable[str],
    label: str,
) -> None:
    expected = set(keys)
    observed = set(value)
    if observed != expected:
        raise ValueError(
            f"{label} keys differ from the closed schema; "
            f"missing={sorted(expected - observed)}, "
            f"unexpected={sorted(observed - expected)}."
        )


def _require_nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string.")
    return value.strip()


def _require_sha256(value: object, label: str) -> str:
    text = _require_nonempty_string(value, label)
    if _SHA256_RE.fullmatch(text) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest.")
    return text


def _require_commit(value: object, label: str) -> str:
    text = _require_nonempty_string(value, label)
    if _COMMIT_RE.fullmatch(text) is None:
        raise ValueError(f"{label} must be a lowercase Git commit object ID.")
    return text


def _validate_archive_path(value: object, label: str) -> str:
    text = _require_nonempty_string(value, label)
    if "\\" in text or ":" in text or any(ord(character) < 32 for character in text):
        raise ValueError(f"{label} must use POSIX separators.")
    path = PurePosixPath(text)
    if path.is_absolute() or str(path) != text:
        raise ValueError(f"{label} must be a normalized relative POSIX path.")
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{label} contains an unsafe path component.")
    for part in path.parts:
        lowered = part.lower()
        if part.startswith(".") or lowered in _HIDDEN_OR_CACHE_PARTS:
            raise ValueError(f"{label} contains a hidden/cache path component.")
        normalized = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")
        if normalized in _PROHIBITED_ARCHIVE_PARTS:
            raise ValueError(f"{label} has prohibited row-level/cache semantics.")
    return text


def _validate_source_file(path_value: object, label: str) -> Path:
    text = _require_nonempty_string(path_value, label)
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{label} must be an explicit absolute path.")
    if path.is_symlink():
        raise ValueError(f"{label} may not be a symbolic link.")
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    if resolved.name.startswith(".") or resolved.name.lower() in _HIDDEN_OR_CACHE_PARTS:
        raise ValueError(f"{label} may not name a hidden/cache file.")
    return resolved


def _normalized_field_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _validate_no_local_paths(text: str, label: str) -> None:
    match = _LOCAL_ABSOLUTE_PATH_RE.search(text)
    if match:
        raise ValueError(
            f"{label} contains a local absolute path: {match.group(0)!r}."
        )


def _load_utf8(path: Path, label: str) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8.") from exc
    if "\x00" in text:
        raise ValueError(f"{label} contains a NUL byte.")
    _validate_no_local_paths(text, label)
    return text


def _validate_csv_payload(path: Path, label: str) -> None:
    text = _load_utf8(path, label)
    _validate_csv_text(text, label)


def _validate_csv_text(
    text: str,
    label: str,
    *,
    permitted_sensitive: frozenset[str] = frozenset(),
) -> None:
    try:
        rows = csv.reader(text.splitlines())
        header = next(rows)
    except (csv.Error, StopIteration) as exc:
        raise ValueError(f"{label} is not a non-empty CSV.") from exc
    if not header or any(not column.strip() for column in header):
        raise ValueError(f"{label} has an empty CSV header.")
    normalized = {_normalized_field_name(column) for column in header}
    blocked = sorted(normalized & _PROHIBITED_DATA_COLUMNS)
    blocked.extend(
        sorted(
            column
            for column in normalized
            if _PROHIBITED_COLUMN_TOKEN_RE.search(column)
            and column not in permitted_sensitive
            and column
            not in {
                "brier_score",
                "mean_brier_score",
                "std_brier_score",
                "calibration_score",
            }
        )
    )
    if blocked:
        raise ValueError(
            f"{label} exposes prohibited row-level fields: {sorted(set(blocked))}."
        )
    if _PROHIBITED_SYNTHETIC_ID_RE.search(
        text
    ) or _GENERIC_IDENTIFIER_VALUE_RE.search(text):
        raise ValueError(f"{label} contains row-level synthetic identifiers.")


def _walk_json_keys(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_json_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json_keys(child)


def _validate_json_payload(path: Path, label: str) -> None:
    text = _load_utf8(path, label)
    _validate_json_text(text, label)


def _validate_json_text(
    text: str,
    label: str,
    *,
    permitted_field_names: frozenset[str] = frozenset(),
) -> None:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON.") from exc
    blocked = sorted(
        {
            _normalized_field_name(key)
            for key in _walk_json_keys(payload)
            if (
                _normalized_field_name(key) in _PROHIBITED_DATA_COLUMNS
                or _PROHIBITED_COLUMN_TOKEN_RE.search(
                    _normalized_field_name(key)
                )
            )
            and _normalized_field_name(key)
            not in {
                "brier_score",
                "mean_brier_score",
                "std_brier_score",
                "calibration_score",
            }
            and _normalized_field_name(key) not in permitted_field_names
        }
    )
    if blocked:
        raise ValueError(
            f"{label} exposes prohibited row-level JSON fields: {blocked}."
        )
    if _PROHIBITED_SYNTHETIC_ID_RE.search(
        text
    ) or _GENERIC_IDENTIFIER_VALUE_RE.search(text):
        raise ValueError(f"{label} contains row-level synthetic identifiers.")


def _validate_text_payload(path: Path, label: str) -> None:
    text = _load_utf8(path, label)
    if _PROHIBITED_SYNTHETIC_ID_RE.search(
        text
    ) or _GENERIC_IDENTIFIER_VALUE_RE.search(text):
        raise ValueError(f"{label} contains row-level synthetic identifiers.")


def _validate_latex_entry_content(entry: ArchiveInput) -> None:
    suffix = entry.source.suffix.lower()
    if suffix == ".csv":
        _validate_csv_payload(entry.source, f"LaTeX input {entry.archive_path}")
    elif suffix == ".json":
        _validate_json_payload(entry.source, f"LaTeX input {entry.archive_path}")
    elif suffix in {".tex", ".bib", ".cls", ".sty", ".bst", ".svg", ".py", ".sh", ".md", ".txt"}:
        _load_utf8(entry.source, f"LaTeX input {entry.archive_path}")
    elif suffix == ".pdf":
        _validate_pdf(entry.source, f"LaTeX input {entry.archive_path}")
    elif suffix not in {".pdf", ".png", ".jpg", ".jpeg", ".eps"}:
        raise ValueError(
            f"Unsupported LaTeX archive format for {entry.archive_path}."
        )


def _finite_number(value: str, *, field: str, label: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"{label} has nonnumeric {field}.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} has non-finite {field}.")
    return number


def _validate_supplementary_csv_semantics(
    *,
    role: str,
    rows: Sequence[Mapping[str, str]],
    label: str,
) -> None:
    """Enforce the fixed aggregate meaning and grain for each CSV role."""

    if role == "confirmatory_result":
        row = rows[0]
        if (
            row["scenario_id"] != "confirmatory_seed_202611"
            or row["scenario_seed"] != str(CONFIRMATORY_SEED)
            or row["pr_auc_definition"]
            != "sklearn_average_precision_score_non_interpolated"
            or row["final_test_access_count"] != "1"
            or row["final_test_access_limit"] != "1"
            or _SHA256_RE.fullmatch(
                row["final_test_access_ledger_sha256"]
            )
            is None
            or not row["selected_model"]
        ):
            raise ValueError(
                f"{label} does not identify the exact confirmatory scenario "
                "PR-AUC estimand, frozen model, and single-access ledger."
            )
    if role in {
        "corrected_historical_five_seed_summary",
        "corrected_ten_scenario_summary",
    } and {
        row["pr_auc_definition"] for row in rows
    } != {V13_PR_AUC_DEFINITION}:
        raise ValueError(
            f"{label} does not preserve the corrected historical PR-AUC "
            "estimand."
        )
    if role == "corrected_scenario_sensitivity_summary" and any(
        row["metric_unit"]
        != V13_HISTORICAL_TABLE_METRIC_UNITS.get(row["metric"])
        or row["metric_definition"]
        != V13_HISTORICAL_TABLE_METRIC_DEFINITIONS.get(row["metric"])
        for row in rows
    ):
        raise ValueError(
            f"{label} has stale historical metric units or definitions."
        )
    if role == "mechanism_summary" and any(
        row["metric_unit"]
        != V13_HISTORICAL_MECHANISM_METRIC_UNITS.get(row["metric"])
        or row["metric_definition"]
        != V13_HISTORICAL_MECHANISM_METRIC_DEFINITIONS.get(row["metric"])
        for row in rows
    ):
        raise ValueError(
            f"{label} has stale mechanism metric units or definitions."
        )
    if role == "subtype_summary" and any(
        row["metric_unit"]
        != V13_HISTORICAL_SUBTYPE_METRIC_UNITS.get(row["metric"])
        or row["metric_definition"]
        != V13_HISTORICAL_SUBTYPE_METRIC_DEFINITIONS.get(row["metric"])
        for row in rows
    ):
        raise ValueError(
            f"{label} has stale subtype metric units or definitions."
        )
    if role == "corrected_ablation_source" and any(
        row["metric_unit"]
        != V13_HISTORICAL_ABLATION_METRIC_UNITS.get(row["metric"])
        or row["metric_definition"]
        != V13_HISTORICAL_ABLATION_METRIC_DEFINITIONS.get(row["metric"])
        for row in rows
    ):
        raise ValueError(
            f"{label} has stale ablation metric units or definitions."
        )
    if role == "development_model_comparison" and (
        {row["scenario_id"] for row in rows}
        != {"confirmatory_seed_202611"}
        or {row["selection_metric"] for row in rows}
        != {"fraud_amount_recovered_at_1pct"}
    ):
        raise ValueError(
            f"{label} does not preserve the sealed development objective."
        )
    if role == "fold_summary":
        folds = sorted(
            int(_finite_number(row["fold"], field="fold", label=label))
            for row in rows
        )
        if any(
            not _finite_number(row["fold"], field="fold", label=label).is_integer()
            for row in rows
        ) or folds != list(range(1, len(rows) + 1)):
            raise ValueError(
                f"{label} fold grain must be contiguous and one-based."
            )
    if role in {"threshold_metrics", "top_k_curve"}:
        field = "threshold" if role == "threshold_metrics" else "k_fraction"
        values = [
            _finite_number(row[field], field=field, label=label)
            for row in rows
        ]
        if values != sorted(values):
            raise ValueError(
                f"{label} must be ordered monotonically by {field}."
            )
    if role == "threshold_metrics":
        expected_strategies = {
            "fixed_0_50",
            "youden_j",
            "max_f1",
            "cost_sensitive",
            "top_1pct",
        }
        selected = [
            row
            for row in rows
            if row["selected_for_operation"].strip().lower()
            in {"true", "1", "yes"}
        ]
        booleans_valid = all(
            row["selected_for_operation"].strip().lower()
            in {"true", "false", "1", "0", "yes", "no"}
            for row in rows
        )
        if (
            {row["threshold_strategy"] for row in rows}
            != expected_strategies
            or len(selected) != 1
            or not booleans_valid
        ):
            raise ValueError(
                f"{label} does not contain the exact five frozen threshold "
                "strategies and one selected operating threshold."
            )
    if role == "calibration_curve":
        bins = [
            _finite_number(row["bin"], field="bin", label=label)
            for row in rows
        ]
        if (
            any(not value.is_integer() or value < 0 for value in bins)
            or bins != sorted(bins)
        ):
            raise ValueError(
                f"{label} calibration bins must be ordered nonnegative integers."
            )
    if role == "corrected_historical_five_seed_summary":
        expected_seeds = {"202604", "202605", "202606", "202607", "202608"}
        if {row["seed"] for row in rows} != expected_seeds:
            raise ValueError(
                f"{label} must contain the exact five corrected historical seeds."
            )
    if role == "corrected_ten_scenario_summary":
        observed = {row["scenario_id"]: row["seed"] for row in rows}
        expected = {
            scenario_id: str(seed)
            for scenario_id, seed in _HISTORICAL_SEED_BY_SCENARIO.items()
        }
        if observed != expected:
            raise ValueError(
                f"{label} must contain the exact ten corrected scenario/seed "
                "identities."
            )
    if role == "corrected_scenario_sensitivity_summary":
        expected_metrics = {
            "pr_auc",
            "roc_auc",
            "brier_score",
            "ece",
            "precision_at_1pct",
            "recall_at_1pct",
            "fraud_amount_recovered_at_1pct",
        }
        observed = {
            row["scenario_id"]: {
                candidate["metric"]
                for candidate in rows
                if candidate["scenario_id"] == row["scenario_id"]
            }
            for row in rows
        }
        if (
            set(observed) != set(V13_HISTORICAL_SCENARIO_IDS)
            or any(metrics != expected_metrics for metrics in observed.values())
        ):
            raise ValueError(
                f"{label} must contain all seven sensitivity metrics for the "
                "exact ten corrected scenarios."
            )
    if role == "corrected_ablation_source":
        expected_metrics = {
            "feature_count_min",
            "feature_count_max",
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
        }
        expected_ablations = {
            "all_features",
            "minus_graph",
            "minus_temporal",
            "minus_clinical",
            "minus_amount",
            "only_amount",
            "only_graph",
            "only_temporal",
            "only_japan_reference_calibrated",
        }
        observed = {
            row["ablation"]: {
                candidate["metric"]
                for candidate in rows
                if candidate["ablation"] == row["ablation"]
            }
            for row in rows
        }
        if (
            set(observed) != expected_ablations
            or any(metrics != expected_metrics for metrics in observed.values())
        ):
            raise ValueError(
                f"{label} must contain all twelve metrics for the exact nine "
                "pre-final ablation groups."
            )
    if role in {
        "corrected_scenario_sensitivity_summary",
        "mechanism_summary",
        "subtype_summary",
        "corrected_ablation_source",
    }:
        for row in rows:
            _finite_number(row["value"], field="value", label=label)


def _validate_supplementary_schema_text(
    text: str,
    *,
    role: str,
    suffix: str,
    label: str,
) -> None:
    schema = _SUPPLEMENTARY_ROLE_SCHEMAS[role]
    if suffix != schema["suffix"]:
        raise ValueError(
            f"{label} must use the closed {schema['suffix']} schema for "
            f"role {role!r}."
        )
    if suffix == ".csv":
        try:
            parsed_rows = list(csv.reader(text.splitlines()))
        except csv.Error as exc:
            raise ValueError(f"{label} is not valid CSV.") from exc
        if len(parsed_rows) < 2:
            raise ValueError(f"{label} must contain a header and aggregate rows.")
        normalized_header = tuple(
            _normalized_field_name(column) for column in parsed_rows[0]
        )
        if (
            any(not column for column in normalized_header)
            or len(set(normalized_header)) != len(normalized_header)
        ):
            raise ValueError(f"{label} has blank or duplicate normalized columns.")
        permitted_sensitive = set(schema.get("permitted_sensitive", set()))
        for column in normalized_header:
            if (
                (
                    _PROHIBITED_COLUMN_TOKEN_RE.search(column)
                    or _PROHIBITED_CLINICAL_COLUMN_TOKEN_RE.search(column)
                )
                and column not in permitted_sensitive
                and column
                not in {
                    "brier_score",
                    "mean_brier_score",
                    "std_brier_score",
                    "calibration_score",
                }
            ):
                raise ValueError(
                    f"{label} exposes prohibited row-level field {column!r}."
                )
        _validate_csv_text(
            text,
            label,
            permitted_sensitive=frozenset(permitted_sensitive),
        )
        expected_columns = tuple(schema.get("columns", ()))
        if normalized_header != expected_columns:
            raise ValueError(
                f"{label} does not match the exact closed role schema; "
                f"expected={list(expected_columns)}, "
                f"observed={list(normalized_header)}."
            )
        reader = csv.DictReader(text.splitlines())
        rows = [
            {
                _normalized_field_name(str(key)): (
                    "" if value is None else str(value).strip()
                )
                for key, value in row.items()
            }
            for row in reader
        ]
        nullable_columns = set(schema.get("nullable_columns", ()))
        if any(
            set(row) != set(expected_columns)
            or any(
                value == "" and column not in nullable_columns
                for column, value in row.items()
            )
            for row in rows
        ):
            raise ValueError(
                f"{label} has a ragged row or blank closed-schema value."
            )
        exact_rows = schema.get("exact_rows")
        min_rows = int(schema.get("min_rows", 1))
        max_rows = int(schema.get("max_rows", exact_rows or min_rows))
        if (
            exact_rows is not None
            and len(rows) != exact_rows
        ) or (
            exact_rows is None
            and not min_rows <= len(rows) <= max_rows
        ):
            raise ValueError(
                f"{label} violates the closed role cardinality; "
                f"rows={len(rows)}, exact={exact_rows}, minimum={min_rows}, "
                f"maximum={max_rows}."
            )
        unique_by = tuple(schema.get("unique_by", ()))
        if unique_by:
            grain = [tuple(row[field] for field in unique_by) for row in rows]
            if len(set(grain)) != len(grain):
                raise ValueError(
                    f"{label} violates the unique aggregate grain "
                    f"{list(unique_by)}."
                )
        unit_interval_fields = {
            "pr_auc",
            "precision",
            "recall",
            "threshold",
            "k_fraction",
            "mean_predicted_probability",
            "observed_prevalence",
        }
        for row_number, row in enumerate(rows, start=2):
            for field in unit_interval_fields & set(row):
                try:
                    value = float(row[field])
                except ValueError as exc:
                    raise ValueError(
                        f"{label} row {row_number} has nonnumeric {field}."
                    ) from exc
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ValueError(
                        f"{label} row {row_number} has out-of-range {field}."
                    )
        _validate_supplementary_csv_semantics(
            role=role,
            rows=rows,
            label=label,
        )
    elif suffix == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} is not valid JSON.") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{label} must contain one aggregate JSON object.")
        normalized_keys = tuple(
            _normalized_field_name(key) for key in payload
        )
        expected_keys = tuple(schema.get("keys", ()))
        if (
            len(set(normalized_keys)) != len(normalized_keys)
            or set(normalized_keys) != set(expected_keys)
        ):
            raise ValueError(
                f"{label} does not match the exact closed role schema; "
                f"expected={sorted(expected_keys)}, "
                f"observed={sorted(normalized_keys)}."
            )
        permitted_field_names = frozenset()
        if role == "hashes_and_run_ids":
            artifact_hashes = payload.get("artifact_sha256")
            if isinstance(artifact_hashes, dict):
                permitted_field_names = frozenset(
                    _normalized_field_name(key) for key in artifact_hashes
                )
        _validate_json_text(
            text,
            label,
            permitted_field_names=permitted_field_names,
        )
        if role == "feature_contract_summary" and (
            payload.get("status") != "PASS"
            or payload.get("blocked_value_count") != 0
        ):
            raise ValueError(
                f"{label} does not prove a zero-blocked-value feature contract."
            )
        if role == "selected_hyperparameters" and (
            payload.get("scenario_seed") != CONFIRMATORY_SEED
            or not isinstance(payload.get("selected_model"), str)
            or not payload["selected_model"]
            or not isinstance(payload.get("hyperparameters"), dict)
            or not payload["hyperparameters"]
        ):
            raise ValueError(
                f"{label} does not identify the sealed confirmatory model."
            )
    else:
        raise ValueError(f"{label} has no closed aggregate schema.")


def _validate_supplementary_entry_content(entry: ArchiveInput) -> None:
    label = f"Supplementary input {entry.archive_path}"
    size = entry.source.stat().st_size
    if size > _MAX_SUPPLEMENTARY_FILE_BYTES:
        raise ValueError(f"{label} exceeds the compact aggregate file limit.")
    text = _load_utf8(entry.source, label)
    _validate_supplementary_schema_text(
        text,
        role=entry.role,
        suffix=entry.source.suffix.lower(),
        label=label,
    )


def _parse_archive_entries(
    raw_entries: object,
    *,
    section_label: str,
    allowed_roles: frozenset[str],
    required_roles: frozenset[str],
    role_suffixes: Mapping[str, frozenset[str]] | None = None,
    supplementary: bool,
) -> list[ArchiveInput]:
    values = _require_list(raw_entries, f"{section_label}.files")
    if not values:
        raise ValueError(f"{section_label}.files may not be empty.")
    parsed: list[ArchiveInput] = []
    archive_paths: set[str] = set()
    observed_role_counts: dict[str, int] = {}
    for index, raw in enumerate(values):
        item = _require_mapping(raw, f"{section_label}.files[{index}]")
        expected_keys = (
            {"source", "archive_path", "role", "aggregation_level"}
            if supplementary
            else {"source", "archive_path", "role"}
        )
        _require_exact_keys(item, expected_keys, f"{section_label}.files[{index}]")
        role = _require_nonempty_string(
            item["role"], f"{section_label}.files[{index}].role"
        )
        if role not in allowed_roles:
            raise ValueError(
                f"{section_label}.files[{index}] uses unsupported role {role!r}."
            )
        observed_role_counts[role] = observed_role_counts.get(role, 0) + 1
        if supplementary and observed_role_counts[role] != 1:
            raise ValueError(
                f"{section_label} must contain exactly one entry for role "
                f"{role!r}."
            )
        archive_path = _validate_archive_path(
            item["archive_path"],
            f"{section_label}.files[{index}].archive_path",
        )
        if archive_path in archive_paths:
            raise ValueError(
                f"{section_label} has duplicate archive path {archive_path!r}."
            )
        archive_paths.add(archive_path)
        source = _validate_source_file(
            item["source"], f"{section_label}.files[{index}].source"
        )
        suffix = PurePosixPath(archive_path).suffix.lower()
        if source.suffix.lower() != suffix:
            raise ValueError(
                f"{section_label} source and archive suffix differ for "
                f"{archive_path!r}."
            )
        if role_suffixes is not None and suffix not in role_suffixes[role]:
            raise ValueError(
                f"{archive_path!r} has a disallowed suffix for role {role!r}."
            )
        aggregation_level: str | None = None
        if supplementary:
            if suffix not in SUPPLEMENTARY_SUFFIXES:
                raise ValueError(
                    f"Supplementary entry {archive_path!r} has unsafe suffix."
                )
            aggregation_level = _require_nonempty_string(
                item["aggregation_level"],
                f"{section_label}.files[{index}].aggregation_level",
            )
            if aggregation_level not in AGGREGATION_LEVELS:
                raise ValueError(
                    f"Unsupported aggregation level {aggregation_level!r}."
                )
            expected_schema = _SUPPLEMENTARY_ROLE_SCHEMAS[role]
            expected_path = f"evidence/{role}{expected_schema['suffix']}"
            if archive_path != expected_path:
                raise ValueError(
                    f"Supplementary role {role!r} must use the closed archive "
                    f"path {expected_path!r}."
                )
            expected_level = _SUPPLEMENTARY_ROLE_AGGREGATION_LEVEL[role]
            if aggregation_level != expected_level:
                raise ValueError(
                    f"Supplementary role {role!r} must use aggregation level "
                    f"{expected_level!r}."
                )
        parsed_entry = ArchiveInput(
            source=source,
            archive_path=archive_path,
            role=role,
            aggregation_level=aggregation_level,
        )
        if supplementary:
            _validate_supplementary_entry_content(parsed_entry)
        else:
            _validate_latex_entry_content(parsed_entry)
        parsed.append(parsed_entry)
    observed_roles = {entry.role for entry in parsed}
    missing_roles = sorted(required_roles - observed_roles)
    if missing_roles:
        raise ValueError(
            f"{section_label} is missing required roles: {missing_roles}."
        )
    if supplementary and len(parsed) != len(required_roles):
        raise ValueError(
            f"{section_label} must contain exactly one file for every closed role."
        )
    return sorted(parsed, key=lambda entry: entry.archive_path)


def _validate_supplementary_run_binding(
    entries: Sequence[ArchiveInput],
    *,
    confirmatory_run_id: str,
    historical_aggregate_run_id: str,
) -> None:
    """Bind every aggregate file to the exact current run identities."""

    for entry in entries:
        _validate_supplementary_text_run_binding(
            entry.source.read_text(encoding="utf-8"),
            role=entry.role,
            suffix=entry.source.suffix.lower(),
            confirmatory_run_id=confirmatory_run_id,
            historical_aggregate_run_id=historical_aggregate_run_id,
        )


def _validate_supplementary_text_run_binding(
    text: str,
    *,
    role: str,
    suffix: str,
    confirmatory_run_id: str,
    historical_aggregate_run_id: str,
) -> None:
    schema = _SUPPLEMENTARY_ROLE_SCHEMAS[role]
    scope = schema["scope"]
    if suffix == ".csv":
        rows = list(csv.DictReader(text.splitlines()))
        if not rows:
            raise ValueError(
                f"Supplementary role {role!r} has no aggregate rows."
            )
        normalized_rows = [
            {
                _normalized_field_name(key): str(value)
                for key, value in row.items()
            }
            for row in rows
        ]
        if scope in {"confirmatory", "both"}:
            field = (
                "combined_run_id"
                if role == "confirmatory_result"
                else "confirmatory_run_id"
                if scope == "both"
                else "run_id"
            )
            if any(
                row.get(field) != confirmatory_run_id
                for row in normalized_rows
            ):
                raise ValueError(
                    f"Supplementary role {role!r} is not bound to the exact "
                    "confirmatory run."
                )
        if scope in {"historical", "both"}:
            field = (
                "historical_aggregate_run_id"
                if scope == "both"
                else "aggregate_run_id"
            )
            if any(
                row.get(field) != historical_aggregate_run_id
                for row in normalized_rows
            ):
                raise ValueError(
                    f"Supplementary role {role!r} is not bound to the exact "
                    "corrected historical aggregate."
                )
        if role == "confirmatory_result":
            try:
                seeds = [
                    int(row.get("scenario_seed", "-1"))
                    for row in normalized_rows
                ]
            except ValueError as exc:
                raise ValueError(
                    "The supplementary confirmatory seed is not an integer."
                ) from exc
            if any(seed != CONFIRMATORY_SEED for seed in seeds):
                raise ValueError(
                    "The supplementary confirmatory result has the wrong seed."
                )
        return
    payload = _require_mapping(
        json.loads(text), f"supplementary role {role}"
    )
    if scope in {"confirmatory", "both"}:
        field = "confirmatory_run_id" if scope == "both" else "run_id"
        if str(payload.get(field, "")) != confirmatory_run_id:
            raise ValueError(
                f"Supplementary role {role!r} is not bound to the exact "
                "confirmatory run."
            )
    if scope in {"historical", "both"} and (
        str(payload.get("historical_aggregate_run_id", ""))
        != historical_aggregate_run_id
    ):
        raise ValueError(
            f"Supplementary role {role!r} is not bound to the exact corrected "
            "historical aggregate."
        )
    if (
        role == "selected_hyperparameters"
        and payload.get("scenario_seed") != CONFIRMATORY_SEED
    ):
        raise ValueError("Selected-hyperparameter evidence has the wrong seed.")


def _canonical_csv_projection(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(columns),
        extrasaction="raise",
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        if set(row) != set(columns):
            raise ValueError(
                "Release authority projection produced a noncanonical row."
            )
        writer.writerow({column: row[column] for column in columns})
    return buffer.getvalue().encode("utf-8")


def _release_csv_rows(
    archive: zipfile.ZipFile,
    path: str,
    *,
    required_columns: Iterable[str],
    nullable_required_columns: Iterable[str] = (),
) -> tuple[bytes, list[dict[str, str]]]:
    payload = archive.read(path)
    try:
        text = payload.decode("utf-8-sig")
        reader = csv.DictReader(text.splitlines())
        if reader.fieldnames is None:
            raise ValueError("missing header")
        normalized = tuple(
            _normalized_field_name(column) for column in reader.fieldnames
        )
        if len(normalized) != len(set(normalized)) or any(
            not column for column in normalized
        ):
            raise ValueError("duplicate or blank normalized header")
        rows = []
        for raw in reader:
            if None in raw:
                raise ValueError("ragged row")
            rows.append(
                {
                    normalized[index]: (
                        ""
                        if raw.get(source_column) is None
                        else str(raw[source_column]).strip()
                    )
                    for index, source_column in enumerate(reader.fieldnames)
                }
            )
    except (UnicodeError, csv.Error, ValueError) as exc:
        raise ValueError(
            f"Production release authority is not valid CSV: {path}."
        ) from exc
    required = set(required_columns)
    nullable = set(nullable_required_columns)
    if not nullable.issubset(required):
        raise ValueError(
            "Release authority nullable columns are not required columns."
        )
    if (
        not rows
        or not required.issubset(normalized)
        or any(
            any(
                not row.get(column)
                for column in required - nullable
            )
            for row in rows
        )
    ):
        raise ValueError(
            f"Production release authority lacks required values: {path}."
        )
    return payload, rows


def _release_json_object(
    archive: zipfile.ZipFile,
    path: str,
) -> tuple[bytes, Mapping[str, Any]]:
    payload = archive.read(path)
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Production release authority is not valid JSON: {path}."
        ) from exc
    return payload, _require_mapping(
        value, f"production release authority {path}"
    )


def _project_release_supplementary_authorities(
    release_zip: Path,
    *,
    confirmatory_run_id: str,
    historical_aggregate_run_id: str,
    primary_diagnostic_run_id: str,
    confirmatory_access_ledger_sha256: str,
) -> tuple[dict[str, bytes], dict[str, dict[str, object]]]:
    """Deterministically project fixed production members to compact roles."""

    payloads: dict[str, bytes] = {}
    records: dict[str, dict[str, object]] = {}

    def record_projection(
        role: str,
        authority_path: str,
        authority_payload: bytes,
        projection: bytes,
    ) -> None:
        payloads[role] = projection
        records[role] = {
            "schema_version": "v13-supplementary-authority-projection-v1",
            "role": role,
            "authority_archive_path": authority_path,
            "authority_public_sha256": _sha256_bytes(authority_payload),
            "projection_method": f"{role}-projection-v1",
            "projection_sha256": _sha256_bytes(projection),
            "projection_size_bytes": len(projection),
        }

    with zipfile.ZipFile(release_zip) as archive:
        selected_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "selected_hyperparameters"
        ][0]
        selected_payload, selected = _release_json_object(
            archive, selected_path
        )
        selected_model = _require_nonempty_string(
            selected.get("selected_model"),
            "release authority selected model",
        )
        selected_parameters = _require_mapping(
            selected.get("selected_hyperparameters"),
            "release authority selected hyperparameters",
        )
        if (
            selected.get("schema_version")
            != "confirmatory-selected-hyperparameters-v1"
            or selected.get("scenario_id") != "confirmatory_seed_202611"
            or selected.get("scenario_seed") != CONFIRMATORY_SEED
            or selected.get("run_id") != confirmatory_run_id
            or selected.get("selection_metric")
            != "fraud_amount_recovered_at_1pct"
            or selected.get("selection_scope")
            != "development_only_final_inner_temporal_cv"
            or selected.get("metric_fallback_permitted") is not False
            or selected.get("final_interval_used_for_selection") is not False
        ):
            raise ValueError(
                "Release authority selected-hyperparameter identity is stale."
            )
        selected_projection = _json_bytes(
            {
                "run_id": confirmatory_run_id,
                "scenario_seed": CONFIRMATORY_SEED,
                "selected_model": selected_model,
                "hyperparameters": dict(selected_parameters),
            }
        )
        record_projection(
            "selected_hyperparameters",
            selected_path,
            selected_payload,
            selected_projection,
        )

        result_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "confirmatory_result"
        ][0]
        result_payload, result_rows = _release_csv_rows(
            archive,
            result_path,
            required_columns={
                "scenario_id",
                "scenario_seed",
                "combined_run_id",
                "selected_model",
                "pr_auc",
                "pr_auc_definition",
                "access_count",
                "access_limit",
                "final_test_access_ledger_sha256",
                "operating_threshold_strategy",
                "operating_threshold",
                "operating_precision",
                "operating_recall",
                "evaluation_scope",
            },
        )
        if len(result_rows) != 1:
            raise ValueError(
                "Production confirmatory result authority must contain one row."
            )
        result = result_rows[0]
        if (
            result["scenario_id"] != "confirmatory_seed_202611"
            or result["scenario_seed"] != str(CONFIRMATORY_SEED)
            or result["combined_run_id"] != confirmatory_run_id
            or result["selected_model"] != selected_model
            or result["pr_auc_definition"]
            != "sklearn_average_precision_score_non_interpolated"
            or result["access_count"] != "1"
            or result["access_limit"] != "1"
            or result["final_test_access_ledger_sha256"]
            != confirmatory_access_ledger_sha256
            or result.get("evaluation_scope")
            != "precommitted_new_seed_single_access_final_interval"
        ):
            raise ValueError(
                "Production confirmatory result authority does not reconcile "
                "with the verified release identity and single-access ledger."
            )
        result_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS["confirmatory_result"]["columns"],
            [
                {
                    "scenario_id": result["scenario_id"],
                    "scenario_seed": result["scenario_seed"],
                    "combined_run_id": result["combined_run_id"],
                    "selected_model": result["selected_model"],
                    "pr_auc": result["pr_auc"],
                    "pr_auc_definition": result["pr_auc_definition"],
                    "final_test_access_count": result["access_count"],
                    "final_test_access_limit": result["access_limit"],
                    "final_test_access_ledger_sha256": result[
                        "final_test_access_ledger_sha256"
                    ],
                }
            ],
        )
        record_projection(
            "confirmatory_result",
            result_path,
            result_payload,
            result_projection,
        )

        development_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "development_model_comparison"
        ][0]
        development_payload, development_rows = _release_csv_rows(
            archive,
            development_path,
            required_columns={"model", "selection_metric"},
        )
        development_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS[
                "development_model_comparison"
            ]["columns"],
            [
                {
                    "run_id": confirmatory_run_id,
                    "scenario_id": "confirmatory_seed_202611",
                    "model": row["model"],
                    "selection_metric": row["selection_metric"],
                }
                for row in sorted(
                    development_rows,
                    key=lambda row: (row["model"], row["selection_metric"]),
                )
            ],
        )
        if (
            len({row["model"] for row in development_rows})
            != len(development_rows)
            or selected_model
            not in {row["model"] for row in development_rows}
            or {
                row["selection_metric"] for row in development_rows
            }
            != {"fraud_amount_recovered_at_1pct"}
            or {
                row.get("selection_objective_requested")
                for row in development_rows
            }
            != {"fraud_amount_recovered_at_1pct"}
            or {
                row.get("evaluation_scope") for row in development_rows
            }
            != {"confirmatory_development_nested_temporal_cv"}
        ):
            raise ValueError(
                "Production development comparison authority has stale "
                "objective, scope, model identity, or grain."
            )
        record_projection(
            "development_model_comparison",
            development_path,
            development_payload,
            development_projection,
        )

        fold_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS["fold_summary"][0]
        fold_payload, fold_rows = _release_csv_rows(
            archive,
            fold_path,
            required_columns={
                "run_id",
                "scenario_id",
                "outer_fold",
                "model",
                "pr_auc",
            },
        )
        selected_folds = [
            row for row in fold_rows if row["model"] == selected_model
        ]
        if (
            {
                row["run_id"] for row in fold_rows
            }
            != {confirmatory_run_id}
            or {
                row["scenario_id"] for row in fold_rows
            }
            != {"confirmatory_seed_202611"}
            or {
                row.get("evaluation_scope") for row in fold_rows
            }
            != {
                "confirmatory_pre_final_development_nested_temporal_outer_fold"
            }
            or {
                int(float(row["outer_fold"])) for row in selected_folds
            }
            != {1, 2, 3, 4, 5}
            or len(selected_folds) != 5
        ):
            raise ValueError(
                "Production development fold authority has stale run, scope, "
                "or selected-model fold coverage."
            )
        fold_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS["fold_summary"]["columns"],
            [
                {
                    "run_id": row["run_id"],
                    "fold": row["outer_fold"],
                    "pr_auc": row["pr_auc"],
                }
                for row in sorted(
                    selected_folds,
                    key=lambda row: int(float(row["outer_fold"])),
                )
            ],
        )
        record_projection(
            "fold_summary",
            fold_path,
            fold_payload,
            fold_projection,
        )

        threshold_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "threshold_metrics"
        ][0]
        threshold_payload, threshold_rows = _release_csv_rows(
            archive,
            threshold_path,
            required_columns={
                "threshold_strategy",
                "threshold",
                "selected_for_operation",
                "precision",
                "recall",
                "derived_on",
                "evaluation_scope",
            },
        )
        expected_threshold_strategies = {
            "fixed_0_50",
            "youden_j",
            "max_f1",
            "cost_sensitive",
            "top_1pct",
        }
        selected_thresholds = [
            row
            for row in threshold_rows
            if row["selected_for_operation"].lower()
            in {"true", "1", "yes"}
        ]
        if (
            {row["threshold_strategy"] for row in threshold_rows}
            != expected_threshold_strategies
            or len(threshold_rows) != 5
            or len(selected_thresholds) != 1
            or {
                row["derived_on"] for row in threshold_rows
            }
            != {"pre_final_calibration_interval"}
            or {
                row["evaluation_scope"] for row in threshold_rows
            }
            != {"precommitted_new_seed_single_access_final_interval"}
        ):
            raise ValueError(
                "Production threshold authority does not contain the exact "
                "five frozen strategies, scope, and operating selection."
            )
        selected_threshold = selected_thresholds[0]
        result_operating_fields = {
            "operating_threshold_strategy": "threshold_strategy",
            "operating_threshold": "threshold",
            "operating_precision": "precision",
            "operating_recall": "recall",
        }
        if (
            result["operating_threshold_strategy"]
            != selected_threshold["threshold_strategy"]
            or any(
                float(result[result_field])
                != float(selected_threshold[threshold_field])
                for result_field, threshold_field
                in result_operating_fields.items()
                if result_field != "operating_threshold_strategy"
            )
        ):
            raise ValueError(
                "Production threshold authority does not reconcile with the "
                "published confirmatory operating point."
            )
        threshold_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS["threshold_metrics"]["columns"],
            [
                {
                    "run_id": confirmatory_run_id,
                    "threshold_strategy": row["threshold_strategy"],
                    "threshold": row["threshold"],
                    "selected_for_operation": row[
                        "selected_for_operation"
                    ],
                    "precision": row["precision"],
                    "recall": row["recall"],
                }
                for row in sorted(
                    threshold_rows,
                    key=lambda row: (
                        float(row["threshold"]),
                        row["threshold_strategy"],
                    ),
                )
            ],
        )
        record_projection(
            "threshold_metrics",
            threshold_path,
            threshold_payload,
            threshold_projection,
        )

        top_k_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS["top_k_curve"][0]
        top_k_payload, top_k_rows = _release_csv_rows(
            archive,
            top_k_path,
            required_columns={
                "model",
                "k",
                "precision_at_k",
                "recall_at_k",
            },
        )
        selected_top_k = [
            row for row in top_k_rows if row["model"] == selected_model
        ]
        if (
            len(selected_top_k) != len(top_k_rows)
            or {
                row.get("evaluation_scope") for row in top_k_rows
            }
            != {"precommitted_new_seed_single_access_final_interval"}
        ):
            raise ValueError(
                "Production top-k authority contains a non-selected model or "
                "stale evaluation scope."
            )
        top_k_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS["top_k_curve"]["columns"],
            [
                {
                    "run_id": confirmatory_run_id,
                    "k_fraction": row["k"],
                    "precision": row["precision_at_k"],
                    "recall": row["recall_at_k"],
                }
                for row in sorted(
                    selected_top_k,
                    key=lambda row: float(row["k"]),
                )
            ],
        )
        record_projection(
            "top_k_curve",
            top_k_path,
            top_k_payload,
            top_k_projection,
        )

        calibration_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "calibration_curve"
        ][0]
        calibration_payload, calibration_rows = _release_csv_rows(
            archive,
            calibration_path,
            required_columns={
                "bin",
                "mean_predicted_probability",
                "observed_fraction",
                "count",
            },
            nullable_required_columns={
                "mean_predicted_probability",
                "observed_fraction",
            },
        )
        calibration_rows = [
            row for row in calibration_rows if float(row["count"]) > 0
        ]
        if (
            not calibration_rows
            or {
                row.get("evaluation_scope") for row in calibration_rows
            }
            != {"precommitted_new_seed_single_access_final_interval"}
            or any(
                not row["mean_predicted_probability"]
                or not row["observed_fraction"]
                for row in calibration_rows
            )
        ):
            raise ValueError(
                "Production calibration authority has no complete nonempty "
                "calibration bins."
            )

        def calibration_key(row: Mapping[str, str]) -> tuple[float, float, str]:
            bounds = re.findall(
                r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
                row["bin"],
            )
            if len(bounds) != 2:
                raise ValueError(
                    "Production calibration authority has an invalid bin label."
                )
            lower = float(bounds[0])
            upper = float(bounds[1])
            if (
                not math.isfinite(lower)
                or not math.isfinite(upper)
                or lower >= upper
            ):
                raise ValueError(
                    "Production calibration authority has an invalid bin range."
                )
            return lower, upper, row["bin"]

        calibration_rows = sorted(calibration_rows, key=calibration_key)
        calibration_bounds = [
            calibration_key(row)[:2] for row in calibration_rows
        ]
        if any(
            left_upper > right_lower
            for (_, left_upper), (right_lower, _) in zip(
                calibration_bounds,
                calibration_bounds[1:],
            )
        ):
            raise ValueError(
                "Production calibration authority has overlapping bins."
            )
        calibration_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS["calibration_curve"]["columns"],
            [
                {
                    "run_id": confirmatory_run_id,
                    "bin": str(index),
                    "mean_predicted_probability": row[
                        "mean_predicted_probability"
                    ],
                    "observed_prevalence": row["observed_fraction"],
                }
                for index, row in enumerate(
                    calibration_rows,
                    start=1,
                )
            ],
        )
        record_projection(
            "calibration_curve",
            calibration_path,
            calibration_payload,
            calibration_projection,
        )

        contract_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "feature_contract_summary"
        ][0]
        contract_payload, contract = _release_json_object(
            archive, contract_path
        )
        matrix_scan = _require_mapping(
            contract.get("exact_matrix_field_scan"),
            "production feature-contract exact matrix scan",
        )
        if (
            contract.get("schema_version")
            != "final-feature-contract-audit-v1"
            or contract.get("status") != "PASS"
            or contract.get("fail_closed") is not True
            or contract.get("blocked_model_value_count") != 0
            or contract.get("blocked_model_features") != []
            or contract.get("missing_policy_features") != []
            or contract.get("missing_projection_features") != []
            or matrix_scan.get("passed") is not True
            or matrix_scan.get("blocked_columns") != []
            or matrix_scan.get("textual_leakage_columns") != []
        ):
            raise ValueError(
                "Production feature-contract authority does not prove the "
                "closed zero-blocked-value model matrix."
            )
        contract_projection = _json_bytes(
            {
                "run_id": confirmatory_run_id,
                "status": contract.get("status"),
                "blocked_value_count": contract.get(
                    "blocked_model_value_count"
                ),
            }
        )
        record_projection(
            "feature_contract_summary",
            contract_path,
            contract_payload,
            contract_projection,
        )

        five_seed_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "corrected_historical_five_seed_summary"
        ][0]
        five_seed_payload, five_seed_rows = _release_csv_rows(
            archive,
            five_seed_path,
            required_columns={
                "scenario_id",
                "seed",
                "pr_auc",
                "final_test_access_count",
            },
        )
        expected_primary_identities = {
            f"primary_seed_{seed}": str(seed)
            for seed in (202604, 202605, 202606, 202607, 202608)
        }
        if (
            {
                row["scenario_id"]: row["seed"]
                for row in five_seed_rows
            }
            != expected_primary_identities
            or any(
                row["final_test_access_count"] != "1"
                for row in five_seed_rows
            )
        ):
            raise ValueError(
                "Production five-seed authority has stale scenario, seed, or "
                "single-access identities."
            )
        five_seed_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS[
                "corrected_historical_five_seed_summary"
            ]["columns"],
            [
                {
                    "aggregate_run_id": historical_aggregate_run_id,
                    "seed": row["seed"],
                    "pr_auc": row["pr_auc"],
                    "pr_auc_definition": V13_PR_AUC_DEFINITION,
                }
                for row in sorted(
                    five_seed_rows,
                    key=lambda row: int(float(row["seed"])),
                )
            ],
        )
        record_projection(
            "corrected_historical_five_seed_summary",
            five_seed_path,
            five_seed_payload,
            five_seed_projection,
        )

        ten_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "corrected_ten_scenario_summary"
        ][0]
        ten_payload, ten_rows = _release_csv_rows(
            archive,
            ten_path,
            required_columns={
                "scenario_id",
                "seed",
                "pr_auc",
                "pr_auc_definition",
                "roc_auc",
                "brier_score",
                "ece",
                "precision_at_1pct",
                "recall_at_1pct",
                "fraud_amount_recovered_at_1pct",
            },
        )
        expected_ten_identities = {
            scenario_id: str(_HISTORICAL_SEED_BY_SCENARIO[scenario_id])
            for scenario_id in V13_HISTORICAL_SCENARIO_IDS
        }
        if (
            {
                row["scenario_id"]: row["seed"] for row in ten_rows
            }
            != expected_ten_identities
            or {
                row["pr_auc_definition"] for row in ten_rows
            }
            != {V13_PR_AUC_DEFINITION}
        ):
            raise ValueError(
                "Production ten-scenario authority has stale scenario or seed "
                "identities."
            )
        scenario_order = {
            scenario_id: index
            for index, scenario_id in enumerate(V13_HISTORICAL_SCENARIO_IDS)
        }
        ten_sorted = sorted(
            ten_rows,
            key=lambda row: scenario_order[row["scenario_id"]],
        )
        primary_ten_rows = {
            row["seed"]: row["pr_auc"]
            for row in ten_rows
            if row["scenario_id"].startswith("primary_seed_")
        }
        if {
            row["seed"]: row["pr_auc"] for row in five_seed_rows
        } != primary_ten_rows:
            raise ValueError(
                "Production five-seed values do not reconcile with the "
                "primary subset of the ten-scenario authority."
            )
        ten_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS[
                "corrected_ten_scenario_summary"
            ]["columns"],
            [
                {
                    "aggregate_run_id": historical_aggregate_run_id,
                    "scenario_id": row["scenario_id"],
                    "seed": row["seed"],
                    "pr_auc": row["pr_auc"],
                    "pr_auc_definition": row["pr_auc_definition"],
                }
                for row in ten_sorted
            ],
        )
        record_projection(
            "corrected_ten_scenario_summary",
            ten_path,
            ten_payload,
            ten_projection,
        )
        sensitivity_metrics = (
            "pr_auc",
            "roc_auc",
            "brier_score",
            "ece",
            "precision_at_1pct",
            "recall_at_1pct",
            "fraud_amount_recovered_at_1pct",
        )
        sensitivity_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS[
                "corrected_scenario_sensitivity_summary"
            ]["columns"],
            [
                {
                    "aggregate_run_id": historical_aggregate_run_id,
                    "scenario_id": row["scenario_id"],
                    "metric": metric,
                    "metric_unit": V13_HISTORICAL_TABLE_METRIC_UNITS[
                        metric
                    ],
                    "metric_definition": (
                        V13_HISTORICAL_TABLE_METRIC_DEFINITIONS[metric]
                    ),
                    "value": row[metric],
                }
                for row in ten_sorted
                for metric in sensitivity_metrics
            ],
        )
        record_projection(
            "corrected_scenario_sensitivity_summary",
            ten_path,
            ten_payload,
            sensitivity_projection,
        )

        mechanism_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "mechanism_summary"
        ][0]
        mechanism_payload, mechanism_rows = _release_csv_rows(
            archive,
            mechanism_path,
            required_columns={
                "label_level",
                "label_value",
                "metric",
                "metric_unit",
                "n_scenarios",
                "mean",
            },
        )
        mechanism_rows = [
            row
            for row in mechanism_rows
            if row["label_level"] == "mechanism"
        ]
        expected_mechanism_metrics = {
            "pr_auc",
            "roc_auc",
            "precision_at_1pct",
            "amount_recovered_at_1pct",
        }
        mechanism_grain = {
            (row["label_value"], row["metric"]) for row in mechanism_rows
        }
        if (
            len(mechanism_grain) != len(mechanism_rows)
            or not mechanism_rows
            or any(
                row.get("n_scenarios") != "10"
                or row.get("metric_unit")
                != V13_HISTORICAL_MECHANISM_METRIC_UNITS.get(
                    row.get("metric", "")
                )
                for row in mechanism_rows
            )
            or any(
                {
                    candidate["metric"]
                    for candidate in mechanism_rows
                    if candidate["label_value"] == row["label_value"]
                }
                != expected_mechanism_metrics
                for row in mechanism_rows
            )
        ):
            raise ValueError(
                "Production mechanism authority has stale scenario coverage "
                "or metric grain."
            )
        mechanism_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS["mechanism_summary"]["columns"],
            [
                {
                    "aggregate_run_id": historical_aggregate_run_id,
                    "mechanism": row["label_value"],
                    "metric": row["metric"],
                    "metric_unit": row["metric_unit"],
                    "metric_definition": (
                        V13_HISTORICAL_MECHANISM_METRIC_DEFINITIONS[
                            row["metric"]
                        ]
                    ),
                    "value": row["mean"],
                }
                for row in sorted(
                    mechanism_rows,
                    key=lambda row: (row["label_value"], row["metric"]),
                )
            ],
        )
        record_projection(
            "mechanism_summary",
            mechanism_path,
            mechanism_payload,
            mechanism_projection,
        )

        subtype_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "subtype_summary"
        ][0]
        subtype_payload, subtype_rows = _release_csv_rows(
            archive,
            subtype_path,
            required_columns={
                "fraud_mechanism",
                "fraud_subtype",
                "metric",
                "mean",
                "n_seeds",
            },
        )
        subtype_grain = {
            (
                row["fraud_mechanism"],
                row["fraud_subtype"],
                row["metric"],
            )
            for row in subtype_rows
        }
        expected_subtype_metrics = {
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
        }
        if (
            len(subtype_grain) != len(subtype_rows)
            or any(row["n_seeds"] != "5" for row in subtype_rows)
            or any(
                {
                    candidate["metric"]
                    for candidate in subtype_rows
                    if (
                        candidate["fraud_mechanism"],
                        candidate["fraud_subtype"],
                    )
                    == (
                        row["fraud_mechanism"],
                        row["fraud_subtype"],
                    )
                }
                != expected_subtype_metrics
                for row in subtype_rows
            )
        ):
            raise ValueError(
                "Production subtype authority has stale five-seed coverage or "
                "metric grain."
            )
        subtype_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS["subtype_summary"]["columns"],
            [
                {
                    "aggregate_run_id": historical_aggregate_run_id,
                    "subtype": (
                        f"{row['fraud_mechanism']}:{row['fraud_subtype']}"
                    ),
                    "metric": row["metric"],
                    "metric_unit": (
                        V13_HISTORICAL_SUBTYPE_METRIC_UNITS[
                            row["metric"]
                        ]
                    ),
                    "metric_definition": (
                        V13_HISTORICAL_SUBTYPE_METRIC_DEFINITIONS[
                            row["metric"]
                        ]
                    ),
                    "value": row["mean"],
                }
                for row in sorted(
                    subtype_rows,
                    key=lambda row: (
                        row.get("fraud_mechanism", ""),
                        row["fraud_subtype"],
                        row["metric"],
                    ),
                )
            ],
        )
        record_projection(
            "subtype_summary",
            subtype_path,
            subtype_payload,
            subtype_projection,
        )

        ablation_path = SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS[
            "corrected_ablation_source"
        ][0]
        ablation_payload, ablation_rows = _release_csv_rows(
            archive,
            ablation_path,
            required_columns={
                "run_id",
                "scenario_id",
                "ablation_group",
                "feature_count_min",
                "feature_count_max",
                "corrected_frozen_feature_count",
                "outer_fold_count",
                "pr_auc_definition",
                "mean_pr_auc",
                "std_pr_auc",
                "mean_fraud_amount_recovered_at_1pct_yen",
                "std_fraud_amount_recovered_at_1pct_yen",
                "normalization_denominator_value_yen",
                "normalized_amount_recovery_vs_all_features",
                "selection_metric",
                "selection_metric_unit",
                "selection_mean",
                "selection_std",
            },
        )
        ablation_metrics = (
            "feature_count_min",
            "feature_count_max",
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
        )
        if (
            {
                row["run_id"] for row in ablation_rows
            }
            != {primary_diagnostic_run_id}
            or {
                row["scenario_id"] for row in ablation_rows
            }
            != {"primary_seed_202604"}
            or {
                row.get("method") for row in ablation_rows
            }
            != {
                "pre_final_temporal_development_feature_family_retraining"
            }
            or {
                row.get("evaluation_scope") for row in ablation_rows
            }
            != {"pre_final_development_temporal_outer_folds"}
            or {
                row.get("score_scale") for row in ablation_rows
            }
            != {"raw_model_probability"}
            or {
                row.get("raw_or_calibrated_scores")
                for row in ablation_rows
            }
            != {"raw"}
            or {
                row.get("pr_auc_definition") for row in ablation_rows
            }
            != {V13_PR_AUC_DEFINITION}
            or {
                row.get("selection_metric") for row in ablation_rows
            }
            != {"fraud_amount_recovered_at_1pct"}
            or {
                row.get("selection_metric_unit") for row in ablation_rows
            }
            != {"JPY"}
        ):
            raise ValueError(
                "Production ablation authority has stale diagnostic run, "
                "scenario, method, scope, score scale, or metric identity."
            )
        ablation_projection = _canonical_csv_projection(
            _SUPPLEMENTARY_ROLE_SCHEMAS[
                "corrected_ablation_source"
            ]["columns"],
            [
                {
                    "aggregate_run_id": historical_aggregate_run_id,
                    "ablation": row["ablation_group"],
                    "metric": metric,
                    "metric_unit": (
                        V13_HISTORICAL_ABLATION_METRIC_UNITS[metric]
                    ),
                    "metric_definition": (
                        V13_HISTORICAL_ABLATION_METRIC_DEFINITIONS[metric]
                    ),
                    "value": row[metric],
                }
                for row in sorted(
                    ablation_rows,
                    key=lambda row: row["ablation_group"],
                )
                for metric in ablation_metrics
            ],
        )
        record_projection(
            "corrected_ablation_source",
            ablation_path,
            ablation_payload,
            ablation_projection,
        )

    if set(payloads) != set(SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS):
        raise ValueError(
            "Production release supplementary projection coverage is incomplete."
        )
    return payloads, records


def _validate_supplementary_source_reconciliation(
    entries: Sequence[ArchiveInput],
    *,
    latex_entries: Sequence[ArchiveInput],
    asset_generated_files: Mapping[str, Any],
    release_authorities: Mapping[str, Any],
    release_authority_sha256: str,
    release_zip: Path,
    confirmatory_run_id: str,
    historical_aggregate_run_id: str,
    primary_diagnostic_run_id: str,
    confirmatory_access_ledger_sha256: str,
) -> dict[str, Any]:
    """Bind compact projections to verified release/asset authority."""

    by_role = {entry.role: entry for entry in entries}
    if (
        set(release_authorities)
        != set(SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS)
        or _records_sha256(release_authorities)
        != _require_sha256(
            release_authority_sha256,
            "verified release supplementary authority-map SHA-256",
        )
    ):
        raise ValueError(
            "The verified release lacks the exact hash-sealed supplementary "
            "authority map."
        )
    verified_release_zip = _validate_source_file(
        str(release_zip),
        "verified local release ZIP for supplementary projection",
    )
    projected_payloads, projection_records = (
        _project_release_supplementary_authorities(
            verified_release_zip,
            confirmatory_run_id=confirmatory_run_id,
            historical_aggregate_run_id=historical_aggregate_run_id,
            primary_diagnostic_run_id=primary_diagnostic_run_id,
            confirmatory_access_ledger_sha256=(
                confirmatory_access_ledger_sha256
            ),
        )
    )
    authority_bindings: dict[str, dict[str, Any]] = {}
    for role, expected_paths in SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS.items():
        raw_records = _require_list(
            release_authorities.get(role),
            f"verified release authority for {role}",
        )
        records: list[dict[str, str]] = []
        for index, raw_record in enumerate(raw_records):
            record = _require_mapping(
                raw_record,
                f"verified release authority {role}[{index}]",
            )
            _require_exact_keys(
                record,
                {
                    "archive_path",
                    "private_source_sha256",
                    "public_sha256",
                },
                f"verified release authority {role}[{index}]",
            )
            records.append(
                {
                    "archive_path": _validate_archive_path(
                        record.get("archive_path"),
                        f"verified release authority {role}[{index}] path",
                    ),
                    "private_source_sha256": _require_sha256(
                        record.get("private_source_sha256"),
                        f"verified release authority {role}[{index}] private hash",
                    ),
                    "public_sha256": _require_sha256(
                        record.get("public_sha256"),
                        f"verified release authority {role}[{index}] public hash",
                    ),
                }
            )
        if tuple(record["archive_path"] for record in records) != expected_paths:
            raise ValueError(
                f"Supplementary role {role!r} is not bound to its fixed "
                "production release authority."
            )
        projection = _require_mapping(
            projection_records.get(role),
            f"release authority projection for {role}",
        )
        expected_projection = projected_payloads.get(role)
        supplementary_payload = by_role[role].source.read_bytes()
        if (
            expected_projection is None
            or projection.get("authority_archive_path") != expected_paths[0]
            or projection.get("authority_public_sha256")
            != records[0]["public_sha256"]
            or projection.get("projection_sha256")
            != _sha256_bytes(expected_projection)
            or projection.get("projection_size_bytes")
            != len(expected_projection)
            or supplementary_payload != expected_projection
        ):
            raise ValueError(
                f"Supplementary role {role!r} differs from the deterministic "
                "projection of its verified production release member."
            )
        supplementary_sha256 = _sha256_bytes(supplementary_payload)
        authority_bindings[role] = {
            "authority_kind": (
                "deterministic_verified_production_release_projection"
            ),
            "supplementary_sha256": supplementary_sha256,
            "release_members": records,
            "projection": dict(projection),
            "binding_sha256": _records_sha256(
                {
                    "role": role,
                    "supplementary_sha256": supplementary_sha256,
                    "release_members": records,
                    "projection": dict(projection),
                }
            ),
        }
    latex_sources = {
        entry.archive_path: entry.source
        for entry in latex_entries
    }
    for role, asset_path in SUPPLEMENTARY_ASSET_AUTHORITY_PATHS.items():
        descriptor = _require_mapping(
            asset_generated_files.get(asset_path),
            f"canonical asset authority descriptor {asset_path}",
        )
        authority_source = latex_sources.get(asset_path)
        if authority_source is None:
            raise ValueError(
                f"Canonical asset authority is absent from the LaTeX graph: "
                f"{asset_path}."
            )
        authority_payload = authority_source.read_bytes()
        supplementary_payload = by_role[role].source.read_bytes()
        authority_sha256 = _require_sha256(
            descriptor.get("sha256"),
            f"canonical asset authority SHA-256 {asset_path}",
        )
        raw_authority_size = descriptor.get("size_bytes")
        if (
            isinstance(raw_authority_size, bool)
            or not isinstance(raw_authority_size, int)
            or raw_authority_size < 0
        ):
            raise ValueError(
                f"canonical asset authority size {asset_path} must be a "
                "nonnegative integer."
            )
        authority_size = raw_authority_size
        if (
            _sha256_bytes(authority_payload) != authority_sha256
            or len(authority_payload) != authority_size
            or supplementary_payload != authority_payload
        ):
            raise ValueError(
                f"Supplementary role {role!r} is not an exact byte copy of "
                f"its verified canonical asset authority {asset_path!r}."
            )
        supplementary_sha256 = _sha256_bytes(supplementary_payload)
        authority_bindings[role] = {
            "authority_kind": "exact_verified_canonical_asset_copy",
            "supplementary_sha256": supplementary_sha256,
            "asset_archive_path": asset_path,
            "asset_sha256": authority_sha256,
            "asset_size_bytes": authority_size,
            "binding_sha256": _records_sha256(
                {
                    "role": role,
                    "supplementary_sha256": supplementary_sha256,
                    "asset_archive_path": asset_path,
                    "asset_sha256": authority_sha256,
                    "asset_size_bytes": authority_size,
                }
            ),
        }
    hashes_entry = by_role["hashes_and_run_ids"]
    hashes_payload = _require_mapping(
        json.loads(hashes_entry.source.read_text(encoding="utf-8")),
        "supplementary hashes_and_run_ids",
    )
    artifact_hashes = _require_mapping(
        hashes_payload.get("artifact_sha256"),
        "supplementary artifact SHA-256 inventory",
    )
    expected_hashes = {
        entry.archive_path: _sha256(entry.source)
        for entry in entries
        if entry.role != "hashes_and_run_ids"
    }
    if (
        hashes_payload.get("confirmatory_run_id") != confirmatory_run_id
        or hashes_payload.get("historical_aggregate_run_id")
        != historical_aggregate_run_id
        or dict(artifact_hashes) != expected_hashes
    ):
        raise ValueError(
            "The supplementary provenance ledger does not exactly reconcile "
            "all aggregate source paths, hashes, and run IDs."
        )

    source_map_entry = by_role["source_to_table_figure_map"]
    rows = list(
        csv.DictReader(
            source_map_entry.source.read_text(encoding="utf-8").splitlines()
        )
    )
    expected_sources = {
        asset_id: (
            f"figures/source_data/{asset_id}_source.csv"
            if asset_id in CANONICAL_FIGURE_IDS
            else f"tables/source_data/{asset_id}_source.csv"
        )
        for asset_id in (*CANONICAL_FIGURE_IDS, *CANONICAL_TABLE_IDS)
    }
    rows_by_asset = {
        str(row["manuscript_artifact"]): row
        for row in rows
    }
    if set(rows_by_asset) != set(expected_sources):
        raise ValueError(
            "The supplementary source map must cover exact Figure 1-8 and "
            "Table 1-8 asset IDs."
        )
    for asset_id, source_relative in expected_sources.items():
        descriptor = _require_mapping(
            asset_generated_files.get(source_relative),
            f"asset source descriptor {source_relative}",
        )
        row = rows_by_asset[asset_id]
        if (
            row.get("source_artifact") != source_relative
            or row.get("source_sha256") != descriptor.get("sha256")
            or row.get("confirmatory_run_id") != confirmatory_run_id
            or row.get("historical_aggregate_run_id")
            != historical_aggregate_run_id
        ):
            raise ValueError(
                "The supplementary source map does not reconcile with the "
                f"hash-bound asset graph for {asset_id}."
            )
    source_map_authority = {
        source_relative: _require_sha256(
            _require_mapping(
                asset_generated_files.get(source_relative),
                f"asset source descriptor {source_relative}",
            ).get("sha256"),
            f"asset source authority {source_relative}",
        )
        for source_relative in sorted(expected_sources.values())
    }
    authority_bindings["source_to_table_figure_map"] = {
        "authority_kind": "verified_canonical_asset_sources",
        "supplementary_sha256": _sha256(source_map_entry.source),
        "asset_source_sha256": source_map_authority,
        "binding_sha256": _records_sha256(
            {
                "role": "source_to_table_figure_map",
                "supplementary_sha256": _sha256(source_map_entry.source),
                "asset_source_sha256": source_map_authority,
            }
        ),
    }
    authority_bindings["hashes_and_run_ids"] = {
        "authority_kind": "derived_index_not_source_authority",
        "supplementary_sha256": _sha256(hashes_entry.source),
        "indexed_artifact_sha256": expected_hashes,
        "binding_sha256": _records_sha256(
            {
                "role": "hashes_and_run_ids",
                "supplementary_sha256": _sha256(hashes_entry.source),
                "indexed_artifact_sha256": expected_hashes,
                "external_authority_binding_sha256": {
                    role: record["binding_sha256"]
                    for role, record in sorted(authority_bindings.items())
                },
            }
        ),
    }
    return {
        "artifact_sha256": expected_hashes,
        "source_map_sha256": _sha256(source_map_entry.source),
        "asset_count": len(rows_by_asset),
        "authority_bindings": authority_bindings,
        "authority_binding_sha256": _records_sha256(authority_bindings),
    }


def _reconcile_readiness_with_authoritative_evidence(
    readiness: Mapping[str, Any],
    entries: Sequence[ArchiveInput],
    *,
    release: Mapping[str, Any],
) -> dict[str, Any]:
    """Derive decision fields from release-bound compact evidence."""

    by_role = {entry.role: entry for entry in entries}
    confirmatory_rows = list(
        csv.DictReader(
            by_role["confirmatory_result"]
            .source.read_text(encoding="utf-8")
            .splitlines()
        )
    )
    if len(confirmatory_rows) != 1:
        raise ValueError("Authoritative confirmatory result is not singular.")
    confirmatory = confirmatory_rows[0]
    selected = _require_mapping(
        json.loads(
            by_role["selected_hyperparameters"].source.read_text(
                encoding="utf-8"
            )
        ),
        "authoritative selected hyperparameters",
    )
    five_seed_rows = list(
        csv.DictReader(
            by_role["corrected_historical_five_seed_summary"]
            .source.read_text(encoding="utf-8")
            .splitlines()
        )
    )
    ten_scenario_rows = list(
        csv.DictReader(
            by_role["corrected_ten_scenario_summary"]
            .source.read_text(encoding="utf-8")
            .splitlines()
        )
    )
    model = _require_nonempty_string(
        confirmatory.get("selected_model"),
        "authoritative confirmatory selected model",
    )
    hyperparameters = _require_mapping(
        selected.get("hyperparameters"),
        "authoritative selected hyperparameter values",
    )
    metrics = {
        "pr_auc": _finite_number(
            str(confirmatory.get("pr_auc", "")),
            field="pr_auc",
            label="authoritative confirmatory result",
        ),
        "pr_auc_definition": _require_nonempty_string(
            confirmatory.get("pr_auc_definition"),
            "authoritative confirmatory PR-AUC definition",
        ),
    }
    access_sha256 = _require_sha256(
        confirmatory.get("final_test_access_ledger_sha256"),
        "authoritative confirmatory access ledger SHA-256",
    )
    expected_access_sha256 = _require_sha256(
        release.get("confirmatory_final_test_access_ledger_sha256"),
        "verified release confirmatory access ledger SHA-256",
    )
    historical_run_id = _require_nonempty_string(
        release.get("historical_aggregate_run_id"),
        "verified release historical aggregate run ID",
    )
    caller_access = _require_mapping(
        readiness.get("final_access"),
        "readiness final-access assertion",
    )
    caller_historical = _require_mapping(
        readiness.get("historical_analysis"),
        "readiness historical assertion",
    )
    if (
        confirmatory.get("combined_run_id")
        != release.get("confirmatory_run_ids", {}).get("combined_run_id")
        or selected.get("run_id") != confirmatory.get("combined_run_id")
        or selected.get("selected_model") != model
        or access_sha256 != expected_access_sha256
        or caller_access.get("status") != "PASS"
        or caller_access.get("ledger_sha256") != expected_access_sha256
        or readiness.get("final_model") != model
        or readiness.get("selected_hyperparameters") != dict(hyperparameters)
        or readiness.get("principal_metrics") != metrics
        or caller_historical.get("status") != "PASS"
        or caller_historical.get("seed_count") != len(five_seed_rows)
        or caller_historical.get("scenario_count") != len(ten_scenario_rows)
        or caller_historical.get("aggregate_run_id") != historical_run_id
    ):
        raise ValueError(
            "Caller readiness fields differ from release-bound authoritative "
            "confirmatory/historical evidence."
        )
    return {
        **dict(readiness),
        "final_access": {
            "status": "PASS",
            "evidence": (
                "Derived from the verified release-bound one-of-one final-test "
                "access ledger."
            ),
            "ledger_sha256": expected_access_sha256,
        },
        "final_model": model,
        "selected_hyperparameters": dict(hyperparameters),
        "principal_metrics": metrics,
        "historical_analysis": {
            "status": "PASS",
            "evidence": (
                "Derived from exact five-seed and ten-scenario corrected "
                "release-bound aggregate evidence."
            ),
            "seed_count": len(five_seed_rows),
            "scenario_count": len(ten_scenario_rows),
            "aggregate_run_id": historical_run_id,
        },
    }


def _validate_all_referenced_figures(
    entries: Sequence[ArchiveInput],
) -> None:
    archive_paths = {entry.archive_path for entry in entries}
    tex_entries = [
        entry
        for entry in entries
        if entry.role in {"final_clean_source", "latex_include"}
    ]
    referenced = 0
    for entry in tex_entries:
        text = entry.source.read_text(encoding="utf-8")
        base = PurePosixPath(entry.archive_path).parent
        for raw_reference in _INCLUDEGRAPHICS_RE.findall(text):
            if "\\" in raw_reference or raw_reference.startswith("/"):
                raise ValueError(
                    f"{entry.archive_path} has an unsafe figure reference "
                    f"{raw_reference!r}."
                )
            reference = base / PurePosixPath(raw_reference)
            normalized = str(reference)
            candidates = {normalized}
            if PurePosixPath(normalized).suffix == "":
                candidates.update(
                    f"{normalized}{suffix}"
                    for suffix in sorted(LATEX_ROLE_SUFFIXES["final_figure"])
                )
            if not candidates & archive_paths:
                raise ValueError(
                    f"{entry.archive_path} references omitted figure "
                    f"{raw_reference!r}."
                )
            referenced += 1
    if referenced == 0:
        raise ValueError(
            "The final manuscript source has no verifiable includegraphics reference."
        )


def _validate_canonical_latex_asset_closure(
    entries: Sequence[ArchiveInput],
    *,
    asset_root: Path,
    asset_manifest_path: Path,
    generated_files: Mapping[str, Any],
) -> dict[str, Any]:
    """Require the exact QA-bound 48-file Figure/Table graph in the ZIP."""

    if set(generated_files) != set(CANONICAL_ASSET_PATHS):
        raise ValueError(
            "Canonical QA asset inventory is not the exact 48-file Figure "
            "1-8/Table 1-8 graph."
        )
    by_archive_path = {entry.archive_path: entry for entry in entries}
    for relative in sorted(CANONICAL_ASSET_PATHS):
        entry = by_archive_path.get(relative)
        if entry is None:
            raise ValueError(
                f"LaTeX ZIP omits canonical QA-bound asset {relative!r}."
            )
        expected_source = (asset_root / relative).resolve()
        descriptor = _require_mapping(
            generated_files[relative],
            f"canonical asset descriptor {relative}",
        )
        expected_role = (
            "final_figure"
            if relative.startswith("figures/")
            and PurePosixPath(relative).suffix in {".png", ".pdf"}
            else "figure_source_csv"
            if relative.startswith("figures/source_data/")
            else "caption_metadata"
            if relative.startswith("figures/captions/")
            else "latex_include"
            if relative.startswith("tables/")
            and PurePosixPath(relative).suffix == ".tex"
            else "table_source_csv"
        )
        if (
            entry.source != expected_source
            or entry.role != expected_role
            or _sha256(entry.source) != descriptor.get("sha256")
            or entry.source.stat().st_size != descriptor.get("size_bytes")
        ):
            raise ValueError(
                "LaTeX ZIP asset path/role/hash differs from canonical QA: "
                f"{relative}"
            )
    role_scoped_paths = {
        entry.archive_path
        for entry in entries
        if (
            entry.role
            in {
                "final_figure",
                "figure_source_csv",
                "table_source_csv",
                "caption_metadata",
            }
            or entry.archive_path.startswith(("figures/", "tables/"))
        )
    }
    if role_scoped_paths != set(CANONICAL_ASSET_PATHS):
        raise ValueError(
            "LaTeX ZIP contains noncanonical or omitted Figure/Table assets."
        )
    manifest_entries = [
        entry for entry in entries if entry.role == "asset_manifest"
    ]
    if (
        len(manifest_entries) != 1
        or manifest_entries[0].archive_path
        != "provenance/v13_complete_asset_manifest.json"
        or manifest_entries[0].source != asset_manifest_path.resolve()
    ):
        raise ValueError(
            "LaTeX ZIP must contain the exact QA-bound complete asset manifest."
        )
    clean_entry = next(
        entry for entry in entries if entry.role == "final_clean_source"
    )
    clean_text = clean_entry.source.read_text(encoding="utf-8")
    figure_stems = {
        PurePosixPath(reference).stem
        for reference in _INCLUDEGRAPHICS_RE.findall(clean_text)
    }
    table_stems = {
        PurePosixPath(reference).stem
        for reference in _LATEX_INPUT_RE.findall(clean_text)
        if PurePosixPath(reference).as_posix().startswith("tables/")
    }
    if (
        figure_stems != set(CANONICAL_FIGURE_IDS)
        or table_stems != set(CANONICAL_TABLE_IDS)
    ):
        raise ValueError(
            "Final clean manuscript does not reference exact Figure 1-8 and "
            "Table 1-8 assets."
        )
    inventory = {
        relative: {
            "sha256": _sha256(by_archive_path[relative].source),
            "size_bytes": by_archive_path[relative].source.stat().st_size,
        }
        for relative in sorted(CANONICAL_ASSET_PATHS)
    }
    return {
        "file_count": len(inventory),
        "files": inventory,
        "tree_sha256": _records_sha256(inventory),
        "asset_manifest_sha256": _sha256(asset_manifest_path),
    }


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, _ZIP_TIMESTAMP)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def _build_archive_once(
    destination: Path,
    *,
    archive_kind: str,
    root_name: str,
    entries: Sequence[ArchiveInput],
    provenance: Mapping[str, Any],
) -> None:
    payloads: list[tuple[str, bytes]] = []
    manifest_entries: list[dict[str, object]] = []
    for entry in entries:
        payload = entry.source.read_bytes()
        internal_name = f"{root_name}/{entry.archive_path}"
        payloads.append((internal_name, payload))
        record: dict[str, object] = {
            "path": entry.archive_path,
            "role": entry.role,
            "sha256": _sha256_bytes(payload),
            "size_bytes": len(payload),
        }
        if entry.aggregation_level is not None:
            record["aggregation_level"] = entry.aggregation_level
        manifest_entries.append(record)
    manifest = {
        "schema_version": "jdsa-v13-internal-package-manifest-v1",
        "archive_kind": archive_kind,
        "root_name": root_name,
        "submission_id": SUBMISSION_ID,
        "entries": manifest_entries,
        "provenance": dict(provenance),
        "content_boundary": {
            "confidential_or_real_claim_data_included": False,
            "row_level_claim_data_included": False,
            "row_level_identifiers_included": False,
            "row_level_scores_or_predictions_included": False,
            "fold_assignments_included": False,
            "local_absolute_paths_included": False,
            "hidden_or_cache_files_included": False,
        },
    }
    manifest_bytes = _json_bytes(manifest)
    manifest_name = f"{root_name}/{INTERNAL_MANIFEST}"
    checksummed = [*payloads, (manifest_name, manifest_bytes)]
    checksum_lines = [
        f"{_sha256_bytes(payload)}  ./{PurePosixPath(name).relative_to(root_name)}"
        for name, payload in sorted(checksummed)
    ]
    checksum_bytes = ("\n".join(checksum_lines) + "\n").encode("utf-8")
    all_payloads = [
        *checksummed,
        (f"{root_name}/{INTERNAL_CHECKSUMS}", checksum_bytes),
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        destination,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        strict_timestamps=True,
    ) as archive:
        for name, payload in sorted(all_payloads):
            archive.writestr(_zip_info(name), payload, compresslevel=9)


def _parse_checksum_lines(text: str, label: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        match = re.fullmatch(r"([0-9a-f]{64})  (\./)?(.+)", line)
        if match is None:
            raise ValueError(f"{label} has invalid line {line_number}.")
        name = match.group(3)
        _validate_archive_path(name, f"{label} line {line_number}")
        if name in parsed:
            raise ValueError(f"{label} lists {name!r} more than once.")
        parsed[name] = match.group(1)
    if not parsed:
        raise ValueError(f"{label} is empty.")
    return parsed


def _decode_embedded_utf8(payload: bytes, label: str) -> str:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8.") from exc
    if "\x00" in text:
        raise ValueError(f"{label} contains a NUL byte.")
    _validate_no_local_paths(text, label)
    return text


def _validate_embedded_payload(
    payload: bytes,
    *,
    archive_kind: str,
    relative: str,
    role: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> None:
    label = f"embedded member {relative}"
    suffix = PurePosixPath(relative).suffix.lower()
    if archive_kind == "aggregate_only_supplementary":
        if len(payload) > _MAX_SUPPLEMENTARY_FILE_BYTES:
            raise ValueError(f"{label} exceeds the compact aggregate file limit.")
        if suffix not in SUPPLEMENTARY_SUFFIXES:
            raise ValueError(f"{label} has an unsafe supplementary suffix.")
        text = _decode_embedded_utf8(payload, label)
        if role is None or role not in _SUPPLEMENTARY_ROLE_SCHEMAS:
            raise ValueError(f"{label} lacks a closed supplementary role.")
        _validate_supplementary_schema_text(
            text,
            role=role,
            suffix=suffix,
            label=label,
        )
        if provenance is None:
            raise ValueError(f"{label} lacks package provenance.")
        _validate_supplementary_text_run_binding(
            text,
            role=role,
            suffix=suffix,
            confirmatory_run_id=_require_nonempty_string(
                provenance.get("confirmatory_run_id"),
                f"{label} confirmatory run provenance",
            ),
            historical_aggregate_run_id=_require_nonempty_string(
                provenance.get("historical_aggregate_run_id"),
                f"{label} historical run provenance",
            ),
        )
        return
    if suffix in {".csv", ".json", ".tex", ".bib", ".cls", ".sty", ".bst", ".svg", ".py", ".sh", ".md", ".txt"}:
        text = _decode_embedded_utf8(payload, label)
        if suffix == ".csv":
            _validate_csv_text(text, label)
        elif suffix == ".json":
            _validate_json_text(text, label)
    else:
        # Binary PDF/image metadata must not embed a workstation path.
        _validate_no_local_paths(payload.decode("latin-1"), label)


def _verify_internal_archive(
    path: Path,
    *,
    expected_kind: str,
    expected_root: str,
) -> dict[str, object]:
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"{path.name} failed ZIP CRC validation.")
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError(f"{path.name} contains duplicate members.")
        expected_prefix = f"{expected_root}/"
        total_embedded_bytes = 0
        for info in archive.infolist():
            name = info.filename
            if not name.startswith(expected_prefix):
                raise ValueError(f"{path.name} contains an unexpected root.")
            relative = name.removeprefix(expected_prefix)
            _validate_archive_path(relative, f"{path.name} member")
            if info.flag_bits & 0x1:
                raise ValueError(f"{path.name} contains an encrypted member.")
            mode = (info.external_attr >> 16) & 0xFFFF
            if (
                info.date_time != _ZIP_TIMESTAMP
                or info.compress_type != zipfile.ZIP_DEFLATED
                or info.create_system != 3
                or mode != 0o100644
                or info.extra
                or info.comment
            ):
                raise ValueError(
                    f"{path.name} has noncanonical ZIP metadata for {name!r}."
                )
            total_embedded_bytes += info.file_size
        if (
            expected_kind == "aggregate_only_supplementary"
            and total_embedded_bytes > _MAX_SUPPLEMENTARY_TOTAL_BYTES
        ):
            raise ValueError(f"{path.name} exceeds the compact archive limit.")
        manifest_name = f"{expected_root}/{INTERNAL_MANIFEST}"
        checksums_name = f"{expected_root}/{INTERNAL_CHECKSUMS}"
        if manifest_name not in names or checksums_name not in names:
            raise ValueError(f"{path.name} lacks its internal manifest/checksums.")
        manifest_text = archive.read(manifest_name).decode("utf-8")
        _validate_no_local_paths(manifest_text, f"{path.name} manifest")
        manifest = json.loads(manifest_text)
        manifest_map = _require_mapping(manifest, f"{path.name} manifest")
        _require_exact_keys(
            manifest_map,
            {
                "schema_version",
                "archive_kind",
                "root_name",
                "submission_id",
                "entries",
                "provenance",
                "content_boundary",
            },
            f"{path.name} manifest",
        )
        if (
            manifest_map.get("schema_version")
            != "jdsa-v13-internal-package-manifest-v1"
            or manifest_map.get("archive_kind") != expected_kind
            or manifest_map.get("root_name") != expected_root
            or manifest_map.get("submission_id") != SUBMISSION_ID
        ):
            raise ValueError(f"{path.name} has an invalid internal identity.")
        boundary = _require_mapping(
            manifest_map.get("content_boundary"),
            f"{path.name} content boundary",
        )
        _require_exact_keys(
            boundary,
            {
                "confidential_or_real_claim_data_included",
                "row_level_claim_data_included",
                "row_level_identifiers_included",
                "row_level_scores_or_predictions_included",
                "fold_assignments_included",
                "local_absolute_paths_included",
                "hidden_or_cache_files_included",
            },
            f"{path.name} content boundary",
        )
        if any(value is not False for value in boundary.values()):
            raise ValueError(f"{path.name} does not declare a public-safe boundary.")
        provenance = _require_mapping(
            manifest_map.get("provenance"),
            f"{path.name} provenance",
        )
        _require_exact_keys(
            provenance,
            {
                "branch",
                "code_commit",
                "public_commit",
                "protocol_commit",
                "execution_commit",
                "confirmatory_seed",
                "confirmatory_run_id",
                "historical_aggregate_run_id",
                "release_tag",
                "release_url",
                "release_zip_sha256",
                "release_receipt_sha256",
                "prepackage_report_sha256",
                "test_evidence_sha256",
                "asset_manifest_sha256",
                "asset_source_tree_sha256",
                "authoritative_release_response_sha256",
            },
            f"{path.name} provenance",
        )
        _validate_json_scalars(provenance, f"{path.name} provenance")
        records = _require_list(
            manifest_map.get("entries"), f"{path.name} manifest entries"
        )
        recorded_paths: set[str] = set()
        roles: set[str] = set()
        role_counts: dict[str, int] = {}
        for index, raw_record in enumerate(records):
            record = _require_mapping(
                raw_record, f"{path.name} manifest entry {index}"
            )
            expected_record_keys = (
                {"path", "role", "sha256", "size_bytes", "aggregation_level"}
                if expected_kind == "aggregate_only_supplementary"
                else {"path", "role", "sha256", "size_bytes"}
            )
            _require_exact_keys(
                record,
                expected_record_keys,
                f"{path.name} manifest entry {index}",
            )
            relative = _validate_archive_path(
                record.get("path"), f"{path.name} manifest entry path"
            )
            if relative in recorded_paths:
                raise ValueError(f"{path.name} repeats manifest path {relative!r}.")
            recorded_paths.add(relative)
            role = _require_nonempty_string(
                record.get("role"), f"{path.name} manifest role"
            )
            allowed_roles = (
                SUPPLEMENTARY_ROLES
                if expected_kind == "aggregate_only_supplementary"
                else LATEX_ROLES
            )
            if role not in allowed_roles:
                raise ValueError(f"{path.name} contains unsupported role {role!r}.")
            role_counts[role] = role_counts.get(role, 0) + 1
            if (
                expected_kind == "aggregate_only_supplementary"
                and role_counts[role] != 1
            ):
                raise ValueError(
                    f"{path.name} repeats supplementary role {role!r}."
                )
            suffix = PurePosixPath(relative).suffix.lower()
            if expected_kind == "aggregate_only_supplementary":
                aggregation_level = _require_nonempty_string(
                    record.get("aggregation_level"),
                    f"{path.name} aggregation level",
                )
                if aggregation_level not in AGGREGATION_LEVELS:
                    raise ValueError(
                        f"{path.name} has unsupported aggregation level."
                    )
                expected_relative = (
                    f"evidence/{role}"
                    f"{_SUPPLEMENTARY_ROLE_SCHEMAS[role]['suffix']}"
                )
                if relative != expected_relative:
                    raise ValueError(
                        f"{path.name} uses a noncanonical path for role "
                        f"{role!r}."
                    )
                if (
                    aggregation_level
                    != _SUPPLEMENTARY_ROLE_AGGREGATION_LEVEL[role]
                ):
                    raise ValueError(
                        f"{path.name} uses a noncanonical aggregation level "
                        f"for role {role!r}."
                    )
                if suffix not in SUPPLEMENTARY_SUFFIXES:
                    raise ValueError(
                        f"{path.name} has an unsafe supplementary suffix."
                    )
            elif suffix not in LATEX_ROLE_SUFFIXES[role]:
                raise ValueError(
                    f"{path.name} member suffix conflicts with role {role!r}."
                )
            roles.add(role)
            member = f"{expected_root}/{relative}"
            if member not in names:
                raise ValueError(f"{path.name} omits manifest member {relative!r}.")
            payload = archive.read(member)
            if (
                _require_sha256(
                    record.get("sha256"), f"{path.name} manifest digest"
                )
                != _sha256_bytes(payload)
                or record.get("size_bytes") != len(payload)
            ):
                raise ValueError(
                    f"{path.name} manifest digest/size mismatch for {relative!r}."
                )
            _validate_embedded_payload(
                payload,
                archive_kind=expected_kind,
                relative=relative,
                role=role,
                provenance=provenance,
            )
        expected_members = {
            *(f"{expected_root}/{relative}" for relative in recorded_paths),
            manifest_name,
            checksums_name,
        }
        if set(names) != expected_members:
            raise ValueError(f"{path.name} contains undeclared members.")
        checksum_map = _parse_checksum_lines(
            archive.read(checksums_name).decode("utf-8"),
            f"{path.name} internal checksums",
        )
        expected_checksum_paths = {
            *recorded_paths,
            INTERNAL_MANIFEST,
        }
        if set(checksum_map) != expected_checksum_paths:
            raise ValueError(f"{path.name} internal checksum inventory differs.")
        for relative, expected_digest in checksum_map.items():
            observed = _sha256_bytes(
                archive.read(f"{expected_root}/{relative}")
            )
            if observed != expected_digest:
                raise ValueError(
                    f"{path.name} internal digest mismatch for {relative!r}."
                )
    required_roles = (
        REQUIRED_LATEX_ROLES
        if expected_kind == "latex_source"
        else REQUIRED_SUPPLEMENTARY_ROLES
    )
    if not required_roles.issubset(roles):
        raise ValueError(
            f"{path.name} lacks required roles: {sorted(required_roles - roles)}."
        )
    if (
        expected_kind == "aggregate_only_supplementary"
        and len(roles) != len(records)
    ):
        raise ValueError(
            f"{path.name} must contain exactly one file per supplementary role."
        )
    return {
        "status": "PASS",
        "sha256": _sha256(path),
        "member_count": len(names),
        "roles": sorted(roles),
    }


def _compile_extracted_latex_archive(
    archive_path: Path,
    *,
    expected_clean_pdf: Path,
) -> dict[str, object]:
    """Extract the sealed ZIP, compile its main source, and compare exact PDF bytes."""

    executable = shutil.which("tectonic")
    if executable is None:
        raise ValueError(
            "Tectonic is required to compile and verify the extracted LaTeX ZIP."
        )
    with tempfile.TemporaryDirectory(
        prefix=".v13-latex-archive-compile-"
    ) as temporary_name:
        temporary = Path(temporary_name)
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                relative = PurePosixPath(info.filename)
                destination = temporary.joinpath(*relative.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(info.filename))
        source = temporary / LATEX_ROOT / "manuscript.tex"
        if not source.is_file():
            raise ValueError("Extracted LaTeX ZIP lacks canonical manuscript.tex.")
        output = temporary / "compiled"
        output.mkdir()
        completed = subprocess.run(
            [
                executable,
                "--keep-logs",
                "--outdir",
                str(output),
                str(source),
            ],
            cwd=source.parent,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={
                **os.environ,
                "SOURCE_DATE_EPOCH": "0",
                "TZ": "UTC",
                "LANG": "C",
                "LC_ALL": "C",
            },
        )
        compiled_pdf = output / "manuscript.pdf"
        if completed.returncode != 0 or not compiled_pdf.is_file():
            raise ValueError(
                "Extracted LaTeX ZIP did not compile successfully with Tectonic: "
                f"{completed.stdout[-2000:]}"
            )
        _validate_pdf(compiled_pdf, "extracted LaTeX ZIP compiled manuscript")
        expected_digest = _sha256(expected_clean_pdf)
        compiled_digest = _sha256(compiled_pdf)
        if (
            compiled_digest != expected_digest
            or compiled_pdf.read_bytes() != expected_clean_pdf.read_bytes()
        ):
            raise ValueError(
                "Extracted LaTeX ZIP compilation differs from the final clean "
                "manuscript PDF."
            )
        log_path = output / "manuscript.log"
        if not log_path.is_file():
            raise ValueError(
                "Extracted LaTeX ZIP compilation did not retain its Tectonic log."
            )
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        unresolved = [
            pattern
            for pattern in (
                r"undefined references?",
                r"citation .+ undefined",
                r"reference .+ undefined",
                r"multiply[- ]defined labels?",
                r"rerun to get cross-references right",
            )
            if re.search(pattern, log_text, re.IGNORECASE)
        ]
        if unresolved:
            raise ValueError(
                "Extracted LaTeX ZIP compilation has unresolved references: "
                f"{unresolved}."
            )
        return {
            "status": "PASS",
            "source_path": "manuscript.tex",
            "source_sha256": _sha256(source),
            "compiled_pdf_sha256": compiled_digest,
            "expected_clean_pdf_sha256": expected_digest,
            "byte_identical_to_final_clean_pdf": True,
            "tectonic_log_sha256": _sha256(log_path),
        }


def _build_archive_twice(
    destination: Path,
    *,
    archive_kind: str,
    root_name: str,
    entries: Sequence[ArchiveInput],
    provenance: Mapping[str, Any],
) -> dict[str, object]:
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.stem}-double-build-",
        dir=destination.parent,
    ) as temp_name:
        second = Path(temp_name) / destination.name
        _build_archive_once(
            destination,
            archive_kind=archive_kind,
            root_name=root_name,
            entries=entries,
            provenance=provenance,
        )
        _build_archive_once(
            second,
            archive_kind=archive_kind,
            root_name=root_name,
            entries=entries,
            provenance=provenance,
        )
        if destination.read_bytes() != second.read_bytes():
            raise ValueError(
                f"{destination.name} was not byte-identical across two builds."
            )
    verification = _verify_internal_archive(
        destination,
        expected_kind=archive_kind,
        expected_root=root_name,
    )
    verification["double_build_byte_identical"] = True
    return verification


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise ValueError(
            f"Git identity check failed for {' '.join(args)}: "
            f"{completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def _git_bytes(repo: Path, *args: str) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
    )
    if completed.returncode:
        raise ValueError(
            f"Git identity check failed for {' '.join(args)}: "
            f"{completed.stderr.decode('utf-8', errors='replace').strip()}"
        )
    return completed.stdout


def _tracked_worktree_snapshot(repo: Path) -> tuple[str, int]:
    raw_paths = _git_bytes(repo, "ls-files", "-z")
    paths = [value for value in raw_paths.split(b"\0") if value]
    digest = hashlib.sha256()
    for raw_path in paths:
        relative = raw_path.decode("utf-8", errors="surrogateescape")
        path = repo / relative
        if path.is_symlink():
            payload = os.readlink(path).encode(
                "utf-8", errors="surrogateescape"
            )
        elif path.is_file():
            payload = path.read_bytes()
        else:
            raise ValueError(f"Tracked worktree path is missing: {relative}")
        digest.update(len(raw_path).to_bytes(8, "big"))
        digest.update(raw_path)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(hashlib.sha256(payload).digest())
    return digest.hexdigest(), len(paths)


def _repository_snapshot(repo: Path) -> dict[str, object]:
    status = _git(
        repo,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )
    if status:
        raise ValueError(
            "Repository must be completely clean for canonical PREPACKAGE QA "
            f"binding: {status.splitlines()[:20]}"
        )
    index = _git_bytes(repo, "ls-files", "--stage", "-z")
    tracked_worktree_sha256, tracked_file_count = (
        _tracked_worktree_snapshot(repo)
    )
    return {
        "head_commit": _git(repo, "rev-parse", "--verify", "HEAD"),
        "head_tree": _git(repo, "rev-parse", "HEAD^{tree}"),
        "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "index_sha256": _sha256_bytes(index),
        "tracked_worktree_sha256": tracked_worktree_sha256,
        "tracked_file_count": tracked_file_count,
        "status_porcelain_sha256": _sha256_bytes(status.encode("utf-8")),
        "clean": True,
    }


def _records_sha256(value: object) -> str:
    return _sha256_bytes(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _verify_repository_identity(repository: Mapping[str, Any]) -> dict[str, object]:
    _require_exact_keys(
        repository,
        {
            "root",
            "branch",
            "remote",
            "code_commit",
            "public_commit",
            "protocol_commit",
            "execution_commit",
        },
        "repository",
    )
    root_value = _require_nonempty_string(repository["root"], "repository.root")
    root = Path(root_value).expanduser()
    if not root.is_absolute():
        raise ValueError("repository.root must be an absolute path.")
    root = root.resolve()
    if not (root / ".git").exists():
        raise ValueError("repository.root is not a Git working tree.")
    branch = _require_nonempty_string(repository["branch"], "repository.branch")
    remote = _require_nonempty_string(repository["remote"], "repository.remote")
    remote_url = _git(root, "config", "--get", f"remote.{remote}.url")
    remote_match = _GITHUB_REMOTE_RE.fullmatch(remote_url)
    if remote_match is None:
        raise ValueError(
            "repository.remote must resolve from a canonical github.com remote URL."
        )
    commits = {
        key: _require_commit(repository[key], f"repository.{key}")
        for key in (
            "code_commit",
            "public_commit",
            "protocol_commit",
            "execution_commit",
        )
    }
    if _git(root, "rev-parse", "--abbrev-ref", "HEAD") != branch:
        raise ValueError("The checked-out branch differs from repository.branch.")
    head_commit = _git(root, "rev-parse", "HEAD")
    if (
        head_commit != commits["code_commit"]
        or commits["code_commit"] != commits["public_commit"]
    ):
        raise ValueError(
            "The checked-out HEAD, repository.code_commit, and "
            "repository.public_commit must be identical."
        )
    for commit in commits.values():
        _git(root, "cat-file", "-e", f"{commit}^{{commit}}")
    _git(
        root,
        "merge-base",
        "--is-ancestor",
        commits["protocol_commit"],
        commits["execution_commit"],
    )
    _git(
        root,
        "merge-base",
        "--is-ancestor",
        commits["execution_commit"],
        commits["public_commit"],
    )
    dirty_tracked = _git(root, "status", "--porcelain", "--untracked-files=no")
    if dirty_tracked:
        raise ValueError(
            "Tracked repository files are modified; package provenance is not sealed."
        )
    porcelain = _git(
        root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "-z",
    )
    for raw_record in filter(None, porcelain.split("\x00")):
        if not raw_record.startswith("?? "):
            continue
        relative = raw_record[3:]
        path = PurePosixPath(relative)
        root_part = path.parts[0] if path.parts else ""
        name = path.name
        if (
            root_part in _REPOSITORY_MUTATION_ROOTS
            or root_part == ".github"
            or relative in _REPOSITORY_MUTATION_FILES
            or name.startswith("requirements")
            or name.endswith((".lock", ".toml"))
            or name in {"AGENTS.md", "CODEOWNERS"}
        ):
            raise ValueError(
                "Untracked repository code/config/test mutation is not "
                f"permitted at package time: {relative}"
            )
    remote_head = _git(
        root,
        "ls-remote",
        "--heads",
        remote,
        f"refs/heads/{branch}",
    ).splitlines()
    expected_remote_line = f"{commits['code_commit']}\trefs/heads/{branch}"
    if remote_head != [expected_remote_line]:
        raise ValueError(
            "The current code commit is not the exact pushed remote branch head."
        )
    remote_refs = _git(root, "ls-remote", remote).splitlines()
    if not any(
        line.split("\t", maxsplit=1)[0] == commits["public_commit"]
        for line in remote_refs
        if "\t" in line
    ):
        raise ValueError(
            "repository.public_commit is not reachable from the configured remote."
        )
    public_git_tree = _git(root, "rev-parse", f"{commits['public_commit']}^{{tree}}")
    execution_git_tree = _git(
        root,
        "rev-parse",
        f"{commits['execution_commit']}^{{tree}}",
    )
    return {
        "root": root,
        "branch": branch,
        "remote": remote,
        "remote_url": remote_url,
        "git_tree": public_git_tree,
        "public_git_tree": public_git_tree,
        "execution_git_tree": execution_git_tree,
        "github_owner": remote_match.group("owner"),
        "github_repository": remote_match.group("repository"),
        **commits,
        "manuscript_response_git_exclusion": "PASS",
        "remote_branch_reachability": "PASS",
    }


def _verify_manuscript_payloads_not_tracked(
    repository_root: Path,
    pdfs: Mapping[str, Path],
    latex_entries: Sequence[ArchiveInput],
    *,
    manuscript_dir: Path,
    response_dir: Path,
) -> dict[str, Path]:
    tracked = set(
        filter(
            None,
            _git(repository_root, "ls-files", "-z").split("\x00"),
        )
    )
    canonical_sources = {
        "clean_manuscript_source": manuscript_dir / "manuscript.tex",
        "marked_manuscript_source": manuscript_dir / "manuscript_marked.tex",
        "response_source": response_dir / "response_to_reviewers.tex",
    }
    for label, path in canonical_sources.items():
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Canonical {label} is missing or symbolic: {path}")
    clean_entries = [
        entry.source
        for entry in latex_entries
        if entry.role == "final_clean_source"
    ]
    if clean_entries != [canonical_sources["clean_manuscript_source"].resolve()]:
        raise ValueError(
            "The final clean LaTeX archive source is not the canonical "
            "manuscript.tex."
        )
    manuscript_payloads = [
        *pdfs.values(),
        *canonical_sources.values(),
        *(
            entry.source
            for entry in latex_entries
            if entry.role != "figure_generation_entry_point"
        ),
    ]
    for source in manuscript_payloads:
        if not _path_is_within(source, repository_root):
            continue
        relative = source.relative_to(repository_root).as_posix()
        if relative in tracked:
            raise ValueError(
                f"Manuscript/response payload is committed to Git: {relative}"
            )
    for directory, label in (
        (manuscript_dir, "manuscript"),
        (response_dir, "response"),
    ):
        if not _path_is_within(directory, repository_root):
            raise ValueError(
                f"The canonical {label} directory must be inside the repository."
            )
        relative_dir = directory.relative_to(repository_root).as_posix()
        committed_descendants = sorted(
            path
            for path in tracked
            if path == relative_dir or path.startswith(f"{relative_dir}/")
        )
        if committed_descendants:
            raise ValueError(
                f"Canonical {label} files are committed to Git: "
                f"{committed_descendants}."
            )
    return canonical_sources


def _validate_pdf(path: Path, label: str) -> None:
    payload = path.read_bytes()
    if not payload.startswith(b"%PDF-") or b"%%EOF" not in payload[-2048:]:
        raise ValueError(f"{label} is not a complete PDF file.")
    _validate_no_local_paths(payload.decode("latin-1"), label)
    try:
        reader = PdfReader(path, strict=True)
        if reader.is_encrypted:
            raise ValueError(f"{label} may not be encrypted.")
        if not reader.pages:
            raise ValueError(f"{label} has no pages.")
        for page_number, page in enumerate(reader.pages, start=1):
            if (
                float(page.mediabox.width) <= 0
                or float(page.mediabox.height) <= 0
            ):
                raise ValueError(
                    f"{label} page {page_number} has an invalid media box."
                )
        metadata = reader.metadata
        if metadata:
            _validate_no_local_paths(
                "\n".join(str(value) for value in metadata.values()),
                f"{label} metadata",
            )
    except (PdfReadError, OSError, TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(label):
            raise
        raise ValueError(f"{label} is not a strictly parseable PDF.") from exc


def _validate_json_scalars(value: object, label: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"{label} has an invalid key.")
            _validate_json_scalars(child, f"{label}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _validate_json_scalars(child, f"{label}[{index}]")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number.")
    elif value is not None and not isinstance(value, (str, int, bool)):
        raise ValueError(f"{label} contains an unsupported JSON value.")
    if isinstance(value, str):
        _validate_no_local_paths(value, label)


def _validate_status_record(
    raw: object,
    label: str,
    *,
    extra_keys: Iterable[str] = (),
) -> Mapping[str, Any]:
    record = _require_mapping(raw, label)
    _require_exact_keys(record, {"status", "evidence", *extra_keys}, label)
    if record["status"] not in {"PASS", "FAIL"}:
        raise ValueError(f"{label}.status must be PASS or FAIL.")
    _require_nonempty_string(record["evidence"], f"{label}.evidence")
    _validate_no_local_paths(str(record["evidence"]), f"{label}.evidence")
    return record


def _validate_readiness(
    readiness: Mapping[str, Any],
) -> dict[str, Any]:
    _require_exact_keys(
        readiness,
        {
            "selected_confirmatory_seed",
            "confirmatory_run_id",
            "final_access",
            "final_model",
            "selected_hyperparameters",
            "principal_metrics",
            "historical_analysis",
            "data_boundary",
            "remaining_limitations",
            "manuscript_or_response_committed",
        },
        "readiness",
    )
    if readiness["selected_confirmatory_seed"] != CONFIRMATORY_SEED:
        raise ValueError(
            f"The selected confirmatory seed must be {CONFIRMATORY_SEED}."
        )
    _require_nonempty_string(
        readiness["confirmatory_run_id"], "readiness.confirmatory_run_id"
    )
    final_access = _validate_status_record(
        readiness["final_access"],
        "readiness.final_access",
        extra_keys={"ledger_sha256"},
    )
    _require_sha256(
        final_access["ledger_sha256"],
        "readiness.final_access.ledger_sha256",
    )
    _require_nonempty_string(readiness["final_model"], "readiness.final_model")
    hyperparameters = _require_mapping(
        readiness["selected_hyperparameters"],
        "readiness.selected_hyperparameters",
    )
    metrics = _require_mapping(
        readiness["principal_metrics"], "readiness.principal_metrics"
    )
    if not hyperparameters or not metrics:
        raise ValueError(
            "Selected hyperparameters and principal metrics must be non-empty."
        )
    _validate_json_scalars(hyperparameters, "readiness.selected_hyperparameters")
    _validate_json_scalars(metrics, "readiness.principal_metrics")
    historical = _validate_status_record(
        readiness["historical_analysis"],
        "readiness.historical_analysis",
        extra_keys={"seed_count", "scenario_count", "aggregate_run_id"},
    )
    if historical["seed_count"] != 5 or historical["scenario_count"] != 10:
        raise ValueError(
            "Historical readiness must describe five seeds and ten scenarios."
        )
    _require_nonempty_string(
        historical["aggregate_run_id"],
        "readiness.historical_analysis.aggregate_run_id",
    )
    boundary = _require_mapping(
        readiness["data_boundary"], "readiness.data_boundary"
    )
    boundary_flags = {
        "confidential_or_real_claim_data_included",
        "row_level_claim_data_included",
        "row_level_identifiers_included",
        "row_level_scores_or_predictions_included",
        "fold_assignments_included",
    }
    _require_exact_keys(
        boundary,
        {*boundary_flags, "statement"},
        "readiness.data_boundary",
    )
    if any(boundary[name] is not False for name in boundary_flags):
        raise ValueError("The declared data boundary is not public-safe.")
    boundary_statement = _require_nonempty_string(
        boundary["statement"], "readiness.data_boundary.statement"
    )
    _validate_no_local_paths(
        boundary_statement, "readiness.data_boundary.statement"
    )
    limitations = _require_list(
        readiness["remaining_limitations"], "readiness.remaining_limitations"
    )
    if not limitations:
        raise ValueError("Remaining limitations must be stated explicitly.")
    for index, limitation in enumerate(limitations):
        text = _require_nonempty_string(
            limitation, f"readiness.remaining_limitations[{index}]"
        )
        _validate_no_local_paths(
            text, f"readiness.remaining_limitations[{index}]"
        )
    if readiness["manuscript_or_response_committed"] is not False:
        raise ValueError(
            "readiness.manuscript_or_response_committed must be false."
        )
    return {
        **dict(readiness),
        "final_access": dict(final_access),
        "historical_analysis": dict(historical),
    }


def _github_json(url: str) -> Mapping[str, Any]:
    request = Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "jdsa-v13-submission-verifier",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = response.read()
    except OSError as exc:
        raise ValueError(
            f"Could not verify the public GitHub release API: {url}"
        ) from exc
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("GitHub release API returned invalid JSON.") from exc
    return _require_mapping(value, "GitHub release API response")


def _github_bytes(url: str) -> bytes:
    request = Request(
        url,
        headers={"User-Agent": "jdsa-v13-submission-verifier"},
    )
    try:
        with urlopen(request, timeout=60) as response:
            return response.read()
    except OSError as exc:
        raise ValueError(
            f"Could not download and verify public release asset: {url}"
        ) from exc


def _git_path_bytes(
    repository_root: Path,
    commit: str,
    relative: str,
    *,
    required: bool,
) -> bytes | None:
    completed = subprocess.run(
        ["git", "-C", str(repository_root), "show", f"{commit}:{relative}"],
        check=False,
        capture_output=True,
    )
    if completed.returncode == 0:
        return completed.stdout
    if not required:
        return None
    raise ValueError(
        f"Git commit {commit} lacks required source path {relative!r}."
    )


def _validate_post_execution_change_audit(
    audit: Mapping[str, Any],
    *,
    repository_root: Path,
    protocol_commit: str,
    execution_commit: str,
    execution_git_tree: str,
    public_commit: str,
    public_git_tree: str,
) -> dict[str, Any]:
    _require_exact_keys(
        audit,
        {
            "schema_version",
            "status",
            "protocol_commit",
            "execution_commit",
            "execution_git_tree",
            "code_commit",
            "public_commit",
            "public_git_tree",
            "allowed_changed_paths",
            "observed_changed_paths",
            "changed_path_set_sha256",
            "changed_files",
            "changed_file_records_sha256",
            "evaluation_affecting_path_changed",
            "audit_payload_sha256",
        },
        "post-execution change audit",
    )
    expected_paths = list(POST_EXECUTION_ALLOWED_CHANGED_PATHS)
    observed_paths = _require_list(
        audit.get("observed_changed_paths"),
        "post-execution observed changed paths",
    )
    allowed_paths = _require_list(
        audit.get("allowed_changed_paths"),
        "post-execution allowed changed paths",
    )
    changed_files = _require_mapping(
        audit.get("changed_files"),
        "post-execution changed-file records",
    )
    audit_payload = dict(audit)
    audit_payload.pop("audit_payload_sha256", None)
    if (
        audit.get("schema_version") != POST_EXECUTION_CHANGE_AUDIT_SCHEMA
        or audit.get("status") != "PASS"
        or audit.get("protocol_commit") != protocol_commit
        or audit.get("execution_commit") != execution_commit
        or audit.get("execution_git_tree") != execution_git_tree
        or audit.get("code_commit") != public_commit
        or audit.get("public_commit") != public_commit
        or audit.get("public_git_tree") != public_git_tree
        or allowed_paths != expected_paths
        or observed_paths != expected_paths
        or set(changed_files) != set(expected_paths)
        or audit.get("changed_path_set_sha256")
        != _records_sha256(expected_paths)
        or audit.get("changed_file_records_sha256")
        != _records_sha256(changed_files)
        or audit.get("evaluation_affecting_path_changed") is not False
        or audit.get("audit_payload_sha256")
        != _records_sha256(audit_payload)
    ):
        raise ValueError(
            "The post-execution change audit is not the exact closed, "
            "non-evaluation-affecting descendant contract."
        )
    raw_diff = _git(
        repository_root,
        "diff",
        "--name-status",
        "--no-renames",
        execution_commit,
        public_commit,
    )
    observed_diff: dict[str, str] = {}
    for line in raw_diff.splitlines():
        parts = line.split("\t")
        if len(parts) != 2 or parts[0] not in {"A", "M"}:
            raise ValueError(
                "The execution-to-public Git diff contains an unsupported "
                "status or malformed record."
            )
        status, relative = parts
        if relative in observed_diff:
            raise ValueError(
                "The execution-to-public Git diff repeats a changed path."
            )
        observed_diff[relative] = status
    if sorted(observed_diff) != expected_paths:
        raise ValueError(
            "The execution-to-public Git diff differs from the exact "
            "post-execution allowlist."
        )
    for relative in expected_paths:
        record = _require_mapping(
            changed_files.get(relative),
            f"post-execution changed-file record {relative}",
        )
        _require_exact_keys(
            record,
            {
                "status",
                "execution_blob_sha256",
                "public_blob_sha256",
            },
            f"post-execution changed-file record {relative}",
        )
        status = observed_diff[relative]
        execution_payload = _git_path_bytes(
            repository_root,
            execution_commit,
            relative,
            required=status == "M",
        )
        public_payload = _git_path_bytes(
            repository_root,
            public_commit,
            relative,
            required=True,
        )
        expected_execution_sha = (
            _sha256_bytes(execution_payload)
            if execution_payload is not None
            else None
        )
        if (
            record.get("status") != status
            or record.get("execution_blob_sha256")
            != expected_execution_sha
            or record.get("public_blob_sha256")
            != _sha256_bytes(public_payload or b"")
        ):
            raise ValueError(
                f"Post-execution changed-file blobs do not reconcile for "
                f"{relative!r}."
            )
    return dict(audit)


def _validate_public_code_payload(
    archive: zipfile.ZipFile,
    *,
    repository_root: Path,
    public_commit: str,
) -> dict[str, Any]:
    selected = (
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "main.py",
        "src",
        "configs",
        "scripts",
        "docs",
    )
    tracked = _git(
        repository_root,
        "ls-tree",
        "-r",
        "--name-only",
        public_commit,
        "--",
        *selected,
    ).splitlines()
    expected = {f"code/{relative}" for relative in tracked}
    observed = {
        name for name in archive.namelist() if name.startswith("code/")
    }
    if observed != expected or not expected:
        raise ValueError(
            "The production release code inventory differs from the exact "
            "public commit source selection."
        )
    transform = _require_mapping(
        json.loads(
            archive.read(
                "provenance/release_transform_manifest.json"
            ).decode("utf-8")
        ),
        "embedded production release transform manifest",
    )
    raw_transform_records = _require_list(
        transform.get("records"),
        "embedded production release transform records",
    )
    transform_records: dict[str, Mapping[str, Any]] = {}
    for raw_record in raw_transform_records:
        record = _require_mapping(
            raw_record,
            "embedded production release transform record",
        )
        path = _require_nonempty_string(
            record.get("archive_path"),
            "embedded production release transform path",
        )
        if path in transform_records:
            raise ValueError(
                "The production release transform graph repeats a path."
            )
        transform_records[path] = record
    records: dict[str, dict[str, object]] = {}
    for relative in tracked:
        archive_path = f"code/{relative}"
        source_payload = _git_path_bytes(
            repository_root,
            public_commit,
            relative,
            required=True,
        )
        payload = archive.read(archive_path)
        projected_payload, transformations = _public_projection_bytes(
            Path(relative),
            archive_path,
            [],
            payload=source_payload,
        )
        record = _require_mapping(
            transform_records.get(archive_path),
            f"public source transform record {relative}",
        )
        content_changing = {
            "absolute_paths_projected",
            "row_exemplars_removed",
            "nonfinite_json_values_replaced",
            "png_metadata_chunks_removed",
        }
        if (
            projected_payload != payload
            or record.get("private_source_sha256")
            != _sha256_bytes(source_payload or b"")
            or record.get("private_source_size_bytes")
            != len(source_payload or b"")
            or record.get("public_sha256") != _sha256_bytes(payload)
            or record.get("public_size_bytes") != len(payload)
            or record.get("projection_id")
            != "deterministic-public-projection-v1"
            or record.get("transformations") != transformations
            or any(
                int(transformations.get(key, -1)) != 0
                for key in content_changing
            )
        ):
            raise ValueError(
                f"The production release source projection differs from the "
                f"hash-bound public commit for {relative!r}."
            )
        records[relative] = {
            "source_sha256": _sha256_bytes(source_payload or b""),
            "public_projection_sha256": _sha256_bytes(payload),
            "public_projection_size_bytes": len(payload),
            "transformations": transformations,
        }
    return {
        "status": "PASS",
        "file_count": len(records),
        "files": records,
        "sha256": _records_sha256(records),
    }


def _validate_v13_release_inventory(
    release_zip: Path,
    *,
    tag: str,
    url: str,
    repository: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the production v13 full code-and-evidence release graph."""

    repository_root = Path(str(repository["root"]))
    public_commit = str(repository["public_commit"])
    public_git_tree = str(repository["public_git_tree"])
    protocol_commit = str(repository["protocol_commit"])
    execution_commit = str(repository["execution_commit"])
    execution_git_tree = str(repository["execution_git_tree"])
    with zipfile.ZipFile(release_zip) as archive:
        names = set(archive.namelist())
        if not V13_RELEASE_REQUIRED_PATHS.issubset(names) or (
            "release_manifest.json" not in names
        ):
            raise ValueError(
                "The production v13 release omits required inventory, "
                "supersession, evidence, or manifest members."
            )
        inventory_payload = archive.read(V13_RELEASE_INVENTORY_PATH)
        inventory = _require_mapping(
            json.loads(inventory_payload.decode("utf-8")),
            "embedded production v13 release inventory",
        )
        _require_exact_keys(
            inventory,
            {
                "schema_version",
                "release_tag",
                "release_url",
                "code_commit",
                "public_commit",
                "git_tree",
                "protocol_commit",
                "execution_commit",
                "execution_git_tree",
                "post_execution_change_audit",
                "derived_tool_sha256",
                "confirmatory",
                "historical",
                "archive_graph",
                "v12_supersession",
            },
            "embedded production v13 release inventory",
        )
        if (
            inventory.get("schema_version") != V13_RELEASE_INVENTORY_SCHEMA
            or inventory.get("release_tag") != tag
            or inventory.get("release_url") != url
            or inventory.get("code_commit") != public_commit
            or inventory.get("public_commit") != public_commit
            or inventory.get("git_tree") != public_git_tree
            or inventory.get("protocol_commit") != protocol_commit
            or inventory.get("execution_commit") != execution_commit
            or inventory.get("execution_git_tree") != execution_git_tree
        ):
            raise ValueError(
                "The production v13 release inventory is not bound to the "
                "exact tag, URL, public commit/tree, protocol commit, and "
                "execution commit/tree."
            )
        post_execution_change_audit = _validate_post_execution_change_audit(
            _require_mapping(
                inventory.get("post_execution_change_audit"),
                "embedded post-execution change audit",
            ),
            repository_root=repository_root,
            protocol_commit=protocol_commit,
            execution_commit=execution_commit,
            execution_git_tree=execution_git_tree,
            public_commit=public_commit,
            public_git_tree=public_git_tree,
        )
        derived_tool_sha256 = _require_mapping(
            inventory.get("derived_tool_sha256"),
            "embedded derived-tool source hashes",
        )
        if set(derived_tool_sha256) != set(DERIVED_TOOL_PATHS):
            raise ValueError(
                "The production release derived-tool hash universe is not exact."
            )
        for relative in DERIVED_TOOL_PATHS:
            public_payload = _git_path_bytes(
                repository_root,
                public_commit,
                relative,
                required=True,
            )
            if derived_tool_sha256.get(relative) != _sha256_bytes(
                public_payload or b""
            ):
                raise ValueError(
                    f"The production release derived-tool hash is stale for "
                    f"{relative!r}."
                )
        public_source_tree = _validate_public_code_payload(
            archive,
            repository_root=repository_root,
            public_commit=public_commit,
        )
        graph = _require_mapping(
            inventory.get("archive_graph"),
            "embedded production v13 archive graph",
        )
        _require_exact_keys(
            graph,
            {
                "schema_version",
                "archive_paths",
                "archive_file_count",
                "path_set_sha256",
            },
            "embedded production v13 archive graph",
        )
        raw_paths = _require_list(
            graph.get("archive_paths"),
            "embedded production v13 archive paths",
        )
        if (
            graph.get("schema_version") != V13_RELEASE_GRAPH_SCHEMA
            or any(not isinstance(path, str) for path in raw_paths)
            or raw_paths != sorted(raw_paths)
            or len(raw_paths) != len(set(raw_paths))
            or set(raw_paths) != names
            or graph.get("archive_file_count") != len(raw_paths)
            or graph.get("path_set_sha256") != _records_sha256(raw_paths)
        ):
            raise ValueError(
                "The production v13 release archive graph is not exact."
            )
        essential_paths = {
            *V13_RELEASE_REQUIRED_PATHS,
            "release_manifest.json",
            "provenance/dual_provenance_manifest.json",
            "code/README.md",
            "code/LICENSE",
            "code/pyproject.toml",
            "code/requirements.txt",
            "code/requirements-dev.txt",
            "code/main.py",
            "historical_corrected/provenance/execution_identity.json",
            "confirmatory/provenance/execution_identity.json",
            "confirmatory/provenance/preaccess_attestation.json",
            "confirmatory/provenance/orchestration_plan.json",
            "confirmatory/provenance/orchestration_completion.json",
            "confirmatory/provenance/scenario_manifest.json",
            "confirmatory/provenance/scenario_completion.json",
            "confirmatory/provenance/frozen_policy.json",
            "confirmatory/provenance/final_test_access.json",
            "confirmatory/provenance/experiment_manifest.json",
            "confirmatory/provenance/split_manifest.json",
            "confirmatory/provenance/final_test_partition_evidence.json",
            *(
                f"historical_corrected/aggregate_primary/{name}"
                for name in V13_RELEASE_PRIMARY_AGGREGATE_FILES
            ),
            *(
                "historical_corrected/aggregate_ten_scenario/"
                f"{name}"
                for name in V13_RELEASE_CORRECTED_AGGREGATE_FILES
            ),
            *(
                f"confirmatory/evidence/{name}"
                for name in V13_RELEASE_CONFIRMATORY_EVIDENCE_FILES
            ),
            *(
                f"confirmatory/feature_contract/{name}"
                for name in V13_RELEASE_FEATURE_CONTRACT_FILES
            ),
            *(
                path
                for scenario_id in V13_HISTORICAL_SCENARIO_IDS
                for path in (
                    "historical_corrected/scenarios/"
                    f"{scenario_id}/scenario_manifest.json",
                    "historical_corrected/scenarios/"
                    f"{scenario_id}/scenario_completion.json",
                    *(
                        "historical_corrected/scenarios/"
                        f"{scenario_id}/model/{name}"
                        for name in V13_RELEASE_SCENARIO_MODEL_ESSENTIALS
                    ),
                )
            ),
        }
        required_code_prefixes = (
            "code/src/",
            "code/configs/",
            "code/scripts/",
            "code/docs/",
        )
        if (
            not essential_paths.issubset(names)
            or any(
                not any(path.startswith(prefix) for path in names)
                for prefix in required_code_prefixes
            )
        ):
            raise ValueError(
                "The production v13 archive graph omits required full code, "
                "aggregate, scenario, confirmatory, or provenance evidence."
            )
        release_manifest = _require_mapping(
            json.loads(archive.read("release_manifest.json").decode("utf-8")),
            "embedded production release manifest",
        )
        release_files = _require_mapping(
            release_manifest.get("files"),
            "embedded production release file inventory",
        )
        if (
            set(release_files) | {"release_manifest.json"} != names
            or release_manifest.get("release_id") != tag
        ):
            raise ValueError(
                "The production release manifest and archive graph differ."
            )
        transform = _require_mapping(
            json.loads(
                archive.read(
                    "provenance/release_transform_manifest.json"
                ).decode("utf-8")
            ),
            "embedded production release transform manifest",
        )
        raw_transform_records = _require_list(
            transform.get("records"),
            "embedded production release transform records",
        )
        transform_records: dict[str, Mapping[str, Any]] = {}
        for index, raw_record in enumerate(raw_transform_records):
            record = _require_mapping(
                raw_record,
                f"embedded production release transform record {index}",
            )
            path = _require_nonempty_string(
                record.get("archive_path"),
                f"embedded production release transform record {index} path",
            )
            if path in transform_records:
                raise ValueError(
                    "The production release transform graph repeats a path."
                )
            transform_records[path] = record
        expected_transformed_paths = names - {
            "release_manifest.json",
            "provenance/release_transform_manifest.json",
        }
        if (
            set(transform_records) != expected_transformed_paths
            or transform.get("record_count") != len(transform_records)
        ):
            raise ValueError(
                "The production release transform graph does not cover every "
                "allowlisted source exactly once."
            )

        def validate_transformed_source(
            descriptor: Mapping[str, Any],
            *,
            path: str,
            label: str,
        ) -> bytes:
            if descriptor.get("path") != path:
                raise ValueError(f"{label} has the wrong production path.")
            private_digest = _require_sha256(
                descriptor.get("private_source_sha256"),
                f"{label} private source SHA-256",
            )
            record = _require_mapping(
                transform_records.get(path),
                f"{label} transform record",
            )
            payload = archive.read(path)
            if (
                record.get("private_source_sha256") != private_digest
                or record.get("public_sha256") != _sha256_bytes(payload)
                or release_files.get(path, {}).get("sha256")
                != _sha256_bytes(payload)
            ):
                raise ValueError(
                    f"{label} does not reconcile private source, public "
                    "projection, and release-manifest hashes."
                )
            return payload

        dual_payload = archive.read(
            "provenance/dual_provenance_manifest.json"
        )
        dual_transform = _require_mapping(
            transform_records.get(
                "provenance/dual_provenance_manifest.json"
            ),
            "embedded dual-provenance transform record",
        )
        if (
            dual_transform.get("public_sha256")
            != _sha256_bytes(dual_payload)
            or release_files.get(
                "provenance/dual_provenance_manifest.json",
                {},
            ).get("sha256")
            != _sha256_bytes(dual_payload)
        ):
            raise ValueError(
                "The embedded dual-provenance manifest is not hash-bound."
            )
        dual = _require_mapping(
            json.loads(dual_payload.decode("utf-8")),
            "embedded dual-provenance manifest",
        )
        _require_exact_keys(
            dual,
            {
                "schema_version",
                "release_id",
                "public_code",
                "historical_corrected",
                "confirmatory",
                "confidential_or_real_claim_data_included",
                "row_level_synthetic_data_included",
                "rights_unresolved_reference_data_included",
                "manuscript_or_reviewer_response_included",
            },
            "embedded dual-provenance manifest",
        )
        public_code = _require_mapping(
            dual.get("public_code"),
            "embedded dual-provenance public-code identity",
        )
        _require_exact_keys(
            public_code,
            {
                "code_commit",
                "public_commit",
                "git_tree",
                "protocol_commit",
                "execution_commit",
                "execution_git_tree",
                "post_execution_change_audit_sha256",
                "derived_tool_sha256",
            },
            "embedded dual-provenance public-code identity",
        )
        if (
            dual.get("schema_version") != "jdsa-dual-provenance-release-v3"
            or dual.get("release_id") != tag
            or public_code.get("code_commit") != public_commit
            or public_code.get("public_commit") != public_commit
            or public_code.get("git_tree") != public_git_tree
            or public_code.get("protocol_commit") != protocol_commit
            or public_code.get("execution_commit") != execution_commit
            or public_code.get("execution_git_tree") != execution_git_tree
            or public_code.get("post_execution_change_audit_sha256")
            != post_execution_change_audit["audit_payload_sha256"]
            or public_code.get("derived_tool_sha256")
            != dict(derived_tool_sha256)
            or any(
                dual.get(key) is not False
                for key in (
                    "confidential_or_real_claim_data_included",
                    "row_level_synthetic_data_included",
                    "rights_unresolved_reference_data_included",
                    "manuscript_or_reviewer_response_included",
                )
            )
        ):
            raise ValueError(
                "The embedded dual-provenance public-code identity is invalid."
            )

        confirmatory = _require_mapping(
            inventory.get("confirmatory"),
            "embedded production confirmatory identity",
        )
        _require_exact_keys(
            confirmatory,
            {
                "path",
                "private_source_sha256",
                "seed",
                "run_ids",
                "protocol_sha256",
                "freeze_sha256",
                "final_test_access_ledger_sha256",
            },
            "embedded production confirmatory identity",
        )
        confirmatory_run_ids = _require_mapping(
            confirmatory.get("run_ids"),
            "embedded production confirmatory run IDs",
        )
        _require_exact_keys(
            confirmatory_run_ids,
            {
                "generation_run_id",
                "model_experiment_id",
                "combined_run_id",
            },
            "embedded production confirmatory run IDs",
        )
        if (
            confirmatory.get("seed") != CONFIRMATORY_SEED
            or any(
                not isinstance(value, str) or not value
                for value in confirmatory_run_ids.values()
            )
        ):
            raise ValueError(
                "The production confirmatory seed/run identity is incomplete."
            )
        for field in (
            "protocol_sha256",
            "freeze_sha256",
            "final_test_access_ledger_sha256",
        ):
            _require_sha256(
                confirmatory.get(field),
                f"embedded production confirmatory {field}",
            )
        confirmatory_payload = validate_transformed_source(
            confirmatory,
            path=V13_RELEASE_CONFIRMATORY_MANIFEST_PATH,
            label="embedded production confirmatory manifest",
        )
        confirmatory_manifest = _require_mapping(
            json.loads(confirmatory_payload.decode("utf-8")),
            "embedded production confirmatory manifest",
        )
        if (
            confirmatory_manifest.get("schema_version")
            != "confirmatory-evidence-export-v2"
            or confirmatory_manifest.get("validation_status") != "PASS"
            or confirmatory_manifest.get("scenario_id")
            != "confirmatory_seed_202611"
            or confirmatory_manifest.get("code_commit") != execution_commit
            or confirmatory_manifest.get("run_ids")
            != dict(confirmatory_run_ids)
            or any(
                confirmatory_manifest.get(field) != confirmatory.get(field)
                for field in (
                    "protocol_sha256",
                    "freeze_sha256",
                    "final_test_access_ledger_sha256",
                )
            )
        ):
            raise ValueError(
                "The production confirmatory manifest does not reconcile with "
                "the release inventory."
            )
        protocol_payload = _git_path_bytes(
            repository_root,
            protocol_commit,
            CONFIRMATORY_PROTOCOL_PATH,
            required=True,
        )
        execution_protocol_payload = _git_path_bytes(
            repository_root,
            execution_commit,
            CONFIRMATORY_PROTOCOL_PATH,
            required=True,
        )
        public_protocol_payload = _git_path_bytes(
            repository_root,
            public_commit,
            CONFIRMATORY_PROTOCOL_PATH,
            required=True,
        )
        if (
            _sha256_bytes(protocol_payload or b"")
            != confirmatory["protocol_sha256"]
            or protocol_payload != execution_protocol_payload
            or protocol_payload != public_protocol_payload
        ):
            raise ValueError(
                "The confirmatory protocol blob is not preserved exactly from "
                "protocol commit through execution and public commits."
            )

        historical = _require_mapping(
            inventory.get("historical"),
            "embedded production historical identity",
        )
        _require_exact_keys(
            historical,
            {
                "path",
                "private_source_sha256",
                "aggregate_run_id",
                "primary_diagnostic_run_ids",
                "scenario_ids",
            },
            "embedded production historical identity",
        )
        diagnostic_run_ids = _require_mapping(
            historical.get("primary_diagnostic_run_ids"),
            "embedded production primary diagnostic run IDs",
        )
        _require_exact_keys(
            diagnostic_run_ids,
            {
                "generation_run_id",
                "model_experiment_id",
                "combined_run_id",
            },
            "embedded production primary diagnostic run IDs",
        )
        scenario_ids = _require_list(
            historical.get("scenario_ids"),
            "embedded production historical scenario IDs",
        )
        if (
            not isinstance(historical.get("aggregate_run_id"), str)
            or not historical["aggregate_run_id"]
            or any(
                not isinstance(value, str) or not value
                for value in diagnostic_run_ids.values()
            )
            or scenario_ids != list(V13_HISTORICAL_SCENARIO_IDS)
        ):
            raise ValueError(
                "The production historical aggregate/run inventory is invalid."
            )
        historical_payload = validate_transformed_source(
            historical,
            path=V13_RELEASE_HISTORICAL_MANIFEST_PATH,
            label="embedded production historical manifest",
        )
        historical_manifest = _require_mapping(
            json.loads(historical_payload.decode("utf-8")),
            "embedded production historical manifest",
        )
        if (
            historical_manifest.get("schema_version")
            != V13_HISTORICAL_AGGREGATE_SCHEMA
            or historical_manifest.get("status") != "COMPLETE"
            or historical_manifest.get("pr_auc_definition")
            != V13_PR_AUC_DEFINITION
            or historical_manifest.get("summary_count_field")
            != "n_scenarios"
            or historical_manifest.get("comparison_metric_units")
            != V13_HISTORICAL_COMPARISON_METRIC_UNITS
            or historical_manifest.get("aggregate_run_id")
            != historical.get("aggregate_run_id")
            or historical_manifest.get("primary_diagnostic_run_ids")
            != dict(diagnostic_run_ids)
            or historical_manifest.get("scenario_ids") != scenario_ids
        ):
            raise ValueError(
                "The production historical manifest does not reconcile with "
                "the release inventory."
            )
        dual_historical = _require_mapping(
            dual.get("historical_corrected"),
            "embedded dual-provenance historical identity",
        )
        _require_exact_keys(
            dual_historical,
            {
                "evidence_role",
                "code_commit",
                "git_tree",
                "execution_fingerprint_sha256",
                "scenario_ids",
            },
            "embedded dual-provenance historical identity",
        )
        dual_confirmatory = _require_mapping(
            dual.get("confirmatory"),
            "embedded dual-provenance confirmatory identity",
        )
        _require_exact_keys(
            dual_confirmatory,
            {
                "evidence_role",
                "pooling_policy",
                "code_commit",
                "git_tree",
                "execution_fingerprint_sha256",
                "scenario_id",
                "protocol_sha256",
                "freeze_sha256",
                "access_ledger_sha256",
                "evidence_manifest_sha256",
            },
            "embedded dual-provenance confirmatory identity",
        )
        historical_execution_identity = _require_mapping(
            json.loads(
                archive.read(
                    "historical_corrected/provenance/execution_identity.json"
                ).decode("utf-8")
            ),
            "embedded historical execution identity",
        )
        confirmatory_execution_identity = _require_mapping(
            json.loads(
                archive.read(
                    "confirmatory/provenance/execution_identity.json"
                ).decode("utf-8")
            ),
            "embedded confirmatory execution identity",
        )
        for label, identity in (
            ("historical", historical_execution_identity),
            ("confirmatory", confirmatory_execution_identity),
        ):
            fingerprint = identity.get("fingerprint_sha256")
            canonical = {
                key: value
                for key, value in identity.items()
                if key != "fingerprint_sha256"
            }
            if (
                identity.get("schema_version")
                != "revision-execution-identity-v2"
                or identity.get("git_commit") != execution_commit
                or identity.get("git_tree") != execution_git_tree
                or fingerprint != _records_sha256(canonical)
            ):
                raise ValueError(
                    f"The embedded {label} execution identity is invalid."
                )
        if (
            historical_execution_identity != confirmatory_execution_identity
            or dual_historical.get("evidence_role")
            != "corrected_diagnostic_supporting_with_prior_campaign_access"
            or dual_historical.get("code_commit") != execution_commit
            or dual_historical.get("git_tree") != execution_git_tree
            or dual_historical.get("execution_fingerprint_sha256")
            != historical_execution_identity.get("fingerprint_sha256")
            or dual_historical.get("scenario_ids")
            != list(V13_HISTORICAL_SCENARIO_IDS)
            or dual_confirmatory.get("evidence_role")
            != "independent_precommitted_confirmatory"
            or dual_confirmatory.get("pooling_policy")
            != "excluded_from_primary_multiseed_aggregate"
            or dual_confirmatory.get("code_commit") != execution_commit
            or dual_confirmatory.get("git_tree") != execution_git_tree
            or dual_confirmatory.get("execution_fingerprint_sha256")
            != confirmatory_execution_identity.get("fingerprint_sha256")
            or dual_confirmatory.get("scenario_id")
            != "confirmatory_seed_202611"
            or dual_confirmatory.get("protocol_sha256")
            != confirmatory["protocol_sha256"]
            or dual_confirmatory.get("freeze_sha256")
            != confirmatory["freeze_sha256"]
            or dual_confirmatory.get("access_ledger_sha256")
            != confirmatory["final_test_access_ledger_sha256"]
            or dual_confirmatory.get("evidence_manifest_sha256")
            != confirmatory["private_source_sha256"]
        ):
            raise ValueError(
                "The historical and confirmatory dual-provenance records do "
                "not reconcile to the preserved execution identity."
            )

        supersession = _require_mapping(
            inventory.get("v12_supersession"),
            "embedded production v12 supersession identity",
        )
        _require_exact_keys(
            supersession,
            {
                "status",
                "previous_tag",
                "previous_url",
                "replacement_tag",
                "replacement_url",
                "notice_path",
                "private_source_sha256",
            },
            "embedded production v12 supersession identity",
        )
        previous_tag = _require_nonempty_string(
            supersession.get("previous_tag"),
            "embedded production previous v12 tag",
        )
        previous_url = _require_nonempty_string(
            supersession.get("previous_url"),
            "embedded production previous v12 URL",
        )
        previous_match = _GITHUB_RELEASE_URL_RE.fullmatch(previous_url)
        notice_payload = validate_transformed_source(
            {
                "path": supersession.get("notice_path"),
                "private_source_sha256": supersession.get(
                    "private_source_sha256"
                ),
            },
            path=V12_SUPERSESSION_NOTICE_PATH,
            label="embedded production v12 supersession notice",
        )
        notice_text = notice_payload.decode("utf-8")
        current_match = _GITHUB_RELEASE_URL_RE.fullmatch(url)
        if (
            supersession.get("status") != "SUPERSEDED_BY_V13"
            or "v12" not in previous_tag.casefold()
            or previous_match is None
            or current_match is None
            or previous_match.group("tag") != previous_tag
            or previous_match.group("owner") != current_match.group("owner")
            or previous_match.group("repository")
            != current_match.group("repository")
            or supersession.get("replacement_tag") != tag
            or supersession.get("replacement_url") != url
            or previous_tag not in notice_text
            or previous_url not in notice_text
            or tag not in notice_text
            or url not in notice_text
            or "supersed" not in notice_text.casefold()
        ):
            raise ValueError(
                "The production v13 release lacks an exact source-bound v12 "
                "supersession notice."
            )
        readme = archive.read(V13_RELEASE_README_PATH).decode("utf-8")
        if (
            tag not in readme
            or str(confirmatory_run_ids["combined_run_id"]) not in readme
            or str(historical["aggregate_run_id"]) not in readme
        ):
            raise ValueError(
                "The production v13 release README omits the sealed run identity."
            )
        supplementary_authorities: dict[str, list[dict[str, str]]] = {}
        for role, paths in SUPPLEMENTARY_RELEASE_AUTHORITY_PATHS.items():
            records: list[dict[str, str]] = []
            for path in paths:
                record = _require_mapping(
                    transform_records.get(path),
                    f"production authority record for {role}",
                )
                records.append(
                    {
                        "archive_path": path,
                        "private_source_sha256": _require_sha256(
                            record.get("private_source_sha256"),
                            f"production authority private hash for {role}",
                        ),
                        "public_sha256": _require_sha256(
                            record.get("public_sha256"),
                            f"production authority public hash for {role}",
                        ),
                    }
                )
                if records[-1]["public_sha256"] != _sha256_bytes(
                    archive.read(path)
                ):
                    raise ValueError(
                        f"Production supplementary authority is stale for {role}."
                    )
            supplementary_authorities[role] = records
    return {
        "v13_inventory_sha256": _sha256_bytes(inventory_payload),
        "v13_archive_graph_sha256": _records_sha256(graph),
        "v13_archive_file_count": len(names),
        "code_commit": public_commit,
        "public_commit": public_commit,
        "public_git_tree": public_git_tree,
        "protocol_commit": protocol_commit,
        "execution_commit": execution_commit,
        "execution_git_tree": execution_git_tree,
        "post_execution_change_audit": post_execution_change_audit,
        "post_execution_change_audit_sha256": (
            post_execution_change_audit["audit_payload_sha256"]
        ),
        "derived_tool_sha256": dict(derived_tool_sha256),
        "public_source_tree": public_source_tree,
        "dual_provenance_manifest_sha256": _sha256_bytes(dual_payload),
        "confirmatory_manifest_sha256": _sha256_bytes(
            confirmatory_payload
        ),
        "confirmatory_manifest_private_source_sha256": confirmatory[
            "private_source_sha256"
        ],
        "historical_aggregate_manifest_sha256": _sha256_bytes(
            historical_payload
        ),
        "historical_aggregate_manifest_private_source_sha256": historical[
            "private_source_sha256"
        ],
        "confirmatory_run_ids": dict(confirmatory_run_ids),
        "historical_aggregate_run_id": str(
            historical["aggregate_run_id"]
        ),
        "primary_diagnostic_run_ids": dict(diagnostic_run_ids),
        "confirmatory_protocol_sha256": confirmatory["protocol_sha256"],
        "confirmatory_freeze_sha256": confirmatory["freeze_sha256"],
        "confirmatory_final_test_access_ledger_sha256": confirmatory[
            "final_test_access_ledger_sha256"
        ],
        "v12_superseded_tag": previous_tag,
        "v12_superseded_url": previous_url,
        "v12_supersession_notice_sha256": _sha256_bytes(notice_payload),
        "v12_supersession_notice_private_source_sha256": supersession[
            "private_source_sha256"
        ],
        "supplementary_authorities": supplementary_authorities,
        "supplementary_authority_sha256": _records_sha256(
            supplementary_authorities
        ),
    }


def _validate_release(
    release: Mapping[str, Any],
    *,
    repository: Mapping[str, Any],
) -> dict[str, Any]:
    _require_exact_keys(
        release,
        {
            "tag",
            "url",
            "zip_path",
            "receipt_path",
            "zip_sha256",
            "receipt_sha256",
            "published",
            "verified",
        },
        "release",
    )
    tag = _require_nonempty_string(release["tag"], "release.tag")
    if "v13" not in tag or "202611" not in tag:
        raise ValueError("release.tag must identify v13 and seed 202611.")
    url = _require_nonempty_string(release["url"], "release.url")
    url_match = _GITHUB_RELEASE_URL_RE.fullmatch(url)
    if url_match is None or url_match.group("tag") != tag:
        raise ValueError(
            "release.url must be the canonical public github.com release URL "
            "for the exact tag."
        )
    owner = url_match.group("owner")
    repository_name = url_match.group("repository")
    if (
        owner.casefold() != str(repository["github_owner"]).casefold()
        or repository_name.casefold()
        != str(repository["github_repository"]).casefold()
    ):
        raise ValueError(
            "The public release URL does not belong to the configured GitHub "
            "repository remote."
        )
    zip_path = _validate_source_file(release["zip_path"], "release.zip_path")
    receipt_path = _validate_source_file(
        release["receipt_path"], "release.receipt_path"
    )
    zip_digest = _require_sha256(release["zip_sha256"], "release.zip_sha256")
    receipt_digest = _require_sha256(
        release["receipt_sha256"], "release.receipt_sha256"
    )
    if _sha256(zip_path) != zip_digest:
        raise ValueError("The release ZIP does not match release.zip_sha256.")
    if _sha256(receipt_path) != receipt_digest:
        raise ValueError(
            "The release receipt does not match release.receipt_sha256."
        )
    archive_validation = validate_release_archive(zip_path)
    receipt_validation = validate_release_receipt(
        zip_path,
        receipt_path,
        require_double_build=True,
    )
    if (
        archive_validation.get("status") != "PASS"
        or archive_validation.get("release_id") != tag
        or receipt_validation.get("release_id") != tag
    ):
        raise ValueError(
            "The release archive/receipt identity does not match release.tag."
        )
    v13_inventory = _validate_v13_release_inventory(
        zip_path,
        tag=tag,
        url=url,
        repository=repository,
    )
    if not isinstance(release["published"], bool) or not isinstance(
        release["verified"], bool
    ):
        raise ValueError("release published/verified flags must be booleans.")
    api_url = (
        f"https://api.github.com/repos/{quote(owner)}/{quote(repository_name)}/"
        f"releases/tags/{quote(tag, safe='')}"
    )
    if release["published"] is not True or release["verified"] is not True:
        return {
            "tag": tag,
            "url": url,
            "zip_sha256": zip_digest,
            "receipt_sha256": receipt_digest,
            "published": release["published"],
            "verified": release["verified"],
            "archive_validation_status": archive_validation["status"],
            "receipt_validation_status": "PASS",
            "github_api_url": api_url,
            "github_release_verification_status": "FAIL",
        }
    remote = _github_json(api_url)
    assets = remote.get("assets")
    if (
        remote.get("tag_name") != tag
        or remote.get("html_url") != url
        or remote.get("target_commitish") != repository["public_commit"]
        or remote.get("draft") is not False
        or not remote.get("published_at")
        or not isinstance(assets, list)
    ):
        raise ValueError(
            "The authoritative GitHub release identity/publication state is invalid."
        )
    previous_tag = str(v13_inventory["v12_superseded_tag"])
    previous_api_url = (
        f"https://api.github.com/repos/{quote(owner)}/{quote(repository_name)}/"
        f"releases/tags/{quote(previous_tag, safe='')}"
    )
    previous_remote = _github_json(previous_api_url)
    previous_body = previous_remote.get("body")
    if (
        previous_remote.get("tag_name") != previous_tag
        or previous_remote.get("html_url")
        != v13_inventory["v12_superseded_url"]
        or previous_remote.get("draft") is not False
        or not previous_remote.get("published_at")
        or not isinstance(previous_body, str)
        or tag not in previous_body
        or url not in previous_body
        or "supersed" not in previous_body.casefold()
    ):
        raise ValueError(
            "The authoritative previous v12 GitHub release notes do not mark "
            "that release superseded by the exact v13 tag and URL."
        )
    tag_lines = _git(
        Path(repository["root"]),
        "ls-remote",
        "--tags",
        str(repository["remote"]),
        f"refs/tags/{tag}",
        f"refs/tags/{tag}^{{}}",
    ).splitlines()
    tag_refs: dict[str, str] = {}
    for line in tag_lines:
        try:
            commit, ref = line.split("\t", maxsplit=1)
        except ValueError as exc:
            raise ValueError("The remote v13 tag response is malformed.") from exc
        if ref in tag_refs:
            raise ValueError("The remote v13 tag response repeats a ref.")
        tag_refs[ref] = commit
    direct_ref = f"refs/tags/{tag}"
    peeled_ref = f"{direct_ref}^{{}}"
    if direct_ref not in tag_refs or set(tag_refs) - {direct_ref, peeled_ref}:
        raise ValueError("The exact public v13 remote tag ref is absent.")
    tag_target_commit = tag_refs.get(peeled_ref, tag_refs[direct_ref])
    if tag_target_commit != repository["public_commit"]:
        raise ValueError(
            "The public v13 tag target does not equal repository.public_commit."
        )
    remote_assets: dict[str, Mapping[str, Any]] = {}
    for index, raw_asset in enumerate(assets):
        asset = _require_mapping(raw_asset, f"GitHub release asset {index}")
        name = _require_nonempty_string(
            asset.get("name"), f"GitHub release asset {index}.name"
        )
        if name in remote_assets:
            raise ValueError(f"GitHub release repeats asset {name!r}.")
        remote_assets[name] = asset
    expected_assets = {
        zip_path.name: (zip_path, zip_digest),
        receipt_path.name: (receipt_path, receipt_digest),
    }
    if set(remote_assets) != set(expected_assets):
        raise ValueError(
            "The public GitHub release asset inventory is not exact; "
            f"missing={sorted(set(expected_assets) - set(remote_assets))}, "
            f"unexpected={sorted(set(remote_assets) - set(expected_assets))}."
        )
    verified_asset_records: dict[str, dict[str, Any]] = {}
    for name, (local_path, expected_digest) in expected_assets.items():
        if name not in remote_assets:
            raise ValueError(
                f"The public GitHub release omits required asset {name!r}."
            )
        asset = remote_assets[name]
        download_url = _require_nonempty_string(
            asset.get("browser_download_url"),
            f"GitHub release asset {name}.browser_download_url",
        )
        expected_prefix = (
            f"https://github.com/{owner}/{repository_name}/releases/download/{tag}/"
        )
        if (
            not download_url.startswith(expected_prefix)
            or asset.get("state") != "uploaded"
            or asset.get("size") != local_path.stat().st_size
        ):
            raise ValueError(
                f"Public GitHub release metadata is invalid for asset {name!r}."
            )
        remote_payload = _github_bytes(download_url)
        if (
            len(remote_payload) != local_path.stat().st_size
            or _sha256_bytes(remote_payload) != expected_digest
            or remote_payload != local_path.read_bytes()
        ):
            raise ValueError(
                f"Public GitHub asset bytes differ for {name!r}."
            )
        verified_asset_records[name] = {
            "name": name,
            "browser_download_url": download_url,
            "state": asset["state"],
            "size": asset["size"],
        }
    # GitHub's raw response includes mutable download counters and editorial
    # metadata.  Bind only the stable facts proved above so a verification
    # download cannot invalidate the evidence chain it is verifying.
    stable_remote = {
        "schema_version": "v13-github-release-stable-projection-v1",
        "tag_name": remote["tag_name"],
        "html_url": remote["html_url"],
        "target_commitish": remote["target_commitish"],
        "draft": remote["draft"],
        "published_at": remote["published_at"],
        "assets": [
            verified_asset_records[name]
            for name in sorted(verified_asset_records)
        ],
    }
    stable_previous_remote = {
        "schema_version": "v13-github-superseded-release-stable-projection-v1",
        "tag_name": previous_remote["tag_name"],
        "html_url": previous_remote["html_url"],
        "draft": previous_remote["draft"],
        "published_at": previous_remote["published_at"],
        "supersession_status": "PASS",
        "replacement_tag": tag,
        "replacement_url": url,
    }
    return {
        "tag": tag,
        "url": url,
        "zip_sha256": zip_digest,
        "receipt_sha256": receipt_digest,
        "published": release["published"],
        "verified": release["verified"],
        "archive_validation_status": archive_validation["status"],
        "receipt_validation_status": "PASS",
        "github_api_url": api_url,
        "github_release_verification_status": "PASS",
        "github_release_response_sha256": _records_sha256(
            {
                "v13_release": stable_remote,
                "v12_superseded_release": stable_previous_remote,
            }
        ),
        "github_v12_release_api_url": previous_api_url,
        "github_v12_release_response_sha256": _records_sha256(
            stable_previous_remote
        ),
        "github_tag_ref": direct_ref,
        "github_tag_target_commit": tag_target_commit,
        "git_tree": repository["public_git_tree"],
        "release_git_tree": repository["public_git_tree"],
        **v13_inventory,
    }


def _recursive_hex_values(value: object, *, length: int) -> set[str]:
    pattern = re.compile(rf"[0-9a-f]{{{length}}}")
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            found.update(_recursive_hex_values(key, length=length))
            found.update(_recursive_hex_values(child, length=length))
    elif isinstance(value, (list, tuple)):
        for child in value:
            found.update(_recursive_hex_values(child, length=length))
    elif isinstance(value, str):
        found.update(
            match.group(0) for match in pattern.finditer(value.lower())
        )
    return found


def _project_relative_identity(
    raw_path: object,
    *,
    repository_root: Path,
    label: str,
) -> str:
    text = _require_nonempty_string(raw_path, label)
    candidate = Path(text).expanduser()
    path = (
        candidate.resolve()
        if candidate.is_absolute()
        else (repository_root / candidate).resolve()
    )
    if not _path_is_within(path, repository_root) or not path.exists():
        raise ValueError(f"{label} is outside the verified repository.")
    return path.relative_to(repository_root).as_posix()


def _derive_provenance_allowlists(
    *,
    repository_root: Path,
    repository_identity: Mapping[str, Any],
    repository_snapshot: Mapping[str, Any],
    asset_manifest: Mapping[str, Any],
    asset_manifest_path: Path,
    source_test_evidence: Mapping[str, Any],
    test_evidence_path: Path,
    release_spec_payload: Mapping[str, Any],
    release_spec_path: Path,
    asset_reconciliation: Mapping[str, Any],
    test_result: Mapping[str, Any],
    release_result: Mapping[str, Any],
) -> dict[str, list[str]]:
    """Derive the only reportable provenance identities from verified sources."""

    commit_values = {
        _require_commit(
            repository_snapshot.get("head_commit"),
            "verified repository snapshot commit",
        ),
        _require_commit(
            repository_snapshot.get("head_tree"),
            "verified repository snapshot tree",
        ),
    }
    for key in (
        "code_commit",
        "public_commit",
        "protocol_commit",
        "execution_commit",
        "public_git_tree",
        "execution_git_tree",
    ):
        commit_values.add(
            _require_commit(
                repository_identity.get(key),
                f"verified repository {key}",
            )
        )
    for key in ("release_git_tree", "git_tree"):
        value = release_result.get(key)
        if isinstance(value, str) and _COMMIT_RE.fullmatch(value):
            commit_values.add(value)

    release_url = _require_nonempty_string(
        release_result.get("url"), "verified current release URL"
    )
    superseded_url = _require_nonempty_string(
        release_result.get("v12_superseded_url"),
        "verified superseded release URL",
    )
    if (
        _GITHUB_RELEASE_URL_RE.fullmatch(release_url) is None
        or _GITHUB_RELEASE_URL_RE.fullmatch(superseded_url) is None
        or release_url == superseded_url
    ):
        raise ValueError("Verified release URLs are not canonical and distinct.")

    trusted_hash_sources = {
        "asset_manifest": asset_manifest,
        "test_evidence": source_test_evidence,
        "asset_reconciliation": asset_reconciliation,
        "validated_test_result": test_result,
        "published_release": release_result,
        "repository_snapshot": repository_snapshot,
    }
    hashes = _recursive_hex_values(trusted_hash_sources, length=64)
    for path in (
        asset_manifest_path,
        test_evidence_path,
        release_spec_path,
    ):
        hashes.add(_sha256(path))
    if not hashes:
        raise ValueError("Verified sources yielded no SHA-256 identities.")

    prefixes: set[str] = set()
    source_roots = _require_mapping(
        asset_manifest.get("source_roots"),
        "verified asset-manifest source roots",
    )
    if not source_roots:
        raise ValueError("Verified asset manifest has no source roots.")
    for root_key, raw_record in source_roots.items():
        record = _require_mapping(
            raw_record, f"verified asset source root {root_key}"
        )
        relative = _project_relative_identity(
            record.get("project_relative"),
            repository_root=repository_root,
            label=f"verified asset source root {root_key}",
        )
        if _ARTIFACT_PATH_PATTERN.search(relative):
            prefixes.add(relative.rstrip("/"))
    raw_release = _require_mapping(
        release_spec_payload.get("release"),
        "verified release specification release",
    )
    for key in ("zip_path", "receipt_path"):
        relative = _project_relative_identity(
            raw_release.get(key),
            repository_root=repository_root,
            label=f"verified release {key}",
        )
        if _ARTIFACT_PATH_PATTERN.search(relative):
            prefixes.add(relative)
    for path in (
        asset_manifest_path,
        test_evidence_path,
        release_spec_path,
    ):
        relative = path.relative_to(repository_root).as_posix()
        if _ARTIFACT_PATH_PATTERN.search(relative):
            prefixes.add(relative)
    if not prefixes:
        raise ValueError("Verified sources yielded no artifact-path prefixes.")
    return {
        "allowed_commit_ids": sorted(commit_values),
        "allowed_sha256": sorted(hashes),
        "allowed_urls": sorted({release_url, superseded_url}),
        "allowed_artifact_path_prefixes": sorted(prefixes),
    }


def _validate_provenance_policy_identity(
    policy_path: Path,
    *,
    derived: Mapping[str, list[str]],
) -> dict[str, Any]:
    policy = _require_mapping(
        json.loads(policy_path.read_text(encoding="utf-8")),
        "canonical provenance policy",
    )
    _require_exact_keys(
        policy, _PROVENANCE_POLICY_KEYS, "canonical provenance policy"
    )
    if (
        policy.get("schema_version") != "v13-submission-qa-policy-v1"
        or policy.get("current_confirmatory_seed") != CONFIRMATORY_SEED
    ):
        raise ValueError("Canonical provenance policy identity is invalid.")
    for key, expected in derived.items():
        if policy.get(key) != expected:
            raise ValueError(
                f"{key} must exactly equal identities derived from verified "
                "repository/release/source evidence."
            )
    required_commands = policy.get("required_test_command_names")
    if (
        not isinstance(required_commands, list)
        or len(required_commands) != len(_CANONICAL_QA_COMMANDS)
        or set(required_commands) != set(_CANONICAL_QA_COMMANDS)
    ):
        raise ValueError(
            "Canonical provenance policy has the wrong fixed command profile."
        )
    for key in (
        "forbidden_literals",
        "superseded_seed_context_patterns",
        "scan_files",
        "test_reporting_files",
    ):
        value = policy.get(key)
        if (
            not isinstance(value, list)
            or any(not isinstance(item, str) or not item for item in value)
            or len(value) != len(set(value))
        ):
            raise ValueError(f"Canonical provenance policy {key} is invalid.")
    if not isinstance(policy.get("required_occurrences"), dict):
        raise ValueError(
            "Canonical provenance policy required_occurrences is invalid."
        )
    return {
        "schema_version": "v13-derived-provenance-allowlists-v1",
        **dict(derived),
        "identity_sha256": _records_sha256(derived),
    }


def _validate_canonical_qa(
    raw: Mapping[str, Any],
    *,
    repository_root: Path,
    repository_identity: Mapping[str, Any],
    manuscript_dir: Path,
    response_dir: Path,
    pdfs: Mapping[str, Path],
    release: Mapping[str, Any],
) -> dict[str, Any]:
    _require_exact_keys(raw, {"report_path", "report_sha256"}, "qa")
    report_path = _validate_source_file(raw["report_path"], "qa.report_path")
    if (
        report_path.name != "v13_submission_prepackage_qa.json"
        or not _path_is_within(report_path, repository_root)
    ):
        raise ValueError(
            "qa.report_path must be the canonical PREPACKAGE report inside "
            "the repository work area."
        )
    expected_sha256 = _require_sha256(
        raw["report_sha256"], "qa.report_sha256"
    )
    if _sha256(report_path) != expected_sha256:
        raise ValueError("The canonical QA report digest is stale.")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("The canonical QA report is invalid JSON.") from exc
    report = _require_mapping(report, "canonical QA report")
    if (
        report.get("schema_version") != _CANONICAL_QA_SCHEMA
        or report.get("stage") != "PREPACKAGE"
        or report.get("decision") != "PREPACKAGE_PASS"
        or report.get("collection_complete") is not True
        or report.get("status") != "PASS"
        or Path(str(report.get("project_root", ""))).resolve()
        != repository_root
    ):
        raise ValueError("The canonical QA report identity/status is invalid.")
    gates = _require_mapping(report.get("gates"), "canonical QA gates")
    if set(gates) != set(_CANONICAL_QA_GATES) or any(
        gates[name] is not True for name in _CANONICAL_QA_GATES
    ):
        raise ValueError("The canonical QA report does not pass every fixed gate.")
    definition_of_done = validate_definition_of_done_records(
        report.get("definition_of_done")
    )
    if (
        report.get("definition_of_done_schema")
        != DEFINITION_OF_DONE_SCHEMA
        or report.get("definition_of_done_sha256")
        != _records_sha256(definition_of_done)
        or report.get("semantic_prepackage_ready") is not True
    ):
        raise ValueError(
            "The canonical QA report semantic Definition-of-Done envelope "
            "is stale."
        )
    if any(
        record["status"]
        != (
            "DEFERRED"
            if int(item_id) in {42, 43, 44, 45, 51}
            else "PASS"
        )
        for item_id, record in definition_of_done.items()
    ):
        raise ValueError(
            "The canonical QA report does not pass every prepackage semantic "
            "Definition-of-Done item or defer exactly package-final items "
            "42 through 45 and 51."
        )
    inputs = _require_mapping(report.get("inputs"), "canonical QA inputs")
    _require_exact_keys(
        inputs,
        {
            "manuscript_dir",
            "response_dir",
            "asset_root",
            "asset_manifest",
            "test_evidence",
            "provenance_policy",
            "release_spec",
        },
        "canonical QA inputs",
    )
    expected_manuscript = manuscript_dir.relative_to(
        repository_root
    ).as_posix()
    expected_response = response_dir.relative_to(repository_root).as_posix()
    if (
        inputs.get("manuscript_dir") != expected_manuscript
        or inputs.get("response_dir") != expected_response
    ):
        raise ValueError(
            "The canonical QA report is not bound to the final source directories."
        )
    asset_root_relative = _validate_archive_path(
        inputs.get("asset_root"),
        "canonical QA asset root",
    )
    asset_root = (repository_root / asset_root_relative).resolve()
    asset_manifest_input = _require_mapping(
        inputs.get("asset_manifest"),
        "canonical QA asset-manifest input",
    )
    _require_exact_keys(
        asset_manifest_input,
        {"project_relative", "sha256"},
        "canonical QA asset-manifest input",
    )
    asset_manifest_relative = _validate_archive_path(
        asset_manifest_input.get("project_relative"),
        "canonical QA asset-manifest path",
    )
    asset_manifest_path = (
        repository_root / asset_manifest_relative
    ).resolve()
    asset_manifest_sha256 = _require_sha256(
        asset_manifest_input.get("sha256"),
        "canonical QA asset-manifest SHA-256",
    )
    if (
        not _path_is_within(asset_root, repository_root)
        or not asset_root.is_dir()
        or not _path_is_within(asset_manifest_path, asset_root)
        or not asset_manifest_path.is_file()
        or _sha256(asset_manifest_path) != asset_manifest_sha256
    ):
        raise ValueError("Canonical QA asset-manifest input is stale.")
    asset_manifest = _require_mapping(
        json.loads(asset_manifest_path.read_text(encoding="utf-8")),
        "canonical v13 asset manifest",
    )
    manifest_generated_files = _require_mapping(
        asset_manifest.get("generated_files"),
        "canonical v13 asset-manifest generated files",
    )
    if (
        asset_manifest.get("schema_version") != "v13-manuscript-assets-v1"
        or asset_manifest.get("validation_status") != "PASS"
        or set(manifest_generated_files) != set(CANONICAL_ASSET_PATHS)
    ):
        raise ValueError(
            "Canonical v13 asset manifest is not the exact 48-file graph."
        )
    normalized_generated_files: dict[str, dict[str, object]] = {}
    for relative in sorted(CANONICAL_ASSET_PATHS):
        descriptor = _require_mapping(
            manifest_generated_files[relative],
            f"canonical asset descriptor {relative}",
        )
        _require_exact_keys(
            descriptor,
            {"sha256", "size_bytes"},
            f"canonical asset descriptor {relative}",
        )
        path = (asset_root / relative).resolve()
        digest = _require_sha256(
            descriptor.get("sha256"),
            f"canonical asset descriptor {relative} SHA-256",
        )
        if (
            not _path_is_within(path, asset_root)
            or not path.is_file()
            or _sha256(path) != digest
            or path.stat().st_size != descriptor.get("size_bytes")
        ):
            raise ValueError(
                f"Canonical QA asset graph is stale for {relative}."
            )
        normalized_generated_files[relative] = {
            "sha256": digest,
            "size_bytes": path.stat().st_size,
        }
    bound_inputs: dict[str, dict[str, object]] = {}
    for input_name in ("provenance_policy", "release_spec"):
        descriptor = _require_mapping(
            inputs.get(input_name),
            f"canonical QA {input_name} input",
        )
        _require_exact_keys(
            descriptor,
            {"project_relative", "sha256"},
            f"canonical QA {input_name} input",
        )
        relative = _validate_archive_path(
            descriptor.get("project_relative"),
            f"canonical QA {input_name} path",
        )
        path = (repository_root / relative).resolve()
        digest = _require_sha256(
            descriptor.get("sha256"),
            f"canonical QA {input_name} SHA-256",
        )
        if (
            not _path_is_within(path, repository_root)
            or not path.is_file()
            or _sha256(path) != digest
        ):
            raise ValueError(f"Canonical QA {input_name} input is stale.")
        bound_inputs[input_name] = {
            "path": path,
            "project_relative": relative,
            "sha256": digest,
            "size_bytes": path.stat().st_size,
        }
    release_spec_payload = _require_mapping(
        json.loads(
            Path(bound_inputs["release_spec"]["path"]).read_text(
                encoding="utf-8"
            )
        ),
        "canonical QA published-release specification",
    )
    if (
        set(release_spec_payload)
        != {"schema_version", "repository", "release"}
        or release_spec_payload.get("schema_version")
        != "v13-published-release-spec-v1"
    ):
        raise ValueError(
            "Canonical QA published-release specification is invalid."
        )
    test_evidence_input = _require_mapping(
        inputs.get("test_evidence"), "canonical QA test-evidence input"
    )
    test_evidence_relative = _validate_archive_path(
        test_evidence_input.get("project_relative"),
        "canonical QA test-evidence input path",
    )
    test_evidence_path = (
        repository_root / test_evidence_relative
    ).resolve()
    test_evidence_sha256 = _require_sha256(
        test_evidence_input.get("sha256"),
        "canonical QA test-evidence input SHA-256",
    )
    if (
        not _path_is_within(test_evidence_path, repository_root)
        or not test_evidence_path.is_file()
        or _sha256(test_evidence_path) != test_evidence_sha256
    ):
        raise ValueError("Canonical QA test-evidence input is stale.")
    source_test_evidence = _require_mapping(
        json.loads(test_evidence_path.read_text(encoding="utf-8")),
        "canonical source test evidence",
    )
    source_commands = _require_list(
        source_test_evidence.get("commands"),
        "canonical source test-evidence commands",
    )
    if (
        source_test_evidence.get("schema_version")
        != "v13-submission-test-evidence-v1"
        or source_test_evidence.get("profile")
        != "required_v13_submission_checks"
        or source_test_evidence.get("status") != "PASS"
        or source_test_evidence.get("collection_complete") is not True
        or source_test_evidence.get("all_commands_succeeded") is not True
        or source_test_evidence.get("exact_required_profile") is not True
        or source_test_evidence.get("source_inputs_unchanged") is not True
        or source_test_evidence.get("repository_state_unchanged") is not True
        or source_test_evidence.get("command_count") != len(source_commands)
        or {
            record.get("name")
            for record in source_commands
            if isinstance(record, dict)
        }
        != set(_CANONICAL_QA_COMMANDS)
        or source_test_evidence.get("repository_snapshot_sha256")
        != _records_sha256(source_test_evidence.get("repository_snapshot"))
        or source_test_evidence.get("command_chain_sha256")
        != _records_sha256(source_commands)
    ):
        raise ValueError(
            "Canonical source test evidence has invalid repository/command "
            "chain hashes."
        )
    source_commands_by_name: dict[str, Mapping[str, Any]] = {}
    required_source_command_keys = {
        "sequence",
        "name",
        "argv",
        "exit_code",
        "execution_error",
        "semantic_status",
        "status",
        "pytest_outcome",
        "pytest_skip_inventory",
        "warning_inventory",
        "log_project_relative",
        "log_sha256",
        "log_size_bytes",
        "produced_outputs",
        "started_at_unix_ns",
        "completed_at_unix_ns",
    }
    for sequence, raw_source_command in enumerate(
        source_commands,
        start=1,
    ):
        source_command = _require_mapping(
            raw_source_command,
            f"sealed source command {sequence}",
        )
        _require_exact_keys(
            source_command,
            required_source_command_keys,
            f"sealed source command {sequence}",
        )
        name = _require_nonempty_string(
            source_command.get("name"),
            f"sealed source command {sequence} name",
        )
        if (
            name in source_commands_by_name
            or source_command.get("sequence") != sequence
            or source_command.get("status") != "PASS"
            or source_command.get("semantic_status") != "PASS"
            or source_command.get("exit_code") != 0
            or source_command.get("execution_error") is not None
            or not isinstance(source_command.get("argv"), list)
            or not source_command["argv"]
            or any(
                not isinstance(value, str) or not value
                for value in source_command["argv"]
            )
            or not isinstance(source_command.get("started_at_unix_ns"), int)
            or not isinstance(source_command.get("completed_at_unix_ns"), int)
            or source_command["started_at_unix_ns"] <= 0
            or source_command["completed_at_unix_ns"]
            < source_command["started_at_unix_ns"]
        ):
            raise ValueError(
                f"Sealed source command semantics are invalid: {name}."
            )
        source_commands_by_name[name] = source_command
    pdf_qa = _require_mapping(report.get("pdf_qa"), "canonical PDF QA")
    visual = _require_mapping(
        pdf_qa.get("visual_inspection_attestation"),
        "canonical visual inspection attestation",
    )
    documents = _require_mapping(
        pdf_qa.get("documents"), "canonical PDF QA documents"
    )
    expected_documents = {
        "clean_manuscript": pdfs[CLEAN_PDF],
        "marked_manuscript": pdfs[MARKED_PDF],
        "reviewer_response": pdfs[RESPONSE_PDF],
    }
    if (
        pdf_qa.get("status") != "PASS"
        or pdf_qa.get("every_page_rendered") is not True
        or visual.get("provided") is not True
        or visual.get("status") != "PASS"
        or visual.get("errors") not in ([], None)
        or visual.get("missing_records") not in ([], None)
        or visual.get("unexpected_records") not in ([], None)
        or visual.get("duplicate_records") not in ([], None)
        or visual.get("expected_page_count")
        != visual.get("declared_page_count")
        or set(documents) != set(expected_documents)
    ):
        raise ValueError(
            "Canonical PDF render/visual-inspection evidence is incomplete."
        )
    for document_id, path in expected_documents.items():
        record = _require_mapping(
            documents[document_id], f"canonical PDF QA {document_id}"
        )
        page_count = len(PdfReader(path, strict=True).pages)
        if (
            record.get("status") != "PASS"
            or record.get("source_project_relative")
            != path.relative_to(repository_root).as_posix()
            or record.get("sha256") != _sha256(path)
            or record.get("size_bytes") != path.stat().st_size
            or record.get("pypdf_page_count") != page_count
            or record.get("pdfinfo_page_count") != page_count
            or len(record.get("rendered_pages", [])) != page_count
        ):
            raise ValueError(
                f"Canonical PDF QA is stale for {document_id}."
            )
    test_evidence = _require_mapping(
        report.get("test_evidence"), "canonical test evidence"
    )
    commands = _require_mapping(
        test_evidence.get("commands"), "canonical test commands"
    )
    if (
        test_evidence.get("status") != "PASS"
        or test_evidence.get("errors") not in ([], None)
        or set(commands) != set(_CANONICAL_QA_COMMANDS)
        or not _SHA256_RE.fullmatch(
            str(test_evidence.get("command_chain_sha256", ""))
        )
        or test_evidence.get("evidence_sha256") != test_evidence_sha256
        or test_evidence.get("command_chain_sha256")
        != source_test_evidence.get("command_chain_sha256")
    ):
        raise ValueError(
            "Canonical test/compile evidence does not match the fixed profile."
        )
    for name, raw_command in commands.items():
        command_envelope = _require_mapping(
            raw_command,
            f"canonical command {name}",
        )
        _require_exact_keys(
            command_envelope,
            {"source_record", "validation"},
            f"canonical command {name}",
        )
        source_record = _require_mapping(
            command_envelope.get("source_record"),
            f"canonical command {name} sealed source record",
        )
        if (
            name not in source_commands_by_name
            or dict(source_record)
            != dict(source_commands_by_name[name])
        ):
            raise ValueError(
                "Canonical QA command record differs field-for-field from "
                f"sealed source evidence: {name}."
            )
        command = _require_mapping(
            command_envelope.get("validation"),
            f"canonical command {name} validation",
        )
        expected_validation_keys = {
            "argv",
            "log_project_relative",
            "log_sha256",
            "log_size_bytes",
            "pytest_outcome",
            "pytest_skip_inventory",
            "reporting_token",
            "warning_inventory",
            "unresolved_log_patterns",
        }
        if name.startswith("compile_"):
            expected_validation_keys.update(
                {
                    "tectonic_log_project_relative",
                    "tectonic_log_sha256",
                    "tectonic_log_warning_inventory",
                }
            )
        _require_exact_keys(
            command,
            expected_validation_keys,
            f"canonical command {name} validation",
        )
        for field in (
            "argv",
            "log_project_relative",
            "log_sha256",
            "log_size_bytes",
            "pytest_outcome",
            "pytest_skip_inventory",
            "warning_inventory",
        ):
            if command.get(field) != source_record.get(field):
                raise ValueError(
                    "Canonical QA command validation differs from its sealed "
                    f"source record for {name}.{field}."
                )
        log_relative = _validate_archive_path(
            command.get("log_project_relative"),
            f"canonical command {name} log path",
        )
        log_path = (repository_root / log_relative).resolve()
        if (
            not _path_is_within(log_path, repository_root)
            or not log_path.is_file()
            or _sha256(log_path) != command.get("log_sha256")
            or log_path.stat().st_size != command.get("log_size_bytes")
            or command.get("unresolved_log_patterns") not in ([], None)
        ):
            raise ValueError(
                f"Canonical command evidence is stale for {name}."
            )
        if name.startswith("compile_"):
            tectonic_relative = _validate_archive_path(
                command.get("tectonic_log_project_relative"),
                f"canonical command {name} Tectonic log path",
            )
            tectonic_log = (repository_root / tectonic_relative).resolve()
            if (
                not _path_is_within(tectonic_log, repository_root)
                or not tectonic_log.is_file()
                or _sha256(tectonic_log)
                != command.get("tectonic_log_sha256")
            ):
                raise ValueError(
                    f"Canonical Tectonic log evidence is stale for {name}."
                )
    repository_snapshot = _require_mapping(
        test_evidence.get("repository_snapshot"),
        "canonical repository snapshot",
    )
    if dict(repository_snapshot) != _repository_snapshot(repository_root):
        raise ValueError(
            "The canonical PREPACKAGE QA repository snapshot is stale."
        )
    if dict(repository_snapshot) != source_test_evidence.get(
        "repository_snapshot"
    ):
        raise ValueError(
            "Canonical QA report and source evidence repository snapshots differ."
        )
    latex = _require_mapping(report.get("latex"), "canonical LaTeX QA")
    if not latex or any(
        not isinstance(record, dict) or record.get("status") != "PASS"
        for record in latex.values()
    ):
        raise ValueError("Canonical LaTeX citation/reference closure failed.")
    provenance = _require_mapping(
        report.get("provenance"), "canonical provenance QA"
    )
    assets = _require_mapping(
        report.get("asset_reconciliation"), "canonical asset reconciliation"
    )
    if (
        report.get("placeholder_findings") != []
        or provenance.get("status") != "PASS"
        or provenance.get("findings") not in ([], None)
        or provenance.get("missing_required_occurrences") not in ([], None)
        or assets.get("status") != "PASS"
        or assets.get("errors") not in ([], None)
        or assets.get("manifest_project_relative")
        != asset_manifest_relative
        or assets.get("manifest_sha256") != asset_manifest_sha256
        or assets.get("asset_root_project_relative") != asset_root_relative
        or assets.get("generated_files") != normalized_generated_files
    ):
        raise ValueError(
            "Canonical placeholder/provenance/asset reconciliation did not pass."
        )
    asset_source_tree = _require_mapping(
        assets.get("source_tree"),
        "canonical asset source tree",
    )
    _require_exact_keys(
        asset_source_tree,
        {"sha256", "file_count", "files"},
        "canonical asset source tree",
    )
    source_tree_files = _require_mapping(
        asset_source_tree.get("files"),
        "canonical asset source-tree files",
    )
    if (
        not source_tree_files
        or asset_source_tree.get("file_count") != len(source_tree_files)
        or asset_source_tree.get("sha256") != _records_sha256(source_tree_files)
    ):
        raise ValueError("Canonical asset source-tree identity is invalid.")
    for raw_relative, raw_descriptor in source_tree_files.items():
        relative = _validate_archive_path(
            raw_relative,
            "canonical asset source-tree path",
        )
        descriptor = _require_mapping(
            raw_descriptor,
            f"canonical asset source-tree descriptor {relative}",
        )
        _require_exact_keys(
            descriptor,
            {"sha256", "size_bytes"},
            f"canonical asset source-tree descriptor {relative}",
        )
        source_path = (repository_root / relative).resolve()
        if (
            not _path_is_within(source_path, repository_root)
            or not source_path.is_file()
            or _sha256(source_path)
            != _require_sha256(
                descriptor.get("sha256"),
                f"canonical asset source-tree SHA-256 {relative}",
            )
            or source_path.stat().st_size != descriptor.get("size_bytes")
        ):
            raise ValueError(
                f"Canonical asset source tree is stale for {relative}."
            )
    release_verification = _require_mapping(
        report.get("release_verification"),
        "canonical published-release verification",
    )
    release_fields = {
        "tag": "tag",
        "url": "url",
        "zip_sha256": "zip_sha256",
        "receipt_sha256": "receipt_sha256",
        "published": "published",
        "verified": "verified",
        "archive_validation_status": "archive_validation_status",
        "receipt_validation_status": "receipt_validation_status",
        "github_release_verification_status": (
            "github_release_verification_status"
        ),
        "github_release_response_sha256": "github_release_response_sha256",
        "github_v12_release_api_url": "github_v12_release_api_url",
        "github_v12_release_response_sha256": (
            "github_v12_release_response_sha256"
        ),
        "github_tag_ref": "github_tag_ref",
        "github_tag_target_commit": "github_tag_target_commit",
        "code_commit": "code_commit",
        "public_commit": "public_commit",
        "public_git_tree": "public_git_tree",
        "protocol_commit": "protocol_commit",
        "execution_commit": "execution_commit",
        "execution_git_tree": "execution_git_tree",
        "post_execution_change_audit_sha256": (
            "post_execution_change_audit_sha256"
        ),
        "derived_tool_sha256": "derived_tool_sha256",
        "v13_inventory_sha256": "v13_inventory_sha256",
        "confirmatory_manifest_sha256": "confirmatory_manifest_sha256",
        "historical_aggregate_manifest_sha256": (
            "historical_aggregate_manifest_sha256"
        ),
        "v12_superseded_tag": "v12_superseded_tag",
        "v12_superseded_url": "v12_superseded_url",
        "v12_supersession_notice_sha256": (
            "v12_supersession_notice_sha256"
        ),
        "historical_aggregate_run_id": "historical_aggregate_run_id",
        "confirmatory_run_ids": "confirmatory_run_ids",
        "primary_diagnostic_run_ids": "primary_diagnostic_run_ids",
    }
    if (
        release.get("published") is not True
        or release.get("verified") is not True
        or release.get("github_release_verification_status") != "PASS"
        or release.get("archive_validation_status") != "PASS"
        or release.get("receipt_validation_status") != "PASS"
        or release_verification.get("status") != "PASS"
        or release_verification.get("published") is not True
        or release_verification.get("verified") is not True
        or release_verification.get("archive_validation_status") != "PASS"
        or release_verification.get("receipt_validation_status") != "PASS"
        or release_verification.get("github_release_verification_status")
        != "PASS"
        or any(
            release_verification.get(report_key) != release[release_key]
            for report_key, release_key in release_fields.items()
        )
    ):
        raise ValueError(
            "Canonical PREPACKAGE QA is not bound to the exact published release."
        )
    derived_provenance = _derive_provenance_allowlists(
        repository_root=repository_root,
        repository_identity=repository_identity,
        repository_snapshot=repository_snapshot,
        asset_manifest=asset_manifest,
        asset_manifest_path=asset_manifest_path,
        source_test_evidence=source_test_evidence,
        test_evidence_path=test_evidence_path,
        release_spec_payload=release_spec_payload,
        release_spec_path=Path(bound_inputs["release_spec"]["path"]),
        asset_reconciliation=assets,
        test_result=test_evidence,
        release_result=release_verification,
    )
    provenance_policy_identity = _validate_provenance_policy_identity(
        Path(bound_inputs["provenance_policy"]["path"]),
        derived=derived_provenance,
    )
    return {
        "status": "PASS",
        "report_sha256": expected_sha256,
        "report_path": report_path,
        "gates": dict(gates),
        "definition_of_done": definition_of_done,
        "repository_snapshot": dict(repository_snapshot),
        "test_evidence_path": test_evidence_path,
        "test_evidence_sha256": test_evidence_sha256,
        "test_commands": dict(commands),
        "asset_root": asset_root,
        "asset_manifest_path": asset_manifest_path,
        "asset_manifest_sha256": asset_manifest_sha256,
        "asset_generated_files": normalized_generated_files,
        "asset_source_tree": {
            "sha256": asset_source_tree["sha256"],
            "file_count": asset_source_tree["file_count"],
            "files": dict(source_tree_files),
        },
        "release_spec": dict(
            bound_inputs["release_spec"]
        ),
        "provenance_policy": dict(bound_inputs["provenance_policy"]),
        "provenance_policy_identity": provenance_policy_identity,
    }


def _derive_readiness_from_canonical_evidence(
    readiness: Mapping[str, Any],
    canonical_qa: Mapping[str, Any],
) -> dict[str, Any]:
    """Derive every test/leakage/DoD status from sealed PREPACKAGE evidence."""

    test_outcomes: list[dict[str, object]] = []
    commands = _require_mapping(
        canonical_qa.get("test_commands"),
        "canonical derived test commands",
    )
    for name in sorted(_CANONICAL_QA_COMMANDS):
        envelope = _require_mapping(
            commands.get(name), f"canonical derived command {name}"
        )
        command = _require_mapping(
            envelope.get("source_record"),
            f"canonical derived sealed source command {name}",
        )
        argv = command.get("argv")
        if not isinstance(argv, list) or not argv or any(
            not isinstance(value, str) or not value for value in argv
        ):
            raise ValueError(
                f"Canonical command {name} lacks its exact argv evidence."
            )
        pytest_outcome = command.get("pytest_outcome")
        if pytest_outcome is None:
            passed = 1
            failed = 0
            skipped = 0
        else:
            outcome = _require_mapping(
                pytest_outcome,
                f"canonical command {name} pytest outcome",
            )
            passed = int(outcome.get("passed", 0))
            failed = int(outcome.get("failed", 0)) + int(
                outcome.get("errors", 0)
            )
            skipped = int(outcome.get("skipped", 0))
        warning_inventory = command.get("warning_inventory")
        warning_counts: Mapping[str, Any] = {}
        if isinstance(warning_inventory, dict):
            candidate = warning_inventory.get("category_counts", {})
            if isinstance(candidate, dict):
                warning_counts = candidate
        warnings = {
            str(category): int(count)
            for category, count in sorted(warning_counts.items())
            if isinstance(count, int) and not isinstance(count, bool)
        }
        unresolved = command.get("unresolved_log_patterns")
        unresolved_ok = unresolved in ([], None)
        status = "PASS" if failed == 0 and unresolved_ok else "FAIL"
        test_outcomes.append(
            {
                "command": " ".join(argv),
                "passed": passed,
                "failed": failed,
                "skipped": skipped,
                "warnings": warnings,
                "status": status,
            }
        )

    gates = _require_mapping(
        canonical_qa.get("gates"),
        "canonical derived PREPACKAGE gates",
    )
    leakage_gate_names = (
        "repository_bound_test_evidence",
        "provenance_stale_value_scan",
        "asset_numeric_and_figure_reconciliation",
    )
    leakage_audits = [
        {
            "gate": name,
            "status": "PASS" if gates.get(name) is True else "FAIL",
            "evidence": (
                "Derived from canonical PREPACKAGE report "
                f"{canonical_qa['report_sha256']} gate {name}."
            ),
        }
        for name in leakage_gate_names
    ]
    semantic_records = validate_definition_of_done_records(
        canonical_qa.get("definition_of_done")
    )
    definition_of_done = [
        {
            "id": item_id,
            "definition": DEFINITION_OF_DONE[item_id - 1],
            "status": semantic_records[str(item_id)]["status"],
            "evidence": semantic_records[str(item_id)]["details"]["summary"],
            "artifact_sha256": dict(
                semantic_records[str(item_id)]["details"][
                    "artifact_sha256"
                ]
            ),
            "evidence_sha256": semantic_records[str(item_id)][
                "evidence_sha256"
            ],
        }
        for item_id in range(1, 52)
    ]
    return {
        **dict(readiness),
        "test_outcomes": test_outcomes,
        "leakage_audits": leakage_audits,
        "definition_of_done": definition_of_done,
    }


def _load_and_validate_spec(
    spec_path: Path,
) -> tuple[
    Mapping[str, Any],
    dict[str, object],
    dict[str, Path],
    list[ArchiveInput],
    list[ArchiveInput],
    dict[str, Any],
    dict[str, Any],
]:
    try:
        raw = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read valid package specification: {exc}") from exc
    spec = _require_mapping(raw, "specification")
    _require_exact_keys(
        spec,
        {
            "schema_version",
            "submission_id",
            "prepared_date",
            "repository",
            "pdfs",
            "qa",
            "latex_source",
            "supplementary",
            "release",
            "readiness",
        },
        "specification",
    )
    if spec["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}.")
    if spec["submission_id"] != SUBMISSION_ID:
        raise ValueError(f"submission_id must be {SUBMISSION_ID!r}.")
    prepared_date = _require_nonempty_string(
        spec["prepared_date"], "prepared_date"
    )
    if _DATE_RE.fullmatch(prepared_date) is None:
        raise ValueError("prepared_date must use YYYY-MM-DD.")
    repository = _require_mapping(spec["repository"], "repository")
    repository_identity = _verify_repository_identity(repository)
    pdf_spec = _require_mapping(spec["pdfs"], "pdfs")
    _require_exact_keys(
        pdf_spec,
        {"clean_manuscript", "response", "marked_manuscript"},
        "pdfs",
    )
    pdfs = {
        CLEAN_PDF: _validate_source_file(
            pdf_spec["clean_manuscript"], "pdfs.clean_manuscript"
        ),
        RESPONSE_PDF: _validate_source_file(
            pdf_spec["response"], "pdfs.response"
        ),
        MARKED_PDF: _validate_source_file(
            pdf_spec["marked_manuscript"], "pdfs.marked_manuscript"
        ),
    }
    for filename, path in pdfs.items():
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"{filename} input must have a .pdf suffix.")
        _validate_pdf(path, filename)
    manuscript_dir = pdfs[CLEAN_PDF].parent
    response_dir = pdfs[RESPONSE_PDF].parent
    if pdfs[MARKED_PDF].parent != manuscript_dir:
        raise ValueError(
            "Clean and marked manuscript PDFs must share the canonical "
            "manuscript directory."
        )
    latex_section = _require_mapping(spec["latex_source"], "latex_source")
    _require_exact_keys(latex_section, {"files"}, "latex_source")
    latex_entries = _parse_archive_entries(
        latex_section["files"],
        section_label="latex_source",
        allowed_roles=LATEX_ROLES,
        required_roles=REQUIRED_LATEX_ROLES,
        role_suffixes=LATEX_ROLE_SUFFIXES,
        supplementary=False,
    )
    if sum(entry.role == "final_clean_source" for entry in latex_entries) != 1:
        raise ValueError("Exactly one final clean manuscript source is required.")
    _validate_all_referenced_figures(latex_entries)
    _verify_manuscript_payloads_not_tracked(
        Path(repository_identity["root"]),
        pdfs,
        latex_entries,
        manuscript_dir=manuscript_dir,
        response_dir=response_dir,
    )
    supplementary_section = _require_mapping(
        spec["supplementary"], "supplementary"
    )
    _require_exact_keys(supplementary_section, {"files"}, "supplementary")
    supplementary_entries = _parse_archive_entries(
        supplementary_section["files"],
        section_label="supplementary",
        allowed_roles=SUPPLEMENTARY_ROLES,
        required_roles=REQUIRED_SUPPLEMENTARY_ROLES,
        supplementary=True,
    )
    total_supplementary_bytes = sum(
        entry.source.stat().st_size for entry in supplementary_entries
    )
    if total_supplementary_bytes > _MAX_SUPPLEMENTARY_TOTAL_BYTES:
        raise ValueError("Supplementary inputs exceed the compact archive limit.")
    release_specification = _require_mapping(spec["release"], "release")
    release = _validate_release(
        release_specification,
        repository=repository_identity,
    )
    canonical_qa = _validate_canonical_qa(
        _require_mapping(spec["qa"], "qa"),
        repository_root=Path(repository_identity["root"]),
        repository_identity=repository_identity,
        manuscript_dir=manuscript_dir,
        response_dir=response_dir,
        pdfs=pdfs,
        release=release,
    )
    readiness_input = _validate_readiness(
        _require_mapping(spec["readiness"], "readiness")
    )
    readiness = _derive_readiness_from_canonical_evidence(
        readiness_input,
        canonical_qa,
    )
    confirmatory_run_id = str(readiness["confirmatory_run_id"])
    historical_aggregate_run_id = str(
        readiness["historical_analysis"]["aggregate_run_id"]
    )
    if (
        release.get("confirmatory_run_ids", {}).get("combined_run_id")
        != confirmatory_run_id
        or release.get("historical_aggregate_run_id")
        != historical_aggregate_run_id
    ):
        raise ValueError(
            "Readiness run identities differ from the closed published v13 release."
        )
    latex_asset_closure = _validate_canonical_latex_asset_closure(
        latex_entries,
        asset_root=Path(canonical_qa["asset_root"]),
        asset_manifest_path=Path(canonical_qa["asset_manifest_path"]),
        generated_files=_require_mapping(
            canonical_qa["asset_generated_files"],
            "canonical QA generated assets",
        ),
    )
    _validate_supplementary_run_binding(
        supplementary_entries,
        confirmatory_run_id=confirmatory_run_id,
        historical_aggregate_run_id=historical_aggregate_run_id,
    )
    supplementary_reconciliation = _validate_supplementary_source_reconciliation(
        supplementary_entries,
        latex_entries=latex_entries,
        asset_generated_files=_require_mapping(
            canonical_qa["asset_generated_files"],
            "canonical QA generated assets",
        ),
        release_authorities=_require_mapping(
            release.get("supplementary_authorities"),
            "verified release supplementary authorities",
        ),
        release_authority_sha256=_require_sha256(
            release.get("supplementary_authority_sha256"),
            "verified release supplementary authority-map SHA-256",
        ),
        release_zip=Path(str(release_specification["zip_path"])).resolve(),
        confirmatory_run_id=confirmatory_run_id,
        historical_aggregate_run_id=historical_aggregate_run_id,
        primary_diagnostic_run_id=_require_nonempty_string(
            _require_mapping(
                release.get("primary_diagnostic_run_ids"),
                "verified release primary diagnostic run IDs",
            ).get("combined_run_id"),
            "verified release primary diagnostic combined run ID",
        ),
        confirmatory_access_ledger_sha256=_require_sha256(
            release.get("confirmatory_final_test_access_ledger_sha256"),
            "verified confirmatory final-test access ledger SHA-256",
        ),
    )
    readiness = _reconcile_readiness_with_authoritative_evidence(
        readiness,
        supplementary_entries,
        release=release,
    )
    readiness["canonical_qa"] = canonical_qa
    readiness["latex_asset_closure"] = latex_asset_closure
    readiness["supplementary_reconciliation"] = supplementary_reconciliation
    return (
        spec,
        repository_identity,
        pdfs,
        latex_entries,
        supplementary_entries,
        release,
        readiness,
    )


def _markdown_value(value: object) -> str:
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    else:
        text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _test_table(test_outcomes: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "| Command | Passed | Failed | Skipped | Warnings | Status |",
        "|---|---:|---:|---:|---|---|",
    ]
    for test in test_outcomes:
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} |".format(
                _markdown_value(test["command"]),
                test["passed"],
                test["failed"],
                test["skipped"],
                _markdown_value(test["warnings"]),
                test["status"],
            )
        )
    return "\n".join(lines)


def _render_upload_guide(
    *,
    prepared_date: str,
    repository: Mapping[str, Any],
    release: Mapping[str, Any],
    readiness: Mapping[str, Any],
) -> bytes:
    text = f"""# Revision v13 upload guide

Submission ID: `{SUBMISSION_ID}`

Prepared: `{prepared_date}`

## Upload order

1. Upload `{CLEAN_PDF}` as the revised clean manuscript.
2. Upload `{RESPONSE_PDF}` as the point-by-point response.
3. Upload `{MARKED_PDF}` as the marked revised manuscript.
4. Upload `{SUPPLEMENTARY_ZIP}` as aggregate-only supplementary material.
5. Upload `{LATEX_ZIP}` if editable manuscript source is requested.
6. Upload `{OUTER_CHECKSUMS}` as the integrity manifest when the portal accepts
   checksum files; otherwise retain it with the submission record.

`{UPLOAD_GUIDE}` and `{READINESS_REPORT}` are local handoff and verification
files unless the journal requests them.

## Repository and protocol provenance

- Branch: `{repository["branch"]}`
- Code commit: `{repository["code_commit"]}`
- Current public main or release commit: `{repository["public_commit"]}`
- Protocol commit: `{repository["protocol_commit"]}`
- Execution commit: `{repository["execution_commit"]}`
- Confirmatory seed: `{readiness["selected_confirmatory_seed"]}`
- Confirmatory run ID: `{readiness["confirmatory_run_id"]}`

## Public reproducibility release

- Release tag: `{release["tag"]}`
- Exact release URL: <{release["url"]}>
- Published: `{str(release["published"]).lower()}`
- Externally verified: `{str(release["verified"]).lower()}`
- Release ZIP SHA-256: `{release["zip_sha256"]}`
- Release receipt SHA-256: `{release["receipt_sha256"]}`

## Exact test outcomes

{_test_table(readiness["test_outcomes"])}

## Data boundary

{readiness["data_boundary"]["statement"]}

The supplementary ZIP is restricted to aggregate evidence. It contains no
confidential or real claims, row-level claims, identifiers, scores, predictions,
or fold assignments.
"""
    _validate_no_local_paths(text, UPLOAD_GUIDE)
    return text.encode("utf-8")


def _readiness_decision(
    *,
    release: Mapping[str, Any],
    readiness: Mapping[str, Any],
) -> tuple[str, list[str]]:
    failures = [
        f"Definition of Done {record['id']}: {record['evidence']}"
        for record in readiness["definition_of_done"]
        if record["status"] != "PASS"
    ]
    if (
        readiness.get("canonical_qa", {}).get("status") != "PASS"
        or set(readiness.get("canonical_qa", {}).get("gates", {}))
        != set(_CANONICAL_QA_GATES)
    ):
        failures.append(
            "Independent canonical v13 LaTeX/test/render/visual QA did not pass."
        )
    if not release["published"]:
        failures.append("Public v13 release is not published.")
    if not release["verified"]:
        failures.append("Public v13 release is not externally verified.")
    if readiness["final_access"]["status"] != "PASS":
        failures.append(
            f"Final-access gate: {readiness['final_access']['evidence']}"
        )
    if readiness["historical_analysis"]["status"] != "PASS":
        failures.append(
            "Historical-analysis gate: "
            f"{readiness['historical_analysis']['evidence']}"
        )
    failures.extend(
        f"Leakage gate {record['gate']}: {record['evidence']}"
        for record in readiness["leakage_audits"]
        if record["status"] != "PASS"
    )
    failures.extend(
        f"Test command {record['command']}: {record['failed']} failure(s)"
        for record in readiness["test_outcomes"]
        if record["status"] != "PASS" or record["failed"] != 0
    )
    return ("GO" if not failures else "NO-GO"), failures


def _render_readiness_report(
    *,
    prepared_date: str,
    repository: Mapping[str, Any],
    release: Mapping[str, Any],
    readiness: Mapping[str, Any],
    upload_hashes: Mapping[str, str],
    latex_verification: Mapping[str, Any],
    supplementary_verification: Mapping[str, Any],
) -> bytes:
    decision, failures = _readiness_decision(
        release=release,
        readiness=readiness,
    )
    lines = [
        "# Final submission readiness report",
        "",
        f"Prepared: `{prepared_date}`",
        "",
        f"## Final decision: {decision}",
        "",
    ]
    if failures:
        lines.extend(
            [
                "Failed conditions:",
                "",
                *(f"- {failure}" for failure in failures),
                "",
            ]
        )
    else:
        lines.extend(
            [
                "All 51 Definition of Done conditions and the independent "
                "release, access, historical, leakage, testing, checksum, "
                "hygiene, and Git-exclusion gates passed.",
                "",
            ]
        )
    lines.extend(
        [
            "## Repository and execution identity",
            "",
            f"- Repository branch: `{repository['branch']}`",
            f"- Code commit: `{repository['code_commit']}`",
            f"- Public commit: `{repository['public_commit']}`",
            f"- Protocol commit: `{repository['protocol_commit']}`",
            f"- Execution commit: `{repository['execution_commit']}`",
            f"- Selected confirmatory seed: `{readiness['selected_confirmatory_seed']}`",
            f"- Confirmatory run ID: `{readiness['confirmatory_run_id']}`",
            (
                "- Final-access status: "
                f"`{readiness['final_access']['status']}` — "
                f"{readiness['final_access']['evidence']}"
            ),
            (
                "- Final-access ledger SHA-256: "
                f"`{readiness['final_access']['ledger_sha256']}`"
            ),
            "",
            "## Final model and principal metrics",
            "",
            f"- Final model: `{readiness['final_model']}`",
            (
                "- Selected hyperparameters: `"
                f"{_markdown_value(readiness['selected_hyperparameters'])}`"
            ),
            "",
            "| Metric | Verified value |",
            "|---|---|",
        ]
    )
    lines.extend(
        f"| {_markdown_value(name)} | {_markdown_value(value)} |"
        for name, value in sorted(readiness["principal_metrics"].items())
    )
    historical = readiness["historical_analysis"]
    lines.extend(
        [
            "",
            "## Historical corrected evidence",
            "",
            f"- Status: `{historical['status']}`",
            f"- Seeds: `{historical['seed_count']}`",
            f"- Scenarios: `{historical['scenario_count']}`",
            f"- Evidence: {historical['evidence']}",
            "",
            "## Leakage audits",
            "",
            "| Gate | Status | Evidence |",
            "|---|---|---|",
        ]
    )
    lines.extend(
        "| {} | {} | {} |".format(
            _markdown_value(record["gate"]),
            record["status"],
            _markdown_value(record["evidence"]),
        )
        for record in readiness["leakage_audits"]
    )
    lines.extend(
        [
            "",
            "## Exact test outcomes",
            "",
            _test_table(readiness["test_outcomes"]),
            "",
            "## Public release",
            "",
            f"- Tag: `{release['tag']}`",
            f"- URL: <{release['url']}>",
            f"- Published: `{str(release['published']).lower()}`",
            f"- Verified: `{str(release['verified']).lower()}`",
            f"- Release ZIP SHA-256: `{release['zip_sha256']}`",
            f"- Release receipt SHA-256: `{release['receipt_sha256']}`",
            "",
            "## Submission files and verified hashes",
            "",
            "| File | SHA-256 |",
            "|---|---|",
        ]
    )
    lines.extend(
        (
            f"| `{name}` | "
            f"`{upload_hashes[name] if name in upload_hashes else 'checksum-manifest-self-excluded'}` |"
        )
        for name in JOURNAL_UPLOAD_FILES
    )
    lines.extend(
        [
            "",
            f"- Manuscript path: `{CLEAN_PDF}`",
            f"- Response path: `{RESPONSE_PDF}`",
            f"- Marked manuscript path: `{MARKED_PDF}`",
            f"- LaTeX-source ZIP path: `{LATEX_ZIP}`",
            f"- Supplementary ZIP path: `{SUPPLEMENTARY_ZIP}`",
            (
                "- LaTeX ZIP integrity/hygiene/internal-checksum/double-build: "
                f"`{latex_verification['status']}` / "
                f"`{str(latex_verification['double_build_byte_identical']).lower()}`"
            ),
            (
                "- Supplementary ZIP aggregate-only integrity/hygiene/"
                "internal-checksum/double-build: "
                f"`{supplementary_verification['status']}` / "
                f"`{str(supplementary_verification['double_build_byte_identical']).lower()}`"
            ),
            "- Outer checksum verification: `PASS`",
            "- Full-package byte-identical double build: `PASS`",
            (
                "- Independent canonical QA report SHA-256: "
                f"`{readiness['canonical_qa']['report_sha256']}`"
            ),
            "- Independent canonical QA gates: `PASS`",
            "",
            "## Data boundary",
            "",
            readiness["data_boundary"]["statement"],
            "",
            "## Remaining limitations",
            "",
            *(f"- {limitation}" for limitation in readiness["remaining_limitations"]),
            "",
            "## Git exclusion",
            "",
            "No manuscript or reviewer-response file was committed. The builder "
            "verified the explicitly supplied local manuscript/response paths "
            "against the Git index.",
            "",
            "## Definition of Done evidence",
            "",
            "| ID | Definition | Status | Evidence | Evidence SHA-256 |",
            "|---:|---|---|---|---|",
        ]
    )
    lines.extend(
        "| {} | {} | {} | {} (artifacts: {}) | `{}` |".format(
            record["id"],
            _markdown_value(record["definition"]),
            record["status"],
            _markdown_value(record["evidence"]),
            _markdown_value(record["artifact_sha256"]),
            record["evidence_sha256"],
        )
        for record in readiness["definition_of_done"]
    )
    text = "\n".join(lines) + "\n"
    _validate_no_local_paths(text, READINESS_REPORT)
    return text.encode("utf-8")


def _archive_provenance(
    *,
    repository: Mapping[str, Any],
    release: Mapping[str, Any],
    readiness: Mapping[str, Any],
) -> dict[str, object]:
    return {
        "branch": repository["branch"],
        "code_commit": repository["code_commit"],
        "public_commit": repository["public_commit"],
        "protocol_commit": repository["protocol_commit"],
        "execution_commit": repository["execution_commit"],
        "confirmatory_seed": readiness["selected_confirmatory_seed"],
        "confirmatory_run_id": readiness["confirmatory_run_id"],
        "historical_aggregate_run_id": readiness["historical_analysis"][
            "aggregate_run_id"
        ],
        "release_tag": release["tag"],
        "release_url": release["url"],
        "release_zip_sha256": release["zip_sha256"],
        "release_receipt_sha256": release["receipt_sha256"],
        "prepackage_report_sha256": readiness["canonical_qa"][
            "report_sha256"
        ],
        "test_evidence_sha256": readiness["canonical_qa"][
            "test_evidence_sha256"
        ],
        "asset_manifest_sha256": readiness["canonical_qa"][
            "asset_manifest_sha256"
        ],
        "asset_source_tree_sha256": readiness["canonical_qa"][
            "asset_source_tree"
        ]["sha256"],
        "authoritative_release_response_sha256": release[
            "github_release_response_sha256"
        ],
    }


def _write_outer_checksums(directory: Path) -> None:
    lines = [
        f"{_sha256(directory / name)}  {name}" for name in OUTER_HASHED_FILES
    ]
    (directory / OUTER_CHECKSUMS).write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _final_package_dod_record(
    item_id: int,
    *,
    summary: str,
    artifact_sha256: Mapping[str, str],
) -> dict[str, object]:
    if item_id not in {42, 43, 44, 45, 51}:
        raise ValueError(
            "Only package-final DoD items 42 through 45 and 51 are mutable."
        )
    details = {
        "summary": summary,
        "artifact_sha256": dict(artifact_sha256),
    }
    definition = DEFINITION_OF_DONE[item_id - 1]
    return {
        "id": item_id,
        "definition": definition,
        "status": "PASS",
        "evidence": summary,
        "artifact_sha256": dict(artifact_sha256),
        "evidence_sha256": definition_evidence_sha256(
            item_id,
            definition,
            "PASS",
            details,
        ),
    }


def _finalize_package_definition_of_done(
    directory: Path,
    *,
    readiness: Mapping[str, Any],
    latex_verification: Mapping[str, Any],
    supplementary_verification: Mapping[str, Any],
) -> dict[str, Any]:
    """Replace only package-final PREPACKAGE deferrals with measured PASS."""

    records = _require_list(
        readiness.get("definition_of_done"),
        "derived Definition-of-Done records",
    )
    if (
        len(records) != 51
        or any(
            not isinstance(record, dict)
            or record.get("id") != item_id
            or record.get("definition")
            != DEFINITION_OF_DONE[item_id - 1]
            for item_id, record in enumerate(records, start=1)
        )
        or any(
            records[item_id - 1].get("status") != "DEFERRED"
            for item_id in {42, 43, 44, 45, 51}
        )
        or any(
            record.get("status") != "PASS"
            for item_id, record in enumerate(records, start=1)
            if item_id not in {42, 43, 44, 45, 51}
        )
    ):
        raise ValueError(
            "Package construction requires exact semantic PASS records with "
            "only DoD items 42 through 45 and 51 deferred."
        )
    upload_payloads = {
        name: {
            "sha256": _sha256(directory / name),
            "size_bytes": (directory / name).stat().st_size,
        }
        for name in HASHED_JOURNAL_UPLOAD_FILES
        if (directory / name).is_file()
    }
    if set(upload_payloads) != set(HASHED_JOURNAL_UPLOAD_FILES):
        raise ValueError(
            "Package-final DoD cannot be derived before the five hashed "
            "journal payloads exist."
        )
    stable_checksum_inputs = {
        name: {
            "sha256": _sha256(directory / name),
            "size_bytes": (directory / name).stat().st_size,
        }
        for name in OUTER_HASHED_FILES
        if name != READINESS_REPORT and (directory / name).is_file()
    }
    if set(stable_checksum_inputs) != set(OUTER_HASHED_FILES) - {
        READINESS_REPORT
    }:
        raise ValueError(
            "Package-final checksum evidence lacks stable prerequisite files."
        )
    if (
        latex_verification.get("status") != "PASS"
        or latex_verification.get("double_build_byte_identical") is not True
        or supplementary_verification.get("status") != "PASS"
        or supplementary_verification.get("double_build_byte_identical")
        is not True
    ):
        raise ValueError("Package-final ZIP integrity evidence did not pass.")
    guide = directory / UPLOAD_GUIDE
    if not guide.is_file():
        raise ValueError("Package-final upload guide is absent.")
    replacements = {
        42: _final_package_dod_record(
            42,
            summary=(
                "The five hashed journal payloads exist and the deterministic "
                "outer-checksum member is scheduled as the sixth upload file."
            ),
            artifact_sha256={
                "journal_upload_payload_inventory": _records_sha256(
                    upload_payloads
                ),
                "journal_upload_name_contract": _records_sha256(
                    list(JOURNAL_UPLOAD_FILES)
                ),
            },
        ),
        43: _final_package_dod_record(
            43,
            summary=(
                "The outer checksum manifest is derived from the measured "
                "candidate payload inventory and must verify before candidate "
                "publication."
            ),
            artifact_sha256={
                "stable_outer_checksum_inputs": _records_sha256(
                    stable_checksum_inputs
                ),
                "outer_checksum_path_contract": _records_sha256(
                    list(OUTER_HASHED_FILES)
                ),
            },
        ),
        44: _final_package_dod_record(
            44,
            summary=(
                "Both deterministic ZIPs passed internal manifest, checksum, "
                "content-boundary, and double-build verification."
            ),
            artifact_sha256={
                "latex_archive": _sha256(directory / LATEX_ZIP),
                "latex_verification": _records_sha256(latex_verification),
                "supplementary_archive": _sha256(
                    directory / SUPPLEMENTARY_ZIP
                ),
                "supplementary_verification": _records_sha256(
                    supplementary_verification
                ),
            },
        ),
        45: _final_package_dod_record(
            45,
            summary=(
                "The final upload guide contains the measured upload order and "
                "verified repository, test, release, and data-boundary "
                "provenance."
            ),
            artifact_sha256={"upload_guide": _sha256(guide)},
        ),
        51: _final_package_dod_record(
            51,
            summary=(
                "The explicit semantic leakage/split/freeze/release gates and "
                "the measured LaTeX, checksum, archive-integrity, and hygiene "
                "checks all pass."
            ),
            artifact_sha256={
                "prepackage_semantic_gate_map": _records_sha256(
                    readiness["canonical_qa"]["gates"]
                ),
                "latex_verification": _records_sha256(latex_verification),
                "supplementary_verification": _records_sha256(
                    supplementary_verification
                ),
                "stable_outer_checksum_inputs": _records_sha256(
                    stable_checksum_inputs
                ),
            },
        ),
    }
    finalized_records = [
        replacements.get(item_id, dict(record))
        for item_id, record in enumerate(records, start=1)
    ]
    return {
        **dict(readiness),
        "definition_of_done": finalized_records,
    }


def _build_candidate(
    directory: Path,
    *,
    spec: Mapping[str, Any],
    repository: Mapping[str, Any],
    pdfs: Mapping[str, Path],
    latex_entries: Sequence[ArchiveInput],
    supplementary_entries: Sequence[ArchiveInput],
    release: Mapping[str, Any],
    readiness: Mapping[str, Any],
) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=False)
    for output_name, source in pdfs.items():
        shutil.copyfile(source, directory / output_name)
    provenance = _archive_provenance(
        repository=repository,
        release=release,
        readiness=readiness,
    )
    latex_verification = _build_archive_twice(
        directory / LATEX_ZIP,
        archive_kind="latex_source",
        root_name=LATEX_ROOT,
        entries=latex_entries,
        provenance=provenance,
    )
    latex_verification["extracted_compilation"] = (
        _compile_extracted_latex_archive(
            directory / LATEX_ZIP,
            expected_clean_pdf=directory / CLEAN_PDF,
        )
    )
    supplementary_verification = _build_archive_twice(
        directory / SUPPLEMENTARY_ZIP,
        archive_kind="aggregate_only_supplementary",
        root_name=SUPPLEMENTARY_ROOT,
        entries=supplementary_entries,
        provenance=provenance,
    )
    upload_guide = _render_upload_guide(
        prepared_date=str(spec["prepared_date"]),
        repository=repository,
        release=release,
        readiness=readiness,
    )
    (directory / UPLOAD_GUIDE).write_bytes(upload_guide)
    finalized_readiness = _finalize_package_definition_of_done(
        directory,
        readiness=readiness,
        latex_verification=latex_verification,
        supplementary_verification=supplementary_verification,
    )
    upload_hashes = {
        name: _sha256(directory / name)
        for name in HASHED_JOURNAL_UPLOAD_FILES
    }
    readiness_report = _render_readiness_report(
        prepared_date=str(spec["prepared_date"]),
        repository=repository,
        release=release,
        readiness=finalized_readiness,
        upload_hashes=upload_hashes,
        latex_verification=latex_verification,
        supplementary_verification=supplementary_verification,
    )
    (directory / READINESS_REPORT).write_bytes(readiness_report)
    _write_outer_checksums(directory)
    _verify_outer_checksums(directory)
    return {
        "latex_archive": latex_verification,
        "supplementary_archive": supplementary_verification,
        "finalized_readiness": finalized_readiness,
    }


def _directory_payloads(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _payload_inventory(payloads: Mapping[str, bytes]) -> dict[str, dict[str, object]]:
    return {
        name: {
            "sha256": _sha256_bytes(payload),
            "size_bytes": len(payload),
        }
        for name, payload in sorted(payloads.items())
    }


def _inventory_tree_sha256(
    inventory: Mapping[str, Mapping[str, object]],
) -> str:
    return _sha256_bytes(
        json.dumps(
            inventory,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )


def _evidence_file_descriptor(
    path: Path,
    *,
    repository_root: Path,
) -> dict[str, object]:
    resolved = path.resolve()
    if (
        not _path_is_within(resolved, repository_root)
        or not resolved.is_file()
        or resolved.is_symlink()
    ):
        raise ValueError(
            f"Evidence file must be a regular repository-local file: {resolved}"
        )
    return {
        "project_relative": resolved.relative_to(
            repository_root
        ).as_posix(),
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def _build_evidence_chain(
    spec_path: Path,
    spec: Mapping[str, Any],
    repository: Mapping[str, Any],
    release: Mapping[str, Any],
    readiness: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize the authoritative evidence graph for build/post-build replay."""

    del spec
    repository_root = Path(repository["root"]).resolve()
    canonical_qa = _require_mapping(
        readiness.get("canonical_qa"),
        "canonical QA evidence-chain record",
    )
    test_outcomes = _require_list(
        readiness.get("test_outcomes"),
        "derived test outcomes",
    )
    leakage_audits = _require_list(
        readiness.get("leakage_audits"),
        "derived leakage audits",
    )
    definition_of_done = _require_list(
        readiness.get("definition_of_done"),
        "derived Definition of Done",
    )
    source_tree = _require_mapping(
        canonical_qa.get("asset_source_tree"),
        "canonical asset source tree",
    )
    authoritative_release = {
        "api_url": release["github_api_url"],
        "response_sha256": release["github_release_response_sha256"],
        "tag_target_commit": release["github_tag_target_commit"],
        "tag_ref": release["github_tag_ref"],
        "public_commit": release["public_commit"],
        "public_git_tree": release["public_git_tree"],
        "execution_commit": release["execution_commit"],
        "execution_git_tree": release["execution_git_tree"],
        "post_execution_change_audit_sha256": release[
            "post_execution_change_audit_sha256"
        ],
        "zip_asset_sha256": release["zip_sha256"],
        "receipt_asset_sha256": release["receipt_sha256"],
        "v13_inventory_sha256": release["v13_inventory_sha256"],
        "v12_api_url": release["github_v12_release_api_url"],
        "v12_response_sha256": release[
            "github_v12_release_response_sha256"
        ],
        "confirmatory_manifest_sha256": release[
            "confirmatory_manifest_sha256"
        ],
        "historical_aggregate_manifest_sha256": release[
            "historical_aggregate_manifest_sha256"
        ],
    }
    return {
        "package_spec": _evidence_file_descriptor(
            spec_path,
            repository_root=repository_root,
        ),
        "prepackage_report": _evidence_file_descriptor(
            Path(canonical_qa["report_path"]),
            repository_root=repository_root,
        ),
        "test_evidence": _evidence_file_descriptor(
            Path(canonical_qa["test_evidence_path"]),
            repository_root=repository_root,
        ),
        "asset_manifest": _evidence_file_descriptor(
            Path(canonical_qa["asset_manifest_path"]),
            repository_root=repository_root,
        ),
        "asset_source_tree": {
            "sha256": source_tree["sha256"],
            "file_count": source_tree["file_count"],
            "files": dict(
                _require_mapping(
                    source_tree["files"],
                    "canonical asset source-tree files",
                )
            ),
        },
        "release_spec": _evidence_file_descriptor(
            Path(
                _require_mapping(
                    canonical_qa["release_spec"],
                    "canonical release-spec evidence",
                )["path"]
            ),
            repository_root=repository_root,
        ),
        "authoritative_release": authoritative_release,
        "derived_readiness": {
            "test_outcome_records": [
                dict(record) for record in test_outcomes
            ],
            "leakage_audit_records": [
                dict(record) for record in leakage_audits
            ],
            "definition_of_done_records": [
                dict(record) for record in definition_of_done
            ],
            "test_outcomes_sha256": _records_sha256(test_outcomes),
            "leakage_audits_sha256": _records_sha256(leakage_audits),
            "definition_of_done_sha256": _records_sha256(
                definition_of_done
            ),
            "all_tests_passed": all(
                isinstance(record, dict)
                and record.get("status") == "PASS"
                and record.get("failed") == 0
                for record in test_outcomes
            ),
            "all_leakage_audits_passed": all(
                isinstance(record, dict)
                and record.get("status") == "PASS"
                for record in leakage_audits
            ),
            "all_definition_of_done_passed": (
                len(definition_of_done) == 51
                and all(
                    isinstance(record, dict)
                    and record.get("status") == "PASS"
                    for record in definition_of_done
                )
            ),
        },
    }


def _write_build_receipt(
    path: Path,
    *,
    package_name: str,
    package_inventory: Mapping[str, Mapping[str, object]],
    first_tree_sha256: str,
    second_tree_sha256: str,
    installed_tree_sha256: str,
    verification: Mapping[str, Any],
    repository: Mapping[str, Any],
    release: Mapping[str, Any],
    evidence_chain: Mapping[str, Any],
    readiness_decision: str,
) -> None:
    receipt = {
        "schema_version": BUILD_RECEIPT_SCHEMA,
        "status": "PASS",
        "package_name": package_name,
        "package_inventory": dict(package_inventory),
        "package_file_count": len(package_inventory),
        "first_candidate_tree_sha256": first_tree_sha256,
        "second_candidate_tree_sha256": second_tree_sha256,
        "installed_tree_sha256": installed_tree_sha256,
        "full_package_byte_identical": (
            first_tree_sha256
            == second_tree_sha256
            == installed_tree_sha256
        ),
        "outer_checksums_sha256": package_inventory[OUTER_CHECKSUMS][
            "sha256"
        ],
        "latex_archive_verification": verification["latex_archive"],
        "supplementary_archive_verification": verification[
            "supplementary_archive"
        ],
        "repository_identity": {
            "branch": repository["branch"],
            "code_commit": repository["code_commit"],
            "public_commit": repository["public_commit"],
            "public_git_tree": repository["public_git_tree"],
            "protocol_commit": repository["protocol_commit"],
            "execution_commit": repository["execution_commit"],
            "execution_git_tree": repository["execution_git_tree"],
            "post_execution_change_audit_sha256": release[
                "post_execution_change_audit_sha256"
            ],
            "remote_url": repository["remote_url"],
        },
        "release_identity": {
            "tag": release["tag"],
            "url": release["url"],
            "zip_sha256": release["zip_sha256"],
            "receipt_sha256": release["receipt_sha256"],
            "github_release_verification_status": release[
                "github_release_verification_status"
            ],
        },
        "evidence_chain": dict(evidence_chain),
        "readiness_decision": readiness_decision,
    }
    if (
        set(package_inventory) != set(PACKAGE_FILES)
        or len(package_inventory) != 8
        or receipt["full_package_byte_identical"] is not True
        or any(
            value is not True
            for value in _require_mapping(
                evidence_chain.get("derived_readiness"),
                "receipt derived readiness",
            ).values()
            if isinstance(value, bool)
        )
    ):
        raise ValueError("Cannot issue a build receipt for an incomplete package.")
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(_json_bytes(receipt))
    os.replace(temporary, path)


def _verify_outer_checksums(directory: Path) -> dict[str, str]:
    checksum_path = directory / OUTER_CHECKSUMS
    parsed = _parse_checksum_lines(
        checksum_path.read_text(encoding="utf-8"), "outer SHA256SUMS"
    )
    if set(parsed) != set(OUTER_HASHED_FILES):
        raise ValueError("Outer SHA256SUMS inventory is incomplete or excessive.")
    for name, expected in parsed.items():
        if _sha256(directory / name) != expected:
            raise ValueError(f"Outer SHA-256 mismatch for {name!r}.")
    return parsed


def verify_submission_package(output_dir: str | Path) -> dict[str, object]:
    """Verify exact inventory, all digests, ZIP hygiene, and public boundaries."""

    directory = Path(output_dir).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Submission package directory not found: {directory}")
    observed_files = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file()
    }
    observed_directories = [
        path for path in directory.rglob("*") if path.is_dir()
    ]
    if observed_directories:
        raise ValueError("Submission package must contain only top-level files.")
    if observed_files != set(PACKAGE_FILES):
        raise ValueError(
            "Submission package inventory differs; "
            f"missing={sorted(set(PACKAGE_FILES) - observed_files)}, "
            f"unexpected={sorted(observed_files - set(PACKAGE_FILES))}."
        )
    for filename in (CLEAN_PDF, RESPONSE_PDF, MARKED_PDF):
        _validate_pdf(directory / filename, filename)
    latex = _verify_internal_archive(
        directory / LATEX_ZIP,
        expected_kind="latex_source",
        expected_root=LATEX_ROOT,
    )
    latex["extracted_compilation"] = _compile_extracted_latex_archive(
        directory / LATEX_ZIP,
        expected_clean_pdf=directory / CLEAN_PDF,
    )
    supplementary = _verify_internal_archive(
        directory / SUPPLEMENTARY_ZIP,
        expected_kind="aggregate_only_supplementary",
        expected_root=SUPPLEMENTARY_ROOT,
    )
    checksums = _verify_outer_checksums(directory)
    for filename in (UPLOAD_GUIDE, READINESS_REPORT):
        text = (directory / filename).read_text(encoding="utf-8")
        _validate_no_local_paths(text, filename)
    return {
        "status": "PASS",
        "inventory": list(PACKAGE_FILES),
        "outer_sha256": checksums,
        "latex_archive": latex,
        "supplementary_archive": supplementary,
    }


def build_v13_submission_package(
    spec_path: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    """Build the complete package twice, require identity, install, and reverify."""

    spec_file = Path(spec_path).resolve()
    (
        spec,
        repository,
        pdfs,
        latex_entries,
        supplementary_entries,
        release,
        readiness,
    ) = _load_and_validate_spec(spec_file)
    output = Path(output_dir).resolve()
    build_receipt = output.with_name(f"{output.name}{BUILD_RECEIPT_SUFFIX}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if build_receipt.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing build receipt: {build_receipt}"
        )
    if output.exists():
        if not output.is_dir() or any(output.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty submission package: {output}"
            )
        output.rmdir()
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}-build-",
        dir=output.parent,
    ) as temp_name:
        temp_root = Path(temp_name)
        first = temp_root / "first"
        second = temp_root / "second"
        first_result = _build_candidate(
            first,
            spec=spec,
            repository=repository,
            pdfs=pdfs,
            latex_entries=latex_entries,
            supplementary_entries=supplementary_entries,
            release=release,
            readiness=readiness,
        )
        second_result = _build_candidate(
            second,
            spec=spec,
            repository=repository,
            pdfs=pdfs,
            latex_entries=latex_entries,
            supplementary_entries=supplementary_entries,
            release=release,
            readiness=readiness,
        )
        finalized_readiness = _require_mapping(
            first_result.pop("finalized_readiness"),
            "first candidate finalized readiness",
        )
        second_finalized_readiness = _require_mapping(
            second_result.pop("finalized_readiness"),
            "second candidate finalized readiness",
        )
        if finalized_readiness != second_finalized_readiness:
            raise ValueError(
                "The two candidates derived different semantic readiness "
                "records."
            )
        readiness = dict(finalized_readiness)
        first_payloads = _directory_payloads(first)
        second_payloads = _directory_payloads(second)
        if first_payloads != second_payloads:
            raise ValueError(
                "The complete submission package was not byte-identical "
                "across two builds."
            )
        first_inventory = _payload_inventory(first_payloads)
        second_inventory = _payload_inventory(second_payloads)
        first_tree_sha256 = _inventory_tree_sha256(first_inventory)
        second_tree_sha256 = _inventory_tree_sha256(second_inventory)
        os.replace(first, output)
    evidence_chain = _build_evidence_chain(
        spec_file,
        spec,
        repository,
        release,
        readiness,
    )
    canonical_qa = readiness["canonical_qa"]
    if _sha256(canonical_qa["report_path"]) != canonical_qa["report_sha256"]:
        raise ValueError(
            "The canonical PREPACKAGE QA report changed during package build."
        )
    if (
        _repository_snapshot(Path(repository["root"]))
        != canonical_qa["repository_snapshot"]
    ):
        raise ValueError(
            "The repository changed after canonical PREPACKAGE QA."
        )
    repository_recheck = _verify_repository_identity(
        _require_mapping(spec["repository"], "repository")
    )
    release_recheck = _validate_release(
        _require_mapping(spec["release"], "release"),
        repository=repository_recheck,
    )
    if release_recheck != release:
        raise ValueError(
            "The authoritative release response changed during package build."
        )
    replayed_evidence_chain = _build_evidence_chain(
        spec_file,
        spec,
        repository_recheck,
        release_recheck,
        readiness,
    )
    if replayed_evidence_chain != evidence_chain:
        raise ValueError(
            "The authoritative package evidence chain changed during build."
        )
    verification = verify_submission_package(output)
    decision, failed_conditions = _readiness_decision(
        release=release,
        readiness=readiness,
    )
    installed_inventory = _payload_inventory(_directory_payloads(output))
    installed_tree_sha256 = _inventory_tree_sha256(installed_inventory)
    if installed_inventory != first_inventory:
        raise ValueError(
            "The installed submission package differs from the verified "
            "double-build candidate."
        )
    _write_build_receipt(
        build_receipt,
        package_name=output.name,
        package_inventory=installed_inventory,
        first_tree_sha256=first_tree_sha256,
        second_tree_sha256=second_tree_sha256,
        installed_tree_sha256=installed_tree_sha256,
        verification=verification,
        repository=repository,
        release=release,
        evidence_chain=evidence_chain,
        readiness_decision=decision,
    )
    return {
        "status": "PASS",
        "readiness_decision": decision,
        "failed_conditions": failed_conditions,
        "output_dir": str(output),
        "build_receipt_path": str(build_receipt),
        "build_receipt_sha256": _sha256(build_receipt),
        "double_build_verification": {
            "status": "PASS",
            "byte_identical": True,
        },
        "archive_builds": first_result,
        "verification": verification,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build or verify the fail-closed deterministic v13 journal package."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--spec", required=True)
    build_parser.add_argument("--output-dir", required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "build":
        result = build_v13_submission_package(args.spec, args.output_dir)
    else:
        result = verify_submission_package(args.output_dir)
    print(json.dumps(result, sort_keys=True))
    if args.command == "build" and result["readiness_decision"] != "GO":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
