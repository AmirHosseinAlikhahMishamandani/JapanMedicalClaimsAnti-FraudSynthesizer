"""Frozen temporal model-selection protocol for manuscript experiments.

The final interval is isolated before any candidate model is trained.  Model
and hyperparameter selection use nested temporal cross-validation on the
development partition; calibration and threshold choices use the immediately
preceding calibration interval.  Only the frozen selected model is then given
one auditable access to the final interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
from pathlib import Path
from collections.abc import Callable
import re
import shutil
import sys
import time
from typing import Any
import unicodedata
from uuid import uuid4

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.config import MLConfig
from japan_claims_anti_fraud.features.leakage_scanner import scan_feature_columns
from japan_claims_anti_fraud.ml.ablation import (
    ABLATION_EXPERIMENTS,
    FEATURE_GROUPS,
    run_temporal_feature_ablation,
)
from japan_claims_anti_fraud.ml.calibration import PlattCalibrator, calibration_metrics
from japan_claims_anti_fraud.ml.challenge_evaluation import (
    shifted_distribution_challenge,
    unseen_fraud_type_challenge,
)
from japan_claims_anti_fraud.ml.evaluate import (
    bootstrap_metric_ci,
    evaluate_scores,
    paired_bootstrap_delta_test,
    pr_auc,
)
from japan_claims_anti_fraud.ml.datasets import (
    prepare_features,
    validate_feature_contract_for_training,
)
from japan_claims_anti_fraud.ml.explainability import (
    local_explanation,
    model_feature_importance,
    permutation_importance,
)
from japan_claims_anti_fraud.ml.hyperparameter_search import run_hyperparameter_search
from japan_claims_anti_fraud.ml.metric_contract import (
    metric_unit,
    raise_metric_resolution_error,
    resolve_metric_column,
    resolve_search_objective,
    validate_selection_metric_frame,
)
from japan_claims_anti_fraud.ml.models import (
    get_model,
    make_tabular_pipeline,
    preprocessing_plan,
)
from japan_claims_anti_fraud.ml.simple_rule_comparator import AuditableRuleComparator
from japan_claims_anti_fraud.ml.splitters import temporal_blocked_folds
from japan_claims_anti_fraud.ml.thresholding import (
    threshold_at_top_k,
    threshold_cost_sensitive,
    threshold_max_f1,
    threshold_youden_j,
)
from japan_claims_anti_fraud.ml.topk_optimizer import (
    exact_top_k_row,
    provider_top_k_metrics,
)


PROTOCOL_VERSION = "v12_frozen_temporal"

CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM = {
    "duplicate_billing": (
        "exact_duplicate",
        "same_family_duplicate",
        "adjacent_month_duplicate",
    ),
    "duplicate_near_claim": ("near_duplicate_claim",),
    "upcoding": ("higher_cost_same_family",),
    "excessive_testing": ("provider_level_peer_outlier",),
    "drug_overprescribing": (
        "excess_days_supply",
        "early_refill",
        "duplicate_therapeutic_class",
        "high_cost_substitution",
        "diagnosis_incompatible_prescribing",
    ),
    "dpc_severity_upcoding": ("valid_dpc_table_transition",),
    "phantom_billing": ("artificial_short_episode",),
    "unbundling": ("bundle_to_components",),
    "provider_collusion": ("shared_patient_cluster",),
}
CANONICAL_FRAUD_MECHANISMS = tuple(CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM)
EVALUATION_LABEL_COLUMNS = {
    "mechanism": ("fraud_mechanism_label", "fraud_type_label", "fraud_type"),
    "subtype": ("fraud_subtype_label", "fraud_subtype"),
}

CONFIRMATORY_BINDING_SCHEMA = "confirmatory-protocol-binding-v1"
CONFIRMATORY_BINDING_KEYS = {
    "schema_version",
    "scenario_id",
    "evidence_role",
    "pooling_policy",
    "protocol_project_relative",
    "protocol_sha256",
    "preaccess_attestation_project_relative",
    "preaccess_attestation_sha256",
    "execution_git_commit",
    "execution_git_tree",
    "execution_fingerprint_sha256",
    "bound_input_sha256",
}


class FrozenProtocolError(ValueError):
    """Raised when a manuscript protocol invariant cannot be satisfied."""


def _validated_confirmatory_protocol_binding(
    binding: dict[str, object] | None,
) -> dict[str, object] | None:
    if binding is None:
        return None
    if not isinstance(binding, dict) or set(binding) != CONFIRMATORY_BINDING_KEYS:
        raise FrozenProtocolError(
            "The confirmatory protocol binding must use the exact v1 schema."
        )
    normalized = json.loads(json.dumps(binding, sort_keys=True))
    if normalized.get("schema_version") != CONFIRMATORY_BINDING_SCHEMA:
        raise FrozenProtocolError("Unsupported confirmatory protocol binding schema.")
    expected_strings = {
        "scenario_id": "confirmatory_seed_202611",
        "evidence_role": "independent_precommitted_confirmatory",
        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        "protocol_project_relative": "configs/confirmatory_protocol_202611.yaml",
        "preaccess_attestation_project_relative": "confirmatory_preaccess_attestation.json",
    }
    for key, expected in expected_strings.items():
        if normalized.get(key) != expected:
            raise FrozenProtocolError(
                f"Unexpected confirmatory protocol binding value for {key}."
            )

    def require_hex(key: str, length: int) -> None:
        value = normalized.get(key)
        if (
            not isinstance(value, str)
            or len(value) != length
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise FrozenProtocolError(
                f"The confirmatory protocol binding has an invalid {key}."
            )

    require_hex("protocol_sha256", 64)
    require_hex("preaccess_attestation_sha256", 64)
    require_hex("execution_git_commit", 40)
    require_hex("execution_git_tree", 40)
    require_hex("execution_fingerprint_sha256", 64)
    bound_inputs = normalized.get("bound_input_sha256")
    if not isinstance(bound_inputs, dict) or not bound_inputs:
        raise FrozenProtocolError(
            "The confirmatory protocol binding must hash every declared input."
        )
    for path, digest in bound_inputs.items():
        if (
            not isinstance(path, str)
            or not path
            or Path(path).is_absolute()
            or ".." in Path(path).parts
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise FrozenProtocolError(
                "The confirmatory protocol binding contains an invalid input hash."
            )
    return normalized


@dataclass(frozen=True)
class ProtocolSplit:
    train_idx: np.ndarray
    calibration_idx: np.ndarray
    excluded_idx: np.ndarray
    final_test_vault: FinalTestVault
    final_test_rows: int
    final_test_index_sha256: str
    final_test_partition_summary: dict[str, object]
    train_end: str
    calibration_start: str
    calibration_end: str
    final_test_start: str
    final_test_end: str
    provider_audit: dict[str, object]


class FinalTestVault:
    """Gate final-test indices behind an atomic, durable access reservation.

    The reservation is created on disk before ``open`` returns any indices.  A
    caller that needs retry protection outside an ephemeral staging directory
    must supply ``ledger_path`` in a stable scenario directory.
    """

    def __init__(
        self,
        indices: np.ndarray,
        access_limit: int = 1,
        *,
        ledger_path: str | Path | None = None,
    ) -> None:
        if int(access_limit) != 1:
            raise FrozenProtocolError(
                "The final-test access limit must be exactly one."
            )
        self._indices = np.asarray(indices, dtype=int).copy()
        self._access_limit = int(access_limit)
        self._access_count = 0
        self._accessed_at = ""
        self._ledger_path = Path(ledger_path) if ledger_path is not None else None
        self._reservation_created = False

    def _resolved_ledger_path(self, freeze_path: Path) -> Path:
        return self._ledger_path or freeze_path.parent / "final_test_access_ledger.json"

    def open(self, freeze_path: str | Path) -> np.ndarray:
        freeze_path = Path(freeze_path)
        if not freeze_path.is_file():
            raise FrozenProtocolError(
                "The frozen policy must be written before final-test access."
            )
        if self._access_count >= self._access_limit:
            raise FrozenProtocolError(
                "The untouched final-test interval has already been accessed."
            )
        payload = json.loads(freeze_path.read_text(encoding="utf-8"))
        if payload.get("protocol_version") != PROTOCOL_VERSION:
            raise FrozenProtocolError(
                "The freeze file does not identify the v12 protocol."
            )
        confirmatory_binding = _validated_confirmatory_protocol_binding(
            payload.get("confirmatory_protocol_binding")
        )
        required_fingerprints = {
            "feature_mart_sha256": payload.get("feature_mart_sha256"),
            "final_feature_contract_sha256": payload.get(
                "final_feature_contract_sha256"
            ),
            "episode_semantics_remediation_audit_sha256": payload.get(
                "episode_semantics_remediation_audit_sha256"
            ),
            "episode_semantics_remediation_summary_sha256": payload.get(
                "episode_semantics_remediation_summary_sha256"
            ),
            "fitted_transformed_feature_audit_sha256": payload.get(
                "fitted_transformed_feature_audit_sha256"
            ),
            "fitted_transformed_feature_contract_sha256": payload.get(
                "fitted_transformed_feature_contract_sha256"
            ),
            "split_manifest_sha256": payload.get("split_manifest_sha256"),
            "resolved_ml_config_sha256": payload.get("resolved_ml_config_sha256"),
            "input_fingerprint_sha256": payload.get("input_fingerprint_sha256"),
        }
        missing = sorted(
            key
            for key, value in required_fingerprints.items()
            if not str(value or "").strip()
        )
        if missing:
            raise FrozenProtocolError(
                f"The frozen policy is missing required final-access fingerprints: {missing}"
            )
        split_path = freeze_path.parent / "split_manifest.json"
        if (
            not split_path.is_file()
            or _sha256(split_path) != required_fingerprints["split_manifest_sha256"]
        ):
            raise FrozenProtocolError(
                "The frozen split-manifest fingerprint does not match the on-disk artifact."
            )
        resolved_config_path = freeze_path.parent / "resolved_ml_config.json"
        if (
            not resolved_config_path.is_file()
            or _sha256(resolved_config_path)
            != required_fingerprints["resolved_ml_config_sha256"]
        ):
            raise FrozenProtocolError(
                "The frozen resolved-configuration fingerprint does not match the on-disk artifact."
            )
        feature_mart_path = Path(str(payload.get("feature_mart", "")))
        if (
            not feature_mart_path.is_file()
            or _sha256(feature_mart_path)
            != required_fingerprints["feature_mart_sha256"]
        ):
            raise FrozenProtocolError(
                "The frozen feature-mart fingerprint does not match the on-disk input."
            )
        frozen_inputs = payload.get("input_fingerprints")
        if (
            not isinstance(frozen_inputs, dict)
            or _canonical_sha256(frozen_inputs)
            != required_fingerprints["input_fingerprint_sha256"]
        ):
            raise FrozenProtocolError(
                "The canonical frozen input fingerprint does not match its components."
            )
        artifact_paths = {
            "fold_metrics_sha256": freeze_path.parent / "fold_metrics.csv",
            "inner_cv_trials_sha256": freeze_path.parent / "inner_cv_trials.csv",
            "final_model_inner_cv_trials_sha256": freeze_path.parent
            / "final_model_inner_cv_trials.csv",
            "nested_cv_summary_sha256": freeze_path.parent / "nested_cv_summary.csv",
            "frozen_model_sha256": freeze_path.parent / "frozen_model.pkl",
            "frozen_calibrator_sha256": freeze_path.parent / "frozen_calibrator.pkl",
            "frozen_feature_list_sha256": freeze_path.parent
            / "frozen_feature_list.json",
            "ablation_metrics_sha256": freeze_path.parent / "ablation_metrics.csv",
            "final_feature_contract_sha256": freeze_path.parent
            / "final_feature_contract_audit.json",
            "model_categorical_value_provenance_sha256": freeze_path.parent
            / "model_categorical_value_provenance.csv",
            "clean_vs_injected_categorical_vocabulary_sha256": freeze_path.parent
            / "clean_vs_injected_categorical_vocabulary.csv",
            "fraud_created_model_value_audit_sha256": freeze_path.parent
            / "fraud_created_model_value_audit.csv",
            "episode_semantics_remediation_audit_sha256": freeze_path.parent
            / "episode_semantics_remediation_audit.csv",
            "episode_semantics_remediation_summary_sha256": freeze_path.parent
            / "episode_semantics_remediation_summary.json",
            "fitted_transformed_feature_audit_sha256": freeze_path.parent
            / "fitted_transformed_feature_audit.csv",
            "fitted_transformed_feature_contract_sha256": freeze_path.parent
            / "fitted_transformed_feature_contract.json",
        }
        for fingerprint_key, artifact_path in artifact_paths.items():
            if fingerprint_key not in frozen_inputs:
                continue
            if (
                not artifact_path.is_file()
                or _sha256(artifact_path) != frozen_inputs[fingerprint_key]
            ):
                raise FrozenProtocolError(
                    f"Frozen input artifact does not match {fingerprint_key}: {artifact_path}"
                )
        if "evaluation_code_sha256" in frozen_inputs:
            if (
                _canonical_sha256(_evaluation_code_hashes())
                != frozen_inputs["evaluation_code_sha256"]
            ):
                raise FrozenProtocolError(
                    "The post-freeze evaluation code differs from the frozen fingerprint."
                )
        if "evaluation_settings_sha256" in frozen_inputs:
            settings = payload.get("frozen_evaluation_settings")
            if (
                _canonical_sha256(settings)
                != frozen_inputs["evaluation_settings_sha256"]
            ):
                raise FrozenProtocolError(
                    "The post-freeze evaluation settings differ from the frozen fingerprint."
                )
        if confirmatory_binding is not None and (
            frozen_inputs.get("confirmatory_protocol_binding_sha256")
            != _canonical_sha256(confirmatory_binding)
        ):
            raise FrozenProtocolError(
                "The confirmatory protocol binding differs from its frozen fingerprint."
            )

        accessed_at = datetime.now(timezone.utc).isoformat()
        ledger_path = self._resolved_ledger_path(freeze_path)
        reservation = {
            "schema_version": "final-test-access-ledger-v2",
            "protocol_version": PROTOCOL_VERSION,
            "status": "FINAL_TEST_ACCESS_RESERVED",
            "freeze_file": freeze_path.name,
            "freeze_file_path_semantics": "relative_to_published_model_artifact_directory",
            "ledger_file": str(ledger_path.resolve()),
            "access_limit": self._access_limit,
            "access_count": 1,
            "reserved_at": accessed_at,
            "accessed_at": accessed_at,
            "evaluation_completed_at": "",
            "freeze_sha256": _sha256(freeze_path),
            "feature_mart_sha256": required_fingerprints["feature_mart_sha256"],
            "final_feature_contract_sha256": required_fingerprints[
                "final_feature_contract_sha256"
            ],
            "episode_semantics_remediation_audit_sha256": required_fingerprints[
                "episode_semantics_remediation_audit_sha256"
            ],
            "episode_semantics_remediation_summary_sha256": (
                required_fingerprints[
                    "episode_semantics_remediation_summary_sha256"
                ]
            ),
            "fitted_transformed_feature_audit_sha256": required_fingerprints[
                "fitted_transformed_feature_audit_sha256"
            ],
            "fitted_transformed_feature_contract_sha256": required_fingerprints[
                "fitted_transformed_feature_contract_sha256"
            ],
            "split_manifest_sha256": required_fingerprints["split_manifest_sha256"],
            "resolved_ml_config_sha256": required_fingerprints[
                "resolved_ml_config_sha256"
            ],
            "input_fingerprint_sha256": required_fingerprints[
                "input_fingerprint_sha256"
            ],
            "final_test_index_sha256": _index_sha256(self._indices),
            "reservation_semantics": (
                "Created atomically before final-test indices or labels are exposed; any existing "
                "ledger blocks a second access, including after a failed evaluation."
            ),
        }
        if confirmatory_binding is not None:
            reservation["confirmatory_scenario_id"] = confirmatory_binding[
                "scenario_id"
            ]
            reservation["confirmatory_protocol_binding_sha256"] = _canonical_sha256(
                confirmatory_binding
            )
        try:
            _atomic_create_json(ledger_path, reservation)
        except FileExistsError as exc:
            raise FrozenProtocolError(
                f"The untouched final-test interval has already been reserved or accessed: {ledger_path}"
            ) from exc
        self._access_count = 1
        self._accessed_at = accessed_at
        self._reservation_created = True
        return self._indices.copy()

    def mark_complete(self, freeze_path: str | Path) -> dict[str, object]:
        """Durably mark the already-reserved single evaluation complete."""

        freeze_path = Path(freeze_path)
        if not self._reservation_created or self._access_count != 1:
            raise FrozenProtocolError(
                "Final-test access must be reserved before completion can be recorded."
            )
        ledger_path = self._resolved_ledger_path(freeze_path)
        record = _read_access_ledger(ledger_path)
        if record.get("status") != "FINAL_TEST_ACCESS_RESERVED":
            raise FrozenProtocolError(
                "The final-test access reservation is not in a completable state."
            )
        if record.get("freeze_sha256") != _sha256(freeze_path):
            raise FrozenProtocolError(
                "The final-test access reservation does not match the frozen policy."
            )
        record["status"] = "FINAL_TEST_EVALUATED_ONCE"
        record["evaluation_completed_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_replace_json(ledger_path, record)
        return dict(record)

    def audit_record(self, freeze_path: str | Path) -> dict[str, object]:
        freeze_path = Path(freeze_path)
        ledger_path = self._resolved_ledger_path(freeze_path)
        if not ledger_path.is_file():
            return {
                "schema_version": "final-test-access-ledger-v2",
                "protocol_version": PROTOCOL_VERSION,
                "freeze_file": freeze_path.name,
                "freeze_file_path_semantics": "relative_to_published_model_artifact_directory",
                "ledger_file": str(ledger_path.resolve()),
                "freeze_sha256": _sha256(freeze_path),
                "access_limit": self._access_limit,
                "access_count": 0,
                "accessed_at": "",
                "evaluation_completed_at": "",
                "status": "NOT_EVALUATED",
            }
        return _read_access_ledger(ledger_path)


def temporal_protocol_split(
    df: pd.DataFrame,
    config: MLConfig,
    *,
    final_test_ledger_path: str | Path | None = None,
) -> ProtocolSplit:
    """Create development, calibration, embargo, and final-test partitions."""

    required = {"claim_date", config.target_col, config.stable_id_col}
    missing = sorted(required - set(df.columns))
    if missing:
        raise FrozenProtocolError(
            f"Frozen temporal protocol requires columns: {missing}"
        )
    dates = pd.to_datetime(df["claim_date"], errors="coerce").dt.normalize()
    if dates.isna().any():
        raise FrozenProtocolError(
            "Frozen temporal protocol forbids missing or invalid claim_date values."
        )
    if df[config.stable_id_col].astype(str).duplicated().any():
        raise FrozenProtocolError(
            f"{config.stable_id_col} must be unique for deterministic ranking."
        )

    unique_dates = np.sort(dates.unique())
    if len(unique_dates) < max(12, config.outer_folds + config.inner_folds + 4):
        raise FrozenProtocolError(
            "Too few unique claim dates for nested temporal CV and two embargoes."
        )
    n_final_dates = max(
        1, int(np.ceil(len(unique_dates) * float(config.final_test_fraction)))
    )
    final_dates = unique_dates[-n_final_dates:]
    final_start = pd.Timestamp(final_dates[0])
    embargo = pd.Timedelta(days=int(config.embargo_days))

    calibration_candidates = unique_dates[
        unique_dates < np.datetime64(final_start - embargo)
    ]
    if len(calibration_candidates) < 2:
        raise FrozenProtocolError(
            "No calibration interval remains before the final-test embargo."
        )
    n_calibration_dates = max(
        1,
        int(np.ceil(len(calibration_candidates) * float(config.calibration_fraction))),
    )
    calibration_dates = calibration_candidates[-n_calibration_dates:]
    calibration_start = pd.Timestamp(calibration_dates[0])
    calibration_end = pd.Timestamp(calibration_dates[-1])
    train_cutoff = calibration_start - embargo

    train_mask = dates < train_cutoff
    calibration_mask = dates.isin(calibration_dates)
    final_mask = dates.isin(final_dates)
    assigned = train_mask | calibration_mask | final_mask

    if config.provider_guard_mode == "drop_overlap":
        raise FrozenProtocolError(
            "The frozen temporal protocol forbids transductive drop_overlap: "
            "final-period provider identities must remain sealed until the "
            "durable post-freeze access reservation."
        )
    provider_audit = _development_overlap_audit(
        df,
        train_mask,
        calibration_mask,
    )

    train_idx = df.index[train_mask].to_numpy(dtype=int)
    calibration_idx = df.index[calibration_mask].to_numpy(dtype=int)
    final_idx = df.index[final_mask].to_numpy(dtype=int)
    excluded_idx = df.index[~assigned].to_numpy(dtype=int)
    # The final-test labels stay sealed here.  Class-support validation for the
    # final interval occurs only after FinalTestVault.open().
    for name, indices in [("train", train_idx), ("calibration", calibration_idx)]:
        labels = (
            pd.to_numeric(df.loc[indices, config.target_col], errors="coerce")
            .fillna(0)
            .astype(int)
        )
        if len(indices) == 0 or labels.nunique() < 2:
            raise FrozenProtocolError(
                f"{name} partition must contain both target classes."
            )

    return ProtocolSplit(
        train_idx=train_idx,
        calibration_idx=calibration_idx,
        excluded_idx=excluded_idx,
        final_test_vault=FinalTestVault(
            final_idx,
            access_limit=config.final_test_access_limit,
            ledger_path=final_test_ledger_path,
        ),
        final_test_rows=int(len(final_idx)),
        final_test_index_sha256=_index_sha256(final_idx),
        final_test_partition_summary=_partition_summary(
            df,
            final_idx,
            config,
            include_labels=False,
        ),
        train_end=dates.loc[train_idx].max().strftime("%Y-%m-%d"),
        calibration_start=calibration_start.strftime("%Y-%m-%d"),
        calibration_end=calibration_end.strftime("%Y-%m-%d"),
        final_test_start=final_start.strftime("%Y-%m-%d"),
        final_test_end=pd.Timestamp(final_dates[-1]).strftime("%Y-%m-%d"),
        provider_audit=provider_audit,
    )


def run_frozen_temporal_experiment(
    feature_mart_csv: str | Path,
    output_dir: str | Path,
    *,
    df: pd.DataFrame,
    config: MLConfig,
    model_list: list[str],
    skipped_models: list[dict[str, str]],
    final_test_ledger_path: str | Path | None = None,
    confirmatory_protocol_binding: dict[str, object] | None = None,
    feature_contract: dict[str, object] | None = None,
    pre_final_access_validator: Callable[[], None] | None = None,
) -> dict[str, object]:
    """Run the complete v12 protocol and write auditable artifacts."""

    if config.protocol_version != PROTOCOL_VERSION:
        raise FrozenProtocolError(f"Expected protocol_version={PROTOCOL_VERSION!r}.")
    confirmatory_binding = _validated_confirmatory_protocol_binding(
        confirmatory_protocol_binding
    )
    required_evaluation_labels = {"fraud_type_label", "fraud_subtype_label"}
    missing_evaluation_labels = sorted(required_evaluation_labels - set(df.columns))
    if missing_evaluation_labels:
        raise FrozenProtocolError(
            "Frozen temporal evaluation requires non-predictive mechanism and subtype metadata; "
            f"missing columns: {missing_evaluation_labels}"
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_contract = feature_contract or validate_feature_contract_for_training(
        feature_mart_csv,
        frame=df,
        target_col=config.target_col,
    )
    feature_contract_artifacts = _copy_feature_contract_artifacts(
        Path(feature_mart_csv).parent,
        output_dir,
    )
    copied_feature_contract = json.loads(
        (output_dir / "final_feature_contract_audit.json").read_text(
            encoding="utf-8"
        )
    )
    if copied_feature_contract != feature_contract:
        raise FrozenProtocolError(
            "The feature contract supplied to modeling differs from the "
            "hash-bound contract copied into the model artifacts."
        )
    durable_ledger_path = (
        Path(final_test_ledger_path)
        if final_test_ledger_path is not None
        else output_dir / "final_test_access_ledger.json"
    )
    if durable_ledger_path.exists():
        raise FrozenProtocolError(
            "A durable final-test access reservation already exists; refusing to rerun or overwrite "
            f"the final evaluation: {durable_ledger_path}"
        )
    k_values = _k_values_with_one_percent(config.top_k_values)
    split = temporal_protocol_split(
        df,
        config,
        final_test_ledger_path=durable_ledger_path,
    )
    train_source = df.loc[split.train_idx].reset_index(drop=True)
    _require_positive_evaluation_label_coverage(
        train_source,
        pd.to_numeric(train_source[config.target_col], errors="coerce")
        .fillna(0)
        .astype(int),
        scope="development partition",
    )
    eligibility_gates = _enforce_development_minimums(df, train_source, config)
    _write_split_artifacts(
        output_dir,
        df,
        split,
        config,
        eligibility_gates=eligibility_gates,
    )

    feature_cols = [
        str(value) for value in feature_contract["final_model_features"]
    ]
    X_train = prepare_features(train_source, feature_cols)
    y_train = (
        pd.to_numeric(train_source[config.target_col], errors="coerce")
        .fillna(0)
        .astype(int)
    )
    X_train, feature_cols, identity_guard = _apply_identity_feature_guard(
        train_source,
        X_train,
        feature_cols,
        config,
    )
    # Enforce the dense-allocation ceiling for every required candidate before
    # the first nested-CV fit.  This prevents a late OOM from silently turning
    # the required model list into a de facto subset.
    candidate_preprocessing_plans = {
        model_name: preprocessing_plan(
            get_model(model_name, random_seed=config.random_seed),
            X_train,
        )
        for model_name in model_list
    }
    preprocessing_plans_path = output_dir / "preprocessing_plans.json"
    _write_json(
        preprocessing_plans_path,
        {
            "candidate_models": candidate_preprocessing_plans,
            "all_candidate_guards_passed": all(
                plan["guard_status"] == "PASS"
                for plan in candidate_preprocessing_plans.values()
            ),
        },
    )
    train_frame = train_source.copy()
    train_frame["_source_index"] = split.train_idx
    amount_train = _amounts(df.loc[split.train_idx]).reset_index(drop=True)
    stable_train = (
        df.loc[split.train_idx, config.stable_id_col].astype(str).reset_index(drop=True)
    )
    group_col = config.group_col if config.provider_guard_mode == "drop_overlap" else ""
    outer_folds = _strict_temporal_folds(
        train_frame,
        target_col=config.target_col,
        n_output=config.outer_folds,
        history_blocks=config.inner_folds + 1,
        embargo_days=config.embargo_days,
        group_col=group_col,
    )
    fold_metrics, inner_trials, outer_predictions = _nested_development_evaluation(
        train_frame,
        X_train,
        y_train,
        amount_train,
        stable_train,
        model_list,
        outer_folds,
        config,
        group_col=group_col,
    )
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    inner_trials.to_csv(output_dir / "inner_cv_trials.csv", index=False)
    validate_selection_metric_frame(
        inner_trials,
        config.cv_objective,
        value_column="value",
        evaluation_scope="development_nested_inner_temporal_cv",
        originating_config="MLConfig.cv_objective",
        requested_objective=config.cv_objective,
    )
    outer_predictions.to_csv(output_dir / "outer_fold_predictions.csv", index=False)
    nested_summary = _nested_summary(fold_metrics, config.selection_objective)
    nested_summary.to_csv(output_dir / "nested_cv_summary.csv", index=False)
    nested_summary.to_csv(output_dir / "model_comparison.csv", index=False)
    best_name = str(nested_summary.iloc[0]["model"])
    selection_metric = str(nested_summary.iloc[0]["selection_metric"])
    selection_metric_unit = str(nested_summary.iloc[0]["selection_metric_unit"])
    best_development_value = float(nested_summary.iloc[0]["selection_mean"])

    final_inner_folds = _strict_temporal_folds(
        train_frame,
        target_col=config.target_col,
        n_output=config.inner_folds,
        history_blocks=1,
        embargo_days=config.embargo_days,
        group_col=group_col,
    )
    search = run_hyperparameter_search(
        best_name,
        X_train,
        y_train,
        fraud_amounts=amount_train,
        n_trials=config.inner_trials,
        inner_folds=config.inner_folds,
        random_seed=config.random_seed + 10_000,
        objective=config.cv_objective,
        folds=[
            (
                np.asarray(fold["train_idx"], dtype=int),
                np.asarray(fold["test_idx"], dtype=int),
                fold,
            )
            for fold in final_inner_folds
        ],
        stable_ids=stable_train,
    )
    final_search_rows = pd.DataFrame(
        [
            {
                "model": best_name,
                "search_scope": "full_development_inner_temporal_cv",
                **row,
            }
            for row in search.trials
        ]
    )
    final_search_rows.to_csv(
        output_dir / "final_model_inner_cv_trials.csv", index=False
    )
    validate_selection_metric_frame(
        final_search_rows,
        config.cv_objective,
        value_column="value",
        evaluation_scope="full_development_inner_temporal_cv",
        originating_config="MLConfig.cv_objective",
        requested_objective=config.cv_objective,
    )
    selected_params = {
        key: value for key, value in search.best_params.items() if value is not None
    }
    final_model = make_tabular_pipeline(
        get_model(best_name, random_seed=config.random_seed), X_train
    )
    if selected_params:
        final_model.set_params(**selected_params)
    final_model.fit(X_train, y_train)
    transformed_feature_artifacts = _write_fitted_transformed_feature_audit(
        final_model,
        feature_cols,
        output_dir,
    )

    unseen_challenge = unseen_fraud_type_challenge(
        train_frame,
        X_train,
        development_fold=outer_folds[-1],
        model_name=best_name,
        selected_params=selected_params,
        target_col=config.target_col,
        stable_id_col=config.stable_id_col,
        random_seed=config.random_seed,
    )
    unseen_challenge.to_csv(output_dir / "challenge_unseen_fraud_type.csv", index=False)
    shifted_challenge, shift_specification = shifted_distribution_challenge(
        train_frame,
        X_train,
        development_fold=outer_folds[-1],
        model_name=best_name,
        selected_params=selected_params,
        target_col=config.target_col,
        stable_id_col=config.stable_id_col,
        random_seed=config.random_seed,
    )
    shifted_challenge.to_csv(
        output_dir / "challenge_shifted_distribution.csv", index=False
    )
    _write_json(output_dir / "challenge_shift_specification.json", shift_specification)

    simple_comparator = AuditableRuleComparator().fit(X_train)
    simple_specification = simple_comparator.audit_specification()
    simple_specification["fit_scope"] = "development_partition_without_target_labels"
    _write_json(output_dir / "simple_rule_comparator.json", simple_specification)

    X_calibration = prepare_features(df.loc[split.calibration_idx], feature_cols)
    y_calibration = (
        pd.to_numeric(df.loc[split.calibration_idx, config.target_col], errors="coerce")
        .fillna(0)
        .astype(int)
    )
    raw_calibration_scores = final_model.predict_proba(X_calibration)[:, 1]
    calibrator, calibration_status, calibration_reason = _fit_calibrator(
        raw_calibration_scores,
        y_calibration,
        config,
    )
    calibrated_calibration_scores = _apply_calibrator(
        calibrator, raw_calibration_scores
    )
    calibration_amounts = _amounts(df.loc[split.calibration_idx]).to_numpy()
    calibration_ids = (
        df.loc[split.calibration_idx, config.stable_id_col].astype(str).to_numpy()
    )
    threshold_table, operational_threshold = _freeze_thresholds(
        y_calibration.to_numpy(),
        calibrated_calibration_scores,
        calibration_amounts,
        calibration_ids,
        config,
    )
    threshold_table.to_csv(
        output_dir / "calibration_threshold_candidates.csv", index=False
    )
    pd.DataFrame(
        {
            "row_index": split.calibration_idx,
            config.stable_id_col: calibration_ids,
            "y_true": y_calibration.to_numpy(),
            "raw_score": raw_calibration_scores,
            "calibrated_score": calibrated_calibration_scores,
            "calibration_status": calibration_status,
        }
    ).to_csv(output_dir / "calibration_fit_scores.csv", index=False)
    simple_calibration_scores = simple_comparator.predict_proba(X_calibration)[:, 1]
    simple_threshold_table, simple_operational_threshold = _freeze_thresholds(
        y_calibration.to_numpy(),
        simple_calibration_scores,
        calibration_amounts,
        calibration_ids,
        config,
    )
    simple_threshold_table.to_csv(
        output_dir / "simple_rule_calibration_threshold_candidates.csv", index=False
    )

    frozen_model_path = output_dir / "frozen_model.pkl"
    with open(frozen_model_path, "wb") as handle:
        pickle.dump(final_model, handle)
    frozen_calibrator_path = output_dir / "frozen_calibrator.pkl"
    with open(frozen_calibrator_path, "wb") as handle:
        pickle.dump(calibrator, handle)
    frozen_features_path = output_dir / "frozen_feature_list.json"
    _write_json(
        frozen_features_path,
        {
            "feature_count": len(feature_cols),
            "features": list(feature_cols),
            "preprocessing": final_model.preprocessing_plan_,
            "entity_identity_guard": identity_guard,
        },
    )
    amount_blind_features = [
        feature for feature in feature_cols if not _is_financial_feature(feature)
    ]
    if not amount_blind_features:
        raise FrozenProtocolError(
            "Amount-blind diagnostic has no non-financial features available."
        )
    amount_blind_model = make_tabular_pipeline(
        get_model(best_name, random_seed=config.random_seed + 20_000),
        X_train[amount_blind_features],
    )
    if selected_params:
        amount_blind_model.set_params(**selected_params)
    amount_blind_model.fit(X_train[amount_blind_features], y_train)
    amount_blind_calibration_raw = amount_blind_model.predict_proba(
        X_calibration[amount_blind_features]
    )[:, 1]
    (
        amount_blind_calibrator,
        amount_blind_calibration_status,
        amount_blind_calibration_reason,
    ) = _fit_calibrator(
        amount_blind_calibration_raw,
        y_calibration,
        config,
    )
    amount_blind_model_path = output_dir / "frozen_amount_blind_model.pkl"
    with open(amount_blind_model_path, "wb") as handle:
        pickle.dump(amount_blind_model, handle)
    amount_blind_calibrator_path = output_dir / "frozen_amount_blind_calibrator.pkl"
    with open(amount_blind_calibrator_path, "wb") as handle:
        pickle.dump(amount_blind_calibrator, handle)
    amount_blind_features_path = output_dir / "frozen_amount_blind_feature_list.json"
    _write_json(
        amount_blind_features_path,
        {
            "feature_count": len(amount_blind_features),
            "features": amount_blind_features,
            "excluded_financial_features": sorted(
                set(feature_cols) - set(amount_blind_features)
            ),
            "model_family_fixed_from_primary_development_selection": best_name,
            "used_for_primary_model_selection": False,
        },
    )
    preprocessing_plans_payload = {
        "candidate_models": candidate_preprocessing_plans,
        "selected_model": final_model.preprocessing_plan_,
        "amount_blind_model": amount_blind_model.preprocessing_plan_,
        "all_candidate_guards_passed": all(
            plan["guard_status"] == "PASS"
            for plan in candidate_preprocessing_plans.values()
        ),
    }
    _write_json(preprocessing_plans_path, preprocessing_plans_payload)

    if config.ablation_enabled:
        ablation_folds = outer_folds[
            -min(config.ablation_outer_folds, len(outer_folds)) :
        ]
        ablation = run_temporal_feature_ablation(
            train_frame,
            frozen_feature_columns=feature_cols,
            model_name=best_name,
            folds=ablation_folds,
            selected_params=selected_params,
            target_col=config.target_col,
            stable_id_col=config.stable_id_col,
            random_seed=config.random_seed,
        )
    else:
        ablation_folds = []
        ablation = pd.DataFrame(
            [
                {
                    "status": "DISABLED_BY_CONFIG",
                    "evaluation_scope": "development_only",
                    "model": best_name,
                }
            ]
        )
    ablation_path = output_dir / "ablation_metrics.csv"
    ablation_summary_path = output_dir / "ablation_delta_vs_baseline.csv"
    ablation.to_csv(ablation_path, index=False)
    if config.ablation_enabled:
        ablation_summary = _ablation_summary(
            ablation, config.selection_objective
        )
    else:
        ablation_summary = pd.DataFrame(
            [
                {
                    "status": "DISABLED_BY_CONFIG",
                    "selection_metric": config.selection_objective,
                    "selection_metric_unit": metric_unit(
                        config.selection_objective
                    ),
                    "evaluation_scope": "development_temporal_outer_folds",
                }
            ]
        )
    ablation_summary.to_csv(ablation_summary_path, index=False)
    ablation_plan = {
        "declared_before_final_test_access": True,
        "executed_before_final_test_access": True,
        "enabled": bool(config.ablation_enabled),
        "experiments": list(ABLATION_EXPERIMENTS),
        "feature_groups": {
            key: list(values) for key, values in sorted(FEATURE_GROUPS.items())
        },
        "evaluation_scope": "development_temporal_outer_folds",
        "outer_fold_count": int(len(ablation_folds)),
        "outer_fold_ids": [int(fold["fold_id"]) for fold in ablation_folds],
        "model_family_fixed_from_development_selection": best_name,
        "selected_hyperparameters": selected_params,
        "selection_metric": config.selection_objective,
        "selection_metric_unit": metric_unit(config.selection_objective),
        "amount_only_condition_declared": "only_amount" in ABLATION_EXPERIMENTS,
        "metrics_sha256": _sha256(ablation_path),
        "summary_sha256": _sha256(ablation_summary_path),
    }

    resolved_config = config.to_dict()
    resolved_config_path = output_dir / "resolved_ml_config.json"
    _write_json(resolved_config_path, resolved_config)
    evaluation_code_hashes = _evaluation_code_hashes()
    evaluation_settings = {
        "random_seed": int(config.random_seed),
        "top_k_values": k_values,
        "stable_tie_breaker": config.stable_id_col,
        "threshold_strategy": config.threshold_strategy,
        "operational_threshold": operational_threshold,
        "threshold_candidates": threshold_table["threshold_strategy"]
        .astype(str)
        .tolist(),
        "calibration_method": config.calibration_method,
        "permutation_repeats": int(config.permutation_repeats),
        "bootstrap_iterations": 200,
        "bootstrap_alpha": 0.05,
        "paired_bootstrap_iterations": 200,
        "calibration_curve_bins": 10,
        "final_test_access_limit": int(config.final_test_access_limit),
        "ablation_plan": ablation_plan,
        "per_mechanism_taxonomy": {
            "mechanisms": list(CANONICAL_FRAUD_MECHANISMS),
            "subtypes_by_mechanism": {
                key: list(values)
                for key, values in CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM.items()
            },
            "absent_final_categories_emit_explicit_skip_rows": True,
        },
    }
    if confirmatory_binding is not None:
        evaluation_settings["confirmatory_protocol_binding_sha256"] = _canonical_sha256(
            confirmatory_binding
        )

    feature_mart_hash = _sha256(Path(feature_mart_csv))
    split_manifest_hash = _sha256(output_dir / "split_manifest.json")
    resolved_config_hash = _sha256(resolved_config_path)
    frozen_input_fingerprints = {
        "feature_mart_sha256": feature_mart_hash,
        "split_manifest_sha256": split_manifest_hash,
        "resolved_ml_config_sha256": resolved_config_hash,
        "fold_metrics_sha256": _sha256(output_dir / "fold_metrics.csv"),
        "inner_cv_trials_sha256": _sha256(output_dir / "inner_cv_trials.csv"),
        "final_model_inner_cv_trials_sha256": _sha256(
            output_dir / "final_model_inner_cv_trials.csv"
        ),
        "nested_cv_summary_sha256": _sha256(output_dir / "nested_cv_summary.csv"),
        "frozen_model_sha256": _sha256(frozen_model_path),
        "frozen_calibrator_sha256": _sha256(frozen_calibrator_path),
        "frozen_feature_list_sha256": _sha256(frozen_features_path),
        "preprocessing_plans_sha256": _sha256(preprocessing_plans_path),
        "ablation_metrics_sha256": _sha256(ablation_path),
        "evaluation_code_sha256": _canonical_sha256(evaluation_code_hashes),
        "evaluation_settings_sha256": _canonical_sha256(evaluation_settings),
        **feature_contract_artifacts,
        **transformed_feature_artifacts,
    }
    if confirmatory_binding is not None:
        frozen_input_fingerprints["confirmatory_protocol_binding_sha256"] = (
            _canonical_sha256(confirmatory_binding)
        )

    if pre_final_access_validator is not None:
        pre_final_access_validator()
    freeze_payload = {
        "protocol_version": PROTOCOL_VERSION,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "feature_mart": str(Path(feature_mart_csv).resolve()),
        "feature_mart_sha256": feature_mart_hash,
        "feature_contract_status": feature_contract.get("status"),
        "feature_contract_policy_id": feature_contract.get("policy_id"),
        **feature_contract_artifacts,
        **transformed_feature_artifacts,
        "split_manifest_sha256": split_manifest_hash,
        "resolved_ml_config": resolved_config,
        "resolved_ml_config_sha256": resolved_config_hash,
        "input_fingerprints": frozen_input_fingerprints,
        "input_fingerprint_sha256": _canonical_sha256(frozen_input_fingerprints),
        "fold_metrics_sha256": frozen_input_fingerprints["fold_metrics_sha256"],
        "nested_cv_summary_sha256": frozen_input_fingerprints[
            "nested_cv_summary_sha256"
        ],
        "selected_model": best_name,
        "selection_metric": selection_metric,
        "selection_metric_unit": selection_metric_unit,
        "selection_value_development_nested_cv": best_development_value,
        "selected_hyperparameters": selected_params,
        "frozen_model_sha256": _sha256(frozen_model_path),
        "frozen_calibrator_sha256": _sha256(frozen_calibrator_path),
        "frozen_feature_list_sha256": _sha256(frozen_features_path),
        "preprocessing_plans_sha256": _sha256(preprocessing_plans_path),
        "preprocessing_plans": preprocessing_plans_payload,
        "amount_blind_model_sha256": _sha256(amount_blind_model_path),
        "amount_blind_calibrator_sha256": _sha256(amount_blind_calibrator_path),
        "amount_blind_feature_list_sha256": _sha256(amount_blind_features_path),
        "amount_blind_calibration_status": amount_blind_calibration_status,
        "amount_blind_calibration_reason": amount_blind_calibration_reason,
        "calibration_fit_scores_sha256": _sha256(
            output_dir / "calibration_fit_scores.csv"
        ),
        "threshold_fit_candidates_sha256": _sha256(
            output_dir / "calibration_threshold_candidates.csv"
        ),
        "calibration_method": config.calibration_method,
        "calibration_status": calibration_status,
        "calibration_reason": calibration_reason,
        "threshold_strategy": config.threshold_strategy,
        "operational_threshold": operational_threshold,
        "simple_comparator_specification_sha256": _sha256(
            output_dir / "simple_rule_comparator.json"
        ),
        "simple_comparator_operational_threshold": simple_operational_threshold,
        "unseen_fraud_type_challenge_sha256": _sha256(
            output_dir / "challenge_unseen_fraud_type.csv"
        ),
        "shifted_distribution_challenge_sha256": _sha256(
            output_dir / "challenge_shifted_distribution.csv"
        ),
        "top_k_values": k_values,
        "stable_tie_breaker": config.stable_id_col,
        "provider_guard": _provider_guard_specification(config),
        "eligibility_gates": eligibility_gates,
        "final_test_start": split.final_test_start,
        "final_test_end": split.final_test_end,
        "final_test_rows": split.final_test_rows,
        "final_test_labels_examined_before_freeze": False,
        "frozen_evaluation_code_sha256": evaluation_code_hashes,
        "frozen_evaluation_settings": evaluation_settings,
        "declared_ablation_plan": ablation_plan,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "dependency_versions": _dependency_versions(model_list),
        "selected_preprocessing_plan": final_model.preprocessing_plan_,
    }
    if confirmatory_binding is not None:
        freeze_payload["confirmatory_protocol_binding"] = confirmatory_binding
    freeze_path = output_dir / "frozen_policy.json"
    _write_json(freeze_path, freeze_payload)

    if pre_final_access_validator is not None:
        pre_final_access_validator()
    final_idx = split.final_test_vault.open(freeze_path)
    _write_opened_split_assignments(
        output_dir,
        df,
        split,
        final_idx,
        config,
    )
    X_final = prepare_features(df.loc[final_idx], feature_cols)
    y_final = (
        pd.to_numeric(df.loc[final_idx, config.target_col], errors="coerce")
        .fillna(0)
        .astype(int)
    )
    _require_positive_evaluation_label_coverage(
        df.loc[final_idx],
        y_final,
        scope="opened final temporal interval",
    )
    if y_final.nunique() < 2:
        raise FrozenProtocolError("Final-test evaluation requires both target classes.")
    _write_final_partition_evidence(output_dir, df, final_idx, config)
    raw_final_scores = final_model.predict_proba(X_final)[:, 1]
    final_scores = _apply_calibrator(calibrator, raw_final_scores)
    amount_blind_raw_final_scores = amount_blind_model.predict_proba(
        X_final[amount_blind_features]
    )[:, 1]
    amount_blind_final_scores = _apply_calibrator(
        amount_blind_calibrator, amount_blind_raw_final_scores
    )
    simple_final_scores = simple_comparator.predict_proba(X_final)[:, 1]
    final_amounts = _amounts(df.loc[final_idx])
    final_ids = df.loc[final_idx, config.stable_id_col].astype(str)
    final_metrics, final_topk = evaluate_scores(
        y_final,
        final_scores,
        final_amounts,
        k_values,
        stable_ids=final_ids,
    )
    final_metrics.update(
        {
            "model": best_name,
            "evaluation_scope": "untouched_final_temporal_interval",
            "selection_source": "development_nested_temporal_cv",
            "calibration_source": "pre_final_calibration_interval",
            "threshold_source": "pre_final_calibration_interval",
            "operational_threshold": operational_threshold,
            "calibration_status": calibration_status,
        }
    )
    metrics_df = pd.DataFrame([final_metrics])
    metrics_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    final_topk.insert(0, "model", best_name)
    final_topk["evaluation_scope"] = "untouched_final_temporal_interval"
    final_topk["tie_breaker"] = config.stable_id_col
    final_topk.to_csv(output_dir / "top_k_metrics.csv", index=False)

    simple_metrics, simple_topk = evaluate_scores(
        y_final,
        simple_final_scores,
        final_amounts,
        k_values,
        stable_ids=final_ids,
    )
    simple_metrics.update(
        {
            "model": "AuditableRuleComparator",
            "evaluation_scope": "untouched_final_temporal_interval",
            "selection_source": "predeclared_label_free_comparator",
            "operational_threshold": simple_operational_threshold,
        }
    )
    pd.DataFrame([simple_metrics]).to_csv(
        output_dir / "simple_rule_metrics.csv", index=False
    )
    simple_topk.insert(0, "model", "AuditableRuleComparator")
    simple_topk["evaluation_scope"] = "untouched_final_temporal_interval"
    simple_topk["tie_breaker"] = config.stable_id_col
    simple_topk.to_csv(output_dir / "simple_rule_top_k_metrics.csv", index=False)
    pd.concat(
        [metrics_df, pd.DataFrame([simple_metrics])], ignore_index=True, sort=False
    ).to_csv(output_dir / "final_selected_vs_simple_comparator.csv", index=False)
    pd.DataFrame(
        {
            "row_index": final_idx,
            config.stable_id_col: final_ids.to_numpy(),
            "y_true": y_final.to_numpy(),
            "simple_rule_score": simple_final_scores,
        }
    ).to_csv(output_dir / "simple_rule_predictions.csv", index=False)
    _selected_vs_comparator_tests(
        y_final,
        final_scores,
        simple_final_scores,
        operational_threshold,
        simple_operational_threshold,
        config.random_seed,
    ).to_csv(output_dir / "statistical_tests.csv", index=False)
    amount_blind_metrics, amount_blind_topk = evaluate_scores(
        y_final,
        amount_blind_final_scores,
        final_amounts,
        k_values,
        stable_ids=final_ids,
    )
    amount_blind_metrics.update(
        {
            "model": best_name,
            "evaluation": "amount_blind_same_family_same_hyperparameters",
            "evaluation_scope": "untouched_final_temporal_interval",
            "calibration_status": amount_blind_calibration_status,
            "used_for_model_selection": False,
        }
    )
    pd.DataFrame([amount_blind_metrics]).to_csv(
        output_dir / "amount_blind_metrics.csv", index=False
    )
    amount_blind_topk.insert(0, "model", best_name)
    amount_blind_topk["evaluation"] = "amount_blind_same_family_same_hyperparameters"
    amount_blind_topk.to_csv(output_dir / "amount_blind_top_k_metrics.csv", index=False)
    _amount_matched_evaluation(
        df.loc[final_idx],
        y_final,
        final_scores,
        final_amounts,
        final_ids,
        k_values,
    ).to_csv(output_dir / "amount_matched_metrics.csv", index=False)
    per_mechanism_path = output_dir / "per_mechanism_metrics.csv"
    _per_mechanism_metrics(
        df.loc[final_idx],
        y_final,
        final_scores,
        final_amounts,
        final_ids,
        k_values,
    ).to_csv(per_mechanism_path, index=False)

    calibrated_score_frame = pd.DataFrame(
        {
            "row_index": final_idx,
            config.stable_id_col: final_ids.to_numpy(),
            "y_true": y_final.to_numpy(),
            "raw_score": raw_final_scores,
            "score": final_scores,
            "calibration_status": calibration_status,
        }
    )
    calibrated_score_frame.to_csv(output_dir / "calibrated_scores.csv", index=False)
    calibration_final = calibration_metrics(y_final, final_scores)
    calibration_final.update(
        {
            "model": best_name,
            "calibration_status": calibration_status,
            "calibration_reason": calibration_reason,
            "evaluation_scope": "untouched_final_temporal_interval",
        }
    )
    pd.DataFrame([calibration_final]).to_csv(
        output_dir / "calibration_metrics.csv", index=False
    )
    _calibration_curve(y_final, final_scores).to_csv(
        output_dir / "calibration_curve.csv", index=False
    )
    _evaluate_frozen_thresholds(
        y_final, final_scores, final_amounts, threshold_table
    ).to_csv(output_dir / "threshold_metrics.csv", index=False)
    _bootstrap_intervals(y_final, final_scores, final_ids, config.random_seed).to_csv(
        output_dir / "bootstrap_confidence_intervals.csv", index=False
    )

    if "provider_id" in df.columns:
        provider_top_k_metrics(
            df.loc[final_idx, "provider_id"],
            y_final,
            final_scores,
            final_amounts,
            k_values,
        ).to_csv(output_dir / "provider_top_k_metrics.csv", index=False)
    else:
        pd.DataFrame(columns=["k"]).to_csv(
            output_dir / "provider_top_k_metrics.csv", index=False
        )

    native_importance = model_feature_importance(final_model, feature_cols)
    native_importance.to_csv(output_dir / "model_feature_importance.csv", index=False)
    permutation = permutation_importance(
        final_model,
        X_final,
        y_final,
        metric_func=pr_auc,
        random_seed=config.random_seed,
        n_repeats=config.permutation_repeats,
        score_transform=lambda values: _apply_calibrator(calibrator, values),
        score_scale="frozen_calibrated_probability",
        baseline_metric_name="sklearn_average_precision_score",
    )
    permutation["method"] = "repeated_permutation_pr_auc_delta"
    permutation["evaluation_scope"] = "untouched_final_temporal_interval"
    permutation["calibration_status"] = calibration_status
    permutation["baseline_reconciles_with_final_pr_auc"] = np.isclose(
        pd.to_numeric(permutation["baseline_metric"], errors="coerce"),
        float(final_metrics["pr_auc"]),
        rtol=0.0,
        atol=1e-15,
    )
    if (
        permutation.empty
        or not permutation["baseline_reconciles_with_final_pr_auc"].all()
    ):
        raise FrozenProtocolError(
            "Permutation-importance baseline does not reconcile exactly with "
            "the calibrated final PR AUC."
        )
    permutation.to_csv(output_dir / "permutation_importance.csv", index=False)
    claims_explained, providers_explained = _local_explanations(
        final_model,
        X_train,
        X_final,
        df.loc[final_idx],
        final_scores,
        config,
    )
    claims_explained.to_csv(output_dir / "selected_claim_explanations.csv", index=False)
    providers_explained.to_csv(
        output_dir / "provider_risk_explanations.csv", index=False
    )

    shutil.copy2(frozen_model_path, output_dir / "best_model.pkl")
    (output_dir / "best_model_config.yaml").write_text(
        f"model: {json.dumps(best_name)}\nprotocol_version: {json.dumps(PROTOCOL_VERSION)}\n",
        encoding="utf-8",
    )
    manifest = {
        "experiment_id": f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol_version": PROTOCOL_VERSION,
        "feature_mart": str(feature_mart_csv),
        "feature_mart_hash": _sha256(Path(feature_mart_csv)),
        "feature_contract_status": feature_contract.get("status"),
        "feature_contract_policy_id": feature_contract.get("policy_id"),
        **feature_contract_artifacts,
        **transformed_feature_artifacts,
        "model_list": model_list,
        "skipped_models": skipped_models,
        "best_model": best_name,
        "best_metric_value": best_development_value,
        "selection_objective": config.selection_objective,
        "selection_metric": selection_metric,
        "selection_metric_unit": selection_metric_unit,
        "selected_hyperparameters": selected_params,
        "random_seed": config.random_seed,
        "feature_count": len(feature_cols),
        "experiment_mode": config.experiment_mode,
        "provider_guard_mode": config.provider_guard_mode,
        "provider_disjoint_partitions": config.provider_guard_mode == "drop_overlap",
        "eligibility_gates": eligibility_gates,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "dependency_versions": _dependency_versions(model_list),
        "freeze_sha256": _sha256(freeze_path),
        "inner_cv_trials_sha256": _sha256(output_dir / "inner_cv_trials.csv"),
        "final_model_inner_cv_trials_sha256": _sha256(
            output_dir / "final_model_inner_cv_trials.csv"
        ),
        "preprocessing_plans_sha256": _sha256(preprocessing_plans_path),
        "selected_preprocessing_plan": final_model.preprocessing_plan_,
        "final_test_access_count": 1,
        "final_test_evaluation_scope": "untouched_final_temporal_interval",
        "final_test_partition_evidence_sha256": _sha256(
            output_dir / "final_test_partition_evidence.json"
        ),
        "per_mechanism_metrics_sha256": _sha256(per_mechanism_path),
        "permutation_importance_sha256": _sha256(
            output_dir / "permutation_importance.csv"
        ),
        "permutation_importance_score_scale": (
            "frozen_calibrated_probability"
        ),
    }
    if confirmatory_binding is not None:
        manifest["confirmatory_protocol_binding"] = confirmatory_binding
        manifest["confirmatory_protocol_binding_sha256"] = _canonical_sha256(
            confirmatory_binding
        )
    completed_access = split.final_test_vault.mark_complete(freeze_path)
    access_mirror_path = output_dir / "final_test_access.json"
    _write_json(access_mirror_path, completed_access)
    manifest["final_test_access_sha256"] = _sha256(access_mirror_path)
    manifest["durable_final_test_ledger_sha256"] = _sha256(durable_ledger_path)
    manifest["durable_final_test_ledger_file"] = str(durable_ledger_path.resolve())
    _write_json(output_dir / "experiment_manifest.json", manifest)
    return manifest


def _nested_development_evaluation(
    frame: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    amounts: pd.Series,
    stable_ids: pd.Series,
    model_list: list[str],
    outer_folds: list[dict[str, object]],
    config: MLConfig,
    *,
    group_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, object]] = []
    trial_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for outer in outer_folds:
        outer_id = int(outer["fold_id"])
        train_idx = np.asarray(outer["train_idx"], dtype=int)
        validation_idx = np.asarray(outer["test_idx"], dtype=int)
        outer_train_frame = frame.loc[train_idx].reset_index(drop=True)
        inner_folds = _strict_temporal_folds(
            outer_train_frame,
            target_col=config.target_col,
            n_output=config.inner_folds,
            history_blocks=1,
            embargo_days=config.embargo_days,
            group_col=group_col,
        )
        for model_name in model_list:
            search = run_hyperparameter_search(
                model_name,
                X.loc[train_idx].reset_index(drop=True),
                y.loc[train_idx].reset_index(drop=True),
                fraud_amounts=amounts.loc[train_idx].reset_index(drop=True),
                n_trials=config.inner_trials,
                inner_folds=config.inner_folds,
                random_seed=config.random_seed + outer_id,
                objective=config.cv_objective,
                folds=[
                    (
                        np.asarray(fold["train_idx"], dtype=int),
                        np.asarray(fold["test_idx"], dtype=int),
                        fold,
                    )
                    for fold in inner_folds
                ],
                stable_ids=stable_ids.loc[train_idx].reset_index(drop=True),
            )
            for trial in search.trials:
                trial_rows.append(
                    {
                        "outer_fold": outer_id,
                        "model": model_name,
                        "search_scope": "outer_train_inner_temporal_cv",
                        **trial,
                    }
                )
            estimator = get_model(model_name, random_seed=config.random_seed + outer_id)
            model = make_tabular_pipeline(estimator, X.loc[train_idx])
            selected_params = {
                key: value
                for key, value in search.best_params.items()
                if value is not None
            }
            if selected_params:
                model.set_params(**selected_params)
            started = time.perf_counter()
            model.fit(X.loc[train_idx], y.loc[train_idx])
            runtime = time.perf_counter() - started
            scores = model.predict_proba(X.loc[validation_idx])[:, 1]
            metrics, topk = evaluate_scores(
                y.loc[validation_idx],
                scores,
                amounts.loc[validation_idx],
                _k_values_with_one_percent(config.top_k_values),
                stable_ids=stable_ids.loc[validation_idx],
            )
            metrics.update(
                {
                    "outer_fold": outer_id,
                    "model": model_name,
                    "best_params": json.dumps(
                        selected_params, ensure_ascii=False, sort_keys=True
                    ),
                    "inner_best_value": search.best_value,
                    "training_runtime_seconds": runtime,
                    "train_rows": int(len(train_idx)),
                    "validation_rows": int(len(validation_idx)),
                    "train_start_date": outer.get("train_start_date", ""),
                    "train_end_date": outer.get("train_end_date", ""),
                    "validation_start_date": outer.get("test_start_date", ""),
                    "validation_end_date": outer.get("test_end_date", ""),
                    "provider_train_validation_overlap": int(
                        outer.get("train_test_provider_overlap", 0)
                    ),
                    "patient_train_validation_overlap": int(
                        outer.get("train_test_patient_overlap", 0)
                    ),
                    "provider_disjoint_guard_applied": config.provider_guard_mode
                    == "drop_overlap",
                    "evaluation_scope": "development_nested_temporal_outer_fold",
                }
            )
            if not topk.empty:
                exact = topk.loc[
                    np.isclose(
                        pd.to_numeric(topk["k"], errors="coerce"),
                        0.01,
                        rtol=0.0,
                        atol=1e-12,
                    )
                ]
                if len(exact) != 1:
                    raise_metric_resolution_error(
                        config.selection_objective,
                        topk.columns,
                        evaluation_scope=(
                            "development_nested_temporal_outer_fold"
                        ),
                        originating_config="MLConfig.selection_objective",
                        reason=(
                            "exactly one generated k=0.01 top-k row is "
                            "required; nearest-budget substitution is forbidden"
                        ),
                    )
                nearest = exact.iloc[0]
                metrics["fraud_amount_recovered_at_1pct"] = float(
                    nearest["fraud_amount_recovered_at_k"]
                )
                metrics["precision_at_1pct"] = float(nearest["precision_at_k"])
            metric_rows.append(metrics)
            for local_position, score in zip(validation_idx, scores):
                source_index = int(frame.loc[local_position, "_source_index"])
                prediction_rows.append(
                    {
                        "fold_id": outer_id,
                        "development_row_index": int(local_position),
                        "source_row_index": source_index,
                        "claim_id": str(stable_ids.loc[local_position]),
                        "y_true": int(y.loc[local_position]),
                        "model_name": model_name,
                        "raw_score": float(score),
                        "calibrated_score": np.nan,
                        "calibration_status": "NOT_APPLIED_DURING_MODEL_SELECTION",
                        "selected_hyperparameters": json.dumps(
                            selected_params, ensure_ascii=False, sort_keys=True
                        ),
                        "evaluation_scope": "development_nested_temporal_outer_fold",
                    }
                )
    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(trial_rows),
        pd.DataFrame(prediction_rows),
    )


def _strict_temporal_folds(
    frame: pd.DataFrame,
    *,
    target_col: str,
    n_output: int,
    history_blocks: int,
    embargo_days: int,
    group_col: str,
) -> list[dict[str, object]]:
    work = frame.reset_index(drop=True).copy()
    folds = temporal_blocked_folds(
        work,
        n_folds=int(n_output) + int(history_blocks) + 1,
        group_col=group_col or None,
        embargo_days=embargo_days,
        target_col=target_col,
    )
    eligible = [
        fold
        for fold in folds
        if 0 < int(fold.get("train_positive", 0)) < int(fold.get("train_rows", 0))
        and 0 < int(fold.get("test_positive", 0)) < int(fold.get("test_rows", 0))
        and int(fold.get("outer_test_overlap", 0)) == 0
    ]
    if len(eligible) < int(n_output):
        raise FrozenProtocolError(
            f"Strict temporal CV requires {n_output} eligible folds; only {len(eligible)} were available."
        )
    selected = eligible[-int(n_output) :]
    result = []
    for fold_id, fold in enumerate(selected, start=1):
        payload = dict(fold)
        payload["fold_id"] = fold_id
        for entity, column in [("provider", "provider_id"), ("patient", "patient_id")]:
            overlap_key = f"train_test_{entity}_overlap"
            if column not in work.columns:
                payload[overlap_key] = 0
                payload[f"{entity}_column_available"] = 0
                continue
            train_entities = set(
                work.loc[np.asarray(payload["train_idx"], dtype=int), column].astype(
                    str
                )
            )
            test_entities = set(
                work.loc[np.asarray(payload["test_idx"], dtype=int), column].astype(str)
            )
            payload[overlap_key] = len(train_entities & test_entities)
            payload[f"{entity}_column_available"] = 1
        result.append(payload)
    return result


def _nested_summary(fold_metrics: pd.DataFrame, objective: str) -> pd.DataFrame:
    if fold_metrics.empty:
        raise FrozenProtocolError("Nested temporal CV produced no metrics.")
    metric = _selection_metric(fold_metrics, objective)
    summary = (
        fold_metrics.groupby("model", as_index=False)
        .agg(
            selection_mean=(metric, "mean"),
            selection_std=(metric, "std"),
            outer_folds=("outer_fold", "nunique"),
            mean_pr_auc=("pr_auc", "mean"),
            std_pr_auc=("pr_auc", "std"),
        )
        .sort_values(["selection_mean", "model"], ascending=[False, True])
        .reset_index(drop=True)
    )
    summary.insert(1, "selection_metric", metric)
    summary.insert(2, "selection_metric_unit", metric_unit(metric))
    summary[metric] = summary["selection_mean"]
    summary["selection_objective_requested"] = objective
    summary["evaluation_scope"] = "development_nested_temporal_cv"
    return summary


def _selection_metric(metrics: pd.DataFrame, objective: str) -> str:
    mapping = {
        "maximize_amount_recovered_at_1pct": "amount_recovered_at_1pct",
        "maximize_pr_auc": "pr_auc",
        "maximize_roc_auc": "roc_auc",
        "maximize_precision_at_1pct": "precision_at_1pct",
    }
    return resolve_metric_column(
        objective,
        metrics.columns,
        evaluation_scope="development_nested_temporal_cv",
        originating_config="MLConfig.selection_objective",
        aliases=mapping,
    ).column


def _search_objective(objective: str) -> str:
    return resolve_search_objective(
        objective,
        evaluation_scope="development_inner_temporal_cv",
        originating_config="MLConfig.cv_objective",
    ).search_objective


def _k_values_with_one_percent(values: list[float]) -> list[float]:
    return sorted({0.01, *(float(value) for value in values)})


def _fit_calibrator(raw_scores: np.ndarray, y_calibration: pd.Series, config: MLConfig):
    if not config.calibration_enabled or config.calibration_method == "none":
        return (
            None,
            "DISABLED_BY_CONFIG",
            "Calibration was explicitly disabled before model selection.",
        )
    if pd.Series(y_calibration).nunique() < 2:
        return (
            None,
            "SKIPPED_SINGLE_CLASS_CALIBRATION",
            "Calibration interval contains one target class.",
        )
    started = time.monotonic()
    try:
        calibrator = PlattCalibrator().fit(raw_scores, y_calibration)
        calibrated = calibrator.predict(raw_scores)
        if not np.isfinite(calibrated).all():
            raise FloatingPointError("non-finite calibrated probabilities")
    except (FloatingPointError, OverflowError) as exc:
        return None, "FAILED_NUMERICAL", str(exc)
    elapsed = time.monotonic() - started
    if elapsed > float(config.calibration_timeout_seconds):
        return (
            None,
            "SKIPPED_TIMEOUT",
            f"Calibration elapsed {elapsed:.3f}s, exceeding the predeclared limit.",
        )
    return (
        calibrator,
        "CALIBRATED",
        "Platt scaling fit on the pre-final calibration interval.",
    )


def _apply_calibrator(calibrator, raw_scores: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw_scores, dtype=float)
    return (
        raw if calibrator is None else np.asarray(calibrator.predict(raw), dtype=float)
    )


def _freeze_thresholds(
    y: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    stable_ids: np.ndarray,
    config: MLConfig,
) -> tuple[pd.DataFrame, float]:
    thresholds = {
        "fixed_0_50": 0.5,
        "youden_j": threshold_youden_j(y, scores),
        "max_f1": threshold_max_f1(y, scores),
        "cost_sensitive": threshold_cost_sensitive(
            y,
            scores,
            amounts,
            investigation_cost=config.investigation_cost_yen,
            false_positive_penalty=config.false_positive_penalty_yen,
        ),
        "top_1pct": threshold_at_top_k(scores, 0.01, stable_ids=stable_ids),
    }
    selected_key = config.threshold_strategy
    operational = float(thresholds[selected_key])
    rows = [
        {
            "threshold_strategy": name,
            "threshold": float(value),
            "selected_for_operation": name == selected_key,
            "derived_on": "pre_final_calibration_interval",
            "investigation_cost_yen": config.investigation_cost_yen,
            "false_positive_penalty_yen": config.false_positive_penalty_yen,
        }
        for name, value in thresholds.items()
    ]
    return pd.DataFrame(rows), operational


def _evaluate_frozen_thresholds(
    y: pd.Series,
    scores: np.ndarray,
    amounts: pd.Series,
    thresholds: pd.DataFrame,
) -> pd.DataFrame:
    labels = np.asarray(y, dtype=int)
    score_array = np.asarray(scores, dtype=float)
    amount_array = np.asarray(amounts, dtype=float)
    rows = []
    for frozen in thresholds.to_dict(orient="records"):
        threshold = float(frozen["threshold"])
        pred = score_array >= threshold
        tp = int(((pred == 1) & (labels == 1)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        tn = int(((pred == 0) & (labels == 0)).sum())
        fn = int(((pred == 0) & (labels == 1)).sum())
        recovered = float((amount_array[pred] * labels[pred]).sum())
        rows.append(
            {
                **frozen,
                "evaluation_scope": "untouched_final_temporal_interval",
                "true_positives": tp,
                "false_positives": fp,
                "true_negatives": tn,
                "false_negatives": fn,
                "precision": tp / max(tp + fp, 1),
                "recall": tp / max(tp + fn, 1),
                "fraud_amount_recovered_yen": recovered,
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_intervals(
    y: pd.Series, scores: np.ndarray, stable_ids: pd.Series, seed: int
) -> pd.DataFrame:
    del stable_ids  # IDs define ranking ties; PR-AUC itself has no top-k tie boundary.
    value, low, high = bootstrap_metric_ci(y, scores, pr_auc, seed=seed)
    return pd.DataFrame(
        [
            {
                "metric": "pr_auc",
                "value": value,
                "ci_low": low,
                "ci_high": high,
                "method": "predeclared_percentile_bootstrap",
                "evaluation_scope": "untouched_final_temporal_interval",
            }
        ]
    )


def _selected_vs_comparator_tests(
    y: pd.Series,
    selected_scores: np.ndarray,
    comparator_scores: np.ndarray,
    selected_threshold: float,
    comparator_threshold: float,
    seed: int,
) -> pd.DataFrame:
    paired = paired_bootstrap_delta_test(
        y,
        selected_scores,
        comparator_scores,
        pr_auc,
        seed=seed,
    )
    labels = np.asarray(y, dtype=int)
    selected_correct = (np.asarray(selected_scores) >= selected_threshold) == labels
    comparator_correct = (
        np.asarray(comparator_scores) >= comparator_threshold
    ) == labels
    comparator_wrong_selected_right = int(
        (~comparator_correct & selected_correct).sum()
    )
    comparator_right_selected_wrong = int(
        (comparator_correct & ~selected_correct).sum()
    )
    discordant = comparator_wrong_selected_right + comparator_right_selected_wrong
    mcnemar_p = _two_sided_binomial_p(
        min(comparator_wrong_selected_right, comparator_right_selected_wrong),
        discordant,
    )
    return pd.DataFrame(
        [
            {
                "test": "paired_bootstrap",
                "baseline_model": "AuditableRuleComparator",
                "comparison_model": "selected_ml_model",
                "metric": "pr_auc",
                "effect_size": paired["delta"],
                "p_value": paired["p_value"],
                "ci_low": paired["ci_low"],
                "ci_high": paired["ci_high"],
                "evaluation_scope": "untouched_final_temporal_interval",
            },
            {
                "test": "mcnemar_exact_binomial",
                "baseline_model": "AuditableRuleComparator",
                "comparison_model": "selected_ml_model",
                "metric": "frozen_threshold_correctness",
                "effect_size": comparator_wrong_selected_right
                - comparator_right_selected_wrong,
                "p_value": mcnemar_p,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "discordant_pairs": discordant,
                "evaluation_scope": "untouched_final_temporal_interval",
            },
        ]
    )


def _amount_matched_evaluation(
    final_frame: pd.DataFrame,
    y: pd.Series,
    scores: np.ndarray,
    amounts: pd.Series,
    stable_ids: pd.Series,
    k_values: list[float],
) -> pd.DataFrame:
    amount_feature = next(
        (
            column
            for column in [
                "claim_total_points",
                "total_points",
                "claim_total_yen",
                "total_cost_yen",
            ]
            if column in final_frame.columns
        ),
        "",
    )
    if not amount_feature:
        return pd.DataFrame(
            [
                {
                    "status": "SKIPPED_NO_CLAIM_AMOUNT_FEATURE",
                    "evaluation_scope": "untouched_final_temporal_interval",
                }
            ]
        )
    labels = np.asarray(y, dtype=int)
    values = (
        pd.to_numeric(final_frame[amount_feature], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    ids = np.asarray(stable_ids).astype(str)
    positive_positions = sorted(
        np.flatnonzero(labels == 1), key=lambda position: ids[position]
    )
    available_negatives = set(np.flatnonzero(labels == 0).tolist())
    if not positive_positions or not available_negatives:
        return pd.DataFrame(
            [
                {
                    "status": "SKIPPED_INSUFFICIENT_CLASS_SUPPORT",
                    "evaluation_scope": "untouched_final_temporal_interval",
                }
            ]
        )
    matched_negative_positions: list[int] = []
    absolute_differences: list[float] = []
    for positive in positive_positions:
        if not available_negatives:
            break
        negative = min(
            available_negatives,
            key=lambda position: (
                abs(values[position] - values[positive]),
                ids[position],
            ),
        )
        available_negatives.remove(negative)
        matched_negative_positions.append(negative)
        absolute_differences.append(abs(values[negative] - values[positive]))
    matched_positive_positions = positive_positions[: len(matched_negative_positions)]
    subset = np.asarray(
        matched_positive_positions + matched_negative_positions, dtype=int
    )
    subset_labels = labels[subset]
    metrics, topk = evaluate_scores(
        subset_labels,
        np.asarray(scores)[subset],
        np.asarray(amounts)[subset],
        k_values,
        stable_ids=ids[subset],
    )
    one_percent = exact_top_k_row(
        topk,
        0.01,
        context="amount-matched diagnostic top-k metrics",
    )
    return pd.DataFrame(
        [
            {
                "status": "RUN",
                "matching_feature": amount_feature,
                "matching_method": "greedy_nearest_without_replacement_stable_id_ties",
                "matched_pairs": int(len(matched_negative_positions)),
                "mean_absolute_match_difference": float(np.mean(absolute_differences)),
                "median_absolute_match_difference": float(
                    np.median(absolute_differences)
                ),
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "precision_at_1pct": float(one_percent["precision_at_k"]),
                "evaluation_scope": "untouched_final_temporal_interval",
                "used_for_model_selection": False,
            }
        ]
    )


def _per_mechanism_metrics(
    final_frame: pd.DataFrame,
    y: pd.Series,
    scores: np.ndarray,
    amounts: pd.Series,
    stable_ids: pd.Series,
    k_values: list[float],
) -> pd.DataFrame:
    _require_positive_evaluation_label_coverage(
        final_frame,
        y,
        scope="opened final temporal interval",
    )
    source_columns = {
        level: [column for column in candidates if column in final_frame.columns]
        for level, candidates in EVALUATION_LABEL_COLUMNS.items()
    }
    canonical_values = {
        "mechanism": list(CANONICAL_FRAUD_MECHANISMS),
        "subtype": [
            subtype
            for mechanism in CANONICAL_FRAUD_MECHANISMS
            for subtype in CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM[mechanism]
        ],
    }
    subtype_parent = {
        subtype: mechanism
        for mechanism, subtypes in CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM.items()
        for subtype in subtypes
    }
    labels = np.asarray(y, dtype=int)
    score_array = np.asarray(scores, dtype=float)
    amount_array = np.asarray(amounts, dtype=float)
    ids = np.asarray(stable_ids).astype(str)
    rows: list[dict[str, object]] = []
    for level in ["mechanism", "subtype"]:
        columns = source_columns[level]
        series_by_column = {
            column: final_frame[column].fillna("").astype(str).reset_index(drop=True)
            for column in columns
        }
        observed_values = sorted(
            {
                str(value).strip()
                for series in series_by_column.values()
                for value in series.str.split("|").explode().unique()
                if str(value).strip()
            }
        )
        values = [
            *canonical_values[level],
            *(
                value
                for value in observed_values
                if value not in canonical_values[level]
            ),
        ]
        for value in values:
            observed_mask = np.zeros(len(final_frame), dtype=bool)
            matching_columns: list[str] = []
            for column, series in series_by_column.items():
                column_mask = (
                    series.str.split("|").apply(lambda items: value in items).to_numpy()
                )
                if column_mask.any():
                    matching_columns.append(column)
                observed_mask |= column_mask
            positive_mask = observed_mask & (labels == 1)
            subset = np.flatnonzero((labels == 0) | positive_mask)
            base = {
                "label_level": level,
                "label_source_column": "|".join(matching_columns or columns),
                "label_value": value,
                "canonical_taxonomy_member": value in canonical_values[level],
                "configured_parent_mechanism": subtype_parent.get(
                    value, value if level == "mechanism" else ""
                ),
                "positive_claims": int(positive_mask.sum()),
                "comparison_nonfraud_claims": int((labels == 0).sum()),
                "evaluation_scope": "untouched_final_temporal_interval",
                "used_for_model_selection": False,
            }
            if positive_mask.sum() == 0:
                rows.append(
                    {
                        **base,
                        "status": "NO_FINAL_SUPPORT",
                        "skip_reason": (
                            f"no_{level}_label_column_available_in_final_feature_mart"
                            if not columns
                            else "zero_positive_claims_for_category_in_opened_final_interval"
                        ),
                    }
                )
                continue
            if len(subset) == int(positive_mask.sum()):
                rows.append(
                    {
                        **base,
                        "status": "SKIP",
                        "skip_reason": "no_nonfraud_claims_in_opened_final_interval",
                    }
                )
                continue
            metrics, topk = evaluate_scores(
                labels[subset],
                score_array[subset],
                amount_array[subset],
                k_values,
                stable_ids=ids[subset],
            )
            one_percent = exact_top_k_row(
                topk,
                0.01,
                context=f"{level}={value} final top-k metrics",
            )
            rows.append(
                {
                    **base,
                    "status": "RUN",
                    "skip_reason": "",
                    "pr_auc": metrics["pr_auc"],
                    "roc_auc": metrics["roc_auc"],
                    "precision_at_1pct": float(one_percent["precision_at_k"]),
                    "amount_recovered_at_1pct": float(
                        one_percent["fraud_amount_recovered_at_k"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def _require_positive_evaluation_label_coverage(
    frame: pd.DataFrame,
    labels: pd.Series | np.ndarray,
    *,
    scope: str,
) -> None:
    label_array = np.asarray(labels, dtype=int)
    if len(label_array) != len(frame):
        raise FrozenProtocolError(
            f"Evaluation-label coverage length mismatch for {scope}: "
            f"labels={len(label_array)}; rows={len(frame)}"
        )
    positive_mask = label_array == 1
    for level, candidates in EVALUATION_LABEL_COLUMNS.items():
        columns = [column for column in candidates if column in frame.columns]
        if not columns:
            raise FrozenProtocolError(
                f"No {level} evaluation-label column is available for {scope}."
            )
        covered = np.zeros(len(frame), dtype=bool)
        for column in columns:
            covered |= (
                frame[column]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.strip("|")
                .str.strip()
                .ne("")
                .to_numpy()
            )
        missing_count = int((positive_mask & ~covered).sum())
        if missing_count:
            raise FrozenProtocolError(
                f"{scope} has {missing_count} fraud-positive rows without non-blank {level} metadata."
            )


def _is_financial_feature(feature: str) -> bool:
    text = str(feature).lower()
    tokens = [
        "amount",
        "point",
        "cost",
        "price",
        "yen",
        "fee",
        "payment",
        "reimbursement",
    ]
    return any(token in text for token in tokens)


def _two_sided_binomial_p(smaller_count: int, total: int) -> float:
    if total <= 0:
        return 1.0
    from scipy.stats import binomtest

    return float(
        binomtest(
            k=int(smaller_count),
            n=int(total),
            p=0.5,
            alternative="two-sided",
        ).pvalue
    )


def _local_explanations(
    model,
    X_background: pd.DataFrame,
    X_final: pd.DataFrame,
    final_frame: pd.DataFrame,
    scores: np.ndarray,
    config: MLConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scored = pd.DataFrame(
        {
            "row_index": X_final.index,
            "score": np.asarray(scores, dtype=float),
            "stable_id": final_frame[config.stable_id_col].astype(str).to_numpy(),
        }
    )
    high = (
        scored.sort_values(["score", "stable_id"], ascending=[False, True])
        .head(min(10, len(scored)))
        .assign(cohort="high_score")
    )
    low = (
        scored.sort_values(["score", "stable_id"], ascending=[True, True])
        .head(min(10, len(scored)))
        .assign(cohort="low_score")
    )
    selected = pd.concat([high, low], ignore_index=True).drop_duplicates("row_index")
    rows: list[pd.DataFrame] = []
    for record in selected.to_dict(orient="records"):
        explanation = local_explanation(
            model,
            X_final.loc[[record["row_index"]]],
            claim_id=str(record["stable_id"]),
            top_n=5,
            background=X_background,
        )
        explanation.insert(1, "selection_cohort", record["cohort"])
        explanation.insert(2, "model_score", float(record["score"]))
        rows.append(explanation)
    claims = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if claims.empty or "provider_id" not in final_frame.columns:
        return claims, pd.DataFrame(
            columns=[
                "provider_id",
                "mean_risk_score",
                "explained_claims",
                "top_features",
            ]
        )
    id_to_provider = final_frame.set_index(config.stable_id_col)["provider_id"].astype(
        str
    )
    claims["provider_id"] = claims["claim_id"].map(id_to_provider)
    providers = (
        claims.groupby("provider_id", as_index=False)
        .agg(
            mean_risk_score=("model_score", "mean"),
            explained_claims=("claim_id", "nunique"),
            top_features=(
                "feature",
                lambda values: "|".join(
                    pd.Series(values).value_counts().head(10).index.astype(str)
                ),
            ),
        )
        .sort_values(["mean_risk_score", "provider_id"], ascending=[False, True])
    )
    providers["method"] = "aggregation_of_selected_claim_local_perturbations"
    return claims, providers


def _ablation_summary(
    ablation: pd.DataFrame, objective: str = "pr_auc"
) -> pd.DataFrame:
    evaluation_scope = "development_temporal_ablation"
    originating_config = "MLConfig.selection_objective"
    if "ablation_group" not in ablation.columns:
        raise_metric_resolution_error(
            objective,
            ablation.columns,
            evaluation_scope=evaluation_scope,
            originating_config=originating_config,
            reason="ablation output lacks the ablation_group identity column",
        )
    resolution = resolve_metric_column(
        objective,
        ablation.columns,
        evaluation_scope=evaluation_scope,
        originating_config=originating_config,
    )
    aggregations: dict[str, tuple[str, str]] = {
        "selection_mean": (resolution.column, "mean"),
        "selection_std": (resolution.column, "std"),
    }
    if "pr_auc" in ablation.columns:
        aggregations.update(
            {
                "mean_pr_auc": ("pr_auc", "mean"),
                "std_pr_auc": ("pr_auc", "std"),
            }
        )
    summary = ablation.groupby("ablation_group", as_index=False).agg(
        **aggregations
    )
    summary.insert(1, "selection_metric", resolution.column)
    summary.insert(2, "selection_metric_unit", resolution.unit)
    summary[resolution.column] = summary["selection_mean"]
    baseline_rows = summary.loc[
        summary["ablation_group"] == "all_features", "selection_mean"
    ]
    if baseline_rows.empty:
        raise_metric_resolution_error(
            objective,
            ablation.columns,
            evaluation_scope=evaluation_scope,
            originating_config=originating_config,
            reason="ablation output lacks the required all_features baseline",
        )
    baseline = float(baseline_rows.iloc[0])
    summary["selection_delta_vs_all_features"] = (
        summary["selection_mean"] - baseline
    )
    if "mean_pr_auc" in summary.columns:
        pr_baseline = float(
            summary.loc[
                summary["ablation_group"] == "all_features", "mean_pr_auc"
            ].iloc[0]
        )
        summary["delta_vs_all_features"] = summary["mean_pr_auc"] - pr_baseline
    summary["evaluation_scope"] = evaluation_scope
    return summary


def _write_split_artifacts(
    output_dir: Path,
    df: pd.DataFrame,
    split: ProtocolSplit,
    config: MLConfig,
    *,
    eligibility_gates: dict[str, object],
) -> None:
    prohibited_preaccess = [
        output_dir / "final_test_claim_ids.csv",
        output_dir / "fold_assignment.csv",
    ]
    if any(path.exists() for path in prohibited_preaccess):
        raise FrozenProtocolError(
            "Exact final-test identifiers or fold assignments exist before "
            "the frozen-policy access reservation."
        )
    for name, indices in [
        ("train", split.train_idx),
        ("calibration", split.calibration_idx),
    ]:
        ids = df.loc[indices, config.stable_id_col].astype(str)
        ids.rename(config.stable_id_col).to_csv(
            output_dir / f"{name}_claim_ids.csv", index=False
        )
    provider_guard = _provider_guard_specification(config)
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "date_column": "claim_date",
        "stable_id_column": config.stable_id_col,
        "embargo_days": config.embargo_days,
        "provider_guard_mode": config.provider_guard_mode,
        "provider_guard": provider_guard,
        "eligibility_gates": eligibility_gates,
        "boundaries": {
            "train_end": split.train_end,
            "calibration_start": split.calibration_start,
            "calibration_end": split.calibration_end,
            "final_test_start": split.final_test_start,
            "final_test_end": split.final_test_end,
        },
        "partitions": {
            "train": _partition_summary(df, split.train_idx, config),
            "calibration": _partition_summary(df, split.calibration_idx, config),
            "final_test": split.final_test_partition_summary,
            "embargo_excluded": _partition_summary(
                df, split.excluded_idx, config, include_labels=False
            ),
        },
        "provider_overlap_audit": split.provider_audit,
        "invariants": {
            "row_overlap": 0,
            "final_test_used_for_selection": False,
            "final_test_used_for_calibration": False,
            "final_test_used_for_thresholding": False,
            "exact_final_test_indices_exposed_before_freeze": False,
            "row_level_fold_assignment_written_after_reservation": True,
        },
    }
    _write_json(output_dir / "split_manifest.json", payload)


def _write_opened_split_assignments(
    output_dir: Path,
    df: pd.DataFrame,
    split: ProtocolSplit,
    final_idx: np.ndarray,
    config: MLConfig,
) -> None:
    """Write exact final identifiers only after the durable reservation."""

    final_idx = np.asarray(final_idx, dtype=int)
    if (
        len(final_idx) != split.final_test_rows
        or _index_sha256(final_idx) != split.final_test_index_sha256
    ):
        raise FrozenProtocolError(
            "Opened final-test indices differ from the sealed partition."
        )
    ledger = split.final_test_vault.audit_record(
        output_dir / "frozen_policy.json"
    )
    if (
        ledger.get("status") != "FINAL_TEST_ACCESS_RESERVED"
        or ledger.get("access_count") != 1
        or ledger.get("final_test_index_sha256")
        != split.final_test_index_sha256
    ):
        raise FrozenProtocolError(
            "Exact final-test identifiers require a matching durable access "
            "reservation."
        )
    final_ids = df.loc[final_idx, config.stable_id_col].astype(str)
    final_ids.rename(config.stable_id_col).to_csv(
        output_dir / "final_test_claim_ids.csv",
        index=False,
    )
    assignments: list[dict[str, object]] = []
    for name, indices in [
        ("train", split.train_idx),
        ("calibration", split.calibration_idx),
        ("final_test", final_idx),
        ("embargo_excluded", split.excluded_idx),
    ]:
        assignments.extend(
            {
                "row_index": int(index),
                config.stable_id_col: str(
                    df.loc[index, config.stable_id_col]
                ),
                "split": name,
            }
            for index in indices
        )
    pd.DataFrame(assignments).sort_values("row_index").to_csv(
        output_dir / "fold_assignment.csv",
        index=False,
    )
    train_mask = df.index.isin(split.train_idx)
    calibration_mask = df.index.isin(split.calibration_idx)
    final_mask = df.index.isin(final_idx)
    opened_overlap_audit = _provider_overlap_audit(
        df,
        pd.Series(train_mask, index=df.index),
        pd.Series(calibration_mask, index=df.index),
        pd.Series(final_mask, index=df.index),
    )
    _entity_overlap_table(opened_overlap_audit, config).to_csv(
        output_dir / "entity_overlap_audit.csv",
        index=False,
    )


def _partition_summary(
    df: pd.DataFrame,
    indices: np.ndarray,
    config: MLConfig,
    *,
    include_labels: bool = True,
) -> dict[str, object]:
    if len(indices) == 0:
        return {
            "rows": 0,
            "label_status": "AVAILABLE" if include_labels else "SEALED",
            "id_sha256": "",
        }
    dates = pd.to_datetime(df.loc[indices, "claim_date"], errors="coerce")
    ids = "\n".join(df.loc[indices, config.stable_id_col].astype(str).sort_values())
    fraud_type_counts: dict[str, int] = {}
    if include_labels and "fraud_type_label" in df.columns:
        exploded = (
            df.loc[indices, "fraud_type_label"]
            .fillna("")
            .astype(str)
            .str.split("|")
            .explode()
        )
        fraud_type_counts = {
            str(key): int(value)
            for key, value in exploded[exploded.ne("")].value_counts().items()
        }
    result: dict[str, object] = {
        "rows": int(len(indices)),
        "date_min": dates.min().strftime("%Y-%m-%d"),
        "date_max": dates.max().strftime("%Y-%m-%d"),
        "id_sha256": hashlib.sha256(ids.encode("utf-8")).hexdigest(),
        "label_status": "AVAILABLE"
        if include_labels
        else "SEALED_UNTIL_FINAL_TEST_ACCESS",
    }
    if include_labels:
        labels = (
            pd.to_numeric(df.loc[indices, config.target_col], errors="coerce")
            .fillna(0)
            .astype(int)
        )
        result.update(
            {
                "positives": int(labels.sum()),
                "prevalence": float(labels.mean()),
                "fraud_type_counts": fraud_type_counts,
                "evaluation_category_evidence": _evaluation_category_evidence(
                    df.loc[indices],
                    labels,
                ),
            }
        )
    return result


def _evaluation_category_evidence(
    frame: pd.DataFrame,
    labels: pd.Series | np.ndarray,
) -> dict[str, object]:
    """Record post-open category support without exposing row identifiers.

    This evidence is deliberately aggregate-only.  It gives readiness an
    independent source against which to reconcile the per-category result
    table, closing the failure mode where an available subtype label column
    was accidentally omitted during evaluation.
    """

    label_array = np.asarray(labels, dtype=int)
    positive_mask = label_array == 1
    evidence: dict[str, object] = {}
    for level, candidates in EVALUATION_LABEL_COLUMNS.items():
        columns = [column for column in candidates if column in frame.columns]
        category_masks: dict[str, np.ndarray] = {}
        covered = np.zeros(len(frame), dtype=bool)
        for column in columns:
            series = frame[column].fillna("").astype(str).reset_index(drop=True)
            token_lists = series.str.split("|").apply(
                lambda values: {
                    str(value).strip() for value in values if str(value).strip()
                }
            )
            column_covered = token_lists.map(bool).to_numpy()
            covered |= column_covered
            for value in sorted({token for values in token_lists for token in values}):
                value_mask = token_lists.map(lambda values: value in values).to_numpy()
                category_masks[value] = (
                    category_masks.get(
                        value,
                        np.zeros(len(frame), dtype=bool),
                    )
                    | value_mask
                )
        evidence[level] = {
            "source_columns": columns,
            "total_positive_claims": int(positive_mask.sum()),
            "positive_claims_with_nonblank_label": int((positive_mask & covered).sum()),
            "positive_claims_without_label": int((positive_mask & ~covered).sum()),
            "nonfraud_claims_with_nonblank_label": int(
                (~positive_mask & covered).sum()
            ),
            "category_positive_claim_counts": {
                value: int((positive_mask & mask).sum())
                for value, mask in sorted(category_masks.items())
            },
        }
    return evidence


def _write_final_partition_evidence(
    output_dir: Path,
    df: pd.DataFrame,
    final_idx: np.ndarray,
    config: MLConfig,
) -> None:
    _write_json(
        output_dir / "final_test_partition_evidence.json",
        {
            "protocol_version": PROTOCOL_VERSION,
            "opened_after_frozen_policy": True,
            "partition": _partition_summary(df, final_idx, config, include_labels=True),
        },
    )


def _provider_overlap_audit(
    df: pd.DataFrame,
    train_mask: pd.Series,
    calibration_mask: pd.Series,
    final_mask: pd.Series,
) -> dict[str, object]:
    result: dict[str, object] = {"computed_without_target_labels": True}
    for entity, column in [("provider", "provider_id"), ("patient", "patient_id")]:
        if column not in df.columns:
            result[f"{entity}_column_available"] = 0
            continue
        train = set(df.loc[train_mask, column].astype(str))
        calibration = set(df.loc[calibration_mask, column].astype(str))
        final = set(df.loc[final_mask, column].astype(str))
        result.update(
            {
                f"{entity}_column_available": 1,
                f"train_{entity}s": len(train),
                f"calibration_{entity}s": len(calibration),
                f"final_test_{entity}s": len(final),
                f"train_calibration_{entity}_overlap": len(train & calibration),
                f"development_final_{entity}_overlap": len(
                    (train | calibration) & final
                ),
                f"calibration_{entity}_seen_in_train_fraction": (
                    len(train & calibration) / len(calibration) if calibration else 0.0
                ),
                f"final_test_{entity}_seen_in_development_fraction": (
                    len((train | calibration) & final) / len(final) if final else 0.0
                ),
            }
        )
    return result


def _development_overlap_audit(
    df: pd.DataFrame,
    train_mask: pd.Series,
    calibration_mask: pd.Series,
) -> dict[str, object]:
    """Summarize development overlap without reading final-period rows."""

    result: dict[str, object] = {
        "computed_without_target_labels": True,
        "final_partition_status": "SEALED_UNTIL_FINAL_TEST_ACCESS",
        "final_partition_rows_or_identities_examined": False,
    }
    for entity, column in [("provider", "provider_id"), ("patient", "patient_id")]:
        if column not in df.columns:
            result[f"{entity}_column_available"] = 0
            continue
        train = set(df.loc[train_mask, column].astype(str))
        calibration = set(df.loc[calibration_mask, column].astype(str))
        result.update(
            {
                f"{entity}_column_available": 1,
                f"train_{entity}s": len(train),
                f"calibration_{entity}s": len(calibration),
                f"train_calibration_{entity}_overlap": len(
                    train & calibration
                ),
                f"calibration_{entity}_seen_in_train_fraction": (
                    len(train & calibration) / len(calibration)
                    if calibration
                    else 0.0
                ),
            }
        )
    return result


def _provider_guard_specification(config: MLConfig) -> dict[str, object]:
    if config.provider_guard_mode == "drop_overlap":
        return {
            "mode": config.provider_guard_mode,
            "deployment_estimand": "future_claims_from_previously_unseen_providers",
            "provider_disjoint_partitions_required": True,
            "recurring_providers_retained_across_partitions": False,
            "raw_entity_identifiers_permitted_as_model_features": False,
            "overlap_counts_used_for_model_selection": False,
        }
    if config.provider_guard_mode == "identity_feature_exclusion":
        return {
            "mode": config.provider_guard_mode,
            "deployment_estimand": "future_claims_from_the_observed_mix_of_recurring_and_new_providers",
            "provider_disjoint_partitions_required": False,
            "recurring_providers_retained_across_partitions": True,
            "raw_entity_identifiers_permitted_as_model_features": False,
            "overlap_counts_used_for_model_selection": False,
        }
    return {
        "mode": config.provider_guard_mode,
        "deployment_estimand": "future_claims_from_the_observed_provider_mix",
        "provider_disjoint_partitions_required": False,
        "recurring_providers_retained_across_partitions": True,
        "raw_entity_identifiers_permitted_as_model_features": False,
        "overlap_counts_used_for_model_selection": False,
    }


def _entity_overlap_table(audit: dict[str, object], config: MLConfig) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for entity in ["provider", "patient"]:
        available = bool(audit.get(f"{entity}_column_available", 0))
        for comparison, later_partition, denominator_key, overlap_key, fraction_key in [
            (
                "train_vs_calibration",
                "calibration",
                f"calibration_{entity}s",
                f"train_calibration_{entity}_overlap",
                f"calibration_{entity}_seen_in_train_fraction",
            ),
            (
                "development_vs_final_test",
                "final_test",
                f"final_test_{entity}s",
                f"development_final_{entity}_overlap",
                f"final_test_{entity}_seen_in_development_fraction",
            ),
        ]:
            rows.append(
                {
                    "entity": entity,
                    "entity_column_available": available,
                    "comparison": comparison,
                    "later_partition": later_partition,
                    "later_partition_unique_entities": int(
                        audit.get(denominator_key, 0)
                    ),
                    "overlap_unique_entities": int(audit.get(overlap_key, 0)),
                    "later_partition_overlap_fraction": float(
                        audit.get(fraction_key, 0.0)
                    ),
                    "provider_guard_mode": config.provider_guard_mode,
                    "entity_disjoint_required": bool(
                        entity == "provider"
                        and config.provider_guard_mode == "drop_overlap"
                    ),
                    "computed_without_target_labels": True,
                    "used_for_model_selection": False,
                }
            )
    return pd.DataFrame(rows)


def _apply_identity_feature_guard(
    source: pd.DataFrame,
    X: pd.DataFrame,
    feature_cols: list[str],
    config: MLConfig,
) -> tuple[pd.DataFrame, list[str], dict[str, object]]:
    """Exclude raw entity identities while retaining honest temporal recurrence.

    This guard changes the available predictors, not the deployment population:
    providers and patients may recur in later time partitions, and that recurrence
    is measured separately in ``entity_overlap_audit.csv``.
    """

    identity_columns = {
        config.stable_id_col,
        "claim_id",
        "patient_id",
        "provider_id",
        "episode_id",
        "mutation_id",
    }
    source_identity_columns = sorted(identity_columns & set(source.columns))
    originally_selected = sorted(identity_columns & set(feature_cols))
    guarded_features = [
        column for column in feature_cols if column not in identity_columns
    ]
    if (
        config.provider_guard_mode == "identity_feature_exclusion"
        and originally_selected
    ):
        X = X[guarded_features].copy()
        feature_cols = guarded_features
    remaining = sorted(identity_columns & set(feature_cols))
    if config.provider_guard_mode == "identity_feature_exclusion" and remaining:
        raise FrozenProtocolError(
            f"Entity identity feature guard failed; retained columns: {remaining}"
        )
    return (
        X,
        feature_cols,
        {
            "mode": config.provider_guard_mode,
            "source_identity_columns": source_identity_columns,
            "identity_columns_selected_before_guard": originally_selected,
            "identity_columns_retained_after_guard": remaining,
            "guard_applied": config.provider_guard_mode == "identity_feature_exclusion",
            "recurring_entities_retained_across_time_partitions": config.provider_guard_mode
            != "drop_overlap",
        },
    )


def _amounts(frame: pd.DataFrame) -> pd.Series:
    if "fraud_amount_yen" not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame["fraud_amount_yen"], errors="coerce").fillna(0.0)


def _enforce_development_minimums(
    full_frame: pd.DataFrame,
    development_frame: pd.DataFrame,
    config: MLConfig,
) -> dict[str, object]:
    if len(full_frame) < int(config.minimum_dataset_claims):
        raise FrozenProtocolError(
            f"Manuscript ML requires at least {config.minimum_dataset_claims} total claims."
        )
    labels = (
        pd.to_numeric(development_frame[config.target_col], errors="coerce")
        .fillna(0)
        .astype(int)
    )
    positive_mask = labels.eq(1)
    positives = int(positive_mask.sum())
    minimum_development_labels = int(config.minimum_development_fraud_labels)
    if positives < minimum_development_labels:
        raise FrozenProtocolError(
            "Development-only eligibility gate requires at least "
            f"{minimum_development_labels} fraud labels in the model-selection development partition; "
            f"found {positives}."
        )
    type_column = next(
        (
            column
            for column in ["fraud_mechanism_label", "fraud_type_label", "fraud_type"]
            if column in development_frame.columns
        ),
        "",
    )
    values = pd.Series(dtype=str)
    if type_column:
        values = (
            development_frame.loc[positive_mask.to_numpy(), type_column]
            .fillna("")
            .astype(str)
            .str.split("|")
            .explode()
            .str.strip()
        )
        values = values[values.ne("")]
    counts = values.value_counts()
    minimum_per_observed_mechanism = int(
        config.minimum_development_fraud_labels_per_observed_mechanism
    )
    if minimum_per_observed_mechanism:
        if not type_column or (positives and counts.empty):
            raise FrozenProtocolError(
                "Development-only per-observed-mechanism eligibility gate cannot be verified: "
                "no populated fraud mechanism label column is available in the model-selection "
                "development partition."
            )
        low = counts[counts < minimum_per_observed_mechanism]
        if not low.empty:
            raise FrozenProtocolError(
                "Development-only eligibility gate found observed fraud mechanisms below "
                f"minimum support {minimum_per_observed_mechanism}: "
                f"{dict(sorted((str(key), int(value)) for key, value in low.items()))}"
            )

    mechanism_counts = dict(
        sorted((str(key), int(value)) for key, value in counts.items())
    )
    return {
        "gate_version": "v12-scope-separated-eligibility-v1",
        "full_generated_dataset": {
            "minimum_total_fraud_labels": int(config.minimum_fraud_labels),
            "minimum_fraud_labels_per_configured_mechanism": int(
                config.minimum_fraud_labels_per_type
            ),
            "enforced_upstream_by": "FraudInjectionEngine",
            "rechecked_in_ml": False,
            "status": "UPSTREAM_CONTRACT_NOT_RECHECKED_BY_ML",
            "reason": (
                "Recomputing the full-dataset fraud-label gates inside ML would inspect the "
                "sealed final-test labels."
            ),
        },
        "ml_input_row_count": {
            "minimum_total_claims": int(config.minimum_dataset_claims),
            "observed_total_claims": int(len(full_frame)),
            "labels_examined": False,
            "status": "PASS",
        },
        "development_partition": {
            "scope": "model_selection_development_partition",
            "minimum_total_fraud_labels": minimum_development_labels,
            "minimum_fraud_labels_per_observed_mechanism": minimum_per_observed_mechanism,
            "observed_total_fraud_labels": positives,
            "mechanism_label_source_column": type_column or None,
            "observed_mechanism_counts": mechanism_counts,
            "labels_examined_scope": "development_partition_only",
            "full_frame_labels_examined": False,
            "final_test_labels_examined": False,
            "status": "PASS",
        },
    }


def _calibration_curve(y_true, scores, bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"y": np.asarray(y_true, dtype=int), "score": np.asarray(scores, dtype=float)}
    )
    frame["bin"] = pd.cut(
        frame["score"],
        bins=np.linspace(0, 1, bins + 1),
        include_lowest=True,
        duplicates="drop",
    )
    curve = (
        frame.groupby("bin", observed=False)
        .agg(
            mean_predicted_probability=("score", "mean"),
            observed_fraction=("y", "mean"),
            count=("y", "size"),
        )
        .reset_index()
    )
    curve["bin"] = curve["bin"].astype(str)
    curve["evaluation_scope"] = "untouched_final_temporal_interval"
    return curve


def _dependency_versions(models: list[str]) -> dict[str, str]:
    packages = {"numpy", "pandas", "scikit-learn", "PyYAML"}
    packages.update(
        {"XGBoost": "xgboost", "LightGBM": "lightgbm", "CatBoost": "catboost"}.get(
            model, ""
        )
        for model in models
    )
    result = {}
    for package in sorted(packages - {""}):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not_installed"
    return result


def _evaluation_code_hashes() -> dict[str, str]:
    module_dir = Path(__file__).resolve().parent
    # Hash the complete local ML implementation rather than a hand-maintained
    # subset.  This conservatively freezes every module that a serialized model
    # or post-freeze evaluator can dispatch through.
    paths = sorted(module_dir.glob("*.py"))
    return {path.name: _sha256(path) for path in paths}


def _copy_feature_contract_artifacts(
    source_dir: Path,
    output_dir: Path,
) -> dict[str, str]:
    required = {
        "final_feature_contract_sha256": "final_feature_contract_audit.json",
        "model_categorical_value_provenance_sha256": (
            "model_categorical_value_provenance.csv"
        ),
        "clean_vs_injected_categorical_vocabulary_sha256": (
            "clean_vs_injected_categorical_vocabulary.csv"
        ),
        "fraud_created_model_value_audit_sha256": (
            "fraud_created_model_value_audit.csv"
        ),
        "episode_semantics_remediation_audit_sha256": (
            "episode_semantics_remediation_audit.csv"
        ),
        "episode_semantics_remediation_summary_sha256": (
            "episode_semantics_remediation_summary.json"
        ),
    }
    hashes: dict[str, str] = {}
    for fingerprint, name in required.items():
        source = source_dir / name
        destination = output_dir / name
        if not source.is_file():
            raise FrozenProtocolError(
                f"Required feature-contract artifact is missing: {source}"
            )
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        hashes[fingerprint] = _sha256(destination)
    return hashes


def _write_fitted_transformed_feature_audit(
    model: object,
    raw_feature_names: list[str],
    output_dir: Path,
) -> dict[str, str]:
    """Fail before final access if fitted design names expose fraud semantics."""

    if not hasattr(model, "named_steps") or "preprocess" not in model.named_steps:
        raise FrozenProtocolError(
            "The selected fitted model does not expose its preprocessing step."
        )
    try:
        transformed_names = [
            str(value)
            for value in model.named_steps["preprocess"].get_feature_names_out()
        ]
    except (AttributeError, TypeError, ValueError) as exc:
        raise FrozenProtocolError(
            "The fitted preprocessing output names cannot be recovered exactly."
        ) from exc
    if not transformed_names or len(transformed_names) != len(set(transformed_names)):
        raise FrozenProtocolError(
            "Fitted transformed feature names must be non-empty and unique."
        )

    semantic_terms = {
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
        "before",
        "after",
        "delta",
        "rule",
        "simulator",
        *CANONICAL_FRAUD_MECHANISMS,
        *(
            subtype
            for values in CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM.values()
            for subtype in values
        ),
        "phantom_short_episode",
        "adjacent_month_duplicate_episode",
    }
    normalized_terms = {
        _normalized_semantic_name(value) for value in semantic_terms
    }
    broad_scan = scan_feature_columns(
        pd.DataFrame({name: pd.Series([0.0]) for name in transformed_names}),
        allow_group_ids=True,
    )
    broad_blocked = set(broad_scan.blocked_columns)
    rows: list[dict[str, object]] = []
    for position, name in enumerate(transformed_names):
        normalized = _normalized_semantic_name(name)
        exact_matches = sorted(
            term
            for term in normalized_terms
            if term
            and re.search(
                rf"(?:^|_){re.escape(term)}(?:_|$)",
                normalized,
            )
        )
        blocked = name in broad_blocked or bool(exact_matches)
        rows.append(
            {
                "position": position,
                "transformed_feature_name": name,
                "normalized_feature_name": normalized,
                "semantic_vocabulary_matches": "|".join(exact_matches),
                "field_or_value_leakage_scan_status": (
                    "BLOCKED" if blocked else "PASS"
                ),
                "final_disposition": "BLOCK_RUN" if blocked else "MODEL_VISIBLE",
            }
        )
    audit = pd.DataFrame(rows)
    blocked_rows = audit[
        audit["field_or_value_leakage_scan_status"].eq("BLOCKED")
    ]
    audit_path = output_dir / "fitted_transformed_feature_audit.csv"
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
    contract = {
        "schema_version": "fitted-transformed-feature-contract-v1",
        "status": "PASS" if blocked_rows.empty else "FAIL",
        "source": "fitted_preprocessor.get_feature_names_out",
        "raw_feature_count": len(raw_feature_names),
        "raw_feature_names": list(raw_feature_names),
        "transformed_feature_count": len(transformed_names),
        "blocked_transformed_feature_count": int(len(blocked_rows)),
        "blocked_transformed_feature_names": blocked_rows[
            "transformed_feature_name"
        ].astype(str).tolist(),
        "audit_csv_sha256": _sha256(audit_path),
        "post_run_policy_redesign_permitted": False,
    }
    contract_path = output_dir / "fitted_transformed_feature_contract.json"
    _write_json(contract_path, contract)
    if contract["status"] != "PASS":
        raise FrozenProtocolError(
            "Fitted transformed feature leakage audit failed closed: "
            + ", ".join(contract["blocked_transformed_feature_names"])
        )
    return {
        "fitted_transformed_feature_audit_sha256": _sha256(audit_path),
        "fitted_transformed_feature_contract_sha256": _sha256(contract_path),
    }


def _normalized_semantic_name(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    return re.sub(r"[^0-9a-z]+", "_", text).strip("_")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: Any) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _index_sha256(indices: np.ndarray) -> str:
    canonical = "\n".join(str(int(value)) for value in np.asarray(indices, dtype=int))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_create_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        payload, ensure_ascii=False, indent=2, default=_json_default
    ).encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        # A process crash may leave a partial file; that conservative residue
        # intentionally continues to block access.  For an in-process write
        # error before exposure, remove only the file this call just created.
        path.unlink(missing_ok=True)
        raise
    _fsync_directory(path.parent)


def _atomic_replace_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex[:8]}")
    encoded = json.dumps(
        payload, ensure_ascii=False, indent=2, default=_json_default
    ).encode("utf-8")
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_access_ledger(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrozenProtocolError(
            f"The durable final-test access ledger exists but is unreadable; access remains blocked: {path}"
        ) from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != "final-test-access-ledger-v2"
    ):
        raise FrozenProtocolError(
            f"The durable final-test access ledger is malformed: {path}"
        )
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def _json_default(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    raise TypeError(f"Cannot JSON-serialize {type(value).__name__}")
