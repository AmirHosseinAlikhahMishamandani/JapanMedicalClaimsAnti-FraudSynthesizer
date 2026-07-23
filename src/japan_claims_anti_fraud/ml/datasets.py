"""Dataset loading and ML matrix preparation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from japan_claims_anti_fraud.features.leakage_scanner import feature_columns


class FeatureContractError(ValueError):
    """Raised before fitting when the value-level feature contract is invalid."""


def load_claim_feature_mart(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def validate_feature_contract_for_training(
    feature_mart_path: str | Path,
    *,
    frame: pd.DataFrame | None = None,
    target_col: str = "is_fraud",
) -> dict[str, object]:
    """Bind the exact training matrix to a passed categorical-value audit."""

    mart_path = Path(feature_mart_path)
    contract_path = mart_path.parent / "final_feature_contract_audit.json"
    if not contract_path.is_file():
        raise FeatureContractError(
            "Training is blocked because final_feature_contract_audit.json "
            f"is missing beside {mart_path.name}."
        )
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FeatureContractError(
            f"Training feature contract is unreadable: {contract_path}"
        ) from exc
    if not isinstance(contract, dict):
        raise FeatureContractError("Training feature contract must be a JSON object.")

    expected_status = all(
        [
            contract.get("schema_version") == "final-feature-contract-audit-v1",
            contract.get("status") == "PASS",
            contract.get("fail_closed") is True,
            contract.get("default_injected_only_action") == "block_run",
            int(contract.get("blocked_model_value_count", -1)) == 0,
            not contract.get("missing_policy_features"),
            not contract.get("missing_projection_features"),
            contract.get("feature_retention_decision_uses_final_period_labels")
            is False,
            contract.get("evaluation_target_column_read_for_contract_decision")
            is False,
        ]
    )
    if not expected_status:
        raise FeatureContractError(
            "Training is blocked because the categorical feature contract "
            "does not have a fail-closed PASS disposition."
        )
    if contract.get("feature_mart_filename") != mart_path.name:
        raise FeatureContractError(
            "Training feature-mart filename does not match its categorical contract."
        )
    if contract.get("feature_mart_sha256") != _sha256(mart_path):
        raise FeatureContractError(
            "Training feature-mart hash does not match its categorical contract."
        )

    data = frame if frame is not None else load_claim_feature_mart(mart_path)
    actual_features = feature_columns(data, target_col=target_col)
    declared_features = contract.get("final_model_features")
    if (
        not isinstance(declared_features, list)
        or declared_features != actual_features
        or int(contract.get("final_model_feature_count", -1))
        != len(actual_features)
    ):
        raise FeatureContractError(
            "The exact model matrix differs from the audited final feature list."
        )

    declared_hashes = contract.get("categorical_artifact_sha256")
    if not isinstance(declared_hashes, dict):
        raise FeatureContractError(
            "Categorical provenance artifact hashes are absent from the contract."
        )
    for name in [
        "model_categorical_value_provenance.csv",
        "clean_vs_injected_categorical_vocabulary.csv",
        "fraud_created_model_value_audit.csv",
    ]:
        path = mart_path.parent / name
        if not path.is_file() or declared_hashes.get(name) != _sha256(path):
            raise FeatureContractError(
                f"Categorical provenance artifact is missing or changed: {name}"
            )
    remediation_binding = contract.get("episode_semantics_remediation")
    if not isinstance(remediation_binding, dict):
        raise FeatureContractError(
            "Episode-semantics remediation binding is absent from the contract."
        )
    remediation_audit = (
        mart_path.parent / "episode_semantics_remediation_audit.csv"
    )
    remediation_summary_path = (
        mart_path.parent / "episode_semantics_remediation_summary.json"
    )
    try:
        remediation_summary = json.loads(
            remediation_summary_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise FeatureContractError(
            "Episode-semantics remediation summary is unreadable."
        ) from exc
    if (
        not remediation_audit.is_file()
        or remediation_binding.get("raw_private_audit_sha256")
        != _sha256(remediation_audit)
        or remediation_binding.get("public_summary_sha256")
        != _sha256(remediation_summary_path)
        or remediation_binding.get("status") != "PASS"
        or remediation_binding.get("target_or_evaluation_labels_used")
        is not False
        or not isinstance(remediation_summary, dict)
        or remediation_summary.get("status") != "PASS"
        or remediation_summary.get("target_or_evaluation_labels_used")
        is not False
        or remediation_summary.get("raw_private_audit_sha256")
        != _sha256(remediation_audit)
        or remediation_summary.get(
            "row_level_identifiers_in_public_summary"
        )
        is not False
    ):
        raise FeatureContractError(
            "Episode-semantics remediation evidence is missing, stale, "
            "target-derived, or not public-summary safe."
        )

    provenance_path = (
        mart_path.parent / "model_categorical_value_provenance.csv"
    )
    try:
        provenance = pd.read_csv(provenance_path, low_memory=False)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise FeatureContractError(
            "Categorical provenance rows are unreadable."
        ) from exc
    required = {
        "feature_name",
        "model_visible_status",
        "allowed_status",
        "scientific_rationale",
        "final_disposition",
    }
    if required - set(provenance.columns):
        raise FeatureContractError(
            "Categorical provenance rows lack required contract fields."
        )
    visible = provenance[
        provenance["model_visible_status"].astype(str).eq("MODEL_VISIBLE")
    ]
    if visible.empty or visible["allowed_status"].astype(str).eq("BLOCKED").any():
        raise FeatureContractError(
            "Categorical provenance contains no visible values or contains a "
            "blocked model-visible value."
        )
    if (
        set(visible["feature_name"].astype(str))
        != set(contract.get("categorical_model_features", []))
        or visible["scientific_rationale"].fillna("").astype(str).str.strip().eq("").any()
    ):
        raise FeatureContractError(
            "Categorical provenance does not exactly cover the declared "
            "model-visible categorical fields."
        )
    return contract


def prepare_xy(df: pd.DataFrame, target_col: str = "is_fraud") -> tuple[pd.DataFrame, pd.Series, list[str]]:
    if target_col not in df.columns:
        raise ValueError(f"Target column not found: {target_col}")

    cols = feature_columns(df, target_col=target_col)
    X = prepare_features(df, cols)

    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)
    return X, y, cols


def prepare_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Apply the fixed preprocessing-input schema chosen on development data."""

    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Fixed feature columns missing from frame: {missing}")
    X = df[columns].copy(deep=True)

    object_cols = X.select_dtypes(include=["object", "string", "category"]).columns
    for col in object_cols:
        X[col] = X[col].fillna("").astype(str)

    bool_cols = X.select_dtypes(include=["bool"]).columns
    for col in bool_cols:
        X[col] = X[col].astype(int)

    return X


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
