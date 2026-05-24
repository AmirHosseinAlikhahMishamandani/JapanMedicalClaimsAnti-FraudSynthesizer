"""Mutation-audit helpers for fraud label provenance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_AUDIT_COLUMNS = {
    "mutation_id",
    "fraud_type",
    "table_name",
    "primary_key",
    "claim_id",
    "patient_id",
    "provider_id",
    "before_value",
    "after_value",
    "delta_points",
    "delta_yen",
    "mutation_reason",
    "rule_version",
    "seed",
}


def load_mutation_audit(path: str | Path) -> pd.DataFrame:
    audit = pd.read_csv(path, dtype={"mutation_id": "string", "claim_id": "string"})
    validate_mutation_audit(audit)
    return audit


def validate_mutation_audit(audit: pd.DataFrame) -> None:
    missing = REQUIRED_AUDIT_COLUMNS - set(audit.columns)
    if missing:
        raise ValueError(f"fraud mutation audit missing columns: {sorted(missing)}")
    if audit["mutation_id"].duplicated().any():
        raise ValueError("mutation_id must be unique.")
    delta = pd.to_numeric(audit["delta_points"], errors="coerce")
    if delta.isna().any() or (delta < 0).any():
        raise ValueError("delta_points must be non-negative.")


def validate_label_audit_links(labels: pd.DataFrame, audit: pd.DataFrame) -> None:
    if "mutation_id" not in labels.columns:
        raise ValueError("fraud labels must include mutation_id.")
    missing = set(labels["mutation_id"].astype(str)) - set(audit["mutation_id"].astype(str))
    if missing:
        raise ValueError(f"fraud labels reference missing mutation audit IDs: {sorted(missing)[:5]}")
