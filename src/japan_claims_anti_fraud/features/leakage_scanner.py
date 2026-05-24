"""Leakage scanner for fraud-detection feature inputs."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


LEAKAGE_TOKENS = (
    "fraud",
    "label",
    "mutation",
    "upcoded",
    "injected",
    "rule",
    "target",
    "delta",
    "after_value",
    "before_value",
    "fraud_amount",
    "provider_fraud_claims",
    "patient_fraud_claims",
    "future_aggregate",
    "post_injection",
)
RAW_ID_COLUMNS = {"claim_id", "patient_id", "provider_id", "episode_id", "mutation_id"}
RAW_DATE_COLUMNS = {
    "claim_date",
    "episode_start_date",
    "episode_end_date",
    "service_date",
    "submission_month",
}


@dataclass(frozen=True)
class LeakageScanResult:
    blocked_columns: list[str]
    textual_leakage_columns: list[str]

    @property
    def passed(self) -> bool:
        return not self.blocked_columns and not self.textual_leakage_columns


def scan_feature_columns(df: pd.DataFrame, *, allowed_targets: set[str] | None = None, allow_group_ids: bool = False) -> LeakageScanResult:
    allowed_targets = allowed_targets or set()
    blocked: list[str] = []
    pattern = re.compile("|".join(re.escape(token) for token in LEAKAGE_TOKENS), re.IGNORECASE)
    for column in df.columns:
        if column in allowed_targets:
            continue
        if pattern.search(str(column)):
            blocked.append(str(column))
        elif not allow_group_ids and column in RAW_ID_COLUMNS:
            blocked.append(str(column))
        elif column in RAW_DATE_COLUMNS:
            blocked.append(str(column))

    textual: list[str] = []
    object_cols = [c for c in df.columns if c not in allowed_targets and (df[c].dtype == object or str(df[c].dtype).startswith("string"))]
    for column in object_cols:
        if df[column].astype(str).str.contains(pattern, na=False).any():
            textual.append(str(column))
    return LeakageScanResult(sorted(set(blocked)), sorted(set(textual)))


def assert_no_leakage(df: pd.DataFrame, *, allowed_targets: set[str] | None = None, allow_group_ids: bool = False) -> None:
    result = scan_feature_columns(df, allowed_targets=allowed_targets, allow_group_ids=allow_group_ids)
    if not result.passed:
        raise ValueError(f"Leakage detected. Columns={result.blocked_columns}; text={result.textual_leakage_columns}")


def feature_columns(df: pd.DataFrame, target_col: str = "is_fraud") -> list[str]:
    blocked = set(RAW_ID_COLUMNS) | set(RAW_DATE_COLUMNS) | {target_col, "fraud_amount_yen", "fraud_amount_points", "fraud_type"}
    scan = scan_feature_columns(df.drop(columns=[c for c in [target_col] if c in df.columns]), allow_group_ids=False)
    blocked.update(scan.blocked_columns)
    return [c for c in df.columns if c not in blocked]
