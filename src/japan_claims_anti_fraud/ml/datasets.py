"""Dataset loading and ML matrix preparation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from japan_claims_anti_fraud.features.leakage_scanner import feature_columns


def load_claim_feature_mart(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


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
