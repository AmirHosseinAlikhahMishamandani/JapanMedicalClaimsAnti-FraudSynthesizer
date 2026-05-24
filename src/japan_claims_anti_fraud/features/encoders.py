"""Small deterministic encoders for dependency-light models."""

from __future__ import annotations

import pandas as pd


def one_hot_encode(df: pd.DataFrame, categorical_columns: list[str] | None = None) -> pd.DataFrame:
    categorical_columns = categorical_columns or [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("string")]
    return pd.get_dummies(df, columns=[c for c in categorical_columns if c in df.columns], dummy_na=False)


def ordinal_encode(df: pd.DataFrame, categorical_columns: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    out = df.copy()
    mappings: dict[str, dict[str, int]] = {}
    categorical_columns = categorical_columns or [c for c in out.columns if out[c].dtype == object or str(out[c].dtype).startswith("string")]
    for column in categorical_columns:
        values = sorted(out[column].astype(str).fillna("").unique().tolist())
        mapping = {value: i for i, value in enumerate(values)}
        out[column] = out[column].astype(str).map(mapping).fillna(-1).astype(int)
        mappings[column] = mapping
    return out, mappings
