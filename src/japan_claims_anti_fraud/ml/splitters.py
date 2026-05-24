"""Leakage-safe data split strategies."""

from __future__ import annotations

import numpy as np
import pandas as pd


def train_test_split_indices(
    df: pd.DataFrame,
    strategy: str = "random_stratified",
    target_col: str = "is_fraud",
    test_size: float = 0.2,
    random_seed: int = 42,
    holdout_value: str | None = None,
    strict: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_seed)
    n = len(df)
    if n == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    if strategy in {"random_stratified", "stratified_random"}:
        train, test = [], []
        for _, group in df.groupby(target_col, dropna=False):
            idx = group.index.to_numpy()
            rng.shuffle(idx)
            cut = max(1, int(round(len(idx) * test_size))) if len(idx) > 1 else 0
            test.extend(idx[:cut])
            train.extend(idx[cut:])
        return np.array(sorted(train), dtype=int), np.array(sorted(test), dtype=int)
    if strategy == "patient_group":
        _require_columns(df, ["patient_id"], strict)
        return _group_holdout(df, "patient_id", test_size, rng)
    if strategy == "provider_group":
        _require_columns(df, ["provider_id"], strict)
        return _group_holdout(df, "provider_id", test_size, rng)
    if strategy == "prefecture_holdout":
        col = "provider_prefecture" if "provider_prefecture" in df.columns else "patient_prefecture"
        _require_columns(df, [col], strict)
        values = df[col].astype(str).unique()
        holdout = holdout_value or str(values[0])
        test_mask = df[col].astype(str) == holdout
        return df.index[~test_mask].to_numpy(), df.index[test_mask].to_numpy()
    if strategy == "fraud_type_holdout":
        fraud_type_col = "fraud_type_label" if "fraud_type_label" in df.columns else "fraud_type"
        if fraud_type_col not in df.columns:
            _require_columns(df, ["fraud_type_label"], strict)
            return train_test_split_indices(df, "random_stratified", target_col, test_size, random_seed)
        fraud_types = df.loc[df[target_col] == 1, fraud_type_col].dropna().astype(str)
        holdout = holdout_value or str(fraud_types.head(1).squeeze())
        test_mask = df[fraud_type_col].astype(str).str.split("|").apply(lambda values: holdout in values)
        return df.index[~test_mask].to_numpy(), df.index[test_mask].to_numpy()
    if strategy == "temporal":
        _require_columns(df, ["claim_date"], strict)
        dates = pd.to_datetime(df["claim_date"], errors="coerce")
        cutoff = dates.quantile(1 - test_size)
        test_mask = dates >= cutoff
        return df.index[~test_mask].to_numpy(), df.index[test_mask].to_numpy()
    if strategy == "temporal_blocked":
        folds = temporal_blocked_folds(
            df,
            n_folds=max(2, int(round(1 / max(test_size, 1e-9)))),
            target_col=target_col,
        )
        if not folds:
            return train_test_split_indices(df, "temporal", target_col, test_size, random_seed, holdout_value, strict)
        fold = folds[-1]
        return fold["train_idx"], fold["test_idx"]
    raise ValueError(f"Unknown split strategy: {strategy}")


def temporal_blocked_folds(
    df: pd.DataFrame,
    *,
    n_folds: int = 5,
    date_col: str = "claim_date",
    group_col: str | None = None,
    embargo_days: int = 0,
    target_col: str = "is_fraud",
) -> list[dict[str, object]]:
    _require_columns(df, [date_col], strict=True)
    frame = df.copy()
    frame["_date"] = pd.to_datetime(frame[date_col], errors="coerce")
    frame = frame.dropna(subset=["_date"]).sort_values("_date").copy()
    if frame.empty:
        return []
    unique_dates = pd.Series(frame["_date"].dt.normalize().unique()).sort_values().to_numpy()
    block_count = min(max(int(n_folds) + 1, 2), len(unique_dates))
    blocks = [block for block in np.array_split(unique_dates, block_count) if len(block)]
    folds: list[dict[str, object]] = []
    for source_block_id, block in enumerate(blocks, start=1):
        test_start = pd.Timestamp(block[0])
        test_end = pd.Timestamp(block[-1])
        embargo_start = test_start - pd.Timedelta(days=int(embargo_days))
        train_mask = frame["_date"] < embargo_start
        test_mask = (frame["_date"] >= test_start) & (frame["_date"] <= test_end)
        test_groups: set[str] = set()
        dropped_overlap = 0
        if group_col and group_col in frame.columns:
            test_groups = set(frame.loc[test_mask, group_col].astype(str))
            dropped_overlap = int(frame.loc[train_mask, group_col].astype(str).isin(test_groups).sum())
            train_mask &= ~frame[group_col].astype(str).isin(test_groups)
        train_idx = frame.loc[train_mask].index.to_numpy(dtype=int)
        test_idx = frame.loc[test_mask].index.to_numpy(dtype=int)
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        train_dates = frame.loc[train_idx, "_date"]
        test_dates = frame.loc[test_idx, "_date"]
        overlap_after = 0
        if group_col and group_col in frame.columns:
            overlap_after = len(set(frame.loc[train_idx, group_col].astype(str)).intersection(test_groups))
        train_positive = int(pd.to_numeric(df.loc[train_idx, target_col], errors="coerce").fillna(0).sum()) if target_col in df.columns else 0
        test_positive = int(pd.to_numeric(df.loc[test_idx, target_col], errors="coerce").fillna(0).sum()) if target_col in df.columns else 0
        folds.append(
            {
                "fold_id": len(folds) + 1,
                "source_block_id": int(source_block_id),
                "train_idx": train_idx,
                "test_idx": test_idx,
                "train_start_date": train_dates.min().strftime("%Y-%m-%d"),
                "train_end_date": train_dates.max().strftime("%Y-%m-%d"),
                "test_start_date": test_dates.min().strftime("%Y-%m-%d"),
                "test_end_date": test_dates.max().strftime("%Y-%m-%d"),
                "embargo_days": int(embargo_days),
                "group_col": group_col or "",
                "outer_test_overlap": int(overlap_after),
                "dropped_group_overlap_rows": int(dropped_overlap),
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "train_positive": train_positive,
                "test_positive": test_positive,
            }
        )
    return folds


def _require_columns(df: pd.DataFrame, columns: list[str], strict: bool) -> None:
    missing = [column for column in columns if column not in df.columns]
    if strict and missing:
        raise ValueError(f"Split strategy requires missing column(s): {missing}")


def _group_holdout(df: pd.DataFrame, group_col: str, test_size: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    groups = df[group_col].astype(str).drop_duplicates().to_numpy()
    rng.shuffle(groups)
    n_test = max(1, int(round(len(groups) * test_size)))
    holdout = set(groups[:n_test])
    test_mask = df[group_col].astype(str).isin(holdout)
    return df.index[~test_mask].to_numpy(), df.index[test_mask].to_numpy()
