"""Nested cross-validation for journal-style model selection."""

from __future__ import annotations

import pandas as pd
import numpy as np

from japan_claims_anti_fraud.ml.evaluate import evaluate_scores
from japan_claims_anti_fraud.ml.hyperparameter_search import SearchResult, run_hyperparameter_search
from japan_claims_anti_fraud.ml.metric_contract import MetricResolutionError
from japan_claims_anti_fraud.ml.models import get_model, make_tabular_pipeline
from japan_claims_anti_fraud.ml.splitters import temporal_blocked_folds
from japan_claims_anti_fraud.ml.topk_optimizer import exact_top_k_row


def nested_cross_validate(
    X: pd.DataFrame,
    y,
    model_names: list[str],
    *,
    fraud_amounts=None,
    outer_folds: int = 5,
    inner_folds: int = 3,
    inner_trials: int = 5,
    random_seed: int = 42,
    objective: str = "maximize_pr_auc",
    meta: pd.DataFrame | None = None,
    outer_strategy: str = "temporal_blocked",
    inner_strategy: str = "temporal_blocked",
    group_col: str | None = None,
    embargo_days: int = 0,
    strict_temporal: bool = False,
) -> pd.DataFrame:
    X = pd.DataFrame(X).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True).astype(int)
    meta = pd.DataFrame(index=X.index) if meta is None else pd.DataFrame(meta).reset_index(drop=True)
    meta = meta.loc[:, ~meta.columns.duplicated()]
    amounts = pd.Series(fraud_amounts).reset_index(drop=True) if fraud_amounts is not None else pd.Series(0.0, index=y.index)
    min_class_count = int(y.value_counts().min())
    if min_class_count < 2:
        raise ValueError("Nested CV requires at least two examples in every target class.")
    folds = _outer_folds(
        meta,
        y,
        outer_folds,
        outer_strategy,
        group_col,
        embargo_days,
        random_seed,
        strict_temporal=strict_temporal,
        min_train_temporal_folds=inner_folds if strict_temporal else 0,
    )
    if strict_temporal:
        _validate_manuscript_cv_folds(folds, min_folds=outer_folds, strategy_name="outer")
    rows: list[dict[str, object]] = []
    for fold in folds:
        fold_id = int(fold["fold_id"])
        train_idx = np.asarray(fold["train_idx"], dtype=int)
        test_idx = np.asarray(fold["test_idx"], dtype=int)
        for model_name in model_names:
            try:
                inner_folds_payload = _inner_folds(
                    meta.loc[train_idx].reset_index(drop=True),
                    y.loc[train_idx].reset_index(drop=True),
                    inner_folds,
                    inner_strategy,
                    group_col,
                    embargo_days,
                    random_seed + fold_id,
                    strict_temporal=strict_temporal,
                )
                search = run_hyperparameter_search(
                    model_name,
                    X.loc[train_idx],
                    y.loc[train_idx],
                    fraud_amounts=amounts.loc[train_idx],
                    n_trials=_effective_inner_trials(inner_trials, len(train_idx)),
                    inner_folds=inner_folds,
                    random_seed=random_seed + fold_id,
                    objective=objective,
                    outer_test_indices=set(map(int, test_idx)),
                    folds=inner_folds_payload,
                )
            except MetricResolutionError:
                raise
            except ValueError:
                if strict_temporal:
                    raise
                search = SearchResult(model_name=model_name, best_params={}, best_value=float("nan"), trials=[])
            estimator = get_model(model_name, random_seed=random_seed + fold_id)
            model = make_tabular_pipeline(estimator, X.loc[train_idx])
            model.set_params(**{key: value for key, value in search.best_params.items() if value is not None})
            model.fit(X.loc[train_idx], y.loc[train_idx])
            scores = model.predict_proba(X.loc[test_idx])[:, 1]
            metrics, topk = evaluate_scores(y.loc[test_idx], scores, amounts.loc[test_idx])
            metrics.update(
                {
                    "outer_fold": fold_id,
                    "model": model_name,
                    "best_params": search.best_params,
                    "inner_best_value": search.best_value,
                    "outer_test_rows": len(test_idx),
                    "train_start_date": fold.get("train_start_date", ""),
                    "train_end_date": fold.get("train_end_date", ""),
                    "test_start_date": fold.get("test_start_date", ""),
                    "test_end_date": fold.get("test_end_date", ""),
                    "outer_test_overlap": int(fold.get("outer_test_overlap", 0)),
                    "dropped_group_overlap_rows": int(fold.get("dropped_group_overlap_rows", 0)),
                }
            )
            if not topk.empty:
                top1 = exact_top_k_row(
                    topk,
                    0.01,
                    context="nested cross-validation top-k metrics",
                ).to_dict()
                metrics.update({f"topk_{k}": v for k, v in top1.items()})
            rows.append(metrics)
    return pd.DataFrame(rows)


def _effective_inner_trials(requested_trials: int, train_rows: int) -> int:
    if train_rows >= 100_000:
        return min(requested_trials, 3)
    if train_rows >= 50_000:
        return min(requested_trials, 5)
    return requested_trials


def _outer_folds(
    meta: pd.DataFrame,
    y: pd.Series,
    outer_folds: int,
    strategy: str,
    group_col: str | None,
    embargo_days: int,
    random_seed: int,
    *,
    strict_temporal: bool = False,
    min_train_temporal_folds: int = 0,
) -> list[dict[str, object]]:
    frame = meta.copy()
    frame = frame.loc[:, ~frame.columns.duplicated()]
    frame["is_fraud"] = y.to_numpy()
    if strategy == "temporal_blocked":
        if "claim_date" not in frame.columns:
            if strict_temporal:
                raise ValueError("manuscript CV requires claim_date for temporal_blocked outer folds")
        else:
            folds = temporal_blocked_folds(
                frame,
                n_folds=outer_folds + max(int(min_train_temporal_folds), 0) + (1 if strict_temporal else 0),
                group_col=group_col or None,
                embargo_days=embargo_days,
                target_col="is_fraud",
            )
            if folds:
                return _select_outer_folds_with_history(folds, outer_folds)
            if strict_temporal:
                raise ValueError("manuscript CV could not build temporal_blocked outer folds")
    if strict_temporal:
        raise ValueError("manuscript CV forbids fallback to random StratifiedKFold")
    if strategy == "temporal_blocked" and "claim_date" in frame.columns:
        folds = temporal_blocked_folds(
            frame,
            n_folds=outer_folds + max(int(min_train_temporal_folds), 0) + (1 if strict_temporal else 0),
            group_col=group_col or None,
            embargo_days=embargo_days,
            target_col="is_fraud",
        )
        if folds:
            return _select_outer_folds_with_history(folds, outer_folds)
    from sklearn.model_selection import StratifiedKFold

    folds = []
    splitter = StratifiedKFold(n_splits=min(outer_folds, int(y.value_counts().min())), shuffle=True, random_state=random_seed)
    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(frame, y), start=1):
        folds.append({"fold_id": fold_id, "train_idx": train_idx, "test_idx": test_idx, "outer_test_overlap": 0})
    return folds


def _select_outer_folds_with_history(folds: list[dict[str, object]], outer_folds: int) -> list[dict[str, object]]:
    eligible = [
        fold
        for fold in folds
        if 0 < int(fold.get("train_positive", 0) or 0) < int(fold.get("train_rows", 0) or 0)
        and 0 < int(fold.get("test_positive", 0) or 0) < int(fold.get("test_rows", 0) or 0)
    ]
    pool = eligible if len(eligible) >= int(outer_folds) else folds
    selected = pool[-int(outer_folds):] if len(pool) > int(outer_folds) else pool
    renumbered: list[dict[str, object]] = []
    for fold_id, fold in enumerate(selected, start=1):
        item = dict(fold)
        item["fold_id"] = fold_id
        renumbered.append(item)
    return renumbered


def _inner_folds(
    meta: pd.DataFrame,
    y: pd.Series,
    inner_folds: int,
    strategy: str,
    group_col: str | None,
    embargo_days: int,
    random_seed: int,
    *,
    strict_temporal: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, dict[str, object]]] | None:
    frame = meta.copy()
    frame = frame.loc[:, ~frame.columns.duplicated()]
    frame["is_fraud"] = y.to_numpy()
    if strategy == "temporal_blocked":
        if "claim_date" not in frame.columns:
            if strict_temporal:
                raise ValueError("manuscript CV requires claim_date for temporal_blocked inner folds")
            return None
        folds = temporal_blocked_folds(
            frame,
            n_folds=inner_folds,
            group_col=group_col or None,
            embargo_days=embargo_days,
            target_col="is_fraud",
        )
        if folds:
            if strict_temporal:
                _validate_manuscript_cv_folds(folds, min_folds=inner_folds, strategy_name="inner")
            return [(np.asarray(fold["train_idx"], dtype=int), np.asarray(fold["test_idx"], dtype=int), fold) for fold in folds]
        if strict_temporal:
            raise ValueError("manuscript CV could not build temporal_blocked inner folds")
    return None


def _validate_manuscript_cv_folds(folds: list[dict[str, object]], *, min_folds: int, strategy_name: str) -> None:
    if len(folds) < int(min_folds):
        raise ValueError(f"manuscript CV requires {min_folds} {strategy_name} temporal folds; built {len(folds)}")
    overlap = [fold for fold in folds if int(fold.get("outer_test_overlap", 0) or 0) > 0]
    if overlap:
        raise ValueError(f"manuscript CV {strategy_name} folds retain group overlap")
    zero_positive = [
        fold
        for fold in folds
        if int(fold.get("train_positive", 0) or 0) <= 0 or int(fold.get("test_positive", 0) or 0) <= 0
    ]
    if zero_positive:
        raise ValueError(f"manuscript CV {strategy_name} folds contain zero-positive train/test partitions")
    single_class = [
        fold
        for fold in folds
        if int(fold.get("train_positive", 0) or 0) >= int(fold.get("train_rows", 0) or 0)
        or int(fold.get("test_positive", 0) or 0) >= int(fold.get("test_rows", 0) or 0)
    ]
    if single_class:
        raise ValueError(f"manuscript CV {strategy_name} folds contain single-class train/test partitions")
