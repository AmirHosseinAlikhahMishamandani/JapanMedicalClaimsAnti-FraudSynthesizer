"""Predeclared development-only generalization challenges."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.ml.evaluate import evaluate_scores
from japan_claims_anti_fraud.ml.models import get_model, make_tabular_pipeline
from japan_claims_anti_fraud.ml.topk_optimizer import exact_top_k_row


def unseen_fraud_type_challenge(
    frame: pd.DataFrame,
    X: pd.DataFrame,
    *,
    development_fold: dict[str, object],
    model_name: str,
    selected_params: dict[str, object] | None = None,
    target_col: str = "is_fraud",
    fraud_type_col: str = "fraud_type_label",
    stable_id_col: str = "claim_id",
    random_seed: int = 42,
) -> pd.DataFrame:
    """Evaluate types absent from training on a later development fold."""

    if fraud_type_col not in frame.columns:
        return pd.DataFrame([{"status": "SKIPPED_MISSING_FRAUD_TYPE_LABEL", "evaluation_scope": "development_only"}])
    train_idx = np.asarray(development_fold["train_idx"], dtype=int)
    test_idx = np.asarray(development_fold["test_idx"], dtype=int)
    labels = pd.to_numeric(frame[target_col], errors="coerce").fillna(0).astype(int)
    types = _fraud_types(frame.loc[labels.eq(1), fraud_type_col])
    if not types:
        return pd.DataFrame([{"status": "SKIPPED_NO_FRAUD_TYPES", "evaluation_scope": "development_only"}])
    amounts = _amounts(frame)
    params = {key: value for key, value in (selected_params or {}).items() if value is not None}
    rows: list[dict[str, object]] = []
    type_values = frame[fraud_type_col].fillna("").astype(str)
    for offset, fraud_type in enumerate(types):
        heldout_mask = type_values.str.split("|").apply(lambda values: fraud_type in values)
        challenge_train = train_idx[~heldout_mask.loc[train_idx].to_numpy()]
        challenge_test = test_idx[(labels.loc[test_idx].eq(0) | heldout_mask.loc[test_idx]).to_numpy()]
        y_train = labels.loc[challenge_train]
        y_test = labels.loc[challenge_test]
        heldout_positives = int((y_test.eq(1) & heldout_mask.loc[challenge_test]).sum())
        if len(challenge_train) == 0 or len(challenge_test) == 0 or y_train.nunique() < 2 or y_test.nunique() < 2 or heldout_positives == 0:
            rows.append(
                {
                    "fraud_type": fraud_type,
                    "status": "SKIPPED_INSUFFICIENT_CLASS_SUPPORT",
                    "train_rows": int(len(challenge_train)),
                    "test_rows": int(len(challenge_test)),
                    "heldout_type_test_positives": heldout_positives,
                    "evaluation_scope": "development_late_temporal_fold",
                }
            )
            continue
        model = make_tabular_pipeline(get_model(model_name, random_seed=random_seed + offset), X.loc[challenge_train])
        if params:
            model.set_params(**params)
        model.fit(X.loc[challenge_train], y_train)
        scores = model.predict_proba(X.loc[challenge_test])[:, 1]
        metrics, topk = evaluate_scores(
            y_test,
            scores,
            amounts.loc[challenge_test],
            [0.01, 0.05, 0.10],
            stable_ids=frame.loc[challenge_test, stable_id_col],
        )
        rows.append(
            {
                "fraud_type": fraud_type,
                "status": "RUN",
                "model": model_name,
                "selected_hyperparameters": json.dumps(params, ensure_ascii=False, sort_keys=True),
                "train_rows": int(len(challenge_train)),
                "test_rows": int(len(challenge_test)),
                "train_heldout_type_positives": int((labels.loc[challenge_train].eq(1) & heldout_mask.loc[challenge_train]).sum()),
                "heldout_type_test_positives": heldout_positives,
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "precision_at_1pct": float(
                    exact_top_k_row(
                        topk,
                        0.01,
                        context="unseen-fraud challenge top-k metrics",
                    )["precision_at_k"]
                ),
                "evaluation_scope": "development_late_temporal_fold",
            }
        )
    return pd.DataFrame(rows)


def shifted_distribution_challenge(
    frame: pd.DataFrame,
    X: pd.DataFrame,
    *,
    development_fold: dict[str, object],
    model_name: str,
    selected_params: dict[str, object] | None = None,
    target_col: str = "is_fraud",
    stable_id_col: str = "claim_id",
    random_seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply a deterministic, declared utilization/missingness stress test."""

    train_idx = np.asarray(development_fold["train_idx"], dtype=int)
    test_idx = np.asarray(development_fold["test_idx"], dtype=int)
    labels = pd.to_numeric(frame[target_col], errors="coerce").fillna(0).astype(int)
    if labels.loc[train_idx].nunique() < 2 or labels.loc[test_idx].nunique() < 2:
        return (
            pd.DataFrame([{"status": "SKIPPED_INSUFFICIENT_CLASS_SUPPORT", "evaluation_scope": "development_only"}]),
            {"status": "SKIPPED_INSUFFICIENT_CLASS_SUPPORT"},
        )
    params = {key: value for key, value in (selected_params or {}).items() if value is not None}
    model = make_tabular_pipeline(get_model(model_name, random_seed=random_seed), X.loc[train_idx])
    if params:
        model.set_params(**params)
    model.fit(X.loc[train_idx], labels.loc[train_idx])
    base = X.loc[test_idx].copy()
    shifted, shift_spec = _apply_declared_shift(base, frame.loc[test_idx, stable_id_col])
    amounts = _amounts(frame).loc[test_idx]
    rows = []
    for scenario, features in [("observed_development_fold", base), ("declared_covariate_shift", shifted)]:
        scores = model.predict_proba(features)[:, 1]
        metrics, topk = evaluate_scores(
            labels.loc[test_idx],
            scores,
            amounts,
            [0.01, 0.05, 0.10],
            stable_ids=frame.loc[test_idx, stable_id_col],
        )
        rows.append(
            {
                "scenario": scenario,
                "status": "RUN",
                "model": model_name,
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "brier_score": metrics["brier_score"],
                "precision_at_1pct": float(
                    exact_top_k_row(
                        topk,
                        0.01,
                        context="shift challenge top-k metrics",
                    )["precision_at_k"]
                ),
                "test_rows": int(len(test_idx)),
                "evaluation_scope": "development_late_temporal_fold",
            }
        )
    result = pd.DataFrame(rows)
    baseline = float(result.loc[result["scenario"] == "observed_development_fold", "pr_auc"].iloc[0])
    result["pr_auc_delta_vs_observed"] = result["pr_auc"] - baseline
    return result, shift_spec


def _apply_declared_shift(X: pd.DataFrame, stable_ids: pd.Series) -> tuple[pd.DataFrame, dict[str, object]]:
    shifted = X.copy()
    amount_columns = [
        column
        for column in shifted.columns
        if pd.api.types.is_numeric_dtype(shifted[column])
        and any(token in column.lower() for token in ["point", "amount", "count", "utilization"])
    ]
    selected = sorted(amount_columns)[:8]
    for column in selected:
        shifted[column] = pd.to_numeric(shifted[column], errors="coerce") * 1.25
    id_hash = pd.util.hash_pandas_object(pd.Series(stable_ids).astype(str), index=False).to_numpy(dtype=np.uint64)
    missing_mask = id_hash % 10 == 0
    missing_columns = selected[: min(3, len(selected))]
    for column in missing_columns:
        shifted.loc[missing_mask, column] = np.nan
    specification = {
        "status": "RUN",
        "challenge_type": "controlled_covariate_shift",
        "amount_and_utilization_multiplier": 1.25,
        "multiplied_features": selected,
        "deterministic_missingness_fraction_target": 0.10,
        "missingness_features": missing_columns,
        "missingness_rows_realized": int(missing_mask.sum()),
        "labels_modified": False,
        "claim_order_modified": False,
        "used_for_model_or_threshold_selection": False,
    }
    return shifted, specification


def _fraud_types(series: pd.Series) -> list[str]:
    values = series.fillna("").astype(str).str.split("|").explode()
    return sorted(value for value in values.unique() if value)


def _amounts(frame: pd.DataFrame) -> pd.Series:
    if "fraud_amount_yen" not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame["fraud_amount_yen"], errors="coerce").fillna(0.0)
