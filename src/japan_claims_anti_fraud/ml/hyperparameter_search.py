"""Small real hyperparameter search with deterministic trial sampling."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.ml.evaluate import pr_auc, roc_auc
from japan_claims_anti_fraud.ml.metric_contract import resolve_search_objective
from japan_claims_anti_fraud.ml.models import get_model, make_tabular_pipeline
from japan_claims_anti_fraud.ml.topk_optimizer import amount_recovered_at_k, precision_at_k


SEARCH_SPACES = {
    "LightGBM": {
        "model__num_leaves": [15, 31, 63],
        "model__max_depth": [-1, 4, 8],
        "model__learning_rate": [0.03, 0.06, 0.1],
        "model__n_estimators": [80, 120, 200],
        "model__min_child_samples": [10, 20, 40],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__reg_alpha": [0.0, 0.1],
        "model__reg_lambda": [0.0, 0.5, 1.0],
        "model__scale_pos_weight": [1.0, 5.0, 10.0],
    },
    "CatBoost": {
        "model__depth": [4, 6, 8],
        "model__learning_rate": [0.03, 0.06, 0.1],
        "model__iterations": [80, 120, 200],
        "model__l2_leaf_reg": [1, 3, 8],
        "model__border_count": [32, 64],
        "model__class_weights": [None, [1, 5], [1, 10]],
    },
    "XGBoost": {
        "model__max_depth": [3, 4, 6],
        "model__learning_rate": [0.03, 0.06, 0.1],
        "model__n_estimators": [80, 120, 200],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__min_child_weight": [1, 5],
        "model__gamma": [0, 1],
        "model__reg_alpha": [0.0, 0.1],
        "model__reg_lambda": [0.5, 1.0],
        "model__scale_pos_weight": [1.0, 5.0, 10.0],
    },
    "RandomForest": {
        "model__n_estimators": [60, 100, 160],
        "model__max_depth": [6, 10, None],
        "model__min_samples_leaf": [2, 5, 10],
        "model__class_weight": ["balanced", "balanced_subsample"],
    },
    "ExtraTrees": {
        "model__n_estimators": [60, 100, 160],
        "model__max_depth": [6, 10, None],
        "model__min_samples_leaf": [2, 5, 10],
        "model__class_weight": ["balanced"],
    },
    "LogisticRegression": {
        "model__C": [0.1, 1.0, 10.0],
        "model__class_weight": ["balanced", None],
    },
}


@dataclass(frozen=True)
class SearchResult:
    model_name: str
    best_params: dict[str, object]
    best_value: float
    trials: list[dict[str, object]] = field(default_factory=list)
    metric_name: str = ""
    metric_unit: str = ""


def get_search_space(model_name: str) -> dict[str, list[object]]:
    if model_name not in SEARCH_SPACES:
        raise ValueError(f"Unsupported model for hyperparameter search: {model_name}")
    return SEARCH_SPACES[model_name]


def run_hyperparameter_search(
    model_name: str,
    X: pd.DataFrame | None = None,
    y=None,
    *,
    fraud_amounts=None,
    n_trials: int = 10,
    inner_folds: int = 3,
    random_seed: int = 42,
    objective: str = "maximize_pr_auc",
    outer_test_indices: set[int] | None = None,
    folds: list[tuple[np.ndarray, np.ndarray, dict[str, object]]] | None = None,
    stable_ids=None,
) -> SearchResult:
    from sklearn.model_selection import ParameterSampler
    from sklearn.model_selection import StratifiedKFold

    objective_resolution = resolve_search_objective(
        objective,
        evaluation_scope="hyperparameter_search_inner_validation",
        originating_config="run_hyperparameter_search.objective",
    )
    if model_name not in SEARCH_SPACES:
        return SearchResult(
            model_name=model_name,
            best_params={},
            best_value=0.0,
            trials=[
                {
                    "trial": 0,
                    "params": {},
                    "value": None,
                    objective_resolution.metric_name: None,
                    "selection_metric": objective_resolution.metric_name,
                    "selection_metric_unit": objective_resolution.metric_unit,
                    "requested_objective": objective_resolution.requested_objective,
                    "skipped_reason": "no_search_space",
                }
            ],
            metric_name=objective_resolution.metric_name,
            metric_unit=objective_resolution.metric_unit,
        )
    space = get_search_space(model_name)
    sampled = list(ParameterSampler(space, n_iter=max(1, n_trials), random_state=random_seed))
    if X is None or y is None:
        return SearchResult(
            model_name=model_name,
            best_params=sampled[0],
            best_value=0.0,
            trials=[
                {
                    "trial": i,
                    "params": p,
                    "value": None,
                    objective_resolution.metric_name: None,
                    "selection_metric": objective_resolution.metric_name,
                    "selection_metric_unit": objective_resolution.metric_unit,
                    "requested_objective": objective_resolution.requested_objective,
                }
                for i, p in enumerate(sampled)
            ],
            metric_name=objective_resolution.metric_name,
            metric_unit=objective_resolution.metric_unit,
        )

    y_series = pd.Series(y).reset_index(drop=True)
    X_frame = pd.DataFrame(X).reset_index(drop=True)
    amount_series = pd.Series(fraud_amounts).reset_index(drop=True) if fraud_amounts is not None else pd.Series(0.0, index=y_series.index)
    stable_id_series = pd.Series(stable_ids).reset_index(drop=True) if stable_ids is not None else pd.Series(X_frame.index.astype(str), index=y_series.index)
    trials: list[dict[str, object]] = []
    best_value = -float("inf")
    best_params: dict[str, object] = sampled[0]
    min_class_count = int(y_series.value_counts().min()) if y_series.nunique() > 1 else 1
    n_splits = max(2, min(inner_folds, min_class_count)) if min_class_count >= 2 else 2
    if folds is not None:
        cv_folds = folds
    elif y_series.nunique() < 2:
        cv_folds = [(X_frame.index.to_numpy(), X_frame.index.to_numpy(), {})]
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
        cv_folds = [(train_idx, val_idx, {}) for train_idx, val_idx in splitter.split(X_frame, y_series)]

    for trial_id, params in enumerate(sampled):
        fold_values = []
        for fold_id, (train_idx, val_idx, fold_meta) in enumerate(cv_folds, start=1):
            estimator = get_model(model_name, random_seed=random_seed + trial_id + fold_id)
            model = make_tabular_pipeline(estimator, X_frame.loc[train_idx])
            model.set_params(**{key: value for key, value in params.items() if value is not None})
            model.fit(X_frame.loc[train_idx], y_series.loc[train_idx])
            scores = model.predict_proba(X_frame.loc[val_idx])[:, 1]
            value = _objective_value(
                objective_resolution.search_objective,
                y_series.loc[val_idx],
                scores,
                amount_series.loc[val_idx],
                stable_ids=stable_id_series.loc[val_idx],
            )
            fold_values.append(value)
            trials.append(
                {
                    "trial": trial_id,
                    "inner_fold": fold_id,
                    "params": params,
                    "value": value,
                    objective_resolution.metric_name: value,
                    "selection_metric": objective_resolution.metric_name,
                    "selection_metric_unit": objective_resolution.metric_unit,
                    "requested_objective": objective_resolution.requested_objective,
                    "train_rows": int(len(train_idx)),
                    "validation_rows": int(len(val_idx)),
                    "outer_test_overlap": int(fold_meta.get("outer_test_overlap", 0)),
                    "train_start_date": fold_meta.get("train_start_date", ""),
                    "train_end_date": fold_meta.get("train_end_date", ""),
                    "validation_start_date": fold_meta.get("test_start_date", ""),
                    "validation_end_date": fold_meta.get("test_end_date", ""),
                }
            )
        value = float(pd.Series(fold_values).mean())
        if value > best_value:
            best_value = value
            best_params = params

    return SearchResult(
        model_name=model_name,
        best_params=best_params,
        best_value=float(best_value),
        trials=trials,
        metric_name=objective_resolution.metric_name,
        metric_unit=objective_resolution.metric_unit,
    )


def _objective_value(objective: str, y_true, scores, amounts, *, stable_ids=None) -> float:
    resolution = resolve_search_objective(
        objective,
        evaluation_scope="hyperparameter_search_inner_validation",
        originating_config="run_hyperparameter_search.objective",
    )
    if resolution.search_objective == "maximize_pr_auc":
        return pr_auc(y_true, scores)
    if resolution.search_objective == "maximize_roc_auc":
        return roc_auc(y_true, scores)
    if resolution.search_objective == "maximize_precision_at_1pct":
        return precision_at_k(y_true, scores, 0.01, stable_ids=stable_ids)
    if resolution.search_objective == "maximize_amount_recovered_at_1pct":
        return amount_recovered_at_k(y_true, scores, amounts, 0.01, stable_ids=stable_ids)
    raise AssertionError(
        f"Unimplemented validated search objective: {resolution.search_objective}"
    )
