"""Model explainability outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def permutation_importance(model, X: pd.DataFrame, y, metric_func=None, random_seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    base_scores = model.predict_proba(X)[:, 1]
    if metric_func is None:
        metric_func = lambda yt, sc: float(np.corrcoef(yt, sc)[0, 1]) if np.std(sc) else 0.0
    base = metric_func(y, base_scores)
    rows = []
    for column in X.columns:
        shuffled = X.copy()
        shuffled[column] = rng.permutation(shuffled[column].to_numpy())
        score = metric_func(y, model.predict_proba(shuffled)[:, 1])
        rows.append({"feature": column, "importance": float(base - score)})
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def model_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    estimator = model.named_steps.get("model") if hasattr(model, "named_steps") else model
    values = getattr(estimator, "feature_importances_", None)
    if values is None:
        coef = getattr(estimator, "coef_", None)
        values = np.abs(coef).ravel() if coef is not None else np.zeros(len(feature_names))
    values = np.asarray(values, dtype=float).ravel()
    if len(values) != len(feature_names):
        values = np.resize(values, len(feature_names)) if len(values) else np.zeros(len(feature_names))
    return pd.DataFrame({"feature": feature_names, "importance": values}).sort_values("importance", ascending=False)


def local_explanation(model, X: pd.DataFrame, claim_id: str | None = None, top_n: int = 10) -> pd.DataFrame:
    row = X.head(1).copy()
    baseline = X.median(numeric_only=True).to_dict()
    contributions = []
    for column in row.columns:
        value = row.iloc[0][column]
        base_value = baseline.get(column, 0)
        if isinstance(value, (int, float, np.number)):
            contributions.append({"claim_id": claim_id, "feature": column, "value": value, "baseline": base_value, "contribution_proxy": abs(float(value) - float(base_value))})
    return pd.DataFrame(contributions).sort_values("contribution_proxy", ascending=False).head(top_n)
