"""Model explainability outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def permutation_importance(
    model,
    X: pd.DataFrame,
    y,
    metric_func=None,
    random_seed: int = 42,
    n_repeats: int = 5,
    *,
    score_transform=None,
    score_scale: str = "raw_model_probability",
    baseline_metric_name: str = "",
) -> pd.DataFrame:
    """Compute repeated, model-agnostic permutation importance.

    The output is explicitly a change in the supplied validation metric; it is
    never labelled as SHAP or as a causal contribution.
    """

    if n_repeats <= 0:
        raise ValueError("n_repeats must be positive")
    rng = np.random.default_rng(random_seed)
    transform = score_transform or (lambda values: values)
    base_scores = np.asarray(
        transform(model.predict_proba(X)[:, 1]),
        dtype=float,
    )
    if metric_func is None:
        def metric_func(yt, sc):
            return float(np.corrcoef(yt, sc)[0, 1]) if np.std(sc) else 0.0

    base = metric_func(y, base_scores)
    rows = []
    for column in X.columns:
        deltas = []
        for _ in range(int(n_repeats)):
            shuffled = X.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            shuffled_scores = np.asarray(
                transform(model.predict_proba(shuffled)[:, 1]),
                dtype=float,
            )
            score = metric_func(y, shuffled_scores)
            deltas.append(float(base - score))
        rows.append(
            {
                "feature": column,
                "importance": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "n_repeats": int(n_repeats),
                "baseline_metric": float(base),
                "baseline_metric_name": (
                    str(baseline_metric_name)
                    or str(getattr(metric_func, "__name__", "supplied_metric"))
                ),
                "score_scale": str(score_scale),
            }
        )
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def model_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    estimator = model.named_steps.get("model") if hasattr(model, "named_steps") else model
    values = getattr(estimator, "feature_importances_", None)
    method = "native_feature_importance"
    if values is None:
        coef = getattr(estimator, "coef_", None)
        values = np.abs(coef).ravel() if coef is not None else None
        method = "absolute_model_coefficient"
    transformed_names = _transformed_feature_names(model, feature_names)
    if values is None:
        return pd.DataFrame(
            [
                {
                    "feature": "__unavailable__",
                    "importance": np.nan,
                    "method": "unavailable",
                    "status": "NO_NATIVE_IMPORTANCE_OR_COEFFICIENT",
                }
            ]
        )
    values = np.asarray(values, dtype=float).ravel()
    if len(values) != len(transformed_names):
        return pd.DataFrame(
            [
                {
                    "feature": "__unavailable__",
                    "importance": np.nan,
                    "method": method,
                    "status": f"DIMENSION_MISMATCH_{len(values)}_VALUES_{len(transformed_names)}_NAMES",
                }
            ]
        )
    return pd.DataFrame(
        {
            "feature": transformed_names,
            "importance": values,
            "method": method,
            "status": "AVAILABLE",
        }
    ).sort_values("importance", ascending=False)


def local_explanation(
    model,
    X: pd.DataFrame,
    claim_id: str | None = None,
    top_n: int = 10,
    *,
    background: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Explain one score by single-feature reference replacement.

    This is a transparent local perturbation analysis.  It is intentionally
    not called SHAP and does not claim additivity or causal interpretation.
    """

    if X.empty:
        return pd.DataFrame(
            columns=["claim_id", "feature", "value", "reference_value", "score_delta", "abs_score_delta", "method"]
        )
    row = X.head(1).copy()
    background = X if background is None or background.empty else background
    reference = {column: _reference_value(background[column]) for column in row.columns}
    original_score = float(model.predict_proba(row)[:, 1][0])
    contributions = []
    for column in row.columns:
        value = row.iloc[0][column]
        reference_value = reference[column]
        perturbed = row.copy()
        if pd.api.types.is_numeric_dtype(perturbed[column].dtype):
            perturbed[column] = pd.to_numeric(perturbed[column], errors="coerce").astype(float)
        perturbed.at[perturbed.index[0], column] = reference_value
        perturbed_score = float(model.predict_proba(perturbed)[:, 1][0])
        delta = original_score - perturbed_score
        contributions.append(
            {
                "claim_id": claim_id,
                "feature": column,
                "value": value,
                "reference_value": reference_value,
                "original_score": original_score,
                "perturbed_score": perturbed_score,
                "score_delta": float(delta),
                "abs_score_delta": abs(float(delta)),
                "contribution_proxy": abs(float(delta)),
                "method": "single_feature_reference_replacement",
            }
        )
    return pd.DataFrame(contributions).sort_values(["abs_score_delta", "feature"], ascending=[False, True]).head(top_n)


def _transformed_feature_names(model, feature_names: list[str]) -> list[str]:
    if not hasattr(model, "named_steps") or "preprocess" not in model.named_steps:
        return list(feature_names)
    preprocessor = model.named_steps["preprocess"]
    try:
        return [str(value) for value in preprocessor.get_feature_names_out()]
    except (AttributeError, ValueError, TypeError):
        return list(feature_names)


def _reference_value(series: pd.Series):
    if pd.api.types.is_numeric_dtype(series.dtype):
        numeric = pd.to_numeric(series, errors="coerce")
        return float(numeric.median()) if numeric.notna().any() else 0.0
    modes = series.dropna().mode()
    return modes.iloc[0] if not modes.empty else ""
