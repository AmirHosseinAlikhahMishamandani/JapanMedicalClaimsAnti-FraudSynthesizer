"""Top-K fraud ranking metrics and objective helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def exact_top_k_row(
    frame: pd.DataFrame,
    k: float,
    *,
    context: str,
) -> pd.Series:
    """Return exactly one declared review-budget row without nearest fallback."""

    if "k" not in frame.columns:
        raise ValueError(f"{context} lacks the required k column")
    numeric = pd.to_numeric(frame["k"], errors="coerce")
    matches = frame.loc[
        np.isclose(numeric, float(k), rtol=0.0, atol=1e-12)
    ]
    if len(matches) != 1:
        available = sorted(numeric.dropna().astype(float).unique().tolist())
        raise ValueError(
            f"{context} requires exactly one k={float(k):.12g} row; "
            f"available_k={available!r}; matched_rows={len(matches)}"
        )
    return matches.iloc[0]


def top_k_indices(
    scores: np.ndarray | pd.Series,
    k: float | int,
    stable_ids: np.ndarray | pd.Series | list[object] | None = None,
) -> np.ndarray:
    """Return a deterministic top-k ranking.

    Score ties are resolved by a stable record identifier when supplied, then
    by input position.  Positional tie-breaking is retained only for backwards
    compatibility with callers that do not have an identifier column.
    """

    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return np.array([], dtype=int)
    count = int(np.ceil(n * float(k))) if 0 < float(k) <= 1 else int(k)
    count = max(1, min(count, n))
    if stable_ids is None:
        order = np.lexsort((np.arange(n), -scores))
    else:
        ids = np.asarray(stable_ids).astype(str)
        if len(ids) != n:
            raise ValueError("stable_ids must have the same length as scores")
        order = np.lexsort((np.arange(n), ids, -scores))
    return order[:count]


def precision_at_k(y_true, scores, k: float | int, stable_ids=None) -> float:
    idx = top_k_indices(scores, k, stable_ids=stable_ids)
    if len(idx) == 0:
        return 0.0
    y = np.asarray(y_true, dtype=int)
    return float(y[idx].sum() / len(idx))


def recall_at_k(y_true, scores, k: float | int, stable_ids=None) -> float:
    y = np.asarray(y_true, dtype=int)
    positives = y.sum()
    if positives == 0:
        return 0.0
    idx = top_k_indices(scores, k, stable_ids=stable_ids)
    return float(y[idx].sum() / positives)


def f1_at_k(y_true, scores, k: float | int, stable_ids=None) -> float:
    p = precision_at_k(y_true, scores, k, stable_ids=stable_ids)
    r = recall_at_k(y_true, scores, k, stable_ids=stable_ids)
    return 0.0 if p + r == 0 else float(2 * p * r / (p + r))


def lift_at_k(y_true, scores, k: float | int, stable_ids=None) -> float:
    base = float(np.asarray(y_true, dtype=int).mean()) if len(y_true) else 0.0
    return 0.0 if base == 0 else precision_at_k(y_true, scores, k, stable_ids=stable_ids) / base


def amount_recovered_at_k(y_true, scores, fraud_amounts, k: float | int, stable_ids=None) -> float:
    idx = top_k_indices(scores, k, stable_ids=stable_ids)
    if len(idx) == 0:
        return 0.0
    y = np.asarray(y_true, dtype=int)
    amounts = np.asarray(fraud_amounts, dtype=float)
    return float((amounts[idx] * y[idx]).sum())


def top_k_metrics(y_true, scores, fraud_amounts=None, k_values: list[float] | None = None, stable_ids=None) -> pd.DataFrame:
    k_values = k_values or [0.001, 0.005, 0.01, 0.03, 0.05, 0.10]
    if fraud_amounts is None:
        fraud_amounts = np.zeros(len(y_true))
    y = np.asarray(y_true, dtype=int)
    amounts = np.asarray(fraud_amounts, dtype=float)
    rows = []
    for k in k_values:
        idx = top_k_indices(scores, k, stable_ids=stable_ids)
        false_positives = int(((y[idx] == 0)).sum()) if len(idx) else 0
        recovered = amount_recovered_at_k(y, scores, amounts, k, stable_ids=stable_ids)
        rows.append(
            {
                "k": k,
                "reviewed_claims": int(len(idx)),
                "precision_at_k": precision_at_k(y, scores, k, stable_ids=stable_ids),
                "recall_at_k": recall_at_k(y, scores, k, stable_ids=stable_ids),
                "f1_at_k": f1_at_k(y, scores, k, stable_ids=stable_ids),
                "lift_at_k": lift_at_k(y, scores, k, stable_ids=stable_ids),
                "fraud_amount_recovered_at_k": recovered,
                "false_positives_at_k": false_positives,
                "expected_investigation_value_at_k": expected_investigation_value(y, scores, amounts, k, stable_ids=stable_ids),
                "cost_sensitive_utility_at_k": cost_sensitive_utility(y, scores, amounts, k, stable_ids=stable_ids),
            }
        )
    return pd.DataFrame(rows)


def expected_investigation_value(
    y_true,
    scores,
    fraud_amounts,
    k: float | int,
    investigation_cost_per_claim: float = 1000.0,
    stable_ids=None,
) -> float:
    idx = top_k_indices(scores, k, stable_ids=stable_ids)
    if len(idx) == 0:
        return 0.0
    recovered = amount_recovered_at_k(y_true, scores, fraud_amounts, k, stable_ids=stable_ids)
    return float(recovered - investigation_cost_per_claim * len(idx))


def cost_sensitive_utility(
    y_true,
    scores,
    fraud_amounts,
    k: float | int,
    investigation_cost_per_claim: float = 1000.0,
    false_positive_penalty: float = 500.0,
    stable_ids=None,
) -> float:
    idx = top_k_indices(scores, k, stable_ids=stable_ids)
    if len(idx) == 0:
        return 0.0
    y = np.asarray(y_true, dtype=int)
    recovered = amount_recovered_at_k(y, scores, fraud_amounts, k, stable_ids=stable_ids)
    false_positives = int((y[idx] == 0).sum())
    return float(recovered - investigation_cost_per_claim * len(idx) - false_positive_penalty * false_positives)


def provider_top_k_metrics(
    provider_ids,
    y_true,
    scores,
    fraud_amounts=None,
    k_values: list[float] | None = None,
) -> pd.DataFrame:
    """Aggregate claim scores to provider ranking metrics."""

    k_values = k_values or [0.01, 0.05, 0.10]
    fraud_amounts = np.zeros(len(y_true)) if fraud_amounts is None else fraud_amounts
    frame = pd.DataFrame(
        {
            "provider_id": provider_ids,
            "is_fraud": np.asarray(y_true, dtype=int),
            "score": np.asarray(scores, dtype=float),
            "fraud_amount": np.asarray(fraud_amounts, dtype=float),
        }
    )
    providers = frame.groupby("provider_id", as_index=False).agg(
        provider_is_fraud=("is_fraud", "max"),
        provider_score=("score", "max"),
        provider_amount=("fraud_amount", "sum"),
    )
    rows = []
    for k in k_values:
        rows.append(
            {
                "k": k,
                "provider_precision_at_k": precision_at_k(providers["provider_is_fraud"], providers["provider_score"], k, stable_ids=providers["provider_id"]),
                "provider_recall_at_k": recall_at_k(providers["provider_is_fraud"], providers["provider_score"], k, stable_ids=providers["provider_id"]),
                "provider_lift_at_k": lift_at_k(providers["provider_is_fraud"], providers["provider_score"], k, stable_ids=providers["provider_id"]),
                "provider_amount_recovered_at_k": amount_recovered_at_k(
                    providers["provider_is_fraud"],
                    providers["provider_score"],
                    providers["provider_amount"],
                    k,
                    stable_ids=providers["provider_id"],
                ),
            }
        )
    return pd.DataFrame(rows)


def select_best_by_objective(results: pd.DataFrame, objective: str = "fraud_amount_recovered_at_k") -> pd.Series:
    if objective not in results.columns:
        raise ValueError(f"Unknown top-K objective: {objective}")
    return results.sort_values(objective, ascending=False).iloc[0]
