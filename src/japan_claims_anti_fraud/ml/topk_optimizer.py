"""Top-K fraud ranking metrics and objective helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def top_k_indices(scores: np.ndarray | pd.Series, k: float | int) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return np.array([], dtype=int)
    count = int(np.ceil(n * float(k))) if 0 < float(k) <= 1 else int(k)
    count = max(1, min(count, n))
    order = np.lexsort((np.arange(n), -scores))
    return order[:count]


def precision_at_k(y_true, scores, k: float | int) -> float:
    idx = top_k_indices(scores, k)
    if len(idx) == 0:
        return 0.0
    y = np.asarray(y_true, dtype=int)
    return float(y[idx].sum() / len(idx))


def recall_at_k(y_true, scores, k: float | int) -> float:
    y = np.asarray(y_true, dtype=int)
    positives = y.sum()
    if positives == 0:
        return 0.0
    idx = top_k_indices(scores, k)
    return float(y[idx].sum() / positives)


def f1_at_k(y_true, scores, k: float | int) -> float:
    p = precision_at_k(y_true, scores, k)
    r = recall_at_k(y_true, scores, k)
    return 0.0 if p + r == 0 else float(2 * p * r / (p + r))


def lift_at_k(y_true, scores, k: float | int) -> float:
    base = float(np.asarray(y_true, dtype=int).mean()) if len(y_true) else 0.0
    return 0.0 if base == 0 else precision_at_k(y_true, scores, k) / base


def amount_recovered_at_k(y_true, scores, fraud_amounts, k: float | int) -> float:
    idx = top_k_indices(scores, k)
    if len(idx) == 0:
        return 0.0
    y = np.asarray(y_true, dtype=int)
    amounts = np.asarray(fraud_amounts, dtype=float)
    return float((amounts[idx] * y[idx]).sum())


def top_k_metrics(y_true, scores, fraud_amounts=None, k_values: list[float] | None = None) -> pd.DataFrame:
    k_values = k_values or [0.001, 0.005, 0.01, 0.03, 0.05, 0.10]
    if fraud_amounts is None:
        fraud_amounts = np.zeros(len(y_true))
    y = np.asarray(y_true, dtype=int)
    amounts = np.asarray(fraud_amounts, dtype=float)
    rows = []
    for k in k_values:
        idx = top_k_indices(scores, k)
        false_positives = int(((y[idx] == 0)).sum()) if len(idx) else 0
        recovered = amount_recovered_at_k(y, scores, amounts, k)
        rows.append(
            {
                "k": k,
                "reviewed_claims": int(len(idx)),
                "precision_at_k": precision_at_k(y, scores, k),
                "recall_at_k": recall_at_k(y, scores, k),
                "f1_at_k": f1_at_k(y, scores, k),
                "lift_at_k": lift_at_k(y, scores, k),
                "fraud_amount_recovered_at_k": recovered,
                "false_positives_at_k": false_positives,
                "expected_investigation_value_at_k": expected_investigation_value(y, scores, amounts, k),
                "cost_sensitive_utility_at_k": cost_sensitive_utility(y, scores, amounts, k),
            }
        )
    return pd.DataFrame(rows)


def expected_investigation_value(
    y_true,
    scores,
    fraud_amounts,
    k: float | int,
    investigation_cost_per_claim: float = 1000.0,
) -> float:
    idx = top_k_indices(scores, k)
    if len(idx) == 0:
        return 0.0
    recovered = amount_recovered_at_k(y_true, scores, fraud_amounts, k)
    return float(recovered - investigation_cost_per_claim * len(idx))


def cost_sensitive_utility(
    y_true,
    scores,
    fraud_amounts,
    k: float | int,
    investigation_cost_per_claim: float = 1000.0,
    false_positive_penalty: float = 500.0,
) -> float:
    idx = top_k_indices(scores, k)
    if len(idx) == 0:
        return 0.0
    y = np.asarray(y_true, dtype=int)
    recovered = amount_recovered_at_k(y, scores, fraud_amounts, k)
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
                "provider_precision_at_k": precision_at_k(providers["provider_is_fraud"], providers["provider_score"], k),
                "provider_recall_at_k": recall_at_k(providers["provider_is_fraud"], providers["provider_score"], k),
                "provider_lift_at_k": lift_at_k(providers["provider_is_fraud"], providers["provider_score"], k),
                "provider_amount_recovered_at_k": amount_recovered_at_k(
                    providers["provider_is_fraud"],
                    providers["provider_score"],
                    providers["provider_amount"],
                    k,
                ),
            }
        )
    return pd.DataFrame(rows)


def select_best_by_objective(results: pd.DataFrame, objective: str = "fraud_amount_recovered_at_k") -> pd.Series:
    if objective not in results.columns:
        raise ValueError(f"Unknown top-K objective: {objective}")
    return results.sort_values(objective, ascending=False).iloc[0]
