"""Evaluation metrics for fraud experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from japan_claims_anti_fraud.ml.topk_optimizer import amount_recovered_at_k, top_k_metrics


def roc_auc(y_true, scores) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = y == 1
    neg = ~pos
    if pos.sum() == 0 or neg.sum() == 0:
        return 0.5
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def pr_auc(y_true, scores) -> float:
    """Return non-interpolated average precision, the declared PR-AUC estimand."""

    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.sum() == 0:
        return 0.0
    return float(average_precision_score(y, s))


def brier_score(y_true, scores) -> float:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    return float(np.mean((s - y) ** 2))


def expected_calibration_error(y_true, scores, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float).clip(0, 1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (s >= lo) & (s < hi if hi < 1 else s <= hi)
        if not mask.any():
            continue
        ece += mask.mean() * abs(float(y[mask].mean()) - float(s[mask].mean()))
    return float(ece)


def classification_metrics(y_true, scores, threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    mcc_den = np.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    return {
        "roc_auc": roc_auc(y, s),
        "pr_auc": pr_auc(y, s),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float((recall + specificity) / 2),
        "mcc": float((tp * tn - fp * fn) / mcc_den),
        "brier_score": brier_score(y, s),
        "ece": expected_calibration_error(y, s),
        "false_positives_per_1000": float(fp / max(len(y), 1) * 1000),
    }


def evaluate_scores(y_true, scores, fraud_amounts=None, k_values=None, stable_ids=None) -> tuple[dict[str, float], pd.DataFrame]:
    metrics = classification_metrics(y_true, scores)
    if fraud_amounts is None:
        fraud_amounts = np.zeros(len(y_true))
    metrics["recall_at_10_false_positives"] = recall_at_false_positive_budget(
        y_true,
        scores,
        false_positive_budget=10,
        stable_ids=stable_ids,
    )
    recovered_at_one_percent = amount_recovered_at_k(
        y_true,
        scores,
        fraud_amounts,
        0.01,
        stable_ids=stable_ids,
    )
    # The longer name is the canonical model-selection identity.  The legacy
    # shorter field is retained only as an explicitly equal diagnostic column.
    metrics["fraud_amount_recovered_at_1pct"] = recovered_at_one_percent
    metrics["amount_recovered_at_1pct"] = recovered_at_one_percent
    return metrics, top_k_metrics(y_true, scores, fraud_amounts, k_values, stable_ids=stable_ids)


def recall_at_false_positive_budget(y_true, scores, false_positive_budget: int = 10, stable_ids=None) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if stable_ids is None:
        order = np.lexsort((np.arange(len(s)), -s))
    else:
        ids = np.asarray(stable_ids).astype(str)
        if len(ids) != len(s):
            raise ValueError("stable_ids must have the same length as scores")
        order = np.lexsort((np.arange(len(s)), ids, -s))
    fp = 0
    tp = 0
    for idx in order:
        if y[idx] == 1:
            tp += 1
        else:
            fp += 1
            if fp > false_positive_budget:
                break
    positives = int(y.sum())
    return 0.0 if positives == 0 else float(tp / positives)


def bootstrap_metric_ci(
    y_true,
    scores,
    metric_func,
    *,
    n_bootstrap: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(y) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, len(y), len(y))
        values.append(float(metric_func(y[idx], s[idx])))
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(metric_func(y, s)), float(lo), float(hi)


def paired_bootstrap_delta_test(
    y_true,
    scores_a,
    scores_b,
    metric_func,
    *,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    observed = float(metric_func(y, a) - metric_func(y, b))
    if len(y) == 0:
        return {"delta": observed, "p_value": 1.0, "ci_low": observed, "ci_high": observed}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, len(y), len(y))
        deltas.append(float(metric_func(y[idx], a[idx]) - metric_func(y[idx], b[idx])))
    p_value = float((np.abs(deltas) >= abs(observed)).mean())
    ci_low, ci_high = np.quantile(deltas, [0.025, 0.975])
    return {"delta": observed, "p_value": p_value, "ci_low": float(ci_low), "ci_high": float(ci_high)}
