"""Threshold optimization utilities."""

from __future__ import annotations

import numpy as np

from japan_claims_anti_fraud.ml.topk_optimizer import top_k_indices


def threshold_max_f1(y_true, scores) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.unique(s):
        pred = s >= threshold
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        fn = ((pred == 0) & (y == 1)).sum()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), float(f1)
    return best_threshold


def threshold_youden_j(y_true, scores) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    best_threshold, best_j = 0.5, -1.0
    for threshold in np.unique(s):
        pred = s >= threshold
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        tn = ((pred == 0) & (y == 0)).sum()
        fn = ((pred == 0) & (y == 1)).sum()
        j = tp / max(tp + fn, 1) + tn / max(tn + fp, 1) - 1
        if j > best_j:
            best_threshold, best_j = float(threshold), float(j)
    return best_threshold


def threshold_at_top_k(scores, k: float | int) -> float:
    idx = top_k_indices(scores, k)
    if len(idx) == 0:
        return 1.0
    return float(np.asarray(scores, dtype=float)[idx].min())


def threshold_cost_sensitive(y_true, scores, fraud_amounts, investigation_cost: float = 1000.0) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    amounts = np.asarray(fraud_amounts, dtype=float)
    best_threshold, best_value = 1.0, -float("inf")
    for threshold in np.unique(s):
        selected = s >= threshold
        value = float((amounts[selected] * y[selected]).sum() - investigation_cost * selected.sum())
        if value > best_value:
            best_threshold, best_value = float(threshold), value
    return best_threshold
