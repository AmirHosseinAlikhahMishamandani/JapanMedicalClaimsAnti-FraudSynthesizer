"""Threshold optimization utilities."""

from __future__ import annotations

import numpy as np

from japan_claims_anti_fraud.ml.topk_optimizer import top_k_indices


def threshold_max_f1(y_true, scores) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(s) == 0:
        return 0.5
    best_threshold, best_f1 = 0.5, -1.0
    positives = int(y.sum())
    for threshold, end, cumulative_positive in _descending_score_groups(y, s):
        tp = cumulative_positive
        fp = end - tp
        fn = positives - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), float(f1)
    return best_threshold


def threshold_youden_j(y_true, scores) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(s) == 0:
        return 0.5
    best_threshold, best_j = 0.5, -1.0
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    for threshold, end, cumulative_positive in _descending_score_groups(y, s):
        tp = cumulative_positive
        fp = end - tp
        tn = negatives - fp
        fn = positives - tp
        j = tp / max(tp + fn, 1) + tn / max(tn + fp, 1) - 1
        if j > best_j:
            best_threshold, best_j = float(threshold), float(j)
    return best_threshold


def threshold_at_top_k(scores, k: float | int, stable_ids=None) -> float:
    idx = top_k_indices(scores, k, stable_ids=stable_ids)
    if len(idx) == 0:
        return 1.0
    return float(np.asarray(scores, dtype=float)[idx].min())


def threshold_cost_sensitive(
    y_true,
    scores,
    fraud_amounts,
    investigation_cost: float = 1000.0,
    false_positive_penalty: float = 0.0,
) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    amounts = np.asarray(fraud_amounts, dtype=float)
    if len(s) == 0:
        return 1.0
    if len(amounts) != len(s):
        raise ValueError("fraud_amounts must have the same length as scores")
    best_threshold, best_value = 1.0, -float("inf")
    order = np.lexsort((np.arange(len(s)), -s))
    sorted_scores = s[order]
    sorted_y = y[order]
    sorted_amounts = amounts[order]
    cumulative_positive = np.cumsum(sorted_y)
    cumulative_recovered = np.cumsum(sorted_amounts * sorted_y)
    group_ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    for group_end in group_ends:
        selected_count = int(group_end + 1)
        true_positives = int(cumulative_positive[group_end])
        false_positives = selected_count - true_positives
        threshold = float(sorted_scores[group_end])
        value = float(
            cumulative_recovered[group_end]
            - investigation_cost * selected_count
            - false_positive_penalty * false_positives
        )
        if value > best_value:
            best_threshold, best_value = float(threshold), value
    return best_threshold


def _descending_score_groups(y: np.ndarray, scores: np.ndarray):
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    order = np.lexsort((np.arange(len(scores)), -scores))
    sorted_scores = scores[order]
    cumulative_positive = np.cumsum(y[order])
    group_ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    for group_end in group_ends:
        yield float(sorted_scores[group_end]), int(group_end + 1), int(cumulative_positive[group_end])
