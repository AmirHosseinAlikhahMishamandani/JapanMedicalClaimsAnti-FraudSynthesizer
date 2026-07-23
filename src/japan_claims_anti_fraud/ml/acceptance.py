"""Acceptance rules for manuscript ML experiments."""

from __future__ import annotations

import pandas as pd

from japan_claims_anti_fraud.ml.topk_optimizer import exact_top_k_row


def model_beats_dummy_rule(metrics: pd.DataFrame, topk: pd.DataFrame, *, smoke_mode: bool = False, pr_auc_margin: float = 0.01) -> dict[str, object]:
    if smoke_mode:
        return {"status": "SKIP", "passed": True, "reason": "smoke_mode"}
    if metrics.empty or "DummyClassifier" not in set(metrics["model"].astype(str)):
        return {"status": "SKIP", "passed": True, "reason": "dummy_missing"}
    dummy = metrics[metrics["model"].astype(str) == "DummyClassifier"].iloc[0]
    non_dummy = metrics[metrics["model"].astype(str) != "DummyClassifier"]
    if non_dummy.empty:
        return {"status": "FAIL", "passed": False, "reason": "no_non_dummy_model"}
    best_non_dummy = non_dummy.sort_values("pr_auc", ascending=False).iloc[0]
    dummy_amount = _topk_amount(topk, "DummyClassifier")
    best_amount = max((_topk_amount(topk, model) for model in non_dummy["model"].astype(str).unique()), default=0.0)
    pr_delta = float(best_non_dummy["pr_auc"]) - float(dummy["pr_auc"])
    amount_delta = float(best_amount) - float(dummy_amount)
    passed = amount_delta > 0 and pr_delta >= float(pr_auc_margin)
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": bool(passed),
        "best_non_dummy_model": str(best_non_dummy["model"]),
        "pr_auc_delta": pr_delta,
        "amount_recovered_at_1pct_delta": amount_delta,
    }


def _topk_amount(topk: pd.DataFrame, model: str) -> float:
    if topk.empty or "fraud_amount_recovered_at_k" not in topk.columns:
        return 0.0
    subset = topk[topk["model"].astype(str) == str(model)].copy()
    if subset.empty:
        return 0.0
    return float(
        exact_top_k_row(
            subset,
            0.01,
            context=f"acceptance top-k metrics for {model}",
        )["fraud_amount_recovered_at_k"]
    )
