"""Transparent, label-free rule comparator for claims fraud ranking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OutlierRule:
    feature: str
    threshold: float
    reference_quantile: float
    direction: str = "greater_than_or_equal"


class AuditableRuleComparator:
    """Average a small set of predeclared high-side utilization flags.

    Thresholds are estimated without target labels from the development
    partition.  The resulting score is the fraction of active rules triggered
    by a claim and is therefore directly inspectable.
    """

    CANDIDATE_RULES = (
        ("claim_total_points", 0.99),
        ("claim_total_yen", 0.99),
        ("claim_amount_zscore_by_provider", 0.95),
        ("claim_amount_zscore_by_specialty", 0.95),
        ("claims_last_7d", 0.99),
        ("claims_last_30d", 0.99),
        ("provider_claim_count_90d", 0.99),
        ("patient_provider_visit_count_prior", 0.99),
        ("provider_total_points_90d_zscore", 0.95),
        ("procedure_count", 0.99),
        ("drug_count", 0.99),
    )

    def __init__(self) -> None:
        self.rules_: list[OutlierRule] = []
        self.fallback_used_: bool = False

    def fit(self, X: pd.DataFrame):
        rules: list[OutlierRule] = []
        for feature, quantile in self.CANDIDATE_RULES:
            if feature not in X.columns:
                continue
            numeric = pd.to_numeric(X[feature], errors="coerce").dropna()
            if numeric.nunique() <= 1:
                continue
            rules.append(OutlierRule(feature, float(numeric.quantile(quantile)), float(quantile)))
        if not rules:
            numeric_candidates = [
                column
                for column in X.select_dtypes(include=[np.number, "bool"]).columns
                if pd.to_numeric(X[column], errors="coerce").nunique(dropna=True) > 1
            ]
            if not numeric_candidates:
                raise ValueError("Simple comparator requires at least one varying numeric feature.")
            feature = sorted(numeric_candidates)[0]
            values = pd.to_numeric(X[feature], errors="coerce").dropna()
            rules = [OutlierRule(feature, float(values.quantile(0.99)), 0.99)]
            self.fallback_used_ = True
        self.rules_ = rules
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.rules_:
            raise ValueError("Simple comparator must be fitted before prediction.")
        hits = []
        for rule in self.rules_:
            if rule.feature not in X.columns:
                raise ValueError(f"Required comparator feature missing at prediction time: {rule.feature}")
            values = pd.to_numeric(X[rule.feature], errors="coerce")
            hits.append((values >= rule.threshold).fillna(False).astype(float).to_numpy())
        score = np.vstack(hits).mean(axis=0)
        return np.column_stack([1.0 - score, score])

    def audit_specification(self) -> dict[str, object]:
        if not self.rules_:
            raise ValueError("Simple comparator has not been fitted.")
        return {
            "name": "auditable_high_utilization_rule_score",
            "training_labels_used": False,
            "aggregation": "unweighted_mean_of_binary_rule_hits",
            "score_range": [0.0, 1.0],
            "fallback_rule_used": self.fallback_used_,
            "rules": [
                {
                    "feature": rule.feature,
                    "operator": ">=",
                    "threshold": rule.threshold,
                    "threshold_source": f"development_feature_q{rule.reference_quantile:g}",
                }
                for rule in self.rules_
            ],
        }
