"""Feature ablation framework."""

from __future__ import annotations

import pandas as pd

from japan_claims_anti_fraud.ml.datasets import prepare_xy
from japan_claims_anti_fraud.ml.splitters import train_test_split_indices
from japan_claims_anti_fraud.ml.train import train_and_evaluate_models


FEATURE_GROUPS = {
    "claim_amount": ["claim_total_points", "claim_total_yen", "claim_amount_zscore_by_provider", "claim_amount_zscore_by_specialty"],
    "patient_demographic": ["patient_age", "patient_sex", "patient_prefecture", "chronic_risk_score", "comorbidity_score"],
    "provider_profile": ["provider_type", "provider_prefecture", "provider_specialty_count", "provider_capacity_score", "provider_risk_score"],
    "temporal_history": ["claims_last_7d", "claims_last_30d", "claims_last_90d", "days_since_previous_claim", "month_end_flag", "patient_claim_count_30d", "provider_claim_count_90d"],
    "clinical_diagnosis": ["diagnosis_count", "episode_type", "is_chronic", "is_surgical", "is_emergency"],
    "procedure_drug": ["procedure_count", "drug_count", "procedure_points_ratio", "drug_points_ratio", "same_drug_last_30d", "same_procedure_last_14d"],
    "dpc": ["has_dpc", "dpc_base_points", "dpc_period", "dpc_los", "dpc_severity_flag", "dpc_comorbidity_flag", "dpc_surgery_flag"],
    "graph": ["patient_provider_visit_count_prior", "patient_provider_repeat_count_prior", "provider_degree_prior", "provider_pagerank_prior", "provider_graph_degree", "provider_collusion_score", "suspicious_bridge_score_prior"],
    "seasonality": ["claim_month", "claim_day_of_week", "seasonality_month"],
}

ABLATION_EXPERIMENTS = [
    "all_features",
    "minus_graph",
    "minus_temporal",
    "minus_clinical",
    "minus_amount",
    "only_graph",
    "only_temporal",
    "only_japan_reference_calibrated",
]


def run_feature_ablation(df: pd.DataFrame, model_names: list[str] | None = None, target_col: str = "is_fraud") -> pd.DataFrame:
    model_names = model_names or ["DummyClassifier", "LogisticRegression"]
    rows = []
    feature_map = assign_feature_groups(df)
    all_features = sorted(feature_map)
    for experiment in ABLATION_EXPERIMENTS:
        selected = _features_for_ablation(experiment, feature_map)
        if not selected:
            continue
        subset = df[["claim_id", "patient_id", "provider_id", target_col, "fraud_amount_yen"] + selected].copy()
        X, y, _ = prepare_xy(subset, target_col=target_col)
        train_idx, test_idx = train_test_split_indices(subset, "random_stratified", target_col=target_col)
        _, metrics, _ = train_and_evaluate_models(X.loc[train_idx], y.loc[train_idx], X.loc[test_idx], y.loc[test_idx], model_names, fraud_amounts=subset.loc[test_idx, "fraud_amount_yen"])
        metrics["ablation_group"] = experiment
        metrics["feature_count"] = len(selected)
        rows.append(metrics)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def assign_feature_groups(df: pd.DataFrame) -> dict[str, str]:
    blocked = {"claim_id", "patient_id", "provider_id", "episode_id", "is_fraud", "fraud_amount_yen", "fraud_type_label"}
    assignments: dict[str, str] = {}
    for column in df.columns:
        if column in blocked:
            continue
        for group, prefixes in FEATURE_GROUPS.items():
            if column in prefixes:
                assignments[column] = group
                break
        if column not in assignments:
            assignments[column] = _infer_group(column)
    return assignments


def _infer_group(column: str) -> str:
    text = column.lower()
    if "graph" in text or "provider_degree" in text or "pagerank" in text or "bridge" in text or "community" in text:
        return "graph"
    if any(token in text for token in ["last_", "prior", "previous", "rolling", "days_since"]):
        return "temporal_history"
    if "dpc" in text:
        return "dpc"
    if any(token in text for token in ["procedure", "drug"]):
        return "procedure_drug"
    if "diagnosis" in text or "clinical" in text or "episode" in text:
        return "clinical_diagnosis"
    if "provider" in text:
        return "provider_profile"
    if "patient" in text or text in {"sex", "age"}:
        return "patient_demographic"
    if "month" in text or "season" in text or "day_of_week" in text:
        return "seasonality"
    return "claim_amount"


def _features_for_ablation(experiment: str, feature_map: dict[str, str]) -> list[str]:
    if experiment == "all_features":
        return sorted(feature_map)
    if experiment == "minus_graph":
        return sorted(feature for feature, group in feature_map.items() if group != "graph")
    if experiment == "minus_temporal":
        return sorted(feature for feature, group in feature_map.items() if group != "temporal_history")
    if experiment == "minus_clinical":
        return sorted(feature for feature, group in feature_map.items() if group != "clinical_diagnosis")
    if experiment == "minus_amount":
        return sorted(feature for feature, group in feature_map.items() if group != "claim_amount")
    if experiment == "only_graph":
        return sorted(feature for feature, group in feature_map.items() if group == "graph")
    if experiment == "only_temporal":
        return sorted(feature for feature, group in feature_map.items() if group == "temporal_history")
    if experiment == "only_japan_reference_calibrated":
        allowed = {"patient_demographic", "provider_profile", "seasonality", "dpc"}
        return sorted(feature for feature, group in feature_map.items() if group in allowed)
    return []
