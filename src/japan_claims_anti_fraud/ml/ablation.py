"""Feature ablation framework."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.features.leakage_scanner import scan_feature_columns
from japan_claims_anti_fraud.ml.datasets import prepare_features, prepare_xy
from japan_claims_anti_fraud.ml.evaluate import evaluate_scores
from japan_claims_anti_fraud.ml.models import get_model, make_tabular_pipeline
from japan_claims_anti_fraud.ml.splitters import train_test_split_indices
from japan_claims_anti_fraud.ml.topk_optimizer import exact_top_k_row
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
    "only_amount",
    "only_graph",
    "only_temporal",
    "only_japan_reference_calibrated",
]

# Exact claim-mart columns whose source distributions are evaluated against a
# named Japanese public reference by reference_fidelity_runner.  Synthetic
# latent scores (risk/capacity/comorbidity) are intentionally absent.
JAPAN_REFERENCE_CALIBRATED_FEATURES = {
    "patient_age",
    "patient_sex",
    "patient_prefecture",
    "provider_type",
    "claim_month",
    "seasonality_month",
    "care_setting",
    "primary_diagnosis_group",
    "dpc_mdc",
    "dpc_los",
}


def run_feature_ablation(df: pd.DataFrame, model_names: list[str] | None = None, target_col: str = "is_fraud") -> pd.DataFrame:
    model_names = model_names or ["DummyClassifier", "LogisticRegression"]
    rows = []
    feature_map = assign_feature_groups(df)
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


def run_temporal_feature_ablation(
    df: pd.DataFrame,
    *,
    frozen_feature_columns: list[str],
    model_name: str,
    folds: list[dict[str, object]],
    selected_params: dict[str, object] | None = None,
    target_col: str = "is_fraud",
    amount_col: str = "fraud_amount_yen",
    stable_id_col: str = "claim_id",
    random_seed: int = 42,
) -> pd.DataFrame:
    """Retrain each ablation on the caller's predeclared temporal folds.

    The function never creates a random split and never sees a final-test
    partition.  Fold indices must address ``df.reset_index(drop=True)``.
    """

    work = df.reset_index(drop=True).copy()
    if stable_id_col not in work.columns:
        raise ValueError(f"Temporal ablation requires stable tie-breaker column {stable_id_col!r}.")
    if not frozen_feature_columns:
        raise ValueError("Temporal ablation requires a non-empty frozen feature list.")
    if len(frozen_feature_columns) != len(set(frozen_feature_columns)):
        raise ValueError("Temporal ablation frozen feature list contains duplicate columns.")
    missing_frozen = [column for column in frozen_feature_columns if column not in work.columns]
    if missing_frozen:
        raise ValueError(f"Temporal ablation is missing frozen feature columns: {missing_frozen}")
    X = prepare_features(work, frozen_feature_columns)
    leakage_scan = scan_feature_columns(X)
    internal_metadata = sorted(
        column for column in frozen_feature_columns if str(column).startswith("_")
    )
    semantic_metadata = {target_col, amount_col, stable_id_col}
    forbidden_metadata = sorted(
        column for column in frozen_feature_columns if column in semantic_metadata
    )
    if not leakage_scan.passed or internal_metadata or forbidden_metadata:
        raise ValueError(
            "Temporal ablation frozen feature list violates the leakage policy: "
            f"blocked={leakage_scan.blocked_columns}; "
            f"textual={leakage_scan.textual_leakage_columns}; "
            f"internal_metadata={internal_metadata}; "
            f"forbidden_metadata={forbidden_metadata}"
        )
    y = pd.to_numeric(work[target_col], errors="coerce").fillna(0).astype(int)
    feature_map = assign_feature_groups(X)
    amounts = (
        pd.to_numeric(work[amount_col], errors="coerce").fillna(0.0)
        if amount_col in work.columns
        else pd.Series(0.0, index=work.index)
    )
    params = {key: value for key, value in (selected_params or {}).items() if value is not None}
    rows: list[dict[str, object]] = []
    for experiment in ABLATION_EXPERIMENTS:
        eligible = set(_features_for_ablation(experiment, feature_map))
        selected = [column for column in frozen_feature_columns if column in eligible]
        if not selected:
            continue
        if experiment == "all_features" and selected != frozen_feature_columns:
            raise RuntimeError("All-features ablation does not exactly match the frozen feature schema.")
        for fold in folds:
            fold_id = int(fold["fold_id"])
            train_idx = np.asarray(fold["train_idx"], dtype=int)
            validation_idx = np.asarray(fold["test_idx"], dtype=int)
            estimator = get_model(model_name, random_seed=random_seed + fold_id)
            model = make_tabular_pipeline(estimator, X.loc[train_idx, selected])
            if params:
                model.set_params(**params)
            model.fit(X.loc[train_idx, selected], y.loc[train_idx])
            scores = model.predict_proba(X.loc[validation_idx, selected])[:, 1]
            metrics, topk = evaluate_scores(
                y.loc[validation_idx],
                scores,
                amounts.loc[validation_idx],
                k_values=[0.01],
                stable_ids=work.loc[validation_idx, stable_id_col].astype(str),
            )
            row = {
                "ablation_group": experiment,
                "outer_fold": fold_id,
                "model": model_name,
                "feature_count": int(len(selected)),
                "frozen_feature_count": int(len(frozen_feature_columns)),
                "selected_features": json.dumps(selected, ensure_ascii=False),
                "exact_frozen_feature_schema": bool(selected == frozen_feature_columns),
                "selected_hyperparameters": json.dumps(params, ensure_ascii=False, sort_keys=True),
                "evaluation_scope": "development_temporal_outer_fold",
                **metrics,
            }
            if not topk.empty:
                one_percent = exact_top_k_row(
                    topk,
                    0.01,
                    context="temporal ablation top-k metrics",
                )
                row.update(
                    {
                        f"topk_{key}": value
                        for key, value in one_percent.to_dict().items()
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def assign_feature_groups(df: pd.DataFrame) -> dict[str, str]:
    blocked = {
        "claim_id",
        "patient_id",
        "provider_id",
        "episode_id",
        "is_fraud",
        "fraud_amount_yen",
        "fraud_type",
        "fraud_type_label",
        "fraud_subtype",
        "fraud_subtype_label",
        "_source_index",
    }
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
    if experiment == "only_amount":
        return sorted(feature for feature, group in feature_map.items() if group == "claim_amount")
    if experiment == "only_graph":
        return sorted(feature for feature, group in feature_map.items() if group == "graph")
    if experiment == "only_temporal":
        return sorted(feature for feature, group in feature_map.items() if group == "temporal_history")
    if experiment == "only_japan_reference_calibrated":
        return sorted(set(feature_map) & JAPAN_REFERENCE_CALIBRATED_FEATURES)
    return []
