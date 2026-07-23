from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from japan_claims_anti_fraud.config import MLConfig
from japan_claims_anti_fraud.ml.cross_validation import nested_cross_validate
from japan_claims_anti_fraud.ml.evaluate import pr_auc
from japan_claims_anti_fraud.ml.experiment_runner import (
    _inner_cv_trials,
    _model_comparison_output,
    _select_best_model,
)
from japan_claims_anti_fraud.ml.frozen_protocol import (
    _ablation_summary,
    _nested_summary,
    _search_objective,
    _selection_metric,
)
from japan_claims_anti_fraud.ml.hyperparameter_search import (
    run_hyperparameter_search,
)
from japan_claims_anti_fraud.ml.metric_contract import MetricResolutionError
from japan_claims_anti_fraud.ml.topk_optimizer import exact_top_k_row
from japan_claims_anti_fraud.reporting.plots import _model_comparison_metric


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "requested_metric",
    ["roc_auc", "pr_aucc"],
)
def test_missing_or_misspelled_selection_metric_fails_with_full_context(
    requested_metric,
):
    metrics = pd.DataFrame(
        [{"model": "LogisticRegression", "outer_fold": 1, "pr_auc": 0.5}]
    )

    with pytest.raises(MetricResolutionError) as exc_info:
        _selection_metric(metrics, requested_metric)

    message = str(exc_info.value)
    assert f"requested_metric={requested_metric!r}" in message
    assert "available_metrics=" in message
    assert "'pr_auc'" in message
    assert "evaluation_scope='development_nested_temporal_cv'" in message
    assert "originating_config='MLConfig.selection_objective'" in message


def test_ablation_cannot_substitute_pr_auc_for_amount_recovery():
    pr_auc_only = pd.DataFrame(
        [
            {
                "ablation_group": "all_features",
                "outer_fold": 1,
                "pr_auc": 0.75,
            },
            {
                "ablation_group": "minus_amount",
                "outer_fold": 1,
                "pr_auc": 0.70,
            },
        ]
    )

    with pytest.raises(MetricResolutionError) as exc_info:
        _ablation_summary(
            pr_auc_only,
            "fraud_amount_recovered_at_1pct",
        )

    message = str(exc_info.value)
    assert "requested_metric='fraud_amount_recovered_at_1pct'" in message
    assert "'pr_auc'" in message
    assert "evaluation_scope='development_temporal_ablation'" in message
    assert "originating_config='MLConfig.selection_objective'" in message


def test_legacy_selection_generates_and_uses_exact_amount_metric_column():
    metrics = pd.DataFrame(
        [
            {
                "model": "HighPrAuc",
                "pr_auc": 0.95,
                "fraud_amount_recovered_at_1pct": 10.0,
            },
            {
                "model": "HighRecovery",
                "pr_auc": 0.10,
                "fraud_amount_recovered_at_1pct": 20.0,
            },
        ]
    )

    best_model, best_value = _select_best_model(
        metrics,
        pd.DataFrame(),
        "fraud_amount_recovered_at_1pct",
    )
    comparison = _model_comparison_output(
        metrics,
        "fraud_amount_recovered_at_1pct",
    )

    assert best_model == "HighRecovery"
    assert best_value == 20.0
    assert comparison["selection_metric"].eq(
        "fraud_amount_recovered_at_1pct"
    ).all()
    assert comparison["selection_metric_unit"].eq("JPY").all()
    assert comparison["selection_mean"].equals(
        comparison["fraud_amount_recovered_at_1pct"]
    )


def test_manuscript_objectives_resolve_exactly_without_metric_aliasing():
    config = MLConfig.from_yaml(PROJECT_ROOT / "configs" / "ml_manuscript_v12.yaml")
    fold_metrics = pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "outer_fold": 1,
                "pr_auc": 0.71,
                "fraud_amount_recovered_at_1pct": 120_000.0,
            },
            {
                "model": "LogisticRegression",
                "outer_fold": 2,
                "pr_auc": 0.73,
                "fraud_amount_recovered_at_1pct": 140_000.0,
            },
            {
                "model": "RandomForest",
                "outer_fold": 1,
                "pr_auc": 0.80,
                "fraud_amount_recovered_at_1pct": 100_000.0,
            },
            {
                "model": "RandomForest",
                "outer_fold": 2,
                "pr_auc": 0.82,
                "fraud_amount_recovered_at_1pct": 110_000.0,
            },
        ]
    )

    summary = _nested_summary(fold_metrics, config.selection_objective)

    assert config.selection_objective == "fraud_amount_recovered_at_1pct"
    assert summary.iloc[0]["model"] == "LogisticRegression"
    assert summary["selection_metric"].eq(config.selection_objective).all()
    assert summary["selection_metric_unit"].eq("JPY").all()
    assert summary[config.selection_objective].equals(summary["selection_mean"])
    assert _model_comparison_metric(summary) == config.selection_objective
    assert _search_objective(config.cv_objective) == (
        "maximize_amount_recovered_at_1pct"
    )


def test_search_trial_metric_name_and_unit_match_generated_column():
    config = MLConfig.from_yaml(PROJECT_ROOT / "configs" / "ml_manuscript_v12.yaml")

    result = run_hyperparameter_search(
        "DummyClassifier",
        objective=config.cv_objective,
    )

    assert result.metric_name == config.cv_objective
    assert result.metric_unit == "JPY"
    assert result.trials[0]["selection_metric"] == result.metric_name
    assert result.trials[0]["selection_metric_unit"] == result.metric_unit
    assert result.metric_name in result.trials[0]


@pytest.mark.parametrize(
    ("labels", "scores"),
    [
        ([1, 0], [1.0, 0.0]),
        ([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]),
        ([0, 1, 0, 1, 0], [0.2, 0.2, 0.1, 0.2, 0.0]),
    ],
)
def test_pr_auc_is_exact_sklearn_average_precision(labels, scores):
    assert pr_auc(labels, scores) == pytest.approx(
        average_precision_score(labels, scores),
        rel=0.0,
        abs=1e-15,
    )


def test_review_budget_resolution_never_uses_nearest_k():
    topk = pd.DataFrame(
        {
            "k": [0.009, 0.011],
            "fraud_amount_recovered_at_k": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="exactly one k=0.01"):
        exact_top_k_row(topk, 0.01, context="test budget")


def test_metric_resolution_error_is_not_swallowed_by_cv_or_trial_reporting():
    X = pd.DataFrame({"feature": list(range(12))})
    y = pd.Series([0, 1] * 6)

    with pytest.raises(MetricResolutionError):
        nested_cross_validate(
            X,
            y,
            ["DummyClassifier"],
            objective="pr_aucc",
            outer_folds=2,
            inner_folds=2,
            inner_trials=1,
        )

    config = MLConfig(
        models=["LogisticRegression"],
        cv_objective="pr_aucc",
        inner_folds=2,
        inner_trials=1,
    )
    with pytest.raises(MetricResolutionError):
        _inner_cv_trials(X, y, config)


def test_report_cannot_replace_declared_amount_metric_with_pr_auc():
    comparison = pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "selection_metric": "fraud_amount_recovered_at_1pct",
                "selection_mean": 120_000.0,
                "pr_auc": 0.75,
            }
        ]
    )

    with pytest.raises(MetricResolutionError) as exc_info:
        _model_comparison_metric(comparison)

    message = str(exc_info.value)
    assert "requested_metric='fraud_amount_recovered_at_1pct'" in message
    assert "evaluation_scope='development_model_comparison_report'" in message
    assert "originating_config='model_comparison.csv.selection_metric'" in message
