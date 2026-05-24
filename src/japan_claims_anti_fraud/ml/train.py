"""Train and evaluate registered models."""

from __future__ import annotations

import time

import pandas as pd

from japan_claims_anti_fraud.ml.evaluate import evaluate_scores
from japan_claims_anti_fraud.ml.models import get_model, make_tabular_pipeline
from japan_claims_anti_fraud.ml.topk_optimizer import provider_top_k_metrics


def train_model(X_train: pd.DataFrame, y_train, model_name: str, random_seed: int = 42):
    estimator = get_model(model_name, random_seed=random_seed)
    model = make_tabular_pipeline(estimator, X_train)
    model.fit(X_train, y_train)
    return model


def train_and_evaluate_models(
    X_train,
    y_train,
    X_test,
    y_test,
    model_names: list[str],
    fraud_amounts=None,
    k_values=None,
    random_seed: int = 42,
    provider_ids=None,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    models = {}
    metric_rows = []
    topk_rows = []
    for name in model_names:
        started = time.perf_counter()
        model = train_model(X_train, y_train, name, random_seed=random_seed)
        training_runtime_seconds = time.perf_counter() - started
        scores = model.predict_proba(X_test)[:, 1]
        metrics, topk = evaluate_scores(y_test, scores, fraud_amounts, k_values)
        metrics["model"] = name
        metrics["training_runtime_seconds"] = round(float(training_runtime_seconds), 6)
        metrics["training_rows_per_second"] = round(float(len(X_train)) / training_runtime_seconds, 3) if training_runtime_seconds > 0 else 0.0
        metric_rows.append(metrics)
        topk["model"] = name
        if provider_ids is not None:
            provider_topk = provider_top_k_metrics(provider_ids, y_test, scores, fraud_amounts, k_values)
            for column in provider_topk.columns:
                if column != "k":
                    topk[column] = provider_topk[column]
        topk_rows.append(topk)
        models[name] = model
    return models, pd.DataFrame(metric_rows), pd.concat(topk_rows, ignore_index=True) if topk_rows else pd.DataFrame()
