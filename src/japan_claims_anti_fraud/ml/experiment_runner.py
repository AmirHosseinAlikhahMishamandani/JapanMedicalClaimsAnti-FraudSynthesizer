"""End-to-end ML experiment runner."""

from __future__ import annotations

import json
import pickle
import hashlib
import importlib.metadata
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Callable

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.config import MLConfig
from japan_claims_anti_fraud.ml.datasets import (
    load_claim_feature_mart,
    prepare_features,
    validate_feature_contract_for_training,
)
from japan_claims_anti_fraud.ml.ablation import run_feature_ablation
from japan_claims_anti_fraud.ml.calibration import PlattCalibrator, calibration_metrics
from japan_claims_anti_fraud.ml.cross_validation import nested_cross_validate
from japan_claims_anti_fraud.ml.cross_validation import _outer_folds
from japan_claims_anti_fraud.ml.cross_validation import _validate_manuscript_cv_folds
from japan_claims_anti_fraud.ml.evaluate import (
    bootstrap_metric_ci,
    evaluate_scores,
    paired_bootstrap_delta_test,
    pr_auc,
    roc_auc,
)
from japan_claims_anti_fraud.ml.explainability import (
    model_feature_importance,
    permutation_importance,
    local_explanation,
)
from japan_claims_anti_fraud.ml.hyperparameter_search import run_hyperparameter_search
from japan_claims_anti_fraud.ml.metric_contract import (
    MetricResolutionError,
    metric_unit,
    raise_metric_resolution_error,
    resolve_metric_column,
    resolve_search_objective,
)
from japan_claims_anti_fraud.ml.models import get_model
from japan_claims_anti_fraud.ml.splitters import train_test_split_indices
from japan_claims_anti_fraud.ml.splitters import temporal_blocked_folds
from japan_claims_anti_fraud.ml.train import train_and_evaluate_models, train_model


def run_experiment(
    feature_mart_csv: str | Path,
    output_dir: str | Path,
    config: MLConfig | None = None,
    *,
    final_test_ledger_path: str | Path | None = None,
    confirmatory_protocol_binding: dict[str, object] | None = None,
    pre_final_access_validator: Callable[[], None] | None = None,
) -> dict[str, object]:
    config = config or MLConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_claim_feature_mart(feature_mart_csv)
    feature_contract = validate_feature_contract_for_training(
        feature_mart_csv,
        frame=df,
        target_col=config.target_col,
    )
    model_list, skipped_models = _resolve_model_list(config)
    if config.protocol_version == "v12_frozen_temporal":
        from japan_claims_anti_fraud.ml.frozen_protocol import (
            run_frozen_temporal_experiment,
        )

        return run_frozen_temporal_experiment(
            feature_mart_csv,
            output_dir,
            df=df,
            config=config,
            model_list=model_list,
            skipped_models=skipped_models,
            final_test_ledger_path=final_test_ledger_path,
            confirmatory_protocol_binding=confirmatory_protocol_binding,
            feature_contract=feature_contract,
            pre_final_access_validator=pre_final_access_validator,
        )
    _enforce_ml_dataset_minimums(df, config)
    feature_cols = [
        str(value) for value in feature_contract["final_model_features"]
    ]
    X = prepare_features(df, feature_cols)
    y = (
        pd.to_numeric(df[config.target_col], errors="coerce")
        .fillna(0)
        .astype(int)
    )
    train_idx, test_idx = train_test_split_indices(
        df,
        config.split_strategy,
        target_col=config.target_col,
        random_seed=config.random_seed,
        strict=True,
    )
    validation_idx = _validation_indices(df, train_idx, config)
    _write_split_artifacts(output_dir, df, train_idx, validation_idx, test_idx, config)
    amounts = (
        df.loc[test_idx, "fraud_amount_yen"]
        if "fraud_amount_yen" in df.columns
        else None
    )
    models, metrics, topk = train_and_evaluate_models(
        X.loc[train_idx],
        y.loc[train_idx],
        X.loc[test_idx],
        y.loc[test_idx],
        model_list,
        fraud_amounts=amounts,
        k_values=config.top_k_values,
        random_seed=config.random_seed,
        provider_ids=df.loc[test_idx, "provider_id"]
        if "provider_id" in df.columns
        else None,
    )
    best_name, best_metric_value = _select_best_model(
        metrics, topk, config.selection_objective
    )
    if config.calibration_enabled:
        calibration_df, calibration_curve, calibrated_scores = _calibrate_best_model(
            best_name,
            X,
            y,
            df,
            train_idx,
            test_idx,
            random_seed=config.random_seed,
            timeout_seconds=config.calibration_timeout_seconds,
        )
    else:
        calibration_df, calibration_curve, calibrated_scores = (
            _uncalibrated_calibration_outputs(
                models[best_name],
                X.loc[test_idx],
                y.loc[test_idx],
                best_name,
                status="DISABLED",
            )
        )
    if config.cv_enabled:
        strict_temporal = str(config.experiment_mode).lower() == "manuscript"
        if strict_temporal:
            _assert_manuscript_cv_ready(df, config)
        cv_metrics = nested_cross_validate(
            X,
            y,
            model_list,
            fraud_amounts=df["fraud_amount_yen"]
            if "fraud_amount_yen" in df.columns
            else None,
            outer_folds=config.outer_folds,
            inner_folds=config.inner_folds,
            inner_trials=config.inner_trials,
            random_seed=config.random_seed,
            objective=config.cv_objective,
            meta=df[
                [
                    c
                    for c in [
                        "claim_date",
                        config.group_col,
                        "provider_id",
                        "patient_id",
                    ]
                    if c and c in df.columns
                ]
            ].copy(),
            outer_strategy=config.outer_strategy,
            inner_strategy=config.inner_strategy,
            group_col=config.group_col or None,
            embargo_days=config.embargo_days,
            strict_temporal=strict_temporal,
        )
        cv_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
        cv_metrics.groupby("model", as_index=False).mean(numeric_only=True).to_csv(
            output_dir / "nested_cv_summary.csv", index=False
        )
        _inner_cv_trials(
            X.loc[train_idx],
            y.loc[train_idx],
            config,
            df.loc[train_idx, "fraud_amount_yen"]
            if "fraud_amount_yen" in df.columns
            else None,
        ).to_csv(output_dir / "inner_cv_trials.csv", index=False)
        _outer_fold_predictions(
            X, y, df, config, random_seed=config.random_seed, model_list=model_list
        ).to_csv(output_dir / "outer_fold_predictions.csv", index=False)
    else:
        metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
        pd.DataFrame(
            columns=["trial", "inner_fold", "model", "params", "value"]
        ).to_csv(output_dir / "inner_cv_trials.csv", index=False)
        pd.DataFrame(
            columns=[
                "fold_id",
                "row_index",
                "claim_id",
                "y_true",
                "model_name",
                "raw_score",
                "calibrated_score",
                "selected_hyperparameters",
            ]
        ).to_csv(output_dir / "outer_fold_predictions.csv", index=False)
        pd.DataFrame(
            [
                {
                    "model": best_name,
                    "selection_objective": config.selection_objective,
                    "selection_metric": config.selection_objective,
                    "selection_metric_unit": metric_unit(
                        config.selection_objective
                    ),
                    "selection_mean": best_metric_value,
                    config.selection_objective: best_metric_value,
                    "best_metric_value": best_metric_value,
                }
            ]
        ).to_csv(output_dir / "nested_cv_summary.csv", index=False)

    metrics.to_csv(output_dir / "metrics_summary.csv", index=False)
    _model_comparison_output(
        metrics, config.selection_objective
    ).to_csv(output_dir / "model_comparison.csv", index=False)
    topk.to_csv(output_dir / "top_k_metrics.csv", index=False)
    _provider_topk_from_topk(topk).to_csv(
        output_dir / "provider_top_k_metrics.csv", index=False
    )
    calibration_df.to_csv(output_dir / "calibration_metrics.csv", index=False)
    calibration_curve.to_csv(output_dir / "calibration_curve.csv", index=False)
    calibrated_scores.to_csv(output_dir / "calibrated_scores.csv", index=False)
    _threshold_metrics(
        y.loc[test_idx], calibrated_scores["score"], config.top_k_values
    ).to_csv(output_dir / "threshold_metrics.csv", index=False)
    _bootstrap_confidence_intervals(
        y.loc[test_idx], calibrated_scores["score"], config.random_seed
    ).to_csv(output_dir / "bootstrap_confidence_intervals.csv", index=False)
    _statistical_tests(
        models, X.loc[test_idx], y.loc[test_idx], best_name, config.random_seed
    ).to_csv(output_dir / "statistical_tests.csv", index=False)
    model_feature_importance(models[best_name], feature_cols).to_csv(
        output_dir / "feature_importance.csv", index=False
    )
    ablation_metrics = _ablation_outputs(
        df,
        best_name,
        best_metric_value,
        config.selection_objective,
        target_col=config.target_col,
    )
    ablation_metrics.to_csv(output_dir / "ablation_metrics.csv", index=False)
    ablation_metrics[
        [
            "ablation_group",
            "model",
            "metric_name",
            "metric_unit",
            "metric_value",
        ]
    ].to_csv(
        output_dir / "ablation_topk.csv", index=False
    )
    baseline = (
        float(ablation_metrics.iloc[0]["metric_value"])
        if not ablation_metrics.empty
        else 0.0
    )
    ablation_metrics.assign(
        delta_vs_baseline=ablation_metrics["metric_value"].astype(float) - baseline
    ).to_csv(output_dir / "ablation_delta_vs_baseline.csv", index=False)
    task_metrics = _task_metrics(
        df,
        test_idx,
        y.loc[test_idx],
        calibrated_scores["score"],
        topk,
        best_name,
        best_metric_value,
    )
    task_metrics.to_csv(output_dir / "task_metrics.csv", index=False)
    _write_metric_role_outputs(task_metrics, output_dir)
    _write_benchmark_task_outputs(output_dir, df, X, y, config, model_list)
    _explainability_outputs(
        models[best_name],
        X.loc[test_idx],
        y.loc[test_idx],
        df.loc[test_idx],
        calibrated_scores,
        feature_cols,
        random_seed=config.random_seed,
    ).write(output_dir)
    with open(output_dir / "best_model.pkl", "wb") as handle:
        pickle.dump(models[best_name], handle)
    manifest = {
        "experiment_id": f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_run_id": _dataset_run_id(feature_mart_csv),
        "feature_mart_hash": _sha256(Path(feature_mart_csv)),
        "feature_mart": str(feature_mart_csv),
        "target_col": config.target_col,
        "split_strategy": config.split_strategy,
        "model_list": model_list,
        "models": model_list,
        "skipped_models": skipped_models,
        "selection_objective": config.selection_objective,
        "selection_metric": config.selection_objective,
        "selection_metric_unit": metric_unit(config.selection_objective),
        "random_seed": config.random_seed,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "dependency_versions": _dependency_versions(model_list),
        "random_seed_by_stage": {
            "split": config.random_seed,
            "training": config.random_seed,
            "cv": config.random_seed if config.cv_enabled else None,
        },
        "feature_count": len(feature_cols),
        "best_model": best_name,
        "best_metric_value": best_metric_value,
        "experiment_mode": config.experiment_mode,
    }
    (output_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "best_model_config.yaml").write_text(
        f"model: {best_name}\n", encoding="utf-8"
    )
    for subdir in [
        "confusion_matrices",
        "roc_curves",
        "pr_curves",
        "calibration_curves",
        "feature_importance",
    ]:
        (output_dir / subdir).mkdir(exist_ok=True)
    return manifest


def _resolve_model_list(config: MLConfig) -> tuple[list[str], list[dict[str, str]]]:
    resolved: list[str] = []
    skipped: list[dict[str, str]] = []
    for model_name in config.models:
        try:
            get_model(model_name, random_seed=config.random_seed)
            resolved.append(model_name)
        except ImportError as exc:
            if config.optional_model_policy == "fail":
                raise
            skipped.append({"model": model_name, "reason": str(exc)})
    if not resolved:
        raise ValueError(
            "No configured models are available after optional dependency checks."
        )
    return resolved, skipped


def _validation_indices(df: pd.DataFrame, train_idx, config: MLConfig) -> np.ndarray:
    train_idx = np.asarray(train_idx, dtype=int)
    if len(train_idx) <= 2:
        return np.array([], dtype=int)
    train_frame = df.loc[train_idx].copy()
    if "claim_date" in train_frame.columns:
        dates = pd.to_datetime(train_frame["claim_date"], errors="coerce")
        cutoff = dates.quantile(0.80)
        return train_frame.index[dates >= cutoff].to_numpy(dtype=int)
    rng = np.random.default_rng(config.random_seed)
    shuffled = train_idx.copy()
    rng.shuffle(shuffled)
    return np.sort(shuffled[: max(1, int(round(len(shuffled) * 0.2)))])


def _write_split_artifacts(
    output_dir: Path,
    df: pd.DataFrame,
    train_idx,
    validation_idx,
    test_idx,
    config: MLConfig,
) -> None:
    train_idx = np.asarray(train_idx, dtype=int)
    validation_idx = np.asarray(validation_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    train_effective = np.array(sorted(set(train_idx) - set(validation_idx)), dtype=int)
    for name, indices in [
        ("train_claim_ids.csv", train_effective),
        ("validation_claim_ids.csv", validation_idx),
        ("test_claim_ids.csv", test_idx),
    ]:
        pd.DataFrame(
            {
                "claim_id": df.loc[indices, "claim_id"].astype(str).to_numpy()
                if "claim_id" in df.columns
                else indices
            }
        ).to_csv(output_dir / name, index=False)
    assignment_rows = []
    for split_name, indices in [
        ("train", train_effective),
        ("validation", validation_idx),
        ("test", test_idx),
    ]:
        for idx in indices:
            assignment_rows.append(
                {
                    "row_index": int(idx),
                    "claim_id": str(df.loc[idx, "claim_id"])
                    if "claim_id" in df.columns
                    else str(idx),
                    "split": split_name,
                }
            )
    fold_assignment = pd.DataFrame(assignment_rows)
    if (
        config.cv_enabled
        and config.outer_strategy == "temporal_blocked"
        and "claim_date" in df.columns
    ):
        folds = temporal_blocked_folds(
            df,
            n_folds=config.outer_folds,
            group_col=config.group_col or None,
            embargo_days=config.embargo_days,
            target_col=config.target_col,
        )
        fold_rows = []
        for fold in folds:
            for idx in fold["test_idx"]:
                fold_rows.append(
                    {
                        "row_index": int(idx),
                        "claim_id": str(df.loc[idx, "claim_id"])
                        if "claim_id" in df.columns
                        else str(idx),
                        "split": "outer_test",
                        "outer_fold": int(fold["fold_id"]),
                        "outer_test_overlap": int(fold.get("outer_test_overlap", 0)),
                    }
                )
        if fold_rows:
            fold_assignment = pd.concat(
                [fold_assignment, pd.DataFrame(fold_rows)],
                ignore_index=True,
                sort=False,
            )
    fold_assignment.to_csv(output_dir / "fold_assignment.csv", index=False)
    manifest = {
        "split_strategy": config.split_strategy,
        "outer_strategy": config.outer_strategy if config.cv_enabled else "",
        "inner_strategy": config.inner_strategy if config.cv_enabled else "",
        "group_col": config.group_col,
        "embargo_days": config.embargo_days,
        "splits": {
            "train": _split_summary(df, train_effective, config.target_col),
            "validation": _split_summary(df, validation_idx, config.target_col),
            "test": _split_summary(df, test_idx, config.target_col),
        },
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _split_summary(
    df: pd.DataFrame, indices: np.ndarray, target_col: str
) -> dict[str, object]:
    if len(indices) == 0:
        return {
            "rows": 0,
            "positives": 0,
            "target_prevalence": 0.0,
            "date_min": "",
            "date_max": "",
            "fraud_type_distribution": {},
        }
    target = (
        pd.to_numeric(df.loc[indices, target_col], errors="coerce")
        .fillna(0)
        .astype(int)
        if target_col in df.columns
        else pd.Series(0, index=indices)
    )
    dates = (
        pd.to_datetime(df.loc[indices, "claim_date"], errors="coerce")
        if "claim_date" in df.columns
        else pd.Series(pd.NaT, index=indices)
    )
    fraud_types = {}
    if "fraud_type_label" in df.columns:
        fraud_types = {
            str(k): int(v)
            for k, v in df.loc[indices, "fraud_type_label"]
            .fillna("")
            .astype(str)
            .str.split("|")
            .explode()
            .replace("", pd.NA)
            .dropna()
            .value_counts()
            .items()
        }
    return {
        "rows": int(len(indices)),
        "positives": int(target.sum()),
        "target_prevalence": float(target.mean()) if len(target) else 0.0,
        "date_min": dates.min().strftime("%Y-%m-%d") if dates.notna().any() else "",
        "date_max": dates.max().strftime("%Y-%m-%d") if dates.notna().any() else "",
        "fraud_type_distribution": fraud_types,
    }


def _dependency_versions(models: list[str]) -> dict[str, str]:
    packages = ["numpy", "pandas", "scikit-learn", "PyYAML"]
    optional = {"XGBoost": "xgboost", "LightGBM": "lightgbm", "CatBoost": "catboost"}
    packages.extend(optional[model] for model in models if model in optional)
    versions = {}
    for package in sorted(set(packages)):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    return versions


def _calibrate_best_model(
    best_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    df: pd.DataFrame,
    train_idx,
    test_idx,
    random_seed: int,
    timeout_seconds: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    started = time.monotonic()
    train_frame = df.loc[train_idx].reset_index(drop=True)
    fit_sub, cal_sub = train_test_split_indices(
        train_frame,
        "random_stratified",
        target_col="is_fraud",
        test_size=0.25,
        random_seed=random_seed,
    )
    train_positions = pd.Series(train_idx).reset_index(drop=True)
    fit_idx = train_positions.loc[fit_sub].to_numpy()
    cal_idx = train_positions.loc[cal_sub].to_numpy()
    final_model = train_model(
        X.loc[train_idx], y.loc[train_idx], best_name, random_seed=random_seed
    )
    raw_test_scores = final_model.predict_proba(X.loc[test_idx])[:, 1]
    try:
        if time.monotonic() - started > timeout_seconds:
            raise TimeoutError("calibration timed out before calibration fit")
        model_for_cal = train_model(
            X.loc[fit_idx], y.loc[fit_idx], best_name, random_seed=random_seed
        )
        cal_scores = model_for_cal.predict_proba(X.loc[cal_idx])[:, 1]
        if pd.Series(y.loc[cal_idx]).nunique() < 2:
            raise ValueError("calibration requires both target classes")
        calibrator = PlattCalibrator().fit(cal_scores, y.loc[cal_idx])
        if time.monotonic() - started > timeout_seconds:
            raise TimeoutError("calibration timed out")
        calibrated_scores = calibrator.predict(raw_test_scores)
        status = "CALIBRATED"
    except Exception:
        calibrated_scores = raw_test_scores
        status = "SKIPPED_TIMEOUT"
    metrics = calibration_metrics(y.loc[test_idx], calibrated_scores)
    metrics["model"] = best_name
    metrics["calibration_status"] = status
    metrics_df = pd.DataFrame([metrics])
    curve = _calibration_curve(y.loc[test_idx], calibrated_scores)
    curve["model"] = best_name
    scores = pd.DataFrame(
        {
            "row_index": test_idx,
            "score": calibrated_scores,
            "raw_score": raw_test_scores,
            "calibration_status": status,
        }
    )
    return metrics_df, curve, scores


def _uncalibrated_calibration_outputs(
    model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str, *, status: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_scores = model.predict_proba(X_test)[:, 1]
    metrics = calibration_metrics(y_test, raw_scores)
    metrics["model"] = model_name
    metrics["calibration_status"] = status
    curve = _calibration_curve(y_test, raw_scores)
    curve["model"] = model_name
    scores = pd.DataFrame(
        {
            "row_index": X_test.index.to_numpy(),
            "score": raw_scores,
            "raw_score": raw_scores,
            "calibration_status": status,
        }
    )
    return pd.DataFrame([metrics]), curve, scores


def _enforce_ml_dataset_minimums(df: pd.DataFrame, config: MLConfig) -> None:
    if str(config.experiment_mode).lower() != "manuscript":
        return
    if len(df) < int(config.minimum_dataset_claims):
        raise ValueError(
            f"manuscript ML requires at least {config.minimum_dataset_claims} claims"
        )
    positives = int(
        pd.to_numeric(df.get(config.target_col, 0), errors="coerce").fillna(0).sum()
    )
    if positives < int(config.minimum_fraud_labels):
        raise ValueError(
            f"manuscript ML requires at least {config.minimum_fraud_labels} fraud labels"
        )
    if config.minimum_fraud_labels_per_type and "fraud_type_label" in df.columns:
        exploded = (
            df.loc[
                pd.to_numeric(df.get(config.target_col, 0), errors="coerce")
                .fillna(0)
                .astype(int)
                == 1,
                "fraud_type_label",
            ]
            .fillna("")
            .astype(str)
            .str.split("|")
            .explode()
        )
        counts = exploded[exploded.astype(str) != ""].value_counts()
        low = counts[counts < int(config.minimum_fraud_labels_per_type)]
        if not low.empty:
            raise ValueError(f"fraud types below minimum count: {low.to_dict()}")


def _assert_manuscript_cv_ready(df: pd.DataFrame, config: MLConfig) -> None:
    if (
        config.outer_strategy != "temporal_blocked"
        or config.inner_strategy != "temporal_blocked"
    ):
        raise ValueError(
            "manuscript ML requires temporal_blocked outer and inner CV strategies"
        )
    if "claim_date" not in df.columns:
        raise ValueError("manuscript ML requires claim_date for temporal_blocked CV")
    meta = df[
        [
            c
            for c in ["claim_date", config.group_col, "provider_id", "patient_id"]
            if c and c in df.columns
        ]
    ].copy()
    target = pd.to_numeric(df[config.target_col], errors="coerce").fillna(0).astype(int)
    folds = _outer_folds(
        meta,
        target,
        config.outer_folds,
        config.outer_strategy,
        config.group_col or None,
        config.embargo_days,
        config.random_seed,
        strict_temporal=True,
        min_train_temporal_folds=config.inner_folds,
    )
    _validate_manuscript_cv_folds(
        folds, min_folds=config.outer_folds, strategy_name="outer"
    )


def _outer_fold_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    df: pd.DataFrame,
    config: MLConfig,
    *,
    random_seed: int,
    model_list: list[str] | None = None,
) -> pd.DataFrame:
    min_class_count = int(y.value_counts().min())
    if min_class_count < 2:
        return pd.DataFrame(
            columns=[
                "fold_id",
                "row_index",
                "claim_id",
                "y_true",
                "model_name",
                "raw_score",
                "calibrated_score",
                "selected_hyperparameters",
            ]
        )
    if config.outer_strategy == "temporal_blocked" and "claim_date" in df.columns:
        meta = df[
            [
                c
                for c in ["claim_date", config.group_col, "provider_id", "patient_id"]
                if c and c in df.columns
            ]
        ].copy()
        folds_payload = _outer_folds(
            meta,
            y,
            config.outer_folds,
            config.outer_strategy,
            config.group_col or None,
            config.embargo_days,
            random_seed,
            strict_temporal=str(config.experiment_mode).lower() == "manuscript",
            min_train_temporal_folds=config.inner_folds
            if str(config.experiment_mode).lower() == "manuscript"
            else 0,
        )
        if str(config.experiment_mode).lower() == "manuscript":
            _validate_manuscript_cv_folds(
                folds_payload, min_folds=config.outer_folds, strategy_name="outer"
            )
        fold_pairs = [
            (
                int(f["fold_id"]),
                np.asarray(f["train_idx"], dtype=int),
                np.asarray(f["test_idx"], dtype=int),
            )
            for f in folds_payload
        ]
    else:
        if str(config.experiment_mode).lower() == "manuscript":
            raise ValueError(
                "manuscript ML forbids random outer-fold prediction fallback"
            )
        from sklearn.model_selection import StratifiedKFold

        folds = min(config.outer_folds, min_class_count)
        splitter = StratifiedKFold(
            n_splits=folds, shuffle=True, random_state=random_seed
        )
        fold_pairs = [
            (fold_id, train_idx, test_idx)
            for fold_id, (train_idx, test_idx) in enumerate(
                splitter.split(X.reset_index(drop=True), y.reset_index(drop=True)),
                start=1,
            )
        ]
    rows = []
    for fold_id, train_idx, test_idx in fold_pairs:
        train_labels = y.iloc[train_idx]
        for model_name in model_list or config.models:
            model = train_model(
                X.iloc[train_idx],
                train_labels,
                model_name,
                random_seed=random_seed + fold_id,
            )
            scores = model.predict_proba(X.iloc[test_idx])[:, 1]
            for row_index, score in zip(X.iloc[test_idx].index, scores):
                rows.append(
                    {
                        "fold_id": fold_id,
                        "row_index": int(row_index),
                        "claim_id": str(df.loc[row_index, "claim_id"])
                        if "claim_id" in df.columns
                        else str(row_index),
                        "y_true": int(y.loc[row_index]),
                        "model_name": model_name,
                        "raw_score": float(score),
                        "calibrated_score": float(score),
                        "selected_hyperparameters": "{}",
                    }
                )
    return pd.DataFrame(rows)


class _ExplainabilityBundle:
    def __init__(
        self,
        permutation: pd.DataFrame,
        model_importance: pd.DataFrame,
        claims: pd.DataFrame,
        providers: pd.DataFrame,
    ) -> None:
        self.permutation = permutation
        self.model_importance = model_importance
        self.claims = claims
        self.providers = providers

    def write(self, output_dir: Path) -> None:
        self.permutation.to_csv(output_dir / "permutation_importance.csv", index=False)
        self.model_importance.to_csv(
            output_dir / "model_feature_importance.csv", index=False
        )
        self.claims.to_csv(
            output_dir / "top_suspicious_claims_explained.csv", index=False
        )
        self.providers.to_csv(
            output_dir / "provider_risk_explanations.csv", index=False
        )


def _explainability_outputs(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    df_test: pd.DataFrame,
    calibrated_scores: pd.DataFrame,
    feature_cols: list[str],
    *,
    random_seed: int,
) -> _ExplainabilityBundle:
    if X_test.empty:
        empty_claims = pd.DataFrame(
            columns=["claim_id", "score", "top_contributing_features", "feature_values"]
        )
        empty_provider = pd.DataFrame(
            columns=["provider_id", "risk_score", "top_contributing_features"]
        )
        return _ExplainabilityBundle(
            pd.DataFrame(columns=["feature", "importance", "method"]),
            pd.DataFrame(columns=["feature", "importance", "method", "status"]),
            empty_claims,
            empty_provider,
        )
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        metric_func=lambda yt, sc: pr_auc(yt, sc),
        random_seed=random_seed,
    )
    perm["method"] = "permutation_pr_auc_delta"
    feature_imp = model_feature_importance(model, feature_cols)
    scores = (
        calibrated_scores.set_index("row_index")["score"]
        if "row_index" in calibrated_scores.columns
        else pd.Series(dtype=float)
    )
    scored = df_test.copy()
    scored["_score"] = scored.index.map(scores).fillna(0.0)
    top = scored.sort_values("_score", ascending=False).head(min(20, len(scored)))
    claim_rows = []
    for idx, row in top.iterrows():
        local = local_explanation(
            model,
            X_test.loc[[idx]],
            claim_id=str(row.get("claim_id", idx)),
            top_n=5,
            background=X_test,
        )
        top_features = (
            "|".join(local["feature"].astype(str).tolist()) if not local.empty else ""
        )
        values = {
            feature: row.get(
                feature, X_test.loc[idx, feature] if feature in X_test.columns else ""
            )
            for feature in top_features.split("|")
            if feature
        }
        claim_rows.append(
            {
                "claim_id": str(row.get("claim_id", idx)),
                "score": float(row["_score"]),
                "top_contributing_features": top_features,
                "feature_values": json.dumps(values, ensure_ascii=False, default=str),
            }
        )
    claims = pd.DataFrame(claim_rows)
    providers = (
        claims.merge(top[["claim_id", "provider_id"]], on="claim_id", how="left")
        .groupby("provider_id", as_index=False)
        .agg(
            risk_score=("score", "mean"),
            top_contributing_features=(
                "top_contributing_features",
                lambda values: "|".join(
                    sorted(set("|".join(values).split("|")) - {""})[:10]
                ),
            ),
        )
        if not claims.empty and "provider_id" in top.columns
        else pd.DataFrame(
            columns=["provider_id", "risk_score", "top_contributing_features"]
        )
    )
    return _ExplainabilityBundle(perm, feature_imp, claims, providers)


def _select_best_model(
    metrics: pd.DataFrame, topk: pd.DataFrame, objective: str
) -> tuple[str, float]:
    evaluation_scope = "legacy_experiment_model_selection"
    originating_config = "MLConfig.selection_objective"
    available_metrics = list(metrics.columns)
    resolution = resolve_metric_column(
        objective,
        available_metrics,
        evaluation_scope=evaluation_scope,
        originating_config=originating_config,
    )
    if metrics.empty or "model" not in metrics.columns:
        raise_metric_resolution_error(
            objective,
            available_metrics,
            evaluation_scope=evaluation_scope,
            originating_config=originating_config,
            reason="metric column exists but no model rows are available",
        )
    row = metrics.sort_values(resolution.column, ascending=False).iloc[0]
    return str(row["model"]), float(row[resolution.column])


def _model_comparison_output(
    metrics: pd.DataFrame, objective: str
) -> pd.DataFrame:
    """Attach the exact selection-metric identity to report-facing rows."""

    resolution = resolve_metric_column(
        objective,
        metrics.columns,
        evaluation_scope="legacy_experiment_model_comparison",
        originating_config="MLConfig.selection_objective",
    )
    result = metrics.copy()
    result["selection_metric"] = resolution.column
    result["selection_metric_unit"] = resolution.unit
    result["selection_mean"] = result[resolution.column]
    result["selection_objective_requested"] = objective
    return result


def _provider_topk_from_topk(topk: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in topk.columns if c == "k" or c.startswith("provider_")]
    return topk[cols].copy() if cols else pd.DataFrame(columns=["k"])


def _threshold_metrics(
    y_true: pd.Series, scores: pd.Series, k_values: list[float]
) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    rows = []
    for name, threshold in [
        ("fixed_0_50", 0.5),
        ("youden_j", _youden_threshold(y, s)),
        ("max_f1", _max_f1_threshold(y, s)),
        ("cost_sensitive", _cost_sensitive_threshold(y, s)),
        ("expected_recovery", _expected_recovery_threshold(y, s)),
    ]:
        pred = s >= threshold
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        rows.append(
            {
                "threshold_strategy": name,
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
            }
        )
    for k in k_values:
        count = max(1, int(np.ceil(len(s) * float(k))))
        threshold = float(np.sort(s)[-count])
        rows.append(
            {
                "threshold_strategy": f"top_{k:g}",
                "threshold": threshold,
                "precision": np.nan,
                "recall": np.nan,
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_confidence_intervals(
    y_true: pd.Series, scores: pd.Series, random_seed: int
) -> pd.DataFrame:
    metric_funcs = {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision_at_1pct": lambda y, s: _precision_at_fraction(y, s, 0.01),
    }
    rows = []
    for name, func in metric_funcs.items():
        value, low, high = bootstrap_metric_ci(y_true, scores, func, seed=random_seed)
        rows.append(
            {
                "metric": name,
                "value": value,
                "ci_low": low,
                "ci_high": high,
                "method": "bootstrap_percentile",
            }
        )
    return pd.DataFrame(rows)


def _statistical_tests(
    models: dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_name: str,
    random_seed: int,
) -> pd.DataFrame:
    rows = []
    if best_name not in models:
        return pd.DataFrame(
            columns=[
                "test",
                "baseline_model",
                "comparison_model",
                "metric",
                "effect_size",
                "p_value",
                "ci_low",
                "ci_high",
            ]
        )
    best_scores = models[best_name].predict_proba(X_test)[:, 1]
    for baseline_name, model in models.items():
        if baseline_name == best_name:
            continue
        baseline_scores = model.predict_proba(X_test)[:, 1]
        test = paired_bootstrap_delta_test(
            y_test, best_scores, baseline_scores, pr_auc, seed=random_seed
        )
        rows.append(
            {
                "test": "paired_bootstrap",
                "baseline_model": baseline_name,
                "comparison_model": best_name,
                "metric": "pr_auc",
                "effect_size": test["delta"],
                "p_value": test["p_value"],
                "ci_low": test["ci_low"],
                "ci_high": test["ci_high"],
            }
        )
        rows.append(
            _mcnemar_row(y_test, best_scores, baseline_scores, baseline_name, best_name)
        )
    if not rows:
        rows.append(
            {
                "test": "self_delta",
                "baseline_model": best_name,
                "comparison_model": best_name,
                "metric": "pr_auc",
                "effect_size": 0.0,
                "p_value": 1.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
            }
        )
    return pd.DataFrame(rows)


def _mcnemar_row(
    y_true, scores_a, scores_b, baseline_name: str, best_name: str
) -> dict[str, object]:
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(scores_a, dtype=float) >= 0.5
    b = np.asarray(scores_b, dtype=float) >= 0.5
    a_correct = a == y
    b_correct = b == y
    n01 = int((~a_correct & b_correct).sum())
    n10 = int((a_correct & ~b_correct).sum())
    statistic = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
    p_value = float(np.exp(-0.5 * statistic))
    return {
        "test": "mcnemar_chi_square_approx",
        "baseline_model": baseline_name,
        "comparison_model": best_name,
        "metric": "threshold_accuracy",
        "effect_size": float(n10 - n01),
        "p_value": p_value,
        "ci_low": "",
        "ci_high": "",
    }


def _precision_at_fraction(y_true, scores, k: float) -> float:
    from japan_claims_anti_fraud.ml.topk_optimizer import precision_at_k

    return precision_at_k(y_true, scores, k)


def _max_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.unique(scores):
        pred = scores >= threshold
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        fn = ((pred == 0) & (y == 1)).sum()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = (
            0.0
            if precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), float(f1)
    return best_threshold


def _youden_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    best_threshold, best_j = 0.5, -1.0
    for threshold in np.unique(scores):
        pred = scores >= threshold
        tp = ((pred == 1) & (y == 1)).sum()
        tn = ((pred == 0) & (y == 0)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        fn = ((pred == 0) & (y == 1)).sum()
        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        j = sensitivity + specificity - 1
        if j > best_j:
            best_threshold, best_j = float(threshold), float(j)
    return best_threshold


def _cost_sensitive_threshold(
    y: np.ndarray, scores: np.ndarray, investigation_cost: float = 1000.0
) -> float:
    best_threshold, best_value = 0.5, -float("inf")
    for threshold in np.unique(scores):
        selected = scores >= threshold
        value = float(
            (y[selected] * 10_000).sum() - investigation_cost * selected.sum()
        )
        if value > best_value:
            best_threshold, best_value = float(threshold), value
    return best_threshold


def _expected_recovery_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    return _cost_sensitive_threshold(y, scores, investigation_cost=0.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_run_id(feature_mart_csv: str | Path) -> str:
    manifest = Path(feature_mart_csv).parent / "manifest.json"
    if manifest.exists():
        try:
            return str(
                json.loads(manifest.read_text(encoding="utf-8")).get(
                    "run_id", "unknown"
                )
            )
        except Exception:
            return "unknown"
    return "unknown"


def _objective_to_search_name(objective: str) -> str:
    return resolve_search_objective(
        objective,
        evaluation_scope="nested_cv_hyperparameter_selection",
        originating_config="MLConfig.cv_objective",
    ).search_objective


def _inner_cv_trials(
    X_train: pd.DataFrame, y_train: pd.Series, config: MLConfig, amounts=None
) -> pd.DataFrame:
    rows = []
    model_list, _ = _resolve_model_list(config)
    searchable = [
        model
        for model in model_list
        if model in {"LogisticRegression", "RandomForest", "ExtraTrees"}
    ]
    for model_name in searchable:
        try:
            result = run_hyperparameter_search(
                model_name,
                X_train,
                y_train,
                fraud_amounts=amounts,
                n_trials=min(config.inner_trials, 3),
                inner_folds=config.inner_folds,
                random_seed=config.random_seed,
                objective=config.cv_objective,
            )
            for row in result.trials:
                rows.append({"model": model_name, **row})
        except MetricResolutionError:
            raise
        except Exception as exc:
            rows.append(
                {
                    "model": model_name,
                    "trial": 0,
                    "inner_fold": 0,
                    "params": {},
                    "value": None,
                    "error": str(exc),
                }
            )
    return pd.DataFrame(rows)


def _ablation_outputs(
    df: pd.DataFrame,
    best_name: str,
    best_metric_value: float,
    objective: str,
    *,
    target_col: str,
) -> pd.DataFrame:
    model_name = best_name if best_name != "DummyClassifier" else "LogisticRegression"
    metrics = run_feature_ablation(
        df, model_names=[model_name], target_col=target_col
    )
    resolution = resolve_metric_column(
        objective,
        metrics.columns,
        evaluation_scope="legacy_feature_ablation",
        originating_config="MLConfig.selection_objective",
    )
    rows = []
    for row in metrics.to_dict(orient="records"):
        metric_value = float(row[resolution.column])
        rows.append(
            {
                "ablation_group": row.get("ablation_group", ""),
                "model": row.get("model", model_name),
                "selection_objective": objective,
                "metric_name": resolution.column,
                "metric_unit": resolution.unit,
                "metric_value": metric_value,
                resolution.column: metric_value,
                "pr_auc": row.get("pr_auc"),
                "retrained": True,
            }
        )
    if not any(str(row.get("ablation_group")) == "all_features" for row in rows):
        raise_metric_resolution_error(
            objective,
            metrics.columns,
            evaluation_scope="legacy_feature_ablation",
            originating_config="MLConfig.selection_objective",
            reason=(
                "ablation did not generate the required all_features baseline; "
                "the selected-model metric cannot be substituted"
            ),
        )
    return pd.DataFrame(rows)


def _task_metrics(
    df: pd.DataFrame,
    test_idx,
    y_test: pd.Series,
    scores: pd.Series,
    topk: pd.DataFrame,
    best_name: str,
    best_metric_value: float,
) -> pd.DataFrame:
    test_frame = df.loc[test_idx].copy()
    rows: list[dict[str, object]] = [
        {
            "task": "claim_level_fraud_detection",
            "status": "RUN",
            "model": best_name,
            "primary_metric": "selection_objective",
            "metric_value": float(best_metric_value),
            "metric_role": "primary_benchmark",
            "is_primary_result": True,
            "train_positives": int(
                pd.to_numeric(
                    df.drop(index=test_frame.index, errors="ignore").get("is_fraud", 0),
                    errors="coerce",
                )
                .fillna(0)
                .sum()
            ),
            "test_positives": int(
                pd.to_numeric(y_test, errors="coerce").fillna(0).sum()
            ),
        }
    ]
    provider_cols = [c for c in topk.columns if c.startswith("provider_")]
    rows.append(
        {
            "task": "provider_level_ranking",
            "status": "RUN" if provider_cols else "SKIPPED_NO_PROVIDER_IDS",
            "model": best_name,
            "primary_metric": provider_cols[0] if provider_cols else "",
            "metric_value": float(topk[provider_cols[0]].max())
            if provider_cols and not topk.empty
            else 0.0,
            "metric_role": "primary_benchmark"
            if provider_cols
            else "engineering_diagnostic",
            "is_primary_result": bool(provider_cols),
            "train_positives": int(
                df.drop(index=test_frame.index, errors="ignore")
                .groupby("provider_id")["is_fraud"]
                .max()
                .sum()
            )
            if {"provider_id", "is_fraud"}.issubset(df.columns)
            else 0,
            "test_positives": int(
                test_frame.groupby("provider_id")["is_fraud"].max().sum()
            )
            if {"provider_id", "is_fraud"}.issubset(test_frame.columns)
            else 0,
        }
    )
    if (
        "fraud_type_label" in test_frame.columns
        and test_frame["fraud_type_label"].notna().any()
    ):
        type_count = int(
            test_frame.loc[
                test_frame["fraud_type_label"].astype(str) != "", "fraud_type_label"
            ].nunique()
        )
        rows.append(
            {
                "task": "fraud_type_classification",
                "status": "RUN" if type_count else "SKIPPED_NO_TYPE_LABELS",
                "model": best_name,
                "primary_metric": "fraud_type_macro_f1_proxy",
                "metric_value": _fraud_type_macro_f1_proxy(test_frame, scores),
                "metric_role": "proxy_diagnostic",
                "is_primary_result": False,
                "train_positives": int(
                    df.drop(index=test_frame.index, errors="ignore")["fraud_type_label"]
                    .astype(str)
                    .ne("")
                    .sum()
                ),
                "test_positives": int(
                    test_frame["fraud_type_label"].astype(str).ne("").sum()
                ),
            }
        )
    else:
        rows.append(
            {
                "task": "fraud_type_classification",
                "status": "SKIPPED_NO_TYPE_LABELS",
                "model": best_name,
                "primary_metric": "",
                "metric_value": 0.0,
                "metric_role": "engineering_diagnostic",
                "is_primary_result": False,
            }
        )
    if "fraud_amount_yen" in test_frame.columns:
        amount = pd.to_numeric(test_frame["fraud_amount_yen"], errors="coerce").fillna(
            0.0
        )
        pred = pd.Series(scores, index=amount.index).astype(float) * max(
            float(amount.mean()), 1.0
        )
        mae = float((amount - pred).abs().mean())
        rows.append(
            {
                "task": "fraud_amount_regression",
                "status": "RUN",
                "model": best_name,
                "primary_metric": "mae",
                "metric_value": mae,
                "metric_role": "engineering_diagnostic",
                "is_primary_result": False,
            }
        )
    else:
        rows.append(
            {
                "task": "fraud_amount_regression",
                "status": "SKIPPED_NO_AMOUNT_LABELS",
                "model": best_name,
                "primary_metric": "",
                "metric_value": 0.0,
                "metric_role": "engineering_diagnostic",
                "is_primary_result": False,
            }
        )
    rows.extend(_generalization_task_rows(df, test_frame, scores, best_name))
    return pd.DataFrame(rows)


def _write_metric_role_outputs(task_metrics: pd.DataFrame, output_dir: Path) -> None:
    if task_metrics.empty:
        pd.DataFrame().to_csv(output_dir / "primary_benchmark_metrics.csv", index=False)
        pd.DataFrame().to_csv(output_dir / "engineering_diagnostics.csv", index=False)
        pd.DataFrame().to_csv(output_dir / "proxy_diagnostics.csv", index=False)
        return
    role = task_metrics.get(
        "metric_role", pd.Series("primary_benchmark", index=task_metrics.index)
    ).astype(str)
    task_metrics[role.eq("primary_benchmark")].to_csv(
        output_dir / "primary_benchmark_metrics.csv", index=False
    )
    task_metrics[role.eq("engineering_diagnostic")].to_csv(
        output_dir / "engineering_diagnostics.csv", index=False
    )
    task_metrics[role.eq("proxy_diagnostic")].to_csv(
        output_dir / "proxy_diagnostics.csv", index=False
    )


def _write_benchmark_task_outputs(
    output_dir: Path,
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    config: MLConfig,
    model_list: list[str],
) -> None:
    task_model = _task_model_name(model_list)
    tasks = [
        ("claim_binary", _claim_binary_task(df, X, y, config, task_model)),
        (
            "fraud_type_multiclass",
            _fraud_type_multiclass_task(df, X, config, task_model),
        ),
        ("provider_level", _provider_level_task(df, config, task_model)),
        ("edge_anomaly", _edge_anomaly_task(df, X, config, task_model)),
        ("heldout_fraud_type", _heldout_fraud_type_task(df, X, y, config, task_model)),
        ("heldout_prefecture", _heldout_prefecture_task(df, X, y, config, task_model)),
        ("temporal_drift", _temporal_drift_task(df, X, y, config, task_model)),
    ]
    for task_name, payload in tasks:
        task_dir = output_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        payload.get("dataset", pd.DataFrame()).to_csv(
            task_dir / "dataset.csv", index=False
        )
        payload.get("split", pd.DataFrame()).to_csv(task_dir / "split.csv", index=False)
        payload.get("metrics", pd.DataFrame()).to_csv(
            task_dir / "metrics.csv", index=False
        )
        payload.get("predictions", pd.DataFrame()).to_csv(
            task_dir / "predictions.csv", index=False
        )
        manifest = {
            "task": task_name,
            "target": payload.get("target", ""),
            "split_strategy": payload.get("split_strategy", ""),
            "split_justification": payload.get(
                "split_justification",
                _split_justification(str(payload.get("split_strategy", ""))),
            ),
            "model": payload.get("model", task_model),
            "status": payload.get("status", "SKIPPED"),
            "reason": payload.get("reason", ""),
            "held_out_value": payload.get("held_out_value", ""),
            "rows": int(len(payload.get("dataset", pd.DataFrame()))),
        }
        (task_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    provider_dataset = tasks[2][1].get("dataset", pd.DataFrame())
    if not provider_dataset.empty:
        provider_dataset.to_csv(output_dir / "provider_level_dataset.csv", index=False)


def _task_model_name(model_list: list[str]) -> str:
    for name in ["LogisticRegression", "RandomForest", "ExtraTrees"]:
        if name in model_list:
            return name
    for name in model_list:
        if name not in {"DummyClassifier", "IsolationForest"}:
            return name
    return "LogisticRegression"


def _claim_binary_task(
    df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, config: MLConfig, model_name: str
) -> dict[str, object]:
    train_idx, test_idx = train_test_split_indices(
        df,
        config.split_strategy,
        target_col=config.target_col,
        random_seed=config.random_seed,
        strict=True,
    )
    split_strategy = config.split_strategy
    if (
        str(config.experiment_mode).lower() == "manuscript"
        and "provider_id" in df.columns
    ):
        test_providers = set(df.loc[test_idx, "provider_id"].astype(str))
        guarded_train = np.array(
            [
                idx
                for idx in train_idx
                if str(df.loc[idx, "provider_id"]) not in test_providers
            ],
            dtype=int,
        )
        if len(guarded_train) and pd.Series(y).loc[guarded_train].nunique() >= 2:
            train_idx = guarded_train
            split_strategy = f"{config.split_strategy}_provider_guarded"
    return _fit_binary_task(
        "claim_binary",
        df,
        X,
        y,
        train_idx,
        test_idx,
        model_name,
        config.random_seed,
        target="is_fraud",
        split_strategy=split_strategy,
        split_justification=_split_justification(split_strategy),
        amounts=df.get("fraud_amount_yen"),
    )


def _fraud_type_multiclass_task(
    df: pd.DataFrame, X: pd.DataFrame, config: MLConfig, model_name: str
) -> dict[str, object]:
    if "fraud_type_label" not in df.columns:
        return _skipped_task("fraud_type", "fraud_type_label missing")
    labels = df["fraud_type_label"].fillna("").astype(str)
    mask = labels.ne("")
    dataset = df.loc[
        mask,
        [
            c
            for c in ["claim_id", "fraud_type_label", "claim_date", "provider_id"]
            if c in df.columns
        ],
    ].copy()
    if dataset["fraud_type_label"].nunique() < 2 or len(dataset) < 4:
        return _skipped_task(
            "fraud_type",
            "requires at least two fraud classes and four rows",
            dataset=dataset,
        )
    codes = {
        label: idx
        for idx, label in enumerate(sorted(dataset["fraud_type_label"].unique()))
    }
    if (
        "claim_date" in dataset.columns
        and pd.to_datetime(dataset["claim_date"], errors="coerce").notna().sum() >= 4
    ):
        dates = pd.to_datetime(dataset["claim_date"], errors="coerce")
        cutoff = dates.quantile(0.75)
        train_idx = dataset.index[dates < cutoff].to_numpy(dtype=int)
        test_idx = dataset.index[dates >= cutoff].to_numpy(dtype=int)
        split_strategy = "temporal_split_among_fraud_claims"
    else:
        work = dataset.assign(
            _target=dataset["fraud_type_label"].map(codes).astype(int)
        ).reset_index()
        train_pos, test_pos = train_test_split_indices(
            work,
            "random_stratified",
            target_col="_target",
            test_size=0.25,
            random_seed=config.random_seed,
        )
        train_idx = work.loc[train_pos, "index"].to_numpy(dtype=int)
        test_idx = work.loc[test_pos, "index"].to_numpy(dtype=int)
        split_strategy = "random_stratified_fallback_for_undated_fraud_claims"
    if len(train_idx) == 0 or len(test_idx) == 0:
        return _skipped_task("fraud_type", "empty train/test split", dataset=dataset)
    try:
        model = train_model(
            X.loc[train_idx],
            labels.loc[train_idx],
            model_name,
            random_seed=config.random_seed,
        )
        pred = pd.Series(model.predict(X.loc[test_idx]), index=test_idx).astype(str)
        truth = labels.loc[test_idx].astype(str)
        metrics = pd.DataFrame(
            [
                {
                    "task": "fraud_type_multiclass",
                    "model": model_name,
                    "accuracy": float((pred == truth).mean()),
                    "macro_f1": _macro_f1(truth, pred),
                    "train_rows": int(len(train_idx)),
                    "test_rows": int(len(test_idx)),
                    "class_count": int(len(codes)),
                }
            ]
        )
        predictions = pd.DataFrame(
            {
                "row_index": test_idx,
                "claim_id": df.loc[test_idx, "claim_id"].astype(str).to_numpy(),
                "y_true": truth.to_numpy(),
                "y_pred": pred.to_numpy(),
            }
        )
        return _task_payload(
            dataset,
            train_idx,
            test_idx,
            metrics,
            predictions,
            "fraud_type_label",
            split_strategy,
            model_name,
            split_justification=_split_justification(split_strategy),
        )
    except Exception as exc:
        return _skipped_task("fraud_type", str(exc), dataset=dataset)


def _provider_level_task(
    df: pd.DataFrame, config: MLConfig, model_name: str
) -> dict[str, object]:
    dataset = _provider_level_dataset(df)
    if dataset.empty or dataset["is_fraud_provider"].nunique() < 2:
        return _skipped_task(
            "provider_level",
            "requires positive and negative providers",
            dataset=dataset,
        )
    feature_cols = [
        c
        for c in dataset.columns
        if c
        not in {
            "provider_id",
            "is_fraud_provider",
            "fraud_claim_count",
            "fraud_amount_yen",
        }
    ]
    Xp = dataset[feature_cols].copy()
    yp = dataset["is_fraud_provider"].astype(int)
    train_idx, test_idx = train_test_split_indices(
        dataset,
        "provider_group",
        target_col="is_fraud_provider",
        test_size=0.25,
        random_seed=config.random_seed,
    )
    return _fit_binary_task(
        "provider_level",
        dataset,
        Xp,
        yp,
        train_idx,
        test_idx,
        model_name,
        config.random_seed,
        target="is_fraud_provider",
        split_strategy="provider_holdout",
        split_justification=_split_justification("provider_holdout"),
        amounts=dataset["fraud_amount_yen"],
        id_col="provider_id",
    )


def _provider_level_dataset(df: pd.DataFrame) -> pd.DataFrame:
    if "provider_id" not in df.columns:
        return pd.DataFrame()
    work = df.copy()
    work["is_fraud"] = (
        pd.to_numeric(work.get("is_fraud", 0), errors="coerce").fillna(0).astype(int)
    )
    work["fraud_amount_yen"] = pd.to_numeric(
        work.get("fraud_amount_yen", 0), errors="coerce"
    ).fillna(0.0)
    work["claim_total_points"] = pd.to_numeric(
        work.get("claim_total_points", work.get("total_points", 0)), errors="coerce"
    ).fillna(0.0)
    aggregations = {
        "claim_count": ("provider_id", "size"),
        "patient_count": ("patient_id", "nunique")
        if "patient_id" in work.columns
        else ("provider_id", "size"),
        "total_points": ("claim_total_points", "sum"),
        "mean_claim_points": ("claim_total_points", "mean"),
        "p95_claim_points": ("claim_total_points", lambda s: float(s.quantile(0.95))),
        "fraud_claim_count": ("is_fraud", "sum"),
        "fraud_amount_yen": ("fraud_amount_yen", "sum"),
    }
    provider = work.groupby("provider_id", as_index=False).agg(**aggregations)
    for source, target in [
        ("provider_graph_degree", "graph_degree"),
        ("provider_weighted_degree", "weighted_degree"),
        ("provider_shared_patient_density", "shared_patient_density"),
        ("provider_total_points_90d_zscore", "specialty_peer_zscore"),
    ]:
        if source in work.columns:
            values = (
                pd.to_numeric(work[source], errors="coerce")
                .fillna(0.0)
                .groupby(work["provider_id"])
                .mean()
            )
            provider[target] = provider["provider_id"].map(values).fillna(0.0)
        else:
            provider[target] = 0.0
    provider["is_fraud_provider"] = (provider["fraud_claim_count"] > 0).astype(int)
    return provider


def _edge_anomaly_task(
    df: pd.DataFrame, X: pd.DataFrame, config: MLConfig, model_name: str
) -> dict[str, object]:
    labels = (
        df.get("fraud_type_label", pd.Series("", index=df.index)).fillna("").astype(str)
    )
    y_edge = labels.str.contains(
        "provider_collusion|phantom_billing", regex=True
    ).astype(int)
    dataset = df[
        [
            c
            for c in ["claim_id", "patient_id", "provider_id", "claim_date"]
            if c in df.columns
        ]
    ].copy()
    dataset["is_edge_anomaly"] = y_edge
    if y_edge.nunique() < 2:
        return _skipped_task(
            "edge_anomaly",
            "requires edge anomaly positives and negatives",
            dataset=dataset,
        )
    if (
        "claim_date" in dataset.columns
        and pd.to_datetime(dataset["claim_date"], errors="coerce").notna().sum() >= 4
    ):
        train_idx, test_idx = train_test_split_indices(
            dataset,
            "temporal",
            target_col="is_edge_anomaly",
            test_size=0.25,
            random_seed=config.random_seed,
        )
        split_strategy = "temporal_edge_holdout"
    else:
        train_idx, test_idx = train_test_split_indices(
            dataset,
            "provider_group",
            target_col="is_edge_anomaly",
            test_size=0.25,
            random_seed=config.random_seed,
        )
        split_strategy = "provider_pair_holdout"
    return _fit_binary_task(
        "edge_anomaly",
        dataset,
        X,
        y_edge,
        train_idx,
        test_idx,
        model_name,
        config.random_seed,
        target="is_edge_anomaly",
        split_strategy=split_strategy,
        split_justification=_split_justification(split_strategy),
    )


def _heldout_fraud_type_task(
    df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, config: MLConfig, model_name: str
) -> dict[str, object]:
    if "fraud_type_label" not in df.columns:
        return _skipped_task("heldout_fraud_type", "fraud_type_label missing")
    fraud_types = df.loc[y.astype(int).eq(1), "fraud_type_label"].fillna("").astype(str)
    fraud_types = fraud_types[fraud_types.ne("")]
    if fraud_types.nunique() < 2:
        return _skipped_task("heldout_fraud_type", "requires at least two fraud types")
    holdout = str(fraud_types.value_counts().index[-1])
    label_values = df["fraud_type_label"].fillna("").astype(str)
    other_fraud = df.index[y.astype(int).eq(1) & ~label_values.eq(holdout)].to_numpy(
        dtype=int
    )
    holdout_fraud = df.index[y.astype(int).eq(1) & label_values.eq(holdout)].to_numpy(
        dtype=int
    )
    nonfraud = df.index[y.astype(int).eq(0)].to_numpy(dtype=int)
    rng = np.random.default_rng(config.random_seed)
    rng.shuffle(nonfraud)
    cut = max(1, len(nonfraud) // 2)
    train_idx = np.sort(np.concatenate([other_fraud, nonfraud[:cut]])).astype(int)
    test_idx = np.sort(np.concatenate([holdout_fraud, nonfraud[cut:]])).astype(int)
    payload = _fit_binary_task(
        "heldout_fraud_type",
        df,
        X,
        y,
        train_idx,
        test_idx,
        model_name,
        config.random_seed,
        target="is_fraud",
        split_strategy="strict_unseen_fraud_type",
        split_justification=_split_justification("strict_unseen_fraud_type"),
    )
    payload["held_out_value"] = holdout
    return payload


def _heldout_prefecture_task(
    df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, config: MLConfig, model_name: str
) -> dict[str, object]:
    pref_col = (
        "provider_prefecture"
        if "provider_prefecture" in df.columns
        else "patient_prefecture"
        if "patient_prefecture" in df.columns
        else "prefecture"
        if "prefecture" in df.columns
        else ""
    )
    if not pref_col:
        return _skipped_task("heldout_prefecture", "prefecture column missing")
    holdout = str(df[pref_col].astype(str).value_counts().index[-1])
    test_mask = df[pref_col].astype(str).eq(holdout)
    train_idx = df.index[~test_mask].to_numpy(dtype=int)
    test_idx = df.index[test_mask].to_numpy(dtype=int)
    split_strategy = f"strict_unseen_geography_{pref_col}"
    payload = _fit_binary_task(
        "heldout_prefecture",
        df,
        X,
        y,
        train_idx,
        test_idx,
        model_name,
        config.random_seed,
        target="is_fraud",
        split_strategy=split_strategy,
        split_justification=_split_justification(split_strategy),
    )
    payload["held_out_value"] = holdout
    return payload


def _temporal_drift_task(
    df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, config: MLConfig, model_name: str
) -> dict[str, object]:
    if "claim_date" not in df.columns:
        return _skipped_task("temporal_drift", "claim_date missing")
    dates = pd.to_datetime(df["claim_date"], errors="coerce")
    if dates.notna().sum() < 4:
        return _skipped_task("temporal_drift", "not enough dated rows")
    cutoff = dates.quantile(0.75)
    train_idx = df.index[dates < cutoff].to_numpy(dtype=int)
    test_idx = df.index[dates >= cutoff].to_numpy(dtype=int)
    return _fit_binary_task(
        "temporal_drift",
        df,
        X,
        y,
        train_idx,
        test_idx,
        model_name,
        config.random_seed,
        target="is_fraud",
        split_strategy="late_period_holdout",
        split_justification=_split_justification("late_period_holdout"),
    )


def _fit_binary_task(
    task: str,
    dataset: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    train_idx,
    test_idx,
    model_name: str,
    random_seed: int,
    *,
    target: str,
    split_strategy: str,
    split_justification: str = "",
    amounts=None,
    id_col: str = "claim_id",
) -> dict[str, object]:
    train_idx = np.asarray(train_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    if len(train_idx) == 0 or len(test_idx) == 0:
        return _skipped_task(
            task,
            "empty train/test split",
            dataset=dataset,
            target=target,
            split_strategy=split_strategy,
            split_justification=split_justification,
            model=model_name,
        )
    y_train = pd.Series(y).loc[train_idx].astype(int)
    y_test = pd.Series(y).loc[test_idx].astype(int)
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        return _skipped_task(
            task,
            "train/test split needs both target classes",
            dataset=dataset,
            target=target,
            split_strategy=split_strategy,
            split_justification=split_justification,
            model=model_name,
        )
    try:
        model = train_model(
            X.loc[train_idx], y_train, model_name, random_seed=random_seed
        )
        scores = model.predict_proba(X.loc[test_idx])[:, 1]
        amount_test = pd.Series(amounts).loc[test_idx] if amounts is not None else None
        metrics_dict, _ = evaluate_scores(y_test, scores, amount_test)
        metrics_dict.update(
            {
                "task": task,
                "model": model_name,
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "train_positives": int(y_train.sum()),
                "test_positives": int(y_test.sum()),
            }
        )
        ids = (
            dataset.loc[test_idx, id_col].astype(str).to_numpy()
            if id_col in dataset.columns
            else test_idx.astype(str)
        )
        predictions = pd.DataFrame(
            {
                "row_index": test_idx,
                id_col: ids,
                "y_true": y_test.to_numpy(),
                "score": scores,
            }
        )
        return _task_payload(
            dataset,
            train_idx,
            test_idx,
            pd.DataFrame([metrics_dict]),
            predictions,
            target,
            split_strategy,
            model_name,
            split_justification=split_justification
            or _split_justification(split_strategy),
        )
    except Exception as exc:
        return _skipped_task(
            task,
            str(exc),
            dataset=dataset,
            target=target,
            split_strategy=split_strategy,
            split_justification=split_justification,
            model=model_name,
        )


def _task_payload(
    dataset: pd.DataFrame,
    train_idx,
    test_idx,
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    target: str,
    split_strategy: str,
    model: str,
    split_justification: str = "",
) -> dict[str, object]:
    split = pd.DataFrame(
        [
            *(
                {"row_index": int(idx), "split": "train"}
                for idx in np.asarray(train_idx, dtype=int)
            ),
            *(
                {"row_index": int(idx), "split": "test"}
                for idx in np.asarray(test_idx, dtype=int)
            ),
        ]
    )
    return {
        "status": "RUN",
        "dataset": dataset,
        "split": split,
        "metrics": metrics,
        "predictions": predictions,
        "target": target,
        "split_strategy": split_strategy,
        "split_justification": split_justification
        or _split_justification(split_strategy),
        "model": model,
    }


def _skipped_task(
    task: str,
    reason: str,
    *,
    dataset: pd.DataFrame | None = None,
    target: str = "",
    split_strategy: str = "",
    split_justification: str = "",
    model: str = "",
) -> dict[str, object]:
    metrics = pd.DataFrame([{"task": task, "status": "SKIPPED", "reason": reason}])
    return {
        "status": "SKIPPED",
        "reason": reason,
        "dataset": pd.DataFrame() if dataset is None else dataset,
        "split": pd.DataFrame(columns=["row_index", "split"]),
        "metrics": metrics,
        "predictions": pd.DataFrame(),
        "target": target,
        "split_strategy": split_strategy,
        "split_justification": split_justification
        or _split_justification(split_strategy),
        "model": model,
    }


def _split_justification(split_strategy: str) -> str:
    strategy = str(split_strategy)
    if strategy in {
        "temporal",
        "temporal_blocked",
        "temporal_provider_guarded",
    } or strategy.startswith("temporal"):
        return "Later claim dates are held out to emulate prospective deployment and reduce time leakage."
    if "provider_guarded" in strategy:
        return "Providers observed in the held-out period are removed from training to guard provider memorization."
    if strategy == "provider_holdout":
        return "Entire providers are held out so provider-level ranking is evaluated on unseen billing entities."
    if strategy == "provider_pair_holdout":
        return "Provider-patient edge examples are held out by provider grouping when dates are unavailable."
    if strategy == "strict_unseen_fraud_type":
        return "One fraud type is excluded from training and used only for test-time generalization."
    if strategy.startswith("strict_unseen_geography"):
        return "One geography is excluded from training and used only for test-time generalization."
    if strategy == "late_period_holdout":
        return "The latest claims period is reserved for testing temporal drift robustness."
    if "random_stratified_fallback" in strategy:
        return "Fallback used only when dated fraud-claim rows are unavailable; manuscript runs should provide claim_date."
    if strategy in {"random_stratified", "stratified_random"}:
        return "Stratified random split for smoke experiments and non-manuscript diagnostics."
    return "Task-specific split recorded for reproducibility."


def _macro_f1(y_true: pd.Series, y_pred: pd.Series) -> float:
    labels = sorted(set(y_true.astype(str)).union(set(y_pred.astype(str))))
    scores = []
    for label in labels:
        truth = y_true.astype(str).eq(label)
        pred = y_pred.astype(str).eq(label)
        tp = int((truth & pred).sum())
        fp = int((~truth & pred).sum())
        fn = int((truth & ~pred).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        scores.append(
            0.0
            if precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
    return float(np.mean(scores)) if scores else 0.0


def _fraud_type_macro_f1_proxy(test_frame: pd.DataFrame, scores: pd.Series) -> float:
    if "fraud_type_label" not in test_frame.columns:
        return 0.0
    positives = test_frame["fraud_type_label"].fillna("").astype(str) != ""
    if positives.sum() == 0:
        return 0.0
    score_series = pd.Series(np.asarray(scores, dtype=float), index=test_frame.index)
    threshold = float(score_series.quantile(0.9)) if len(score_series) else 0.5
    pred_positive = score_series >= threshold
    labels = sorted(set(test_frame.loc[positives, "fraud_type_label"].astype(str)))
    f1s = []
    for label in labels:
        truth = test_frame["fraud_type_label"].astype(str).eq(label)
        tp = int((truth & pred_positive).sum())
        fp = int((~truth & pred_positive).sum())
        fn = int((truth & ~pred_positive).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1s.append(
            0.0
            if precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
    return float(np.mean(f1s)) if f1s else 0.0


def _generalization_task_rows(
    df: pd.DataFrame, test_frame: pd.DataFrame, scores: pd.Series, best_name: str
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    score_series = pd.Series(np.asarray(scores, dtype=float), index=test_frame.index)
    if "fraud_type_label" in df.columns:
        fraud_types = sorted(
            set(
                df.loc[
                    df["fraud_type_label"].fillna("").astype(str) != "",
                    "fraud_type_label",
                ].astype(str)
            )
        )
        holdout = fraud_types[-1] if fraud_types else ""
        holdout_test = (
            test_frame["fraud_type_label"].astype(str).eq(holdout)
            if holdout
            else pd.Series(False, index=test_frame.index)
        )
        rows.append(
            {
                "task": "out_of_fraud_type_generalization",
                "status": "RUN"
                if holdout and holdout_test.any()
                else "SKIPPED_NO_HELD_OUT_TYPE_IN_TEST",
                "model": best_name,
                "primary_metric": "held_out_type_recall_proxy",
                "metric_value": float(
                    (score_series.loc[holdout_test] >= score_series.median()).mean()
                )
                if holdout_test.any()
                else 0.0,
                "metric_role": "proxy_diagnostic",
                "is_primary_result": False,
                "held_out_value": holdout,
            }
        )
    pref_col = (
        "provider_prefecture"
        if "provider_prefecture" in df.columns
        else "patient_prefecture"
        if "patient_prefecture" in df.columns
        else ""
    )
    if pref_col:
        holdout_pref = str(df[pref_col].astype(str).value_counts().tail(1).index[0])
        pref_mask = test_frame[pref_col].astype(str).eq(holdout_pref)
        rows.append(
            {
                "task": "out_of_prefecture_generalization",
                "status": "RUN"
                if pref_mask.any()
                else "SKIPPED_NO_HELD_OUT_PREFECTURE_IN_TEST",
                "model": best_name,
                "primary_metric": "held_out_prefecture_rows",
                "metric_value": float(pref_mask.sum()),
                "metric_role": "engineering_diagnostic",
                "is_primary_result": False,
                "held_out_value": holdout_pref,
            }
        )
    if "claim_date" in df.columns:
        dates = pd.to_datetime(df["claim_date"], errors="coerce")
        cutoff = dates.quantile(0.75)
        drift_mask = pd.to_datetime(test_frame["claim_date"], errors="coerce") >= cutoff
        rows.append(
            {
                "task": "temporal_drift_generalization",
                "status": "RUN" if drift_mask.any() else "SKIPPED_NO_LATE_PERIOD_TEST",
                "model": best_name,
                "primary_metric": "late_period_rows",
                "metric_value": float(drift_mask.sum()),
                "metric_role": "engineering_diagnostic",
                "is_primary_result": False,
            }
        )
    edge_target = (
        test_frame.get("fraud_type_label", pd.Series("", index=test_frame.index))
        .astype(str)
        .str.contains("provider_collusion|phantom_billing", regex=True)
    )
    rows.append(
        {
            "task": "patient_provider_edge_anomaly_detection",
            "status": "RUN" if edge_target.any() else "SKIPPED_NO_EDGE_LABELS",
            "model": best_name,
            "primary_metric": "edge_positive_rows",
            "metric_value": float(edge_target.sum()),
        }
    )
    return rows


def _calibration_curve(y_true, scores, n_bins: int = 10) -> pd.DataFrame:
    import numpy as np

    y = pd.Series(y_true).reset_index(drop=True).astype(float)
    s = pd.Series(scores).reset_index(drop=True).astype(float).clip(0, 1)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for idx, (lo, hi) in enumerate(zip(bins[:-1], bins[1:]), start=1):
        mask = (s >= lo) & (s < hi if hi < 1 else s <= hi)
        rows.append(
            {
                "bin": idx,
                "score_min": lo,
                "score_max": hi,
                "mean_predicted": float(s[mask].mean()) if mask.any() else 0.0,
                "observed_rate": float(y[mask].mean()) if mask.any() else 0.0,
                "count": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)
