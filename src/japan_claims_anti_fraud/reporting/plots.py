"""Publication-quality PNG and SVG plot writers for ML experiment reports.

The public API intentionally preserves the historical ``*_svg`` function names
used by the CLI/tests.  Each rendered PNG is accompanied by a true vector SVG
with the same stem so release and manuscript workflows can choose either.

The report generator is data-driven and tolerant of missing optional CSV files:
it creates each figure only when the corresponding source artifact exists with
the required columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from japan_claims_anti_fraud.ml.metric_contract import (
    raise_metric_resolution_error,
    resolve_metric_column,
)


PNG_DPI = 180


def write_experiment_report_svgs(experiment_dir: str | Path) -> list[Path]:
    """Write all available report figures as PNG files.

    Despite the historical function name, this writes PNG files and returns the
    paths created.
    """

    exp_dir = Path(experiment_dir)
    written: list[Path] = []

    metrics = _read_csv_if_exists(exp_dir / "metrics_summary.csv")
    if _has_columns(metrics, ["model", "pr_auc"]):
        written.append(
            write_bar_svg(
                metrics.sort_values("pr_auc", ascending=False),
                "model",
                "pr_auc",
                exp_dir / "pr_auc_model_comparison.png",
                title="PR-AUC by model",
                x_label="PR-AUC",
                max_rows=20,
                )
        )
    if _has_columns(metrics, ["model", "roc_auc"]):
        written.append(
            write_bar_svg(
                metrics.sort_values("roc_auc", ascending=False),
                "model",
                "roc_auc",
                exp_dir / "roc_curves" / "roc_auc_model_comparison.png",
                title="ROC-AUC by model",
                x_label="ROC-AUC",
                max_rows=20,
                )
        )

    model_comparison = _read_csv_if_exists(exp_dir / "model_comparison.csv")
    comparison_metric = _model_comparison_metric(model_comparison)
    if model_comparison is not None and comparison_metric and "model" in model_comparison.columns:
        written.append(
            write_bar_svg(
                model_comparison.sort_values(comparison_metric, ascending=False),
                "model",
                comparison_metric,
                exp_dir / f"model_comparison_{comparison_metric}.png",
                title="Development model comparison",
                x_label=comparison_metric,
                max_rows=20,
                )
        )

    topk = _read_csv_if_exists(exp_dir / "top_k_metrics.csv")
    if _has_columns(topk, ["k", "precision_at_k", "recall_at_k"]):
        written.append(
            write_multi_line_svg(
                topk,
                x_col="k",
                y_cols=["precision_at_k", "recall_at_k"],
                output_svg=exp_dir / "pr_curves" / "top_k_precision_recall.png",
                title="Precision and recall at review budget",
                x_label="Reviewed budget / k",
                y_label="Metric value",
                y_bounds=(0.0, 1.0),
            )
        )
    if _has_columns(topk, ["k", "fraud_amount_recovered_at_k"]):
        written.append(
            write_line_svg(
                topk,
                "k",
                "fraud_amount_recovered_at_k",
                exp_dir / "pr_curves" / "amount_recovered_at_k.png",
                title="Fraud amount recovered at review budget",
                x_label="Reviewed budget / k",
                y_label="Recovered fraud amount",
                )
        )
    if _has_columns(topk, ["k", "lift_at_k"]):
        written.append(
            write_line_svg(
                topk,
                "k",
                "lift_at_k",
                exp_dir / "pr_curves" / "lift_at_k.png",
                title="Lift at review budget",
                x_label="Reviewed budget / k",
                y_label="Lift",
                )
        )

    calibration_curve = _read_csv_if_exists(exp_dir / "calibration_curve.csv")
    pred_col = _first_existing_column(calibration_curve, ["mean_predicted_probability", "mean_predicted", "predicted_probability", "mean_score"])
    obs_col = _first_existing_column(calibration_curve, ["observed_fraction", "observed_rate", "fraction_of_positives", "actual_rate"])
    if calibration_curve is not None and pred_col and obs_col:
        written.append(
            write_calibration_svg(
                calibration_curve,
                pred_col=pred_col,
                obs_col=obs_col,
                output_svg=exp_dir / "calibration_curves" / "calibration_curve.png",
                title="Calibration curve",
            )
        )

    calibration_metrics = _read_csv_if_exists(exp_dir / "calibration_metrics.csv")
    calibration_cols = [
        c
        for c in ["brier_score", "ece", "expected_calibration_error", "log_loss"]
        if calibration_metrics is not None and c in calibration_metrics.columns
    ]
    if calibration_metrics is not None and calibration_cols:
        written.append(
            write_bar_svg(
                _one_row_metrics_to_long(calibration_metrics, calibration_cols),
                "metric",
                "value",
                exp_dir / "calibration_curves" / "calibration_metrics.png",
                title="Calibration diagnostics",
                x_label="Metric value",
                )
        )

    feature_importance = _read_csv_if_exists(exp_dir / "model_feature_importance.csv")
    if feature_importance is None:
        feature_importance = _read_csv_if_exists(exp_dir / "feature_importance.csv")
    importance_col = _first_existing_column(feature_importance, ["importance", "coefficient", "gain", "weight"])
    if feature_importance is not None and importance_col and "feature" in feature_importance.columns:
        written.append(
            write_bar_svg(
                feature_importance.sort_values(importance_col, ascending=False),
                "feature",
                importance_col,
                exp_dir / "feature_importance" / "feature_importance.png",
                title="Feature importance",
                x_label=importance_col,
                max_rows=25,
                )
        )

    permutation_importance = _read_csv_if_exists(exp_dir / "permutation_importance.csv")
    perm_col = _first_existing_column(permutation_importance, ["importance", "mean_importance", "importance_mean"])
    if permutation_importance is not None and perm_col and "feature" in permutation_importance.columns:
        written.append(
            write_bar_svg(
                permutation_importance.sort_values(perm_col, ascending=False),
                "feature",
                perm_col,
                exp_dir / "feature_importance" / "permutation_importance.png",
                title="Permutation importance",
                x_label=perm_col,
                max_rows=25,
                )
        )

    shap_summary = _read_csv_if_exists(exp_dir / "shap_summary.csv")
    shap_col = _first_existing_column(shap_summary, ["mean_abs_shap", "importance", "contribution_proxy"])
    actual_shap = False
    if shap_summary is not None:
        if "method" in shap_summary.columns:
            actual_shap = shap_summary["method"].astype(str).str.lower().eq("shap").all()
        elif "status" in shap_summary.columns:
            actual_shap = shap_summary["status"].astype(str).str.upper().eq("ACTUAL_SHAP").all()
    if actual_shap and shap_col and "feature" in shap_summary.columns:
        written.append(
            write_bar_svg(
                shap_summary.sort_values(shap_col, ascending=False),
                "feature",
                shap_col,
                exp_dir / "feature_importance" / "shap_summary.png",
                title="SHAP summary",
                x_label=shap_col,
                max_rows=25,
                )
        )

    threshold_metrics = _read_csv_if_exists(exp_dir / "threshold_metrics.csv")
    if _has_columns(threshold_metrics, ["threshold_strategy", "precision", "recall"]):
        written.append(
            write_grouped_bar_svg(
                threshold_metrics.dropna(subset=["precision", "recall"], how="all"),
                "threshold_strategy",
                ["precision", "recall"],
                exp_dir / "confusion_matrices" / "threshold_precision_recall.png",
                title="Threshold precision and recall",
                y_label="Metric value",
                y_bounds=(0.0, 1.0),
                )
        )

    primary = _read_csv_if_exists(exp_dir / "primary_benchmark_metrics.csv")
    if _has_columns(primary, ["task", "metric_value"]):
        written.append(
            write_bar_svg(
                primary.sort_values("metric_value", ascending=False),
                "task",
                "metric_value",
                exp_dir / "primary_benchmark_metrics.png",
                title="Primary benchmark metrics",
                x_label="Metric value",
                max_rows=30,
                )
        )

    task_metrics = _read_csv_if_exists(exp_dir / "task_metrics.csv")
    if _has_columns(task_metrics, ["task", "metric_value"]):
        label_col = "task"
        plot_df = task_metrics.copy()
        if "model" in plot_df.columns:
            plot_df["task_model"] = plot_df["task"].astype(str) + " / " + plot_df["model"].astype(str)
            label_col = "task_model"
        written.append(
            write_bar_svg(
                plot_df.sort_values("metric_value", ascending=False),
                label_col,
                "metric_value",
                exp_dir / "task_metric_summary.png",
                title="Benchmark task metrics",
                x_label="Metric value",
                max_rows=30,
                )
        )

    _write_task_prediction_plots(exp_dir, written)
    return written


def _model_comparison_metric(frame: pd.DataFrame | None) -> str | None:
    """Resolve report model comparison to its declared generated metric."""

    if frame is None or frame.empty:
        return None
    if "selection_metric" not in frame.columns:
        raise_metric_resolution_error(
            "<undeclared>",
            frame.columns,
            evaluation_scope="development_model_comparison_report",
            originating_config="model_comparison.csv.selection_metric",
            reason=(
                "report input does not declare its requested selection metric; "
                "PR AUC cannot be assumed"
            ),
        )
    declared = sorted(
        {
            str(value)
            for value in frame["selection_metric"].dropna().astype(str)
            if str(value)
        }
    )
    if len(declared) != 1:
        raise_metric_resolution_error(
            "|".join(declared) if declared else "",
            frame.columns,
            evaluation_scope="development_model_comparison_report",
            originating_config="model_comparison.csv.selection_metric",
            reason="report input must declare exactly one selection metric",
        )
    resolution = resolve_metric_column(
        declared[0],
        frame.columns,
        evaluation_scope="development_model_comparison_report",
        originating_config="model_comparison.csv.selection_metric",
    )
    if "selection_metric_unit" in frame.columns:
        units = sorted(
            {
                str(value)
                for value in frame["selection_metric_unit"].dropna().astype(str)
                if str(value)
            }
        )
        if units != [resolution.unit]:
            raise_metric_resolution_error(
                declared[0],
                frame.columns,
                evaluation_scope="development_model_comparison_report",
                originating_config="model_comparison.csv.selection_metric_unit",
                reason=(
                    f"declared metric unit {units!r} does not equal "
                    f"registered unit {resolution.unit!r}"
                ),
            )
    return resolution.column


def write_experiment_report_pngs(experiment_dir: str | Path) -> list[Path]:
    """Explicit PNG alias for new callers."""

    return write_experiment_report_svgs(experiment_dir)


def write_bar_svg(
        df: pd.DataFrame,
        label_col: str,
        value_col: str,
        output_svg: str | Path,
        title: str = "",
        *,
        x_label: str = "",
        max_rows: int = 20,
) -> Path:
    """Write a horizontal bar chart as PNG."""

    output_path = _png_path(output_svg)
    data = _clean_numeric_frame(df, [label_col], [value_col]).head(max_rows)

    height = max(4.2, 0.34 * max(len(data), 1) + 1.5)
    fig, ax = plt.subplots(figsize=(9.5, height), dpi=PNG_DPI)

    if data.empty:
        _no_data(ax, title)
        return _save(fig, output_path)

    labels = [_truncate(str(v), 44) for v in data[label_col].tolist()]
    values = pd.to_numeric(data[value_col], errors="coerce").fillna(0.0).astype(float).to_numpy()
    y_pos = np.arange(len(labels))

    ax.barh(y_pos, values, color="#2f6f9f", edgecolor="#1f4e73", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(x_label or value_col)
    ax.set_title(title or value_col, pad=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    if len(values):
        value_range = max(abs(values).max(), 1e-12)
        for idx, value in enumerate(values):
            offset = value_range * 0.012
            ha = "left" if value >= 0 else "right"
            x = value + offset if value >= 0 else value - offset
            ax.text(x, idx, _format_number(value), va="center", ha=ha, fontsize=8)

    fig.tight_layout()
    return _save(fig, output_path)


def write_line_svg(
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        output_svg: str | Path,
        title: str = "",
        *,
        x_label: str = "",
        y_label: str = "",
        x_bounds: tuple[float, float] | None = None,
        y_bounds: tuple[float, float] | None = None,
) -> Path:
    return write_multi_line_svg(
        df,
        x_col,
        [y_col],
        output_svg,
        title=title,
        x_label=x_label,
        y_label=y_label,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
    )


def write_multi_line_svg(
        df: pd.DataFrame,
        x_col: str,
        y_cols: Sequence[str],
        output_svg: str | Path,
        title: str = "",
        *,
        x_label: str = "",
        y_label: str = "",
        x_bounds: tuple[float, float] | None = None,
        y_bounds: tuple[float, float] | None = None,
) -> Path:
    """Write a multi-series line chart as PNG."""

    output_path = _png_path(output_svg)
    y_cols = [c for c in y_cols if c in df.columns]
    data = _clean_numeric_frame(df, [], [x_col, *y_cols]).sort_values(x_col)

    fig, ax = plt.subplots(figsize=(8.6, 5.3), dpi=PNG_DPI)

    if data.empty or not y_cols:
        _no_data(ax, title)
        return _save(fig, output_path)

    for col in y_cols:
        ax.plot(data[x_col], data[col], marker="o", linewidth=2, markersize=4, label=_clean_label(col))

    ax.set_title(title or y_cols[0], pad=12, fontweight="bold")
    ax.set_xlabel(x_label or x_col)
    ax.set_ylabel(y_label or "")
    if x_bounds:
        ax.set_xlim(*x_bounds)
    if y_bounds:
        ax.set_ylim(*y_bounds)
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    if len(y_cols) > 1:
        ax.legend(frameon=False, loc="best")

    fig.tight_layout()
    return _save(fig, output_path)


def write_grouped_bar_svg(
        df: pd.DataFrame,
        label_col: str,
        value_cols: Sequence[str],
        output_svg: str | Path,
        title: str = "",
        *,
        y_label: str = "",
        y_bounds: tuple[float, float] | None = None,
        max_rows: int = 18,
) -> Path:
    """Write a grouped vertical bar chart as PNG."""

    output_path = _png_path(output_svg)
    value_cols = [c for c in value_cols if c in df.columns]
    data = _clean_numeric_frame(df, [label_col], value_cols).head(max_rows)

    fig, ax = plt.subplots(figsize=(10.2, 5.7), dpi=PNG_DPI)

    if data.empty or not value_cols:
        _no_data(ax, title)
        return _save(fig, output_path)

    x = np.arange(len(data))
    width = 0.78 / max(len(value_cols), 1)

    for offset, col in enumerate(value_cols):
        values = data[col].astype(float).to_numpy()
        ax.bar(x + offset * width - (len(value_cols) - 1) * width / 2, values, width=width, label=_clean_label(col))

    ax.set_title(title, pad=12, fontweight="bold")
    ax.set_ylabel(y_label)
    ax.set_xticks(x)
    ax.set_xticklabels([_truncate(str(v), 22) for v in data[label_col]], rotation=35, ha="right", fontsize=8)
    if y_bounds:
        ax.set_ylim(*y_bounds)
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="best")

    fig.tight_layout()
    return _save(fig, output_path)


def write_calibration_svg(
        df: pd.DataFrame,
        *,
        pred_col: str,
        obs_col: str,
        output_svg: str | Path,
        title: str = "Calibration curve",
) -> Path:
    """Write a reliability/calibration curve as PNG."""

    output_path = _png_path(output_svg)
    count_col = _first_existing_column(df, ["count", "n", "samples"])
    numeric_cols = [pred_col, obs_col] + ([count_col] if count_col else [])
    data = _clean_numeric_frame(df, [], numeric_cols).sort_values(pred_col)

    fig, ax = plt.subplots(figsize=(6.6, 5.8), dpi=PNG_DPI)

    if data.empty:
        _no_data(ax, title)
        return _save(fig, output_path)

    ax.plot([0, 1], [0, 1], linestyle="--", color="#6b7280", linewidth=1.4, label="Perfect calibration")
    sizes = None
    if count_col:
        counts = data[count_col].astype(float).clip(lower=0)
        max_count = max(float(counts.max()), 1.0)
        sizes = 35 + 180 * np.sqrt(counts / max_count)
    ax.scatter(data[pred_col], data[obs_col], s=sizes if sizes is not None else 70, color="#2f6f9f", edgecolor="white", linewidth=0.8, alpha=0.88, label="Observed bins")
    ax.plot(data[pred_col], data[obs_col], color="#2f6f9f", linewidth=2)

    ax.set_title(title, pad=12, fontweight="bold")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    return _save(fig, output_path)


def write_confusion_matrix_svg(
        *,
        tp: int,
        fp: int,
        tn: int,
        fn: int,
        output_svg: str | Path,
        title: str = "Confusion matrix",
        positive_label: str = "Fraud",
        negative_label: str = "Non-fraud",
) -> Path:
    """Write a proper 2x2 binary confusion matrix heatmap as PNG."""

    output_path = _png_path(output_svg)
    matrix = np.array([[tn, fp], [fn, tp]], dtype=float)
    total = max(float(matrix.sum()), 1.0)

    fig, ax = plt.subplots(figsize=(6.8, 6.1), dpi=PNG_DPI)
    im = ax.imshow(matrix, cmap="Blues")

    ax.set_title(title, pad=14, fontweight="bold")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([negative_label, positive_label])
    ax.set_yticks([0, 1])
    ax.set_yticklabels([negative_label, positive_label])

    labels = np.array([["TN", "FP"], ["FN", "TP"]])
    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(2):
        for j in range(2):
            count = int(matrix[i, j])
            pct = count / total
            color = "white" if matrix[i, j] > threshold else "#111827"
            ax.text(j, i, f"{labels[i, j]}\n{count:,}\n{pct:.1%}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    ax.text(
        0.5,
        -0.18,
        f"Precision={precision:.3f}   Recall={recall:.3f}   Specificity={specificity:.3f}   F1={f1:.3f}",
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=9.5,
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Count")
    fig.tight_layout()
    return _save(fig, output_path)


def write_roc_curve_svg(predictions: pd.DataFrame, output_svg: str | Path, title: str = "ROC curve") -> Path:
    curve = _binary_curve(predictions, curve_type="roc")
    return write_line_svg(
        curve,
        "fpr",
        "tpr",
        output_svg,
        title=title,
        x_label="False positive rate",
        y_label="True positive rate",
        x_bounds=(0.0, 1.0),
        y_bounds=(0.0, 1.0),
    )


def write_pr_curve_svg(predictions: pd.DataFrame, output_svg: str | Path, title: str = "Precision-recall curve") -> Path:
    curve = _binary_curve(predictions, curve_type="pr")
    return write_line_svg(
        curve,
        "recall",
        "precision",
        output_svg,
        title=title,
        x_label="Recall",
        y_label="Precision",
        x_bounds=(0.0, 1.0),
        y_bounds=(0.0, 1.0),
    )


def write_multiclass_confusion_matrix_png(
        y_true: pd.Series,
        y_pred: pd.Series,
        output_png: str | Path,
        title: str = "Multiclass confusion matrix",
        *,
        max_classes: int = 20,
) -> Path:
    """Write a multiclass confusion matrix heatmap for fraud-type tasks."""

    output_path = _png_path(output_png)
    truth = y_true.fillna("").astype(str)
    pred = y_pred.fillna("").astype(str)
    labels = sorted(set(truth).union(set(pred)))
    labels = [label for label in labels if label][:max_classes]

    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    index = {label: i for i, label in enumerate(labels)}
    for t, p in zip(truth, pred):
        if t in index and p in index:
            matrix[index[t], index[p]] += 1

    fig_w = max(6.8, min(12.0, 0.52 * len(labels) + 3.2))
    fig_h = max(6.2, min(12.0, 0.52 * len(labels) + 2.8))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=PNG_DPI)

    if not labels:
        _no_data(ax, title)
        return _save(fig, output_path)

    im = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title, pad=14, fontweight="bold")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels([_truncate(label, 18) for label in labels], rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels([_truncate(label, 18) for label in labels], fontsize=7)

    threshold = matrix.max() / 2 if matrix.size else 0
    if len(labels) <= 12:
        for i in range(len(labels)):
            for j in range(len(labels)):
                value = matrix[i, j]
                if value:
                    ax.text(j, i, f"{value}", ha="center", va="center", color="white" if value > threshold else "#111827", fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Count")
    fig.tight_layout()
    return _save(fig, output_path)


def write_feature_importance_svg(df: pd.DataFrame, output_svg: str | Path, title: str = "Feature importance") -> Path:
    return write_bar_svg(df.sort_values("importance", ascending=False), "feature", "importance", output_svg, title=title, x_label="Importance")


def _write_task_prediction_plots(exp_dir: Path, written: list[Path]) -> None:
    task_dirs = [p for p in exp_dir.iterdir() if p.is_dir() and (p / "predictions.csv").exists()]

    for task_dir in sorted(task_dirs):
        task_name = task_dir.name
        pred = _read_csv_if_exists(task_dir / "predictions.csv")
        if pred is None or pred.empty:
            continue

        y_col = _find_truth_column(pred)
        score_col = _find_score_column(pred)
        pred_col = _find_predicted_label_column(pred)

        if not y_col:
            continue

        if score_col and _is_binary_target(pred[y_col]):
            curve_df = pred.rename(columns={y_col: "y_true", score_col: "score"})
            written.append(
                write_roc_curve_svg(
                    curve_df,
                    exp_dir / "roc_curves" / f"{task_name}_roc_curve.png",
                    title=f"{_clean_label(task_name)}: ROC curve",
                    )
            )
            written.append(
                write_pr_curve_svg(
                    curve_df,
                    exp_dir / "pr_curves" / f"{task_name}_precision_recall_curve.png",
                    title=f"{_clean_label(task_name)}: precision-recall curve",
                    )
            )
            for _, row in _threshold_confusion_rows(curve_df).iterrows():
                written.append(
                    write_confusion_matrix_svg(
                        tp=int(row["tp"]),
                        fp=int(row["fp"]),
                        tn=int(row["tn"]),
                        fn=int(row["fn"]),
                        output_svg=exp_dir / "confusion_matrices" / f"{task_name}_{row['threshold_strategy']}_confusion_matrix.png",
                        title=f"{_clean_label(task_name)}: confusion matrix ({row['threshold_strategy']})",
                    )
                )

        elif pred_col and _is_binary_target(pred[y_col]):
            counts = _counts_from_labels(pred[y_col], pred[pred_col])
            written.append(
                write_confusion_matrix_svg(
                    tp=counts["tp"],
                    fp=counts["fp"],
                    tn=counts["tn"],
                    fn=counts["fn"],
                    output_svg=exp_dir / "confusion_matrices" / f"{task_name}_confusion_matrix.png",
                    title=f"{_clean_label(task_name)}: confusion matrix",
                )
            )

        elif pred_col:
            written.append(
                write_multiclass_confusion_matrix_png(
                    pred[y_col],
                    pred[pred_col],
                    exp_dir / "confusion_matrices" / f"{task_name}_multiclass_confusion_matrix.png",
                    title=f"{_clean_label(task_name)}: multiclass confusion matrix",
                    )
            )


def _binary_curve(predictions: pd.DataFrame, *, curve_type: str) -> pd.DataFrame:
    frame = _clean_numeric_frame(predictions, [], ["y_true", "score"])
    if frame.empty:
        return pd.DataFrame(columns=["fpr", "tpr"] if curve_type == "roc" else ["recall", "precision"])

    y = frame["y_true"].astype(int)
    s = frame["score"].astype(float)
    order = s.sort_values(ascending=False).index
    y_sorted = y.loc[order].to_numpy()

    positives = max(int(y.sum()), 1)
    negatives = max(int((y == 0).sum()), 1)
    tp = 0
    fp = 0

    roc_rows = [{"fpr": 0.0, "tpr": 0.0}]
    pr_rows = [{"recall": 0.0, "precision": 1.0}]

    for label in y_sorted:
        if int(label) == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / positives
        precision = tp / max(tp + fp, 1)
        roc_rows.append({"fpr": fp / negatives, "tpr": recall})
        pr_rows.append({"recall": recall, "precision": precision})

    if curve_type == "roc":
        roc_rows.append({"fpr": 1.0, "tpr": 1.0})
        return pd.DataFrame(roc_rows)
    return pd.DataFrame(pr_rows)


def _threshold_confusion_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = _clean_numeric_frame(predictions, [], ["y_true", "score"])
    if frame.empty:
        return pd.DataFrame(columns=["threshold_strategy", "threshold", "tp", "fp", "tn", "fn"])

    y = frame["y_true"].astype(int)
    s = frame["score"].astype(float)
    thresholds = {
        "fixed_0_50": 0.5,
        "top_1pct": float(s.quantile(0.99)),
        "top_5pct": float(s.quantile(0.95)),
        "top_10pct": float(s.quantile(0.90)),
    }

    rows = []
    for name, threshold in thresholds.items():
        pred = (s >= threshold).astype(int)
        rows.append({"threshold_strategy": name, "threshold": threshold, **_counts_from_labels(y, pred)})
    return pd.DataFrame(rows)


def _counts_from_labels(y_true: pd.Series, y_pred: pd.Series) -> dict[str, int]:
    y = pd.to_numeric(y_true, errors="coerce").fillna(0).astype(int)
    p = pd.to_numeric(y_pred, errors="coerce").fillna(0).astype(int)
    return {
        "tp": int(((y == 1) & (p == 1)).sum()),
        "fp": int(((y == 0) & (p == 1)).sum()),
        "tn": int(((y == 0) & (p == 0)).sum()),
        "fn": int(((y == 1) & (p == 0)).sum()),
    }


def _one_row_metrics_to_long(df: pd.DataFrame, metric_cols: Sequence[str]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["metric", "value"])
    row = df.iloc[0]
    rows = []
    for col in metric_cols:
        value = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
        if pd.notna(value):
            rows.append({"metric": col, "value": float(value)})
    return pd.DataFrame(rows)


def _find_truth_column(df: pd.DataFrame) -> str | None:
    return _first_existing_column(df, ["y_true", "target", "label", "is_fraud", "actual", "true_label"])


def _find_score_column(df: pd.DataFrame) -> str | None:
    return _first_existing_column(
        df,
        ["score", "y_score", "probability", "predicted_probability", "fraud_probability", "risk_score", "calibrated_score", "model_score", "raw_score"],
    )


def _find_predicted_label_column(df: pd.DataFrame) -> str | None:
    return _first_existing_column(df, ["y_pred", "prediction", "predicted_label", "predicted_class"])


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _has_columns(df: pd.DataFrame | None, cols: Iterable[str]) -> bool:
    return df is not None and not df.empty and all(col in df.columns for col in cols)


def _first_existing_column(df: pd.DataFrame | None, candidates: Sequence[str]) -> str | None:
    if df is None:
        return None
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _clean_numeric_frame(df: pd.DataFrame | None, label_cols: Sequence[str], numeric_cols: Sequence[str]) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame(columns=[*label_cols, *numeric_cols])
    cols = [col for col in [*label_cols, *numeric_cols] if col in df.columns]
    if not cols:
        return pd.DataFrame(columns=[*label_cols, *numeric_cols])
    data = df[cols].copy()
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    existing_numeric = [col for col in numeric_cols if col in data.columns]
    if existing_numeric:
        data = data.dropna(subset=existing_numeric, how="any")
    return data


def _is_binary_target(series: pd.Series) -> bool:
    values = set(pd.to_numeric(series, errors="coerce").dropna().astype(int).unique().tolist())
    return bool(values) and values.issubset({0, 1})


def _png_path(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".png":
        path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save(fig, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="png", dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(output_path.with_suffix(".svg"), format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def _no_data(ax, title: str = "") -> None:
    ax.set_title(title or "No data", pad=12, fontweight="bold")
    ax.text(0.5, 0.5, "No plottable data", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _format_number(value: float) -> str:
    if pd.isna(value):
        return ""
    value = float(value)
    abs_v = abs(value)
    if abs_v >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs_v >= 1_000:
        return f"{value / 1_000:.2f}K"
    if abs_v == 0:
        return "0"
    if abs_v < 0.001:
        return f"{value:.2e}"
    if abs_v < 1:
        return f"{value:.3f}"
    return f"{value:.3g}"


def _truncate(text: str, max_len: int) -> str:
    text = str(text)
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def _clean_label(text: str) -> str:
    return str(text).replace("_", " ").strip().title()
