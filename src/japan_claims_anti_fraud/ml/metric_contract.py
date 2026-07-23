"""Fail-closed metric-name and unit resolution for model evaluation.

Metric objectives are configuration, not hints.  Callers must resolve an
objective to an explicitly generated column and must never choose a different
metric when that column is absent.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import pandas as pd


METRIC_UNITS: dict[str, str] = {
    "pr_auc": "unitless",
    "roc_auc": "unitless",
    "precision_at_1pct": "proportion",
    "amount_recovered_at_1pct": "JPY",
    "fraud_amount_recovered_at_1pct": "JPY",
}


class MetricResolutionError(RuntimeError):
    """Raised when a requested metric cannot be resolved exactly."""


@dataclass(frozen=True)
class MetricResolution:
    """The exact generated column and unit for a requested metric."""

    requested_metric: str
    column: str
    unit: str
    evaluation_scope: str
    originating_config: str


@dataclass(frozen=True)
class SearchObjectiveResolution:
    """An exact search objective together with its generated metric identity."""

    requested_objective: str
    search_objective: str
    metric_name: str
    metric_unit: str
    evaluation_scope: str
    originating_config: str


_SEARCH_OBJECTIVES: dict[str, tuple[str, str]] = {
    "pr_auc": ("maximize_pr_auc", "pr_auc"),
    "maximize_pr_auc": ("maximize_pr_auc", "pr_auc"),
    "roc_auc": ("maximize_roc_auc", "roc_auc"),
    "maximize_roc_auc": ("maximize_roc_auc", "roc_auc"),
    "precision_at_1pct": (
        "maximize_precision_at_1pct",
        "precision_at_1pct",
    ),
    "maximize_precision_at_1pct": (
        "maximize_precision_at_1pct",
        "precision_at_1pct",
    ),
    "amount_recovered_at_1pct": (
        "maximize_amount_recovered_at_1pct",
        "amount_recovered_at_1pct",
    ),
    "fraud_amount_recovered_at_1pct": (
        "maximize_amount_recovered_at_1pct",
        "fraud_amount_recovered_at_1pct",
    ),
    "maximize_amount_recovered_at_1pct": (
        "maximize_amount_recovered_at_1pct",
        "amount_recovered_at_1pct",
    ),
}


def resolve_metric_column(
    requested_metric: str,
    available_metrics: Iterable[object],
    *,
    evaluation_scope: str,
    originating_config: str,
    aliases: Mapping[str, str] | None = None,
) -> MetricResolution:
    """Resolve a requested metric to an existing, unit-registered column.

    ``aliases`` are permitted only when a caller has an explicit, documented
    schema translation.  No default or approximate match is attempted.
    """

    requested = str(requested_metric)
    available = tuple(dict.fromkeys(str(value) for value in available_metrics))
    column = str((aliases or {}).get(requested, requested))
    if column not in available:
        raise_metric_resolution_error(
            requested,
            available,
            evaluation_scope=evaluation_scope,
            originating_config=originating_config,
            reason=f"required generated metric column {column!r} is absent",
        )
    if column not in METRIC_UNITS:
        raise_metric_resolution_error(
            requested,
            available,
            evaluation_scope=evaluation_scope,
            originating_config=originating_config,
            reason=f"generated metric column {column!r} has no registered unit",
        )
    return MetricResolution(
        requested_metric=requested,
        column=column,
        unit=METRIC_UNITS[column],
        evaluation_scope=str(evaluation_scope),
        originating_config=str(originating_config),
    )


def resolve_search_objective(
    requested_objective: str,
    *,
    evaluation_scope: str,
    originating_config: str,
) -> SearchObjectiveResolution:
    """Resolve a configured search objective without name guessing."""

    requested = str(requested_objective)
    if requested not in _SEARCH_OBJECTIVES:
        raise_metric_resolution_error(
            requested,
            _SEARCH_OBJECTIVES,
            evaluation_scope=evaluation_scope,
            originating_config=originating_config,
            reason="unsupported or misspelled search objective",
        )
    search_objective, metric_name = _SEARCH_OBJECTIVES[requested]
    return SearchObjectiveResolution(
        requested_objective=requested,
        search_objective=search_objective,
        metric_name=metric_name,
        metric_unit=METRIC_UNITS[metric_name],
        evaluation_scope=str(evaluation_scope),
        originating_config=str(originating_config),
    )


def metric_unit(metric_name: str) -> str:
    """Return the registered unit for an exact metric name."""

    metric = str(metric_name)
    if metric not in METRIC_UNITS:
        raise_metric_resolution_error(
            metric,
            METRIC_UNITS,
            evaluation_scope="metric_unit_lookup",
            originating_config="metric_contract.METRIC_UNITS",
            reason="metric has no registered unit",
        )
    return METRIC_UNITS[metric]


def validate_selection_metric_frame(
    frame: pd.DataFrame,
    requested_metric: str,
    *,
    value_column: str,
    evaluation_scope: str,
    originating_config: str,
    requested_objective: str | None = None,
) -> MetricResolution:
    """Validate exact metric identity, unit, and row-wise generated values."""

    requested = str(requested_metric)
    resolution = resolve_metric_column(
        requested,
        frame.columns,
        evaluation_scope=evaluation_scope,
        originating_config=originating_config,
    )
    required = {"selection_metric", "selection_metric_unit", value_column}
    if requested_objective is not None:
        required.add("requested_objective")
    missing = sorted(required - set(frame.columns))
    if frame.empty or missing:
        raise_metric_resolution_error(
            requested,
            frame.columns,
            evaluation_scope=evaluation_scope,
            originating_config=originating_config,
            reason=(
                "metric evidence is empty"
                if frame.empty
                else f"metric evidence lacks required columns {missing!r}"
            ),
        )
    declared_metrics = set(
        frame["selection_metric"].dropna().astype(str)
    )
    declared_units = set(
        frame["selection_metric_unit"].dropna().astype(str)
    )
    if declared_metrics != {requested}:
        raise_metric_resolution_error(
            requested,
            frame.columns,
            evaluation_scope=evaluation_scope,
            originating_config=originating_config,
            reason=f"declared selection metrics are {sorted(declared_metrics)!r}",
        )
    if declared_units != {resolution.unit}:
        raise_metric_resolution_error(
            requested,
            frame.columns,
            evaluation_scope=evaluation_scope,
            originating_config=originating_config,
            reason=f"declared selection units are {sorted(declared_units)!r}",
        )
    generated = pd.to_numeric(frame[resolution.column], errors="coerce")
    reference = pd.to_numeric(frame[value_column], errors="coerce")
    if not generated.equals(reference):
        raise_metric_resolution_error(
            requested,
            frame.columns,
            evaluation_scope=evaluation_scope,
            originating_config=originating_config,
            reason=(
                f"generated {resolution.column!r} values do not exactly match "
                f"{value_column!r}"
            ),
        )
    if requested_objective is not None:
        declared_objectives = set(
            frame["requested_objective"].dropna().astype(str)
        )
        if declared_objectives != {str(requested_objective)}:
            raise_metric_resolution_error(
                requested,
                frame.columns,
                evaluation_scope=evaluation_scope,
                originating_config=originating_config,
                reason=(
                    "declared requested objectives are "
                    f"{sorted(declared_objectives)!r}"
                ),
            )
    return resolution


def raise_metric_resolution_error(
    requested_metric: str,
    available_metrics: Iterable[object],
    *,
    evaluation_scope: str,
    originating_config: str,
    reason: str,
) -> None:
    """Raise the canonical diagnostic required by the metric contract."""

    available = sorted({str(value) for value in available_metrics})
    raise MetricResolutionError(
        "Metric resolution failed: "
        f"requested_metric={str(requested_metric)!r}; "
        f"available_metrics={available!r}; "
        f"evaluation_scope={str(evaluation_scope)!r}; "
        f"originating_config={str(originating_config)!r}; "
        f"reason={str(reason)!r}."
    )
