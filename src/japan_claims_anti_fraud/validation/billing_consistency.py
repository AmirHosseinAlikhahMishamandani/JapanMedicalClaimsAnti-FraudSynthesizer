"""Billing reconciliation checks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_billing_consistency(
    claims: pd.DataFrame,
    procedures: pd.DataFrame,
    drugs: pd.DataFrame,
    dpc: pd.DataFrame,
    *,
    yen_per_point: int = 10,
    extreme_points_threshold: float = 250_000,
    hard_cap_points: float = 500_000,
    fraud_labels: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(
        check: str,
        passed: bool,
        rows_failed: int = 0,
        details: str = "",
        severity: str = "high",
        status: str | None = None,
        *,
        numerator: int | float | None = None,
        denominator: int | float | None = None,
        metric_value: float | None = None,
        threshold: int | float | str | None = None,
    ) -> None:
        row: dict[str, object] = {
            "family": "billing",
            "check": check,
            "status": status or ("PASS" if passed else "FAIL"),
            "severity": severity,
            "severity_category": severity,
            "rows_failed": int(rows_failed),
            "details": details,
        }
        for key, value in {
            "numerator": numerator,
            "denominator": denominator,
            "metric_value": metric_value,
            "threshold": threshold,
        }.items():
            if value is not None:
                row[key] = value
        rows.append(row)

    claim_ids = claims["claim_id"].astype(str)
    proc = _sum(procedures, "total_points")
    drug = _sum(drugs, "total_points")
    dpc_sum = _sum(dpc, "total_dpc_points")
    expected = (
        claim_ids.map(proc).fillna(0)
        + claim_ids.map(drug).fillna(0)
        + claim_ids.map(dpc_sum).fillna(0)
    )
    if "base_points" in claims.columns:
        expected = expected + pd.to_numeric(
            claims["base_points"], errors="coerce"
        ).fillna(0)
    actual_numeric = pd.to_numeric(claims["total_points"], errors="coerce")
    actual = actual_numeric.where(np.isfinite(actual_numeric), -1).fillna(-1)
    bad_total = expected.round(2) != actual.round(2)
    add(
        "claim total = base + procedure + drug + dpc",
        not bad_total.any(),
        int(bad_total.sum()),
    )

    yen_col = "total_yen" if "total_yen" in claims.columns else "total_cost_yen"
    expected_yen = (actual * yen_per_point).round().astype(int)
    actual_yen_numeric = pd.to_numeric(claims[yen_col], errors="coerce")
    actual_yen = (
        actual_yen_numeric.where(np.isfinite(actual_yen_numeric), -1)
        .fillna(-1)
        .round()
        .astype(int)
    )
    bad_yen = expected_yen != actual_yen
    add("total_yen = total_points * 10", not bad_yen.any(), int(bad_yen.sum()))

    for table_name, df, col in [
        ("claims", claims, "total_points"),
        ("procedures", procedures, "total_points"),
        ("drugs", drugs, "total_points"),
        ("dpc", dpc, "total_dpc_points"),
    ]:
        if df.empty or col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        bad = values.isna() | ~np.isfinite(values) | (values < 0)
        add(f"{table_name}.{col} non-negative", not bad.any(), int(bad.sum()))

    eligible_amount = pd.Series(
        np.isfinite(actual_numeric.astype(float)) & actual_numeric.ge(0),
        index=actual_numeric.index,
    )
    extreme = (actual_numeric > extreme_points_threshold) & eligible_amount
    extreme_count = int(extreme.sum())
    extreme_denominator = int(eligible_amount.sum())
    add(
        "extreme amount flagged",
        True,
        extreme_count,
        f"threshold={extreme_points_threshold}",
        severity="medium",
        status="WARN" if extreme.any() else "PASS",
        numerator=extreme_count,
        denominator=extreme_denominator,
        metric_value=extreme_count / max(extreme_denominator, 1),
        threshold=(
            f"row flag: total_points>{extreme_points_threshold:g}; "
            "WARN if flagged_count>0"
        ),
    )
    fraud_claims = set()
    if (
        fraud_labels is not None
        and not fraud_labels.empty
        and "claim_id" in fraud_labels.columns
    ):
        fraud_claims = set(fraud_labels["claim_id"].astype(str))
    over_cap = (actual > hard_cap_points) & ~claims["claim_id"].astype(str).isin(
        fraud_claims
    )
    add(
        "non-fraud claim amount below hard cap",
        not over_cap.any(),
        int(over_cap.sum()),
        f"hard_cap_points={hard_cap_points}",
        severity="high",
    )
    peer_outliers, peer_eligible = _peer_group_amount_outliers(claims, actual_numeric)
    peer_outlier_count = int(peer_outliers.sum())
    peer_denominator = int(peer_eligible.sum())
    add(
        "peer-group amount z-score outliers",
        True,
        peer_outlier_count,
        "z_score_threshold=6 by care_setting/claim_type",
        severity="medium",
        status="WARN" if peer_outliers.any() else "PASS",
        numerator=peer_outlier_count,
        denominator=peer_denominator,
        metric_value=peer_outlier_count / max(peer_denominator, 1),
        threshold="row flag: |z|>6; WARN if flagged_count>0",
    )
    add(
        "claim amount distribution by claim type available",
        True,
        0,
        json_distribution_summary(claims, actual),
        severity="low",
        status="PASS",
    )
    return pd.DataFrame(rows)


def _sum(df: pd.DataFrame, points_col: str) -> pd.Series:
    if df.empty or points_col not in df.columns:
        return pd.Series(dtype=float)
    values = df.copy()
    values[points_col] = pd.to_numeric(values[points_col], errors="coerce").fillna(0.0)
    return values.groupby(values["claim_id"].astype(str))[points_col].sum()


def _peer_group_amount_outliers(
    claims: pd.DataFrame, actual: pd.Series
) -> tuple[pd.Series, pd.Series]:
    outlier = pd.Series(False, index=claims.index)
    eligible = pd.Series(False, index=claims.index)
    group_cols = [
        column for column in ["care_setting", "claim_type"] if column in claims.columns
    ]
    if not group_cols:
        return outlier, eligible
    frame = claims[group_cols].copy()
    frame["_amount"] = actual.astype(float).to_numpy()
    grouper = group_cols[0] if len(group_cols) == 1 else group_cols
    for _, group in frame.groupby(grouper, dropna=False):
        group = group.loc[
            np.isfinite(group["_amount"].astype(float)) & group["_amount"].ge(0)
        ]
        if len(group) < 5:
            continue
        std = float(group["_amount"].std(ddof=0))
        if not np.isfinite(std) or std <= 0:
            continue
        eligible.loc[group.index] = True
        z = (group["_amount"] - float(group["_amount"].mean())) / std
        outlier.loc[group.index] = z.abs() > 6
    return outlier, eligible


def json_distribution_summary(claims: pd.DataFrame, actual: pd.Series) -> str:
    if "claim_type" not in claims.columns:
        return "{}"
    frame = pd.DataFrame(
        {"claim_type": claims["claim_type"].astype(str), "amount": actual.astype(float)}
    )
    summary = {}
    for claim_type, group in frame.groupby("claim_type", dropna=False):
        summary[str(claim_type)] = {
            "p50": round(float(group["amount"].quantile(0.50)), 2),
            "p95": round(float(group["amount"].quantile(0.95)), 2),
            "max": round(float(group["amount"].max()), 2),
        }
    return str(summary)
