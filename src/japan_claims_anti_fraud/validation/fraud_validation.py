"""Fraud-label and leakage validation."""

from __future__ import annotations

import pandas as pd

LEAKAGE_TOKENS = ("fraud", "upcoded", "duplicate", "phantom", "mutation", "injected")


def validate_fraud(
    labels: pd.DataFrame,
    audit: pd.DataFrame,
    claims: pd.DataFrame,
    *,
    plan: pd.DataFrame | None = None,
    target_rate: float | None = None,
    tolerance: float = 0.02,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(check: str, passed: bool, rows_failed: int = 0, details: str = "", severity: str = "high", status: str | None = None) -> None:
        row_status = status or ("PASS" if passed else "FAIL")
        rows.append(
            {
                "family": "fraud",
                "check": check,
                "status": row_status,
                "severity": severity,
                "severity_category": severity,
                "rows_failed": int(rows_failed),
                "details": details,
            }
        )

    if plan is not None and not plan.empty:
        requested = pd.to_numeric(plan.get("requested_count", 0), errors="coerce").fillna(0)
        planned = pd.to_numeric(plan.get("planned_count", 0), errors="coerce").fillna(0)
        missing_requested = plan[(requested > 0) & (planned == 0)]
        add(
            "requested fraud types have explicit generation or skip reason",
            missing_requested.empty,
            int(len(missing_requested)),
            details=";".join(
                f"{r.fraud_type}:{r.skip_reason}" for r in missing_requested.itertuples(index=False)
            ),
            severity="medium",
            status="WARN" if not missing_requested.empty else "PASS",
        )
        if "actual_label_count" in plan.columns and "fraud_type" in plan.columns:
            mismatches = []
            for row in plan.itertuples(index=False):
                actual = int(getattr(row, "actual_label_count", 0) or 0)
                observed = int(len(_labels_for_plan_type(labels, str(row.fraud_type))))
                if actual != observed:
                    mismatches.append(f"{row.fraud_type}:plan={actual},labels={observed}")
            add(
                "fraud injection plan actual labels reconcile",
                not mismatches,
                len(mismatches),
                details=";".join(mismatches),
            )
        if "actual_mutation_count" in plan.columns and not audit.empty and "fraud_type" in audit.columns:
            mismatches = []
            for row in plan.itertuples(index=False):
                actual = int(getattr(row, "actual_mutation_count", 0) or 0)
                subset = _labels_for_plan_type(labels, str(row.fraud_type))
                observed = int(audit["mutation_id"].astype(str).isin(subset.get("mutation_id", pd.Series(dtype=str)).astype(str)).sum()) if "mutation_id" in audit.columns and not subset.empty else 0
                if actual != observed:
                    mismatches.append(f"{row.fraud_type}:plan={actual},audit={observed}")
            add(
                "fraud injection plan actual mutations reconcile",
                not mismatches,
                len(mismatches),
                details=";".join(mismatches),
            )

    if labels.empty:
        no_requested = plan is not None and not plan.empty and (pd.to_numeric(plan.get("requested_count", 0), errors="coerce").fillna(0).sum() == 0)
        add("fraud labels exist", bool(no_requested), 0, severity="medium" if no_requested else "high", status="PASS" if no_requested else "FAIL")
        return pd.DataFrame(rows)
    missing_claim = int((~labels["claim_id"].astype(str).isin(claims["claim_id"].astype(str))).sum())
    add("every label has valid claim", missing_claim == 0, missing_claim)
    if "mutation_id" in labels.columns and "mutation_id" in audit.columns:
        missing_mut = int((~labels["mutation_id"].astype(str).isin(audit["mutation_id"].astype(str))).sum())
        add("every fraud label has mutation", missing_mut == 0, missing_mut)
        merged = labels.merge(audit[["mutation_id", "delta_points"]], on="mutation_id", how="left")
        bad_delta = (pd.to_numeric(merged["fraud_amount_points"], errors="coerce").round(2) != pd.to_numeric(merged["delta_points"], errors="coerce").round(2))
        add("fraud amount equals mutation delta", not bad_delta.any(), int(bad_delta.sum()))
    else:
        add("every fraud label has mutation", False, len(labels))
    if target_rate is not None and len(claims):
        actual = labels["claim_id"].nunique() / len(claims)
        add("fraud rate within tolerance", abs(actual - target_rate) <= tolerance, 0, f"actual={actual:.4f}")
    text_cols = [c for c in claims.columns if claims[c].dtype == object or str(claims[c].dtype).startswith("string")]
    leakage = 0
    for col in text_cols:
        leakage += int(claims[col].astype(str).str.contains("|".join(LEAKAGE_TOKENS), case=False, regex=True, na=False).sum())
    add("no textual leakage in claim tables", leakage == 0, leakage)
    return pd.DataFrame(rows)


def _labels_for_plan_type(labels: pd.DataFrame, fraud_type: str) -> pd.DataFrame:
    if labels.empty or "fraud_type" not in labels.columns:
        return labels.head(0).copy()
    if fraud_type == "duplicate_near_claim" and "fraud_subtype" in labels.columns:
        return labels[labels["fraud_subtype"].astype(str) == "near_duplicate_claim"].copy()
    subset = labels[labels["fraud_type"].astype(str) == fraud_type].copy()
    if fraud_type == "duplicate_billing" and "fraud_subtype" in subset.columns:
        subset = subset[subset["fraud_subtype"].astype(str) != "near_duplicate_claim"].copy()
    return subset
