"""Fraud-label and leakage validation."""

from __future__ import annotations

import pandas as pd

from japan_claims_anti_fraud.fraud.mutation_audit import (
    validate_counterfactual_delta_audit,
    validate_mutation_audit,
)

LEAKAGE_TOKENS = ("fraud", "upcoded", "duplicate", "phantom", "mutation", "injected")
FRAUD_FAMILY_BY_MECHANISM = {
    "duplicate_near_claim": "duplicate_billing",
}


def validate_fraud(
    labels: pd.DataFrame,
    audit: pd.DataFrame,
    claims: pd.DataFrame,
    *,
    plan: pd.DataFrame | None = None,
    target_rate: float | None = None,
    tolerance: float = 0.02,
    counterfactual_audit: pd.DataFrame | None = None,
    mechanism_reconciliation: pd.DataFrame | None = None,
    prevalence_reconciliation: dict[str, object] | None = None,
    clean_tables: dict[str, pd.DataFrame] | None = None,
    injected_tables: dict[str, pd.DataFrame] | None = None,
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
        row_status = status or ("PASS" if passed else "FAIL")
        row: dict[str, object] = {
            "family": "fraud",
            "check": check,
            "status": row_status,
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

    if plan is not None and not plan.empty:
        requested = pd.to_numeric(
            plan.get("requested_count", 0), errors="coerce"
        ).fillna(0)
        planned = pd.to_numeric(plan.get("planned_count", 0), errors="coerce").fillna(0)
        missing_requested = plan[(requested > 0) & (planned == 0)]
        requested_type_count = int((requested > 0).sum())
        missing_requested_count = int(len(missing_requested))
        add(
            "requested fraud types have explicit generation or skip reason",
            missing_requested.empty,
            missing_requested_count,
            details=";".join(
                f"{r.fraud_type}:{r.skip_reason}"
                for r in missing_requested.itertuples(index=False)
            ),
            severity="medium",
            status="WARN" if not missing_requested.empty else "PASS",
            numerator=missing_requested_count,
            denominator=requested_type_count,
            metric_value=missing_requested_count / max(requested_type_count, 1),
            threshold="WARN if any requested fraud type has planned_count=0",
        )
        if "actual_label_count" in plan.columns and "fraud_type" in plan.columns:
            mismatches = []
            for row in plan.itertuples(index=False):
                actual = int(getattr(row, "actual_label_count", 0) or 0)
                observed = int(len(_labels_for_plan_type(labels, str(row.fraud_type))))
                if actual != observed:
                    mismatches.append(
                        f"{row.fraud_type}:plan={actual},labels={observed}"
                    )
            add(
                "fraud injection plan actual labels reconcile",
                not mismatches,
                len(mismatches),
                details=";".join(mismatches),
            )
        if (
            "actual_mutation_count" in plan.columns
            and not audit.empty
            and "fraud_type" in audit.columns
        ):
            mismatches = []
            for row in plan.itertuples(index=False):
                actual = int(getattr(row, "actual_mutation_count", 0) or 0)
                subset = _labels_for_plan_type(labels, str(row.fraud_type))
                observed = (
                    int(
                        audit["mutation_id"]
                        .astype(str)
                        .isin(
                            subset.get("mutation_id", pd.Series(dtype=str)).astype(str)
                        )
                        .sum()
                    )
                    if "mutation_id" in audit.columns and not subset.empty
                    else 0
                )
                if actual != observed:
                    mismatches.append(
                        f"{row.fraud_type}:plan={actual},audit={observed}"
                    )
            add(
                "fraud injection plan actual mutations reconcile",
                not mismatches,
                len(mismatches),
                details=";".join(mismatches),
            )
        if "successful_mutation_event_count" in plan.columns:
            mismatches = []
            for row in plan.itertuples(index=False):
                subset = _labels_for_plan_type(labels, str(row.fraud_type))
                event_column = (
                    "mutation_event_id"
                    if "mutation_event_id" in subset.columns
                    else "mutation_id"
                )
                observed = (
                    int(subset[event_column].dropna().astype(str).nunique())
                    if not subset.empty
                    else 0
                )
                expected = int(getattr(row, "successful_mutation_event_count", 0) or 0)
                if expected != observed:
                    mismatches.append(
                        f"{row.fraud_type}:plan={expected},events={observed}"
                    )
            add(
                "fraud injection plan successful mutation events reconcile",
                not mismatches,
                len(mismatches),
                details=";".join(mismatches),
            )
        if "reconciliation_status" in plan.columns:
            failed_plan_rows = plan[
                plan["reconciliation_status"].astype(str).eq("FAIL")
            ]
            add(
                "fraud injection plan accounting status passes",
                failed_plan_rows.empty,
                int(len(failed_plan_rows)),
                details=";".join(
                    failed_plan_rows.get("fraud_type", pd.Series(dtype=str)).astype(str)
                ),
            )

    if labels.empty:
        no_requested = (
            plan is not None
            and not plan.empty
            and (
                pd.to_numeric(plan.get("requested_count", 0), errors="coerce")
                .fillna(0)
                .sum()
                == 0
            )
        )
        add(
            "fraud labels exist",
            bool(no_requested),
            0,
            severity="medium" if no_requested else "high",
            status="PASS" if no_requested else "FAIL",
        )
        return pd.DataFrame(rows)
    missing_claim = int(
        (~labels["claim_id"].astype(str).isin(claims["claim_id"].astype(str))).sum()
    )
    add("every label has valid claim", missing_claim == 0, missing_claim)
    is_v2 = (
        "schema_version" in labels.columns
        and labels["schema_version"].astype(str).str.startswith("2").any()
    )
    if is_v2:
        required = {
            "fraud_mechanism",
            "fraud_family",
            "fraud_subtype",
            "mutation_id",
            "mutation_event_id",
            "source_claim_id",
            "inserted_claim_flag",
            "affected_entity_type",
            "affected_entity_id",
            "requested_unit_definition",
            "clean_total_points",
            "injected_total_points",
            "independently_recomputed_delta_points",
            "independently_recomputed_delta_yen",
        }
        missing = required - set(labels.columns)
        add(
            "V2 fraud taxonomy and accounting fields exist",
            not missing,
            len(missing),
            details=";".join(sorted(missing)),
        )
        if not missing:
            aliases_match = (
                labels["fraud_type"]
                .astype(str)
                .eq(labels["fraud_mechanism"].astype(str))
            )
            add(
                "legacy fraud_type alias equals fraud_mechanism",
                bool(aliases_match.all()),
                int((~aliases_match).sum()),
            )
            expected_family = (
                labels["fraud_mechanism"]
                .astype(str)
                .map(lambda value: FRAUD_FAMILY_BY_MECHANISM.get(value, value))
            )
            family_match = labels["fraud_family"].astype(str).eq(expected_family)
            add(
                "fraud family maps from configured mechanism",
                bool(family_match.all()),
                int((~family_match).sum()),
            )
            near = labels["fraud_subtype"].astype(str).eq("near_duplicate_claim")
            near_match = ~near | labels["fraud_mechanism"].astype(str).eq(
                "duplicate_near_claim"
            )
            add(
                "near duplicates retain distinct configured mechanism",
                bool(near_match.all()),
                int((~near_match).sum()),
            )
            inserted = (
                pd.to_numeric(labels["inserted_claim_flag"], errors="coerce")
                .fillna(0)
                .astype(int)
                .eq(1)
            )
            source_present = ~inserted | labels["source_claim_id"].fillna("").astype(
                str
            ).str.strip().ne("")
            add(
                "inserted labels identify source claim",
                bool(source_present.all()),
                int((~source_present).sum()),
            )
            if "fraud_difficulty_scenario" in labels.columns:
                valid_scenarios = {"legacy", "corrected_primary", "harder_challenge"}
                scenario_valid = (
                    labels["fraud_difficulty_scenario"]
                    .astype(str)
                    .isin(valid_scenarios)
                )
                add(
                    "fraud difficulty scenario identifier is valid",
                    bool(scenario_valid.all()),
                    int((~scenario_valid).sum()),
                )
                if "clinical_compatibility_enforced" in labels.columns:
                    corrected = (
                        labels["fraud_difficulty_scenario"].astype(str).ne("legacy")
                    )
                    enforced = (
                        pd.to_numeric(
                            labels["clinical_compatibility_enforced"], errors="coerce"
                        )
                        .fillna(0)
                        .astype(int)
                        .eq(1)
                    )
                    add(
                        "corrected fraud scenarios enforce clinical compatibility",
                        bool((~corrected | enforced).all()),
                        int((corrected & ~enforced).sum()),
                    )
    if "mutation_id" in labels.columns and "mutation_id" in audit.columns:
        missing_mut = int(
            (
                ~labels["mutation_id"]
                .astype(str)
                .isin(audit["mutation_id"].astype(str))
            ).sum()
        )
        add("every fraud label has mutation", missing_mut == 0, missing_mut)
        merged = labels.merge(
            audit[["mutation_id", "delta_points"]], on="mutation_id", how="left"
        )
        bad_delta = pd.to_numeric(merged["fraud_amount_points"], errors="coerce").round(
            2
        ) != pd.to_numeric(merged["delta_points"], errors="coerce").round(2)
        add(
            "fraud amount equals mutation delta",
            not bad_delta.any(),
            int(bad_delta.sum()),
        )
        if is_v2 and "independently_recomputed_delta_points" in audit.columns:
            independent = labels[
                [
                    "mutation_id",
                    "fraud_amount_points",
                    "independently_recomputed_delta_points",
                ]
            ].merge(
                audit[["mutation_id", "independently_recomputed_delta_points"]],
                on="mutation_id",
                how="left",
                suffixes=("_label", "_audit"),
            )
            label_match = pd.to_numeric(
                independent["fraud_amount_points"], errors="coerce"
            ).round(2) == pd.to_numeric(
                independent["independently_recomputed_delta_points_label"],
                errors="coerce",
            ).round(2)
            audit_match = pd.to_numeric(
                independent["independently_recomputed_delta_points_label"],
                errors="coerce",
            ).round(2) == pd.to_numeric(
                independent["independently_recomputed_delta_points_audit"],
                errors="coerce",
            ).round(2)
            add(
                "fraud amounts equal independently recomputed relational deltas",
                bool((label_match & audit_match).all()),
                int((~(label_match & audit_match)).sum()),
            )
    else:
        add("every fraud label has mutation", False, len(labels))
    if is_v2:
        try:
            validate_mutation_audit(audit)
            add(
                "V2 mutation audit independently reconciles clean and injected totals",
                True,
            )
        except ValueError as exc:
            add(
                "V2 mutation audit independently reconciles clean and injected totals",
                False,
                1,
                details=str(exc),
            )
    if counterfactual_audit is not None:
        try:
            validate_counterfactual_delta_audit(counterfactual_audit)
            add("independent clean/injected relational deltas reconcile", True)
        except ValueError as exc:
            add(
                "independent clean/injected relational deltas reconcile",
                False,
                1,
                details=str(exc),
            )
        if clean_tables is not None and injected_tables is not None:
            clean_totals = _relational_claim_totals(clean_tables)
            injected_totals = _relational_claim_totals(injected_tables)
            counter = counterfactual_audit.copy()
            expected_clean = (
                counter["claim_id"].astype(str).map(clean_totals).fillna(0.0)
            )
            expected_injected = (
                counter["claim_id"].astype(str).map(injected_totals).fillna(0.0)
            )
            expected_delta = expected_injected - expected_clean
            mismatch = (
                pd.to_numeric(counter["clean_total_points"], errors="coerce")
                .round(2)
                .ne(expected_clean.round(2))
                | pd.to_numeric(counter["injected_total_points"], errors="coerce")
                .round(2)
                .ne(expected_injected.round(2))
                | pd.to_numeric(
                    counter["independently_recomputed_delta_points"], errors="coerce"
                )
                .round(2)
                .ne(expected_delta.round(2))
            )
            add(
                "counterfactual artifact matches supplied clean and injected relational tables",
                not mismatch.any(),
                int(mismatch.sum()),
            )
    if mechanism_reconciliation is not None and not mechanism_reconciliation.empty:
        failed = (
            mechanism_reconciliation["reconciliation_status"].astype(str).eq("FAIL")
        )
        add(
            "mechanism accounting reconciliation passes",
            not failed.any(),
            int(failed.sum()),
        )
        composition_fields = {
            "composition_allocation_basis",
            "fraud_type_weight",
            "fraud_type_weight_share",
        }
        if composition_fields.issubset(mechanism_reconciliation.columns):
            weights = pd.to_numeric(
                mechanism_reconciliation["fraud_type_weight"], errors="coerce"
            )
            shares = pd.to_numeric(
                mechanism_reconciliation["fraud_type_weight_share"], errors="coerce"
            )
            composition_ok = (
                weights.notna().all()
                and shares.notna().all()
                and weights.ge(0).all()
                and shares.ge(0).all()
                and (
                    float(weights.sum()) == 0 or abs(float(shares.sum()) - 1.0) <= 1e-8
                )
            )
            add(
                "fraud composition weights and shares reconcile",
                bool(composition_ok),
                0 if composition_ok else 1,
            )
        else:
            add(
                "fraud composition weights and shares reconcile",
                False,
                len(composition_fields - set(mechanism_reconciliation.columns)),
            )
        if "difficulty_bound_status" in mechanism_reconciliation.columns:
            difficulty_failed = (
                mechanism_reconciliation["difficulty_bound_status"]
                .astype(str)
                .str.startswith("FAIL")
            )
            add(
                "mechanism fraud difficulty bounds reconcile",
                not difficulty_failed.any(),
                int(difficulty_failed.sum()),
            )
    if prevalence_reconciliation is not None:
        final_count = int(
            prevalence_reconciliation.get("final_claim_count", len(claims))
        )
        expected_labeled = int(
            prevalence_reconciliation.get("final_unique_labeled_claim_count", 0)
        )
        observed_labeled = int(labels["claim_id"].nunique())
        add(
            "prevalence numerator and denominator reconcile",
            final_count == len(claims) and expected_labeled == observed_labeled,
            int(final_count != len(claims)) + int(expected_labeled != observed_labeled),
        )
    if target_rate is not None and len(claims):
        requested = (
            int(
                pd.to_numeric(plan.get("requested_count", 0), errors="coerce")
                .fillna(0)
                .sum()
            )
            if plan is not None
            else 0
        )
        inserted = (
            int(
                labels.loc[
                    pd.to_numeric(labels["inserted_claim_flag"], errors="coerce")
                    .fillna(0)
                    .astype(int)
                    .eq(1),
                    "claim_id",
                ].nunique()
            )
            if "inserted_claim_flag" in labels.columns
            else 0
        )
        clean_denominator = max(len(claims) - inserted, 1)
        actual = requested / clean_denominator
        add(
            "requested mutation-event rate within tolerance",
            abs(actual - target_rate) <= tolerance,
            0,
            f"requested={requested};denominator={clean_denominator};actual={actual:.4f}",
        )
    text_cols = [
        c
        for c in claims.columns
        if claims[c].dtype == object or str(claims[c].dtype).startswith("string")
    ]
    leakage = 0
    for col in text_cols:
        leakage += int(
            claims[col]
            .astype(str)
            .str.contains("|".join(LEAKAGE_TOKENS), case=False, regex=True, na=False)
            .sum()
        )
    add("no textual leakage in claim tables", leakage == 0, leakage)
    return pd.DataFrame(rows)


def _labels_for_plan_type(labels: pd.DataFrame, fraud_type: str) -> pd.DataFrame:
    if labels.empty or "fraud_type" not in labels.columns:
        return labels.head(0).copy()
    if "fraud_mechanism" in labels.columns:
        return labels[labels["fraud_mechanism"].astype(str) == fraud_type].copy()
    if fraud_type == "duplicate_near_claim" and "fraud_subtype" in labels.columns:
        return labels[
            labels["fraud_subtype"].astype(str) == "near_duplicate_claim"
        ].copy()
    subset = labels[labels["fraud_type"].astype(str) == fraud_type].copy()
    if fraud_type == "duplicate_billing" and "fraud_subtype" in subset.columns:
        subset = subset[
            subset["fraud_subtype"].astype(str) != "near_duplicate_claim"
        ].copy()
    return subset


def _relational_claim_totals(tables: dict[str, pd.DataFrame]) -> pd.Series:
    """Validation-side recomputation independent of injection-time amounts."""

    claims = tables.get("claims", pd.DataFrame())
    if claims.empty or "claim_id" not in claims.columns:
        return pd.Series(dtype=float)
    ids = claims["claim_id"].astype(str)
    base = pd.to_numeric(
        claims.get("base_points", pd.Series(0.0, index=claims.index)),
        errors="coerce",
    ).fillna(0.0)
    totals = (
        pd.Series(base.to_numpy(dtype=float), index=ids.to_numpy())
        .groupby(level=0)
        .sum()
    )
    for table_name, points_column in [
        ("claim_procedures", "total_points"),
        ("claim_drugs", "total_points"),
        ("claim_dpc", "total_dpc_points"),
    ]:
        table = tables.get(table_name, pd.DataFrame())
        if (
            table.empty
            or "claim_id" not in table.columns
            or points_column not in table.columns
        ):
            continue
        values = pd.to_numeric(table[points_column], errors="coerce").fillna(0.0)
        totals = totals.add(
            values.groupby(table["claim_id"].astype(str)).sum(), fill_value=0.0
        )
    return totals.round(2)
