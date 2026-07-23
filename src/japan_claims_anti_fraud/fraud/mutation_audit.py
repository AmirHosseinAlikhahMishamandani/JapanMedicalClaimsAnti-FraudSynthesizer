"""Mutation-audit helpers for fraud label provenance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_AUDIT_COLUMNS = {
    "mutation_id",
    "fraud_type",
    "table_name",
    "primary_key",
    "claim_id",
    "patient_id",
    "provider_id",
    "before_value",
    "after_value",
    "delta_points",
    "delta_yen",
    "mutation_reason",
    "rule_version",
    "seed",
}

V2_REQUIRED_AUDIT_COLUMNS = {
    "schema_version",
    "fraud_mechanism",
    "fraud_family",
    "fraud_subtype",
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
    "counterfactual_reconciliation_status",
}


def load_mutation_audit(path: str | Path) -> pd.DataFrame:
    audit = pd.read_csv(path, dtype={"mutation_id": "string", "claim_id": "string"})
    validate_mutation_audit(audit)
    return audit


def validate_mutation_audit(audit: pd.DataFrame) -> None:
    missing = REQUIRED_AUDIT_COLUMNS - set(audit.columns)
    if missing:
        raise ValueError(f"fraud mutation audit missing columns: {sorted(missing)}")
    if audit["mutation_id"].duplicated().any():
        raise ValueError("mutation_id must be unique.")
    delta = pd.to_numeric(audit["delta_points"], errors="coerce")
    if delta.isna().any() or (delta < 0).any():
        raise ValueError("delta_points must be non-negative.")
    is_v2 = "schema_version" in audit.columns and audit["schema_version"].astype(str).str.startswith("2").any()
    if is_v2:
        missing_v2 = V2_REQUIRED_AUDIT_COLUMNS - set(audit.columns)
        if missing_v2:
            raise ValueError(f"V2 fraud mutation audit missing columns: {sorted(missing_v2)}")
        if "fraud_type" in audit.columns and not audit["fraud_type"].astype(str).equals(audit["fraud_mechanism"].astype(str)):
            raise ValueError("fraud_type legacy alias must equal fraud_mechanism.")
        clean = pd.to_numeric(audit["clean_total_points"], errors="coerce")
        injected = pd.to_numeric(audit["injected_total_points"], errors="coerce")
        independent = pd.to_numeric(audit["independently_recomputed_delta_points"], errors="coerce")
        if clean.isna().any() or injected.isna().any() or independent.isna().any():
            raise ValueError("V2 counterfactual totals and deltas must be numeric.")
        if ((injected - clean).round(2) != independent.round(2)).any():
            raise ValueError("independently_recomputed_delta_points must equal injected minus clean relational totals.")
        if (delta.round(2) != independent.round(2)).any():
            raise ValueError("delta_points must equal the independently recomputed V2 delta.")
        if audit["counterfactual_reconciliation_status"].astype(str).str.startswith("FAIL").any():
            raise ValueError("V2 mutation audit contains failed counterfactual reconciliation rows.")
        inserted = pd.to_numeric(audit["inserted_claim_flag"], errors="coerce").fillna(0).astype(int).eq(1)
        if audit.loc[inserted, "source_claim_id"].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError("Inserted claims must identify source_claim_id.")
        if "fraud_difficulty_scenario" in audit.columns:
            valid_scenarios = {"legacy", "corrected_primary", "harder_challenge"}
            if not audit["fraud_difficulty_scenario"].astype(str).isin(valid_scenarios).all():
                raise ValueError("fraud mutation audit contains an unknown difficulty scenario.")
            if "clinical_compatibility_enforced" in audit.columns:
                enforced = pd.to_numeric(
                    audit["clinical_compatibility_enforced"], errors="coerce"
                ).fillna(0).astype(int)
                corrected = audit["fraud_difficulty_scenario"].astype(str).ne("legacy")
                if enforced[corrected].ne(1).any():
                    raise ValueError("Corrected fraud difficulty scenarios must enforce clinical compatibility.")


def validate_label_audit_links(labels: pd.DataFrame, audit: pd.DataFrame) -> None:
    if "mutation_id" not in labels.columns:
        raise ValueError("fraud labels must include mutation_id.")
    missing = set(labels["mutation_id"].astype(str)) - set(audit["mutation_id"].astype(str))
    if missing:
        raise ValueError(f"fraud labels reference missing mutation audit IDs: {sorted(missing)[:5]}")
    if {"fraud_mechanism", "fraud_family", "fraud_subtype"}.issubset(labels.columns) and {
        "fraud_mechanism", "fraud_family", "fraud_subtype"
    }.issubset(audit.columns):
        joined = labels[["mutation_id", "fraud_mechanism", "fraud_family", "fraud_subtype"]].merge(
            audit[["mutation_id", "fraud_mechanism", "fraud_family", "fraud_subtype"]],
            on="mutation_id",
            how="left",
            suffixes=("_label", "_audit"),
        )
        for column in ["fraud_mechanism", "fraud_family", "fraud_subtype"]:
            if not joined[f"{column}_label"].astype(str).equals(joined[f"{column}_audit"].astype(str)):
                raise ValueError(f"fraud label/audit {column} values do not reconcile.")


def validate_counterfactual_delta_audit(counterfactual: pd.DataFrame) -> None:
    required = {
        "mutation_id",
        "fraud_mechanism",
        "fraud_family",
        "fraud_subtype",
        "claim_id",
        "clean_total_points",
        "injected_total_points",
        "independently_recomputed_delta_points",
        "independently_recomputed_delta_yen",
        "reconciliation_status",
    }
    missing = required - set(counterfactual.columns)
    if missing:
        raise ValueError(f"fraud counterfactual delta audit missing columns: {sorted(missing)}")
    if counterfactual["mutation_id"].duplicated().any():
        raise ValueError("counterfactual audit mutation_id must be unique.")
    clean = pd.to_numeric(counterfactual["clean_total_points"], errors="coerce")
    injected = pd.to_numeric(counterfactual["injected_total_points"], errors="coerce")
    delta = pd.to_numeric(counterfactual["independently_recomputed_delta_points"], errors="coerce")
    if clean.isna().any() or injected.isna().any() or delta.isna().any():
        raise ValueError("counterfactual totals and deltas must be numeric.")
    if ((injected - clean).round(2) != delta.round(2)).any():
        raise ValueError("counterfactual delta must equal injected minus clean relational totals.")
    if (delta <= 0).any():
        raise ValueError("counterfactual deltas must be positive.")
    if counterfactual["reconciliation_status"].astype(str).str.startswith("FAIL").any():
        raise ValueError("counterfactual reconciliation contains failed rows.")
    difficulty_fields = {
        "configured_amount_multiplier_upper_bound",
        "source_clean_total_points",
        "observed_claim_total_multiplier",
        "difficulty_bound_status",
    }
    if difficulty_fields.issubset(counterfactual.columns):
        if counterfactual["difficulty_bound_status"].astype(str).str.startswith("FAIL").any():
            raise ValueError("counterfactual difficulty-bound reconciliation contains failed rows.")
        bounded = pd.to_numeric(
            counterfactual["configured_amount_multiplier_upper_bound"], errors="coerce"
        ).notna()
        observed = pd.to_numeric(
            counterfactual["observed_claim_total_multiplier"], errors="coerce"
        )
        bounds = pd.to_numeric(
            counterfactual["configured_amount_multiplier_upper_bound"], errors="coerce"
        )
        source = pd.to_numeric(counterfactual["source_clean_total_points"], errors="coerce")
        if observed[bounded].isna().any() or source[bounded].le(0).any():
            raise ValueError("bounded counterfactual rows require a positive source total and observed multiplier.")
        if (observed[bounded] > bounds[bounded] + 1e-9).any():
            raise ValueError("observed claim-total multiplier exceeds configured fraud difficulty bound.")
