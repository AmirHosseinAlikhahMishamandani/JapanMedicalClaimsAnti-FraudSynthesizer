"""Structural relational validation for generated claims tables."""

from __future__ import annotations

import pandas as pd


def validate_structure(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(check: str, passed: bool, rows_failed: int = 0, severity: str = "critical") -> None:
        rows.append(
            {
                "family": "structural",
                "check": check,
                "status": "PASS" if passed else "FAIL",
                "severity": severity,
                "severity_category": severity,
                "rows_failed": int(rows_failed),
            }
        )

    pk = {
        "patients": "patient_id",
        "providers": "provider_id",
        "episodes": "episode_id",
        "claims": "claim_id",
        "claim_diagnoses": "claim_diagnosis_id",
        "claim_procedures": "claim_procedure_id",
        "claim_drugs": "claim_drug_id",
        "claim_dpc": "claim_dpc_id",
    }
    for table, col in pk.items():
        df = tables.get(table, pd.DataFrame())
        failed = len(df) if col not in df.columns else int(df[col].duplicated().sum() + df[col].isna().sum())
        add(f"{table}.{col} unique and non-null", failed == 0, failed)

    claims = tables.get("claims", pd.DataFrame())
    for child in ["claim_diagnoses", "claim_procedures", "claim_drugs", "claim_dpc"]:
        df = tables.get(child, pd.DataFrame())
        if df.empty:
            add(f"{child}.claim_id foreign key", True, 0)
            continue
        failed = int((~df["claim_id"].astype(str).isin(claims["claim_id"].astype(str))).sum())
        add(f"{child}.claim_id foreign key", failed == 0, failed)

    diagnoses = tables.get("claim_diagnoses", pd.DataFrame())
    if not diagnoses.empty and not claims.empty and "diagnosis_role" in diagnoses.columns:
        primary = diagnoses[diagnoses["diagnosis_role"].astype(str).str.upper() == "PRIMARY"]
        counts = primary.groupby("claim_id").size()
        failed = len(claims) - len(counts) + int((counts != 1).sum())
        add("one primary diagnosis per claim", failed == 0, failed)
    return pd.DataFrame(rows)
