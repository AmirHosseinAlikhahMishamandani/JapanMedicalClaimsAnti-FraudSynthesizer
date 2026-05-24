"""Compose V2 validation reports from modular validators."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from japan_claims_anti_fraud.validation.billing_consistency import validate_billing_consistency
from japan_claims_anti_fraud.validation.clinical_plausibility import validate_clinical_plausibility
from japan_claims_anti_fraud.validation.fraud_validation import validate_fraud
from japan_claims_anti_fraud.validation.graph_validation import validate_graph_edges
from japan_claims_anti_fraud.validation.privacy_validation import privacy_report
from japan_claims_anti_fraud.validation.structural_validation import validate_structure
from japan_claims_anti_fraud.validation.temporal_validation import validate_temporal_consistency


def build_validation_report(run_dir: str | Path, output_json: str | Path | None = None) -> dict[str, object]:
    run_dir = Path(run_dir)
    tables = {path.stem: pd.read_csv(path) for path in run_dir.glob("*.csv") if path.name not in {"validation_report.csv", "distribution_summary.csv"}}
    reports = [
        validate_structure(tables),
        validate_billing_consistency(
            tables["claims"],
            tables["claim_procedures"],
            tables["claim_drugs"],
            tables["claim_dpc"],
            fraud_labels=tables.get("fraud_labels"),
        ),
        validate_clinical_plausibility(
            tables["patients"], tables["claims"], tables["claim_diagnoses"],
            tables["claim_procedures"], tables["claim_drugs"], tables["claim_dpc"],
            strict_age=False,
            fraud_labels=tables.get("fraud_labels"),
        ),
        validate_temporal_consistency(tables["claims"], tables["episodes"]),
    ]
    if "provider_patient_edges" in tables:
        reports.append(validate_graph_edges(tables["provider_patient_edges"], tables["claims"]))
    if "fraud_labels" in tables and "fraud_mutation_audit" in tables:
        reports.append(validate_fraud(tables["fraud_labels"], tables["fraud_mutation_audit"], tables["claims"], plan=tables.get("fraud_injection_plan")))
    privacy = (
        privacy_report(
            tables["patients"],
            providers=tables.get("providers"),
            claims=tables.get("claims"),
        ).to_dict(orient="records")
        if "patients" in tables
        else []
    )
    report_df = pd.concat(reports, ignore_index=True)
    blocking = report_df["status"].isin({"FAIL"}).any()
    result = {
        "validation_status": "FAIL" if blocking else "PASS",
        "summary_counts": _summary_counts(report_df),
        "checks": report_df.to_dict(orient="records"),
        "privacy": privacy,
    }
    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        report_df.to_csv(output_json.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        _write_human_validation_report(report_df, result, output_json.with_suffix(".md"))
        _write_domain_reports(report_df, output_json.parent, run_dir)
        if privacy:
            pd.DataFrame(privacy).to_csv(output_json.parent / "privacy_report.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(privacy).to_csv(output_json.parent / "privacy_validation_report.csv", index=False, encoding="utf-8-sig")
    return result


def _summary_counts(report_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for column in ["status", "severity"]:
        if column in report_df.columns:
            summary[column] = {str(k): int(v) for k, v in report_df[column].value_counts(dropna=False).sort_index().items()}
    return summary


def _write_human_validation_report(report_df: pd.DataFrame, result: dict[str, object], output_md: Path) -> None:
    lines = [
        "# Validation Report",
        "",
        f"Overall status: **{result['validation_status']}**",
        "",
        "## Summary",
    ]
    for key, values in result.get("summary_counts", {}).items():
        formatted = ", ".join(f"{name}: {count}" for name, count in values.items())
        lines.append(f"- {key}: {formatted}")
    lines.extend(["", "## Checks", ""])
    for row in report_df.to_dict(orient="records"):
        name = row.get("check") or row.get("check_name")
        severity = row.get("severity", "")
        lines.append(f"- [{row.get('status')}] {row.get('family', row.get('category', 'validation'))}: {name} ({severity})")
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_domain_reports(report_df: pd.DataFrame, output_dir: Path, run_dir: Path) -> None:
    for family, family_df in report_df.groupby("family", dropna=False):
        name = str(family).replace(" ", "_").lower()
        family_df.to_csv(output_dir / f"{name}_validation_report.csv", index=False, encoding="utf-8-sig")
    reference_fidelity = run_dir / "reference_fidelity_report.csv"
    if not reference_fidelity.exists():
        reference_fidelity = output_dir / "reference_fidelity_report.csv"
    if reference_fidelity.exists():
        statistical = pd.read_csv(reference_fidelity)
    else:
        statistical = pd.DataFrame(
            [
                {
                    "family": "statistical",
                    "metric_name": "external_reference_fidelity",
                    "reference_status": "NO_REFERENCE_AVAILABLE",
                    "status": "INFO",
                    "severity": "low",
                }
            ]
        )
    statistical.to_csv(output_dir / "statistical_validation_report.csv", index=False, encoding="utf-8-sig")
