"""Compose V2 validation reports from modular validators."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from japan_claims_anti_fraud.validation.billing_consistency import (
    validate_billing_consistency,
)
from japan_claims_anti_fraud.validation.clinical_plausibility import (
    validate_clinical_plausibility,
)
from japan_claims_anti_fraud.validation.fraud_validation import validate_fraud
from japan_claims_anti_fraud.validation.graph_validation import validate_graph_edges
from japan_claims_anti_fraud.validation.privacy_validation import privacy_report
from japan_claims_anti_fraud.validation.structural_validation import validate_structure
from japan_claims_anti_fraud.validation.temporal_validation import (
    validate_temporal_consistency,
)


def build_validation_report(
    run_dir: str | Path, output_json: str | Path | None = None
) -> dict[str, object]:
    run_dir = Path(run_dir)
    tables = {
        path.stem: pd.read_csv(path)
        for path in run_dir.glob("*.csv")
        if path.name not in {"validation_report.csv", "distribution_summary.csv"}
    }
    dataset_kind = (
        "fraud_injected"
        if "fraud_labels" in tables and not tables["fraud_labels"].empty
        else "clean"
    )
    provider_linkage = _resolve_provider_linkage_evidence(run_dir, tables)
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
            tables["patients"],
            tables["claims"],
            tables["claim_diagnoses"],
            tables["claim_procedures"],
            tables["claim_drugs"],
            tables["claim_dpc"],
            strict_age=True,
            fraud_labels=tables.get("fraud_labels"),
        ),
        validate_temporal_consistency(tables["claims"], tables["episodes"]),
    ]
    if "provider_patient_edges" in tables:
        reports.append(
            validate_graph_edges(tables["provider_patient_edges"], tables["claims"])
        )
    if "fraud_labels" in tables and "fraud_mutation_audit" in tables:
        reports.append(
            validate_fraud(
                tables["fraud_labels"],
                tables["fraud_mutation_audit"],
                tables["claims"],
                plan=tables.get("fraud_injection_plan"),
            )
        )
    privacy = (
        privacy_report(
            tables["patients"],
            providers=tables.get("providers"),
            claims=tables.get("claims"),
            provider_specialties=tables.get("provider_specialties"),
            provider_linkage=provider_linkage,
        )
        if "patients" in tables
        else pd.DataFrame()
    )
    report_df = pd.concat(
        [*reports, privacy.assign(family="privacy")], ignore_index=True, sort=False
    )
    report_df = _apply_evidence_hierarchy(report_df)
    report_df["dataset_scope"] = dataset_kind
    if not privacy.empty:
        privacy = privacy.assign(dataset_scope=dataset_kind)
    blocking = report_df["status"].isin({"FAIL"}).any()
    result = {
        "validation_status": "FAIL" if blocking else "PASS",
        "dataset_kind": dataset_kind,
        "strict_age_sex": True,
        "summary_counts": _summary_counts(report_df),
        "checks": report_df.to_dict(orient="records"),
        "privacy": privacy.to_dict(orient="records"),
    }
    result = _strict_json_value(result)
    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        report_df.to_csv(
            output_json.with_suffix(".csv"), index=False, encoding="utf-8-sig"
        )
        _write_human_validation_report(
            report_df, result, output_json.with_suffix(".md")
        )
        _write_domain_reports(report_df, output_json.parent, run_dir)
        if not privacy.empty:
            privacy.to_csv(
                output_json.parent / "privacy_report.csv",
                index=False,
                encoding="utf-8-sig",
            )
            privacy.to_csv(
                output_json.parent / "privacy_validation_report.csv",
                index=False,
                encoding="utf-8-sig",
            )
    return result


def _strict_json_value(value: object) -> object:
    """Convert dataframe-derived scalars into standards-compliant JSON values."""

    if isinstance(value, dict):
        return {str(key): _strict_json_value(nested) for key, nested in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json_value(nested) for nested in value]
    if value is None:
        return None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        try:
            return _strict_json_value(value.item())
        except (TypeError, ValueError):
            pass
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _resolve_provider_linkage_evidence(
    run_dir: Path,
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame | None:
    """Return only provenance-bound provider linkage evidence.

    A diagnostic CSV is not trustworthy on its own: it may have been produced
    for a different provider sample or an older public reference.  A colocated
    manifest must bind the public reference, synthetic provider tables, and the
    diagnostic by SHA-256 and row count.  The sole inheritance exception is a
    ``fraud_injected`` child, because claim mutation leaves its byte-identical
    provider tables unchanged; those child tables are still checked against the
    parent manifest before parent evidence is accepted.
    """

    del tables  # On-disk bytes, rather than already parsed frames, are authoritative.
    run_dir = Path(run_dir)
    colocated = _validated_provider_linkage_evidence(
        manifest_path=run_dir / "provider_linkage_manifest.json",
        diagnostics_path=run_dir / "provider_linkage_diagnostics.csv",
        provider_dir=run_dir,
    )
    if colocated is not None:
        return colocated

    if run_dir.name != "fraud_injected":
        return None
    inherited = _validated_provider_linkage_evidence(
        manifest_path=run_dir.parent / "provider_linkage_manifest.json",
        diagnostics_path=run_dir.parent / "provider_linkage_diagnostics.csv",
        provider_dir=run_dir,
    )
    if inherited is not None:
        return inherited
    return None


def _validated_provider_linkage_evidence(
    *,
    manifest_path: Path,
    diagnostics_path: Path,
    provider_dir: Path,
) -> pd.DataFrame | None:
    if not manifest_path.is_file() or not diagnostics_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(manifest, dict)
        or manifest.get("reference_scope") != "full_public_source"
    ):
        return None

    descriptors = {
        "synthetic_providers": (provider_dir / "providers.csv", "providers.csv"),
        "provider_specialties": (
            provider_dir / "provider_specialties.csv",
            "provider_specialties.csv",
        ),
        "diagnostics": (diagnostics_path, "provider_linkage_diagnostics.csv"),
    }
    for key, (path, expected_name) in descriptors.items():
        if not _csv_descriptor_matches(path, manifest.get(key), expected_name):
            return None

    source = manifest.get("source_reference")
    if not _valid_descriptor_values(source, require_positive_rows=True):
        return None
    source_rows = _descriptor_rows(source)
    synthetic_rows = _descriptor_rows(manifest.get("synthetic_providers"))
    if source_rows is None or synthetic_rows is None or source_rows < synthetic_rows:
        return None
    if not _available_source_reference_matches(source, manifest_path.parent):
        return None

    try:
        evidence = pd.read_csv(diagnostics_path)
        providers = pd.read_csv(
            provider_dir / "providers.csv", dtype={"provider_id": "string"}
        )
        specialties = pd.read_csv(
            provider_dir / "provider_specialties.csv", dtype={"provider_id": "string"}
        )
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ):
        return None
    if evidence.empty or providers.empty or specialties.empty:
        return None
    if not _provider_tables_are_consistent(providers, specialties):
        return None
    if not _diagnostic_semantics_match_manifest(evidence, manifest):
        return None
    return evidence


def _valid_descriptor_values(
    descriptor: object,
    *,
    require_positive_rows: bool = False,
) -> bool:
    if not isinstance(descriptor, dict):
        return False
    digest = descriptor.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        return False
    try:
        int(digest, 16)
    except ValueError:
        return False
    rows = _descriptor_rows(descriptor)
    if rows is None or rows < (1 if require_positive_rows else 0):
        return False
    return True


def _descriptor_rows(descriptor: object) -> int | None:
    if not isinstance(descriptor, dict):
        return None
    value = descriptor.get("rows")
    if isinstance(value, bool):
        return None
    try:
        rows = int(value)
    except (TypeError, ValueError):
        return None
    if rows < 0 or value != rows:
        return None
    return rows


def _csv_descriptor_matches(
    path: Path,
    descriptor: object,
    expected_name: str,
) -> bool:
    if not path.is_file() or not _valid_descriptor_values(descriptor):
        return False
    assert isinstance(descriptor, dict)
    declared_name = descriptor.get("file")
    if declared_name is not None and declared_name != expected_name:
        return False
    return _sha256_file(path) == str(descriptor["sha256"]).lower() and _csv_row_count(
        path
    ) == _descriptor_rows(descriptor)


def _available_source_reference_matches(source: object, manifest_dir: Path) -> bool:
    """Verify the public source when present, while supporting data-free releases."""

    assert isinstance(source, dict)
    declared_name = source.get("file")
    if declared_name is None:
        return True
    if (
        not isinstance(declared_name, str)
        or not declared_name
        or Path(declared_name).name != declared_name
    ):
        return False
    project_root = Path(__file__).resolve().parents[3]
    candidates = [manifest_dir / declared_name, project_root / "data" / declared_name]
    existing = next((path for path in candidates if path.is_file()), None)
    if existing is None:
        return True
    return _sha256_file(existing) == str(source["sha256"]).lower() and _csv_row_count(
        existing
    ) == _descriptor_rows(source)


def _provider_tables_are_consistent(
    providers: pd.DataFrame,
    specialties: pd.DataFrame,
) -> bool:
    if "provider_id" not in providers or "provider_id" not in specialties:
        return False
    provider_ids = providers["provider_id"].dropna().astype(str)
    specialty_ids = specialties["provider_id"].dropna().astype(str)
    if provider_ids.empty or provider_ids.duplicated().any():
        return False
    return set(specialty_ids) == set(provider_ids)


def _diagnostic_semantics_match_manifest(
    evidence: pd.DataFrame,
    manifest: dict[str, object],
) -> bool:
    required_columns = {
        "metric",
        "denominator",
        "reference_scope",
        "source_reference_sha256",
        "source_reference_rows",
    }
    if not required_columns.issubset(evidence.columns):
        return False
    required_metrics = {
        "provider_source_exact_match_count",
        "provider_source_exact_match_rate",
    }
    if not required_metrics.issubset(set(evidence["metric"].astype(str))):
        return False
    source = manifest["source_reference"]
    assert isinstance(source, dict)
    source_hash = str(source["sha256"]).lower()
    source_rows = _descriptor_rows(source)
    scope_matches = (
        evidence["reference_scope"]
        .fillna("")
        .astype(str)
        .eq("full_public_source")
        .all()
    )
    hash_matches = (
        evidence["source_reference_sha256"]
        .fillna("")
        .astype(str)
        .str.lower()
        .eq(source_hash)
        .all()
    )
    declared_rows = pd.to_numeric(evidence["source_reference_rows"], errors="coerce")
    row_binding_matches = (
        declared_rows.notna().all() and declared_rows.eq(source_rows).all()
    )
    expected_provider_rows = _descriptor_rows(manifest["synthetic_providers"])
    exact_rows = evidence[evidence["metric"].astype(str).isin(required_metrics)]
    denominators = pd.to_numeric(exact_rows["denominator"], errors="coerce")
    denominator_matches = (
        denominators.notna().all() and denominators.eq(expected_provider_rows).all()
    )
    return bool(
        scope_matches and hash_matches and row_binding_matches and denominator_matches
    )


def _csv_row_count(path: Path) -> int:
    try:
        with path.open("rb") as handle:
            return max(sum(1 for _ in handle) - 1, 0)
    except OSError:
        return -1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _apply_evidence_hierarchy(report: pd.DataFrame) -> pd.DataFrame:
    """Normalize validator rows into the quantitative v12 evidence contract."""

    out = report.copy()
    if "evidence_class" not in out.columns:
        out["evidence_class"] = ""
    family = out.get("family", pd.Series("", index=out.index)).fillna("").astype(str)
    class_by_family = {
        "structural": "internal_structural_integrity",
        "billing": "internal_billing_consistency",
        "clinical": "internal_clinical_rule_consistency",
        "temporal": "internal_temporal_consistency",
        "graph": "internal_graph_consistency",
        "fraud": "fraud_plan_mutation_reconciliation",
        "privacy": "privacy_release_governance",
    }
    default_class = family.map(
        lambda value: class_by_family.get(value, "internal_integrity")
    )
    out["evidence_class"] = out["evidence_class"].fillna("").astype(str)
    out.loc[out["evidence_class"].eq(""), "evidence_class"] = default_class
    if "numerator" not in out.columns:
        out["numerator"] = pd.NA
    if "denominator" not in out.columns:
        out["denominator"] = pd.NA
    explicit_numerator = pd.to_numeric(out["numerator"], errors="coerce")
    explicit_denominator = pd.to_numeric(out["denominator"], errors="coerce")
    explicit_value = pd.to_numeric(
        out.get("metric_value", pd.Series(pd.NA, index=out.index)),
        errors="coerce",
    )
    if "value" in out.columns:
        explicit_value = explicit_value.where(
            explicit_value.notna(), pd.to_numeric(out["value"], errors="coerce")
        )
    warning = out["status"].astype(str).eq("WARN")
    finite_numerator = explicit_numerator.map(
        lambda value: pd.notna(value) and math.isfinite(float(value))
    )
    finite_denominator = explicit_denominator.map(
        lambda value: pd.notna(value) and math.isfinite(float(value))
    )
    finite_value = explicit_value.map(
        lambda value: pd.notna(value) and math.isfinite(float(value))
    )
    warning_without_quantitative_semantics = warning & (
        ~finite_numerator
        | explicit_numerator.lt(0)
        | ~finite_denominator
        | explicit_denominator.le(0)
        | ~finite_value
    )
    if warning_without_quantitative_semantics.any():
        raise ValueError(
            "WARN validation rows must declare a finite numerator (non-negative), "
            "positive finite denominator, and finite metric value"
        )
    failed = pd.to_numeric(
        out.get("rows_failed", pd.Series(0, index=out.index)),
        errors="coerce",
    ).fillna(0)
    denominator = pd.to_numeric(out["denominator"], errors="coerce")
    checked = pd.to_numeric(
        out.get("rows_checked", pd.Series(pd.NA, index=out.index)),
        errors="coerce",
    )
    inferred_denominator = denominator.where(denominator.notna(), checked)
    inferred_denominator = inferred_denominator.where(
        inferred_denominator.notna(), failed
    )
    out["denominator"] = inferred_denominator.fillna(0).astype(int)
    inferred_numerator = (out["denominator"] - failed).clip(lower=0)
    out["numerator"] = pd.to_numeric(out["numerator"], errors="coerce").where(
        pd.to_numeric(out["numerator"], errors="coerce").notna(),
        inferred_numerator,
    )
    if "threshold" not in out.columns:
        out["threshold"] = ""
    out["threshold"] = out["threshold"].fillna("")
    normalized_threshold = out["threshold"].astype(str).str.strip().str.lower()
    warning_without_threshold = out["status"].astype(str).eq(
        "WARN"
    ) & normalized_threshold.isin({"", "nan", "none", "null"})
    if warning_without_threshold.any():
        missing_checks = sorted(
            out.loc[warning_without_threshold]
            .get("check", out.loc[warning_without_threshold].get("metric"))
            .fillna("unnamed warning")
            .astype(str)
            .unique()
            .tolist()
        )
        raise ValueError(
            "WARN validation rows must declare their configured thresholds: "
            f"{missing_checks}"
        )
    internal_threshold = out["threshold"].astype(str).str.strip().eq("") & out[
        "evidence_class"
    ].str.startswith(("internal_", "fraud_plan_"))
    out.loc[internal_threshold, "threshold"] = 1.0
    if "value" not in out.columns:
        out["value"] = pd.NA
    quantitative_value = (
        pd.to_numeric(out.get("metric_value"), errors="coerce")
        if "metric_value" in out.columns
        else pd.Series(pd.NA, index=out.index)
    )
    fallback_value = out["numerator"].div(
        out["denominator"].where(out["denominator"].ne(0))
    )
    quantitative_value = quantitative_value.where(
        quantitative_value.notna(), fallback_value
    )
    missing_value = out["value"].isna()
    out.loc[missing_value, "value"] = quantitative_value.loc[missing_value]
    if "reference_source" not in out.columns:
        out["reference_source"] = ""
    out["reference_source"] = out["reference_source"].fillna("")
    missing_source = out["reference_source"].astype(str).eq("")
    out.loc[missing_source & family.eq("privacy"), "reference_source"] = (
        "synthetic quasi-identifiers and provider source-linkage diagnostics"
    )
    out.loc[missing_source & ~family.eq("privacy"), "reference_source"] = (
        "generated relational tables and configured software rules"
    )
    if "interpretation" not in out.columns:
        out["interpretation"] = ""
    out["interpretation"] = out["interpretation"].fillna("")
    empty = out["interpretation"].astype(str).eq("")
    check = out.get(
        "check", out.get("metric", pd.Series("validation check", index=out.index))
    ).fillna("validation check")
    out.loc[empty, "interpretation"] = check.loc[empty].map(
        lambda value: (
            f"Software-validation result for {value}; this does not by itself establish external realism."
        )
    )
    if "directly_targeted" not in out.columns:
        out["directly_targeted"] = False
    else:
        out["directly_targeted"] = (
            out["directly_targeted"]
            .map(lambda value: bool(value) if pd.notna(value) else False)
            .astype(bool)
        )
    return out


def _summary_counts(report_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for column in ["status", "severity"]:
        if column in report_df.columns:
            summary[column] = {
                str(k): int(v)
                for k, v in report_df[column]
                .value_counts(dropna=False)
                .sort_index()
                .items()
            }
    return summary


def _write_human_validation_report(
    report_df: pd.DataFrame, result: dict[str, object], output_md: Path
) -> None:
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
        lines.append(
            f"- [{row.get('status')}] {row.get('family', row.get('category', 'validation'))}: {name} ({severity})"
        )
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_domain_reports(
    report_df: pd.DataFrame, output_dir: Path, run_dir: Path
) -> None:
    for family, family_df in report_df.groupby("family", dropna=False):
        name = str(family).replace(" ", "_").lower()
        family_df.to_csv(
            output_dir / f"{name}_validation_report.csv",
            index=False,
            encoding="utf-8-sig",
        )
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
    statistical.to_csv(
        output_dir / "statistical_validation_report.csv",
        index=False,
        encoding="utf-8-sig",
    )
