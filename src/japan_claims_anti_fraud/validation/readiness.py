"""Publication readiness gate for generated runs and ML experiments."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from japan_claims_anti_fraud.features.leakage_scanner import feature_columns, scan_feature_columns


MANUSCRIPT_KEY_FIDELITY_DIMENSIONS = {
    "patient_age_distribution",
    "sex_distribution",
    "age_sex_distribution",
    "prefecture_distribution",
    "monthly_claim_distribution",
    "inpatient_outpatient_ratio",
    "dpc_hospital_ratio",
    "provider_type_distribution",
    "bed_count_distribution",
    "diagnosis_chapter_distribution",
    "procedure_category_distribution",
    "drug_class_distribution",
    "length_of_stay_distribution_for_dpc",
    "dpc_mdc_distribution",
}


def build_readiness_report(run_dir: str | Path, mode: str = "smoke") -> dict[str, object]:
    run_dir = Path(run_dir)
    mode = str(mode).lower()
    checks: list[dict[str, object]] = []

    validation_path = _first_existing(run_dir, ["validation_report_v2.csv", "validation_report.csv"])
    if validation_path is not None:
        validation = pd.read_csv(validation_path)
        high_fail = validation[
            validation.get("status", "").astype(str).eq("FAIL")
            & validation.get("severity", "").astype(str).str.lower().isin({"critical", "high"})
        ]
        checks.append(_check("validation_high_severity_failures", high_fail.empty, int(len(high_fail)), "critical"))
        structural_fail = validation[
            validation.get("family", validation.get("category", pd.Series(dtype=str))).astype(str).eq("structural")
            & validation.get("status", pd.Series(dtype=str)).astype(str).eq("FAIL")
        ]
        checks.append(_check("no_structural_failures", structural_fail.empty, int(len(structural_fail)), "critical"))
        unjustified = validation[
            validation.get("family", validation.get("category", pd.Series(dtype=str))).astype(str).eq("clinical")
            & validation.get("status", pd.Series(dtype=str)).astype(str).eq("FAIL")
        ]
        checks.append(_check("no_unjustified_clinical_failures", unjustified.empty, int(len(unjustified)), "critical"))
    else:
        checks.append(_check("validation_report_exists", False, 1, "critical", "validation_report_v2.csv missing"))

    fidelity_path = _first_existing(run_dir, ["reference_fidelity_report.csv", "fidelity_report.csv", "statistical_validation_report.csv"])
    if fidelity_path is not None:
        fidelity = pd.read_csv(fidelity_path)
        fail_count = int(fidelity.get("status", pd.Series(dtype=str)).astype(str).eq("FAIL").sum())
        checks.append(_check("reference_fidelity_thresholds", fail_count == 0, fail_count, "high"))
        if mode == "manuscript":
            key_dims = MANUSCRIPT_KEY_FIDELITY_DIMENSIONS
            present_dims = set(fidelity.get("dimension", pd.Series(dtype=str)).astype(str))
            missing_dims = sorted(key_dims - present_dims)
            unavailable = fidelity[
                fidelity.get("dimension", pd.Series(dtype=str)).astype(str).isin(key_dims)
                & fidelity.get("reference_status", pd.Series(dtype=str)).astype(str).ne("REFERENCE_AVAILABLE")
            ]
            unavailable_dims = sorted(set(unavailable.get("dimension", pd.Series(dtype=str)).astype(str)))
            details = ";".join([*(f"missing:{dim}" for dim in missing_dims), *(f"unavailable:{dim}" for dim in unavailable_dims)])
            checks.append(_check("manuscript_key_fidelity_references_available", not missing_dims and unavailable.empty, int(len(missing_dims) + len(unavailable)), "high", details=details))
    elif mode == "manuscript":
        checks.append(_check("reference_fidelity_report_exists", False, 1, "high"))

    privacy_path = _first_existing(run_dir, ["privacy_report.csv", "privacy_validation_report.csv"])
    if privacy_path is not None:
        privacy = pd.read_csv(privacy_path)
        privacy_fail = privacy[privacy.get("status", pd.Series(dtype=str)).astype(str).eq("FAIL")]
        small_cell = privacy[
            privacy.get("metric", pd.Series(dtype=str)).astype(str).str.contains("small_cell|k_anonymity", case=False, regex=True, na=False)
            & (pd.to_numeric(privacy.get("value", 0), errors="coerce").fillna(0) > 0)
        ]
        checks.append(_check("privacy_small_cell_review", True, int(len(small_cell)), "medium", status="WARN" if not small_cell.empty else "PASS"))
        privacy_status = "FAIL" if mode == "manuscript" and not privacy_fail.empty else "WARN" if not privacy_fail.empty else "PASS"
        privacy_severity = "high" if mode == "manuscript" else "medium"
        checks.append(_check("privacy_critical_thresholds", privacy_fail.empty, int(len(privacy_fail)), privacy_severity, status=privacy_status))
        if mode == "manuscript":
            violations = _manuscript_privacy_violations(privacy)
            checks.append(
                _check(
                    "privacy_manuscript_hard_thresholds",
                    not violations,
                    len(violations),
                    "critical",
                    details=";".join(violations),
                )
            )
    elif mode == "manuscript":
        checks.append(_check("privacy_report_exists", False, 1, "high"))

    _fraud_plan_checks(run_dir, checks, mode)
    _feature_leakage_checks(run_dir, checks)

    ml_dirs = _candidate_ml_dirs(run_dir)
    for ml_dir in ml_dirs:
        result = model_beats_dummy_from_outputs(ml_dir)
        if result["status"] != "SKIP":
            checks.append(
                _check(
                    f"model_beats_dummy:{ml_dir.name}",
                    result["passed"],
                    0 if result["passed"] else 1,
                    "high",
                    details=result.get("details", ""),
                )
            )
        _ml_artifact_checks(ml_dir, checks, mode)

    if mode == "manuscript" and not ml_dirs:
        checks.append(_check("ml_benchmark_completed", False, 1, "high", "metrics_summary.csv not found"))

    failed = [row for row in checks if row["status"] == "FAIL" and str(row["severity"]).lower() in {"critical", "high"}]
    status = "FAIL" if failed else "PASS"
    report = {"readiness_status": status, "mode": mode, "checks": checks}
    (run_dir / "readiness_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_readiness_md(run_dir / "readiness_report.md", report)
    blockers = pd.DataFrame([row for row in checks if row["status"] == "FAIL"])
    blockers.to_csv(run_dir / "readiness_blockers.csv", index=False, encoding="utf-8-sig")
    _write_dataset_card(run_dir, report)
    return report


def model_beats_dummy_from_outputs(experiment_dir: str | Path, *, pr_auc_margin: float = 0.01) -> dict[str, object]:
    experiment_dir = Path(experiment_dir)
    metrics_path = experiment_dir / "metrics_summary.csv"
    topk_path = experiment_dir / "top_k_metrics.csv"
    manifest_path = experiment_dir / "experiment_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(manifest.get("experiment_mode", "")).lower() == "smoke":
            return {"status": "SKIP", "passed": True, "details": "smoke experiment"}
    if not metrics_path.exists() or not topk_path.exists():
        return {"status": "SKIP", "passed": True, "details": "ML outputs not present"}
    metrics = pd.read_csv(metrics_path)
    topk = pd.read_csv(topk_path)
    if "DummyClassifier" not in set(metrics.get("model", pd.Series(dtype=str)).astype(str)):
        return {"status": "SKIP", "passed": True, "details": "DummyClassifier not present"}
    dummy_pr = float(metrics.loc[metrics["model"].astype(str) == "DummyClassifier", "pr_auc"].max())
    non_dummy = metrics[metrics["model"].astype(str) != "DummyClassifier"]
    if non_dummy.empty:
        return {"status": "FAIL", "passed": False, "details": "no non-dummy model present"}
    best_non_dummy_pr = float(non_dummy["pr_auc"].max())
    dummy_amount = _amount_at_1pct(topk, "DummyClassifier")
    non_dummy_amount = max((_amount_at_1pct(topk, model) for model in non_dummy["model"].astype(str).unique()), default=0.0)
    passed = non_dummy_amount > dummy_amount and best_non_dummy_pr >= dummy_pr + float(pr_auc_margin)
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": bool(passed),
        "details": (
            f"dummy_pr_auc={dummy_pr:.4f};best_non_dummy_pr_auc={best_non_dummy_pr:.4f};"
            f"dummy_amount_at_1pct={dummy_amount:.2f};best_non_dummy_amount_at_1pct={non_dummy_amount:.2f}"
        ),
    }


def _amount_at_1pct(topk: pd.DataFrame, model_name: str) -> float:
    if topk.empty or "fraud_amount_recovered_at_k" not in topk.columns:
        return 0.0
    subset = topk[topk["model"].astype(str) == str(model_name)].copy()
    if subset.empty:
        return 0.0
    subset["_distance"] = (pd.to_numeric(subset["k"], errors="coerce") - 0.01).abs()
    row = subset.sort_values("_distance").iloc[0]
    return float(row["fraud_amount_recovered_at_k"])


def _first_existing(base: Path, names: list[str]) -> Path | None:
    for name in names:
        path = base / name
        if path.exists():
            return path
    return None


def _candidate_ml_dirs(run_dir: Path) -> list[Path]:
    candidates = []
    if (run_dir / "metrics_summary.csv").exists():
        candidates.append(run_dir)
    for path in sorted(run_dir.glob("**/metrics_summary.csv")):
        candidates.append(path.parent)
    sibling = Path("outputs/ml_experiments/manuscript")
    if sibling.exists() and (sibling / "metrics_summary.csv").exists():
        candidates.append(sibling)
    unique = []
    seen = set()
    for path in candidates:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    return unique


def _fraud_plan_checks(run_dir: Path, checks: list[dict[str, object]], mode: str) -> None:
    plan_path = _first_existing(run_dir, ["fraud_injection_plan.csv", "fraud_injected/fraud_injection_plan.csv"])
    labels_path = _first_existing(run_dir, ["fraud_labels.csv", "fraud_injected/fraud_labels.csv"])
    audit_path = _first_existing(run_dir, ["fraud_mutation_audit.csv", "fraud_injected/fraud_mutation_audit.csv"])
    if plan_path is None:
        if mode == "manuscript":
            checks.append(_check("fraud_injection_plan_exists", False, 1, "high"))
        return
    plan = pd.read_csv(plan_path)
    labels = pd.read_csv(labels_path) if labels_path is not None else pd.DataFrame()
    audit = pd.read_csv(audit_path) if audit_path is not None else pd.DataFrame()
    if "actual_label_count" in plan.columns:
        planned = pd.to_numeric(plan.get("planned_count", 0), errors="coerce").fillna(0)
        actual = pd.to_numeric(plan.get("actual_label_count", 0), errors="coerce").fillna(0)
        shortfall = plan[(planned > 0) & (actual < planned)]
        severity = "high" if mode == "manuscript" else "medium"
        status = "FAIL" if mode == "manuscript" and not shortfall.empty else "WARN" if not shortfall.empty else "PASS"
        checks.append(_check("fraud_actual_counts_meet_plan", shortfall.empty, int(len(shortfall)), severity, status=status))
    if not labels.empty and not audit.empty and "mutation_id" in labels.columns and "mutation_id" in audit.columns:
        missing = int((~labels["mutation_id"].astype(str).isin(audit["mutation_id"].astype(str))).sum())
        checks.append(_check("fraud_labels_reconcile_with_mutation_audit", missing == 0, missing, "high"))
    requested = plan[pd.to_numeric(plan.get("requested_count", 0), errors="coerce").fillna(0) > 0]
    if not requested.empty and "actual_label_count" in requested.columns:
        absent = int((pd.to_numeric(requested["actual_label_count"], errors="coerce").fillna(0) <= 0).sum())
        severity = "high" if mode == "manuscript" else "medium"
        status = "FAIL" if mode == "manuscript" and absent else "WARN" if absent else "PASS"
        checks.append(_check("all_enabled_fraud_types_represented", absent == 0, absent, severity, status=status))


def _feature_leakage_checks(run_dir: Path, checks: list[dict[str, object]]) -> None:
    mart_path = _first_existing(run_dir, ["feature_mart_claim_level.csv", "fraud_injected/feature_mart_claim_level.csv"])
    if mart_path is None:
        return
    mart = pd.read_csv(mart_path)
    feature_cols = feature_columns(mart)
    scan = scan_feature_columns(mart[feature_cols])
    checks.append(_check("feature_leakage_scanner_passes_actual_X", scan.passed, len(scan.blocked_columns) + len(scan.textual_leakage_columns), "high", details=",".join(scan.blocked_columns + scan.textual_leakage_columns)))


def _manuscript_privacy_violations(privacy: pd.DataFrame) -> list[str]:
    if privacy.empty or "metric" not in privacy.columns:
        return ["privacy report empty"]
    values = {
        str(row.metric): float(pd.to_numeric(pd.Series([row.value]), errors="coerce").fillna(float("nan")).iloc[0])
        for row in privacy.itertuples(index=False)
        if hasattr(row, "metric") and hasattr(row, "value")
    }
    rules = {
        "k_anonymity_min": lambda v: v >= 5,
        "small_cell_count": lambda v: v <= 0,
        "provider_reidentification_risk": lambda v: v <= 0,
        "rare_combination_count": lambda v: v <= 0,
        "claim_rare_combination_risk": lambda v: v <= 0,
    }
    violations: list[str] = []
    for metric, predicate in rules.items():
        if metric not in values:
            violations.append(f"{metric}:missing")
            continue
        value = values[metric]
        if pd.isna(value) or not predicate(value):
            violations.append(f"{metric}:{value:g}")
    return violations


def _ml_artifact_checks(ml_dir: Path, checks: list[dict[str, object]], mode: str) -> None:
    required = [
        "metrics_summary.csv", "top_k_metrics.csv", "task_metrics.csv", "bootstrap_confidence_intervals.csv",
        "statistical_tests.csv", "ablation_metrics.csv", "split_manifest.json", "fold_assignment.csv",
        "primary_benchmark_metrics.csv", "engineering_diagnostics.csv", "proxy_diagnostics.csv",
    ]
    missing = [name for name in required if not (ml_dir / name).exists()]
    checks.append(_check(f"ml_required_artifacts:{ml_dir.name}", not missing, len(missing), "high", details=",".join(missing)))
    if (ml_dir / "task_metrics.csv").exists():
        tasks = set(pd.read_csv(ml_dir / "task_metrics.csv").get("task", pd.Series(dtype=str)).astype(str))
        required_tasks = {
            "claim_level_fraud_detection", "fraud_type_classification", "provider_level_ranking",
            "patient_provider_edge_anomaly_detection", "out_of_fraud_type_generalization",
            "out_of_prefecture_generalization", "temporal_drift_generalization",
        }
        missing_tasks = sorted(required_tasks - tasks)
        checks.append(_check(f"ml_benchmark_tasks_complete:{ml_dir.name}", not missing_tasks, len(missing_tasks), "high", details=",".join(missing_tasks)))
    primary_path = ml_dir / "primary_benchmark_metrics.csv"
    if primary_path.exists():
        primary = pd.read_csv(primary_path)
        proxy_primary = primary[
            primary.get("primary_metric", pd.Series(dtype=str)).astype(str).str.contains("_proxy|proxy", case=False, regex=True, na=False)
            | primary.get("metric_role", pd.Series(dtype=str)).astype(str).eq("proxy_diagnostic")
        ]
        checks.append(_check(f"ml_proxy_metrics_separated:{ml_dir.name}", proxy_primary.empty, int(len(proxy_primary)), "high"))
    if mode == "manuscript":
        for task_dir in ["claim_binary", "fraud_type_multiclass", "provider_level", "edge_anomaly", "heldout_fraud_type", "heldout_prefecture", "temporal_drift"]:
            manifest_path = ml_dir / task_dir / "manifest.json"
            if not manifest_path.exists():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            missing_protocol = not str(manifest.get("split_strategy", "")).strip() or not str(manifest.get("split_justification", "")).strip()
            checks.append(_check(f"ml_task_split_protocol:{ml_dir.name}/{task_dir}", not missing_protocol, int(missing_protocol), "high"))


def _write_dataset_card(run_dir: Path, report: dict[str, object]) -> None:
    counts = {}
    for name in ["patients", "providers", "episodes", "claims", "claim_diagnoses", "claim_procedures", "claim_drugs", "claim_dpc"]:
        path = _first_existing(run_dir, [f"{name}.csv", f"fraud_injected/{name}.csv"])
        if path is not None:
            counts[name] = int(sum(1 for _ in open(path, "rb")) - 1)
    labels_path = _first_existing(run_dir, ["fraud_labels.csv", "fraud_injected/fraud_labels.csv"])
    fraud_counts = {}
    if labels_path is not None:
        labels = pd.read_csv(labels_path)
        fraud_counts = {str(k): int(v) for k, v in labels.get("fraud_type", pd.Series(dtype=str)).value_counts().items()}
    card = {
        "dataset_purpose": "Synthetic Japanese medical claims anti-fraud benchmarking.",
        "generation_date": pd.Timestamp.utcnow().isoformat(),
        "synthetic_schema_row_counts": counts,
        "fraud_type_counts": fraud_counts,
        "privacy_validation": "See privacy_report.csv and privacy_validation_report.csv.",
        "fidelity_metrics": "See reference_fidelity_report.csv.",
        "recommended_ml_tasks": [
            "claim-level fraud detection", "fraud-type classification", "provider-level fraud detection",
            "patient-provider edge anomaly detection", "out-of-type/prefecture/time generalization",
        ],
        "known_limitations": [
            "Synthetic outputs are calibrated to available aggregate references, not real microdata.",
            "Not intended for clinical decision-making, payment adjudication, or patient/provider identification.",
        ],
        "readiness_status": report.get("readiness_status"),
    }
    (run_dir / "dataset_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Dataset Card",
        "",
        card["dataset_purpose"],
        "",
        "## Row Counts",
        *[f"- {k}: {v}" for k, v in counts.items()],
        "",
        "## Fraud Type Counts",
        *[f"- {k}: {v}" for k, v in fraud_counts.items()],
        "",
        "## Known Limitations",
        *[f"- {item}" for item in card["known_limitations"]],
        "",
        "Not intended for clinical decision-making.",
    ]
    (run_dir / "dataset_card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _check(name: str, passed: bool, rows_failed: int, severity: str, details: str = "", status: str | None = None) -> dict[str, object]:
    return {
        "check": name,
        "status": status or ("PASS" if passed else "FAIL"),
        "severity": severity,
        "rows_failed": int(rows_failed),
        "details": details,
    }


def _write_readiness_md(path: Path, report: dict[str, object]) -> None:
    lines = ["# Readiness Report", "", f"Overall status: **{report['readiness_status']}**", "", "## Checks"]
    for row in report["checks"]:
        lines.append(f"- [{row['status']}] {row['check']} ({row['severity']}) {row.get('details', '')}".rstrip())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
