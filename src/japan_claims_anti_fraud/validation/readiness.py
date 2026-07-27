"""Publication readiness gate for generated runs and ML experiments."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from japan_claims_anti_fraud.config import FraudConfig, GenerationConfig, MLConfig, ValidationConfig
from japan_claims_anti_fraud.features.leakage_scanner import feature_columns, scan_feature_columns
from japan_claims_anti_fraud.ml.frozen_protocol import (
    CANONICAL_FRAUD_MECHANISMS,
    CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM,
)
from japan_claims_anti_fraud.ml.metric_contract import (
    MetricResolutionError,
    metric_unit,
    resolve_metric_column,
    validate_selection_metric_frame,
)
from japan_claims_anti_fraud.ml.topk_optimizer import exact_top_k_row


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

OBSERVATION_WINDOW_AUDIT_KEYS = frozenset(
    {
        "claims.claim_date",
        "episodes.episode_start_date",
        "episodes.episode_end_date",
        "episodes.start_date",
        "episodes.end_date",
        "claim_diagnoses.onset_date",
        "claim_procedures.service_date",
        "claim_drugs.prescription_date",
        "claim_dpc.admission_date",
        "claim_dpc.discharge_date",
    }
)
OBSERVATION_WINDOW_BOUNDARY_SEMANTICS = (
    "All injected claim and service dates remain within the configured generation "
    "window; manuscript runs additionally require clean claim support on the "
    "configured end date."
)


def build_readiness_report(
    run_dir: str | Path,
    mode: str = "smoke",
    source_evidence_root: str | Path | None = None,
) -> dict[str, object]:
    run_dir = Path(run_dir)
    source_evidence_root = (
        Path(source_evidence_root) if source_evidence_root is not None else run_dir
    )
    mode = str(mode).lower()
    checks: list[dict[str, object]] = []

    scoped_validation = _validation_scope_checks(
        run_dir,
        checks,
        mode,
        source_evidence_root=source_evidence_root,
    )
    if not scoped_validation:
        _legacy_validation_checks(run_dir, checks, mode)

    _fraud_plan_checks(
        run_dir,
        checks,
        mode,
        source_evidence_root=source_evidence_root,
    )
    _feature_leakage_checks(run_dir, checks)

    ml_dirs = _candidate_ml_dirs(run_dir)
    _observation_window_checks(
        run_dir,
        checks,
        mode,
        source_evidence_root=source_evidence_root,
        ml_dirs=ml_dirs,
    )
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
        _ml_artifact_checks(
            ml_dir,
            checks,
            mode,
            run_dir=run_dir,
            source_evidence_root=source_evidence_root,
        )

    if mode == "manuscript" and not ml_dirs:
        checks.append(_check("ml_benchmark_completed", False, 1, "high", "metrics_summary.csv not found"))

    failed = [row for row in checks if row["status"] == "FAIL" and str(row["severity"]).lower() in {"critical", "high"}]
    status = "FAIL" if failed else "PASS"
    report = {"readiness_status": status, "mode": mode, "checks": checks}
    (run_dir / "readiness_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_readiness_md(run_dir / "readiness_report.md", report)
    blockers = pd.DataFrame([row for row in checks if row["status"] == "FAIL"])
    blockers.to_csv(run_dir / "readiness_blockers.csv", index=False, encoding="utf-8-sig")
    _write_dataset_card(
        run_dir,
        report,
        source_evidence_root=source_evidence_root,
        mode=mode,
    )
    return report


def _validation_scope_checks(
    run_dir: Path,
    checks: list[dict[str, object]],
    mode: str,
    *,
    source_evidence_root: Path,
) -> bool:
    """Verify the cryptographically bound clean/injected validation contract."""

    manifest_path = run_dir / "validation_scope_manifest.json"
    gate_path = run_dir / "validation_scope_gate.json"
    if not manifest_path.exists() and not gate_path.exists():
        if mode == "manuscript":
            checks.append(
                _check(
                    "validation_scope_manifest_and_gate_exist",
                    False,
                    2,
                    "critical",
                    "validation_scope_manifest.json and validation_scope_gate.json are required",
                )
            )
        return False
    missing = [path.name for path in [manifest_path, gate_path] if not path.exists()]
    checks.append(
        _check(
            "validation_scope_manifest_and_gate_exist",
            not missing,
            len(missing),
            "critical",
            details=",".join(missing),
        )
    )
    if missing:
        return True
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        checks.append(_check("validation_scope_manifest_is_readable", False, 1, "critical", str(exc)))
        return True
    if not isinstance(manifest, dict) or not isinstance(gate, dict):
        checks.append(_check("validation_scope_manifest_is_mapping", False, 1, "critical"))
        return True

    actual_manifest_sha256 = _sha256(manifest_path)
    manifest_hash_matches = (
        str(gate.get("validation_scope_manifest_sha256", "")) == actual_manifest_sha256
    )
    checks.append(
        _check(
            "validation_scope_manifest_hash_matches_gate",
            manifest_hash_matches,
            0 if manifest_hash_matches else 1,
            "critical",
        )
    )
    lineage_path = _first_existing_across_roots(
        [run_dir, source_evidence_root],
        "manifest.json",
    )
    if lineage_path is not None:
        try:
            lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            lineage = {}
        lineage_binding = all(
            [
                lineage.get("validation_scope_manifest_sha256") == actual_manifest_sha256,
                lineage.get("validation_scope_gate_sha256") == _sha256(gate_path),
            ]
        )
        checks.append(
            _check(
                "validation_scope_evidence_matches_run_lineage",
                lineage_binding,
                0 if lineage_binding else 1,
                "critical",
            )
        )

    injection_enabled = bool(manifest.get("injection_enabled"))
    expected_scopes = ["clean", "injected"] if injection_enabled else ["clean"]
    declared_scopes = [str(value) for value in manifest.get("required_scopes", [])]
    gate_scopes = [str(value) for value in gate.get("required_scopes", [])]
    scope_contract_matches = declared_scopes == expected_scopes and gate_scopes == expected_scopes
    checks.append(
        _check(
            "validation_required_scopes_match_dataset_contract",
            scope_contract_matches,
            0 if scope_contract_matches else 1,
            "critical",
            details=f"expected={expected_scopes};manifest={declared_scopes};gate={gate_scopes}",
        )
    )
    if mode == "manuscript":
        two_scope = injection_enabled and expected_scopes == ["clean", "injected"]
        checks.append(
            _check(
                "manuscript_clean_and_injected_scopes_required",
                two_scope,
                0 if two_scope else 1,
                "critical",
            )
        )
    _row_inventory_checks(
        source_evidence_root,
        checks,
        required_scopes=expected_scopes,
    )

    manifest_config_hash = str(manifest.get("validation_config_sha256", ""))
    gate_config_hash = str(gate.get("validation_config_sha256", ""))
    profile_matches = (
        str(manifest.get("validation_profile_version", ""))
        == str(gate.get("validation_profile_version", ""))
        == "v12_quantitative_separate_scopes"
    )
    checks.append(
        _check(
            "validation_scope_profile_and_config_hash_agree",
            profile_matches and bool(manifest_config_hash) and manifest_config_hash == gate_config_hash,
            0 if profile_matches and bool(manifest_config_hash) and manifest_config_hash == gate_config_hash else 1,
            "critical",
        )
    )
    resolved_config_path = _first_existing_across_roots(
        [run_dir, source_evidence_root],
        "validation_config.yaml",
    )
    config_file_matches = False
    if resolved_config_path is not None:
        try:
            config_file_matches = (
                _canonical_config_sha256(ValidationConfig.from_yaml(resolved_config_path))
                == manifest_config_hash
            )
        except (OSError, TypeError, ValueError):
            config_file_matches = False
    checks.append(
        _check(
            "validation_scope_uses_persisted_resolved_config",
            config_file_matches,
            0 if config_file_matches else 1,
            "critical" if mode == "manuscript" else "high",
        )
    )

    scopes = manifest.get("scopes", {}) if isinstance(manifest.get("scopes"), dict) else {}
    recomputed_scope_statuses: dict[str, str] = {}
    for scope_name in expected_scopes:
        expected_kind = "clean" if scope_name == "clean" else "fraud_injected"
        descriptor = scopes.get(scope_name, {}) if isinstance(scopes.get(scope_name), dict) else {}
        validation_dir = _bound_path(run_dir, descriptor.get("validation_directory"))
        report_hash_failures = _verify_hash_mapping(
            run_dir,
            descriptor.get("report_artifact_sha256"),
        )
        source_failures = _verify_source_table_evidence(
            source_evidence_root,
            descriptor.get("source_table_evidence"),
        )
        checks.append(
            _check(
                f"validation_scope_report_hashes:{scope_name}",
                not report_hash_failures,
                len(report_hash_failures),
                "critical",
                details=";".join(report_hash_failures),
            )
        )
        checks.append(
            _check(
                f"validation_scope_source_hashes_and_rows:{scope_name}",
                not source_failures,
                len(source_failures),
                "critical",
                details=";".join(source_failures),
            )
        )

        required_names = [
            "validation_report.csv",
            "dataset_manifest.json",
            "validation_report_v2.json",
            "validation_report_v2.csv",
            "reference_fidelity_report.csv",
            "privacy_report.csv",
        ]
        missing_reports = (
            required_names
            if validation_dir is None
            else [name for name in required_names if not (validation_dir / name).exists()]
        )
        checks.append(
            _check(
                f"validation_scope_required_reports:{scope_name}",
                not missing_reports,
                len(missing_reports),
                "critical",
                details=",".join(missing_reports),
            )
        )

        v2: dict[str, object] = {}
        engine: dict[str, object] = {}
        fidelity = pd.DataFrame()
        validation = pd.DataFrame()
        privacy = pd.DataFrame()
        if validation_dir is not None and not missing_reports:
            try:
                v2 = json.loads((validation_dir / "validation_report_v2.json").read_text(encoding="utf-8"))
                engine = json.loads((validation_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
                fidelity = pd.read_csv(validation_dir / "reference_fidelity_report.csv")
                validation = pd.read_csv(validation_dir / "validation_report_v2.csv")
                privacy = pd.read_csv(validation_dir / "privacy_report.csv")
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, pd.errors.ParserError):
                pass
        dataset_kind_ok = all(
            [
                descriptor.get("expected_dataset_kind") == expected_kind,
                descriptor.get("reported_dataset_kind") == expected_kind,
                v2.get("dataset_kind") == expected_kind,
            ]
        )
        checks.append(
            _check(
                f"validation_scope_dataset_kind:{scope_name}",
                dataset_kind_ok,
                0 if dataset_kind_ok else 1,
                "critical",
            )
        )
        high_fail = validation[
            validation.get("status", pd.Series(dtype=str)).astype(str).eq("FAIL")
            & validation.get("severity", pd.Series(dtype=str)).astype(str).str.lower().isin({"critical", "high"})
        ]
        checks.append(
            _check(
                f"validation_scope_high_severity_failures:{scope_name}",
                high_fail.empty,
                int(len(high_fail)),
                "critical",
            )
        )
        fidelity_failures = int(
            fidelity.get("status", pd.Series(dtype=str)).astype(str).eq("FAIL").sum()
        )
        profile_bound = (
            not fidelity.empty
            and {"validation_profile_version", "validation_config_sha256"}.issubset(
                fidelity.columns
            )
            and fidelity.get("validation_profile_version", pd.Series(dtype=str))
            .astype(str)
            .eq("v12_quantitative_separate_scopes")
            .all()
            and fidelity.get("validation_config_sha256", pd.Series(dtype=str))
            .astype(str)
            .eq(manifest_config_hash)
            .all()
        )
        checks.append(
            _check(
                f"validation_scope_fidelity_thresholds_and_profile:{scope_name}",
                fidelity_failures == 0 and profile_bound,
                fidelity_failures + int(not profile_bound),
                "high",
            )
        )
        if mode == "manuscript":
            _manuscript_fidelity_checks(fidelity, checks, suffix=f":{scope_name}")
            violations = _manuscript_privacy_violations(privacy)
            checks.append(
                _check(
                    f"privacy_manuscript_hard_thresholds:{scope_name}",
                    not violations,
                    len(violations),
                    "critical",
                    details=";".join(violations),
                )
            )
        scope_core_ok = all(
            [
                not report_hash_failures,
                not source_failures,
                not missing_reports,
                dataset_kind_ok,
                str(v2.get("validation_status", "FAIL")) == "PASS",
                str(engine.get("validation_status", "FAIL")) == "PASS",
                fidelity_failures == 0,
                profile_bound,
            ]
        )
        recomputed_scope_statuses[scope_name] = "PASS" if scope_core_ok else "FAIL"
        descriptor_status_ok = str(descriptor.get("status", "FAIL")) == recomputed_scope_statuses[scope_name]
        checks.append(
            _check(
                f"validation_scope_status_recomputed:{scope_name}",
                descriptor_status_ok and scope_core_ok,
                0 if descriptor_status_ok and scope_core_ok else 1,
                "critical",
            )
        )

    upstream_passes = _upstream_fraud_gate_checks(
        run_dir,
        checks,
        required=injection_enabled,
        manifest_descriptor=manifest.get("upstream_fraud_gate"),
        source_evidence_root=source_evidence_root,
    )
    declared_gate_statuses = gate.get("scope_statuses", {})
    gate_scope_statuses_match = declared_gate_statuses == recomputed_scope_statuses
    recomputed_gate_status = (
        "PASS"
        if upstream_passes and all(value == "PASS" for value in recomputed_scope_statuses.values())
        else "FAIL"
    )
    gate_status_matches = str(gate.get("validation_status", "FAIL")) == recomputed_gate_status
    checks.append(
        _check(
            "validation_scope_gate_recomputes_from_both_scopes",
            gate_scope_statuses_match and gate_status_matches and recomputed_gate_status == "PASS",
            0 if gate_scope_statuses_match and gate_status_matches and recomputed_gate_status == "PASS" else 1,
            "critical",
            details=(
                f"recomputed={recomputed_scope_statuses}/{recomputed_gate_status};"
                f"declared={declared_gate_statuses}/{gate.get('validation_status')}"
            ),
        )
    )
    return True


def _row_inventory_checks(
    source_evidence_root: Path,
    checks: list[dict[str, object]],
    *,
    required_scopes: list[str],
) -> None:
    lineage = _read_json_mapping(source_evidence_root / "manifest.json")
    lineage_hashes = (
        lineage.get("row_inventory_sha256", {})
        if isinstance(lineage.get("row_inventory_sha256"), dict)
        else {}
    )
    for scope in required_scopes:
        path = source_evidence_root / f"{scope}_row_inventory.json"
        inventory = _read_json_mapping(path)
        expected_kind = "clean" if scope == "clean" else "fraud_injected"
        table_failures = _verify_source_table_evidence(
            source_evidence_root,
            inventory.get("tables"),
        )
        metadata_ok = all(
            [
                inventory.get("schema_version") == "scope-row-inventory-v1",
                inventory.get("scope") == scope,
                inventory.get("dataset_kind") == expected_kind,
                int(inventory.get("table_count", -1))
                == len(inventory.get("tables", {}))
                if isinstance(inventory.get("tables"), dict)
                else False,
                lineage_hashes.get(scope) == (_sha256(path) if path.is_file() else None),
            ]
        )
        checks.append(
            _check(
                f"row_inventory_hashes_and_counts:{scope}",
                metadata_ok and not table_failures,
                int(not metadata_ok) + len(table_failures),
                "critical",
                details=";".join(table_failures),
            )
        )


def _legacy_validation_checks(
    run_dir: Path,
    checks: list[dict[str, object]],
    mode: str,
) -> None:
    validation_path = _first_existing(run_dir, ["validation_report_v2.csv", "validation_report.csv"])
    if validation_path is not None:
        validation = pd.read_csv(validation_path)
        high_fail = validation[
            validation.get("status", pd.Series(dtype=str)).astype(str).eq("FAIL")
            & validation.get("severity", pd.Series(dtype=str)).astype(str).str.lower().isin({"critical", "high"})
        ]
        if mode != "manuscript":
            family = high_fail.get(
                "family", high_fail.get("category", pd.Series("", index=high_fail.index))
            ).astype(str)
            high_fail = high_fail[~family.eq("privacy")]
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
            _manuscript_fidelity_checks(fidelity, checks)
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
            checks.append(_check("privacy_manuscript_hard_thresholds", not violations, len(violations), "critical", details=";".join(violations)))
    elif mode == "manuscript":
        checks.append(_check("privacy_report_exists", False, 1, "high"))


def _manuscript_fidelity_checks(
    fidelity: pd.DataFrame,
    checks: list[dict[str, object]],
    *,
    suffix: str = "",
) -> None:
    key_dims = MANUSCRIPT_KEY_FIDELITY_DIMENSIONS
    present_dims = set(fidelity.get("dimension", pd.Series(dtype=str)).astype(str))
    missing_dims = sorted(key_dims - present_dims)
    unavailable = fidelity[
        fidelity.get("dimension", pd.Series(dtype=str)).astype(str).isin(key_dims)
        & fidelity.get("reference_status", pd.Series(dtype=str)).astype(str).ne("REFERENCE_AVAILABLE")
    ]
    unavailable_dims = sorted(set(unavailable.get("dimension", pd.Series(dtype=str)).astype(str)))
    details = ";".join(
        [
            *(f"missing:{dim}" for dim in missing_dims),
            *(f"unavailable:{dim}" for dim in unavailable_dims),
        ]
    )
    checks.append(
        _check(
            f"manuscript_key_fidelity_references_available{suffix}",
            not missing_dims and unavailable.empty,
            int(len(missing_dims) + len(unavailable)),
            "high",
            details=details,
        )
    )


def model_beats_dummy_from_outputs(
    experiment_dir: str | Path,
    *,
    pr_auc_margin: float | None = None,
) -> dict[str, object]:
    experiment_dir = Path(experiment_dir)
    metrics_path = experiment_dir / "metrics_summary.csv"
    topk_path = experiment_dir / "top_k_metrics.csv"
    manifest_path = experiment_dir / "experiment_manifest.json"
    resolved_margin = (
        float(pr_auc_margin)
        if pr_auc_margin is not None
        else _configured_dummy_pr_auc_margin(experiment_dir)
    )
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(manifest.get("experiment_mode", "")).lower() == "smoke":
            return {"status": "SKIP", "passed": True, "details": "smoke experiment"}
        if manifest.get("protocol_version") == "v12_frozen_temporal":
            summary_path = experiment_dir / "nested_cv_summary.csv"
            if not summary_path.exists():
                return {"status": "FAIL", "passed": False, "details": "v12 nested_cv_summary.csv missing"}
            summary = pd.read_csv(summary_path)
            dummy = summary[summary.get("model", pd.Series(dtype=str)).astype(str).eq("DummyClassifier")]
            non_dummy = summary[~summary.get("model", pd.Series(dtype=str)).astype(str).eq("DummyClassifier")]
            if dummy.empty or non_dummy.empty:
                return {"status": "FAIL", "passed": False, "details": "v12 development comparison lacks dummy or non-dummy model"}
            if "mean_pr_auc" not in summary.columns:
                return {
                    "status": "FAIL",
                    "passed": False,
                    "details": "v12 nested_cv_summary.csv lacks mean_pr_auc required for the dummy margin gate",
                }
            metric = "mean_pr_auc"
            dummy_value = float(pd.to_numeric(dummy[metric], errors="coerce").max())
            best_non_dummy = float(pd.to_numeric(non_dummy[metric], errors="coerce").max())
            passed = best_non_dummy >= dummy_value + resolved_margin
            return {
                "status": "PASS" if passed else "FAIL",
                "passed": bool(passed),
                "details": (
                    f"development_nested_cv_metric={metric};dummy={dummy_value:.6g};"
                    f"best_non_dummy={best_non_dummy:.6g};required_margin={resolved_margin:.6g};"
                    "final_test_not_used_for_comparison=true"
                ),
            }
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
    passed = non_dummy_amount > dummy_amount and best_non_dummy_pr >= dummy_pr + resolved_margin
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": bool(passed),
        "details": (
            f"dummy_pr_auc={dummy_pr:.4f};best_non_dummy_pr_auc={best_non_dummy_pr:.4f};"
            f"required_margin={resolved_margin:.4f};dummy_amount_at_1pct={dummy_amount:.2f};"
            f"best_non_dummy_amount_at_1pct={non_dummy_amount:.2f}"
        ),
    }


def _configured_dummy_pr_auc_margin(experiment_dir: Path) -> float:
    resolved_json = experiment_dir / "resolved_ml_config.json"
    if resolved_json.exists():
        try:
            payload = json.loads(resolved_json.read_text(encoding="utf-8"))
            return float(payload.get("dummy_pr_auc_margin", 0.01))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    freeze_path = experiment_dir / "frozen_policy.json"
    if freeze_path.exists():
        try:
            freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
            resolved = freeze.get("resolved_ml_config", {})
            if isinstance(resolved, dict) and "dummy_pr_auc_margin" in resolved:
                return float(resolved["dummy_pr_auc_margin"])
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    for path in [experiment_dir / "ml_config.yaml", experiment_dir.parent / "ml_config.yaml"]:
        if not path.exists():
            continue
        try:
            return float(MLConfig.from_yaml(path).dummy_pr_auc_margin)
        except (OSError, TypeError, ValueError):
            continue
    return 0.01


def _amount_at_1pct(topk: pd.DataFrame, model_name: str) -> float:
    if topk.empty or "fraud_amount_recovered_at_k" not in topk.columns:
        raise ValueError("Readiness top-k metrics lack recovered-amount evidence")
    subset = topk[topk["model"].astype(str) == str(model_name)].copy()
    if subset.empty:
        raise ValueError(
            f"Readiness top-k metrics lack model={model_name!r}"
        )
    row = exact_top_k_row(
        subset,
        0.01,
        context=f"readiness top-k metrics for {model_name}",
    )
    return float(row["fraud_amount_recovered_at_k"])


def _first_existing(base: Path, names: list[str]) -> Path | None:
    for name in names:
        path = base / name
        if path.exists():
            return path
    return None


def _first_existing_across_roots(roots: list[Path], relative_name: str) -> Path | None:
    for root in roots:
        candidate = Path(root) / relative_name
        if candidate.exists():
            return candidate
    return None


def _bound_path(root: Path, relative_path: object) -> Path | None:
    if not isinstance(relative_path, str) or not relative_path.strip():
        return None
    candidate_text = Path(relative_path)
    if candidate_text.is_absolute():
        return None
    root_resolved = Path(root).resolve()
    candidate = (root_resolved / candidate_text).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        return None
    return candidate


def _verify_hash_mapping(root: Path, mapping: object) -> list[str]:
    if not isinstance(mapping, dict) or not mapping:
        return ["hash_mapping_missing"]
    failures: list[str] = []
    for relative_path, expected_hash in sorted(mapping.items()):
        path = _bound_path(root, relative_path)
        if path is None:
            failures.append(f"unsafe_path:{relative_path}")
        elif not path.is_file():
            failures.append(f"missing:{relative_path}")
        elif _sha256(path) != str(expected_hash):
            failures.append(f"sha256:{relative_path}")
    return failures


def _verify_source_table_evidence(root: Path, evidence: object) -> list[str]:
    if not isinstance(evidence, dict) or not evidence:
        return ["source_evidence_missing"]
    failures: list[str] = []
    for relative_path, descriptor in sorted(evidence.items()):
        path = _bound_path(root, relative_path)
        if path is None:
            failures.append(f"unsafe_path:{relative_path}")
            continue
        if not isinstance(descriptor, dict):
            failures.append(f"descriptor:{relative_path}")
            continue
        if not path.is_file():
            failures.append(f"missing:{relative_path}")
            continue
        if _sha256(path) != str(descriptor.get("sha256", "")):
            failures.append(f"sha256:{relative_path}")
        if path.suffix.lower() == ".csv" and _csv_row_count(path) != int(descriptor.get("rows", -1)):
            failures.append(f"rows:{relative_path}")
    return failures


def _read_json_mapping(path: Path | None) -> dict[str, object]:
    if path is None or not Path(path).is_file():
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_payload_sha256(payload: object) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _canonical_config_sha256(config: object) -> str:
    payload = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    return _canonical_payload_sha256(payload)


def _numeric_frame_column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        return pd.Series(0, index=frame.index, dtype="int64")
    return pd.to_numeric(frame[name], errors="coerce").fillna(0)


def _csv_row_count(path: Path) -> int:
    with Path(path).open("rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def _declared_hash_failures(
    freeze: dict[str, object],
    bindings: dict[str, Path | None],
) -> list[str]:
    input_fingerprints = freeze.get("input_fingerprints", {})
    input_fingerprints = input_fingerprints if isinstance(input_fingerprints, dict) else {}
    failures: list[str] = []
    for key, path in bindings.items():
        expected_hash = freeze.get(key, input_fingerprints.get(key))
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            failures.append(f"declaration:{key}")
        elif path is None or not path.is_file():
            failures.append(f"missing:{key}")
        elif _sha256(path) != expected_hash:
            failures.append(f"sha256:{key}")
    return failures


def _resolve_feature_mart_path(
    ml_dir: Path,
    freeze: dict[str, object],
    *,
    source_evidence_root: Path | None,
) -> Path | None:
    declared = Path(str(freeze.get("feature_mart", "")))
    candidates: list[Path] = []
    if str(declared):
        candidates.append(declared)
        if not declared.is_absolute() and source_evidence_root is not None:
            candidates.append(source_evidence_root / declared)
    basename = declared.name or "feature_mart_claim_level.csv"
    candidates.extend([ml_dir / basename, ml_dir.parent / basename])
    if source_evidence_root is not None:
        candidates.extend(
            [
                source_evidence_root / basename,
                source_evidence_root / "fraud_injected" / basename,
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _valid_final_access_timing(
    access: dict[str, object],
    freeze: dict[str, object],
) -> bool:
    values = [
        freeze.get("frozen_at"),
        access.get("reserved_at"),
        access.get("accessed_at"),
        access.get("evaluation_completed_at"),
    ]
    if any(not str(value or "").strip() for value in values):
        return False
    try:
        frozen, reserved, accessed, completed = (
            pd.Timestamp(str(value)) for value in values
        )
    except (TypeError, ValueError):
        return False
    try:
        return frozen < reserved == accessed <= completed
    except TypeError:
        return False


def _resolve_durable_ledger_path(
    ml_dir: Path,
    manifest: dict[str, object],
    access: dict[str, object],
    source_evidence_root: Path | None,
) -> Path | None:
    declared_values = [
        manifest.get("durable_final_test_ledger_file"),
        access.get("ledger_file"),
    ]
    candidates: list[Path] = []
    for value in declared_values:
        if not str(value or "").strip():
            continue
        declared = Path(str(value))
        candidates.append(declared)
        candidates.append(ml_dir / declared.name)
        if source_evidence_root is not None:
            candidates.append(source_evidence_root / declared.name)
    candidates.append(ml_dir / "final_test_access_ledger.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _candidate_ml_dirs(run_dir: Path) -> list[Path]:
    candidates = []
    if (run_dir / "metrics_summary.csv").exists():
        candidates.append(run_dir)
    for path in sorted(run_dir.glob("**/metrics_summary.csv")):
        candidates.append(path.parent)
    unique = []
    seen = set()
    for path in candidates:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    return unique


def _fraud_plan_checks(
    run_dir: Path,
    checks: list[dict[str, object]],
    mode: str,
    *,
    source_evidence_root: Path | None = None,
) -> None:
    evidence_root = source_evidence_root or run_dir
    plan_path = _first_existing(evidence_root, ["fraud_injection_plan.csv", "fraud_injected/fraud_injection_plan.csv"])
    labels_path = _first_existing(evidence_root, ["fraud_labels.csv", "fraud_injected/fraud_labels.csv"])
    audit_path = _first_existing(evidence_root, ["fraud_mutation_audit.csv", "fraud_injected/fraud_mutation_audit.csv"])
    if plan_path is None:
        if mode == "manuscript":
            checks.append(_check("fraud_injection_plan_exists", False, 1, "high"))
        return
    plan = pd.read_csv(plan_path)
    labels = pd.read_csv(labels_path) if labels_path is not None else pd.DataFrame()
    audit = pd.read_csv(audit_path) if audit_path is not None else pd.DataFrame()
    requested = _numeric_frame_column(plan, "requested_count")
    planned = _numeric_frame_column(plan, "planned_count")
    actual = _numeric_frame_column(plan, "actual_label_count")
    request_shortfall = requested > planned
    actual_shortfall = actual < planned
    shortfall = request_shortfall | actual_shortfall
    skip_reason = plan.get("skip_reason", pd.Series("", index=plan.index)).fillna("").astype(str).str.strip()
    actual_reason = plan.get("actual_shortfall_reason", pd.Series("", index=plan.index)).fillna("").astype(str).str.strip()
    unexplained = (request_shortfall & skip_reason.eq("")) | (actual_shortfall & actual_reason.eq(""))
    reconciliation_failed = (
        plan.get("reconciliation_status", pd.Series("FAIL", index=plan.index))
        .fillna("FAIL")
        .astype(str)
        .str.upper()
        .ne("PASS")
    )
    minimum_total, minimum_per_type, configured_types = _configured_fraud_minima(evidence_root)
    mechanism_column = "fraud_type" if "fraud_type" in plan.columns else "fraud_mechanism"
    actual_by_type = (
        actual.groupby(plan[mechanism_column].astype(str)).sum().to_dict()
        if mechanism_column in plan.columns
        else {}
    )
    total_meets_minimum = int(actual.sum()) >= minimum_total
    below_minimum = {
        fraud_type: int(actual_by_type.get(fraud_type, 0))
        for fraud_type in configured_types
        if int(actual_by_type.get(fraud_type, 0)) < minimum_per_type
    }
    explained_and_reconciled = not unexplained.any() and not reconciliation_failed.any()
    configured_minima_met = total_meets_minimum and not below_minimum
    acceptable_shortfall = explained_and_reconciled and configured_minima_met
    if shortfall.any():
        status = "WARN" if acceptable_shortfall else "FAIL"
    else:
        status = "PASS" if explained_and_reconciled and configured_minima_met else "FAIL"
    details = (
        f"shortfall_rows={int(shortfall.sum())};unexplained_rows={int(unexplained.sum())};"
        f"reconciliation_failure_rows={int(reconciliation_failed.sum())};"
        f"observed_total={int(actual.sum())};minimum_total={minimum_total};"
        f"below_per_type_minimum={below_minimum}"
    )
    checks.append(
        _check(
            "fraud_actual_counts_meet_plan",
            not shortfall.any(),
            int(shortfall.sum()),
            "high" if mode == "manuscript" else "medium",
            details=details,
            status=status,
        )
    )
    checks.append(
        _check(
            "fraud_explained_shortfalls_meet_configured_minima",
            acceptable_shortfall,
            int(unexplained.sum() + reconciliation_failed.sum() + len(below_minimum) + int(not total_meets_minimum)),
            "high",
            details=details,
        )
    )
    if not labels.empty and not audit.empty and "mutation_id" in labels.columns and "mutation_id" in audit.columns:
        missing = int((~labels["mutation_id"].astype(str).isin(audit["mutation_id"].astype(str))).sum())
        checks.append(_check("fraud_labels_reconcile_with_mutation_audit", missing == 0, missing, "high"))
    requested_rows = plan[requested > 0]
    if not requested_rows.empty and "actual_label_count" in requested_rows.columns:
        absent = int((pd.to_numeric(requested_rows["actual_label_count"], errors="coerce").fillna(0) <= 0).sum())
        severity = "high" if mode == "manuscript" else "medium"
        status = "FAIL" if mode == "manuscript" and absent else "WARN" if absent else "PASS"
        checks.append(_check("all_enabled_fraud_types_represented", absent == 0, absent, severity, status=status))


def _configured_fraud_minima(run_dir: Path) -> tuple[int, int, list[str]]:
    config_path = _first_existing(run_dir, ["fraud_config.yaml", "../fraud_config.yaml"])
    if config_path is not None:
        try:
            config = FraudConfig.from_yaml(config_path)
            return (
                int(config.minimum_fraud_labels),
                int(config.minimum_fraud_labels_per_type),
                list(config.fraud_types) if config.enabled else [],
            )
        except (OSError, TypeError, ValueError):
            pass
    gate_path = run_dir / "upstream_fraud_gate.json"
    if gate_path.exists():
        try:
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            configured = gate.get("configured", {})
            return (
                int(configured.get("minimum_total_fraud_labels", 0)),
                int(configured.get("minimum_fraud_labels_per_configured_mechanism", 0)),
                [str(value) for value in configured.get("enabled_mechanisms", [])],
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return 0, 0, []


def _upstream_fraud_gate_checks(
    run_dir: Path,
    checks: list[dict[str, object]],
    *,
    required: bool,
    manifest_descriptor: object,
    source_evidence_root: Path,
) -> bool:
    gate_path = _first_existing_across_roots(
        [run_dir, source_evidence_root],
        "upstream_fraud_gate.json",
    )
    if gate_path is None:
        if required:
            checks.append(_check("upstream_fraud_gate_exists", False, 1, "critical"))
            return False
        return True
    gate = _read_json_mapping(gate_path)
    descriptor = manifest_descriptor if isinstance(manifest_descriptor, dict) else {}
    descriptor_hash_ok = (
        descriptor.get("sha256") == _sha256(gate_path)
        and descriptor.get("status") == gate.get("status")
    )
    artifacts = gate.get("artifacts", {}) if isinstance(gate.get("artifacts"), dict) else {}
    required_roles = {
        "injection_plan",
        "mutation_audit",
        "fraud_labels",
        "mechanism_reconciliation",
        "prevalence_reconciliation",
    }
    artifact_failures: list[str] = []
    resolved_artifacts: dict[str, Path] = {}
    for role in sorted(required_roles):
        artifact = artifacts.get(role)
        if not isinstance(artifact, dict):
            artifact_failures.append(f"descriptor:{role}")
            continue
        path = _bound_path(source_evidence_root, artifact.get("path"))
        if path is None or not path.is_file():
            artifact_failures.append(f"missing:{role}")
            continue
        resolved_artifacts[role] = path
        if artifact.get("sha256") != _sha256(path):
            artifact_failures.append(f"sha256:{role}")
        if path.suffix.lower() == ".csv" and int(artifact.get("rows", -1)) != _csv_row_count(path):
            artifact_failures.append(f"rows:{role}")

    config_path = source_evidence_root / "fraud_config.yaml"
    config_hash_ok = False
    if config_path.is_file():
        try:
            config_hash_ok = (
                gate.get("resolved_fraud_config_sha256")
                == _canonical_config_sha256(FraudConfig.from_yaml(config_path))
            )
        except (OSError, TypeError, ValueError):
            config_hash_ok = False

    plan = (
        pd.read_csv(resolved_artifacts["injection_plan"])
        if "injection_plan" in resolved_artifacts
        else pd.DataFrame()
    )
    labels = (
        pd.read_csv(resolved_artifacts["fraud_labels"])
        if "fraud_labels" in resolved_artifacts
        else pd.DataFrame()
    )
    audit = (
        pd.read_csv(resolved_artifacts["mutation_audit"])
        if "mutation_audit" in resolved_artifacts
        else pd.DataFrame()
    )
    actual = _numeric_frame_column(plan, "actual_label_count")
    successful = _numeric_frame_column(plan, "successful_mutation_event_count")
    observed = gate.get("observed", {}) if isinstance(gate.get("observed"), dict) else {}
    counts_match = all(
        [
            int(observed.get("total_fraud_label_rows", -1)) == int(len(labels)),
            int(observed.get("plan_actual_label_rows", -1)) == int(actual.sum()),
            int(observed.get("successful_mutation_events", -1)) == int(successful.sum()),
            int(observed.get("mutation_audit_rows", -1)) == int(len(audit)),
        ]
    )
    gate_checks = gate.get("checks", {}) if isinstance(gate.get("checks"), dict) else {}
    gate_passes = gate.get("status") == "PASS" and bool(gate_checks) and all(
        value is True for value in gate_checks.values()
    )
    lineage_path = source_evidence_root / "manifest.json"
    lineage = _read_json_mapping(lineage_path)
    lineage_ok = (
        not lineage
        or lineage.get("upstream_fraud_gate_sha256") == _sha256(gate_path)
    )
    evidence_ok = all(
        [
            descriptor_hash_ok,
            not artifact_failures,
            config_hash_ok,
            counts_match,
            lineage_ok,
        ]
    )
    checks.append(
        _check(
            "upstream_fraud_gate_hashes_rows_and_counts_recompute",
            evidence_ok,
            len(artifact_failures)
            + int(not descriptor_hash_ok)
            + int(not config_hash_ok)
            + int(not counts_match)
            + int(not lineage_ok),
            "critical",
            details=";".join(artifact_failures),
        )
    )
    checks.append(
        _check(
            "upstream_fraud_gate_passes",
            gate_passes,
            0 if gate_passes else 1,
            "critical",
        )
    )
    return evidence_ok and gate_passes


def _feature_leakage_checks(run_dir: Path, checks: list[dict[str, object]]) -> None:
    mart_path = _first_existing(run_dir, ["feature_mart_claim_level.csv", "fraud_injected/feature_mart_claim_level.csv"])
    if mart_path is None:
        return
    mart = pd.read_csv(mart_path)
    feature_cols = feature_columns(mart)
    scan = scan_feature_columns(mart[feature_cols])
    checks.append(_check("feature_leakage_scanner_passes_actual_X", scan.passed, len(scan.blocked_columns) + len(scan.textual_leakage_columns), "high", details=",".join(scan.blocked_columns + scan.textual_leakage_columns)))
    contract_path = _first_existing(
        run_dir,
        [
            "final_feature_contract_audit.json",
            "fraud_injected/final_feature_contract_audit.json",
        ],
    )
    provenance_path = _first_existing(
        run_dir,
        [
            "model_categorical_value_provenance.csv",
            "fraud_injected/model_categorical_value_provenance.csv",
        ],
    )
    vocabulary_path = _first_existing(
        run_dir,
        [
            "clean_vs_injected_categorical_vocabulary.csv",
            "fraud_injected/clean_vs_injected_categorical_vocabulary.csv",
        ],
    )
    fraud_created_path = _first_existing(
        run_dir,
        [
            "fraud_created_model_value_audit.csv",
            "fraud_injected/fraud_created_model_value_audit.csv",
        ],
    )
    required_paths = [
        contract_path,
        provenance_path,
        vocabulary_path,
        fraud_created_path,
    ]
    complete = all(path is not None and path.is_file() for path in required_paths)
    checks.append(
        _check(
            "categorical_value_provenance_artifacts_exist",
            complete,
            sum(path is None or not path.is_file() for path in required_paths),
            "critical",
        )
    )
    if not complete or contract_path is None or provenance_path is None:
        return

    contract = _read_json_mapping(contract_path)
    contract_features = contract.get("final_model_features")
    exact_features = (
        isinstance(contract_features, list)
        and contract_features == feature_cols
        and int(contract.get("final_model_feature_count", -1))
        == len(feature_cols)
    )
    contract_passes = all(
        [
            contract.get("schema_version") == "final-feature-contract-audit-v1",
            contract.get("status") == "PASS",
            contract.get("fail_closed") is True,
            contract.get("default_injected_only_action") == "block_run",
            int(contract.get("blocked_model_value_count", -1)) == 0,
            not contract.get("missing_policy_features"),
            not contract.get("missing_projection_features"),
            contract.get("feature_retention_decision_uses_final_period_labels")
            is False,
            contract.get("evaluation_target_column_read_for_contract_decision")
            is False,
            exact_features,
        ]
    )
    checks.append(
        _check(
            "categorical_value_provenance_contract_passes_exact_actual_X",
            contract_passes,
            0 if contract_passes else 1,
            "critical",
        )
    )

    declared_hashes = contract.get("categorical_artifact_sha256")
    actual_artifacts = {
        "model_categorical_value_provenance.csv": provenance_path,
        "clean_vs_injected_categorical_vocabulary.csv": vocabulary_path,
        "fraud_created_model_value_audit.csv": fraud_created_path,
    }
    hash_failures = []
    if not isinstance(declared_hashes, dict):
        hash_failures.append("categorical_artifact_sha256:missing")
    else:
        for name, path in actual_artifacts.items():
            if path is None or declared_hashes.get(name) != _sha256(path):
                hash_failures.append(name)
    checks.append(
        _check(
            "categorical_value_provenance_artifact_hashes_recompute",
            not hash_failures,
            len(hash_failures),
            "critical",
            details=",".join(hash_failures),
        )
    )

    try:
        provenance = pd.read_csv(provenance_path, low_memory=False)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        checks.append(
            _check(
                "categorical_value_provenance_rows_reconcile",
                False,
                1,
                "critical",
                details=str(exc),
            )
        )
        return
    required_columns = {
        "feature_name",
        "category_value",
        "present_in_clean_baseline",
        "introduced_only_by_fraud_injection",
        "introduced_or_modified_during_fraud_injection",
        "fraud_mechanism_responsible",
        "fraud_subtype_responsible",
        "rule_identifier_responsible",
        "model_visible_status",
        "allowed_status",
        "allowlist_rule",
        "scientific_rationale",
        "blocking_reason",
        "final_disposition",
    }
    missing_columns = sorted(required_columns - set(provenance.columns))
    blocked_rows = (
        provenance[
            provenance.get(
                "model_visible_status", pd.Series("", index=provenance.index)
            )
            .astype(str)
            .eq("MODEL_VISIBLE")
            & provenance.get(
                "allowed_status", pd.Series("", index=provenance.index)
            )
            .astype(str)
            .eq("BLOCKED")
        ]
        if not missing_columns
        else provenance
    )
    provenance_ok = (
        not missing_columns
        and blocked_rows.empty
        and set(
            provenance.loc[
                provenance["model_visible_status"].astype(str).eq("MODEL_VISIBLE"),
                "feature_name",
            ].astype(str)
        )
        == set(contract.get("categorical_model_features", []))
    )
    checks.append(
        _check(
            "categorical_value_provenance_rows_reconcile",
            provenance_ok,
            len(missing_columns) + int(not blocked_rows.empty),
            "critical",
            details=",".join(missing_columns),
        )
    )


def _observation_window_checks(
    run_dir: Path,
    checks: list[dict[str, object]],
    mode: str,
    *,
    source_evidence_root: Path,
    ml_dirs: list[Path],
) -> None:
    roots = [run_dir, source_evidence_root]
    config_path = _first_existing_across_roots(roots, "generation_config.yaml")
    mart_path = _first_existing_across_roots(
        roots, "feature_mart_claim_level.csv"
    )
    required = mode == "manuscript"
    checks.append(
        _check(
            "observation_config_and_feature_mart_exist",
            bool(config_path and mart_path) or not required,
            int(required and not bool(config_path and mart_path)),
            "critical",
        )
    )
    if config_path is None or mart_path is None:
        return
    try:
        generation = GenerationConfig.from_yaml(config_path)
        mart_dates = pd.to_datetime(
            pd.read_csv(mart_path, usecols=["claim_date"], low_memory=False)[
                "claim_date"
            ],
            errors="coerce",
        ).dt.normalize()
    except (OSError, TypeError, ValueError, KeyError) as exc:
        checks.append(
            _check(
                "feature_mart_observation_window_is_readable",
                False,
                1,
                "critical",
                details=str(exc),
            )
        )
        return
    configured_start = pd.Timestamp(generation.start_date).normalize()
    configured_end = pd.Timestamp(generation.end_date).normalize()
    dates_valid = bool(not mart_dates.empty and not mart_dates.isna().any())
    observed_start = pd.Timestamp(mart_dates.min()) if dates_valid else pd.NaT
    observed_end = pd.Timestamp(mart_dates.max()) if dates_valid else pd.NaT
    mart_in_bounds = bool(
        dates_valid
        and observed_start >= configured_start
        and observed_end <= configured_end
        and (not required or observed_end == configured_end)
    )
    checks.append(
        _check(
            "feature_mart_dates_within_generation_window",
            mart_in_bounds,
            0 if mart_in_bounds else 1,
            "critical",
            details=(
                f"observed={observed_start}..{observed_end};"
                f"configured={configured_start.date()}..{configured_end.date()}"
            ),
        )
    )

    prevalence_path = _first_existing_across_roots(
        roots, "fraud_injected/fraud_prevalence_reconciliation.json"
    )
    prevalence = _read_json_mapping(prevalence_path) if prevalence_path else {}
    audit = prevalence.get("observation_window_audit", {})
    expected_audit_fields = {
        "configured_start_date",
        "configured_end_date",
        "clean_observed_start_date",
        "clean_observed_end_date",
        "final_claim_date_min",
        "final_claim_date_max",
        "out_of_window_counts",
        "status",
        "boundary_semantics",
    }
    out_of_window = (
        audit.get("out_of_window_counts", {}) if isinstance(audit, dict) else {}
    )
    audit_clean_start = pd.to_datetime(
        audit.get("clean_observed_start_date")
        if isinstance(audit, dict)
        else None,
        errors="coerce",
    )
    audit_clean_end = pd.to_datetime(
        audit.get("clean_observed_end_date")
        if isinstance(audit, dict)
        else None,
        errors="coerce",
    )
    audit_final_start = pd.to_datetime(
        audit.get("final_claim_date_min") if isinstance(audit, dict) else None,
        errors="coerce",
    )
    audit_final_end = pd.to_datetime(
        audit.get("final_claim_date_max") if isinstance(audit, dict) else None,
        errors="coerce",
    )
    count_values = (
        [_strict_integer(value) for value in out_of_window.values()]
        if isinstance(out_of_window, dict)
        else []
    )
    audit_passes = bool(
        prevalence_path
        and isinstance(audit, dict)
        and set(audit) == expected_audit_fields
        and audit.get("status") == "PASS"
        and audit.get("boundary_semantics")
        == OBSERVATION_WINDOW_BOUNDARY_SEMANTICS
        and isinstance(out_of_window, dict)
        and set(out_of_window) == OBSERVATION_WINDOW_AUDIT_KEYS
        and all(value == 0 for value in count_values)
        and pd.notna(audit_clean_start)
        and pd.notna(audit_clean_end)
        and pd.notna(audit_final_start)
        and pd.notna(audit_final_end)
        and mart_in_bounds
        and pd.Timestamp(audit_clean_start).normalize() == observed_start
        and pd.Timestamp(audit_clean_end).normalize() == observed_end
        and pd.Timestamp(audit_final_start).normalize() == observed_start
        and pd.Timestamp(audit_final_end).normalize() == observed_end
        and str(audit.get("configured_start_date", ""))
        == configured_start.strftime("%Y-%m-%d")
        and str(audit.get("configured_end_date", ""))
        == configured_end.strftime("%Y-%m-%d")
    )
    checks.append(
        _check(
            "fraud_observation_window_audit_reconciles",
            audit_passes or not required,
            int(required and not audit_passes),
            "critical",
        )
    )

    for ml_dir in ml_dirs:
        split = _read_json_mapping(ml_dir / "split_manifest.json")
        boundaries = split.get("boundaries")
        boundary_names = (
            "train_end",
            "calibration_start",
            "calibration_end",
            "final_test_start",
            "final_test_end",
        )
        split_schema_valid = bool(
            isinstance(boundaries, dict) and set(boundaries) == set(boundary_names)
        )
        boundary_dates = (
            [pd.to_datetime(boundaries.get(name), errors="coerce") for name in boundary_names]
            if isinstance(boundaries, dict)
            else []
        )
        dates_ordered = bool(
            len(boundary_dates) == len(boundary_names)
            and all(pd.notna(value) for value in boundary_dates)
            and all(
                pd.Timestamp(earlier).normalize()
                < pd.Timestamp(later).normalize()
                for earlier, later in zip(boundary_dates, boundary_dates[1:])
            )
        )
        final_end = boundary_dates[-1] if boundary_dates else pd.NaT
        split_in_bounds = bool(
            split
            and split_schema_valid
            and dates_ordered
            and pd.notna(final_end)
            and mart_in_bounds
            and pd.Timestamp(boundary_dates[0]).normalize() >= observed_start
            and pd.Timestamp(final_end).normalize() == observed_end
            and pd.Timestamp(final_end).normalize() <= configured_end
        )
        checks.append(
            _check(
                f"ml_final_test_within_observation_window:{ml_dir.name}",
                split_in_bounds,
                0 if split_in_bounds else 1,
                "critical",
            )
        )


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
        "provider_source_exact_match_count": lambda v: v <= 0,
        "provider_source_exact_match_rate": lambda v: v <= 0,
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


def _csv_boolean(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    return None


def _strict_integer(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or not numeric.is_integer():
        return None
    return int(numeric)


def _exact_frozen_ablation_failures(
    ml_dir: Path,
    freeze: dict[str, object],
    manifest: dict[str, object],
) -> list[str]:
    failures: list[str] = []
    frozen = _read_json_mapping(ml_dir / "frozen_feature_list.json")
    raw_features = frozen.get("features")
    features = raw_features if isinstance(raw_features, list) else []
    if not features or any(not isinstance(value, str) or not value for value in features):
        failures.append("frozen_feature_list:missing_or_invalid")
        return failures
    if len(features) != len(set(features)):
        failures.append("frozen_feature_list:duplicates")
    declared_count = _strict_integer(frozen.get("feature_count"))
    manifest_count = _strict_integer(manifest.get("feature_count"))
    if declared_count != len(features):
        failures.append("frozen_feature_list:count")
    if manifest_count != len(features):
        failures.append("experiment_manifest:feature_count")
    synthetic = pd.DataFrame({column: pd.Series([0.0]) for column in features})
    leakage = scan_feature_columns(synthetic)
    internal_metadata = sorted(column for column in features if column.startswith("_"))
    forbidden_metadata = sorted(
        set(features)
        & {
            "is_fraud",
            "fraud_amount_yen",
            "fraud_amount_points",
            "fraud_type",
            "fraud_type_label",
            "fraud_subtype",
            "fraud_subtype_label",
            "claim_id",
            "patient_id",
            "provider_id",
            "episode_id",
        }
    )
    if not leakage.passed or internal_metadata or forbidden_metadata:
        failures.append(
            "frozen_feature_list:leakage_or_metadata="
            + ",".join(
                sorted(
                    set(leakage.blocked_columns)
                    | set(internal_metadata)
                    | set(forbidden_metadata)
                )
            )
        )

    ablation_path = ml_dir / "ablation_metrics.csv"
    try:
        ablation = pd.read_csv(ablation_path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        failures.append("ablation_metrics:unreadable")
        return failures
    required_columns = {
        "ablation_group",
        "outer_fold",
        "feature_count",
        "frozen_feature_count",
        "selected_features",
        "exact_frozen_feature_schema",
        "evaluation_scope",
    }
    missing_columns = sorted(required_columns - set(ablation.columns))
    if missing_columns:
        failures.append("ablation_metrics:missing_columns=" + ",".join(missing_columns))
        return failures
    plan = freeze.get("declared_ablation_plan")
    if not isinstance(plan, dict) or not all(
        [
            plan.get("enabled") is True,
            plan.get("declared_before_final_test_access") is True,
            plan.get("executed_before_final_test_access") is True,
            plan.get("evaluation_scope") == "development_temporal_outer_folds",
            plan.get("metrics_sha256")
            == (_sha256(ablation_path) if ablation_path.is_file() else None),
        ]
    ):
        failures.append("declared_ablation_plan:not_enabled")
        return failures
    raw_expected_folds = plan.get("outer_fold_ids")
    if not isinstance(raw_expected_folds, list) or not raw_expected_folds:
        failures.append("declared_ablation_plan:missing_outer_folds")
        return failures
    parsed_expected_folds = [_strict_integer(value) for value in raw_expected_folds]
    expected_fold_count = _strict_integer(plan.get("outer_fold_count"))
    if any(value is None for value in parsed_expected_folds):
        failures.append("declared_ablation_plan:invalid_outer_folds")
        return failures
    expected_folds = [int(value) for value in parsed_expected_folds if value is not None]
    if expected_fold_count != len(expected_folds) or len(expected_folds) != len(
        set(expected_folds)
    ):
        failures.append("declared_ablation_plan:outer_fold_count")
    all_features = ablation.loc[
        ablation["ablation_group"].astype(str).eq("all_features")
    ]
    parsed_observed_folds = [
        _strict_integer(value) for value in all_features["outer_fold"]
    ]
    if any(value is None for value in parsed_observed_folds):
        observed_folds: list[int] = []
        failures.append("all_features:invalid_outer_fold")
    else:
        observed_folds = [
            int(value) for value in parsed_observed_folds if value is not None
        ]
    if (
        len(observed_folds) != len(set(observed_folds))
        or sorted(observed_folds) != sorted(expected_folds)
        or len(observed_folds) != len(expected_folds)
    ):
        failures.append("all_features:fold_coverage")
    for row in all_features.itertuples(index=False):
        fold = getattr(row, "outer_fold", "unknown")
        try:
            selected = json.loads(str(getattr(row, "selected_features")))
        except (TypeError, json.JSONDecodeError):
            selected = None
        feature_count = _strict_integer(getattr(row, "feature_count"))
        frozen_count = _strict_integer(getattr(row, "frozen_feature_count"))
        exact_flag = _csv_boolean(getattr(row, "exact_frozen_feature_schema"))
        scope = str(getattr(row, "evaluation_scope", ""))
        if not all(
            [
                selected == features,
                feature_count == len(features),
                frozen_count == len(features),
                exact_flag is True,
                scope == "development_temporal_outer_fold",
            ]
        ):
            failures.append(f"all_features:fold_{fold}:schema_mismatch")
    return failures


def _selection_metric_contract_failures(
    ml_dir: Path,
    *,
    freeze: dict[str, object],
    manifest: dict[str, object],
    resolved_config: dict[str, object],
) -> list[str]:
    failures: list[str] = []
    requested = str(resolved_config.get("selection_objective", ""))
    if not requested:
        return ["resolved_ml_config:selection_objective_missing"]
    try:
        expected_unit = metric_unit(requested)
    except MetricResolutionError as exc:
        return [str(exc)]
    for source, payload in [
        ("frozen_policy", freeze),
        ("experiment_manifest", manifest),
    ]:
        if payload.get("selection_metric") != requested:
            failures.append(f"{source}:selection_metric")
        if payload.get("selection_metric_unit") != expected_unit:
            failures.append(f"{source}:selection_metric_unit")
    if manifest.get("selection_objective") != requested:
        failures.append("experiment_manifest:selection_objective")
    cv_objective = str(resolved_config.get("cv_objective", ""))
    if cv_objective != requested:
        failures.append("resolved_ml_config:cv_objective_differs_from_selection")

    for name in ["nested_cv_summary.csv", "model_comparison.csv"]:
        path = ml_dir / name
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
            failures.append(f"{name}:unreadable")
            continue
        try:
            resolution = resolve_metric_column(
                requested,
                frame.columns,
                evaluation_scope=name,
                originating_config="resolved_ml_config.selection_objective",
            )
        except MetricResolutionError as exc:
            failures.append(str(exc))
            continue
        declared_metrics = set(
            frame.get("selection_metric", pd.Series(dtype=str))
            .dropna()
            .astype(str)
        )
        declared_units = set(
            frame.get("selection_metric_unit", pd.Series(dtype=str))
            .dropna()
            .astype(str)
        )
        if declared_metrics != {requested}:
            failures.append(f"{name}:declared_selection_metric")
        if declared_units != {expected_unit}:
            failures.append(f"{name}:declared_selection_metric_unit")
        if "selection_mean" not in frame.columns:
            failures.append(f"{name}:selection_mean_missing")
        else:
            left = pd.to_numeric(frame[resolution.column], errors="coerce")
            right = pd.to_numeric(frame["selection_mean"], errors="coerce")
            if (
                left.isna().any()
                or right.isna().any()
                or not left.equals(right)
            ):
                failures.append(f"{name}:selection_values_do_not_match")

    for name in [
        "inner_cv_trials.csv",
        "final_model_inner_cv_trials.csv",
    ]:
        path = ml_dir / name
        try:
            frame = pd.read_csv(path)
            validate_selection_metric_frame(
                frame,
                cv_objective,
                value_column="value",
                evaluation_scope=name,
                originating_config="resolved_ml_config.cv_objective",
                requested_objective=cv_objective,
            )
        except (
            OSError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            MetricResolutionError,
        ) as exc:
            failures.append(f"{name}:{exc}")

    metrics_path = ml_dir / "metrics_summary.csv"
    try:
        final_metrics = pd.read_csv(metrics_path)
        resolve_metric_column(
            requested,
            final_metrics.columns,
            evaluation_scope="final_metrics_summary",
            originating_config="resolved_ml_config.selection_objective",
        )
    except (
        OSError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        MetricResolutionError,
    ) as exc:
        failures.append(f"metrics_summary:{exc}")

    plan = freeze.get("declared_ablation_plan")
    if isinstance(plan, dict) and plan.get("enabled") is True:
        if plan.get("selection_metric") != requested:
            failures.append("declared_ablation_plan:selection_metric")
        if plan.get("selection_metric_unit") != expected_unit:
            failures.append("declared_ablation_plan:selection_metric_unit")
        try:
            ablation = pd.read_csv(ml_dir / "ablation_metrics.csv")
            resolve_metric_column(
                requested,
                ablation.columns,
                evaluation_scope="development_temporal_ablation",
                originating_config="resolved_ml_config.selection_objective",
            )
        except (
            OSError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            MetricResolutionError,
        ) as exc:
            failures.append(f"ablation_metrics:{exc}")
    return failures


def _fitted_feature_contract_failures(
    ml_dir: Path,
    *,
    freeze: dict[str, object],
) -> list[str]:
    failures: list[str] = []
    raw_contract = _read_json_mapping(
        ml_dir / "final_feature_contract_audit.json"
    )
    transformed_contract = _read_json_mapping(
        ml_dir / "fitted_transformed_feature_contract.json"
    )
    frozen_features = _read_json_mapping(ml_dir / "frozen_feature_list.json")
    if raw_contract.get("status") != "PASS":
        failures.append("final_feature_contract:status")
    remediation_summary_path = (
        ml_dir / "episode_semantics_remediation_summary.json"
    )
    remediation_audit_path = (
        ml_dir / "episode_semantics_remediation_audit.csv"
    )
    remediation_summary = _read_json_mapping(remediation_summary_path)
    remediation_binding = raw_contract.get(
        "episode_semantics_remediation",
        {},
    )
    if (
        not isinstance(remediation_binding, dict)
        or remediation_binding.get("status") != "PASS"
        or remediation_binding.get("target_or_evaluation_labels_used")
        is not False
        or remediation_summary.get("status") != "PASS"
        or remediation_summary.get("target_or_evaluation_labels_used")
        is not False
        or remediation_summary.get("row_level_identifiers_in_public_summary")
        is not False
        or not remediation_audit_path.is_file()
        or remediation_binding.get("raw_private_audit_sha256")
        != (
            _sha256(remediation_audit_path)
            if remediation_audit_path.is_file()
            else None
        )
        or remediation_binding.get("public_summary_sha256")
        != (
            _sha256(remediation_summary_path)
            if remediation_summary_path.is_file()
            else None
        )
    ):
        failures.append("episode_semantics_remediation:binding")
    if transformed_contract.get("status") != "PASS":
        failures.append("fitted_transformed_feature_contract:status")
    if int(transformed_contract.get("blocked_transformed_feature_count", -1)) != 0:
        failures.append("fitted_transformed_feature_contract:blocked_names")
    if raw_contract.get("final_model_features") != frozen_features.get("features"):
        failures.append("raw_contract:frozen_feature_list_mismatch")
    audit_path = ml_dir / "fitted_transformed_feature_audit.csv"
    if transformed_contract.get("audit_csv_sha256") != (
        _sha256(audit_path) if audit_path.is_file() else None
    ):
        failures.append("fitted_transformed_feature_contract:audit_hash")
    try:
        audit = pd.read_csv(audit_path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        failures.append("fitted_transformed_feature_audit:unreadable")
        return failures
    required = {
        "position",
        "transformed_feature_name",
        "semantic_vocabulary_matches",
        "field_or_value_leakage_scan_status",
        "final_disposition",
    }
    if required - set(audit.columns):
        failures.append("fitted_transformed_feature_audit:missing_columns")
        return failures
    if not audit["position"].tolist() == list(range(len(audit))):
        failures.append("fitted_transformed_feature_audit:position")
    if audit["transformed_feature_name"].astype(str).duplicated().any():
        failures.append("fitted_transformed_feature_audit:duplicate_names")
    if not audit["field_or_value_leakage_scan_status"].astype(str).eq("PASS").all():
        failures.append("fitted_transformed_feature_audit:blocked_row")
    for key in [
        "final_feature_contract_sha256",
        "episode_semantics_remediation_audit_sha256",
        "episode_semantics_remediation_summary_sha256",
        "fitted_transformed_feature_audit_sha256",
        "fitted_transformed_feature_contract_sha256",
    ]:
        if not str(freeze.get(key, "")).strip():
            failures.append(f"frozen_policy:{key}")
    return failures


def _permutation_importance_contract_failures(
    ml_dir: Path,
    *,
    manifest: dict[str, object],
    resolved_config: dict[str, object],
) -> list[str]:
    failures: list[str] = []
    path = ml_dir / "permutation_importance.csv"
    try:
        frame = pd.read_csv(path)
        final_metrics = pd.read_csv(ml_dir / "metrics_summary.csv")
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        return [f"permutation_importance:unreadable:{exc}"]
    required = {
        "feature",
        "importance",
        "importance_std",
        "n_repeats",
        "baseline_metric",
        "baseline_metric_name",
        "score_scale",
        "method",
        "evaluation_scope",
        "baseline_reconciles_with_final_pr_auc",
    }
    if frame.empty or required - set(frame.columns) or len(final_metrics) != 1:
        return ["permutation_importance:incomplete_contract"]
    if set(frame["baseline_metric_name"].astype(str)) != {
        "sklearn_average_precision_score"
    }:
        failures.append("permutation_importance:baseline_metric_name")
    if set(frame["score_scale"].astype(str)) != {
        "frozen_calibrated_probability"
    }:
        failures.append("permutation_importance:score_scale")
    if set(frame["method"].astype(str)) != {
        "repeated_permutation_pr_auc_delta"
    }:
        failures.append("permutation_importance:method")
    if set(frame["evaluation_scope"].astype(str)) != {
        "untouched_final_temporal_interval"
    }:
        failures.append("permutation_importance:evaluation_scope")
    expected_repeats = int(resolved_config.get("permutation_repeats", -1))
    if set(pd.to_numeric(frame["n_repeats"], errors="coerce")) != {
        expected_repeats
    }:
        failures.append("permutation_importance:n_repeats")
    baseline = pd.to_numeric(frame["baseline_metric"], errors="coerce")
    final_pr_auc = float(final_metrics.iloc[0]["pr_auc"])
    if (
        baseline.isna().any()
        or not (baseline == final_pr_auc).all()
        or not frame["baseline_reconciles_with_final_pr_auc"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all()
    ):
        failures.append("permutation_importance:baseline_reconciliation")
    if (
        manifest.get("permutation_importance_sha256") != _sha256(path)
        or manifest.get("permutation_importance_score_scale")
        != "frozen_calibrated_probability"
    ):
        failures.append("permutation_importance:manifest_binding")
    return failures


def _final_category_support_failures(
    ml_dir: Path,
    manifest: dict[str, object],
    final_evidence: dict[str, object],
) -> list[str]:
    failures: list[str] = []
    evidence_path = ml_dir / "final_test_partition_evidence.json"
    metrics_path = ml_dir / "per_mechanism_metrics.csv"
    if manifest.get("final_test_partition_evidence_sha256") != (
        _sha256(evidence_path) if evidence_path.is_file() else None
    ):
        failures.append("manifest:final_partition_evidence_hash")
    if manifest.get("per_mechanism_metrics_sha256") != (
        _sha256(metrics_path) if metrics_path.is_file() else None
    ):
        failures.append("manifest:per_mechanism_metrics_hash")
    try:
        metrics = pd.read_csv(metrics_path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        failures.append("per_mechanism_metrics:unreadable")
        return failures
    required_columns = {
        "label_level",
        "label_source_column",
        "label_value",
        "canonical_taxonomy_member",
        "configured_parent_mechanism",
        "positive_claims",
        "evaluation_scope",
        "used_for_model_selection",
        "status",
        "skip_reason",
        "pr_auc",
        "roc_auc",
        "precision_at_1pct",
        "amount_recovered_at_1pct",
    }
    missing_columns = sorted(required_columns - set(metrics.columns))
    if missing_columns:
        failures.append("per_mechanism_metrics:missing_columns=" + ",".join(missing_columns))
        return failures
    partition = final_evidence.get("partition")
    category_evidence = (
        partition.get("evaluation_category_evidence", {})
        if isinstance(partition, dict)
        else {}
    )
    total_positives = (
        _strict_integer(partition.get("positives")) if isinstance(partition, dict) else None
    )
    canonical = {
        "mechanism": set(CANONICAL_FRAUD_MECHANISMS),
        "subtype": {
            subtype
            for mechanism in CANONICAL_FRAUD_MECHANISMS
            for subtype in CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM[mechanism]
        },
    }
    parents = {
        subtype: mechanism
        for mechanism, subtypes in CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM.items()
        for subtype in subtypes
    }
    preferred_sources = {
        "mechanism": "fraud_type_label",
        "subtype": "fraud_subtype_label",
    }
    for level in ["mechanism", "subtype"]:
        raw_level_evidence = (
            category_evidence.get(level, {})
            if isinstance(category_evidence, dict)
            else {}
        )
        if not isinstance(raw_level_evidence, dict):
            failures.append(f"final_evidence:{level}:missing")
            continue
        sources = raw_level_evidence.get("source_columns")
        counts = raw_level_evidence.get("category_positive_claim_counts")
        if (
            not isinstance(sources, list)
            or preferred_sources[level] not in sources
            or not isinstance(counts, dict)
        ):
            failures.append(f"final_evidence:{level}:source_or_counts")
            continue
        evidence_total = _strict_integer(raw_level_evidence.get("total_positive_claims"))
        evidence_covered = _strict_integer(
            raw_level_evidence.get("positive_claims_with_nonblank_label")
        )
        evidence_missing = _strict_integer(
            raw_level_evidence.get("positive_claims_without_label")
        )
        nonfraud_labeled = _strict_integer(
            raw_level_evidence.get("nonfraud_claims_with_nonblank_label")
        )
        parsed_counts = {
            str(key): _strict_integer(value) for key, value in counts.items()
        }
        if any(
            value is None
            for value in [
                evidence_total,
                evidence_covered,
                evidence_missing,
                nonfraud_labeled,
                *parsed_counts.values(),
            ]
        ):
            failures.append(f"final_evidence:{level}:invalid_counts")
            continue
        normalized_counts = {
            key: int(value) for key, value in parsed_counts.items() if value is not None
        }
        if (
            evidence_total != total_positives
            or evidence_covered != total_positives
            or evidence_missing != 0
            or nonfraud_labeled != 0
            or any(value < 0 for value in normalized_counts.values())
        ):
            failures.append(f"final_evidence:{level}:coverage")
        level_rows = metrics.loc[metrics["label_level"].astype(str).eq(level)].copy()
        label_values = level_rows["label_value"].fillna("").astype(str).str.strip()
        if label_values.duplicated().any() or (label_values == "").any():
            failures.append(f"per_mechanism_metrics:{level}:duplicates_or_blank")
            continue
        expected_values = canonical[level] | set(normalized_counts)
        if set(label_values) != expected_values:
            failures.append(f"per_mechanism_metrics:{level}:category_universe")
        for row in level_rows.itertuples(index=False):
            value = str(getattr(row, "label_value")).strip()
            expected_count = normalized_counts.get(value, 0)
            observed_count = _strict_integer(getattr(row, "positive_claims"))
            source_value = str(getattr(row, "label_source_column", "")).strip()
            row_sources = {token for token in source_value.split("|") if token}
            canonical_flag = _csv_boolean(getattr(row, "canonical_taxonomy_member"))
            used_for_selection = _csv_boolean(getattr(row, "used_for_model_selection"))
            scope = str(getattr(row, "evaluation_scope", ""))
            status = str(getattr(row, "status", ""))
            raw_reason = getattr(row, "skip_reason", "")
            reason = "" if pd.isna(raw_reason) else str(raw_reason).strip()
            parent = str(getattr(row, "configured_parent_mechanism", ""))
            row_ok = all(
                [
                    observed_count == expected_count,
                    bool(row_sources),
                    row_sources.issubset(set(str(source) for source in sources)),
                    preferred_sources[level] in row_sources,
                    canonical_flag is (value in canonical[level]),
                    used_for_selection is False,
                    scope == "untouched_final_temporal_interval",
                    level != "subtype" or parent == parents.get(value, ""),
                ]
            )
            if expected_count > 0:
                metric_values = pd.to_numeric(
                    pd.Series(
                        [
                            getattr(row, "pr_auc"),
                            getattr(row, "roc_auc"),
                            getattr(row, "precision_at_1pct"),
                            getattr(row, "amount_recovered_at_1pct"),
                        ]
                    ),
                    errors="coerce",
                )
                metric_numbers = [float(metric) for metric in metric_values]
                row_ok = (
                    row_ok
                    and status == "RUN"
                    and reason == ""
                    and all(math.isfinite(metric) for metric in metric_numbers)
                    and all(0.0 <= metric <= 1.0 for metric in metric_numbers[:3])
                    and metric_numbers[3] >= 0.0
                )
            else:
                empty_metrics = all(
                    pd.isna(getattr(row, column))
                    for column in [
                        "pr_auc",
                        "roc_auc",
                        "precision_at_1pct",
                        "amount_recovered_at_1pct",
                    ]
                )
                row_ok = (
                    row_ok
                    and status == "NO_FINAL_SUPPORT"
                    and reason
                    == "zero_positive_claims_for_category_in_opened_final_interval"
                    and empty_metrics
                )
            if not row_ok:
                failures.append(f"per_mechanism_metrics:{level}:{value}:reconciliation")
    return failures


def _ml_artifact_checks(
    ml_dir: Path,
    checks: list[dict[str, object]],
    mode: str,
    *,
    run_dir: Path | None = None,
    source_evidence_root: Path | None = None,
) -> None:
    manifest_path = ml_dir / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if manifest.get("protocol_version") == "v12_frozen_temporal":
        required = [
            "metrics_summary.csv",
            "model_comparison.csv",
            "top_k_metrics.csv",
            "fold_metrics.csv",
            "inner_cv_trials.csv",
            "final_model_inner_cv_trials.csv",
            "outer_fold_predictions.csv",
            "nested_cv_summary.csv",
            "bootstrap_confidence_intervals.csv",
            "statistical_tests.csv",
            "ablation_metrics.csv",
            "permutation_importance.csv",
            "split_manifest.json",
            "entity_overlap_audit.csv",
            "fold_assignment.csv",
            "frozen_policy.json",
            "frozen_model.pkl",
            "frozen_calibrator.pkl",
            "frozen_feature_list.json",
            "final_feature_contract_audit.json",
            "model_categorical_value_provenance.csv",
            "clean_vs_injected_categorical_vocabulary.csv",
            "fraud_created_model_value_audit.csv",
            "fitted_transformed_feature_audit.csv",
            "fitted_transformed_feature_contract.json",
            "resolved_ml_config.json",
            "frozen_amount_blind_model.pkl",
            "frozen_amount_blind_calibrator.pkl",
            "frozen_amount_blind_feature_list.json",
            "final_test_access.json",
            "final_test_partition_evidence.json",
            "calibration_fit_scores.csv",
            "calibration_threshold_candidates.csv",
            "per_mechanism_metrics.csv",
            "amount_blind_metrics.csv",
            "amount_matched_metrics.csv",
            "simple_rule_comparator.json",
            "challenge_unseen_fraud_type.csv",
            "challenge_shifted_distribution.csv",
        ]
        missing = [name for name in required if not (ml_dir / name).exists()]
        checks.append(_check(f"ml_required_artifacts:{ml_dir.name}", not missing, len(missing), "high", details=",".join(missing)))
        freeze_path = ml_dir / "frozen_policy.json"
        freeze = _read_json_mapping(freeze_path)
        split_path = ml_dir / "split_manifest.json"
        split = _read_json_mapping(split_path)
        access_path = ml_dir / "final_test_access.json"
        access = _read_json_mapping(access_path)
        access_ok = all(
            [
                int(access.get("access_count", -1)) == 1,
                int(access.get("access_limit", -1)) == 1,
                access.get("status") == "FINAL_TEST_EVALUATED_ONCE",
                int(manifest.get("final_test_access_count", -1)) == 1,
            ]
        )
        checks.append(
            _check(
                f"ml_final_test_access_once:{ml_dir.name}",
                access_ok,
                0 if access_ok else 1,
                "critical",
            )
        )
        invariants = split.get("invariants", {}) if isinstance(split, dict) else {}
        sealed = all(
            invariants.get(key) is False
            for key in [
                "final_test_used_for_selection",
                "final_test_used_for_calibration",
                "final_test_used_for_thresholding",
            ]
        )
        checks.append(_check(f"ml_final_test_sealed_for_development:{ml_dir.name}", sealed, 0 if sealed else 1, "critical"))

        feature_mart_path = _resolve_feature_mart_path(
            ml_dir,
            freeze,
            source_evidence_root=source_evidence_root,
        )
        artifact_bindings: dict[str, Path | None] = {
            "feature_mart_sha256": feature_mart_path,
            "split_manifest_sha256": split_path,
            "resolved_ml_config_sha256": ml_dir / "resolved_ml_config.json",
            "fold_metrics_sha256": ml_dir / "fold_metrics.csv",
            "inner_cv_trials_sha256": ml_dir / "inner_cv_trials.csv",
            "final_model_inner_cv_trials_sha256": ml_dir
            / "final_model_inner_cv_trials.csv",
            "nested_cv_summary_sha256": ml_dir / "nested_cv_summary.csv",
            "frozen_model_sha256": ml_dir / "frozen_model.pkl",
            "frozen_calibrator_sha256": ml_dir / "frozen_calibrator.pkl",
            "frozen_feature_list_sha256": ml_dir / "frozen_feature_list.json",
            "final_feature_contract_sha256": ml_dir
            / "final_feature_contract_audit.json",
            "model_categorical_value_provenance_sha256": ml_dir
            / "model_categorical_value_provenance.csv",
            "clean_vs_injected_categorical_vocabulary_sha256": ml_dir
            / "clean_vs_injected_categorical_vocabulary.csv",
            "fraud_created_model_value_audit_sha256": ml_dir
            / "fraud_created_model_value_audit.csv",
            "episode_semantics_remediation_audit_sha256": ml_dir
            / "episode_semantics_remediation_audit.csv",
            "episode_semantics_remediation_summary_sha256": ml_dir
            / "episode_semantics_remediation_summary.json",
            "fitted_transformed_feature_audit_sha256": ml_dir
            / "fitted_transformed_feature_audit.csv",
            "fitted_transformed_feature_contract_sha256": ml_dir
            / "fitted_transformed_feature_contract.json",
            "ablation_metrics_sha256": ml_dir / "ablation_metrics.csv",
            "amount_blind_model_sha256": ml_dir / "frozen_amount_blind_model.pkl",
            "amount_blind_calibrator_sha256": ml_dir / "frozen_amount_blind_calibrator.pkl",
            "amount_blind_feature_list_sha256": ml_dir / "frozen_amount_blind_feature_list.json",
            "calibration_fit_scores_sha256": ml_dir / "calibration_fit_scores.csv",
            "threshold_fit_candidates_sha256": ml_dir / "calibration_threshold_candidates.csv",
            "simple_comparator_specification_sha256": ml_dir / "simple_rule_comparator.json",
            "unseen_fraud_type_challenge_sha256": ml_dir / "challenge_unseen_fraud_type.csv",
            "shifted_distribution_challenge_sha256": ml_dir / "challenge_shifted_distribution.csv",
        }
        frozen_hash_failures = _declared_hash_failures(freeze, artifact_bindings)
        manifest_freeze_ok = (
            freeze_path.exists()
            and manifest.get("freeze_sha256") == _sha256(freeze_path)
        )
        manifest_feature_ok = (
            feature_mart_path is not None
            and feature_mart_path.exists()
            and manifest.get("feature_mart_hash") == _sha256(feature_mart_path)
        )
        checks.append(
            _check(
                f"ml_frozen_artifact_hashes:{ml_dir.name}",
                not frozen_hash_failures and manifest_freeze_ok and manifest_feature_ok,
                len(frozen_hash_failures) + int(not manifest_freeze_ok) + int(not manifest_feature_ok),
                "critical",
                details=";".join(frozen_hash_failures),
            )
        )
        exact_ablation_failures = _exact_frozen_ablation_failures(
            ml_dir,
            freeze,
            manifest,
        )
        checks.append(
            _check(
                f"ml_ablation_exact_frozen_schema:{ml_dir.name}",
                not exact_ablation_failures,
                len(exact_ablation_failures),
                "critical",
                details=";".join(exact_ablation_failures),
            )
        )

        input_fingerprints = freeze.get("input_fingerprints", {})
        input_hash_ok = (
            isinstance(input_fingerprints, dict)
            and freeze.get("input_fingerprint_sha256")
            == _canonical_payload_sha256(input_fingerprints)
        )
        overlapping_hashes_ok = isinstance(input_fingerprints, dict) and all(
            freeze.get(key) == value
            for key, value in input_fingerprints.items()
            if key in freeze
        )
        code_settings_ok = isinstance(input_fingerprints, dict) and all(
            [
                input_fingerprints.get("evaluation_code_sha256")
                == _canonical_payload_sha256(freeze.get("frozen_evaluation_code_sha256", {})),
                input_fingerprints.get("evaluation_settings_sha256")
                == _canonical_payload_sha256(freeze.get("frozen_evaluation_settings", {})),
            ]
        )
        checks.append(
            _check(
                f"ml_frozen_input_fingerprint_recomputes:{ml_dir.name}",
                input_hash_ok and overlapping_hashes_ok and code_settings_ok,
                0 if input_hash_ok and overlapping_hashes_ok and code_settings_ok else 1,
                "critical",
            )
        )

        resolved_config_path = ml_dir / "resolved_ml_config.json"
        resolved_config = _read_json_mapping(resolved_config_path)
        config_semantics_ok = bool(resolved_config) and resolved_config == freeze.get("resolved_ml_config")
        try:
            resolved_config_object = MLConfig.from_dict(resolved_config)
            config_semantics_ok = config_semantics_ok and resolved_config_object.to_dict() == resolved_config
        except (TypeError, ValueError):
            config_semantics_ok = False
        checks.append(
            _check(
                f"ml_resolved_config_hash_and_semantics:{ml_dir.name}",
                config_semantics_ok,
                0 if config_semantics_ok else 1,
                "critical",
            )
        )
        metric_contract_failures = _selection_metric_contract_failures(
            ml_dir,
            freeze=freeze,
            manifest=manifest,
            resolved_config=resolved_config,
        )
        checks.append(
            _check(
                f"ml_selection_metric_name_unit_exact:{ml_dir.name}",
                not metric_contract_failures,
                len(metric_contract_failures),
                "critical",
                details=";".join(metric_contract_failures),
            )
        )
        permutation_failures = _permutation_importance_contract_failures(
            ml_dir,
            manifest=manifest,
            resolved_config=resolved_config,
        )
        checks.append(
            _check(
                f"ml_permutation_importance_scope_reconciles:{ml_dir.name}",
                not permutation_failures,
                len(permutation_failures),
                "critical",
                details=";".join(permutation_failures),
            )
        )
        fitted_feature_failures = _fitted_feature_contract_failures(
            ml_dir,
            freeze=freeze,
        )
        checks.append(
            _check(
                f"ml_fitted_feature_value_contract:{ml_dir.name}",
                not fitted_feature_failures,
                len(fitted_feature_failures),
                "critical",
                details=";".join(fitted_feature_failures),
            )
        )

        access_hash_ok = all(
            [
                access.get("freeze_sha256") == (_sha256(freeze_path) if freeze_path.exists() else None),
                access.get("feature_mart_sha256") == freeze.get("feature_mart_sha256"),
                access.get("final_feature_contract_sha256")
                == freeze.get("final_feature_contract_sha256"),
                access.get("episode_semantics_remediation_audit_sha256")
                == freeze.get(
                    "episode_semantics_remediation_audit_sha256"
                ),
                access.get("episode_semantics_remediation_summary_sha256")
                == freeze.get(
                    "episode_semantics_remediation_summary_sha256"
                ),
                access.get("fitted_transformed_feature_audit_sha256")
                == freeze.get("fitted_transformed_feature_audit_sha256"),
                access.get("fitted_transformed_feature_contract_sha256")
                == freeze.get("fitted_transformed_feature_contract_sha256"),
                access.get("split_manifest_sha256") == freeze.get("split_manifest_sha256"),
                access.get("resolved_ml_config_sha256") == freeze.get("resolved_ml_config_sha256"),
                access.get("input_fingerprint_sha256") == freeze.get("input_fingerprint_sha256"),
                manifest.get("final_test_access_sha256") == (_sha256(access_path) if access_path.exists() else None),
            ]
        )
        access_timing_ok = _valid_final_access_timing(access, freeze)
        ledger_path = _resolve_durable_ledger_path(ml_dir, manifest, access, source_evidence_root)
        ledger = _read_json_mapping(ledger_path) if ledger_path is not None else {}
        ledger_ok = all(
            [
                ledger_path is not None,
                ledger == access,
                manifest.get("durable_final_test_ledger_sha256")
                == (_sha256(ledger_path) if ledger_path is not None and ledger_path.exists() else None),
            ]
        )
        checks.append(
            _check(
                f"ml_final_access_hash_timing_and_durable_ledger:{ml_dir.name}",
                access_hash_ok and access_timing_ok and ledger_ok,
                0 if access_hash_ok and access_timing_ok and ledger_ok else 1,
                "critical",
            )
        )

        final_evidence = _read_json_mapping(ml_dir / "final_test_partition_evidence.json")
        final_partition = final_evidence.get("partition", {})
        sealed_final_partition = (
            split.get("partitions", {}).get("final_test", {})
            if isinstance(split.get("partitions"), dict)
            else {}
        )
        final_rows = _strict_integer(final_partition.get("rows"))
        final_positives = _strict_integer(final_partition.get("positives"))
        frozen_final_rows = _strict_integer(freeze.get("final_test_rows"))
        try:
            final_prevalence = float(final_partition.get("prevalence", float("nan")))
        except (TypeError, ValueError):
            final_prevalence = float("nan")
        partition_identity_ok = all(
            final_partition.get(key) == sealed_final_partition.get(key)
            for key in ["rows", "date_min", "date_max", "id_sha256"]
        )
        prevalence_ok = all(
            [
                final_rows is not None and final_rows > 0,
                final_positives is not None,
                final_rows is not None
                and final_positives is not None
                and 0 <= final_positives <= final_rows,
                math.isfinite(final_prevalence),
                math.isclose(
                    final_prevalence,
                    final_positives / final_rows
                    if final_rows is not None
                    and final_positives is not None
                    and final_rows > 0
                    else float("nan"),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ),
            ]
        )
        final_partition_ok = all(
            [
                final_evidence.get("protocol_version") == "v12_frozen_temporal",
                final_evidence.get("opened_after_frozen_policy") is True,
                isinstance(final_partition, dict),
                final_rows is not None and final_rows == frozen_final_rows,
                final_partition.get("label_status") == "AVAILABLE",
                sealed_final_partition.get("label_status")
                == "SEALED_UNTIL_FINAL_TEST_ACCESS",
                partition_identity_ok,
                prevalence_ok,
            ]
        )
        checks.append(
            _check(
                f"ml_final_partition_evidence_matches_freeze:{ml_dir.name}",
                final_partition_ok,
                0 if final_partition_ok else 1,
                "critical",
            )
        )
        category_support_failures = _final_category_support_failures(
            ml_dir,
            manifest,
            final_evidence,
        )
        checks.append(
            _check(
                f"ml_final_category_support_reconciles:{ml_dir.name}",
                not category_support_failures,
                len(category_support_failures),
                "critical",
                details=";".join(category_support_failures),
            )
        )

        eligibility = freeze.get("eligibility_gates", {}) if isinstance(freeze, dict) else {}
        full_gate = eligibility.get("full_generated_dataset", {}) if isinstance(eligibility, dict) else {}
        development_gate = eligibility.get("development_partition", {}) if isinstance(eligibility, dict) else {}
        eligibility_scope_ok = all(
            [
                full_gate.get("enforced_upstream_by") == "FraudInjectionEngine",
                full_gate.get("rechecked_in_ml") is False,
                development_gate.get("scope") == "model_selection_development_partition",
                development_gate.get("labels_examined_scope") == "development_partition_only",
                development_gate.get("full_frame_labels_examined") is False,
                development_gate.get("final_test_labels_examined") is False,
                development_gate.get("status") == "PASS",
                manifest.get("eligibility_gates") == eligibility,
            ]
        )
        checks.append(
            _check(
                f"ml_eligibility_gate_scope_and_provenance:{ml_dir.name}",
                eligibility_scope_ok,
                0 if eligibility_scope_ok else 1,
                "critical",
                details=(
                    "full-dataset fraud gates must remain upstream; only model-selection "
                    "development labels may be used by the ML eligibility gate"
                ),
            )
        )
        if run_dir is not None or source_evidence_root is not None:
            evidence_root = source_evidence_root or run_dir or ml_dir
            upstream = _read_json_mapping(evidence_root / "upstream_fraud_gate.json")
            configured = upstream.get("configured", {}) if isinstance(upstream, dict) else {}
            upstream_link_ok = all(
                [
                    upstream.get("status") == "PASS",
                    int(full_gate.get("minimum_total_fraud_labels", -1))
                    == int(configured.get("minimum_total_fraud_labels", -2)),
                    int(full_gate.get("minimum_fraud_labels_per_configured_mechanism", -1))
                    == int(configured.get("minimum_fraud_labels_per_configured_mechanism", -2)),
                    bool(upstream.get("artifacts")),
                ]
            )
            checks.append(
                _check(
                    f"ml_upstream_fraud_gate_bound_to_actual_evidence:{ml_dir.name}",
                    upstream_link_ok,
                    0 if upstream_link_ok else 1,
                    "critical",
                )
            )
        return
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


def _write_dataset_card(
    run_dir: Path,
    report: dict[str, object],
    *,
    source_evidence_root: Path,
    mode: str,
) -> None:
    table_names = [
        "patients",
        "providers",
        "episodes",
        "claims",
        "claim_diagnoses",
        "claim_procedures",
        "claim_drugs",
        "claim_dpc",
    ]

    def scoped_counts(scope: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for name in table_names:
            candidates = (
                [f"{scope}/{name}.csv"]
                if scope
                else [f"clean/{name}.csv", f"{name}.csv"]
            )
            path = _first_existing(source_evidence_root, candidates)
            if path is not None:
                with path.open("rb") as handle:
                    counts[name] = max(sum(1 for _ in handle) - 1, 0)
        return counts

    clean_counts = scoped_counts("")
    injected_counts = scoped_counts("fraud_injected")
    counts = injected_counts or clean_counts
    labels_path = _first_existing(
        source_evidence_root,
        ["fraud_injected/fraud_labels.csv", "fraud_labels.csv"],
    )
    fraud_counts = {}
    if labels_path is not None:
        labels = pd.read_csv(labels_path)
        fraud_counts = {str(k): int(v) for k, v in labels.get("fraud_type", pd.Series(dtype=str)).value_counts().items()}
    if mode == "manuscript" and report.get("readiness_status") == "PASS":
        missing_clean = sorted(set(table_names) - set(clean_counts))
        missing_injected = sorted(set(table_names) - set(injected_counts))
        if missing_clean or missing_injected or not fraud_counts:
            raise ValueError(
                "Manuscript dataset card requires nonempty source-bound clean/injected inventories "
                f"and fraud labels: missing_clean={missing_clean}, "
                f"missing_injected={missing_injected}, fraud_types={sorted(fraud_counts)}"
            )
    manifest_path = source_evidence_root / "manifest.json"
    card = {
        "schema_version": "dataset-card-v12",
        "dataset_purpose": "Synthetic Japanese medical claims anti-fraud benchmarking.",
        "generation_date": pd.Timestamp.utcnow().isoformat(),
        "synthetic_schema_row_counts": counts,
        "synthetic_schema_row_count_scope": (
            "fraud_injected_modeled_dataset" if injected_counts else "clean_dataset"
        ),
        "clean_schema_row_counts": clean_counts,
        "injected_schema_row_counts": injected_counts,
        "fraud_type_counts": fraud_counts,
        "source_evidence_root": str(source_evidence_root.resolve()),
        "source_manifest_sha256": _sha256(manifest_path) if manifest_path.is_file() else "",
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
        "## Clean and injected scopes",
        f"- clean claims: {clean_counts.get('claims', 'not available')}",
        f"- injected claims: {injected_counts.get('claims', 'not available')}",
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
