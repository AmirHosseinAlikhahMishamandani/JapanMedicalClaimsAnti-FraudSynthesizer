"""Aggregate independent full-pipeline seed results without silent exclusion."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


class IncompleteSeedSetError(RuntimeError):
    """Raised after writing an incomplete audit when five valid seeds are absent."""


def aggregate_primary_seed_results(
    scenario_dirs: list[str | Path],
    output_dir: str | Path,
    *,
    required_seed_count: int = 5,
    require_readiness_pass: bool = True,
) -> dict[str, object]:
    """Write per-seed and aggregate metrics for independent pipeline seeds."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_rows: list[dict[str, object]] = []
    mechanism_frames: list[pd.DataFrame] = []
    fraud_mechanism_frames: list[pd.DataFrame] = []
    fraud_subtype_frames: list[pd.DataFrame] = []
    fidelity_frames: list[pd.DataFrame] = []
    exclusions: list[dict[str, object]] = []
    seen_seeds: set[int] = set()
    seen_scenario_ids: set[str] = set()
    for raw_directory in scenario_dirs:
        directory = Path(raw_directory)
        try:
            row, mechanisms, fraud_mechanisms, fraud_subtypes, fidelity_values = _read_seed(
                directory,
                require_readiness_pass=require_readiness_pass,
            )
            seed = int(row["seed"])
            scenario_id = str(row["scenario_id"])
            duplicate_reasons = []
            if seed in seen_seeds:
                duplicate_reasons.append(f"generation seed {seed} is duplicated")
            if scenario_id in seen_scenario_ids:
                duplicate_reasons.append(f"scenario_id {scenario_id!r} is duplicated")
            if duplicate_reasons:
                exclusions.append(
                    {
                        "scenario_dir": str(directory),
                        "status": "EXCLUDED_NONINDEPENDENT_DUPLICATE",
                        "reason_type": "DuplicateIndependentSeed",
                        "scientific_reason": "; ".join(duplicate_reasons),
                    }
                )
                continue
            seen_seeds.add(seed)
            seen_scenario_ids.add(scenario_id)
            seed_rows.append(row)
            fidelity_frames.append(fidelity_values)
            if not mechanisms.empty:
                mechanisms.insert(0, "scenario_id", row["scenario_id"])
                mechanisms.insert(1, "seed", row["seed"])
                mechanism_frames.append(mechanisms)
            for frame, destination in [
                (fraud_mechanisms, fraud_mechanism_frames),
                (fraud_subtypes, fraud_subtype_frames),
            ]:
                if not frame.empty:
                    frame.insert(0, "scenario_id", row["scenario_id"])
                    frame.insert(1, "seed", row["seed"])
                    destination.append(frame)
        except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
            exclusions.append(
                {
                    "scenario_dir": str(directory),
                    "status": "EXCLUDED_INVALID_OR_INCOMPLETE",
                    "reason_type": type(exc).__name__,
                    "scientific_reason": str(exc),
                }
            )

    seed_values = pd.DataFrame(seed_rows)
    seed_values.to_csv(output_dir / "multi_seed_values.csv", index=False)
    pd.DataFrame(exclusions).to_csv(output_dir / "multi_seed_exclusions.csv", index=False)
    summary = _numeric_summary(seed_values)
    summary.to_csv(output_dir / "multi_seed_summary.csv", index=False)
    mechanisms = pd.concat(mechanism_frames, ignore_index=True, sort=False) if mechanism_frames else pd.DataFrame()
    mechanisms.to_csv(output_dir / "multi_seed_per_mechanism_values.csv", index=False)
    mechanism_summary = _mechanism_summary(mechanisms)
    mechanism_summary.to_csv(output_dir / "multi_seed_per_mechanism_summary.csv", index=False)
    fraud_mechanisms = (
        pd.concat(fraud_mechanism_frames, ignore_index=True, sort=False)
        if fraud_mechanism_frames
        else pd.DataFrame()
    )
    fraud_mechanisms.to_csv(output_dir / "multi_seed_fraud_mechanism_values.csv", index=False)
    _fraud_accounting_summary(fraud_mechanisms, "fraud_mechanism").to_csv(
        output_dir / "multi_seed_fraud_mechanism_summary.csv",
        index=False,
    )
    fraud_subtypes = (
        pd.concat(fraud_subtype_frames, ignore_index=True, sort=False)
        if fraud_subtype_frames
        else pd.DataFrame()
    )
    fraud_subtypes.to_csv(output_dir / "multi_seed_fraud_subtype_values.csv", index=False)
    _fraud_accounting_summary(fraud_subtypes, "fraud_subtype").to_csv(
        output_dir / "multi_seed_fraud_subtype_summary.csv",
        index=False,
    )
    fidelity_values = (
        pd.concat(fidelity_frames, ignore_index=True, sort=False)
        if fidelity_frames
        else pd.DataFrame()
    )
    fidelity_values.to_csv(output_dir / "multi_seed_fidelity_values.csv", index=False)
    _fidelity_summary(fidelity_values).to_csv(
        output_dir / "multi_seed_fidelity_summary.csv",
        index=False,
    )
    complete = len(seed_values) == int(required_seed_count) and len(exclusions) == 0
    manifest = {
        "schema_version": "multi-seed-aggregate-v3",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "required_seed_count": int(required_seed_count),
        "included_seed_count": int(len(seed_values)),
        "excluded_seed_count": int(len(exclusions)),
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "aggregation_statistics": ["mean", "sample_standard_deviation", "minimum", "maximum", "median"],
        "independent_generation_seeds": sorted(pd.to_numeric(seed_values.get("seed", pd.Series(dtype=int)), errors="coerce").dropna().astype(int).tolist()),
        "source_scenario_completion_sha256": {
            str(row["scenario_id"]): str(row["scenario_completion_sha256"])
            for row in seed_rows
        },
        "source_fidelity_report_sha256": _source_fidelity_hashes(fidelity_values),
        "model_bootstrap_substituted_for_generation_seeds": False,
        "artifact_sha256": {
            name: _sha256(output_dir / name)
            for name in [
                "multi_seed_values.csv",
                "multi_seed_summary.csv",
                "multi_seed_exclusions.csv",
                "multi_seed_per_mechanism_values.csv",
                "multi_seed_per_mechanism_summary.csv",
                "multi_seed_fraud_mechanism_values.csv",
                "multi_seed_fraud_mechanism_summary.csv",
                "multi_seed_fraud_subtype_values.csv",
                "multi_seed_fraud_subtype_summary.csv",
                "multi_seed_fidelity_values.csv",
                "multi_seed_fidelity_summary.csv",
            ]
        },
    }
    _write_json_atomic(output_dir / "multi_seed_manifest.json", manifest)
    if not complete:
        raise IncompleteSeedSetError(
            f"Required {required_seed_count} complete primary seeds; included {len(seed_values)} and excluded {len(exclusions)}."
        )
    return manifest


def validate_aggregate_source_hashes(
    manifest: dict[str, object],
    scenario_dirs: list[str | Path],
) -> dict[str, str]:
    """Fail closed when a reusable aggregate no longer matches its seed inputs."""

    declared = manifest.get("source_scenario_completion_sha256", {})
    if not isinstance(declared, dict) or not declared:
        raise ValueError("Aggregate manifest lacks source scenario completion hashes")
    current: dict[str, str] = {}
    for raw_directory in scenario_dirs:
        directory = Path(raw_directory)
        scenario_manifest = _read_json_required(directory / "scenario_manifest.json")
        scenario = scenario_manifest.get("scenario", {})
        if not isinstance(scenario, dict):
            raise ValueError(f"Invalid scenario manifest: {directory}")
        scenario_id = str(scenario.get("scenario_id", directory.name))
        completion_path = directory / "scenario_completion.json"
        _validate_completion_evidence(directory, _read_json_required(completion_path))
        current[scenario_id] = _sha256(completion_path)
    normalized_declared = {str(key): str(value) for key, value in declared.items()}
    if current != normalized_declared:
        raise ValueError(
            "Aggregate source hashes are stale or incomplete: "
            f"declared={normalized_declared}, current={current}"
        )
    return current


def validate_aggregate_artifacts(
    manifest: dict[str, object],
    aggregate_dir: str | Path,
) -> dict[str, str]:
    """Recompute every aggregate payload checksum declared by its manifest."""

    aggregate_dir = Path(aggregate_dir)
    declared = manifest.get("artifact_sha256", {})
    if not isinstance(declared, dict) or not declared:
        raise ValueError("Aggregate manifest lacks artifact checksums")
    current: dict[str, str] = {}
    for raw_name, raw_hash in declared.items():
        name = str(raw_name)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe aggregate artifact path: {name}")
        path = aggregate_dir / relative
        if not path.is_file():
            raise FileNotFoundError(str(path))
        current[name] = _sha256(path)
        if current[name] != str(raw_hash):
            raise ValueError(f"Aggregate artifact checksum mismatch: {name}")
    return current


def _read_seed(
    directory: Path,
    *,
    require_readiness_pass: bool,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    completion_path = directory / "scenario_completion.json"
    completion = _read_json_required(completion_path)
    if completion.get("status") != "COMPLETE":
        raise ValueError("scenario_completion.json does not report COMPLETE")
    _validate_completion_evidence(directory, completion)
    scenario_manifest = _read_json_required(directory / "scenario_manifest.json")
    scenario = scenario_manifest.get("scenario", {})
    scenario_id = str(scenario.get("scenario_id", directory.name))
    seed = int(scenario["seed"])
    model_dir = directory / "model"
    generation_dir = directory / "generate"
    access = _read_json_required(model_dir / "final_test_access.json")
    if int(access.get("access_count", -1)) != 1:
        raise ValueError("final-test evaluation count is not exactly one")
    if int(access.get("access_limit", -1)) != 1:
        raise ValueError("final-test access limit is not exactly one")
    if access.get("status") != "FINAL_TEST_EVALUATED_ONCE":
        raise ValueError(f"final-test access status is {access.get('status')!r}")
    if not str(access.get("evaluation_completed_at", "")):
        raise ValueError("final-test access evidence lacks evaluation_completed_at")
    experiment_manifest = _read_json_required(model_dir / "experiment_manifest.json")
    access_path = model_dir / "final_test_access.json"
    durable_ledger_path = directory / "checkpoints" / "final_test_access.json"
    durable_access = _read_json_required(durable_ledger_path)
    if durable_access != access:
        raise ValueError("durable final-test ledger and published access mirror differ")
    if _sha256(access_path) != str(experiment_manifest.get("final_test_access_sha256", "")):
        raise ValueError("experiment manifest does not bind the final-test access mirror")
    if _sha256(durable_ledger_path) != str(
        experiment_manifest.get("durable_final_test_ledger_sha256", "")
    ):
        raise ValueError("experiment manifest does not bind the durable final-test ledger")
    if require_readiness_pass:
        readiness_path = next(
            (path for path in [directory / "readiness" / "readiness_report.json", generation_dir / "readiness_report.json"] if path.exists()),
            None,
        )
        if readiness_path is None:
            raise FileNotFoundError("readiness report is missing")
        readiness = _read_json_required(readiness_path)
        status = readiness.get("readiness_status", readiness.get("status"))
        if status != "PASS":
            raise ValueError(f"readiness gate status is {status!r}, not PASS")

    metrics_frame = pd.read_csv(model_dir / "metrics_summary.csv")
    required_metrics = ["pr_auc", "roc_auc", "brier_score", "ece"]
    if len(metrics_frame) != 1 or not set(required_metrics).issubset(metrics_frame.columns):
        raise ValueError("metrics_summary.csv must contain exactly one selected-model row with all required metrics")
    metrics = metrics_frame.iloc[0]
    for metric in required_metrics:
        _finite_float(metrics[metric], f"metrics_summary.{metric}")

    topk = pd.read_csv(model_dir / "top_k_metrics.csv")
    required_topk = {
        "k",
        "precision_at_k",
        "recall_at_k",
        "fraud_amount_recovered_at_k",
    }
    if topk.empty or not required_topk.issubset(topk.columns):
        raise ValueError("top_k_metrics.csv is empty or lacks required columns")
    k_values = pd.to_numeric(topk["k"], errors="coerce")
    one_percent = topk.loc[np.isclose(k_values, 0.01, rtol=0.0, atol=1e-12)]
    if len(one_percent) != 1:
        raise ValueError("top_k_metrics.csv must contain exactly one k=0.01 row")
    topk_row = one_percent.iloc[0]
    for metric in ["precision_at_k", "recall_at_k", "fraud_amount_recovered_at_k"]:
        _finite_float(topk_row[metric], f"top_k_metrics.{metric}")
    performance = _read_json_required(generation_dir / "performance_report.json")
    manifest = _read_json_required(generation_dir / "manifest.json")
    scale = _validate_scale(manifest, scenario)
    reconciliation = _read_reconciliation(generation_dir)
    _validate_reconciliation(manifest, scenario, reconciliation)
    fidelity, fidelity_values = _read_scoped_fidelity(
        generation_dir,
        scenario_id=scenario_id,
        seed=seed,
    )
    orchestration_measurements = _orchestration_measurements(directory, scenario_manifest)
    row: dict[str, object] = {
        "scenario_id": scenario_id,
        "seed": seed,
        "requested_mutation_event_rate": float(scenario.get("requested_mutation_event_rate", np.nan)),
        "clean_claim_count": _manifest_claim_count(manifest, "table_rows"),
        "final_claim_count": _manifest_claim_count(manifest, "target_table_rows"),
        "generation_pipeline_runtime_seconds": _finite_float(
            performance.get("total_runtime_seconds", np.nan),
            "performance_report.total_runtime_seconds",
        ),
        "process_lifetime_peak_memory_mb": _finite_float(
            completion.get("process_lifetime_peak_memory_mb", np.nan),
            "scenario_completion.process_lifetime_peak_memory_mb",
        ),
        "performance_measurement_scope": str(
            performance.get("measurement_scope", "generation pipeline only")
        ),
        "peak_memory_measurement_scope": str(completion.get("peak_memory_measurement_scope", "")),
        "pr_auc": float(metrics["pr_auc"]),
        "roc_auc": float(metrics["roc_auc"]),
        "brier_score": float(metrics["brier_score"]),
        "ece": float(metrics["ece"]),
        "precision_at_1pct": float(topk_row["precision_at_k"]),
        "recall_at_1pct": float(topk_row["recall_at_k"]),
        "fraud_amount_recovered_at_1pct": float(topk_row["fraud_amount_recovered_at_k"]),
        "final_test_access_count": int(access["access_count"]),
        "scenario_completion_sha256": _sha256(completion_path),
        **scale,
        **orchestration_measurements,
        **reconciliation,
        **fidelity,
    }
    mechanisms_path = model_dir / "per_mechanism_metrics.csv"
    if not mechanisms_path.exists():
        raise FileNotFoundError(str(mechanisms_path))
    mechanisms = pd.read_csv(mechanisms_path)
    if mechanisms.empty or not {"label_value", "status"}.issubset(mechanisms.columns):
        raise ValueError("per_mechanism_metrics.csv is empty or lacks label_value/status")
    fraud_mechanisms = _read_fraud_accounting(
        generation_dir,
        "fraud_mechanism_reconciliation.csv",
        "fraud_mechanism",
        required=scenario_manifest.get("schema_version") == "revision-orchestration-v2",
    )
    fraud_subtypes = _read_fraud_accounting(
        generation_dir,
        "fraud_subtype_reconciliation.csv",
        "fraud_subtype",
        required=scenario_manifest.get("schema_version") == "revision-orchestration-v2",
    )
    _validate_mechanism_taxonomy(mechanisms, fraud_mechanisms, fraud_subtypes)
    return row, mechanisms, fraud_mechanisms, fraud_subtypes, fidelity_values


def _read_reconciliation(generation_dir: Path) -> dict[str, object]:
    json_candidates = [
        generation_dir / "fraud_injected" / "fraud_prevalence_reconciliation.json",
        generation_dir / "fraud_prevalence_reconciliation.json",
    ]
    json_path = next((candidate for candidate in json_candidates if candidate.exists()), None)
    if json_path is not None:
        payload = _read_json_required(json_path)
        scalar_fields = [
            "target_requested_mutation_event_rate",
            "requested_mutation_event_count",
            "requested_mutation_event_denominator",
            "planned_mutation_event_count",
            "successful_mutation_event_count",
            "unique_affected_clean_claim_count",
            "inserted_claim_count",
            "clean_claim_count",
            "final_claim_count",
            "final_unique_labeled_claim_count",
            "label_row_count",
            "affected_provider_count",
            "final_provider_count",
            "mutation_audit_row_count",
        ]
        rate_fields = [
            "requested_mutation_event_rate",
            "successful_mutation_event_rate",
            "final_unique_labeled_claim_prevalence",
            "label_row_rate",
            "inserted_claim_prevalence",
            "provider_level_prevalence",
        ]
        result: dict[str, object] = {
            name: payload[name] for name in scalar_fields if name in payload
        }
        for name in rate_fields:
            if name in payload:
                result[name] = _reconciliation_rate_value(payload[name], name)
        if not result:
            raise ValueError("fraud prevalence reconciliation JSON has no recognized fields")
        return result

    candidates = [
        generation_dir / "fraud_injected" / "fraud_prevalence_reconciliation.csv",
        generation_dir / "fraud_injected" / "fraud_reconciliation.csv",
        generation_dir / "fraud_prevalence_reconciliation.csv",
        generation_dir / "fraud_reconciliation.csv",
    ]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        raise FileNotFoundError("fraud prevalence reconciliation artifact is missing")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("fraud prevalence reconciliation artifact is empty")
    if len(frame) == 1:
        row = frame.iloc[0]
        keep = [
            "requested_mutation_event_count",
            "successful_mutation_event_count",
            "unique_affected_clean_claims",
            "inserted_claims",
            "final_unique_labeled_claim_prevalence",
            "label_row_rate",
            "provider_level_prevalence",
        ]
        return {name: row[name] for name in keep if name in row.index}
    if {"metric", "value"}.issubset(frame.columns):
        values = frame.set_index("metric")["value"]
        return {str(key): value for key, value in values.items()}
    raise ValueError("unrecognized fraud reconciliation schema")


def _read_fraud_accounting(
    generation_dir: Path,
    filename: str,
    key_column: str,
    *,
    required: bool,
) -> pd.DataFrame:
    path = next(
        (
            candidate
            for candidate in [generation_dir / "fraud_injected" / filename, generation_dir / filename]
            if candidate.exists()
        ),
        None,
    )
    if path is None:
        if required:
            raise FileNotFoundError(f"required fraud accounting artifact is missing: {filename}")
        return pd.DataFrame()
    frame = pd.read_csv(path)
    required_columns = {
        key_column,
        "requested_count",
        "planned_count",
        "successful_mutation_event_count",
        "inserted_claim_count",
        "unique_affected_claim_count",
        "final_label_row_count",
        "independently_recomputed_delta_points",
        "independently_recomputed_delta_yen",
        "reconciliation_status",
    }
    if frame.empty or not required_columns.issubset(frame.columns):
        raise ValueError(f"{filename} is empty or lacks required accounting columns")
    failures = frame["reconciliation_status"].astype(str).str.upper().ne("PASS")
    if failures.any():
        failed_values = frame.loc[failures, key_column].astype(str).tolist()
        raise ValueError(f"{filename} contains non-PASS rows: {failed_values}")
    return frame


def _reconciliation_rate_value(raw: object, field_name: str) -> float:
    """Extract a rate without discarding its explicit numerator/denominator schema."""

    if isinstance(raw, dict):
        if "value" not in raw:
            raise ValueError(f"{field_name} is missing its value field")
        value = float(raw["value"])
        if "numerator" in raw and "denominator" in raw:
            numerator = float(raw["numerator"])
            denominator = float(raw["denominator"])
            expected = numerator / denominator if denominator else 0.0
            if not np.isclose(value, expected, rtol=0.0, atol=1e-9):
                raise ValueError(
                    f"{field_name} does not reconcile: value={value}, numerator={numerator}, "
                    f"denominator={denominator}"
                )
        return value
    return float(raw)


def _validate_reconciliation(
    manifest: dict[str, object],
    scenario: dict[str, object],
    reconciliation: dict[str, object],
) -> None:
    clean_claim_count = _manifest_claim_count(manifest, "table_rows")
    final_claim_count = _manifest_claim_count(manifest, "target_table_rows")
    for key, expected in [
        ("clean_claim_count", clean_claim_count),
        ("final_claim_count", final_claim_count),
    ]:
        if key in reconciliation and int(reconciliation[key]) != int(expected):
            raise ValueError(
                f"fraud reconciliation {key}={reconciliation[key]} does not match manifest count {expected}"
            )
    requested = scenario.get("requested_mutation_event_rate")
    observed = reconciliation.get("target_requested_mutation_event_rate")
    if requested is not None and observed is not None and not np.isclose(
        float(requested),
        float(observed),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "fraud reconciliation target_requested_mutation_event_rate does not match the isolated scenario manifest"
        )


def _read_scoped_fidelity(
    generation_dir: Path,
    *,
    scenario_id: str,
    seed: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Read clean and injected fidelity without using the ambiguous root alias."""

    scope_specs = [
        ("clean", "clean", generation_dir / "validation_clean" / "reference_fidelity_report.csv"),
        (
            "injected",
            "fraud_injected",
            generation_dir / "validation_injected" / "reference_fidelity_report.csv",
        ),
    ]
    wide: dict[str, object] = {}
    long_rows: list[dict[str, object]] = []
    for validation_scope, dataset_kind, path in scope_specs:
        if not path.exists():
            raise FileNotFoundError(
                f"{validation_scope} reference-fidelity report is missing: {path}"
            )
        frame = pd.read_csv(path)
        if frame.empty or not {"metric", "value"}.issubset(frame.columns):
            raise ValueError(
                f"{validation_scope} reference-fidelity report is empty or lacks metric/value"
            )
        dimensions = frame.get("dimension", pd.Series("", index=frame.index)).fillna("").astype(str).str.strip()
        metrics = frame["metric"].fillna("").astype(str).str.strip()
        duplicate_keys = pd.DataFrame({"dimension": dimensions, "metric": metrics}).duplicated(keep=False)
        if duplicate_keys.any():
            duplicates = sorted(
                set(zip(dimensions[duplicate_keys].tolist(), metrics[duplicate_keys].tolist()))
            )
            raise ValueError(
                f"duplicate {validation_scope} reference-fidelity keys: {duplicates}"
            )
        statuses = frame.get("status", pd.Series("", index=frame.index)).fillna("").astype(str).str.upper()
        failed = int(statuses.eq("FAIL").sum())
        if failed:
            raise ValueError(
                f"{validation_scope} reference-fidelity report contains {failed} failed metrics"
            )
        report_hash = _sha256(path)
        report_path = path.relative_to(generation_dir).as_posix()
        numeric_count = 0
        for position, (_, row) in enumerate(frame.iterrows()):
            dimension = dimensions.iloc[position]
            metric = metrics.iloc[position]
            value = pd.to_numeric(pd.Series([row.get("value")]), errors="coerce").iloc[0]
            long_rows.append(
                {
                    "scenario_id": scenario_id,
                    "seed": int(seed),
                    "validation_scope": validation_scope,
                    "dataset_kind": dataset_kind,
                    "dimension": dimension,
                    "metric": metric,
                    "value": float(value) if pd.notna(value) else np.nan,
                    "status": statuses.iloc[position],
                    "threshold": str(row.get("threshold", "")),
                    "reference_source": str(row.get("reference_source", "")),
                    "source_report_path": report_path,
                    "source_report_sha256": report_hash,
                }
            )
            if pd.isna(value):
                continue
            parts = [part for part in [dimension, metric] if part]
            key = f"{validation_scope}_fidelity_" + "__".join(
                _slug(part) for part in parts
            )
            if key in wide:
                raise ValueError(f"duplicate scoped reference-fidelity metric key: {key}")
            wide[key] = float(value)
            numeric_count += 1
        if numeric_count == 0:
            raise ValueError(
                f"{validation_scope} reference-fidelity report contains no numeric metric values"
            )
        wide[f"{validation_scope}_fidelity_metric_count"] = int(len(frame))
        wide[f"{validation_scope}_fidelity_warn_metric_count"] = int(statuses.eq("WARN").sum())
        wide[f"{validation_scope}_fidelity_fail_metric_count"] = failed
    return wide, pd.DataFrame(long_rows)


def _manifest_claim_count(manifest: dict[str, object], key: str) -> int:
    rows = manifest.get(key, {})
    if not isinstance(rows, dict) or "claims" not in rows:
        raise KeyError(f"manifest {key}.claims is missing")
    return int(rows["claims"])


def _manifest_table_count(manifest: dict[str, object], key: str, table: str) -> int:
    rows = manifest.get(key, {})
    if not isinstance(rows, dict) or table not in rows:
        raise KeyError(f"manifest {key}.{table} is missing")
    return int(rows[table])


def _validate_scale(
    manifest: dict[str, object],
    scenario: dict[str, object],
) -> dict[str, object]:
    expected_patients = int(scenario["n_patients"])
    expected_episodes = int(scenario["n_episodes"])
    configured_patients = int(manifest.get("n_patients", -1))
    configured_episodes = int(manifest.get("n_episodes", -1))
    actual_patients = _manifest_table_count(manifest, "table_rows", "patients")
    actual_episodes = _manifest_table_count(manifest, "table_rows", "episodes")
    mismatches = {
        "configured_patients": (configured_patients, expected_patients),
        "configured_episodes": (configured_episodes, expected_episodes),
        "actual_patients": (actual_patients, expected_patients),
        "actual_episodes": (actual_episodes, expected_episodes),
    }
    failed = {
        name: {"observed": observed, "expected": expected}
        for name, (observed, expected) in mismatches.items()
        if observed != expected
    }
    if failed:
        raise ValueError(f"Scenario scale does not reconcile exactly: {failed}")
    return {
        "configured_patient_count": configured_patients,
        "configured_episode_count": configured_episodes,
        "actual_patient_count": actual_patients,
        "actual_episode_count": actual_episodes,
        "scale_reconciliation_status": "PASS",
    }


def _validate_completion_evidence(directory: Path, completion: dict[str, object]) -> None:
    checkpoint_hashes = completion.get("stage_checkpoint_sha256", {})
    stages = completion.get("stages", [])
    required_stages = ["generate", "features", "model", "report", "readiness"]
    if not isinstance(checkpoint_hashes, dict) or stages != required_stages:
        raise ValueError("scenario completion lacks stage checkpoint evidence")
    if int(completion.get("stage_count", -1)) != len(stages):
        raise ValueError("scenario completion stage_count does not match stages")
    current: dict[str, str] = {}
    for raw_stage in stages:
        stage = str(raw_stage)
        checkpoint = directory / "checkpoints" / f"{stage}.json"
        checkpoint_payload = _read_json_required(checkpoint)
        if checkpoint_payload.get("status") != "COMPLETE":
            raise ValueError(f"scenario checkpoint {stage!r} is not COMPLETE")
        current[stage] = _sha256(checkpoint)
        stage_dir = directory / stage
        if not stage_dir.is_dir():
            raise FileNotFoundError(str(stage_dir))
        if checkpoint_payload.get("output_hashes") != _tree_hashes(stage_dir):
            raise ValueError(
                f"scenario checkpoint output hashes do not match the current stage tree: {directory}/{stage}"
            )
    declared = {str(key): str(value) for key, value in checkpoint_hashes.items()}
    if current != declared:
        raise ValueError(
            f"scenario completion checkpoint hashes do not match current checkpoints: {directory}"
        )


def _validate_mechanism_taxonomy(
    metrics: pd.DataFrame,
    fraud_mechanisms: pd.DataFrame,
    fraud_subtypes: pd.DataFrame,
) -> None:
    levels = metrics.get("label_level", pd.Series("mechanism", index=metrics.index)).astype(str)
    values = metrics.get("label_value", pd.Series(dtype=str)).astype(str)
    metric_mechanisms = set(values[levels.eq("mechanism")])
    metric_subtypes = set(values[levels.eq("subtype")])
    expected_mechanisms = set(fraud_mechanisms.get("fraud_mechanism", pd.Series(dtype=str)).astype(str))
    expected_subtypes = set(fraud_subtypes.get("fraud_subtype", pd.Series(dtype=str)).astype(str))
    missing_mechanisms = sorted(expected_mechanisms - metric_mechanisms)
    missing_subtypes = sorted(expected_subtypes - metric_subtypes)
    extra_mechanisms = sorted(metric_mechanisms - expected_mechanisms)
    extra_subtypes = sorted(metric_subtypes - expected_subtypes)
    if missing_mechanisms or missing_subtypes or extra_mechanisms or extra_subtypes:
        raise ValueError(
            "per_mechanism_metrics taxonomy does not match configured fraud accounting: "
            f"missing_mechanisms={missing_mechanisms}, missing_subtypes={missing_subtypes}, "
            f"extra_mechanisms={extra_mechanisms}, extra_subtypes={extra_subtypes}"
        )
    allowed_statuses = {"RUN", "SKIP", "NO_FINAL_SUPPORT"}
    invalid_statuses = sorted(set(metrics.get("status", pd.Series(dtype=str)).astype(str)) - allowed_statuses)
    if invalid_statuses:
        raise ValueError(f"per_mechanism_metrics has invalid statuses: {invalid_statuses}")


def _orchestration_measurements(
    directory: Path,
    scenario_manifest: dict[str, object],
) -> dict[str, object]:
    stage_order = scenario_manifest.get("stage_order", [])
    if not isinstance(stage_order, list) or not stage_order:
        return {}
    result: dict[str, object] = {}
    total_runtime = 0.0
    total_size = 0
    for raw_stage in stage_order:
        stage = str(raw_stage)
        checkpoint = _read_json_required(directory / "checkpoints" / f"{stage}.json")
        if checkpoint.get("status") != "COMPLETE":
            raise ValueError(f"orchestration checkpoint {stage!r} is not COMPLETE")
        runtime = _finite_float(
            checkpoint.get("runtime_seconds", np.nan),
            f"checkpoint.{stage}.runtime_seconds",
        )
        if runtime < 0:
            raise ValueError(f"checkpoint.{stage}.runtime_seconds must be non-negative")
        stage_dir = directory / stage
        if not stage_dir.is_dir():
            raise FileNotFoundError(str(stage_dir))
        size = sum(path.stat().st_size for path in stage_dir.rglob("*") if path.is_file())
        result[f"{stage}_stage_runtime_seconds"] = runtime
        result[f"{stage}_stage_output_size_bytes"] = int(size)
        stage_peak = _finite_float(
            checkpoint.get("process_lifetime_peak_memory_mb_at_stage_end", np.nan),
            f"checkpoint.{stage}.process_lifetime_peak_memory_mb_at_stage_end",
        )
        result[f"{stage}_process_lifetime_peak_memory_mb_at_stage_end"] = stage_peak
        total_runtime += runtime
        total_size += int(size)
    result["scenario_total_stage_runtime_seconds"] = float(total_runtime)
    result["scenario_published_stage_size_bytes"] = int(total_size)
    return result


def _numeric_summary(frame: pd.DataFrame) -> pd.DataFrame:
    identifier_columns = {"seed", "final_test_access_count"}
    numeric = [column for column in frame.select_dtypes(include=[np.number]).columns if column not in identifier_columns]
    rows = []
    for column in numeric:
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            continue
        rows.append(
            {
                "metric": column,
                "n_seeds": int(len(values)),
                "mean": float(values.mean()),
                "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "median": float(values.median()),
            }
        )
    return pd.DataFrame(rows)


def _fidelity_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize each scoped fidelity metric across independent seeds."""

    columns = [
        "validation_scope",
        "dataset_kind",
        "dimension",
        "metric",
        "n_seeds",
        "mean",
        "std",
        "median",
        "min",
        "max",
        "ci_low",
        "ci_high",
        "warn_seed_count",
        "fail_seed_count",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, object]] = []
    group_columns = ["validation_scope", "dataset_kind", "dimension", "metric"]
    for keys, group in frame.groupby(group_columns, dropna=False, sort=True):
        values = pd.to_numeric(group["value"], errors="coerce").dropna()
        if values.empty:
            continue
        n = int(len(values))
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if n > 1 else 0.0
        if n > 1:
            from scipy.stats import t as student_t

            half_width = float(student_t.ppf(0.975, df=n - 1) * std / np.sqrt(n))
        else:
            half_width = 0.0
        statuses = group["status"].fillna("").astype(str).str.upper()
        rows.append(
            {
                **dict(zip(group_columns, keys)),
                "n_seeds": n,
                "mean": mean,
                "std": std,
                "median": float(values.median()),
                "min": float(values.min()),
                "max": float(values.max()),
                "ci_low": mean - half_width,
                "ci_high": mean + half_width,
                "warn_seed_count": int(statuses.eq("WARN").sum()),
                "fail_seed_count": int(statuses.eq("FAIL").sum()),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _source_fidelity_hashes(frame: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Return the exact clean/injected report hashes bound into the aggregate."""

    if frame.empty:
        return {}
    result: dict[str, dict[str, str]] = {}
    for (scenario_id, scope), group in frame.groupby(
        ["scenario_id", "validation_scope"], sort=True
    ):
        hashes = sorted(set(group["source_report_sha256"].astype(str)))
        if len(hashes) != 1:
            raise ValueError(
                f"Expected one fidelity source hash for {scenario_id}/{scope}; got {hashes}"
            )
        result.setdefault(str(scenario_id), {})[str(scope)] = hashes[0]
    for scenario_id, scopes in result.items():
        if set(scopes) != {"clean", "injected"}:
            raise ValueError(
                f"Fidelity provenance for {scenario_id} lacks exact clean/injected scopes: {scopes}"
            )
    return result


def _mechanism_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "label_value" not in frame.columns:
        return pd.DataFrame()
    work = frame.copy()
    if "label_level" not in work.columns:
        work["label_level"] = "mechanism"
    metrics = [column for column in ["pr_auc", "roc_auc", "precision_at_1pct", "amount_recovered_at_1pct"] if column in frame.columns]
    rows = []
    statuses = work.get("status", pd.Series("RUN", index=work.index)).astype(str)
    for (level, label), group in work[statuses.eq("RUN")].groupby(["label_level", "label_value"]):
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append(
                {
                    "label_level": level,
                    "label_value": label,
                    "metric": metric,
                    "n_seeds": int(len(values)),
                    "mean": float(values.mean()),
                    "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "median": float(values.median()),
                }
            )
    return pd.DataFrame(rows)


def _fraud_accounting_summary(frame: pd.DataFrame, level_column: str) -> pd.DataFrame:
    if frame.empty or level_column not in frame.columns:
        return pd.DataFrame()
    group_columns = [level_column]
    if level_column == "fraud_subtype" and "fraud_mechanism" in frame.columns:
        group_columns.insert(0, "fraud_mechanism")
    metrics = [
        column
        for column in [
            "fraud_type_weight",
            "fraud_type_weight_share",
            "requested_count",
            "eligible_count",
            "planned_count",
            "skipped_count",
            "attempted_mutation_count",
            "successful_mutation_event_count",
            "failed_mutation_count",
            "inserted_claim_count",
            "unique_affected_claim_count",
            "unique_affected_patient_count",
            "unique_affected_provider_count",
            "final_label_row_count",
            "independently_recomputed_delta_points",
            "independently_recomputed_delta_yen",
        ]
        if column in frame.columns
    ]
    rows: list[dict[str, object]] = []
    for raw_group, group in frame.groupby(group_columns, dropna=False):
        group_values = raw_group if isinstance(raw_group, tuple) else (raw_group,)
        identity = dict(zip(group_columns, group_values))
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append(
                {
                    **identity,
                    "metric": metric,
                    "n_seeds": int(group["seed"].nunique()) if "seed" in group.columns else int(len(values)),
                    "mean": float(values.mean()),
                    "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "median": float(values.median()),
                }
            )
    return pd.DataFrame(rows)


def _finite_float(raw: object, field_name: str) -> float:
    value = float(raw)
    if not np.isfinite(value):
        raise ValueError(f"{field_name} must be finite; found {raw!r}")
    return value


def _slug(value: str) -> str:
    text = "".join(character.lower() if character.isalnum() else "_" for character in str(value))
    return "_".join(part for part in text.split("_") if part) or "unnamed"


def _read_json_required(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_hashes(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): _sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
