#!/usr/bin/env python3
"""Build the compact dual-provenance journal submission release twice."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402

from japan_claims_anti_fraud.release_builder import (  # noqa: E402
    ReleaseItem,
    build_revision_release,
    validate_release_archive,
    validate_release_receipt,
)


HISTORICAL_SCENARIOS = (
    "primary_seed_202604",
    "primary_seed_202605",
    "primary_seed_202606",
    "primary_seed_202607",
    "primary_seed_202608",
    "rate_01_seed_202604",
    "rate_05_seed_202604",
    "composition_longitudinal_challenge_seed_202604",
    "legacy_compatible_seed_202604",
    "marginal_comparator_seed_202604",
)
CONFIRMATORY_SCENARIO = "confirmatory_seed_202609"
HISTORICAL_AGGREGATE_FILES = (
    "multi_seed_summary.csv",
    "multi_seed_values.csv",
    "multi_seed_exclusions.csv",
    "multi_seed_fidelity_summary.csv",
    "multi_seed_fidelity_values.csv",
    "multi_seed_fraud_mechanism_summary.csv",
    "multi_seed_fraud_mechanism_values.csv",
    "multi_seed_fraud_subtype_summary.csv",
    "multi_seed_fraud_subtype_values.csv",
    "multi_seed_per_mechanism_summary.csv",
    "multi_seed_per_mechanism_values.csv",
    "multi_seed_manifest.json",
)
CONFIRMATORY_EVIDENCE_FILES = (
    "confirmatory_calibration_curve.csv",
    "confirmatory_development_model_comparison.csv",
    "confirmatory_evidence_manifest.json",
    "confirmatory_result.csv",
    "confirmatory_threshold_metrics.csv",
    "confirmatory_top_k_curve.csv",
)
PUBLIC_MODEL_FILES = (
    "experiment_manifest.json",
    "frozen_policy.json",
    "final_test_access.json",
    "split_manifest.json",
    "final_test_partition_evidence.json",
    "metrics_summary.csv",
    "bootstrap_confidence_intervals.csv",
    "model_comparison.csv",
    "nested_cv_summary.csv",
    "fold_metrics.csv",
    "top_k_metrics.csv",
    "threshold_metrics.csv",
    "calibration_metrics.csv",
    "calibration_curve.csv",
    "per_mechanism_metrics.csv",
    "amount_blind_metrics.csv",
    "amount_blind_top_k_metrics.csv",
    "amount_matched_metrics.csv",
    "final_selected_vs_simple_comparator.csv",
    "statistical_tests.csv",
    "model_feature_importance.csv",
    "permutation_importance.csv",
    "ablation_metrics.csv",
    "ablation_delta_vs_baseline.csv",
)


def build_submission_release(
    project_root: str | Path,
    historical_output_root: str | Path,
    confirmatory_output_root: str | Path,
    confirmatory_evidence_dir: str | Path,
    release_dir: str | Path,
    release_zip: str | Path,
    *,
    release_id: str,
) -> dict[str, object]:
    project_root = Path(project_root).resolve()
    historical_root = Path(historical_output_root).resolve()
    confirmatory_root = Path(confirmatory_output_root).resolve()
    confirmatory_evidence = Path(confirmatory_evidence_dir).resolve()
    release_dir = Path(release_dir).resolve()
    release_zip = Path(release_zip).resolve()
    _validate_confirmatory_evidence_allowlist(confirmatory_evidence)

    historical_identity = _read_json(historical_root / "execution_identity.json")
    confirmatory_identity = _read_json(confirmatory_root / "execution_identity.json")
    confirmatory_manifest = _read_json(
        confirmatory_evidence / "confirmatory_evidence_manifest.json"
    )
    confirmatory_result = pd.read_csv(confirmatory_evidence / "confirmatory_result.csv")
    if len(confirmatory_result) != 1:
        raise ValueError("Expected exactly one exported confirmatory result.")
    result = confirmatory_result.iloc[0]
    if (
        confirmatory_manifest.get("validation_status") != "PASS"
        or confirmatory_manifest.get("scenario_id") != CONFIRMATORY_SCENARIO
        or str(result["scenario_id"]) != CONFIRMATORY_SCENARIO
        or str(result["pooling_policy"]) != "excluded_from_primary_multiseed_aggregate"
        or confirmatory_manifest.get("code_commit")
        != confirmatory_identity.get("git_commit")
    ):
        raise ValueError(
            "Confirmatory export identity or non-pooling contract is invalid."
        )
    work = Path(tempfile.mkdtemp(prefix="submission-release-inputs-"))
    try:
        overview = work / "README.md"
        overview.write_text(
            _release_overview(
                release_id,
                historical_identity,
                confirmatory_identity,
                result,
            ),
            encoding="utf-8",
        )
        provenance = work / "dual_provenance_manifest.json"
        provenance.write_bytes(
            _json_bytes(
                {
                    "schema_version": "jdsa-dual-provenance-release-v1",
                    "release_id": release_id,
                    "historical_r12": {
                        "evidence_role": "diagnostic_supporting_with_prior_campaign_access",
                        "code_commit": historical_identity["git_commit"],
                        "git_tree": historical_identity["git_tree"],
                        "execution_fingerprint_sha256": historical_identity[
                            "fingerprint_sha256"
                        ],
                        "scenario_ids": list(HISTORICAL_SCENARIOS),
                    },
                    "confirmatory": {
                        "evidence_role": "independent_precommitted_confirmatory",
                        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
                        "code_commit": confirmatory_identity["git_commit"],
                        "git_tree": confirmatory_identity["git_tree"],
                        "execution_fingerprint_sha256": confirmatory_identity[
                            "fingerprint_sha256"
                        ],
                        "scenario_id": CONFIRMATORY_SCENARIO,
                        "protocol_sha256": str(result["protocol_sha256"]),
                        "freeze_sha256": str(result["freeze_sha256"]),
                        "access_ledger_sha256": str(
                            result["final_test_access_ledger_sha256"]
                        ),
                        "evidence_manifest_sha256": _sha256(
                            confirmatory_evidence
                            / "confirmatory_evidence_manifest.json"
                        ),
                    },
                    "confidential_or_real_claim_data_included": False,
                    "row_level_synthetic_data_included": False,
                    "rights_unresolved_reference_data_included": False,
                    "manuscript_or_reviewer_response_included": False,
                }
            )
        )
        items = _release_items(
            project_root,
            historical_root,
            confirmatory_root,
            confirmatory_evidence,
            overview,
            provenance,
        )
        metadata = {
            "release_id": release_id,
            "historical_code_commit": historical_identity["git_commit"],
            "confirmatory_code_commit": confirmatory_identity["git_commit"],
            "confirmatory_scenario_id": CONFIRMATORY_SCENARIO,
            "confirmatory_pooling_policy": (
                "excluded_from_primary_multiseed_aggregate"
            ),
            "confidential_or_real_claim_data_included": False,
            "row_level_synthetic_data_included": False,
            "rights_unresolved_reference_data_included": False,
            "manuscript_or_reviewer_response_included": False,
        }
        first = build_revision_release(
            release_dir,
            release_zip,
            items,
            release_id=release_id,
            metadata=metadata,
            public_path_roots={
                "project": project_root,
                "historical-run": historical_root,
                "confirmatory-run": confirmatory_root,
            },
        )
        second_root = Path(
            tempfile.mkdtemp(
                prefix=f".{release_dir.name}.verification-",
                dir=release_dir.parent,
            )
        )
        try:
            second_dir = second_root / "release"
            second_zip = second_root / "release.zip"
            second = build_revision_release(
                second_dir,
                second_zip,
                items,
                release_id=release_id,
                metadata=metadata,
                public_path_roots={
                    "project": project_root,
                    "historical-run": historical_root,
                    "confirmatory-run": confirmatory_root,
                },
            )
            if release_zip.read_bytes() != second_zip.read_bytes() or _tree_hash(
                release_dir
            ) != _tree_hash(second_dir):
                raise ValueError("Independent submission-release builds differ.")
            receipt_path = Path(str(first["receipt_path"]))
            receipt = _read_json(receipt_path)
            receipt["double_build_verification"] = {
                "performed": True,
                "byte_identical": True,
                "tree_identical": True,
                "first_zip_sha256": first["release_zip_sha256"],
                "second_zip_sha256": second["release_zip_sha256"],
            }
            receipt_path.write_bytes(_json_bytes(receipt))
            validate_release_receipt(
                release_zip,
                receipt_path,
                require_double_build=True,
            )
            validation = validate_release_archive(release_zip)
            return {
                **first,
                "receipt": receipt,
                "double_build_verification": receipt["double_build_verification"],
                "archive_validation": validation,
            }
        finally:
            shutil.rmtree(second_root, ignore_errors=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _release_items(
    project: Path,
    historical: Path,
    confirmatory: Path,
    confirmatory_evidence: Path,
    overview: Path,
    provenance: Path,
) -> list[ReleaseItem]:
    items = [
        ReleaseItem(overview, "README.md", "release_readme"),
        ReleaseItem(provenance, "provenance/dual_provenance_manifest.json"),
        ReleaseItem(project / "README.md", "code/README.md"),
        ReleaseItem(project / "LICENSE", "code/LICENSE"),
        ReleaseItem(project / "pyproject.toml", "code/pyproject.toml"),
        ReleaseItem(project / "requirements.txt", "code/requirements.txt"),
        ReleaseItem(
            project / "requirements-dev.txt",
            "code/requirements-dev.txt",
        ),
        ReleaseItem(project / "src", "code/src"),
        ReleaseItem(project / "configs", "code/configs"),
        ReleaseItem(project / "scripts", "code/scripts"),
        ReleaseItem(project / "docs", "code/docs"),
        ReleaseItem(
            historical / "execution_identity.json",
            "historical_r12/provenance/execution_identity.json",
        ),
        ReleaseItem(
            confirmatory_evidence,
            "confirmatory/evidence",
        ),
        ReleaseItem(
            confirmatory / "execution_identity.json",
            "confirmatory/provenance/execution_identity.json",
        ),
        ReleaseItem(
            confirmatory / "confirmatory_preaccess_attestation.json",
            "confirmatory/provenance/preaccess_attestation.json",
        ),
        ReleaseItem(
            confirmatory / "orchestration_plan.json",
            "confirmatory/provenance/orchestration_plan.json",
        ),
        ReleaseItem(
            confirmatory / "orchestration_completion.json",
            "confirmatory/provenance/orchestration_completion.json",
        ),
    ]
    for name in HISTORICAL_AGGREGATE_FILES:
        source = historical / "aggregate_primary" / name
        if not source.is_file():
            raise FileNotFoundError(source)
        items.append(ReleaseItem(source, f"historical_r12/aggregate_primary/{name}"))
    for scenario_id in HISTORICAL_SCENARIOS:
        scenario = historical / scenario_id
        items.extend(
            [
                ReleaseItem(
                    scenario / "scenario_manifest.json",
                    f"historical_r12/scenarios/{scenario_id}/scenario_manifest.json",
                ),
                ReleaseItem(
                    scenario / "scenario_completion.json",
                    f"historical_r12/scenarios/{scenario_id}/scenario_completion.json",
                ),
            ]
        )
        for name in PUBLIC_MODEL_FILES:
            source = scenario / "model" / name
            if source.is_file():
                items.append(
                    ReleaseItem(
                        source,
                        f"historical_r12/scenarios/{scenario_id}/model/{name}",
                    )
                )
    confirmatory_scenario = confirmatory / CONFIRMATORY_SCENARIO
    for source, archive_path in [
        (
            confirmatory_scenario / "scenario_manifest.json",
            "confirmatory/provenance/scenario_manifest.json",
        ),
        (
            confirmatory_scenario / "scenario_completion.json",
            "confirmatory/provenance/scenario_completion.json",
        ),
        (
            confirmatory_scenario / "model" / "frozen_policy.json",
            "confirmatory/provenance/frozen_policy.json",
        ),
        (
            confirmatory_scenario / "model" / "final_test_access.json",
            "confirmatory/provenance/final_test_access.json",
        ),
        (
            confirmatory_scenario / "model" / "experiment_manifest.json",
            "confirmatory/provenance/experiment_manifest.json",
        ),
        (
            confirmatory_scenario / "model" / "split_manifest.json",
            "confirmatory/provenance/split_manifest.json",
        ),
        (
            confirmatory_scenario / "model" / "final_test_partition_evidence.json",
            "confirmatory/provenance/final_test_partition_evidence.json",
        ),
    ]:
        items.append(ReleaseItem(source, archive_path))
    return items


def _release_overview(
    release_id: str,
    historical_identity: dict[str, object],
    confirmatory_identity: dict[str, object],
    result: pd.Series,
) -> str:
    return f"""# {release_id}

This is the manuscript-specific, aggregate-only reproducibility companion for revision `jdsa-404d6841`.

## Evidence roles

- Historical r12 diagnostics: ten scenarios at commit `{historical_identity["git_commit"]}`. Their deterministic final partitions had prior diagnostic-campaign access and are not described as never-seen holdouts.
- Precommitted confirmation: `{CONFIRMATORY_SCENARIO}` at commit `{confirmatory_identity["git_commit"]}`, generated only after the protocol commit and evaluated once after model, calibrator, and threshold freeze according to the included process attestation and access ledger.
- The confirmatory seed is intentionally excluded from the five-seed r12 aggregate and the ten-scenario sensitivity table.

The confirmatory final result was PR AUC {float(result["pr_auc"]):.6f} (95% percentile-bootstrap interval {float(result["pr_auc_ci_low"]):.6f}–{float(result["pr_auc_ci_high"]):.6f}), ROC AUC {float(result["roc_auc"]):.6f}, Brier score {float(result["brier_score"]):.6f}, and ECE {float(result["ece"]):.6f}. At the predeclared 1% review budget, precision was {float(result["top_1pct_precision"]):.6f}, recall {float(result["top_1pct_recall"]):.6f}, and recovered injected amount {float(result["top_1pct_fraud_amount_recovered_yen"]):.0f} synthetic yen.

## Data boundary

No confidential, employer-held, insurer-held, or other real claim-level data are included. No generated patient-, provider-, episode-, claim-, feature-, score-, prediction-, fold-, or identifier-level tables are included. Rights-unresolved third-party reference tables under the local `data/` directory are also excluded. Manuscript/article text and the reviewer response are excluded and are delivered only through the journal submission system. The archive contains code/configuration, public-safe documentation, aggregate evidence, sanitized provenance, and hashes only.

The findings are internal to a designed synthetic benchmark. They are not estimates of Japanese fraud prevalence, real-world detection performance, collectible savings, provider misconduct, or deployment readiness.

## Verification

Keep the ZIP and its adjacent `.receipt.json` file together, then run:

```bash
python scripts/check_release_zip.py RELEASE.zip --aggregate-only --receipt RELEASE.zip.receipt.json --require-double-build
```

The aggregate-only profile verifies the embedded manifest, content hygiene, external receipt, and deterministic byte-identical double build without expecting journal-only manuscript artifacts.
"""


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _validate_confirmatory_evidence_allowlist(root: Path) -> None:
    actual = {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    }
    expected = set(CONFIRMATORY_EVIDENCE_FILES)
    if actual != expected:
        raise ValueError(
            "Confirmatory evidence directory differs from the public allowlist: "
            f"missing={sorted(expected - actual)} extra={sorted(actual - expected)}"
        )


def _json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hash(root: Path) -> str:
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            records.append((path.relative_to(root).as_posix(), _sha256(path)))
    return hashlib.sha256(_json_bytes(records)).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--historical-output-root", required=True)
    parser.add_argument("--confirmatory-output-root", required=True)
    parser.add_argument("--confirmatory-evidence-dir", required=True)
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--release-zip", required=True)
    parser.add_argument("--release-id", required=True)
    args = parser.parse_args(argv)
    result = build_submission_release(
        args.project_root,
        args.historical_output_root,
        args.confirmatory_output_root,
        args.confirmatory_evidence_dir,
        args.release_dir,
        args.release_zip,
        release_id=args.release_id,
    )
    print(
        f"release_id={result['release_id']} "
        f"zip_sha256={result['release_zip_sha256']} "
        f"receipt={result['receipt_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
