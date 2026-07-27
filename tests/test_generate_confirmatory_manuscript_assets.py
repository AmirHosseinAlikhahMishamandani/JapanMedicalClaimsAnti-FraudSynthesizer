import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "generate_confirmatory_manuscript_assets.py"
)
SPEC = importlib.util.spec_from_file_location("confirmatory_assets", SCRIPT)
assert SPEC and SPEC.loader
assets = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assets)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evidence(tmp_path: Path) -> Path:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    result = {
        "scenario_id": "confirmatory_seed_202611",
        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        "evaluation_scope": "precommitted_new_seed_single_access_final_interval",
        "selected_model": "LogisticRegression",
        "selection_metric": "fraud_amount_recovered_at_1pct",
        "selection_metric_unit": "JPY",
        "selection_value_development_nested_cv": 10**6,
        "code_commit": "1" * 40,
        "execution_fingerprint_sha256": "2" * 64,
        "protocol_sha256": "3" * 64,
        "freeze_sha256": "4" * 64,
        "pr_auc": 0.8,
        "pr_auc_ci_low": 0.75,
        "pr_auc_ci_high": 0.85,
        "roc_auc": 0.9,
        "top_1pct_precision": 0.7,
        "top_1pct_recall": 0.4,
        "top_1pct_fraud_amount_recovered_yen": 12 * 10**5,
    }
    pd.DataFrame([result]).to_csv(evidence / "confirmatory_result.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "selection_metric": "fraud_amount_recovered_at_1pct",
                "selection_metric_unit": "JPY",
                "selection_mean": 10**6,
                "selection_std": 100_000,
                "outer_folds": 5,
                "mean_pr_auc": 0.78,
                "std_pr_auc": 0.02,
                "selection_objective_requested": "fraud_amount_recovered_at_1pct",
                "fraud_amount_recovered_at_1pct": 10**6,
                "evaluation_scope": "confirmatory_development_nested_temporal_cv",
            },
            {
                "model": "DummyClassifier",
                "selection_metric": "fraud_amount_recovered_at_1pct",
                "selection_metric_unit": "JPY",
                "selection_mean": 100_000,
                "selection_std": 50_000,
                "outer_folds": 5,
                "mean_pr_auc": 0.05,
                "std_pr_auc": 0.01,
                "selection_objective_requested": "fraud_amount_recovered_at_1pct",
                "fraud_amount_recovered_at_1pct": 100_000,
                "evaluation_scope": "confirmatory_development_nested_temporal_cv",
            },
        ]
    ).to_csv(evidence / "confirmatory_development_model_comparison.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "k": k,
                "reviewed_claims": int(k * 10_000),
                "precision_at_k": 0.7,
                "recall_at_k": min(0.95, k * 20),
                "false_positives_at_k": int(k * 100),
                "fraud_amount_recovered_at_k": k * 100_000_000,
                "cost_sensitive_utility_at_k": k * 90_000_000,
                "evaluation_scope": "precommitted_new_seed_single_access_final_interval",
            }
            for k in [0.001, 0.005, 0.01, 0.03, 0.05, 0.1]
        ]
    ).to_csv(evidence / "confirmatory_top_k_curve.csv", index=False)
    pd.DataFrame(
        [
            {
                "threshold_strategy": "cost_sensitive",
                "threshold": 0.25,
                "selected_for_operation": True,
                "derived_on": "pre_final_calibration_interval",
                "precision": 0.5,
                "recall": 0.8,
                "false_positives": 100,
                "fraud_amount_recovered_yen": 5_000_000,
                "evaluation_scope": "precommitted_new_seed_single_access_final_interval",
            }
        ]
    ).to_csv(evidence / "confirmatory_threshold_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "bin": index,
                "mean_predicted_probability": value,
                "observed_fraction": value * 0.9,
                "count": 100 + index,
                "evaluation_scope": "precommitted_new_seed_single_access_final_interval",
            }
            for index, value in enumerate([0.05, 0.2, 0.5, 0.8], start=1)
        ]
    ).to_csv(evidence / "confirmatory_calibration_curve.csv", index=False)
    exported = {
        path.name: {"sha256": _sha(path), "size_bytes": path.stat().st_size}
        for path in sorted(evidence.iterdir())
    }
    (evidence / "confirmatory_evidence_manifest.json").write_text(
        json.dumps(
            {
                "validation_status": "PASS",
                "scenario_id": "confirmatory_seed_202611",
                "public_final_scope": "precommitted_new_seed_single_access_final_interval",
                "exported_files": exported,
            }
        ),
        encoding="utf-8",
    )
    return evidence


def _refresh_manifest_hashes(evidence: Path) -> None:
    manifest_path = evidence / "confirmatory_evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["exported_files"] = {
        path.name: {"sha256": _sha(path), "size_bytes": path.stat().st_size}
        for path in sorted(evidence.iterdir())
        if path.is_file() and path != manifest_path
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_generate_confirmatory_manuscript_assets(tmp_path):
    evidence = _evidence(tmp_path)
    manuscript = tmp_path / "manuscript"

    manifest = assets.generate_assets(evidence, manuscript)

    table4 = pd.read_csv(
        manuscript
        / "tables"
        / "source_data"
        / "Table4_temporal_model_evaluation_source.csv"
    )
    table5 = pd.read_csv(
        manuscript
        / "tables"
        / "source_data"
        / "Table5_operational_thresholds_source.csv"
    )
    assert manifest["validation_status"] == "PASS"
    assert table4.iloc[-1]["evaluation_phase"] == ("confirmatory_final_single_access")
    assert set(table4["selection_metric"]) == {
        "fraud_amount_recovered_at_1pct"
    }
    assert set(table4["selection_metric_unit"]) == {"JPY"}
    assert set(table5["evaluation_scope"]) == {
        "precommitted_new_seed_single_access_final_interval"
    }
    assert (manuscript / "figures" / "Fig2_model_comparison.pdf").is_file()
    assert (manuscript / "figures" / "Fig7_calibration_curve.pdf").is_file()
    caption = json.loads(
        (
            manuscript / "figures" / "captions" / "Fig7_calibration_curve_caption.json"
        ).read_text(encoding="utf-8")
    )
    assert caption["scenario_id"] == "confirmatory_seed_202611"


@pytest.mark.parametrize(
    ("column", "mismatched_value"),
    [
        ("selection_metric", "fraud_amount_recovered_at_01pct"),
        ("selection_metric_unit", "yen"),
    ],
)
def test_generate_assets_rejects_selection_metric_contract_mismatch(
    tmp_path,
    column,
    mismatched_value,
):
    evidence = _evidence(tmp_path)
    comparison_path = evidence / "confirmatory_development_model_comparison.csv"
    comparison = pd.read_csv(comparison_path)
    comparison.loc[:, column] = mismatched_value
    comparison.to_csv(comparison_path, index=False)
    _refresh_manifest_hashes(evidence)

    with pytest.raises(ValueError, match="selection metric contract mismatch"):
        assets.generate_assets(evidence, tmp_path / "manuscript")
