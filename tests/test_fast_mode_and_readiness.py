from pathlib import Path
import json
import time

import pandas as pd
import pytest

from japan_claims_anti_fraud.config import GenerationConfig, TEST_PROFILES
from japan_claims_anti_fraud.ml.acceptance import model_beats_dummy_rule
from japan_claims_anti_fraud.pipeline import run_pipeline
from japan_claims_anti_fraud.reference_cache import load_reference_table, clear_reference_cache, reference_cache_info
from japan_claims_anti_fraud.validation.readiness import build_readiness_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.requires_reference_data
def test_tiny_pipeline_under_30_seconds(tmp_path):
    started = time.monotonic()
    out = run_pipeline(
        n_patients=30,
        n_episodes=60,
        output_dir=tmp_path / "tiny",
        seed=909,
        project_root=PROJECT_ROOT,
        fast_test_mode=True,
        max_providers=100,
        max_actions=500,
        max_drugs=500,
        write_parquet=False,
        write_inventory=False,
    )
    assert time.monotonic() - started < 30
    assert not list(out.glob("*.parquet"))
    assert (out / "validation_report_v2.csv").exists()
    assert (out / "validation_clean" / "validation_report_v2.json").exists()
    assert (out / "validation_injected" / "validation_report_v2.json").exists()
    assert json.loads(
        (out / "validation_clean" / "validation_report_v2.json").read_text(encoding="utf-8")
    )["dataset_kind"] == "clean"
    assert json.loads(
        (out / "validation_injected" / "validation_report_v2.json").read_text(encoding="utf-8")
    )["dataset_kind"] == "fraud_injected"
    for name in [
        "provider_linkage_diagnostics.csv",
        "provider_linkage_manifest.json",
        "procedure_simulation_assumptions.json",
        "drug_simulation_assumptions.json",
    ]:
        assert (out / name).exists()
        assert (out / "clean" / name).exists()
        assert (out / "fraud_injected" / name).exists()
    performance = json.loads((out / "performance_report.json").read_text(encoding="utf-8"))
    assert performance["gate_status"] in {"PASS", "REPORT_ONLY"}
    assert performance["stages"]
    assert {"stage", "runtime_seconds", "rows_processed", "rows_per_second"}.issubset(performance["stages"][0])


def test_generation_profiles_include_required_fast_profiles():
    assert TEST_PROFILES["tiny_test"]["n_patients"] == 30
    assert TEST_PROFILES["tiny_test"]["n_episodes"] == 60
    assert TEST_PROFILES["tiny_test"]["write_parquet"] is False
    assert TEST_PROFILES["medium_smoke"]["n_patients"] == 2000
    assert GenerationConfig.for_profile("tiny_test").fast_test_mode is True


def test_quality_checks_use_tiny_profile_by_default():
    text = (PROJECT_ROOT / "tests" / "run_quality_checks.py").read_text(encoding="utf-8")
    assert "n_patients=30" in text
    assert "n_episodes=60" in text
    assert "write_parquet=False" in text


@pytest.mark.requires_reference_data
def test_reference_tables_cached_across_test_fixture():
    clear_reference_cache()
    path = PROJECT_ROOT / "data" / "medical_action_master.csv"
    first = load_reference_table(path, usecols=["medical_action_code"], copy=False)
    second = load_reference_table(path, usecols=["medical_action_code"], copy=False)
    assert first is second
    assert reference_cache_info().hits >= 1


def test_readiness_fails_on_high_severity_clinical_fail(tmp_path):
    pd.DataFrame(
        [{"family": "clinical", "check": "bad", "status": "FAIL", "severity": "high", "rows_failed": 1}]
    ).to_csv(tmp_path / "validation_report_v2.csv", index=False)
    report = build_readiness_report(tmp_path)
    assert report["readiness_status"] == "FAIL"
    assert json.loads((tmp_path / "readiness_report.json").read_text())["readiness_status"] == "FAIL"


def test_readiness_privacy_is_warn_in_smoke_but_blocks_manuscript(tmp_path):
    pd.DataFrame(
        [{"family": "structural", "check": "ok", "status": "PASS", "severity": "low", "rows_failed": 0}]
    ).to_csv(tmp_path / "validation_report_v2.csv", index=False)
    pd.DataFrame(
        [
            {"metric": "k_anonymity_min", "value": 1, "status": "FAIL"},
            {"metric": "small_cell_count", "value": 2, "status": "WARN"},
            {"metric": "provider_reidentification_risk", "value": 1, "status": "WARN"},
            {"metric": "rare_combination_count", "value": 1, "status": "WARN"},
            {"metric": "claim_rare_combination_risk", "value": 1, "status": "WARN"},
        ]
    ).to_csv(tmp_path / "privacy_report.csv", index=False)
    smoke = build_readiness_report(tmp_path, mode="smoke")
    manuscript = build_readiness_report(tmp_path, mode="manuscript")
    assert smoke["readiness_status"] == "PASS"
    assert manuscript["readiness_status"] == "FAIL"
    assert any(row["check"] == "privacy_manuscript_hard_thresholds" and row["status"] == "FAIL" for row in manuscript["checks"])


def test_model_beats_dummy_rule_passes_when_non_dummy_better():
    metrics = pd.DataFrame(
        [
            {"model": "DummyClassifier", "pr_auc": 0.10},
            {"model": "LogisticRegression", "pr_auc": 0.15},
        ]
    )
    topk = pd.DataFrame(
        [
            {"model": "DummyClassifier", "k": 0.01, "fraud_amount_recovered_at_k": 100},
            {"model": "LogisticRegression", "k": 0.01, "fraud_amount_recovered_at_k": 200},
        ]
    )
    assert model_beats_dummy_rule(metrics, topk)["status"] == "PASS"


def test_model_beats_dummy_rule_fails_when_dummy_best_and_skips_smoke():
    metrics = pd.DataFrame(
        [
            {"model": "DummyClassifier", "pr_auc": 0.20},
            {"model": "LogisticRegression", "pr_auc": 0.19},
        ]
    )
    topk = pd.DataFrame(
        [
            {"model": "DummyClassifier", "k": 0.01, "fraud_amount_recovered_at_k": 200},
            {"model": "LogisticRegression", "k": 0.01, "fraud_amount_recovered_at_k": 100},
        ]
    )
    assert model_beats_dummy_rule(metrics, topk)["status"] == "FAIL"
    assert model_beats_dummy_rule(metrics, topk, smoke_mode=True)["status"] == "SKIP"
