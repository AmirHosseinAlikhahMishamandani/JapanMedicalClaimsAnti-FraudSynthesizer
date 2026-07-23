from pathlib import Path

import pandas as pd
import pytest

from japan_claims_anti_fraud.cli import main
from japan_claims_anti_fraud.config import FraudConfig, GenerationConfig, MLConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.requires_reference_data


def test_cli_smoke_all_commands(tmp_path):
    run_dir = tmp_path / "cli_run"
    gen_cfg = GenerationConfig.for_profile("tiny", seed=515, output_dir=run_dir)
    gen_cfg_path = tmp_path / "generation.yaml"
    gen_cfg.to_yaml(gen_cfg_path)

    assert main(["generate", "--config", str(gen_cfg_path), "--project-root", str(PROJECT_ROOT)]) == 0
    assert (run_dir / "claims.csv").exists()

    fraud_cfg = FraudConfig(fraud_types=["duplicate_billing"], target_fraud_rate=0.02, seed=616)
    fraud_cfg_path = tmp_path / "fraud.yaml"
    fraud_cfg.to_yaml(fraud_cfg_path)
    assert main(["inject-fraud", "--config", str(fraud_cfg_path), "--run-dir", str(run_dir)]) == 0
    assert (run_dir / "fraud_injected" / "fraud_labels.csv").exists()

    assert main(["validate", "--run-dir", str(run_dir / "fraud_injected")]) == 0
    assert (run_dir / "fraud_injected" / "validation_report_v2.json").exists()
    assert (run_dir / "fraud_injected" / "validation_report_v2.md").exists()

    feature_dir = tmp_path / "features"
    assert main(["build-features", "--run-dir", str(run_dir), "--output-dir", str(feature_dir)]) == 0
    mart = feature_dir / "feature_mart_claim_level.csv"
    assert mart.exists()

    ml_cfg = MLConfig(models=["DummyClassifier", "LogisticRegression"], top_k_values=[0.05], calibration_enabled=False)
    ml_cfg_path = tmp_path / "ml.yaml"
    ml_cfg.to_yaml(ml_cfg_path)
    experiment_dir = tmp_path / "experiment"
    assert main(["train", "--config", str(ml_cfg_path), "--feature-mart", str(mart), "--output-dir", str(experiment_dir)]) == 0
    assert (experiment_dir / "best_model.pkl").exists()

    assert main(["report", "--experiment-dir", str(experiment_dir)]) == 0
    assert (experiment_dir / "pr_auc_model_comparison.svg").exists()


def test_cli_generate_accepts_fraud_config(tmp_path):
    run_dir = tmp_path / "cli_fraud_run"
    gen_cfg = GenerationConfig.for_profile("tiny_test", seed=717, output_dir=run_dir)
    gen_cfg_path = tmp_path / "generation_with_fraud.yaml"
    gen_cfg.to_yaml(gen_cfg_path)

    fraud_cfg = FraudConfig(fraud_types=["duplicate_billing"], target_fraud_rate=0.05, seed=818)
    fraud_cfg_path = tmp_path / "fraud_for_generate.yaml"
    fraud_cfg.to_yaml(fraud_cfg_path)

    assert (
        main(
            [
                "generate",
                "--config",
                str(gen_cfg_path),
                "--fraud-config",
                str(fraud_cfg_path),
                "--project-root",
                str(PROJECT_ROOT),
            ]
        )
        == 0
    )
    assert (run_dir / "fraud_injected" / "fraud_labels.csv").exists()
    assert FraudConfig.from_yaml(run_dir / "fraud_config.yaml").enabled is True
    assert main(["validate", "--run-dir", str(run_dir)]) == 0
    report = pd.read_csv(run_dir / "validation_report_v2.csv")
    valid_claim_check = report[report.get("check", "").astype(str).eq("every label has valid claim")]
    assert not valid_claim_check.empty
    assert valid_claim_check["status"].eq("PASS").all()
