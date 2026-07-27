import pytest

from japan_claims_anti_fraud.config import FraudConfig, GenerationConfig, MLConfig, ValidationConfig


def test_generation_config_validates_positive_counts(tmp_path):
    with pytest.raises(ValueError):
        GenerationConfig(n_patients=0, n_episodes=100, output_dir=tmp_path)
    with pytest.raises(ValueError):
        GenerationConfig(n_patients=100, n_episodes=-1, output_dir=tmp_path)


def test_fraud_config_rejects_invalid_fraud_rate():
    with pytest.raises(ValueError):
        FraudConfig(target_fraud_rate=-0.01)
    with pytest.raises(ValueError):
        FraudConfig(target_fraud_rate=1.01)


def test_ml_config_rejects_unknown_split_strategy():
    with pytest.raises(ValueError):
        MLConfig(split_strategy="leaky_random_by_claim_id")


def test_ml_config_accepts_nested_cv_yaml(tmp_path):
    path = tmp_path / "ml.yaml"
    path.write_text(
        "\n".join(
            [
                'target_col: "is_fraud"',
                'split_strategy: "random_stratified"',
                "models:",
                "  - LogisticRegression",
                "cv:",
                "  enabled: true",
                "  outer_folds: 3",
                "  inner_folds: 2",
                "  inner_trials: 4",
                '  objective: "fraud_amount_recovered_at_1pct"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    config = MLConfig.from_yaml(path)
    assert config.cv_enabled is True
    assert config.outer_folds == 3
    assert config.inner_folds == 2
    assert config.inner_trials == 4
    assert config.cv_objective == "fraud_amount_recovered_at_1pct"


def test_ml_manuscript_config_has_required_models():
    config = MLConfig.from_yaml("configs/ml_manuscript.yaml")
    required = {
        "DummyClassifier",
        "LogisticRegression",
        "RandomForest",
        "ExtraTrees",
        "HistGradientBoosting",
        "IsolationForest",
        "XGBoost",
        "LightGBM",
        "CatBoost",
    }
    assert required.issubset(set(config.models))
    assert config.cv_enabled is True
    assert config.outer_folds == 5
    assert config.inner_folds == 3
    assert config.inner_trials == 20


def test_explicit_v12_manuscript_profiles_preserve_legacy_profiles():
    legacy_ml = MLConfig.from_yaml("configs/ml_manuscript.yaml")
    v12_ml = MLConfig.from_yaml("configs/ml_manuscript_v12.yaml")
    v12_fraud = FraudConfig.from_yaml("configs/manuscript_fraud_v12.yaml")
    v12_generation = GenerationConfig.from_yaml("configs/manuscript_generation_v12.yaml")
    v12_validation = ValidationConfig.from_yaml("configs/validation_config_v12.yaml")

    assert legacy_ml.group_col == "provider_id"
    assert v12_ml.protocol_version == "v12_frozen_temporal"
    assert v12_ml.provider_guard_mode == "identity_feature_exclusion"
    assert v12_ml.group_col == ""
    assert v12_ml.minimum_fraud_labels == 1000
    assert v12_ml.minimum_fraud_labels_per_type == 100
    assert v12_ml.minimum_development_fraud_labels == 400
    assert v12_ml.minimum_development_fraud_labels_per_observed_mechanism == 40
    assert v12_fraud.schema_version == "2.0"
    assert v12_fraud.target_requested_mutation_event_rate == 0.03
    assert v12_generation.n_patients == 50_000
    assert v12_generation.n_episodes == 150_000
    assert v12_validation.strict_age_compatibility is True
    assert v12_validation.strict_sex_compatibility is True
    assert v12_validation.separate_clean_injected_validation is True


def test_harder_challenge_uses_less_separable_difficulty_controls():
    challenge = FraudConfig.from_yaml("configs/revision_fraud_challenge.yaml")

    assert challenge.fraud_difficulty_scenario == "harder_challenge"
    assert challenge.upcoding_max_amount_multiplier == 1.5
    assert challenge.drug_overprescribing_max_amount_multiplier == 1.75
    assert challenge.near_duplicate_max_amount_multiplier == 1.25
    assert challenge.near_duplicate_quantity_perturbation_probability == 0.10
    assert challenge.overuse_peer_rate_multiplier == 1.10
    assert challenge.overuse_max_tests_per_claim == 1


def test_manuscript_generation_config_exists_and_targets_release_run():
    config = GenerationConfig.from_yaml("configs/manuscript_generation.yaml")
    assert config.n_patients >= 50000
    assert config.n_episodes >= 150000
    assert str(config.output_dir) == "outputs/generation_runs/manuscript"
    assert config.fast_test_mode is False
    assert config.write_parquet is True


def test_ml_smoke_config_completes_quickly_shape():
    config = MLConfig.from_yaml("configs/ml_smoke.yaml")
    assert config.models == ["DummyClassifier", "LogisticRegression"]
    assert config.top_k_values == [0.05]
    assert config.calibration_enabled is False
    assert config.cv_enabled is False


def test_config_roundtrip_yaml_json(tmp_path):
    generation = GenerationConfig(
        n_patients=500,
        n_episodes=1200,
        seed=42,
        output_dir=tmp_path / "synthetic output",
    )
    fraud = FraudConfig(target_fraud_rate=0.05, fraud_types=["duplicate_billing", "upcoding"], seed=99)
    ml = MLConfig(split_strategy="provider_group", models=["LogisticRegression"], top_k_values=[0.01, 0.05])

    for config in [generation, fraud, ml]:
        json_path = tmp_path / f"{config.__class__.__name__}.json"
        yaml_path = tmp_path / f"{config.__class__.__name__}.yaml"
        config.to_json(json_path)
        config.to_yaml(yaml_path)
        assert config.__class__.from_json(json_path) == config
        assert config.__class__.from_yaml(yaml_path) == config


def test_config_seed_reproducibility(tmp_path):
    first = GenerationConfig(n_patients=500, n_episodes=1200, seed=42, output_dir=tmp_path / "a")
    second = GenerationConfig.from_dict(first.to_dict())
    assert second.seed == first.seed
    assert second == first
