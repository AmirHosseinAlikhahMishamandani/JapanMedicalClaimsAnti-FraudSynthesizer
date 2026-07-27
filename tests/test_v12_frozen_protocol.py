import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse

from japan_claims_anti_fraud.config import MLConfig
from japan_claims_anti_fraud.features.leakage_scanner import feature_columns
from japan_claims_anti_fraud.ml.experiment_runner import run_experiment
from japan_claims_anti_fraud.ml.frozen_protocol import (
    CANONICAL_FRAUD_MECHANISMS,
    CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM,
    FinalTestVault,
    FrozenProtocolError,
    _enforce_development_minimums,
    _two_sided_binomial_p,
    temporal_protocol_split,
)
from japan_claims_anti_fraud.ml.topk_optimizer import top_k_indices
from japan_claims_anti_fraud.ml.models import get_model, make_tabular_pipeline
from japan_claims_anti_fraud.validation.readiness import (
    _exact_frozen_ablation_failures,
    _ml_artifact_checks,
)


def _dated_feature_mart(days: int = 72, rows_per_day: int = 4) -> pd.DataFrame:
    rows = []
    for day in range(days):
        date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=day)
        for offset in range(rows_per_day):
            is_fraud = int(offset == rows_per_day - 1)
            row_id = day * rows_per_day + offset
            rows.append(
                {
                    "claim_id": f"CLM-{row_id:06d}",
                    "patient_id": f"PAT-{row_id % 50:04d}",
                    "provider_id": f"PRV-{row_id % 18:03d}",
                    "claim_date": date.strftime("%Y-%m-%d"),
                    "is_fraud": is_fraud,
                    "fraud_type_label": ("type_a" if day % 2 == 0 else "type_b")
                    if is_fraud
                    else "",
                    "fraud_subtype_label": (
                        "exact_duplicate" if day % 2 == 0 else "higher_cost_same_family"
                    )
                    if is_fraud
                    else "",
                    "fraud_amount_yen": 12_000.0 if is_fraud else 0.0,
                    "amount_feature": float(100 + day + 80 * is_fraud),
                    "history_feature": float(day % 9),
                    "duration_days": float(row_id if day >= days - 10 else 0),
                    "category_feature": f"C{offset % 2}",
                }
            )
    return pd.DataFrame(rows)


def _config(**overrides) -> MLConfig:
    values = {
        "protocol_version": "v12_frozen_temporal",
        "experiment_mode": "manuscript",
        "split_strategy": "temporal",
        "models": ["DummyClassifier", "LogisticRegression"],
        "selection_objective": "pr_auc",
        "cv_objective": "pr_auc",
        "outer_folds": 2,
        "inner_folds": 2,
        "inner_trials": 1,
        "embargo_days": 1,
        "final_test_fraction": 0.15,
        "calibration_fraction": 0.15,
        "provider_guard_mode": "identity_feature_exclusion",
        "top_k_values": [0.01, 0.10],
        "ablation_enabled": True,
        "permutation_repeats": 2,
    }
    values.update(overrides)
    return MLConfig(**values)


def _confirmatory_binding() -> dict[str, object]:
    return {
        "schema_version": "confirmatory-protocol-binding-v1",
        "scenario_id": "confirmatory_seed_202611",
        "evidence_role": "independent_precommitted_confirmatory",
        "pooling_policy": "excluded_from_primary_multiseed_aggregate",
        "protocol_project_relative": "configs/confirmatory_protocol_202611.yaml",
        "protocol_sha256": "1" * 64,
        "preaccess_attestation_project_relative": (
            "confirmatory_preaccess_attestation.json"
        ),
        "preaccess_attestation_sha256": "2" * 64,
        "execution_git_commit": "3" * 40,
        "execution_git_tree": "4" * 40,
        "execution_fingerprint_sha256": "5" * 64,
        "bound_input_sha256": {"configs/example.yaml": "6" * 64},
    }


def test_dense_only_models_use_bounded_ordinal_encoding_and_guard():
    frame = pd.DataFrame(
        {
            "numeric": np.arange(120, dtype=float),
            "high_cardinality_signature": [f"SIG-{index:04d}" for index in range(120)],
        }
    )
    model = make_tabular_pipeline(get_model("HistGradientBoosting"), frame)
    transformed = model.named_steps["preprocess"].fit_transform(frame)

    assert model.preprocessing_plan_["strategy"] == "bounded_ordinal_dense"
    assert model.preprocessing_plan_["estimated_output_feature_count"] == 2
    assert model.preprocessing_plan_["estimated_dense_cells"] == 240
    assert model.preprocessing_plan_["guard_status"] == "PASS"
    assert transformed.shape == (120, 2)
    assert not issparse(transformed)

    with pytest.raises(MemoryError, match="exceeding the predeclared limit"):
        make_tabular_pipeline(
            get_model("HistGradientBoosting"),
            frame,
            max_dense_cells=239,
        )


def test_catboost_family_keeps_sparse_one_hot_preprocessing():
    fake_catboost = type("CatBoostClassifier", (), {})()
    frame = pd.DataFrame(
        {
            "numeric": np.arange(120, dtype=float),
            "high_cardinality_signature": [f"SIG-{index:04d}" for index in range(120)],
        }
    )
    pipeline = make_tabular_pipeline(fake_catboost, frame)
    transformed = pipeline.named_steps["preprocess"].fit_transform(frame)

    assert pipeline.preprocessing_plan_["strategy"] == "sparse_one_hot"
    assert pipeline.preprocessing_plan_["estimated_dense_cells"] == 0
    assert issparse(transformed)


def test_manuscript_config_uses_identity_guard_for_same_provider_temporal_deployment():
    config = MLConfig.from_yaml("configs/ml_manuscript_v12.yaml")

    assert config.provider_guard_mode == "identity_feature_exclusion"
    assert config.group_col == ""
    assert config.minimum_fraud_labels == 1000
    assert config.minimum_fraud_labels_per_type == 100
    assert config.minimum_development_fraud_labels == 400
    assert config.minimum_development_fraud_labels_per_observed_mechanism == 40


def test_development_gate_is_separate_from_full_generation_contract_and_uses_no_full_labels():
    development = _dated_feature_mart()
    full_without_labels = development.drop(columns=["is_fraud"])
    config = _config(
        minimum_fraud_labels=1000,
        minimum_fraud_labels_per_type=100,
        minimum_development_fraud_labels=70,
        minimum_development_fraud_labels_per_observed_mechanism=30,
    )

    gates = _enforce_development_minimums(full_without_labels, development, config)

    assert gates["full_generated_dataset"]["minimum_total_fraud_labels"] == 1000
    assert (
        gates["full_generated_dataset"]["minimum_fraud_labels_per_configured_mechanism"]
        == 100
    )
    assert gates["full_generated_dataset"]["rechecked_in_ml"] is False
    assert gates["development_partition"]["observed_total_fraud_labels"] == 72
    assert gates["development_partition"]["observed_mechanism_counts"] == {
        "type_a": 36,
        "type_b": 36,
    }
    assert gates["development_partition"]["final_test_labels_examined"] is False


def test_production_v12_development_gate_passes_exact_scope_without_full_labels():
    mechanisms = [f"mechanism_{index}" for index in range(9)]
    mechanism_labels = np.repeat(mechanisms, 45)
    development = pd.DataFrame(
        {
            "is_fraud": np.r_[
                np.ones(len(mechanism_labels), dtype=int), np.zeros(95, dtype=int)
            ],
            "fraud_type_label": np.r_[mechanism_labels, np.repeat("", 95)],
        }
    )
    full_without_labels = pd.DataFrame(index=np.arange(100_000))

    gates = _enforce_development_minimums(
        full_without_labels,
        development,
        MLConfig.from_yaml("configs/ml_manuscript_v12.yaml"),
    )

    assert gates["development_partition"]["minimum_total_fraud_labels"] == 400
    assert (
        gates["development_partition"]["minimum_fraud_labels_per_observed_mechanism"]
        == 40
    )
    assert gates["development_partition"]["observed_total_fraud_labels"] == 405
    assert set(
        gates["development_partition"]["observed_mechanism_counts"].values()
    ) == {45}


def test_development_gate_rejects_insufficient_total_or_observed_mechanism_support():
    development = _dated_feature_mart()
    full_without_labels = development.drop(columns=["is_fraud"])

    with pytest.raises(
        FrozenProtocolError, match="Development-only eligibility gate requires"
    ):
        _enforce_development_minimums(
            full_without_labels,
            development,
            _config(minimum_development_fraud_labels=73),
        )
    with pytest.raises(FrozenProtocolError, match="observed fraud mechanisms below"):
        _enforce_development_minimums(
            full_without_labels,
            development,
            _config(minimum_development_fraud_labels_per_observed_mechanism=37),
        )


def test_temporal_protocol_split_has_two_embargoes_and_disjoint_rows():
    frame = _dated_feature_mart()
    split = temporal_protocol_split(frame, _config())
    dates = pd.to_datetime(frame["claim_date"])
    final_indices = set(
        frame.index[
            dates.between(
                pd.Timestamp(split.final_test_start),
                pd.Timestamp(split.final_test_end),
            )
        ]
    )

    partitions = [
        set(split.train_idx),
        set(split.calibration_idx),
        final_indices,
        set(split.excluded_idx),
    ]
    assert set.union(*partitions) == set(frame.index)
    for left in range(len(partitions)):
        for right in range(left + 1, len(partitions)):
            assert partitions[left].isdisjoint(partitions[right])
    assert pd.Timestamp(split.train_end) < pd.Timestamp(split.calibration_start)
    assert pd.Timestamp(split.calibration_end) < pd.Timestamp(split.final_test_start)
    assert split.final_test_rows == len(final_indices)
    assert not hasattr(split, "final_test_idx")
    assert split.provider_audit["computed_without_target_labels"] is True
    assert (
        split.provider_audit["final_partition_status"]
        == "SEALED_UNTIL_FINAL_TEST_ACCESS"
    )
    assert (
        split.provider_audit["final_partition_rows_or_identities_examined"]
        is False
    )


def test_top_k_ties_use_stable_ids_instead_of_row_position():
    scores = np.array([0.9, 0.9, 0.9])
    stable_ids = np.array(["C", "A", "B"])
    assert top_k_indices(scores, 2, stable_ids=stable_ids).tolist() == [1, 2]


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_audited_feature_mart(path, frame):
    frame.to_csv(path, index=False)
    provenance_path = path.parent / "model_categorical_value_provenance.csv"
    vocabulary_path = (
        path.parent / "clean_vs_injected_categorical_vocabulary.csv"
    )
    fraud_created_path = path.parent / "fraud_created_model_value_audit.csv"
    remediation_audit_path = (
        path.parent / "episode_semantics_remediation_audit.csv"
    )
    remediation_summary_path = (
        path.parent / "episode_semantics_remediation_summary.json"
    )
    pd.DataFrame(
        columns=["claim_id", "source_claim_id", "status"]
    ).to_csv(remediation_audit_path, index=False)
    remediation_summary_path.write_text(
        json.dumps(
            {
                "schema_version": (
                    "episode-semantics-remediation-summary-v1"
                ),
                "status": "PASS",
                "target_or_evaluation_labels_used": False,
                "row_count": 0,
                "raw_private_audit_sha256": _sha256(
                    remediation_audit_path
                ),
                "row_level_identifiers_in_public_summary": False,
            }
        ),
        encoding="utf-8",
    )
    provenance = pd.DataFrame(
        [
            {
                "feature_name": "category_feature",
                "category_value": value,
                "model_visible_status": "MODEL_VISIBLE",
                "allowed_status": "ALLOWED",
                "scientific_rationale": "Synthetic ordinary test category.",
                "final_disposition": "RETAINED_IN_MODEL",
            }
            for value in sorted(frame["category_feature"].astype(str).unique())
        ]
    )
    provenance.to_csv(provenance_path, index=False, encoding="utf-8-sig")
    provenance.to_csv(vocabulary_path, index=False, encoding="utf-8-sig")
    provenance.iloc[0:0].to_csv(
        fraud_created_path, index=False, encoding="utf-8-sig"
    )
    features = feature_columns(frame)
    contract = {
        "schema_version": "final-feature-contract-audit-v1",
        "status": "PASS",
        "fail_closed": True,
        "default_injected_only_action": "block_run",
        "blocked_model_value_count": 0,
        "missing_policy_features": [],
        "missing_projection_features": [],
        "feature_retention_decision_uses_final_period_labels": False,
        "evaluation_target_column_read_for_contract_decision": False,
        "feature_mart_filename": path.name,
        "feature_mart_sha256": _sha256(path),
        "final_model_features": features,
        "final_model_feature_count": len(features),
        "categorical_model_features": ["category_feature"],
        "categorical_artifact_sha256": {
            provenance_path.name: _sha256(provenance_path),
            vocabulary_path.name: _sha256(vocabulary_path),
            fraud_created_path.name: _sha256(fraud_created_path),
        },
        "episode_semantics_remediation": {
            "status": "PASS",
            "target_or_evaluation_labels_used": False,
            "raw_private_audit_sha256": _sha256(
                remediation_audit_path
            ),
            "public_summary_sha256": _sha256(
                remediation_summary_path
            ),
        },
    }
    (path.parent / "final_feature_contract_audit.json").write_text(
        json.dumps(contract),
        encoding="utf-8",
    )


def _canonical_sha256(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _minimal_freeze(tmp_path):
    feature_mart = tmp_path / "feature_mart.csv"
    split_manifest = tmp_path / "split_manifest.json"
    resolved_config = tmp_path / "resolved_ml_config.json"
    feature_contract = tmp_path / "final_feature_contract_audit.json"
    remediation_audit = (
        tmp_path / "episode_semantics_remediation_audit.csv"
    )
    remediation_summary = (
        tmp_path / "episode_semantics_remediation_summary.json"
    )
    transformed_audit = tmp_path / "fitted_transformed_feature_audit.csv"
    transformed_contract = tmp_path / "fitted_transformed_feature_contract.json"
    feature_mart.write_text("claim_id,is_fraud\nC1,0\n", encoding="utf-8")
    split_manifest.write_text("{}", encoding="utf-8")
    resolved_config.write_text("{}", encoding="utf-8")
    feature_contract.write_text('{"status":"PASS"}', encoding="utf-8")
    remediation_audit.write_text(
        "claim_id,source_claim_id,status\n",
        encoding="utf-8",
    )
    remediation_summary.write_text(
        json.dumps(
            {
                "status": "PASS",
                "target_or_evaluation_labels_used": False,
                "raw_private_audit_sha256": _sha256(
                    remediation_audit
                ),
                "row_level_identifiers_in_public_summary": False,
            }
        ),
        encoding="utf-8",
    )
    transformed_audit.write_text(
        "position,transformed_feature_name\n0,num__feature\n",
        encoding="utf-8",
    )
    transformed_contract.write_text('{"status":"PASS"}', encoding="utf-8")
    input_fingerprints = {
        "feature_mart_sha256": _sha256(feature_mart),
        "final_feature_contract_sha256": _sha256(feature_contract),
        "episode_semantics_remediation_audit_sha256": _sha256(
            remediation_audit
        ),
        "episode_semantics_remediation_summary_sha256": _sha256(
            remediation_summary
        ),
        "fitted_transformed_feature_audit_sha256": _sha256(
            transformed_audit
        ),
        "fitted_transformed_feature_contract_sha256": _sha256(
            transformed_contract
        ),
        "split_manifest_sha256": _sha256(split_manifest),
        "resolved_ml_config_sha256": _sha256(resolved_config),
    }
    freeze = tmp_path / "frozen_policy.json"
    freeze.write_text(
        json.dumps(
            {
                "protocol_version": "v12_frozen_temporal",
                "feature_mart": str(feature_mart.resolve()),
                "feature_mart_sha256": _sha256(feature_mart),
                "final_feature_contract_sha256": _sha256(
                    feature_contract
                ),
                "episode_semantics_remediation_audit_sha256": _sha256(
                    remediation_audit
                ),
                "episode_semantics_remediation_summary_sha256": _sha256(
                    remediation_summary
                ),
                "fitted_transformed_feature_audit_sha256": _sha256(
                    transformed_audit
                ),
                "fitted_transformed_feature_contract_sha256": _sha256(
                    transformed_contract
                ),
                "split_manifest_sha256": _sha256(split_manifest),
                "resolved_ml_config_sha256": _sha256(resolved_config),
                "input_fingerprints": input_fingerprints,
                "input_fingerprint_sha256": _canonical_sha256(input_fingerprints),
            }
        ),
        encoding="utf-8",
    )
    return freeze


def test_final_test_vault_rejects_second_access_across_new_instances(tmp_path):
    freeze = _minimal_freeze(tmp_path)
    ledger = tmp_path / "scenario" / "final_test_access.json"
    vault = FinalTestVault(np.array([1, 2, 3]), ledger_path=ledger)
    assert vault.open(freeze).tolist() == [1, 2, 3]
    reserved = json.loads(ledger.read_text(encoding="utf-8"))
    assert reserved["status"] == "FINAL_TEST_ACCESS_RESERVED"
    assert reserved["access_count"] == 1
    assert reserved["freeze_sha256"] == _sha256(freeze)
    assert reserved["split_manifest_sha256"] == _sha256(
        tmp_path / "split_manifest.json"
    )
    assert reserved["resolved_ml_config_sha256"] == _sha256(
        tmp_path / "resolved_ml_config.json"
    )
    assert reserved["feature_mart_sha256"] == _sha256(tmp_path / "feature_mart.csv")
    freeze_payload = json.loads(freeze.read_text(encoding="utf-8"))
    assert (
        reserved["input_fingerprint_sha256"]
        == freeze_payload["input_fingerprint_sha256"]
    )

    # A process-equivalent new vault cannot reopen a reservation left by a
    # failed post-open evaluation.
    with pytest.raises(ValueError, match="already been accessed"):
        vault.open(freeze)
    with pytest.raises(ValueError, match="already been reserved or accessed"):
        FinalTestVault(np.array([1, 2, 3]), ledger_path=ledger).open(freeze)

    completed = vault.mark_complete(freeze)
    assert completed["status"] == "FINAL_TEST_EVALUATED_ONCE"
    assert completed["evaluation_completed_at"]
    assert json.loads(ledger.read_text(encoding="utf-8")) == completed


def test_final_test_vault_refuses_tampered_frozen_inputs_before_reserving(tmp_path):
    freeze = _minimal_freeze(tmp_path)
    ledger = tmp_path / "durable" / "access.json"
    (tmp_path / "split_manifest.json").write_text('{"tampered":true}', encoding="utf-8")

    with pytest.raises(FrozenProtocolError, match="split-manifest fingerprint"):
        FinalTestVault(np.array([1, 2, 3]), ledger_path=ledger).open(freeze)

    assert not ledger.exists()


def test_exact_binomial_p_value_scales_to_large_final_partition():
    assert _two_sided_binomial_p(15_000, 30_000) == pytest.approx(1.0)
    assert 0.0 <= _two_sided_binomial_p(100, 30_000) <= 1.0


def test_frozen_experiment_selects_before_single_final_access(tmp_path):
    mart = tmp_path / "feature_mart_claim_level.csv"
    _write_audited_feature_mart(mart, _dated_feature_mart())
    output = tmp_path / "experiment"
    external_ledger = tmp_path / "scenario-state" / "final_test_access_ledger.json"

    config = _config()
    preaccess_checks = []

    def assert_final_indices_are_not_published() -> None:
        preaccess_checks.append(True)
        assert not (output / "final_test_claim_ids.csv").exists()
        assert not (output / "fold_assignment.csv").exists()
        assert not (output / "entity_overlap_audit.csv").exists()
        assert not external_ledger.exists()

    manifest = run_experiment(
        mart,
        output,
        config,
        final_test_ledger_path=external_ledger,
        confirmatory_protocol_binding=_confirmatory_binding(),
        pre_final_access_validator=assert_final_indices_are_not_published,
    )

    assert len(preaccess_checks) == 2
    assert manifest["protocol_version"] == "v12_frozen_temporal"
    assert manifest["final_test_access_count"] == 1
    access = json.loads((output / "final_test_access.json").read_text(encoding="utf-8"))
    assert access["access_count"] == 1
    assert access["status"] == "FINAL_TEST_EVALUATED_ONCE"
    assert access["evaluation_completed_at"]
    assert access["confirmatory_scenario_id"] == "confirmatory_seed_202611"
    assert access["confirmatory_protocol_binding_sha256"]
    assert access == json.loads(external_ledger.read_text(encoding="utf-8"))
    assert (output / "final_test_claim_ids.csv").is_file()
    assert (output / "fold_assignment.csv").is_file()
    freeze = json.loads((output / "frozen_policy.json").read_text(encoding="utf-8"))
    assert freeze["final_test_labels_examined_before_freeze"] is False
    assert freeze["confirmatory_protocol_binding"] == _confirmatory_binding()
    assert (
        freeze["input_fingerprints"]["confirmatory_protocol_binding_sha256"]
        == access["confirmatory_protocol_binding_sha256"]
    )
    assert manifest["confirmatory_protocol_binding"] == _confirmatory_binding()
    assert (
        manifest["confirmatory_protocol_binding_sha256"]
        == access["confirmatory_protocol_binding_sha256"]
    )
    assert freeze["eligibility_gates"] == manifest["eligibility_gates"]
    assert freeze["eligibility_gates"]["development_partition"]["status"] == "PASS"
    assert (
        freeze["eligibility_gates"]["development_partition"][
            "final_test_labels_examined"
        ]
        is False
    )
    assert freeze["provider_guard"]["provider_disjoint_partitions_required"] is False
    assert freeze["resolved_ml_config"] == config.to_dict()
    assert freeze["resolved_ml_config_sha256"] == _sha256(
        output / "resolved_ml_config.json"
    )
    assert freeze["input_fingerprints"]["ablation_metrics_sha256"] == _sha256(
        output / "ablation_metrics.csv"
    )
    preprocessing_plans = json.loads(
        (output / "preprocessing_plans.json").read_text(encoding="utf-8")
    )
    assert preprocessing_plans["all_candidate_guards_passed"] is True
    assert set(preprocessing_plans["candidate_models"]) == set(config.models)
    assert all(
        plan["guard_status"] == "PASS"
        for plan in preprocessing_plans["candidate_models"].values()
    )
    assert freeze["preprocessing_plans_sha256"] == _sha256(
        output / "preprocessing_plans.json"
    )
    assert manifest["preprocessing_plans_sha256"] == _sha256(
        output / "preprocessing_plans.json"
    )
    assert freeze["input_fingerprint_sha256"]
    assert {"ablation.py", "calibration.py", "datasets.py", "models.py"}.issubset(
        freeze["frozen_evaluation_code_sha256"]
    )
    ablation_plan = freeze["declared_ablation_plan"]
    assert ablation_plan["declared_before_final_test_access"] is True
    assert ablation_plan["executed_before_final_test_access"] is True
    assert ablation_plan["amount_only_condition_declared"] is True
    assert "only_amount" in ablation_plan["experiments"]
    assert ablation_plan["metrics_sha256"] == _sha256(output / "ablation_metrics.csv")
    assert "only_amount" in set(
        pd.read_csv(output / "ablation_metrics.csv")["ablation_group"]
    )
    split_manifest = json.loads(
        (output / "split_manifest.json").read_text(encoding="utf-8")
    )
    assert (
        split_manifest["partitions"]["final_test"]["label_status"]
        == "SEALED_UNTIL_FINAL_TEST_ACCESS"
    )
    assert "positives" not in split_manifest["partitions"]["final_test"]
    frozen_features = json.loads(
        (output / "frozen_feature_list.json").read_text(encoding="utf-8")
    )
    assert "duration_days" not in frozen_features["features"]
    assert "provider_id" not in frozen_features["features"]
    assert "patient_id" not in frozen_features["features"]
    assert "fraud_subtype_label" not in frozen_features["features"]
    identity_guard = frozen_features["entity_identity_guard"]
    assert identity_guard["guard_applied"] is True
    assert identity_guard["identity_columns_retained_after_guard"] == []
    assert identity_guard["recurring_entities_retained_across_time_partitions"] is True
    provider_guard = split_manifest["provider_guard"]
    assert provider_guard["provider_disjoint_partitions_required"] is False
    assert provider_guard["recurring_providers_retained_across_partitions"] is True
    overlap = pd.read_csv(output / "entity_overlap_audit.csv")
    assert set(overlap["entity"]) == {"provider", "patient"}
    assert set(overlap["comparison"]) == {
        "train_vs_calibration",
        "development_vs_final_test",
    }
    assert overlap["computed_without_target_labels"].all()
    assert not overlap["used_for_model_selection"].any()
    assert (
        overlap.loc[
            (overlap["entity"] == "provider")
            & (overlap["comparison"] == "development_vs_final_test"),
            "overlap_unique_entities",
        ].iloc[0]
        > 0
    )
    final_evidence = json.loads(
        (output / "final_test_partition_evidence.json").read_text(encoding="utf-8")
    )
    assert final_evidence["partition"]["label_status"] == "AVAILABLE"
    comparison = pd.read_csv(output / "model_comparison.csv")
    assert set(comparison["evaluation_scope"]) == {"development_nested_temporal_cv"}
    final_metrics = pd.read_csv(output / "metrics_summary.csv")
    assert set(final_metrics["evaluation_scope"]) == {
        "untouched_final_temporal_interval"
    }
    assert pd.read_csv(output / "inner_cv_trials.csv")["outer_fold"].nunique() == 2
    assert (
        pd.read_csv(output / "outer_fold_predictions.csv")["selected_hyperparameters"]
        .notna()
        .all()
    )
    per_mechanism = pd.read_csv(output / "per_mechanism_metrics.csv")
    observed_extension = per_mechanism[
        (per_mechanism["label_level"] == "mechanism")
        & per_mechanism["label_value"].isin({"type_a", "type_b"})
    ]
    assert set(observed_extension["status"]) == {"RUN"}
    canonical_mechanisms = per_mechanism[
        (per_mechanism["label_level"] == "mechanism")
        & per_mechanism["canonical_taxonomy_member"]
    ]
    assert set(canonical_mechanisms["label_value"]) == set(CANONICAL_FRAUD_MECHANISMS)
    assert set(canonical_mechanisms["status"]) == {"NO_FINAL_SUPPORT"}
    canonical_subtypes = per_mechanism[
        (per_mechanism["label_level"] == "subtype")
        & per_mechanism["canonical_taxonomy_member"]
    ]
    expected_subtypes = {
        subtype
        for subtypes in CANONICAL_FRAUD_SUBTYPES_BY_MECHANISM.values()
        for subtype in subtypes
    }
    assert set(canonical_subtypes["label_value"]) == expected_subtypes
    supported_subtypes = canonical_subtypes[
        canonical_subtypes["label_value"].isin(
            {"exact_duplicate", "higher_cost_same_family"}
        )
    ]
    assert set(supported_subtypes["status"]) == {"RUN"}
    assert supported_subtypes["positive_claims"].gt(0).all()
    assert supported_subtypes["label_source_column"].eq("fraud_subtype_label").all()
    unsupported_subtypes = canonical_subtypes[
        ~canonical_subtypes["label_value"].isin(
            {"exact_duplicate", "higher_cost_same_family"}
        )
    ]
    assert set(unsupported_subtypes["status"]) == {"NO_FINAL_SUPPORT"}
    assert (
        unsupported_subtypes["skip_reason"]
        .eq("zero_positive_claims_for_category_in_opened_final_interval")
        .all()
    )
    all_features_ablation = pd.read_csv(output / "ablation_metrics.csv").query(
        "ablation_group == 'all_features'"
    )
    assert (
        all_features_ablation["feature_count"]
        .eq(frozen_features["feature_count"])
        .all()
    )
    assert (
        all_features_ablation["frozen_feature_count"]
        .eq(frozen_features["feature_count"])
        .all()
    )
    assert all_features_ablation["exact_frozen_feature_schema"].all()
    assert (
        all_features_ablation["selected_features"]
        .map(lambda value: json.loads(value) == frozen_features["features"])
        .all()
    )
    assert (output / "amount_blind_metrics.csv").is_file()
    readiness_checks = []
    _ml_artifact_checks(output, readiness_checks, "manuscript")
    eligibility_check = next(
        row
        for row in readiness_checks
        if row["check"].startswith("ml_eligibility_gate_scope_and_provenance:")
    )
    assert eligibility_check["status"] == "PASS"
    exact_ablation_check = next(
        row
        for row in readiness_checks
        if row["check"].startswith("ml_ablation_exact_frozen_schema:")
    )
    category_support_check = next(
        row
        for row in readiness_checks
        if row["check"].startswith("ml_final_category_support_reconciles:")
    )
    assert exact_ablation_check["status"] == "PASS"
    assert category_support_check["status"] == "PASS"

    ablation_path = output / "ablation_metrics.csv"
    original_ablation = ablation_path.read_bytes()
    tampered_ablation = pd.read_csv(ablation_path)
    all_features_mask = tampered_ablation["ablation_group"].eq("all_features")
    tampered_ablation.loc[all_features_mask, "feature_count"] = (
        frozen_features["feature_count"] + 1
    )
    tampered_ablation.loc[all_features_mask, "selected_features"] = json.dumps(
        [*frozen_features["features"], "_source_index"]
    )
    tampered_ablation.to_csv(ablation_path, index=False)
    tampered_freeze = json.loads(json.dumps(freeze))
    tampered_freeze["declared_ablation_plan"]["metrics_sha256"] = _sha256(ablation_path)
    semantic_failures = _exact_frozen_ablation_failures(
        output,
        tampered_freeze,
        manifest,
    )
    assert any("schema_mismatch" in failure for failure in semantic_failures)
    tampered_checks = []
    _ml_artifact_checks(output, tampered_checks, "manuscript")
    assert (
        next(
            row
            for row in tampered_checks
            if row["check"].startswith("ml_ablation_exact_frozen_schema:")
        )["status"]
        == "FAIL"
    )

    legacy_ablation = tampered_ablation.drop(
        columns=[
            "frozen_feature_count",
            "selected_features",
            "exact_frozen_feature_schema",
        ]
    )
    legacy_ablation.to_csv(ablation_path, index=False)
    tampered_freeze["declared_ablation_plan"]["metrics_sha256"] = _sha256(ablation_path)
    legacy_failures = _exact_frozen_ablation_failures(
        output,
        tampered_freeze,
        manifest,
    )
    assert any("missing_columns" in failure for failure in legacy_failures)
    ablation_path.write_bytes(original_ablation)

    per_mechanism_path = output / "per_mechanism_metrics.csv"
    tampered_categories = pd.read_csv(per_mechanism_path)
    subtype_mask = tampered_categories["label_level"].eq("subtype")
    tampered_categories.loc[subtype_mask, "status"] = "NO_FINAL_SUPPORT"
    tampered_categories.loc[subtype_mask, "positive_claims"] = 0
    tampered_categories.loc[subtype_mask, "label_source_column"] = ""
    tampered_categories.loc[subtype_mask, "skip_reason"] = (
        "no_subtype_label_column_available_in_final_feature_mart"
    )
    tampered_categories.to_csv(per_mechanism_path, index=False)
    manifest_path = output / "experiment_manifest.json"
    tampered_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered_manifest["per_mechanism_metrics_sha256"] = _sha256(per_mechanism_path)
    manifest_path.write_text(json.dumps(tampered_manifest), encoding="utf-8")
    tampered_checks = []
    _ml_artifact_checks(output, tampered_checks, "manuscript")
    assert (
        next(
            row
            for row in tampered_checks
            if row["check"].startswith("ml_final_category_support_reconciles:")
        )["status"]
        == "FAIL"
    )


def test_confirmatory_protocol_binding_rejects_tampering_before_access(tmp_path):
    mart = tmp_path / "feature_mart_claim_level.csv"
    _write_audited_feature_mart(mart, _dated_feature_mart())
    binding = _confirmatory_binding()
    binding["protocol_sha256"] = "not-a-sha256"

    with pytest.raises(FrozenProtocolError, match="invalid protocol_sha256"):
        run_experiment(
            mart,
            tmp_path / "experiment",
            _config(),
            final_test_ledger_path=tmp_path / "ledger.json",
            confirmatory_protocol_binding=binding,
        )

    assert not (tmp_path / "ledger.json").exists()


def test_frozen_experiment_fails_before_training_when_subtype_metadata_is_missing(
    tmp_path,
):
    mart = tmp_path / "feature_mart_claim_level.csv"
    _write_audited_feature_mart(
        mart,
        _dated_feature_mart().drop(columns=["fraud_subtype_label"]),
    )
    output = tmp_path / "experiment"
    external_ledger = tmp_path / "scenario-state" / "final_test_access_ledger.json"

    with pytest.raises(
        FrozenProtocolError, match="missing columns: .*fraud_subtype_label"
    ):
        run_experiment(
            mart,
            output,
            _config(),
            final_test_ledger_path=external_ledger,
        )

    assert not external_ledger.exists()
    assert not (output / "fold_metrics.csv").exists()


def test_frozen_experiment_fails_before_training_when_positive_subtype_metadata_is_blank(
    tmp_path,
):
    mart = tmp_path / "feature_mart_claim_level.csv"
    frame = _dated_feature_mart()
    frame.loc[frame["is_fraud"].eq(1), "fraud_subtype_label"] = ""
    _write_audited_feature_mart(mart, frame)
    output = tmp_path / "experiment"
    external_ledger = tmp_path / "scenario-state" / "final_test_access_ledger.json"

    with pytest.raises(
        FrozenProtocolError,
        match="fraud-positive rows without non-blank subtype metadata",
    ):
        run_experiment(
            mart,
            output,
            _config(),
            final_test_ledger_path=external_ledger,
        )

    assert not external_ledger.exists()
    assert not (output / "fold_metrics.csv").exists()


def test_frozen_experiment_fails_immediately_after_vault_open_for_final_only_blank_subtype(
    tmp_path,
):
    mart = tmp_path / "feature_mart_claim_level.csv"
    frame = _dated_feature_mart()
    split = temporal_protocol_split(frame, _config())
    dates = pd.to_datetime(frame["claim_date"])
    final_positive = (
        dates.between(
            pd.Timestamp(split.final_test_start),
            pd.Timestamp(split.final_test_end),
        )
        & frame["is_fraud"].eq(1)
    )
    frame.loc[final_positive, "fraud_subtype_label"] = ""
    _write_audited_feature_mart(mart, frame)
    output = tmp_path / "experiment"
    external_ledger = tmp_path / "scenario-state" / "final_test_access_ledger.json"

    with pytest.raises(
        FrozenProtocolError,
        match="opened final temporal interval.*non-blank subtype metadata",
    ):
        run_experiment(
            mart,
            output,
            _config(),
            final_test_ledger_path=external_ledger,
        )

    assert (output / "frozen_policy.json").is_file()
    reserved = json.loads(external_ledger.read_text(encoding="utf-8"))
    assert reserved["status"] == "FINAL_TEST_ACCESS_RESERVED"
    assert reserved["access_count"] == 1
    assert reserved["evaluation_completed_at"] == ""
    assert not (output / "final_test_partition_evidence.json").exists()
    assert not (output / "metrics_summary.csv").exists()
