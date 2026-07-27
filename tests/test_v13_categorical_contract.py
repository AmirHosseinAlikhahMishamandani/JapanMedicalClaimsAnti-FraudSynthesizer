import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from japan_claims_anti_fraud.features.categorical_provenance import (
    PROVENANCE_COLUMNS,
    CategoricalProvenanceError,
    assert_categorical_contract_passes,
    audit_categorical_values,
    load_categorical_policy,
    write_categorical_provenance_artifacts,
)
from japan_claims_anti_fraud.features.feature_mart_builder import (
    restore_source_clinical_episode_semantics,
)
from japan_claims_anti_fraud.features.leakage_scanner import scan_feature_columns
from japan_claims_anti_fraud.ml.frozen_protocol import (
    FrozenProtocolError,
    _write_fitted_transformed_feature_audit,
)
from japan_claims_anti_fraud.ml.models import get_model, make_tabular_pipeline


POLICY_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "model_categorical_value_policy_v13.yaml"
)
MODEL_CATEGORICAL_FEATURES = [
    "care_setting",
    "claim_type",
    "provider_specialty",
    "primary_diagnosis_group",
    "patient_sex",
    "patient_prefecture",
    "provider_type",
    "provider_prefecture",
    "episode_type",
]


def _projection(
    claim_ids: list[str],
    *,
    episode_types: list[str] | None = None,
) -> pd.DataFrame:
    row_count = len(claim_ids)
    episode_types = episode_types or ["outpatient_followup"] * row_count
    return pd.DataFrame(
        {
            "_claim_id": claim_ids,
            "_is_fraud": [0] * row_count,
            "care_setting": ["outpatient"] * row_count,
            "claim_type": ["followup"] * row_count,
            "provider_specialty": ["internal_medicine"] * row_count,
            "procedure_signature": ["PROC1"] * row_count,
            "drug_signature": ["__NONE__"] * row_count,
            "primary_diagnosis_group": ["I"] * row_count,
            "patient_sex": [
                "F" if index % 2 == 0 else "M" for index in range(row_count)
            ],
            "patient_prefecture": ["Tokyo"] * row_count,
            "provider_type": ["clinic"] * row_count,
            "provider_prefecture": ["Tokyo"] * row_count,
            "episode_type": episode_types,
        }
    )


def _audit(
    injected: pd.DataFrame,
    clean: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    policy_override: dict | None = None,
):
    policy, policy_sha256 = load_categorical_policy(POLICY_PATH)
    if policy_override is not None:
        policy = policy_override
    return audit_categorical_values(
        injected=injected,
        clean=clean,
        mutation_audit=labels,
        final_model_features=MODEL_CATEGORICAL_FEATURES,
        policy=policy,
        policy_sha256=policy_sha256,
    )


def test_mechanism_descriptor_category_fails_closed_before_modeling():
    clean = _projection(["C1", "C2"])
    injected = _projection(
        ["C1", "C2", "C3"],
        episode_types=[
            "outpatient_followup",
            "outpatient_followup",
            "phantom_short_episode",
        ],
    )
    injected["_is_fraud"] = [0, 0, 1]
    labels = pd.DataFrame(
        {
            "claim_id": ["C3"],
            "source_claim_id": ["C1"],
            "fraud_mechanism": ["phantom_billing"],
            "fraud_subtype": ["phantom_short_episode"],
            "fraud_rule_id": ["phantom_v1"],
            "inserted_claim_flag": [1],
        }
    )

    provenance, _, _, contract = _audit(injected, clean, labels)

    assert contract["status"] == "FAIL"
    offending = provenance[
        provenance["category_value"].eq("phantom_short_episode")
    ].iloc[0]
    assert offending["feature_name"] == "episode_type"
    assert offending["allowed_status"] == "BLOCKED"
    assert offending["final_disposition"] == "BLOCK_RUN"
    with pytest.raises(CategoricalProvenanceError, match="failed closed"):
        assert_categorical_contract_passes(contract)


def test_precommitted_master_category_can_be_retained_but_is_not_inferred():
    clean = _projection(["C1", "C2"])
    injected = _projection(["C1", "C2", "C3"])
    injected.loc[2, ["_is_fraud", "primary_diagnosis_group"]] = [1, "Z"]
    labels = pd.DataFrame(
        {
            "claim_id": ["C3"],
            "source_claim_id": ["C1"],
            "fraud_mechanism": ["diagnosis_substitution"],
            "fraud_subtype": ["master_code_substitution"],
            "fraud_rule_id": ["diagnosis_substitution_v1"],
            "inserted_claim_flag": [1],
        }
    )
    base_policy, _ = load_categorical_policy(POLICY_PATH)

    _, _, _, blocked_contract = _audit(injected, clean, labels)
    assert blocked_contract["status"] == "FAIL"

    approved_policy = copy.deepcopy(base_policy)
    approved_policy["injected_only_allowlist"] = [
        {
            "rule_id": "icd_chapter_z_precommit",
            "feature_name": "primary_diagnosis_group",
            "category_value": "Z",
            "approved_master": "ICD-10 chapter master",
            "scientific_rationale": (
                "A documented domain chapter can be observed at claim date."
            ),
        }
    ]
    provenance, _, _, approved_contract = _audit(
        injected,
        clean,
        labels,
        policy_override=approved_policy,
    )
    approved = provenance[
        (provenance["feature_name"] == "primary_diagnosis_group")
        & (provenance["category_value"] == "Z")
    ].iloc[0]
    assert approved["allowed_status"] == "ALLOWED_PRECOMMITTED_DOMAIN_MASTER"
    assert approved["allowlist_rule"] == "icd_chapter_z_precommit"
    assert approved_contract["status"] == "PASS"


def test_category_retention_contract_is_independent_of_evaluation_targets():
    clean = _projection(["C1", "C2"])
    injected_a = _projection(["C1", "C2"])
    injected_b = injected_a.copy()
    injected_a["_is_fraud"] = [0, 1]
    injected_b["_is_fraud"] = [1, 0]

    provenance_a, _, _, contract_a = _audit(
        injected_a,
        clean,
        pd.DataFrame(),
    )
    provenance_b, _, _, contract_b = _audit(
        injected_b,
        clean,
        pd.DataFrame(),
    )

    pd.testing.assert_frame_equal(provenance_a, provenance_b)
    assert contract_a == contract_b
    assert contract_a["feature_retention_decision_uses_final_period_labels"] is False
    assert contract_a["evaluation_target_column_read_for_contract_decision"] is False


def test_provenance_counts_use_mutation_lineage_not_feature_change_as_fraud_status():
    clean = _projection(["C1", "C2"])
    injected = _projection(["C1", "C2", "C3"])
    lineage = pd.DataFrame(
        {
            "claim_id": ["C3"],
            "source_claim_id": ["C1"],
            "fraud_mechanism": ["phantom_billing"],
            "fraud_subtype": ["phantom_billing"],
            "fraud_rule_id": ["phantom_v1"],
            "inserted_claim_flag": [1],
        }
    )

    provenance, _, _, contract = _audit(injected, clean, lineage)

    episode = provenance[
        (provenance["feature_name"] == "episode_type")
        & (provenance["category_value"] == "outpatient_followup")
    ].iloc[0]
    assert episode["injected_non_fraud_row_count"] == 2
    assert episode["injected_fraud_row_count"] == 1
    assert episode["injection_touched_row_count"] == 1
    assert contract["status"] == "PASS"


def test_field_scan_uses_normalized_token_boundaries_not_substrings():
    ordinary = pd.DataFrame(
        {
            "ruler_measurement": ["deltaic"],
            "ordinary_text": [
                "duplicatex, phantomic, beforehand, and aftercare are ordinary"
            ],
        }
    )
    leaking = pd.DataFrame(
        {
            "billing_rule_code": ["ordinary"],
            "before_status": ["ordinary"],
            "episode_type": ["phantom short episode"],
        }
    )

    assert scan_feature_columns(ordinary).passed
    result = scan_feature_columns(leaking)
    assert result.blocked_columns == ["before_status", "billing_rule_code"]
    assert result.textual_leakage_columns == ["episode_type"]


def test_existing_clean_category_mutation_without_lineage_fails_closed():
    clean = _projection(
        ["C1", "C2"],
        episode_types=["type_a", "type_b"],
    )
    injected = _projection(
        ["C1", "C2"],
        episode_types=["type_b", "type_b"],
    )

    provenance, _, _, contract = _audit(
        injected,
        clean,
        pd.DataFrame(),
    )

    assert contract["status"] == "FAIL"
    assert contract["unbound_categorically_modified_claim_count"] == 1
    assert (
        "categorically_modified_claims_lack_mutation_lineage"
        in contract["principal_failure_reasons"]
    )
    changed = provenance[
        (provenance["feature_name"] == "episode_type")
        & (provenance["category_value"] == "type_b")
    ].iloc[0]
    assert changed["present_in_clean_baseline"]
    assert changed["introduced_or_modified_during_fraud_injection"]
    assert changed["allowed_status"] == "BLOCKED"


def test_required_fraud_mutation_lineage_cannot_be_empty():
    policy, policy_sha256 = load_categorical_policy(POLICY_PATH)
    clean = _projection(["C1"])
    with pytest.raises(
        CategoricalProvenanceError,
        match="requires a nonempty fraud_mutation_audit",
    ):
        audit_categorical_values(
            injected=clean.copy(),
            clean=clean,
            mutation_audit=pd.DataFrame(),
            final_model_features=MODEL_CATEGORICAL_FEATURES,
            policy=policy,
            policy_sha256=policy_sha256,
            require_mutation_lineage=True,
        )


def test_provenance_artifacts_cover_contract_and_are_hash_bound(tmp_path):
    clean = _projection(["C1", "C2"])
    injected = clean.copy()
    labels = pd.DataFrame()
    provenance, vocabulary, fraud_created, contract = _audit(
        injected,
        clean,
        labels,
    )
    write_categorical_provenance_artifacts(
        tmp_path,
        provenance=provenance,
        vocabulary=vocabulary,
        fraud_created=fraud_created,
        contract=contract,
    )

    assert set(PROVENANCE_COLUMNS).issubset(provenance.columns)
    written_contract = json.loads(
        (tmp_path / "final_feature_contract_audit.json").read_text(
            encoding="utf-8"
        )
    )
    assert written_contract["status"] == "PASS"
    assert set(written_contract["categorical_artifact_sha256"]) == {
        "model_categorical_value_provenance.csv",
        "clean_vs_injected_categorical_vocabulary.csv",
        "fraud_created_model_value_audit.csv",
    }
    assert written_contract["categorical_model_features"] == (
        MODEL_CATEGORICAL_FEATURES
    )


def test_historical_inserted_episode_semantics_restore_from_clean_source():
    clean = {
        "claims": pd.DataFrame(
            {
                "claim_id": ["C1"],
                "episode_id": ["E1"],
            }
        ),
        "episodes": pd.DataFrame(
            {
                "episode_id": ["E1"],
                "episode_type": ["outpatient_followup"],
                "care_setting": ["outpatient"],
                "is_chronic": [0],
                "is_surgical": [0],
                "is_emergency": [0],
            }
        ),
    }
    injected = {
        "claims": pd.DataFrame(
            {
                "claim_id": ["C1", "C2"],
                "episode_id": ["E1", "E2"],
            }
        ),
        "episodes": pd.DataFrame(
            {
                "episode_id": ["E1", "E2"],
                "episode_type": [
                    "outpatient_followup",
                    "phantom_short_episode",
                ],
                "care_setting": ["outpatient", "outpatient"],
                "is_chronic": [0, 0],
                "is_surgical": [0, 0],
                "is_emergency": [0, 0],
            }
        ),
        "fraud_labels": pd.DataFrame(
            {
                "claim_id": ["C2"],
                "source_claim_id": ["C1"],
                "fraud_mechanism": ["phantom_billing"],
                "fraud_subtype": ["phantom_short_episode"],
            }
        ),
    }

    mutation_lineage = pd.DataFrame(
        {
            "claim_id": ["C2"],
            "source_claim_id": ["C1"],
            "fraud_mechanism": ["phantom_billing"],
            "fraud_subtype": ["phantom_short_episode"],
        }
    )
    audit = restore_source_clinical_episode_semantics(
        injected,
        clean,
        mutation_lineage,
    )

    restored = injected["episodes"].set_index("episode_id").loc["E2"]
    assert restored["episode_type"] == "outpatient_followup"
    assert audit.iloc[0]["status"] == "RESTORED_SOURCE_CLINICAL_SEMANTICS"
    assert audit.iloc[0]["episode_type_before"] == "phantom_short_episode"
    assert audit.iloc[0]["episode_type_after"] == "outpatient_followup"


def test_fitted_encoder_names_do_not_contain_fraud_taxonomy():
    X = _projection(["C1", "C2"]).drop(columns=["_claim_id", "_is_fraud"])
    X["max_projected_edge_weight_per_provider_degree_prior"] = [0.0, 0.5]
    X = X[
        MODEL_CATEGORICAL_FEATURES
        + ["max_projected_edge_weight_per_provider_degree_prior"]
    ]
    y = pd.Series([0, 1])
    model = make_tabular_pipeline(get_model("LogisticRegression"), X)
    model.fit(X, y)
    transformed = pd.DataFrame(
        {
            "transformed_feature_name": model.named_steps[
                "preprocess"
            ].get_feature_names_out()
        }
    )

    assert scan_feature_columns(transformed.T, allow_group_ids=True).passed
    normalized_names = "|".join(
        transformed["transformed_feature_name"].astype(str)
    ).lower()
    assert all(
        term not in normalized_names
        for term in [
            "fraud",
            "phantom",
            "duplicate",
            "collusion",
            "upcoding",
            "unbundling",
        ]
    )


def test_production_fitted_name_audit_blocks_subtype_alias_and_accepts_neutral_name(
    tmp_path,
):
    y = pd.Series([0, 1, 0, 1])
    ambiguous = pd.DataFrame(
        {"shared_patient_cluster_score": [0.0, 0.5, 0.1, 0.8]}
    )
    ambiguous_model = make_tabular_pipeline(
        get_model("LogisticRegression"),
        ambiguous,
    )
    ambiguous_model.fit(ambiguous, y)
    ambiguous_output = tmp_path / "ambiguous"
    ambiguous_output.mkdir()
    with pytest.raises(FrozenProtocolError, match="shared_patient_cluster_score"):
        _write_fitted_transformed_feature_audit(
            ambiguous_model,
            list(ambiguous.columns),
            ambiguous_output,
        )

    neutral = ambiguous.rename(
        columns={
            "shared_patient_cluster_score": (
                "max_projected_edge_weight_per_provider_degree_prior"
            )
        }
    )
    neutral_model = make_tabular_pipeline(
        get_model("LogisticRegression"),
        neutral,
    )
    neutral_model.fit(neutral, y)
    neutral_output = tmp_path / "neutral"
    neutral_output.mkdir()
    artifacts = _write_fitted_transformed_feature_audit(
        neutral_model,
        list(neutral.columns),
        neutral_output,
    )

    assert set(artifacts) == {
        "fitted_transformed_feature_audit_sha256",
        "fitted_transformed_feature_contract_sha256",
    }
