from __future__ import annotations

import math

import pandas as pd
import pytest

from japan_claims_anti_fraud.features.feature_mart_builder import (
    build_claim_feature_mart,
    build_feature_lineage,
    get_model_feature_columns,
)
from japan_claims_anti_fraud.features.graph_features import (
    GRAPH_FEATURE_COLUMNS,
    GRAPH_SNAPSHOT_CADENCE,
    _provider_projection_metrics,
    add_prior_graph_features,
)
from japan_claims_anti_fraud.features.leakage_scanner import (
    BACKWARD_COMPATIBILITY_ALIASES,
    SIMULATOR_STATE_FEATURES,
    feature_columns,
)
import japan_claims_anti_fraud.ml.ablation as ablation_module
from japan_claims_anti_fraud.ml.ablation import (
    JAPAN_REFERENCE_CALIBRATED_FEATURES,
    _features_for_ablation,
    run_temporal_feature_ablation,
)


def _base_tables(claim_rows: list[dict[str, object]]) -> dict[str, pd.DataFrame]:
    claims = pd.DataFrame(claim_rows)
    patient_ids = sorted(claims["patient_id"].astype(str).unique())
    provider_ids = sorted(claims["provider_id"].astype(str).unique())
    episode_ids = sorted(claims["episode_id"].astype(str).unique())
    patients = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "age": [50] * len(patient_ids),
            "sex": ["F"] * len(patient_ids),
            "prefecture": ["Tokyo"] * len(patient_ids),
            "chronic_risk_score": [0.2] * len(patient_ids),
            "comorbidity_score": [0.1] * len(patient_ids),
        }
    )
    providers = pd.DataFrame(
        {
            "provider_id": provider_ids,
            "provider_type": ["hospital"] * len(provider_ids),
            "prefecture": ["Tokyo"] * len(provider_ids),
            "specialty_count": [2] * len(provider_ids),
            "capacity_score": [1.0] * len(provider_ids),
            "provider_risk_score": [0.3] * len(provider_ids),
        }
    )
    episodes = pd.DataFrame(
        {
            "episode_id": episode_ids,
            "episode_start_date": ["2024-01-01"] * len(episode_ids),
            "episode_type": ["acute"] * len(episode_ids),
            "duration_days": [10] * len(episode_ids),
            "is_chronic": [0] * len(episode_ids),
            "is_surgical": [0] * len(episode_ids),
            "is_emergency": [0] * len(episode_ids),
        }
    )
    diagnoses = pd.DataFrame(
        {
            "claim_id": claims["claim_id"],
            "diagnosis_role": ["PRIMARY"] * len(claims),
            "icd_chapter": claims["diagnosis_group"],
            "icd10_code": claims["diagnosis_group"].astype(str) + "00",
        }
    )
    return {
        "claims": claims.drop(columns=["diagnosis_group"]),
        "patients": patients,
        "providers": providers,
        "provider_specialties": pd.DataFrame(columns=["provider_id", "specialty"]),
        "episodes": episodes,
        "claim_diagnoses": diagnoses,
        "claim_procedures": pd.DataFrame(columns=["claim_id", "procedure_code"]),
        "claim_drugs": pd.DataFrame(columns=["claim_id", "drug_code"]),
        "claim_dpc": pd.DataFrame(),
        "fraud_labels": pd.DataFrame(),
        "provider_patient_edges": pd.DataFrame(),
    }


def _claim(
    claim_id: str,
    patient_id: str,
    provider_id: str,
    date: str,
    points: float,
    *,
    specialty: str = "cardiology",
    diagnosis_group: str = "IX",
    claim_type: str = "consultation",
) -> dict[str, object]:
    return {
        "claim_id": claim_id,
        "patient_id": patient_id,
        "provider_id": provider_id,
        "episode_id": f"E-{claim_id}",
        "claim_date": date,
        "claim_month": int(date[5:7]),
        "care_setting": "inpatient" if claim_type == "dpc" else "outpatient",
        "claim_type": claim_type,
        "selected_specialty": specialty,
        "primary_diagnosis_code": f"DX-{diagnosis_group}",
        "total_points": points,
        "total_yen": points * 10,
        "procedure_points": 0,
        "drug_points": 0,
        "dpc_points": points if claim_type == "dpc" else 0,
        "diagnosis_group": diagnosis_group,
    }


def _timeline_tables(include_future: bool = True) -> dict[str, pd.DataFrame]:
    rows = [
        _claim("C1", "P1", "A", "2024-01-01", 100),
        _claim("C2", "P2", "B", "2024-01-01", 200),
        _claim("C3", "P1", "B", "2024-01-02", 300),
        _claim("C4", "P1", "A", "2024-01-02", 500),
        _claim("C5", "P1", "A", "2024-01-05", 400, specialty="orthopedics", diagnosis_group="XIII"),
        _claim("C6", "P1", "A", "2024-01-05", 600, specialty="orthopedics", diagnosis_group="XIII"),
    ]
    if include_future:
        rows.append(_claim("C7", "P1", "A", "2024-01-10", 700))
    tables = _base_tables(rows)
    signature_by_claim = {
        "C1": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "C2": ["Q"],
        "C3": ["Y"],
        "C4": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "C5": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "C6": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "C7": ["P1", "P2", "P3", "P4", "P5", "P6"],
    }
    procedure_rows = [
        {"claim_id": claim_id, "procedure_code": code}
        for claim_id in tables["claims"]["claim_id"]
        for code in signature_by_claim[str(claim_id)]
    ]
    tables["claim_procedures"] = pd.DataFrame(procedure_rows)
    return tables


def test_patient_provider_and_same_procedure_history_are_prior_day_only():
    mart = build_claim_feature_mart(_timeline_tables()).set_index("claim_id")

    assert mart.loc["C3", "days_since_same_provider"] == 9999  # B's P2 claim is not P1 history.
    assert mart.loc["C4", "days_since_same_provider"] == 1
    assert mart.loc["C3", "days_since_same_procedure"] == 9999
    assert mart.loc["C4", "days_since_same_procedure"] == 1
    assert mart.loc["C5", "days_since_same_procedure"] == 3
    assert mart.loc["C6", "days_since_same_procedure"] == 3  # C5 is same-day and invisible.
    assert mart.loc["C5", "same_provider_previous_claims"] == 2
    assert mart.loc["C6", "same_provider_previous_claims"] == 2
    assert mart.loc["C1", "procedure_signature"] == "P1|P2|P3|P4|P5|P6"


def test_rolling_and_peer_features_isolate_same_day_and_use_true_groups():
    mart = build_claim_feature_mart(_timeline_tables()).set_index("claim_id")

    assert mart.loc["C3", "rolling_patient_avg_points"] == 100
    assert mart.loc["C4", "rolling_patient_avg_points"] == 100
    assert mart.loc["C5", "rolling_patient_avg_points"] == 300
    assert mart.loc["C6", "rolling_patient_avg_points"] == 300

    # Cardiology and diagnosis IX prior peers on Jan 1 are [100, 200].
    assert mart.loc["C3", "claim_amount_zscore_by_specialty"] == pytest.approx(3.0)
    assert mart.loc["C4", "claim_amount_zscore_by_specialty"] == pytest.approx(7.0)
    assert mart.loc["C3", "claim_amount_zscore_by_diagnosis"] == pytest.approx(3.0)
    assert mart.loc["C4", "claim_amount_zscore_by_diagnosis"] == pytest.approx(7.0)
    # Same provider A prior points are [100, 500]; C5 and C6 must not see one another.
    assert mart.loc["C5", "claim_amount_zscore_by_provider"] == pytest.approx(0.5)
    assert mart.loc["C6", "claim_amount_zscore_by_provider"] == pytest.approx(1.5)
    assert mart.loc["C5", "provider_specialty"] == "orthopedics"
    assert mart.loc["C5", "primary_diagnosis_group"] == "XIII"

    fallback_tables = _base_tables(
        [_claim("S1", "P1", "A", "2024-01-01", 100, specialty="")]
    )
    fallback_tables["provider_specialties"] = pd.DataFrame(
        [
            {"provider_id": "A", "specialty": "cardiology", "specialty_rank": 2},
            {"provider_id": "A", "specialty": "orthopedics", "specialty_rank": 1},
        ]
    )
    fallback = build_claim_feature_mart(fallback_tables).set_index("claim_id")
    assert fallback.loc["S1", "provider_specialty"] == "orthopedics"


def test_future_rows_do_not_change_existing_temporal_or_peer_features():
    full = build_claim_feature_mart(_timeline_tables(include_future=True)).set_index("claim_id")
    truncated = build_claim_feature_mart(_timeline_tables(include_future=False)).set_index("claim_id")
    compared = [
        "days_since_previous_claim",
        "days_since_same_provider",
        "days_since_same_procedure",
        "same_provider_previous_claims",
        "rolling_patient_avg_points",
        "claim_amount_zscore_by_provider",
        "claim_amount_zscore_by_specialty",
        "claim_amount_zscore_by_diagnosis",
    ]
    pd.testing.assert_frame_equal(full.loc[truncated.index, compared], truncated[compared])


def test_dpc_peer_zscores_use_prior_same_mdc_rows_and_isolate_same_day():
    rows = [
        _claim("D1", "P1", "A", "2024-01-01", 1000, claim_type="dpc"),
        _claim("D2", "P2", "B", "2024-01-01", 3000, claim_type="dpc"),
        _claim("D3", "P3", "C", "2024-01-02", 5000, claim_type="dpc"),
        _claim("D4", "P4", "D", "2024-01-02", 7000, claim_type="dpc"),
        _claim("D5", "P6", "F", "2024-01-01", 9000, claim_type="dpc"),
        _claim("D6", "P7", "G", "2024-01-02", 11000, claim_type="dpc"),
        _claim("N1", "P5", "E", "2024-01-02", 200, claim_type="consultation"),
    ]
    tables = _base_tables(rows)
    tables["claim_dpc"] = pd.DataFrame(
        [
            {"claim_id": "D1", "mdc_code": "01", "base_points": 500, "total_dpc_points": 1000, "dpc_period": 1, "length_of_stay": 2},
            {"claim_id": "D2", "mdc_code": "01", "base_points": 750, "total_dpc_points": 3000, "dpc_period": 1, "length_of_stay": 4},
            {"claim_id": "D3", "mdc_code": "01", "base_points": 900, "total_dpc_points": 5000, "dpc_period": 2, "length_of_stay": 6},
            {"claim_id": "D4", "mdc_code": "01", "base_points": 950, "total_dpc_points": 7000, "dpc_period": 2, "length_of_stay": 8},
            {"claim_id": "D5", "mdc_code": None, "base_points": 990, "total_dpc_points": 9000, "dpc_period": 2, "length_of_stay": 10},
            {"claim_id": "D6", "mdc_code": None, "base_points": 995, "total_dpc_points": 11000, "dpc_period": 2, "length_of_stay": 12},
        ]
    )
    mart = build_claim_feature_mart(tables).set_index("claim_id")

    assert mart.loc["D3", "dpc_los_peer_zscore"] == pytest.approx(3.0)
    assert mart.loc["D4", "dpc_los_peer_zscore"] == pytest.approx(5.0)
    assert mart.loc["D3", "dpc_points_peer_zscore"] == pytest.approx(3.0)
    assert mart.loc["D4", "dpc_points_peer_zscore"] == pytest.approx(5.0)
    assert mart.loc["N1", "dpc_los_peer_zscore"] == 0
    assert mart.loc["N1", "dpc_points_peer_zscore"] == 0
    assert mart.loc["D6", "dpc_los_peer_zscore"] == 0  # Missing MDC is not a peer group.
    assert mart.loc["D6", "dpc_points_peer_zscore"] == 0


def test_lineage_is_complete_and_constant_placeholders_are_excluded():
    mart = build_claim_feature_mart(_timeline_tables())
    lineage = build_feature_lineage(mart).set_index("feature_name")
    required = {
        "exact_definition",
        "source_tables",
        "grouping_keys",
        "time_window",
        "same_day_policy",
        "prior_only_flag",
        "future_data_flag",
        "label_data_flag",
        "missing_value_handling",
        "included_in_model",
        "inclusion_status",
        "excluded_reason",
        "constant_diagnostic",
        "manuscript_name",
    }
    assert required.issubset(lineage.columns)
    assert lineage["exact_definition"].astype(str).str.len().gt(20).all()
    assert lineage["manuscript_name"].astype(str).str.len().gt(0).all()
    assert lineage.loc["days_since_same_provider", "grouping_keys"] == "patient_id, provider_id"
    assert lineage.loc["claim_amount_zscore_by_specialty", "grouping_keys"] == "provider_specialty"
    assert lineage.loc["claim_amount_zscore_by_diagnosis", "grouping_keys"] == "primary_diagnosis_group"
    assert bool(lineage.loc["days_since_same_provider", "prior_only_flag"])
    assert "batch-added" in lineage.loc["days_since_same_provider", "same_day_policy"]

    model_features = set(get_model_feature_columns(mart))
    for legacy in [
        "provider_peer_zscore_drug_days_supply",
        "provider_dpc_upcoding_rate_prior",
        "provider_duplicate_near_match_rate_prior",
    ]:
        assert legacy not in model_features
        assert not bool(lineage.loc[legacy, "included_in_model"])
        assert lineage.loc[legacy, "excluded_reason"] == "legacy_constant_or_label_history_placeholder"
    assert "shared_patient_count_with_peer_providers_prior" not in model_features
    assert lineage.loc["shared_patient_count_with_peer_providers_prior", "excluded_reason"] == "backward_compatibility_alias"
    assert "provider_peer_zscore_total_points" not in model_features
    assert lineage.loc["provider_peer_zscore_total_points", "excluded_reason"] == "backward_compatibility_alias"
    assert "specialty_peer_zscore_total_points_prior" in model_features
    assert "duration_days" not in model_features
    assert bool(lineage.loc["duration_days", "future_data_flag"])
    assert lineage.loc["duration_days", "excluded_reason"] == "future_derived_episode_attribute"
    assert not (BACKWARD_COMPATIBILITY_ALIASES & model_features)
    constants = lineage[lineage["constant_flag"].astype(bool)]
    assert not constants["included_in_model"].astype(bool).any()
    included = lineage[lineage["included_in_model"].astype(bool)]
    assert not included["future_data_flag"].astype(bool).any()
    assert not included["label_data_flag"].astype(bool).any()


def test_simulator_decision_state_is_never_model_input():
    frame = pd.DataFrame(
        {
            "observable_amount": [100.0, 200.0],
            "is_fraud": [0, 1],
            **{name: [0, 1] for name in SIMULATOR_STATE_FEATURES},
        }
    )
    selected = set(feature_columns(frame))
    assert "observable_amount" in selected
    assert selected.isdisjoint(SIMULATOR_STATE_FEATURES)


def test_provider_risk_score_and_other_latent_scores_are_not_reference_ablation_features():
    feature_map = {
        "patient_age": "patient_demographic",
        "care_setting": "claim_amount",
        "dpc_mdc": "dpc",
        "provider_risk_score": "provider_profile",
        "provider_capacity_score": "provider_profile",
        "chronic_risk_score": "patient_demographic",
        "comorbidity_score": "patient_demographic",
    }

    selected = set(_features_for_ablation("only_japan_reference_calibrated", feature_map))

    assert selected == {"patient_age", "care_setting", "dpc_mdc"}
    assert selected.issubset(JAPAN_REFERENCE_CALIBRATED_FEATURES)
    assert "provider_risk_score" in SIMULATOR_STATE_FEATURES


def test_temporal_ablation_passes_claim_ids_to_stable_tie_breaker(monkeypatch):
    frame = pd.DataFrame(
        {
            "claim_id": ["C4", "C1", "C6", "C2", "C5", "C3"],
            "patient_id": [f"P{i}" for i in range(6)],
            "provider_id": [f"R{i}" for i in range(6)],
            "is_fraud": [0, 1, 0, 1, 0, 1],
            "fraud_amount_yen": [0.0, 100.0, 0.0, 100.0, 0.0, 100.0],
            "patient_age": [30, 40, 50, 60, 70, 80],
            "_source_index": [100, 200, 300, 400, 500, 600],
            "fraud_subtype_label": ["", "exact_duplicate", "", "exact_duplicate", "", "exact_duplicate"],
        }
    )
    captured: list[list[str]] = []
    original = ablation_module.evaluate_scores

    def recording_evaluate(*args, stable_ids=None, **kwargs):
        captured.append(pd.Series(stable_ids).astype(str).tolist())
        return original(*args, stable_ids=stable_ids, **kwargs)

    monkeypatch.setattr(ablation_module, "evaluate_scores", recording_evaluate)
    monkeypatch.setattr(ablation_module, "ABLATION_EXPERIMENTS", ["all_features"])
    result = run_temporal_feature_ablation(
        frame,
        frozen_feature_columns=["patient_age"],
        model_name="DummyClassifier",
        folds=[{"fold_id": 1, "train_idx": [0, 1, 2, 3], "test_idx": [4, 5]}],
    )

    assert captured == [["C5", "C3"]]
    assert result["feature_count"].tolist() == [1]
    assert result["frozen_feature_count"].tolist() == [1]
    assert result["selected_features"].tolist() == ['["patient_age"]']
    assert result["exact_frozen_feature_schema"].tolist() == [True]
    assert "fraud_subtype_label" not in ablation_module.assign_feature_groups(frame)
    assert "_source_index" not in ablation_module.assign_feature_groups(frame)

    with pytest.raises(ValueError, match="violates the leakage policy"):
        run_temporal_feature_ablation(
            frame,
            frozen_feature_columns=["fraud_subtype_label"],
            model_name="DummyClassifier",
            folds=[{"fold_id": 1, "train_idx": [0, 1, 2, 3], "test_idx": [4, 5]}],
        )

    custom_metadata = frame.rename(
        columns={
            "claim_id": "record_key",
            "is_fraud": "outcome",
            "fraud_amount_yen": "loss",
        }
    )
    for forbidden_feature in ["outcome", "loss", "record_key", "_source_index"]:
        with pytest.raises(ValueError, match="violates the leakage policy"):
            run_temporal_feature_ablation(
                custom_metadata,
                frozen_feature_columns=[forbidden_feature],
                model_name="DummyClassifier",
                folds=[{"fold_id": 1, "train_idx": [0, 1, 2, 3], "test_idx": [4, 5]}],
                target_col="outcome",
                amount_col="loss",
                stable_id_col="record_key",
            )


def test_named_graph_algorithms_match_hand_computed_path_and_triangle():
    path = {"A": {"B": 1}, "B": {"A": 1, "C": 1}, "C": {"B": 1}}
    metrics = _provider_projection_metrics(path)
    assert metrics["B"]["degree"] == 2
    assert metrics["B"]["betweenness"] == pytest.approx(1.0)
    assert metrics["A"]["betweenness"] == 0
    assert metrics["B"]["clustering"] == 0
    assert metrics["A"]["community_density"] == pytest.approx(2 / 3)
    assert metrics["A"]["pagerank"] == pytest.approx(0.2567568, abs=5e-5)
    assert metrics["B"]["pagerank"] == pytest.approx(0.4864865, abs=5e-5)

    triangle = {"A": {"B": 1, "C": 1}, "B": {"A": 1, "C": 1}, "C": {"A": 1, "B": 1}}
    triangle_metrics = _provider_projection_metrics(triangle)
    assert all(value["clustering"] == pytest.approx(1.0) for value in triangle_metrics.values())
    assert all(value["community_density"] == pytest.approx(1.0) for value in triangle_metrics.values())
    assert math.isclose(sum(value["pagerank"] for value in triangle_metrics.values()), 1.0)


def test_graph_features_use_lagged_month_snapshot_and_same_day_batching():
    assert GRAPH_SNAPSHOT_CADENCE == "lagged_calendar_month"
    frame = pd.DataFrame(
        [
            {"claim_id": "J0", "claim_date": "2024-01-31", "patient_id": "P0", "provider_id": "A", "claim_total_points": 1},
            {"claim_id": "J1", "claim_date": "2024-01-31", "patient_id": "P1", "provider_id": "A", "claim_total_points": 1},
            {"claim_id": "J2", "claim_date": "2024-01-31", "patient_id": "P1", "provider_id": "B", "claim_total_points": 1},
            {"claim_id": "J3", "claim_date": "2024-01-31", "patient_id": "P2", "provider_id": "B", "claim_total_points": 1},
            {"claim_id": "J4", "claim_date": "2024-01-31", "patient_id": "P2", "provider_id": "C", "claim_total_points": 1},
            {"claim_id": "F1", "claim_date": "2024-02-01", "patient_id": "P3", "provider_id": "A", "claim_total_points": 1},
            {"claim_id": "F2", "claim_date": "2024-02-01", "patient_id": "P4", "provider_id": "B", "claim_total_points": 1},
            {"claim_id": "F3", "claim_date": "2024-02-01", "patient_id": "P5", "provider_id": "C", "claim_total_points": 1},
            {"claim_id": "F4", "claim_date": "2024-02-01", "patient_id": "P6", "provider_id": "D", "claim_total_points": 1},
        ]
    )
    graph = add_prior_graph_features(frame).set_index("claim_id")

    # Both same-day P1 claims see an empty graph; neither creates history for the other.
    assert graph.loc["J1", "patient_degree_prior"] == 0
    assert graph.loc["J2", "patient_degree_prior"] == 0
    # February snapshot contains the January path A-B-C and actual graph metrics.
    assert graph.loc["F1", "provider_graph_degree"] == 1
    assert graph.loc["F1", "provider_degree_prior"] == 2
    assert graph.loc["F2", "provider_graph_degree"] == 2
    assert graph.loc["F2", "provider_graph_betweenness"] == pytest.approx(1.0)
    assert graph.loc["F2", "max_shared_patient_edge_weight_prior"] == 1
    assert (
        graph.loc[
            "F2", "max_projected_edge_weight_per_provider_degree_prior"
        ]
        == pytest.approx(0.5)
    )
    assert "shared_patient_cluster_score" not in graph.columns
    assert graph.loc["F2", "provider_pagerank_prior"] == pytest.approx(0.4864865, abs=5e-5)
    assert graph.loc["F1", "provider_clustering_projected_prior"] == 0
    assert graph.loc["F1", "provider_community_id_prior"] == 0
    assert graph.loc["F1", "community_density_prior"] == pytest.approx(2 / 3)
    assert graph.loc["F4", "provider_community_id_prior"] == -1

    future = pd.concat(
        [
            frame,
            pd.DataFrame(
                [{"claim_id": "M1", "claim_date": "2024-03-01", "patient_id": "P9", "provider_id": "A", "claim_total_points": 1}]
            ),
        ],
        ignore_index=True,
    )
    graph_with_future = add_prior_graph_features(future).set_index("claim_id")
    pd.testing.assert_frame_equal(
        graph_with_future.loc[graph.index, GRAPH_FEATURE_COLUMNS],
        graph[GRAPH_FEATURE_COLUMNS],
    )
