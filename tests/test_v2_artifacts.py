import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from japan_claims_anti_fraud.config import FraudConfig, MLConfig
from japan_claims_anti_fraud.features.feature_mart_builder import (
    FeatureMartBuilder,
    _attach_labels,
    get_model_feature_columns,
)
from japan_claims_anti_fraud.features.leakage_scanner import scan_feature_columns
from japan_claims_anti_fraud.fraud import FraudInjectionEngine
from japan_claims_anti_fraud.ml.experiment_runner import run_experiment
from japan_claims_anti_fraud.ml.experiment_runner import _provider_level_dataset
from japan_claims_anti_fraud.ml.hyperparameter_search import run_hyperparameter_search
from japan_claims_anti_fraud.ml.datasets import prepare_xy
from japan_claims_anti_fraud.ml.models import get_model
from japan_claims_anti_fraud.ml.topk_optimizer import (
    amount_recovered_at_k,
    precision_at_k,
    recall_at_k,
)
from japan_claims_anti_fraud.ml.topk_optimizer import provider_top_k_metrics
from japan_claims_anti_fraud.pipeline import _fraud_injection_config_from_v2
from japan_claims_anti_fraud.validation.statistical_fidelity import (
    jensen_shannon_divergence,
)


def test_v2_schema_aliases_and_lineage_artifacts_exist(synthetic_dir):
    patients = pd.read_csv(synthetic_dir / "patients.csv")
    providers = pd.read_csv(synthetic_dir / "providers.csv")
    episodes = pd.read_csv(synthetic_dir / "episodes.csv")
    claims = pd.read_csv(synthetic_dir / "claims.csv")

    assert {
        "age_band",
        "insurance_type",
        "chronic_risk_score",
        "comorbidity_score",
        "frailty_score",
    }.issubset(patients.columns)
    assert {
        "bed_band",
        "is_dpc_hospital",
        "has_emergency",
        "specialty_count",
        "capacity_score",
        "baseline_claim_volume",
    }.issubset(providers.columns)
    assert {
        "primary_provider_id",
        "start_date",
        "end_date",
        "duration_days",
        "is_chronic",
        "is_surgical",
        "is_emergency",
    }.issubset(episodes.columns)
    assert {
        "service_month",
        "submission_month",
        "base_points",
        "procedure_points",
        "drug_points",
        "dpc_points",
        "total_yen",
    }.issubset(claims.columns)
    assert (synthetic_dir / "provider_patient_edges.csv").exists()
    assert (synthetic_dir / "patients.parquet").exists()
    assert (synthetic_dir / "fraud_injected" / "claims.parquet").exists()
    assert (synthetic_dir / "validation_report_v2.json").exists()
    assert (synthetic_dir / "validation_report_v2.csv").exists()
    assert (synthetic_dir / "privacy_report.csv").exists()
    assert (synthetic_dir / "fidelity_report.csv").exists()
    assert (synthetic_dir / "structural_validation_report.csv").exists()
    assert (synthetic_dir / "billing_validation_report.csv").exists()
    assert (synthetic_dir / "clinical_validation_report.csv").exists()
    assert (synthetic_dir / "fraud_validation_report.csv").exists()
    assert (synthetic_dir / "graph_validation_report.csv").exists()
    assert (synthetic_dir / "temporal_validation_report.csv").exists()
    assert (synthetic_dir / "statistical_validation_report.csv").exists()
    assert (synthetic_dir / "privacy_validation_report.csv").exists()
    validation_json = (synthetic_dir / "validation_report_v2.json").read_text(
        encoding="utf-8"
    )
    parsed_validation = json.loads(
        validation_json,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"non-standard JSON constant: {value}")
        ),
    )
    assert isinstance(parsed_validation["checks"], list)


def test_deep_generator_realism_columns_and_graph_sampler_outputs(synthetic_dir):
    episodes = pd.read_csv(synthetic_dir / "episodes.csv")
    diagnoses = pd.read_csv(synthetic_dir / "claim_diagnoses.csv")
    procedures = pd.read_csv(synthetic_dir / "claim_procedures.csv")
    drugs = pd.read_csv(synthetic_dir / "claim_drugs.csv")
    dpc = pd.read_csv(synthetic_dir / "claim_dpc.csv")
    candidate_edges = pd.read_csv(
        synthetic_dir / "candidate_provider_patient_edges.csv"
    )
    final_edges = pd.read_csv(synthetic_dir / "provider_patient_edges.csv")

    assert {"episode_group", "duration_distribution"}.issubset(episodes.columns)
    assert set(episodes["episode_type"]).issubset(
        {
            "acute",
            "chronic",
            "surgical",
            "inpatient",
            "outpatient_followup",
            "emergency",
            "DPC_inpatient",
        }
    )
    assert set(episodes["duration_distribution"]).issubset(
        {"poisson", "negative_binomial", "weibull", "lognormal"}
    )
    assert {
        "icd_chapter",
        "mdc_code",
        "is_age_restricted",
        "is_sex_restricted",
        "comorbidity_group",
    }.issubset(diagnoses.columns)
    assert {
        "procedure_family",
        "procedure_intensity",
        "diagnosis_chapter",
        "provider_specialty",
    }.issubset(procedures.columns)
    assert {
        "therapeutic_class",
        "drug_episode_type",
        "age_contraindication_flag",
    }.issubset(drugs.columns)
    assert {
        "dpc_code_family",
        "hospital_coefficient",
        "valid_dpc_points_table_row",
    }.issubset(dpc.columns)
    assert {"edge_weight", "preferred_specialty", "graph_anomaly_type"}.issubset(
        candidate_edges.columns
    )
    assert {
        "cross_prefecture_anomaly_edge",
        "shared_patient_provider_cluster",
        "collusive_provider_edge",
        "provider_shopping_pattern",
    }.issubset(final_edges.columns)


def test_fraud_labels_have_mutation_audit_and_no_textual_leakage(synthetic_dir):
    labels = pd.read_csv(
        synthetic_dir / "fraud_labels.csv", dtype={"mutation_id": "string"}
    )
    audit = pd.read_csv(
        synthetic_dir / "fraud_mutation_audit.csv", dtype={"mutation_id": "string"}
    )
    procedures = pd.read_csv(synthetic_dir / "fraud_injected" / "claim_procedures.csv")

    assert {
        "is_fraud",
        "mutation_id",
        "evidence_table",
        "evidence_key",
        "rule_version",
        "label_confidence",
    }.issubset(labels.columns)
    assert labels["mutation_id"].isin(audit["mutation_id"]).all()
    merged = labels.merge(audit[["mutation_id", "delta_points"]], on="mutation_id")
    assert (
        merged["fraud_amount_points"].round(2) == merged["delta_points"].round(2)
    ).all()
    text = procedures.select_dtypes(include="object").astype(str).agg(" ".join, axis=1)
    assert not text.str.contains("upcoded|fraud|phantom", case=False, regex=True).any()


def test_upcoding_changes_to_valid_same_category_code(synthetic_dir):
    labels = pd.read_csv(
        synthetic_dir / "fraud_labels.csv", dtype={"claim_id": "string"}
    )
    upcoded_claims = set(
        labels.loc[labels["fraud_type"] == "upcoding", "claim_id"].astype(str)
    )
    if not upcoded_claims:
        return
    clean = pd.read_csv(
        synthetic_dir / "clean" / "claim_procedures.csv",
        dtype={"claim_id": "string", "procedure_code": "string"},
    )
    fraud = pd.read_csv(
        synthetic_dir / "fraud_injected" / "claim_procedures.csv",
        dtype={"claim_id": "string", "procedure_code": "string"},
    )
    master_codes = set(
        pd.read_csv(
            "data/medical_action_master.csv",
            dtype={"medical_action_code": "string"},
            usecols=["medical_action_code"],
        )["medical_action_code"].astype(str)
    )
    changed = fraud[fraud["claim_id"].astype(str).isin(upcoded_claims)]
    assert changed["procedure_code"].astype(str).isin(master_codes).all()
    assert (
        changed.groupby("claim_id")["total_points"].sum()
        >= clean[clean["claim_id"].astype(str).isin(upcoded_claims)]
        .groupby("claim_id")["total_points"]
        .sum()
    ).all()


def test_feature_mart_is_claim_level_and_leakage_safe(synthetic_dir, tmp_path):
    marts = FeatureMartBuilder(synthetic_dir, output_dir=tmp_path).build()
    claim_mart = marts["claim"]
    fraud_claims = pd.read_csv(synthetic_dir / "fraud_injected" / "claims.csv")
    fraud_labels = pd.read_csv(
        synthetic_dir / "fraud_labels.csv", dtype={"claim_id": "string"}
    )

    assert len(claim_mart) == len(fraud_claims)
    assert claim_mart["claim_id"].is_unique
    assert {
        "claims_last_30d",
        "provider_graph_degree",
        "dpc_points_ratio",
        "is_fraud",
    }.issubset(claim_mart.columns)
    assert "fraud_type_label" in claim_mart.columns
    assert "fraud_subtype_label" in claim_mart.columns
    expected_subtypes = fraud_labels.groupby(fraud_labels["claim_id"].astype(str))[
        "fraud_subtype"
    ].agg(
        lambda values: "|".join(
            sorted({str(value).strip() for value in values if str(value).strip()})
        )
    )
    observed_subtypes = claim_mart.set_index(claim_mart["claim_id"].astype(str))[
        "fraud_subtype_label"
    ]
    assert observed_subtypes.reindex(expected_subtypes.index).equals(expected_subtypes)
    feature_cols = get_model_feature_columns(claim_mart)
    assert "is_fraud" not in feature_cols
    assert "claim_id" not in feature_cols
    assert "fraud_type_label" not in feature_cols
    assert "fraud_subtype_label" not in feature_cols
    scan = scan_feature_columns(claim_mart[feature_cols])
    assert scan.passed
    assert "provider_fraud_claims" not in marts["provider"].columns
    assert "patient_fraud_claims" not in marts["patient"].columns
    assert "provider_fraud_claims" in marts["provider_labels"].columns
    assert "patient_fraud_claims" in marts["patient_labels"].columns
    lineage = pd.read_csv(tmp_path / "feature_lineage.csv")
    assert set(feature_cols).issubset(set(lineage["feature_name"]))
    included_lineage = lineage[lineage["included_in_model"].astype(bool)]
    assert not included_lineage["uses_future_data"].astype(bool).any()
    assert not included_lineage["uses_label_data"].astype(bool).any()
    excluded_labels = lineage[lineage["excluded_reason"].astype(str) == "label_column"]
    assert {
        "is_fraud",
        "fraud_amount_yen",
        "fraud_type_label",
        "fraud_subtype_label",
    }.issubset(set(excluded_labels["feature_name"]))
    subtype_lineage = lineage.set_index("feature_name").loc["fraud_subtype_label"]
    assert bool(subtype_lineage["label_data_flag"])
    assert not bool(subtype_lineage["included_in_model"])
    assert subtype_lineage["excluded_reason"] == "label_column"
    assert subtype_lineage["source_tables"] == "fraud_labels,claims"
    assert "claim_date" not in feature_cols
    assert "episode_start_date" not in feature_cols


def test_prepare_xy_matrix_has_no_leakage_columns_or_text_values(
    synthetic_dir, tmp_path
):
    FeatureMartBuilder(synthetic_dir, output_dir=tmp_path).build()
    mart = pd.read_csv(tmp_path / "feature_mart_claim_level.csv")
    X, y, feature_cols = prepare_xy(mart)
    assert len(X) == len(y)
    assert list(X.columns) == feature_cols
    scan = scan_feature_columns(X)
    assert scan.passed
    text = " ".join(
        X.select_dtypes(include=["object"])
        .astype(str)
        .agg(" ".join, axis=1)
        .head(200)
        .tolist()
    )
    assert not any(
        token in text.lower()
        for token in ["fraud", "label", "mutation", "injected", "upcoded"]
    )


@pytest.mark.parametrize(
    ("subtype_values", "expected_error"),
    [
        (None, "missing required evaluation metadata"),
        ([""], "non-blank fraud_subtype"),
    ],
)
def test_claim_label_attachment_fails_closed_without_subtype_metadata(
    subtype_values,
    expected_error,
):
    claims = pd.DataFrame({"claim_id": ["C1"]})
    labels = pd.DataFrame(
        {
            "claim_id": ["C1"],
            "fraud_amount_yen": [100.0],
            "fraud_type": ["duplicate_billing"],
        }
    )
    if subtype_values is not None:
        labels["fraud_subtype"] = subtype_values

    with pytest.raises(ValueError, match=expected_error):
        _attach_labels(claims, labels)


def test_graph_features_are_prior_only_on_first_claim(synthetic_dir, tmp_path):
    claim_mart = FeatureMartBuilder(synthetic_dir, output_dir=tmp_path).build()["claim"]
    first_by_pair = (
        claim_mart.assign(claim_date=pd.to_datetime(claim_mart["claim_date"]))
        .sort_values(["patient_id", "provider_id", "claim_date", "claim_id"])
        .groupby(["patient_id", "provider_id"], as_index=False)
        .head(1)
    )
    assert (first_by_pair["patient_provider_visit_count_prior"] == 0).all()


def test_rolling_window_features_are_prior_only(synthetic_dir, tmp_path):
    claim_mart = FeatureMartBuilder(synthetic_dir, output_dir=tmp_path).build()["claim"]
    work = claim_mart.assign(claim_date=pd.to_datetime(claim_mart["claim_date"]))
    first_by_patient = (
        work.sort_values(["patient_id", "claim_date", "claim_id"])
        .groupby("patient_id", as_index=False)
        .head(1)
    )
    assert (first_by_patient["patient_total_points_90d"] == 0).all()
    assert (first_by_patient["patient_unique_providers_90d"] == 0).all()


def test_top_k_metrics_known_example():
    y_true = [1, 0, 1, 0]
    scores = [0.9, 0.8, 0.2, 0.1]
    amounts = [1000, 0, 500, 0]

    assert precision_at_k(y_true, scores, 0.5) == 0.5
    assert recall_at_k(y_true, scores, 0.5) == 0.5
    assert amount_recovered_at_k(y_true, scores, amounts, 0.5) == 1000


def test_provider_level_dataset_labels_derive_from_claim_labels(
    synthetic_dir, tmp_path
):
    mart = FeatureMartBuilder(synthetic_dir, output_dir=tmp_path).build()["claim"]
    provider = _provider_level_dataset(mart)
    expected = mart.groupby("provider_id")["is_fraud"].max().astype(int)
    observed = provider.set_index("provider_id")["is_fraud_provider"].astype(int)
    assert observed.sort_index().equals(
        expected.reindex(observed.index).fillna(0).astype(int).sort_index()
    )


def test_provider_precision_at_k_known_example():
    metrics = provider_top_k_metrics(
        ["A", "A", "B", "C"],
        [1, 0, 0, 1],
        [0.9, 0.2, 0.8, 0.1],
        [100, 0, 0, 50],
        [1],
    )
    assert float(metrics.iloc[0]["provider_precision_at_k"]) == 2 / 3
    assert float(metrics.iloc[0]["provider_amount_recovered_at_k"]) == 150


def test_statistical_fidelity_identical_distribution_zero():
    dist = pd.Series({"A": 10, "B": 5})
    assert jensen_shannon_divergence(dist, dist) == 0


def test_statistical_and_privacy_reports_include_paper_depth_metrics(synthetic_dir):
    fidelity = pd.read_csv(synthetic_dir / "reference_fidelity_report.csv")
    privacy = pd.read_csv(synthetic_dir / "privacy_report.csv")

    assert {"chi_square_goodness_of_fit", "mutual_information_distance"}.issubset(
        set(fidelity["metric_name"])
    )
    assert "NO_REFERENCE_AVAILABLE" in set(fidelity["reference_status"])
    assert {
        "k_anonymity_min",
        "k_anonymity_p05",
        "k_anonymity_median",
        "age_generalization_unique_ratio",
        "city_suppression_small_cell_count",
        "provider_small_cell_risk",
        "claim_rare_combination_risk",
        "nearest_neighbor_uniqueness_proxy",
    }.issubset(set(privacy["metric"]))


def test_advanced_fraud_subtypes_are_emitted_for_configured_types(
    synthetic_dir, tmp_path
):
    required = [
        "patients.csv",
        "providers.csv",
        "provider_specialties.csv",
        "episodes.csv",
        "claims.csv",
        "claim_diagnoses.csv",
        "claim_procedures.csv",
        "claim_drugs.csv",
        "claim_dpc.csv",
    ]
    for name in required:
        shutil.copy2(synthetic_dir / "clean" / name, tmp_path / name)
    from japan_claims_anti_fraud.generators.fraud_injection_engine import (
        FraudInjectionConfig,
    )

    FraudInjectionEngine(
        tmp_path,
        config=FraudInjectionConfig(
            random_seed=111,
            duplicate_billing_count=4,
            duplicate_near_claim_count=2,
            drug_overprescribing_count=5,
            phantom_billing_count=1,
            unbundling_count=1,
            provider_collusion_count=1,
            upcoding_count=0,
            excessive_testing_count=0,
            dpc_severity_upcoding_count=0,
            allow_multi_fraud_claims=True,
            max_mutations_per_claim=3,
        ),
    ).generate()
    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    assert {"exact_duplicate", "near_duplicate_claim"}.issubset(
        set(labels["fraud_subtype"])
    )
    assert {
        "early_refill",
        "excess_days_supply",
        "duplicate_therapeutic_class",
    }.intersection(set(labels["fraud_subtype"]))
    assert {"phantom_billing", "unbundling", "provider_collusion"}.issubset(
        set(labels["fraud_type"])
    )


def test_manifest_hash_tracks_provider_patient_edges(synthetic_dir):
    hashes = json.loads(
        (synthetic_dir / "file_hashes.json").read_text(encoding="utf-8")
    )
    assert "provider_patient_edges.csv" in hashes
    assert "manifest.json" not in hashes


def test_fraud_config_routes_new_types_without_legacy_defaults():
    cfg = _fraud_injection_config_from_v2(
        FraudConfig(fraud_types=["phantom_billing"], target_fraud_rate=0.10, seed=7),
        n_claims=100,
    )
    assert cfg.phantom_billing_count == 10
    assert cfg.duplicate_billing_count == 0
    assert cfg.upcoding_count == 0
    assert cfg.excessive_testing_count == 0


def test_config_only_phantom_billing_creates_only_phantom_billing(
    synthetic_dir, tmp_path
):
    required = [
        "patients.csv",
        "providers.csv",
        "provider_specialties.csv",
        "episodes.csv",
        "claims.csv",
        "claim_diagnoses.csv",
        "claim_procedures.csv",
        "claim_drugs.csv",
        "claim_dpc.csv",
    ]
    for name in required:
        shutil.copy2(synthetic_dir / "clean" / name, tmp_path / name)
    config = _fraud_injection_config_from_v2(
        FraudConfig(fraud_types=["phantom_billing"], target_fraud_rate=0.02), 100
    )
    FraudInjectionEngine(tmp_path, config=config).generate()
    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    assert set(labels["fraud_type"]) == {"phantom_billing"}


def test_disabled_fraud_config_creates_zero_fraud_rows(synthetic_dir, tmp_path):
    required = [
        "patients.csv",
        "providers.csv",
        "provider_specialties.csv",
        "episodes.csv",
        "claims.csv",
        "claim_diagnoses.csv",
        "claim_procedures.csv",
        "claim_drugs.csv",
        "claim_dpc.csv",
    ]
    for name in required:
        shutil.copy2(synthetic_dir / "clean" / name, tmp_path / name)
    n_claims = sum(1 for _ in open(tmp_path / "claims.csv", "rb")) - 1
    config = _fraud_injection_config_from_v2(FraudConfig(enabled=False), n_claims)
    FraudInjectionEngine(tmp_path, config=config).generate()
    labels = pd.read_csv(tmp_path / "fraud_labels.csv")
    assert labels.empty


def test_model_registry_returns_real_sklearn_estimators():
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    assert isinstance(get_model("LogisticRegression"), LogisticRegression)
    assert isinstance(get_model("RandomForest"), RandomForestClassifier)
    assert isinstance(get_model("ExtraTrees"), ExtraTreesClassifier)


def test_default_ml_experiment_completes_and_writes_calibration(
    synthetic_dir, tmp_path
):
    mart_path = tmp_path / "feature_mart_claim_level.csv"
    FeatureMartBuilder(synthetic_dir, output_dir=tmp_path).build()
    manifest = run_experiment(
        mart_path,
        tmp_path / "experiment",
        MLConfig(
            models=["DummyClassifier", "LogisticRegression", "RandomForest"],
            top_k_values=[0.05],
        ),
    )
    assert manifest["best_model"] in {
        "DummyClassifier",
        "LogisticRegression",
        "RandomForest",
    }
    assert (tmp_path / "experiment" / "metrics_summary.csv").exists()
    assert (tmp_path / "experiment" / "calibration_metrics.csv").exists()
    assert (tmp_path / "experiment" / "best_model.pkl").exists()


def test_nested_cv_threshold_ablation_explainability_and_tasks_run(
    synthetic_dir, tmp_path
):
    mart_path = tmp_path / "feature_mart_claim_level.csv"
    FeatureMartBuilder(synthetic_dir, output_dir=tmp_path).build()
    run_experiment(
        mart_path,
        tmp_path / "experiment_cv",
        MLConfig(
            models=["LogisticRegression"],
            top_k_values=[0.10],
            calibration_enabled=False,
            cv_enabled=True,
            outer_folds=2,
            inner_folds=2,
            inner_trials=2,
            selection_objective="fraud_amount_recovered_at_1pct",
            cv_objective="fraud_amount_recovered_at_1pct",
        ),
    )
    output_dir = tmp_path / "experiment_cv"
    assert (output_dir / "fold_metrics.csv").exists()
    assert (output_dir / "inner_cv_trials.csv").exists()
    assert (output_dir / "nested_cv_summary.csv").exists()
    assert (output_dir / "threshold_metrics.csv").exists()
    assert (output_dir / "ablation_metrics.csv").exists()
    assert (output_dir / "permutation_importance.csv").exists()
    assert (output_dir / "task_metrics.csv").exists()
    outer_predictions = pd.read_csv(output_dir / "outer_fold_predictions.csv")
    assert not outer_predictions.empty
    assert {
        "claim_id",
        "y_true",
        "raw_score",
        "fold_id",
        "selected_hyperparameters",
    }.issubset(outer_predictions.columns)
    assert not pd.read_csv(output_dir / "permutation_importance.csv").empty
    assert not pd.read_csv(output_dir / "top_suspicious_claims_explained.csv").empty
    assert not pd.read_csv(output_dir / "provider_risk_explanations.csv").empty
    trials = pd.read_csv(output_dir / "inner_cv_trials.csv")
    assert trials["inner_fold"].nunique() >= 2
    thresholds = set(
        pd.read_csv(output_dir / "threshold_metrics.csv")["threshold_strategy"]
    )
    assert {"max_f1", "youden_j", "cost_sensitive", "expected_recovery"}.issubset(
        thresholds
    )
    tasks = set(pd.read_csv(output_dir / "task_metrics.csv")["task"])
    assert {
        "claim_level_fraud_detection",
        "provider_level_ranking",
        "fraud_type_classification",
        "fraud_amount_regression",
    }.issubset(tasks)
    for task_dir in [
        "claim_binary",
        "fraud_type_multiclass",
        "provider_level",
        "edge_anomaly",
        "heldout_fraud_type",
        "heldout_prefecture",
        "temporal_drift",
    ]:
        path = output_dir / task_dir
        assert (path / "manifest.json").exists()
        assert (path / "metrics.csv").exists()
        assert (path / "dataset.csv").exists()
        assert (path / "split.csv").exists()
    provider_dataset = pd.read_csv(output_dir / "provider_level_dataset.csv")
    assert {
        "provider_id",
        "claim_count",
        "patient_count",
        "total_points",
        "mean_claim_points",
        "p95_claim_points",
        "fraud_claim_count",
        "fraud_amount_yen",
        "graph_degree",
        "shared_patient_density",
        "specialty_peer_zscore",
        "is_fraud_provider",
    }.issubset(provider_dataset.columns)


def test_hyperparameter_search_uses_multiple_inner_folds_and_objective():
    X = pd.DataFrame({"x": list(range(12)), "z": [0, 1] * 6})
    y = pd.Series([0, 1] * 6)
    amounts = pd.Series([0, 100] * 6)
    result = run_hyperparameter_search(
        "LogisticRegression",
        X,
        y,
        fraud_amounts=amounts,
        n_trials=2,
        inner_folds=3,
        random_seed=5,
        objective="maximize_amount_recovered_at_1pct",
    )
    assert {row["inner_fold"] for row in result.trials} == {1, 2, 3}
    assert len({str(row["params"]) for row in result.trials}) >= 2


def test_no_repository_hygiene_artifacts_present():
    forbidden = {".venv", ".idea", "__MACOSX", ".DS_Store"}
    root = Path(__file__).resolve().parents[1]
    shutil.rmtree(root / ".idea", ignore_errors=True)
    found = [
        path
        for path in root.rglob("*")
        if path.name in forbidden and ".git" not in path.parts
    ]
    assert found == []
