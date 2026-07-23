from pathlib import Path

import pandas as pd
import pytest

from japan_claims_anti_fraud.config import FraudConfig
from japan_claims_anti_fraud.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.requires_reference_data
ALL_FRAUD_TYPES = [
    "duplicate_billing",
    "duplicate_near_claim",
    "upcoding",
    "excessive_testing",
    "drug_overprescribing",
    "dpc_severity_upcoding",
    "phantom_billing",
    "unbundling",
    "provider_collusion",
]


@pytest.mark.slow
def test_manuscript_fraud_types_reach_minimum_label_count(tmp_path):
    run_dir = run_pipeline(
        n_patients=800,
        n_episodes=2500,
        output_dir=tmp_path / "manuscript_fraud_acceptance",
        seed=202604,
        inpatient_ratio=0.20,
        dpc_claim_ratio=0.18,
        project_root=PROJECT_ROOT,
        write_parquet=False,
        write_inventory=False,
        max_actions=2500,
        max_drugs=3500,
        fraud_config=FraudConfig.from_yaml(PROJECT_ROOT / "configs" / "manuscript_fraud_v12.yaml"),
    )

    plan = pd.read_csv(run_dir / "fraud_injection_plan.csv")
    requested = plan[pd.to_numeric(plan["requested_count"], errors="coerce").fillna(0) > 0]

    assert not requested.empty
    assert (pd.to_numeric(requested["actual_label_count"], errors="coerce").fillna(0) >= 100).all()
    planned = pd.to_numeric(requested["planned_count"], errors="coerce").fillna(0)
    successful = pd.to_numeric(
        requested["successful_mutation_event_count"], errors="coerce"
    ).fillna(0)
    shortfall = successful < planned
    reasons = requested["actual_shortfall_reason"].fillna("").astype(str).str.strip()
    assert reasons[shortfall].ne("").all()
    assert reasons[~shortfall].eq("").all()
    assert requested["reconciliation_status"].eq("PASS").all()


@pytest.mark.medium
def test_medium_fraud_types_reach_minimum_label_count(tmp_path):
    fraud_config = FraudConfig(
        enabled=True,
        experiment_mode="manuscript",
        target_fraud_rate=0.12,
        minimum_fraud_labels=90,
        minimum_fraud_labels_per_type=10,
        fraud_types=ALL_FRAUD_TYPES,
        max_mutations_per_claim=1,
        allow_multi_fraud_claims=False,
        seed=3031,
    )
    run_dir = run_pipeline(
        n_patients=300,
        n_episodes=900,
        output_dir=tmp_path / "medium_fraud_acceptance",
        seed=202605,
        inpatient_ratio=0.20,
        dpc_claim_ratio=0.18,
        project_root=PROJECT_ROOT,
        fast_test_mode=True,
        max_providers=100,
        max_actions=900,
        max_drugs=1300,
        write_parquet=False,
        write_inventory=False,
        fraud_config=fraud_config,
    )

    plan = pd.read_csv(run_dir / "fraud_injection_plan.csv")
    requested = plan[pd.to_numeric(plan["requested_count"], errors="coerce").fillna(0) > 0]

    assert set(requested["fraud_type"]) == set(ALL_FRAUD_TYPES)
    assert (pd.to_numeric(requested["actual_label_count"], errors="coerce").fillna(0) >= 10).all()
    assert requested["actual_shortfall_reason"].fillna("").eq("").all()
