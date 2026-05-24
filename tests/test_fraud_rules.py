from pathlib import Path

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.fraud import FraudRule, get_fraud_rules


def _toy_tables():
    return {
        "providers": pd.DataFrame(
            [
                {"provider_id": "H1", "prefecture": "Tokyo"},
                {"provider_id": "H2", "prefecture": "Tokyo"},
            ]
        ),
        "claims": pd.DataFrame(
            [
                {
                    "claim_id": "CLM000000000001",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "claim_type": "followup",
                    "total_points": 100.0,
                    "total_cost_yen": 1000,
                }
            ]
        ),
        "claim_procedures": pd.DataFrame(
            [
                {
                    "claim_procedure_id": "CPR000000000001",
                    "claim_id": "CLM000000000001",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "procedure_category": "laboratory",
                    "is_surgery": 0,
                    "quantity": 1,
                    "points_per_unit": 100.0,
                    "total_points": 100.0,
                }
            ]
        ),
        "claim_drugs": pd.DataFrame(
            [
                {
                    "claim_drug_id": "CDR000000000001",
                    "claim_id": "CLM000000000001",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "days_supply": 7,
                    "quantity": 7,
                    "points_per_unit": 2.0,
                    "total_points": 14.0,
                }
            ]
        ),
        "claim_dpc": pd.DataFrame(
            [
                {
                    "claim_dpc_id": "DPC000000000001",
                    "claim_id": "CLM000000000001",
                    "patient_id": "P1",
                    "provider_id": "H1",
                    "base_points": 200.0,
                    "length_of_stay": 5,
                    "total_dpc_points": 1000.0,
                }
            ]
        ),
    }


def test_public_fraud_package_exposes_real_rule_objects():
    rules = get_fraud_rules()
    assert len(rules) == 9
    assert all(isinstance(rule, FraudRule) for rule in rules)
    assert {
        "duplicate_billing",
        "duplicate_near_claim",
        "upcoding",
        "excessive_testing",
        "drug_overprescribing",
        "dpc_severity_upcoding",
        "phantom_billing",
        "unbundling",
        "provider_collusion",
    } == {rule.name for rule in rules}


def test_each_fraud_rule_samples_mutates_and_validates_toy_tables():
    rng = np.random.default_rng(7)
    for rule in get_fraud_rules():
        clean_tables = {name: df.copy() for name, df in _toy_tables().items()}
        fraud_tables = {name: df.copy() for name, df in clean_tables.items()}
        candidates = rule.sample_candidates(fraud_tables, 1, rng)
        assert not candidates.empty, rule.name
        evidence = rule.mutate(fraud_tables, candidates.iloc[0], rng)
        label = evidence.to_label_fields()
        result = rule.validate_mutation(clean_tables, fraud_tables, label)
        assert result["status"] == "PASS", (rule.name, result)


def test_no_fraud_package_module_is_marked_as_stub_or_placeholder():
    fraud_dir = Path(__file__).resolve().parents[1] / "src" / "japan_claims_anti_fraud" / "fraud"
    text = "\n".join(path.read_text(encoding="utf-8") for path in fraud_dir.rglob("*.py"))
    assert "placeholder" not in text.lower()
    assert "stub" not in text.lower()
