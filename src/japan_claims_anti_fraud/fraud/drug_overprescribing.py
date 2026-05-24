"""Drug-overprescribing rule helpers and public rule object."""

from japan_claims_anti_fraud.fraud.rules import DrugOverprescribingRule

FRAUD_TYPE = "drug_overprescribing"
RULE_VERSION = "v2.0"
RULE = DrugOverprescribingRule()
SUBTYPES = {
    "early_refill",
    "excess_days_supply",
    "duplicate_therapeutic_class",
    "high_cost_substitution",
    "diagnosis_incompatible",
}
