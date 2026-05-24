"""Fraud injection package for V2 benchmark workflows."""

from japan_claims_anti_fraud.generators.fraud_injection_engine import FraudInjectionConfig, FraudInjectionEngine
from japan_claims_anti_fraud.fraud.rules import (
    DPCSeverityUpcodingRule,
    DrugOverprescribingRule,
    DuplicateBillingRule,
    ExcessiveTestingRule,
    FraudRule,
    NearDuplicateClaimRule,
    PhantomBillingRule,
    ProviderCollusionRule,
    UnbundlingRule,
    UpcodingRule,
    get_fraud_rules,
)

__all__ = [
    "FraudInjectionConfig",
    "FraudInjectionEngine",
    "FraudRule",
    "DuplicateBillingRule",
    "NearDuplicateClaimRule",
    "UpcodingRule",
    "ExcessiveTestingRule",
    "DrugOverprescribingRule",
    "DPCSeverityUpcodingRule",
    "PhantomBillingRule",
    "UnbundlingRule",
    "ProviderCollusionRule",
    "get_fraud_rules",
]
