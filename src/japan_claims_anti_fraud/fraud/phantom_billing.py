"""Phantom-billing rule helpers and public rule object."""

from japan_claims_anti_fraud.fraud.rules import PhantomBillingRule

FRAUD_TYPE = "phantom_billing"
RULE_VERSION = "v2.0"
RULE = PhantomBillingRule()
