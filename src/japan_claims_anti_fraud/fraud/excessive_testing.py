"""Excessive-testing rule helpers and public rule object."""

from japan_claims_anti_fraud.fraud.rules import ExcessiveTestingRule

FRAUD_TYPE = "excessive_testing"
RULE_VERSION = "v2.0"
PEER_PERCENTILE = 0.95
RULE = ExcessiveTestingRule()
