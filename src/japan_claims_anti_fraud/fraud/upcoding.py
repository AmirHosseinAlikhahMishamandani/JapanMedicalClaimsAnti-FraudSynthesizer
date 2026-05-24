"""Upcoding rule helpers and public rule object."""

from japan_claims_anti_fraud.fraud.rules import UpcodingRule

FRAUD_TYPE = "upcoding"
RULE_VERSION = "v2.0"
RULE = UpcodingRule()


def valid_upcoding_delta(before_points: float, after_points: float) -> bool:
    return float(after_points) > float(before_points)
