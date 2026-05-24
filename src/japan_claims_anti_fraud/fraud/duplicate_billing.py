"""Duplicate-billing rule helpers and public rule object."""

from japan_claims_anti_fraud.fraud.rules import DuplicateBillingRule, NearDuplicateClaimRule

FRAUD_TYPE = "duplicate_billing"
RULE_VERSION = "v2.0"
DEFAULT_DAY_WINDOW = 7
RULE = DuplicateBillingRule()
NEAR_DUPLICATE_RULE = NearDuplicateClaimRule()


def is_near_duplicate_window(days_between: int, day_window: int = DEFAULT_DAY_WINDOW) -> bool:
    return 0 <= int(days_between) <= int(day_window)
