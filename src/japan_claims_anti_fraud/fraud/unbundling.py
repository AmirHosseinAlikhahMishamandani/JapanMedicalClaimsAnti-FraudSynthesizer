"""Unbundling rule helpers and public rule object."""

from japan_claims_anti_fraud.fraud.rules import UnbundlingRule

FRAUD_TYPE = "unbundling"
RULE_VERSION = "v2.0"
RULE = UnbundlingRule()


def unbundled_total_exceeds_bundle(bundle_points: float, component_points: list[float]) -> bool:
    return sum(float(v) for v in component_points) > float(bundle_points)
