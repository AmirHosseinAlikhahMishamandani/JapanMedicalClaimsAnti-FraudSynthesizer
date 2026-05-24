"""Provider-collusion graph rule helpers and public rule object."""

from japan_claims_anti_fraud.fraud.rules import ProviderCollusionRule

FRAUD_TYPE = "provider_collusion"
RULE_VERSION = "v2.0"
RULE = ProviderCollusionRule()


def shared_patient_rate(shared_patients: int, provider_a_patients: int, provider_b_patients: int) -> float:
    denominator = max(min(int(provider_a_patients), int(provider_b_patients)), 1)
    return float(shared_patients) / denominator
