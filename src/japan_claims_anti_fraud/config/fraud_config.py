from __future__ import annotations

from dataclasses import dataclass, field

from japan_claims_anti_fraud.config.serialization import SerializableConfig


KNOWN_FRAUD_TYPES = {
    "duplicate_billing",
    "upcoding",
    "excessive_testing",
    "drug_overprescribing",
    "dpc_severity_upcoding",
    "phantom_billing",
    "unbundling",
    "provider_collusion",
    "duplicate_near_claim",
}


@dataclass(frozen=True)
class FraudConfig(SerializableConfig):
    """Top-level fraud injection settings for auditable runs."""

    enabled: bool = True
    target_fraud_rate: float = 0.03
    fraud_types: list[str] = field(
        default_factory=lambda: [
            "duplicate_billing",
            "upcoding",
            "excessive_testing",
            "drug_overprescribing",
            "dpc_severity_upcoding",
        ]
    )
    max_mutations_per_claim: int = 1
    allow_multi_fraud_claims: bool = False
    minimum_fraud_labels: int = 0
    minimum_fraud_labels_per_type: int = 0
    experiment_mode: str = "smoke"
    seed: int = 3030

    def __post_init__(self) -> None:
        object.__setattr__(self, "fraud_types", list(self.fraud_types))
        if not 0 <= self.target_fraud_rate <= 1:
            raise ValueError("target_fraud_rate must be between 0 and 1.")
        if self.max_mutations_per_claim <= 0:
            raise ValueError("max_mutations_per_claim must be a positive integer.")
        if self.minimum_fraud_labels < 0 or self.minimum_fraud_labels_per_type < 0:
            raise ValueError("minimum fraud label counts must be non-negative.")
        if self.experiment_mode not in {"smoke", "manuscript"}:
            raise ValueError("experiment_mode must be smoke or manuscript.")
        unknown = sorted(set(self.fraud_types) - KNOWN_FRAUD_TYPES)
        if unknown:
            raise ValueError(f"Unknown fraud type(s): {unknown}")
        if self.enabled and not self.fraud_types:
            raise ValueError("fraud_types must not be empty when fraud is enabled.")
