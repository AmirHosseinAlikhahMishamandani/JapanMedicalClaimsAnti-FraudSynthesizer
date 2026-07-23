from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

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

    schema_version: str = "2.0"
    enabled: bool = True
    # Deprecated compatibility alias.  Its precise meaning is the requested
    # mutation-event rate with the allocation basis below, not guaranteed
    # final claim prevalence.
    target_fraud_rate: float = 0.03
    target_requested_mutation_event_rate: float | None = None
    allocation_basis: str = "clean_claim_count"
    requested_unit_definition: str = "mutation_event"
    fraud_difficulty_scenario: str = "legacy"
    upcoding_max_amount_multiplier: float | None = None
    drug_overprescribing_max_amount_multiplier: float | None = None
    near_duplicate_max_amount_multiplier: float | None = None
    near_duplicate_quantity_perturbation_probability: float | None = None
    overuse_peer_rate_multiplier: float | None = None
    overuse_max_tests_per_claim: int | None = None
    # False preserves the historical ``legacy`` generator exactly.  The
    # corrected_primary and harder_challenge scenarios enforce compatibility
    # regardless of this switch; setting it True also opts legacy runs in.
    require_clinical_compatibility: bool = False
    fraud_type_weights: dict[str, float] = field(default_factory=dict)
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
        normalized_weights = {
            str(fraud_type): float(weight)
            for fraud_type, weight in dict(self.fraud_type_weights or {}).items()
        }
        object.__setattr__(self, "fraud_type_weights", normalized_weights)
        requested_rate = (
            float(self.target_fraud_rate)
            if self.target_requested_mutation_event_rate is None
            else float(self.target_requested_mutation_event_rate)
        )
        if not 0 <= requested_rate <= 1:
            raise ValueError("target_requested_mutation_event_rate must be between 0 and 1.")
        # Keep serialized legacy configurations and callers synchronized with
        # the unambiguous V2 field.  The explicit field is authoritative when
        # both are supplied.
        object.__setattr__(self, "target_requested_mutation_event_rate", requested_rate)
        object.__setattr__(self, "target_fraud_rate", requested_rate)
        if self.allocation_basis != "clean_claim_count":
            raise ValueError("allocation_basis must be clean_claim_count.")
        if self.requested_unit_definition != "mutation_event":
            raise ValueError("requested_unit_definition must be mutation_event.")
        if self.fraud_difficulty_scenario not in {"legacy", "corrected_primary", "harder_challenge"}:
            raise ValueError(
                "fraud_difficulty_scenario must be legacy, corrected_primary, or harder_challenge."
            )
        if self.fraud_difficulty_scenario != "legacy":
            object.__setattr__(self, "require_clinical_compatibility", True)
        for name in (
            "upcoding_max_amount_multiplier",
            "drug_overprescribing_max_amount_multiplier",
            "near_duplicate_max_amount_multiplier",
            "overuse_peer_rate_multiplier",
        ):
            value = getattr(self, name)
            if value is not None and float(value) < 1.0:
                raise ValueError(f"{name} must be at least 1.0 when supplied.")
        probability = self.near_duplicate_quantity_perturbation_probability
        if probability is not None and not 0 <= float(probability) <= 1:
            raise ValueError("near_duplicate_quantity_perturbation_probability must be between 0 and 1.")
        if self.overuse_max_tests_per_claim is not None and int(self.overuse_max_tests_per_claim) <= 0:
            raise ValueError("overuse_max_tests_per_claim must be positive when supplied.")
        if self.max_mutations_per_claim <= 0:
            raise ValueError("max_mutations_per_claim must be a positive integer.")
        if self.minimum_fraud_labels < 0 or self.minimum_fraud_labels_per_type < 0:
            raise ValueError("minimum fraud label counts must be non-negative.")
        if self.experiment_mode not in {"smoke", "manuscript"}:
            raise ValueError("experiment_mode must be smoke or manuscript.")
        unknown = sorted(set(self.fraud_types) - KNOWN_FRAUD_TYPES)
        if unknown:
            raise ValueError(f"Unknown fraud type(s): {unknown}")
        unknown_weight_types = sorted(set(normalized_weights) - KNOWN_FRAUD_TYPES)
        if unknown_weight_types:
            raise ValueError(f"Unknown fraud_type_weights key(s): {unknown_weight_types}")
        invalid_weights = sorted(
            fraud_type
            for fraud_type, weight in normalized_weights.items()
            if not isfinite(weight) or weight < 0
        )
        if invalid_weights:
            raise ValueError(
                f"fraud_type_weights must be finite and non-negative: {invalid_weights}"
            )
        non_positive_enabled = sorted(
            fraud_type
            for fraud_type in self.fraud_types
            if self.enabled
            and fraud_type in normalized_weights
            and normalized_weights[fraud_type] <= 0
        )
        if non_positive_enabled:
            raise ValueError(
                "fraud_type_weights must be positive for enabled fraud types: "
                f"{non_positive_enabled}"
            )
        if self.enabled and not self.fraud_types:
            raise ValueError("fraud_types must not be empty when fraud is enabled.")
