from __future__ import annotations

from dataclasses import dataclass

from japan_claims_anti_fraud.config.serialization import SerializableConfig


@dataclass(frozen=True)
class ValidationConfig(SerializableConfig):
    """Top-level validation thresholds used in generated run artifacts."""

    cost_yen_per_point: int = 10
    min_inpatient_ratio: float = 0.02
    max_inpatient_ratio: float = 0.20

    def __post_init__(self) -> None:
        if self.cost_yen_per_point <= 0:
            raise ValueError("cost_yen_per_point must be positive.")
        if not 0 <= self.min_inpatient_ratio <= 1:
            raise ValueError("min_inpatient_ratio must be between 0 and 1.")
        if not 0 <= self.max_inpatient_ratio <= 1:
            raise ValueError("max_inpatient_ratio must be between 0 and 1.")
        if self.min_inpatient_ratio > self.max_inpatient_ratio:
            raise ValueError("min_inpatient_ratio must be <= max_inpatient_ratio.")
