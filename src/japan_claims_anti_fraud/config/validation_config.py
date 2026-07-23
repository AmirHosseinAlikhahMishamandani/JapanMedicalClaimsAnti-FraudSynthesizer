from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from japan_claims_anti_fraud.config.serialization import SerializableConfig


@dataclass(frozen=True)
class ValidationConfig(SerializableConfig):
    """Top-level validation thresholds used in generated run artifacts."""

    profile_version: str = "v12_quantitative_separate_scopes"
    strict_age_compatibility: bool = True
    strict_sex_compatibility: bool = True
    separate_clean_injected_validation: bool = True
    provider_source_exact_match_max: int = 0
    fidelity_thresholds: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "patient_age_distribution": {
                "js_divergence_warn": 0.10,
                "js_divergence_fail": 0.20,
            },
            "sex_distribution": {
                "js_divergence_warn": 0.02,
                "js_divergence_fail": 0.05,
            },
            "prefecture_distribution": {
                "js_divergence_warn": 0.15,
                "js_divergence_fail": 0.30,
            },
            "monthly_claim_distribution": {
                "js_divergence_warn": 0.15,
                "js_divergence_fail": 0.30,
            },
        }
    )
    cost_yen_per_point: int = 10
    min_inpatient_ratio: float = 0.02
    max_inpatient_ratio: float = 0.20

    def __post_init__(self) -> None:
        normalized_thresholds: dict[str, dict[str, float]] = {}
        for dimension, thresholds in dict(self.fidelity_thresholds or {}).items():
            if not isinstance(thresholds, dict):
                raise ValueError(f"Fidelity thresholds for {dimension!r} must be a mapping.")
            normalized: dict[str, float] = {}
            for metric_threshold, value in thresholds.items():
                numeric = float(value)
                if not isfinite(numeric) or numeric < 0:
                    raise ValueError(
                        f"Fidelity threshold {dimension}.{metric_threshold} must be finite and non-negative."
                    )
                normalized[str(metric_threshold)] = numeric
            metric_prefixes = {
                key.removesuffix("_warn")
                for key in normalized
                if key.endswith("_warn")
            }
            for metric in metric_prefixes:
                warn_key = f"{metric}_warn"
                fail_key = f"{metric}_fail"
                if fail_key not in normalized:
                    raise ValueError(f"Fidelity threshold {dimension}.{fail_key} is required.")
                if normalized[warn_key] > normalized[fail_key]:
                    raise ValueError(
                        f"Fidelity warning threshold must not exceed failure threshold for {dimension}.{metric}."
                    )
            normalized_thresholds[str(dimension)] = normalized
        required_dimensions = {
            "patient_age_distribution",
            "sex_distribution",
            "prefecture_distribution",
            "monthly_claim_distribution",
        }
        missing_dimensions = sorted(required_dimensions - set(normalized_thresholds))
        if missing_dimensions:
            raise ValueError(
                "The v12 validation profile requires fidelity thresholds for: "
                f"{missing_dimensions}"
            )
        missing_js_pairs = sorted(
            dimension
            for dimension in required_dimensions
            if not {
                "js_divergence_warn",
                "js_divergence_fail",
            }.issubset(normalized_thresholds[dimension])
        )
        if missing_js_pairs:
            raise ValueError(
                "The v12 validation profile requires JS warning/failure thresholds for: "
                f"{missing_js_pairs}"
            )
        object.__setattr__(self, "fidelity_thresholds", normalized_thresholds)
        if self.profile_version != "v12_quantitative_separate_scopes":
            raise ValueError("profile_version must identify the v12 quantitative validation profile.")
        if not self.strict_age_compatibility or not self.strict_sex_compatibility:
            raise ValueError("The v12 validation profile requires strict age and sex compatibility.")
        if not self.separate_clean_injected_validation:
            raise ValueError("The v12 validation profile requires separate clean and injected reports.")
        if int(self.provider_source_exact_match_max) != 0:
            raise ValueError("The v12 provider source exact-match maximum must be zero.")
        if self.cost_yen_per_point <= 0:
            raise ValueError("cost_yen_per_point must be positive.")
        if not 0 <= self.min_inpatient_ratio <= 1:
            raise ValueError("min_inpatient_ratio must be between 0 and 1.")
        if not 0 <= self.max_inpatient_ratio <= 1:
            raise ValueError("max_inpatient_ratio must be between 0 and 1.")
        if self.min_inpatient_ratio > self.max_inpatient_ratio:
            raise ValueError("min_inpatient_ratio must be <= max_inpatient_ratio.")
